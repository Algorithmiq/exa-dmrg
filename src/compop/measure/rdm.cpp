// RDM element kernel + sweep pass — see rdm.hpp for the factorization/parity design.
#include "compop/measure/rdm.hpp"
#include "compop/core/coupled.hpp" // dot_pair / n_dot_states — the centre-site index space

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <unordered_map>

#include "compop/algebra/resident_exec.hpp"
#include "compop/backend/device.hpp"
#include "compop/backend/kernels.hpp"
#include "compop/comm/mpi.hpp" // compop_pair_owner / allreduce — the per-element MPI distribution
#include "compop/core/blockvec.hpp"
#include "compop/core/linalg.hpp" // blas_set_threads, eigh
#include "compop/core/site.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/config.hpp" // rdm_batch_mb — the device batch budget
#include "compop/util/cprof.hpp"  // prof_level

namespace compop {

namespace {

// 4×4 site matrices in the engine's own conventions (basis |0⟩,|α⟩,|β⟩,|αβ⟩).
struct SiteMats {
    DenseMatrix id, P;
    std::array<DenseMatrix, 2> cre, des;
};
const SiteMats& site_mats() {
    static const SiteMats m = [] {
        const SiteOperators so = make_site_operators();
        SiteMats s;
        s.id = so.identity.to_dense();
        s.P = so.parity.to_dense();
        s.cre = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
        s.des = {so.des_up.to_dense(), so.des_dn.to_dense()};
        return s;
    }();
    return m;
}

int local_index(const RenormBlock& X, int orb) {
    for (int i = 0; i < static_cast<int>(X.e.orbs.size()); ++i)
        if (X.e.orbs[i] == orb)
            return i;
    return -1;
}

// ≤2 normal-ordered elementary ops on a block, resolved to ONE block-sparse operator view.
struct SideOp {
    const BlockSparseOp* op = nullptr; // a store entry; null with !owns && !zero → identity
    BlockSparseOp own;                 // storage when a transpose or a region fetch made one
    bool owns = false;                 // read `own`, not `op` — NEVER a self-pointer, which would
                                       // not survive a move of this object
    double sign = 1.0;
    bool zero = false;
    std::size_t fetched = 0; // doubles pulled out of the device region for this view
    const BlockSparseOp* get() const { return owns ? &own : op; }
};

// The host evaluator reads host values, and a stub has no payload behind its dimensions. So a
// stubbed operator is fetched from its device region: cre/des from the per-bond region, pairs
// from the A/B window. A stubbed pair in no window is a caller error.
constexpr const char* kStubMsg = "rdm: side pair operator is a structure-only stub (its A/B store was not hydrated "
                                 "on the host, nor is it in the A/B device window)";

// The stored operator a side of one element resolves to, WITHOUT touching its values: the store
// entry, whether the element needs its transpose, and the reordering sign. Structure is all the
// device path needs (the values are already in a device region), and it is what the host path
// materializes from.
struct SideView {
    const BlockSparseOp* src = nullptr; // nullptr && !zero → identity
    bool tr = false;                    // the element needs the transpose of `src`
    double sign = 1.0;
    bool zero = false;
    bool pair = false; // two elementary ops → a stored A/B pair
    int bra(int o) const { return tr ? src->ket[o] : src->bra[o]; }
    int ket(int o) const { return tr ? src->bra[o] : src->ket[o]; }
};

SideView resolve_side_view(const RenormBlock& X, const std::vector<ElemOp>& v) {
    SideView r;
    if (v.empty())
        return r;
    if (v.size() == 1) {
        const int li = local_index(X, v[0].orb);
        if (li < 0) {
            r.zero = true;
            return r;
        }
        const BlockSparseOp& o = v[0].dag ? X.cre[li][v[0].spin] : X.des[li][v[0].spin];
        if (o.nblocks() == 0) {
            r.zero = true;
            return r;
        }
        r.src = &o;
        return r;
    }
    if (v.size() != 2)
        throw std::runtime_error("rdm: side operator with >2 elementary ops");
    r.pair = true;
    const ElemOp &x = v[0], &y = v[1];
    Fetched2 f{nullptr, 1.0, false};
    bool post_tr = false; // transpose the FETCHED result (des·des = (cre·cre)†)
    if (x.dag && y.dag) {
        f = fetch_A(X, {x.orb, y.orb, x.spin, y.spin});
    }
    else if (x.dag && !y.dag) {
        f = fetch_B(X, {x.orb, y.orb, x.spin, y.spin});
    }
    else if (!x.dag && !y.dag) {
        // a_x a_y = (a†_y a†_x)†
        f = fetch_A(X, {y.orb, x.orb, y.spin, x.spin});
        post_tr = true;
    }
    else {
        throw std::runtime_error("rdm: non-normal-ordered side pair"); // never for RDM elements
    }
    if (!f.op || f.op->nblocks() == 0) {
        r.zero = true;
        return r;
    }
    r.src = f.op;
    r.sign = f.sign;
    r.tr = f.tr != post_tr; // net transpose
    return r;
}

// Host values for a view: a stubbed operator is fetched from its device region, and a needed
// transpose is materialized. Only the host evaluator needs this.
SideOp materialize(const SideView& vw) {
    SideOp r;
    r.sign = vw.sign;
    r.zero = vw.zero;
    if (vw.zero || !vw.src)
        return r;
    const BlockSparseOp* src = vw.src;
    if (src->shell()) {
        if (vw.pair)
            for (int x = 0; x < src->nblocks(); ++x)
                if (src->brows(x) > 0 && src->bcols(x) > 0
                    && !compop_ab_lookup(src->blk[static_cast<std::size_t>(x)].data().data()))
                    throw std::runtime_error(kStubMsg);
        r.own = vw.pair ? compop_ab_fetch_host(*src) : compop_cd_fetch_host(*src);
        r.fetched = r.own.elems();
        if (vw.tr)
            r.own = bs_transpose(r.own);
        r.owns = true;
        return r;
    }
    if (vw.tr) {
        r.own = bs_transpose(*src);
        r.owns = true;
    }
    else {
        r.op = src;
    }
    return r;
}

SideOp resolve_side(const RenormBlock& X, const std::vector<ElemOp>& v) {
    return materialize(resolve_side_view(X, v));
}

} // namespace

int rdm_bond(const std::vector<ElemOp>& ops, int K) {
    std::vector<int> o;
    o.reserve(ops.size());
    for (const ElemOp& e : ops)
        o.push_back(e.orb);
    std::sort(o.begin(), o.end());
    return std::min(o[1], K - 2); // second-smallest orbital → c1 (or dots at the right edge)
}

namespace {

// The operator string factorized over (L | c1 | c2 | R): the elementary ops that land on each
// factor, the residual parity exponent of each factor, the reordering sign, and the two exact 4×4
// dot matrices with their parity folded in. Shared by the per-element reference evaluation and by
// the grouped pass, so both see one factorization.
struct ElemFact {
    std::array<std::vector<ElemOp>, 4> loc;
    std::array<int, 4> k{0, 0, 0, 0};
    double sign = 1.0;
    DenseMatrix D1, D2;
};

ElemFact factor_element(const std::vector<ElemOp>& ops, int b) {
    const SiteMats& sm = site_mats();
    ElemFact f;
    // seq[j]: the factor's symbol sequence; entries: −1 = parity marker P, else the op index.
    auto factor_of = [&](int orb) { return orb < b ? 0 : orb == b ? 1 : orb == b + 1 ? 2 : 3; };
    std::array<std::vector<int>, 4> seq;
    for (int j = 0; j < static_cast<int>(ops.size()); ++j) {
        const int fi = factor_of(ops[static_cast<std::size_t>(j)].orb);
        for (int g = 0; g < fi; ++g)
            seq[static_cast<std::size_t>(g)].push_back(-1);
        seq[static_cast<std::size_t>(fi)].push_back(j);
    }
    // Normal-order each factor to P^k · (locals in original order): every elementary op is odd,
    // so a P moved to the front flips the sign once per local it crosses.
    for (int fi = 0; fi < 4; ++fi) {
        int odd_before = 0;
        for (const int it : seq[static_cast<std::size_t>(fi)]) {
            if (it == -1) {
                if (odd_before & 1)
                    f.sign = -f.sign;
                f.k[static_cast<std::size_t>(fi)] ^= 1;
            }
            else {
                ++odd_before;
                f.loc[static_cast<std::size_t>(fi)].push_back(ops[static_cast<std::size_t>(it)]);
            }
        }
    }
    auto dot_mat = [&](int fi) {
        DenseMatrix D = sm.id;
        for (const ElemOp& e : f.loc[static_cast<std::size_t>(fi)])
            D = matmul(D, e.dag ? sm.cre[e.spin] : sm.des[e.spin]);
        if (f.k[static_cast<std::size_t>(fi)])
            D = matmul(sm.P, D);
        return D;
    };
    f.D1 = dot_mat(1);
    f.D2 = dot_mat(2);
    return f;
}

} // namespace

double rdm_eval(const std::vector<ElemOp>& ops,
                const DotBlockVec& psi,
                const RenormBlock& Lb,
                const RenormBlock& Rb,
                int b,
                int K) {
    (void)K;
    const ElemFact f = factor_element(ops, b);
    const SideOp OL = resolve_side(Lb, f.loc[0]);
    if (OL.zero)
        return 0.0;
    const SideOp OR_ = resolve_side(Rb, f.loc[3]);
    if (OR_.zero)
        return 0.0;
    const double sign = f.sign * OL.sign * OR_.sign;
    return sign * bond_sandwich(psi, Lb.secs, Rb.secs, OL.get(), f.k[0], f.D1, f.D2, OR_.get(), f.k[3]);
}

double bond_sandwich(const DotBlockVec& psi,
                     const std::vector<SecRange>& Ls,
                     const std::vector<SecRange>& Rs,
                     const BlockSparseOp* OL,
                     int kL,
                     const DenseMatrix& D1,
                     const DenseMatrix& D2,
                     const BlockSparseOp* OR2,
                     int kR) {
    // ⟨Ψ| (P^kL·O_L) ⊗ D1 ⊗ D2 ⊗ (P^kR·O_R) |Ψ⟩ — the residual P^k are bra-sector parities.
    // Identity sides (no operator, no parity) bypass the sector maps entirely, so callers
    // without that side's sector list may pass an empty vector.
    const bool needL = OL != nullptr || kL != 0, needR = OR2 != nullptr || kR != 0;
    std::map<int, int> lOf, rOf; // sector start offset → sector index
    if (needL)
        for (int i = 0; i < static_cast<int>(Ls.size()); ++i)
            lOf[Ls[i].start] = i;
    if (needR)
        for (int i = 0; i < static_cast<int>(Rs.size()); ++i)
            rOf[Rs[i].start] = i;
    auto lpar = [&](int sec) { return (Ls[sec].q.n & 1) ? -1.0 : 1.0; };
    auto rpar = [&](int sec) { return (Rs[sec].q.n & 1) ? -1.0 : 1.0; };

    std::array<std::map<std::pair<int, int>, const DenseMatrix*>, 16> in;
    for (int cc = 0; cc < n_dot_pairs(); ++cc)
        for (const BlockVec::Blk& bk : psi.blk[cc].blocks)
            in[cc][{bk.r0, bk.c0}] = &bk.m;

    auto frob = [](const DenseMatrix& a, const DenseMatrix& c) {
        double f = 0.0;
        for (std::size_t e = 0; e < a.data().size(); ++e)
            f += a.data()[e] * c.data()[e];
        return f;
    };

    double val = 0.0;
    for (int c1p = 0; c1p < 4; ++c1p)
        for (int c1 = 0; c1 < 4; ++c1) {
            const double w1 = D1(c1p, c1);
            if (w1 == 0.0)
                continue;
            for (int c2p = 0; c2p < 4; ++c2p)
                for (int c2 = 0; c2 < 4; ++c2) {
                    const double w12 = w1 * D2(c2p, c2);
                    if (w12 == 0.0)
                        continue;
                    const auto& out = in[c1p * 4 + c2p];
                    for (const BlockVec::Blk& bk : psi.blk[c1 * 4 + c2].blocks) {
                        // Enumerate the (l→l') and (r→r') channels of O_L / O_R (identity when
                        // no operator; the residual P^k is a bra-sector parity). Channels carry
                        // the OUTPUT start offset; identity keeps the block's own.
                        auto channel = [&](const BlockSparseOp* O,
                                           bool need,
                                           int ket_start,
                                           const std::map<int, int>& of,
                                           const std::vector<SecRange>& secs) {
                            std::vector<std::tuple<int, int, const DenseMatrix*>> ch;
                            if (!need) {
                                ch.emplace_back(ket_start, -1, nullptr);
                                return ch;
                            }
                            const int ket = of.at(ket_start);
                            if (!O) {
                                ch.emplace_back(ket_start, ket, nullptr);
                                return ch;
                            }
                            for (int o = 0; o < O->nblocks(); ++o)
                                if (O->ket[o] == ket)
                                    ch.emplace_back(secs[static_cast<std::size_t>(O->bra[o])].start,
                                                    O->bra[o],
                                                    &O->blk[o]);
                            return ch;
                        };
                        for (const auto& [ls, lp, ML] : channel(OL, needL, bk.r0, lOf, Ls))
                            for (const auto& [rs, rp, MR] : channel(OR2, needR, bk.c0, rOf, Rs)) {
                                const auto it = out.find({ls, rs});
                                if (it == out.end())
                                    continue;
                                double w = w12;
                                if (kL)
                                    w *= lpar(lp);
                                if (kR)
                                    w *= rpar(rp);
                                // tr(Ψ'ᵀ · [ML·] Ψ [·MRᵀ]) — apply the side transforms.
                                const DenseMatrix* src = &bk.m;
                                DenseMatrix t1;
                                if (ML) {
                                    t1 = matmul(*ML, *src);
                                    src = &t1;
                                }
                                DenseMatrix t2;
                                if (MR) {
                                    // (Ψ·MRᵀ)(l, r') = Σ_r Ψ(l,r)·MR(r',r)
                                    t2 = matmul(*src, transpose(*MR));
                                    src = &t2;
                                }
                                val += w * frob(*it->second, *src);
                            }
                    }
                }
        }
    return val;
}

namespace {

// ============================== the grouped sandwich ==============================
//
// One element's sandwich is
//   Σ_{c1',c1,c2',c2} D1(c1',c1)·D2(c2',c2) · Σ_blocks ± tr(Ψ'ᵀ · O_S · Ψ · O_Cᵀ)
// with one stored operator per side. Elements that share the SHARED-side operator and the dot
// quadruple share everything but the final contraction:
//
//   T[(s',c)] = Σ_s  O_S[(s',s)] · Ψ[(s,c)]           apply the shared-side operator
//   W[(c',c)] = Σ_s' ±Ψ'[(s',c')]ᵀ · T[(s',c)]        reduce the shared index away (± = its parity)
//   value    += w · Σ_{(c',c)} ± ⟨ O_C[(c',c)] , W[(c',c)] ⟩
//
// The last line is the identity ⟨A, B·Cᵀ⟩ = ⟨C, AᵀB⟩: the contracted-side operator never touches
// the wavefunction, and W carries the contracted side's sectors only — a small fraction of Ψ. So
// the wavefunction is traversed once per GROUP instead of once per element, and the element count
// enters only through the small contraction. The number of groups is set by the number of distinct
// operators on the shared side, which is why the caller picks the side with fewer of them.
//
// `rowShared` selects which index of a Ψ block is the shared one, so the same evaluator serves
// both orientations; only the transpose flags and the sector lists differ.

// A stored side operator resolved once per bond: `resolve_side` materializes transposes and pulls
// region-resident single operators to the host, neither of which may happen per element.
class SideCache {
public:
    explicit SideCache(const RenormBlock& x) : x_(x) {}
    // Stable id for the side operator of `v`; -1 means structurally zero (the element vanishes).
    int id(const std::vector<ElemOp>& v) {
        std::array<int, 2> key{-1, -1};
        for (std::size_t i = 0; i < v.size() && i < 2; ++i)
            key[i] = v[i].orb * 4 + v[i].spin * 2 + (v[i].dag ? 1 : 0);
        const auto it = ids_.find(key);
        if (it != ids_.end())
            return it->second;
        const SideView vw = resolve_side_view(x_, v);
        int r = -1;
        if (!vw.zero) {
            view_.push_back(vw);
            host_.emplace_back();
            r = static_cast<int>(view_.size()) - 1;
        }
        ids_.emplace(key, r);
        return r;
    }
    const SideView& view(int i) const { return view_[static_cast<std::size_t>(i)]; }
    double sign(int i) const { return view_[static_cast<std::size_t>(i)].sign; }
    int size() const { return static_cast<int>(view_.size()); }
    // Host values for every resolved view, materialized once (a region fetch per stubbed
    // single-orbital operator). Must run before the host evaluator's parallel loop.
    void materialize_all() {
        for (std::size_t i = 0; i < view_.size(); ++i) {
            if (host_[i])
                continue;
            host_[i] = std::make_unique<SideOp>(materialize(view_[i]));
            if (host_[i]->fetched) {
                fetched_ += 1.0;
                fetched_doubles_ += static_cast<double>(host_[i]->fetched);
            }
        }
    }
    const SideOp& host(int i) const { return *host_[static_cast<std::size_t>(i)]; }
    double fetched() const { return fetched_; }
    double fetched_doubles() const { return fetched_doubles_; }

private:
    const RenormBlock& x_;
    std::map<std::array<int, 2>, int> ids_;
    std::vector<SideView> view_;
    std::vector<std::unique_ptr<SideOp>> host_; // stable: SideOp::op may point at SideOp::own
    double fetched_ = 0.0, fetched_doubles_ = 0.0;
};

// One orientation of the bond: the wavefunction's blocks with their sector indices resolved once,
// plus which index is shared and which is contracted.
struct BondView {
    const std::vector<SecRange>* ssec = nullptr;
    const std::vector<SecRange>* csec = nullptr;
    bool rowShared = true;
    int nS = 0, nC = 0;
    struct Blk {
        int s, c;
        const double* m;
    };
    std::array<std::vector<Blk>, 16> blk; // per dot combination c1*4+c2
    int slen(int i) const { return (*ssec)[static_cast<std::size_t>(i)].len; }
    int clen(int i) const { return (*csec)[static_cast<std::size_t>(i)].len; }
    double spar(int i) const { return ((*ssec)[static_cast<std::size_t>(i)].q.n & 1) ? -1.0 : 1.0; }
    double cpar(int i) const { return ((*csec)[static_cast<std::size_t>(i)].q.n & 1) ? -1.0 : 1.0; }
};

BondView make_view(const DotBlockVec& psi,
                   const std::vector<SecRange>& Ls,
                   const std::vector<SecRange>& Rs,
                   bool rowShared) {
    BondView v;
    v.ssec = rowShared ? &Ls : &Rs;
    v.csec = rowShared ? &Rs : &Ls;
    v.rowShared = rowShared;
    v.nS = static_cast<int>(v.ssec->size());
    v.nC = static_cast<int>(v.csec->size());
    std::map<int, int> lof, rof; // start offset → sector index, once per bond (not per element)
    for (int i = 0; i < static_cast<int>(Ls.size()); ++i)
        lof[Ls[static_cast<std::size_t>(i)].start] = i;
    for (int i = 0; i < static_cast<int>(Rs.size()); ++i)
        rof[Rs[static_cast<std::size_t>(i)].start] = i;
    for (std::size_t cc = 0; cc < static_cast<std::size_t>(n_dot_pairs()); ++cc)
        for (const BlockVec::Blk& bk : psi.blk[cc].blocks) {
            const auto li = lof.find(bk.r0), ri = rof.find(bk.c0);
            if (li == lof.end() || ri == rof.end())
                throw std::runtime_error("rdm: wavefunction block outside the block's sectors");
            v.blk[cc].push_back(
                {rowShared ? li->second : ri->second, rowShared ? ri->second : li->second, bk.m.data().data()});
        }
    return v;
}

// One group's work and the elements waiting on it.
struct SandGroup {
    int sid = -1; // shared-side operator (SideCache id)
    int quad = 0; // ((c1'·4 + c1)·4 + c2')·4 + c2
    int kS = 0;   // shared-side residual parity
    int d0 = 0, d1 = 0;
};
struct SandDemand {
    int elem = 0;
    int cid = -1; // contracted-side operator (SideCache id)
    int kC = 0;
    double w = 0.0; // the dot-matrix weight; the element's sign and norm are applied once
};

// Per-thread scratch for T and W, reused across groups (the buffers keep their capacity).
struct GroupScratch {
    struct Ent {
        const double* p = nullptr; // read pointer (a wavefunction block for an identity operator)
        double* w = nullptr;       // writable buffer, null for a reference
        int rows = 0, cols = 0;
        bool filled = false;
    };
    std::vector<int> tat, wat;
    std::vector<int> ttouch, wtouch;
    std::vector<Ent> tent, went;
    std::vector<std::vector<double>> buf;
    std::size_t nbuf = 0;

    double* alloc(int n) {
        if (nbuf == buf.size())
            buf.emplace_back();
        std::vector<double>& v = buf[nbuf++];
        v.resize(static_cast<std::size_t>(n)); // not zeroed: the first product writes with beta=0
        return v.data();
    }
    void reset(int nS, int nC) {
        if (tat.size() != static_cast<std::size_t>(nS) * nC)
            tat.assign(static_cast<std::size_t>(nS) * nC, -1);
        else
            for (const int i : ttouch)
                tat[static_cast<std::size_t>(i)] = -1;
        if (wat.size() != static_cast<std::size_t>(nC) * nC)
            wat.assign(static_cast<std::size_t>(nC) * nC, -1);
        else
            for (const int i : wtouch)
                wat[static_cast<std::size_t>(i)] = -1;
        ttouch.clear();
        wtouch.clear();
        tent.clear();
        went.clear();
        nbuf = 0;
    }
};

// Colour band of the second stage: the W products read the T blocks the first stage writes, and
// colours run in ascending order, so this band is what orders the two stages (see the batch).
constexpr int kStageW = 1 << 20;

// One device call's worth of groups: the operand pool, the residual and output blocks, the
// products, the reductions that fold W's parity halves, and the traces waiting on the outputs.
struct DeviceBatch {
    std::vector<const double*> op;
    std::vector<int> op_size, res_size, out_size;
    std::size_t res_doubles = 0, wtot = 0;
    std::vector<ResidentGemm> gemms;
    std::vector<ResidentRed> reds;
    std::vector<std::array<long, 5>> keep;
    std::vector<std::array<long, 3>> dots;
    std::vector<int> dotbeg, dotdem;
    std::vector<double> dotw;
    std::vector<char> dottr;
    std::vector<const double*> dotop;
};
using DevResolve = std::function<const double*(const double*, bool*)>;

// Build one batch: groups join from `gi` on until the residual budget is passed (a group always
// joins whole). Returns false when an operand has no device copy anywhere.
bool build_device_batch(const BondView& V,
                        const SideCache& scache,
                        const SideCache& ccache,
                        const std::vector<SandGroup>& groups,
                        const std::vector<SandDemand>& dem,
                        std::size_t& gi,
                        std::size_t budget,
                        const DevResolve& dev_of,
                        DeviceBatch& bt) {
    std::vector<const double*> op; // op pool: host pointers, resolved through the ctx chain
    std::vector<int> op_size;
    std::unordered_map<const double*, int> opidx;
    auto op_id = [&](const double* h, int n) {
        const auto it = opidx.find(h);
        if (it != opidx.end())
            return it->second;
        const int id = static_cast<int>(op.size());
        op.push_back(h);
        op_size.push_back(n);
        opidx.emplace(h, id);
        return id;
    };
    std::vector<int> res_size, out_size;
    std::size_t res_doubles = 0; // the batch's real residual footprint, not an estimate: W
                                 // lives on the CONTRACTED side, so at a bond whose shared
                                 // side is short a W block dwarfs the wavefunction blocks
                                 // that produce it, and any estimate from Ψ is far too low.
    auto res_new = [&](int n) {
        const int id = static_cast<int>(res_size.size());
        res_size.push_back(n);
        res_doubles += static_cast<std::size_t>(n);
        return id;
    };
    std::vector<ResidentGemm> gemms;
    std::vector<ResidentRed> reds;
    std::vector<std::array<long, 5>> keep;
    // one trace per (demand, output block): {region offset, rows, cols}; the demand owns a
    // contiguous range, so its sum is sequential and reproducible
    std::vector<std::array<long, 3>> dots;
    std::vector<int> dotbeg;
    std::vector<double> dotw;
    std::vector<char> dottr;
    std::vector<const double*> dotop;
    std::vector<int> dotdem; // demand index in `dem` per output slot
    std::size_t wtot = 0;
    while (gi < groups.size()) {
        const SandGroup& g = groups[gi];
        ++gi; // this group joins the batch (or is skipped below)
        const int c1p = (g.quad >> 6) & 3, c1 = (g.quad >> 4) & 3;
        const int c2p = (g.quad >> 2) & 3, c2 = g.quad & 3;
        const std::vector<BondView::Blk>& kb = V.blk[static_cast<std::size_t>(c1 * 4 + c2)];
        const std::vector<BondView::Blk>& bb = V.blk[static_cast<std::size_t>(c1p * 4 + c2p)];
        if (kb.empty() || bb.empty())
            continue;
        const SideView& S = scache.view(g.sid);

        // T[(s',c)]: an identity operator references the wavefunction block in the op pool.
        std::vector<int> tat(static_cast<std::size_t>(V.nS) * V.nC, -1);
        std::vector<std::array<int, 4>> tent; // {pool, index, rows, cols}
        std::vector<int> tcolor;              // accumulation order into each T block
        for (const BondView::Blk& k : kb) {
            const int ns = V.slen(k.s), nc = V.clen(k.c);
            if (!S.src) {
                const int key = k.s * V.nC + k.c;
                if (tat[static_cast<std::size_t>(key)] >= 0)
                    continue;
                tat[static_cast<std::size_t>(key)] = static_cast<int>(tent.size());
                tent.push_back({0, op_id(k.m, ns * nc), V.rowShared ? ns : nc, V.rowShared ? nc : ns});
                tcolor.push_back(0);
                continue;
            }
            for (int o = 0; o < S.src->nblocks(); ++o) {
                if (S.ket(o) != k.s)
                    continue;
                const int sp = S.bra(o), nsp = V.slen(sp);
                const int key = sp * V.nC + k.c;
                int ei = tat[static_cast<std::size_t>(key)];
                const int rows = V.rowShared ? nsp : nc, cols = V.rowShared ? nc : nsp;
                bool first = false;
                if (ei < 0) {
                    ei = static_cast<int>(tent.size());
                    tat[static_cast<std::size_t>(key)] = ei;
                    tent.push_back({1, res_new(rows * cols), rows, cols});
                    tcolor.push_back(0);
                    first = true;
                }
                const DenseMatrix& sb = S.src->blk[static_cast<std::size_t>(o)];
                bool str = false;
                if (!dev_of(sb.data().data(), &str))
                    return false;             // operand not on the device
                const bool stt = str != S.tr; // storage orientation XOR the element's view
                const int sid = op_id(sb.data().data(), nsp * ns);
                const int pid = op_id(k.m, ns * nc);
                ResidentGemm gm;
                gm.beta = first ? 0.0 : 1.0;
                gm.color = first ? 0 : ++tcolor[static_cast<std::size_t>(ei)];
                gm.c_idx = tent[static_cast<std::size_t>(ei)][1];
                if (V.rowShared) { // T(nsp×nc) = S(nsp×ns)·Ψ(ns×nc)
                    gm.a_pool = 0;
                    gm.a_idx = sid;
                    gm.transA = stt;
                    gm.b_pool = 0;
                    gm.b_idx = pid;
                    gm.transB = false;
                    gm.m = nsp;
                    gm.n = nc;
                    gm.k = ns;
                }
                else { // T(nc×nsp) = Ψ(nc×ns)·S(nsp×ns)ᵀ
                    gm.a_pool = 0;
                    gm.a_idx = pid;
                    gm.transA = false;
                    gm.b_pool = 0;
                    gm.b_idx = sid;
                    gm.transB = !stt;
                    gm.m = nc;
                    gm.n = nsp;
                    gm.k = ns;
                }
                gemms.push_back(gm);
            }
        }
        if (tent.empty())
            continue;

        // W[(c',c)] per shared-side parity, folded into one output block by the reduction.
        // The colours of the W products sit in a HIGHER band than the T products': colours run
        // in ascending order, so that band is what orders the second stage after the first.
        // Equal colours are one batched call with no internal ordering, and a W product reads
        // the T block a T product writes.
        std::vector<int> wat(static_cast<std::size_t>(V.nC) * V.nC * 2, -1);
        std::vector<int> oat(static_cast<std::size_t>(V.nC) * V.nC, -1);
        std::vector<int> wcolor(static_cast<std::size_t>(V.nC) * V.nC * 2, 0);
        for (const BondView::Blk& p : bb) {
            const int nsp = V.slen(p.s), ncp = V.clen(p.c);
            const int par = (*V.ssec)[static_cast<std::size_t>(p.s)].q.n & 1;
            for (int c = 0; c < V.nC; ++c) {
                const int ti = tat[static_cast<std::size_t>(p.s * V.nC + c)];
                if (ti < 0)
                    continue;
                const std::array<int, 4>& t = tent[static_cast<std::size_t>(ti)];
                const int nc = V.clen(c);
                const int okey = p.c * V.nC + c;
                const int wkey = okey * 2 + par;
                int wi = wat[static_cast<std::size_t>(wkey)];
                bool first = false;
                if (wi < 0) {
                    wi = res_new(ncp * nc);
                    wat[static_cast<std::size_t>(wkey)] = wi;
                    first = true;
                    if (oat[static_cast<std::size_t>(okey)] < 0) { // one folded output per pair
                        oat[static_cast<std::size_t>(okey)] = static_cast<int>(out_size.size());
                        keep.push_back({static_cast<long>(out_size.size()), static_cast<long>(wtot), 1, 0, 0});
                        out_size.push_back(ncp * nc);
                        wtot += static_cast<std::size_t>(ncp) * nc;
                    }
                    ResidentRed rd;
                    rd.res_src = wi;
                    rd.src_pool = 1;
                    rd.out_idx = oat[static_cast<std::size_t>(okey)];
                    rd.weight = (par && g.kS) ? -1.0 : 1.0;
                    rd.rows = ncp;
                    rd.cols = nc;
                    reds.push_back(rd);
                }
                ResidentGemm gm;
                gm.beta = first ? 0.0 : 1.0;
                gm.color = kStageW + (first ? 0 : ++wcolor[static_cast<std::size_t>(wkey)]);
                gm.c_idx = wi;
                if (V.rowShared) { // W(ncp×nc) += Ψ'(nsp×ncp)ᵀ·T(nsp×nc)
                    gm.a_pool = 0;
                    gm.a_idx = op_id(p.m, nsp * ncp);
                    gm.transA = true;
                    gm.b_pool = t[0];
                    gm.b_idx = t[1];
                    gm.transB = false;
                }
                else { // W(ncp×nc) += Ψ'(ncp×nsp)·T(nc×nsp)ᵀ
                    gm.a_pool = 0;
                    gm.a_idx = op_id(p.m, ncp * nsp);
                    gm.transA = false;
                    gm.b_pool = t[0];
                    gm.b_idx = t[1];
                    gm.transB = true;
                }
                gm.m = ncp;
                gm.n = nc;
                gm.k = nsp;
                gemms.push_back(gm);
            }
        }

        // the small traces: one dot per (demand, output block)
        for (int d = g.d0; d < g.d1; ++d) {
            const SandDemand& dd = dem[static_cast<std::size_t>(d)];
            const SideView& C = ccache.view(dd.cid);
            const int dot0 = static_cast<int>(dots.size());
            bool any = false;
            if (!C.src) {
                for (int c = 0; c < V.nC; ++c) {
                    const int oi = oat[static_cast<std::size_t>(c * V.nC + c)];
                    if (oi < 0)
                        continue;
                    dots.push_back({keep[static_cast<std::size_t>(oi)][1], V.clen(c), V.clen(c)});
                    dotop.push_back(nullptr);
                    dottr.push_back(0);
                    dotw.push_back(dd.w * (dd.kC ? V.cpar(c) : 1.0));
                    any = true;
                }
            }
            else {
                for (int o = 0; o < C.src->nblocks(); ++o) {
                    const int cp = C.bra(o), c = C.ket(o);
                    const int oi = oat[static_cast<std::size_t>(cp * V.nC + c)];
                    if (oi < 0)
                        continue;
                    const DenseMatrix& ob = C.src->blk[static_cast<std::size_t>(o)];
                    bool otr = false;
                    const double* od = dev_of(ob.data().data(), &otr);
                    if (!od)
                        return false;
                    const bool ott = otr != C.tr;
                    dots.push_back({keep[static_cast<std::size_t>(oi)][1], V.clen(cp), V.clen(c)});
                    dotop.push_back(od);
                    dottr.push_back(ott ? 1 : 0);
                    dotw.push_back(dd.w * (dd.kC ? V.cpar(cp) : 1.0));
                    any = true;
                }
            }
            if (any) {
                dotbeg.push_back(dot0);
                dotdem.push_back(d);
            }
        }
        if ((res_doubles + wtot) * sizeof(double) > budget)
            break;
    }
    dotbeg.push_back(static_cast<int>(dots.size())); // the last demand's end
    bt.op = std::move(op);
    bt.op_size = std::move(op_size);
    bt.res_size = std::move(res_size);
    bt.out_size = std::move(out_size);
    bt.res_doubles = res_doubles;
    bt.wtot = wtot;
    bt.gemms = std::move(gemms);
    bt.reds = std::move(reds);
    bt.keep = std::move(keep);
    bt.dots = std::move(dots);
    bt.dotbeg = std::move(dotbeg);
    bt.dotdem = std::move(dotdem);
    bt.dotw = std::move(dotw);
    bt.dottr = std::move(dottr);
    bt.dotop = std::move(dotop);
    return true;
}

// Run one batch: the products and reductions in one device call, the folded outputs landing in
// a zeroed region, the traces read from there, and only the per-demand scalars come back.
void run_device_batch(const DeviceBatch& bt, const GpuBondCtx& ctx, std::vector<double>& dval) {
    // The folded outputs land straight in a zeroed region (no staging, no download), and the
    // traces read them there.
    GpuBondCtx wreg;
    wreg.alloc_resident(bt.wtot);
    std::vector<std::vector<double>> out;
    gpu_resident_batched_gemm(bt.op,
                              bt.op_size,
                              bt.res_size,
                              bt.gemms,
                              out,
                              bt.out_size,
                              bt.reds,
                              &ctx,
                              {},
                              wreg.resident_base(),
                              bt.keep,
                              /*keep_only=*/true);
    std::vector<double> vals(bt.dotdem.size(), 0.0);
    gpu_block_dots(wreg.resident_base(), bt.dotop, bt.dots, bt.dotw, bt.dottr, bt.dotbeg, vals);
    for (std::size_t i = 0; i < bt.dotdem.size(); ++i)
        dval[static_cast<std::size_t>(bt.dotdem[i])] = vals[i];
}

// Device execution of the same groups. The wavefunction is uploaded once per bond and referenced,
// the shared-side operators resolve in their own device regions, T and W are batched products in
// the resident pool, and the small traces run as one reduction per batch — so nothing but the
// per-demand scalars crosses the link. Returns false when the path is off or the device is absent,
// and the caller then runs the host evaluator (the reference for this path).
bool rdm_groups_device(bool device,
                       const BondView& V,
                       const SideCache& scache,
                       const SideCache& ccache,
                       const std::vector<SandGroup>& groups,
                       const std::vector<SandDemand>& dem,
                       std::vector<double>& dval) {
    if (!device || groups.empty())
        return false;
    if (gpu_total_vram_bytes() == 0)
        return false; // no CUDA device in this build or on this host
    CProfScope _rd("measure/rdm-device");

    // ---- one context per bond: the wavefunction blocks plus any operator whose values live only
    // on the host (an A/B share hydrated in place). Everything else resolves in the cre/des or A/B
    // region through the chain's static fallback.
    GpuBondCtx ctx;
    std::vector<const double*> up;
    std::vector<int> upsz;
    for (std::size_t cc = 0; cc < 16; ++cc)
        for (const BondView::Blk& bk : V.blk[cc]) {
            up.push_back(bk.m);
            upsz.push_back(V.slen(bk.s) * V.clen(bk.c));
        }
    // An operator whose values live in a device region (the distributed cre/des, the frozen A/B
    // window) is referenced there. One that is full on the host is uploaded with the wavefunction;
    // a STUB that no region resolves has no values anywhere, so the caller must run the host path.
    bool resolved = true;
    auto want_device = [&](const SideView& vw) {
        if (!vw.src)
            return;
        for (int o = 0; o < vw.src->nblocks(); ++o) {
            const DenseMatrix& m = vw.src->blk[static_cast<std::size_t>(o)];
            if (m.data().empty())
                continue;
            const double* h = m.data().data();
            if (compop_cd_lookup(h) || compop_ab_lookup(h))
                continue;
            if (vw.src->shell()) {
                resolved = false;
                return;
            }
            up.push_back(h);
            upsz.push_back(static_cast<int>(m.data().size()));
        }
    };
    for (int i = 0; i < scache.size(); ++i)
        want_device(scache.view(i));
    for (int i = 0; i < ccache.size(); ++i)
        want_device(ccache.view(i));
    if (!resolved)
        return false;
    // Fits it must: the wavefunction plus any host-resident operator has to sit beside the
    // per-bond regions, and a failed allocation here would take a whole cluster run with it. The
    // host evaluator is always able to run instead.
    std::size_t need = 0;
    for (const int n : upsz)
        need += static_cast<std::size_t>(n);
    const std::size_t free_b = gpu_free_vram_bytes();
    const std::size_t budget = compop_cfg().rdm_batch_mb > 0
                                   ? static_cast<std::size_t>(compop_cfg().rdm_batch_mb) << 20
                                   : std::max<std::size_t>(64u << 20, std::min<std::size_t>(1u << 30, free_b / 4));
    if ((need * sizeof(double) + 2 * budget) * 4 > free_b * 3)
        return false;
    ctx.add(up, upsz);
    ctx.ensure_uploaded();
    auto dev_of = [&](const double* h, bool* tr) -> const double* {
        const double* d = ctx.device(h, tr);
        if (!d)
            d = compop_cd_lookup(h, tr);
        if (!d)
            d = compop_ab_lookup(h, tr);
        return d;
    };

    // ---- batch the groups under a residual budget: one device call per batch, never one per
    // group (a plan issued in thousands of small calls is dominated by its own launches).
    std::size_t gi = 0;
    while (gi < groups.size()) {
        DeviceBatch bt;
        if (!build_device_batch(V, scache, ccache, groups, dem, gi, budget, dev_of, bt))
            return false;
        if (bt.gemms.empty())
            continue;
        // Last resort: a single group whose residuals dwarf the card. The host evaluator is the
        // reference and always able to run, so hand the whole bond over rather than fail an
        // allocation in the middle of a cluster run.
        if ((bt.res_doubles + bt.wtot) * sizeof(double) * 4 > free_b * 3)
            return false;
        run_device_batch(bt, ctx, dval);
    }
    return true;
}

// Evaluate one group: build T, reduce to W, then contract each waiting element's operator.
void eval_group(const BondView& V,
                const SideOp& Sop,
                const SandGroup& g,
                const std::vector<SandDemand>& dem,
                const SideCache& ccache,
                std::vector<double>& dval,
                GroupScratch& sc) {
    const int c1p = (g.quad >> 6) & 3, c1 = (g.quad >> 4) & 3;
    const int c2p = (g.quad >> 2) & 3, c2 = g.quad & 3;
    const std::vector<BondView::Blk>& kb = V.blk[static_cast<std::size_t>(c1 * 4 + c2)];
    const std::vector<BondView::Blk>& bb = V.blk[static_cast<std::size_t>(c1p * 4 + c2p)];
    if (kb.empty() || bb.empty())
        return;
    const BlockSparseOp* S = Sop.get();
    sc.reset(V.nS, V.nC);

    // ---- T[(s',c)] = Σ_s O_S[(s',s)]·Ψ[(s,c)]; an identity operator REFERENCES Ψ (no copy).
    for (const BondView::Blk& k : kb) {
        const int ns = V.slen(k.s), nc = V.clen(k.c);
        if (!S) {
            const int key = k.s * V.nC + k.c;
            if (sc.tat[static_cast<std::size_t>(key)] >= 0)
                continue;
            sc.tat[static_cast<std::size_t>(key)] = static_cast<int>(sc.tent.size());
            sc.ttouch.push_back(key);
            GroupScratch::Ent e;
            e.p = k.m;
            e.rows = V.rowShared ? ns : nc;
            e.cols = V.rowShared ? nc : ns;
            e.filled = true;
            sc.tent.push_back(e);
            continue;
        }
        for (int o = 0; o < S->nblocks(); ++o) {
            if (S->ket[o] != k.s)
                continue;
            const int sp = S->bra[o], nsp = V.slen(sp);
            const int key = sp * V.nC + k.c;
            int ei = sc.tat[static_cast<std::size_t>(key)];
            if (ei < 0) {
                ei = static_cast<int>(sc.tent.size());
                sc.tat[static_cast<std::size_t>(key)] = ei;
                sc.ttouch.push_back(key);
                GroupScratch::Ent e;
                e.rows = V.rowShared ? nsp : nc;
                e.cols = V.rowShared ? nc : nsp;
                e.w = sc.alloc(e.rows * e.cols);
                e.p = e.w;
                sc.tent.push_back(e);
            }
            GroupScratch::Ent& e = sc.tent[static_cast<std::size_t>(ei)];
            const double* Sb = S->blk[static_cast<std::size_t>(o)].data().data();
            const double beta = e.filled ? 1.0 : 0.0;
            if (V.rowShared) // T(nsp×nc) = S(nsp×ns)·Ψ(ns×nc)
                gemm_raw(false, false, nsp, nc, ns, 1.0, Sb, ns, k.m, nc, beta, e.w, nc);
            else // T(nc×nsp) = Ψ(nc×ns)·S(nsp×ns)ᵀ
                gemm_raw(false, true, nc, nsp, ns, 1.0, k.m, ns, Sb, ns, beta, e.w, nsp);
            e.filled = true;
        }
    }
    if (sc.tent.empty())
        return;

    // ---- W[(c',c)] = Σ_s' ±Ψ'[(s',c')]ᵀ·T[(s',c)], the ± being the shared side's parity.
    for (const BondView::Blk& p : bb) {
        const int nsp = V.slen(p.s), ncp = V.clen(p.c);
        const double sgn = g.kS ? V.spar(p.s) : 1.0;
        for (int c = 0; c < V.nC; ++c) {
            const int ti = sc.tat[static_cast<std::size_t>(p.s * V.nC + c)];
            if (ti < 0)
                continue;
            const GroupScratch::Ent& t = sc.tent[static_cast<std::size_t>(ti)];
            const int nc = V.clen(c);
            const int key = p.c * V.nC + c;
            int wi = sc.wat[static_cast<std::size_t>(key)];
            if (wi < 0) {
                wi = static_cast<int>(sc.went.size());
                sc.wat[static_cast<std::size_t>(key)] = wi;
                sc.wtouch.push_back(key);
                GroupScratch::Ent e;
                e.rows = ncp;
                e.cols = nc;
                e.w = sc.alloc(ncp * nc);
                e.p = e.w;
                sc.went.push_back(e);
            }
            GroupScratch::Ent& w = sc.went[static_cast<std::size_t>(wi)];
            const double beta = w.filled ? 1.0 : 0.0;
            if (V.rowShared) // W(ncp×nc) += Ψ'(nsp×ncp)ᵀ·T(nsp×nc)
                gemm_raw(true, false, ncp, nc, nsp, sgn, p.m, ncp, t.p, nc, beta, w.w, nc);
            else // W(ncp×nc) += Ψ'(ncp×nsp)·T(nc×nsp)ᵀ
                gemm_raw(false, true, ncp, nc, nsp, sgn, p.m, nsp, t.p, nsp, beta, w.w, nc);
            w.filled = true;
        }
    }

    // ---- contraction: one small trace per waiting element.
    for (int d = g.d0; d < g.d1; ++d) {
        const SandDemand& dd = dem[static_cast<std::size_t>(d)];
        const BlockSparseOp* C = ccache.host(dd.cid).get();
        double v = 0.0;
        if (!C) { // identity: Σ_c ±tr(W[(c,c)])
            for (int c = 0; c < V.nC; ++c) {
                const int wi = sc.wat[static_cast<std::size_t>(c * V.nC + c)];
                if (wi < 0)
                    continue;
                const GroupScratch::Ent& w = sc.went[static_cast<std::size_t>(wi)];
                double tr = 0.0;
                for (int i = 0; i < w.rows; ++i)
                    tr += w.p[static_cast<std::size_t>(i) * w.cols + i];
                v += (dd.kC ? V.cpar(c) : 1.0) * tr;
            }
        }
        else {
            for (int o = 0; o < C->nblocks(); ++o) {
                const int cp = C->bra[o], c = C->ket[o];
                const int wi = sc.wat[static_cast<std::size_t>(cp * V.nC + c)];
                if (wi < 0)
                    continue;
                const GroupScratch::Ent& w = sc.went[static_cast<std::size_t>(wi)];
                const DenseMatrix& ob = C->blk[static_cast<std::size_t>(o)];
                if (ob.rows() != w.rows || ob.cols() != w.cols)
                    throw std::runtime_error("rdm: contracted operator block does not match W");
                const double* a = ob.data().data();
                double f = 0.0;
                const std::size_t n = static_cast<std::size_t>(w.rows) * w.cols;
                for (std::size_t i = 0; i < n; ++i)
                    f += a[i] * w.p[i];
                v += (dd.kC ? V.cpar(cp) : 1.0) * f;
            }
        }
        dval[static_cast<std::size_t>(d)] = dd.w * v;
    }
}

} // namespace

Rdm12::Rdm12(int K, bool device) : K_(K), device_(device) {
    for (auto& g : g1_)
        g.assign(static_cast<std::size_t>(K) * K, 0.0);
    const std::size_t k4 = static_cast<std::size_t>(K) * K * K * K;
    for (auto& g : g2_)
        g.assign(k4, 0.0);
}

void Rdm12::enumerate(const BondContext& bond) {
    const DotBlockVec& psi = bond.psi;
    const RenormBlock& Lb = bond.L;
    const RenormBlock& Rb = bond.R;
    const int b = bond.b;
    const int K = K_;
    // MPI distribution WITHOUT completing any store: the bond assignment min(o[1], K-2) puts
    // at most ONE elementary op (replicated cre/des) on L and at most ONE stored pair op
    // (owned-share A/B) on R — so an element's only owned-share dependence is its R-side pair,
    // and it can be evaluated ENTIRELY on that pair's owner rank. (nL = 2 requires the K-2
    // clamp, which forces the remaining ops onto the dots — never together with an R pair.)
    // Elements touching only replicated data round-robin for load balance; finish() sums the
    // per-rank partial arrays. No cross-rank operator traffic, no completed-store RAM.
    const int np = compop_mpi().size, rank = compop_mpi().rank;
    auto eval_owner = [&](std::initializer_list<std::pair<int, int>> os, long spread) {
        int mu[2];
        int nR = 0;
        for (const auto& [orb, spin] : os)
            if (orb > b + 1) {
                if (nR < 2)
                    mu[nR] = orb * 2 + spin;
                ++nR;
            }
        if (nR == 2)
            return compop_pair_owner(mu[0], mu[1]);
        return static_cast<int>(spread % np);
    };
    // Normalize per bond (as SpinEntropy and PairEntropy do): the walk-transported Ψ loses
    // norm through the truncation at every step — without the 1/⟨Ψ|Ψ⟩ every element measured at
    // a far bond is systematically damped by that bond's accumulated norm loss (non-integer
    // 1-RDM traces, |E| from the reconstruction too small; ~mHa on loosely converged states,
    // catastrophic on unconverged ones). At the retention bond Ψ is normalized ⇒ inv = 1.
    const double n2 = dot(psi, psi);
    if (n2 <= 0.0)
        return;
    const double inv = 1.0 / n2;
    // ---- 1-RDM elements assigned to this bond: ⟨a†_{pσ} a_{qσ}⟩, p ≤ q (hermitian mirror in
    // finish()). Assignment = min(q, K−2) for p ≤ q.
    std::vector<std::array<int, 3>> e1; // (p, q, σ)
    for (int p = 0; p < K; ++p)
        for (int q = p; q < K; ++q) {
            if (std::min(q, K - 2) != b)
                continue;
            for (int s = 0; s < 2; ++s) {
                // 1-RDM elements never carry an R-side pair op (q sits on a dot or clamps to
                // one) — pure round-robin.
                if (eval_owner({{p, s}, {q, s}}, static_cast<long>(p) * K + q) != rank)
                    continue;
                e1.push_back({p, q, s});
            }
        }
    // ---- 2-RDM elements: g2[c][p,q,r,s] = ⟨a†_{pσ} a†_{qτ} a_{rτ} a_{sσ}⟩, computed only for
    // (p,q,r,s) ≤ lexicographic mirror (s,r,q,p).
    std::vector<std::array<int, 5>> e2; // (p, q, r, s, c)
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            for (int r = 0; r < K; ++r)
                for (int s = 0; s < K; ++s) {
                    const std::array<int, 4> idx{p, q, r, s}, mir{s, r, q, p};
                    if (mir < idx)
                        continue;
                    std::array<int, 4> o{p, q, r, s};
                    std::sort(o.begin(), o.end());
                    if (std::min(o[1], K - 2) != b)
                        continue;
                    for (int c = 0; c < 3; ++c) {
                        const int sig = (c == 2) ? 1 : 0, tau = (c == 0) ? 0 : 1;
                        const long spread = ((static_cast<long>(p) * K + q) * K + r) * K + s + c;
                        if (eval_owner({{p, sig}, {q, tau}, {r, tau}, {s, sig}}, spread) != rank)
                            continue;
                        e2.push_back({p, q, r, s, c});
                    }
                }

    // ---- Group the elements and evaluate group by group (see the grouped sandwich above): one
    // wavefunction traversal per (shared-side operator, dot quadruple) instead of one per element.
    SideCache lc(Lb), rc(Rb);
    struct ElemRec {
        int kL, kR;
        double sign;
        double* dst;
        std::array<ElemOp, 4> ops{}; // kept for the reference cross-check (no allocation)
        int nops = 0;
    };
    const bool verify = compop_cfg().rdm_verify;
    std::vector<ElemRec> elems;
    struct RawDemand {
        int elem, quad, lid, rid;
        double w;
    };
    std::vector<RawDemand> raw;
    elems.reserve(e1.size() + e2.size());
    raw.reserve(8 * (e1.size() + e2.size()));
    auto add_element = [&](const std::vector<ElemOp>& ops, double* dst) {
        const ElemFact f = factor_element(ops, b);
        const int lid = lc.id(f.loc[0]);
        const int rid = lid < 0 ? -1 : rc.id(f.loc[3]);
        if (lid < 0 || rid < 0) { // structurally forbidden: the element is zero
            *dst = 0.0;
            return;
        }
        const int ei = static_cast<int>(elems.size());
        ElemRec er;
        er.kL = f.k[0];
        er.kR = f.k[3];
        er.sign = f.sign * lc.sign(lid) * rc.sign(rid);
        er.dst = dst;
        er.nops = static_cast<int>(ops.size());
        for (std::size_t j = 0; j < ops.size() && j < 4; ++j)
            er.ops[j] = ops[j];
        elems.push_back(er);
        for (int c1p = 0; c1p < 4; ++c1p)
            for (int c1 = 0; c1 < 4; ++c1) {
                const double w1 = f.D1(c1p, c1);
                if (w1 == 0.0)
                    continue;
                for (int c2p = 0; c2p < 4; ++c2p)
                    for (int c2 = 0; c2 < 4; ++c2) {
                        const double w = w1 * f.D2(c2p, c2);
                        if (w == 0.0)
                            continue;
                        raw.push_back({ei, ((c1p * 4 + c1) * 4 + c2p) * 4 + c2, lid, rid, w});
                    }
            }
    };
    for (const std::array<int, 3>& el : e1) {
        const int p = el[0], q = el[1], sp = el[2];
        add_element({{p, sp, true}, {q, sp, false}},
                    g1_[static_cast<std::size_t>(sp)].data() + static_cast<std::size_t>(p) * K + q);
    }
    for (const std::array<int, 5>& el : e2) {
        const int p = el[0], q = el[1], r = el[2], s = el[3], c = el[4];
        const int sig = (c == 2) ? 1 : 0; // σ: αα/αβ → α, ββ → β
        const int tau = (c == 0) ? 0 : 1; // τ: αα → α, αβ/ββ → β
        add_element({{p, sig, true}, {q, tau, true}, {r, tau, false}, {s, sig, false}},
                    g2_[static_cast<std::size_t>(c)].data() + ((static_cast<std::size_t>(p) * K + q) * K + r) * K + s);
    }
    if (raw.empty())
        return;

    // Orientation: group by the side with fewer distinct operators. At the left end of the chain
    // that is the system block, at the right end the environment, and the group count follows the
    // smaller of the two instead of always the system's 4·b operators.
    const bool rowShared = lc.size() <= rc.size();
    SideCache& scache = rowShared ? lc : rc;
    SideCache& ccache = rowShared ? rc : lc;
    std::vector<int> ord(raw.size());
    std::vector<long long> gkey(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const ElemRec& e = elems[static_cast<std::size_t>(raw[i].elem)];
        const int sid = rowShared ? raw[i].lid : raw[i].rid;
        const int kS = rowShared ? e.kL : e.kR;
        gkey[i] = (static_cast<long long>(sid) * 256 + raw[i].quad) * 2 + kS;
        ord[i] = static_cast<int>(i);
    }
    std::sort(ord.begin(), ord.end(), [&](int a, int c) { return gkey[a] < gkey[c]; });
    std::vector<SandDemand> dem(raw.size());
    std::vector<SandGroup> groups;
    for (std::size_t i = 0; i < ord.size(); ++i) {
        const RawDemand& rd = raw[static_cast<std::size_t>(ord[i])];
        const ElemRec& e = elems[static_cast<std::size_t>(rd.elem)];
        dem[i] = {rd.elem, rowShared ? rd.rid : rd.lid, rowShared ? e.kR : e.kL, rd.w};
        if (i == 0 || gkey[static_cast<std::size_t>(ord[i])] != gkey[static_cast<std::size_t>(ord[i - 1])]) {
            if (!groups.empty())
                groups.back().d1 = static_cast<int>(i);
            SandGroup g;
            g.sid = rowShared ? rd.lid : rd.rid;
            g.quad = rd.quad;
            g.kS = rowShared ? e.kL : e.kR;
            g.d0 = static_cast<int>(i);
            groups.push_back(g);
        }
    }
    groups.back().d1 = static_cast<int>(ord.size());
    group_n_ += static_cast<double>(groups.size());
    demand_n_ += static_cast<double>(dem.size());

    const BondView V = make_view(psi, Lb.secs, Rb.secs, rowShared);
    std::vector<double> dval(dem.size(), 0.0);
    const bool on_device = rdm_groups_device(device_, V, scache, ccache, groups, dem, dval);
    if (!on_device) {
        const int nt = omp_get_max_threads();
        // Host values are needed now: one region fetch per stubbed single-orbital operator, once
        // per bond, before the threads start.
        scache.materialize_all();
        ccache.materialize_all();
        std::vector<GroupScratch> sc(static_cast<std::size_t>(nt));
        blas_set_threads(1); // the products are per group; the threads are over groups
#pragma omp parallel for schedule(dynamic, 1)
        for (long gi = 0; gi < static_cast<long>(groups.size()); ++gi)
            eval_group(V,
                       scache.host(groups[static_cast<std::size_t>(gi)].sid),
                       groups[static_cast<std::size_t>(gi)],
                       dem,
                       ccache,
                       dval,
                       sc[static_cast<std::size_t>(omp_get_thread_num())]);
        blas_set_threads(nt);
    }

    if (prof_level() >= 3) // rank-0 quantity, and no collective here — see finish()
        std::fprintf(stderr,
                     "    [rdm] b=%d: %zu groups · %zu demands · %s · shared side %s\n",
                     b,
                     groups.size(),
                     dem.size(),
                     on_device ? "device" : "host",
                     rowShared ? "system" : "environment");
    fetch_n_ += lc.fetched() + rc.fetched(); // zero on the device path (nothing is pulled over)
    fetch_doubles_ += lc.fetched_doubles() + rc.fetched_doubles();

    // One element's value is the sum of its demands, times its reordering sign and the norm.
    std::vector<double> val(elems.size(), 0.0);
    for (std::size_t i = 0; i < dem.size(); ++i)
        val[static_cast<std::size_t>(dem[i].elem)] += dval[i];
    for (std::size_t i = 0; i < elems.size(); ++i)
        *elems[i].dst = inv * elems[i].sign * val[i];

    // Element-for-element cross-check against the per-element reference evaluation. The grouped
    // path rearranges the same sums, so the two must agree to round-off; a structural mistake in
    // the grouping shows up here and nowhere else (the aggregate gates are far coarser).
    if (verify) {
        double mx = 0.0, ref_mx = 0.0;
        // Serial on purpose: the reference resolves its own operators, and a region fetch bounces
        // through one shared pinned buffer (compop_cd_fetch_host is single-threaded by contract).
        for (long i = 0; i < static_cast<long>(elems.size()); ++i) {
            const ElemRec& e = elems[static_cast<std::size_t>(i)];
            const std::vector<ElemOp> ops(e.ops.begin(), e.ops.begin() + e.nops);
            const double ref = rdm_eval(ops, psi, Lb, Rb, b, K);
            mx = std::max(mx, std::fabs(ref - e.sign * val[static_cast<std::size_t>(i)]));
            ref_mx = std::max(ref_mx, std::fabs(ref));
        }
        std::fprintf(stderr,
                     "    [rdm-verify] b=%d rank %d: max |grouped - reference| = %.3e over %zu "
                     "elements (max |reference| = %.3e)\n",
                     b,
                     compop_mpi().rank,
                     mx,
                     elems.size(),
                     ref_mx);
        verify_max_ = std::max(verify_max_, mx);
    }
}

void Rdm12::finish() {
    const int K = K_;
    // Multi-rank: sum the per-rank partial element arrays (each element was evaluated on
    // exactly one rank) BEFORE the hermitian mirrors/repack — every rank then holds the full,
    // identical result. Collective; a 1-rank communicator makes these no-ops.
    if (compop_mpi().size > 1) {
        for (auto& g : g1_)
            compop_allreduce_sum(g.data(), g.size());
        for (auto& g : g2_)
            compop_allreduce_sum(g.data(), g.size());
    }
    { // What the pass cost: groups are wavefunction traversals, demands are small traces, and
        // the fetches are the operators pulled out of the device region. The collective is
        // UNCONDITIONAL: the profiling level is a rank-0 quantity (prof_set_level), so gating a
        // collective on it hangs the run.
        double tot[4] = {group_n_, demand_n_, fetch_n_, fetch_doubles_};
        if (compop_mpi().size > 1)
            compop_allreduce_sum(tot, 4);
        if (prof_level() >= 3 && compop_mpi().rank == 0)
            std::fprintf(stderr,
                         "    [rdm] %.0f groups · %.0f demands (%.1f per group) · %.0f operators fetched "
                         "from the device region (%.2f GB) — all ranks\n",
                         tot[0],
                         tot[1],
                         tot[0] > 0 ? tot[1] / tot[0] : 0.0,
                         tot[2],
                         tot[3] * 8 / 1073741824.0);
    }
    // Hermitian mirrors (real wavefunction): g1[p,q] = g1[q,p]; g2[p,q,r,s] = g2[s,r,q,p].
    for (auto& g : g1_)
        for (int p = 0; p < K; ++p)
            for (int q = p + 1; q < K; ++q)
                g[static_cast<std::size_t>(q) * K + p] = g[static_cast<std::size_t>(p) * K + q];
    auto at = [&](std::vector<double>& g, int p, int q, int r, int s) -> double& {
        return g[((static_cast<std::size_t>(p) * K + q) * K + r) * K + s];
    };
    for (auto& g : g2_)
        for (int p = 0; p < K; ++p)
            for (int q = 0; q < K; ++q)
                for (int r = 0; r < K; ++r)
                    for (int s = 0; s < K; ++s) {
                        const std::array<int, 4> idx{p, q, r, s}, mir{s, r, q, p};
                        if (mir < idx)
                            at(g, p, q, r, s) = at(g, s, r, q, p);
                    }

    // ---- Repackage in the pyscf make_rdm12s conventions (see rdm.hpp).
    RdmResults& res = res_;
    res.K = K;
    if (compop_cfg().rdm_verify) { // config: rank-uniform, so the collective is safe to gate on it
        double v = verify_max_;
        if (compop_mpi().size > 1)
            compop_allreduce_max_doubles(&v, 1);
        res.verify_max_dev = v;
    }
    const std::size_t k2 = static_cast<std::size_t>(K) * K, k4 = k2 * k2;
    res.dm1a.assign(k2, 0.0);
    res.dm1b.assign(k2, 0.0);
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q) {
            // pyscf: dm1[p,q] = ⟨a†_q a_p⟩ = g1[q,p]
            res.dm1a[static_cast<std::size_t>(p) * K + q] = g1_[0][static_cast<std::size_t>(q) * K + p];
            res.dm1b[static_cast<std::size_t>(p) * K + q] = g1_[1][static_cast<std::size_t>(q) * K + p];
        }
    res.dm2aa.assign(k4, 0.0);
    res.dm2ab.assign(k4, 0.0);
    res.dm2bb.assign(k4, 0.0);
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            for (int r = 0; r < K; ++r)
                for (int s = 0; s < K; ++s) {
                    // pyscf: dm2[p,q,r,s] = ⟨a†_{pσ} a†_{rτ} a_{sτ} a_{qσ}⟩ = g2[p, r, s, q]
                    const std::size_t o = ((static_cast<std::size_t>(p) * K + q) * K + r) * K + s;
                    res.dm2aa[o] = at(g2_[0], p, r, s, q);
                    res.dm2ab[o] = at(g2_[1], p, r, s, q);
                    res.dm2bb[o] = at(g2_[2], p, r, s, q);
                }
}

void rdm1_spin_traced(const RdmResults& r, double* out) {
    const std::size_t k2 = static_cast<std::size_t>(r.K) * r.K;
    for (std::size_t i = 0; i < k2; ++i)
        out[i] = r.dm1a[i] + r.dm1b[i];
}

void rdm2_spin_traced(const RdmResults& r, double* out) {
    const std::size_t K = static_cast<std::size_t>(r.K), k2 = K * K;
#pragma omp parallel for schedule(static)
    for (long long pq = 0; pq < static_cast<long long>(k2); ++pq)
        for (std::size_t rs = 0; rs < k2; ++rs) {
            const std::size_t o = static_cast<std::size_t>(pq) * k2 + rs, t = rs * k2 + static_cast<std::size_t>(pq);
            out[o] = r.dm2aa[o] + r.dm2bb[o] + r.dm2ab[o] + r.dm2ab[t];
        }
}

// ---- PairEntropy — see rdm.hpp --------------------------------------------------------------

namespace {
// N and parity of the 4 dot states |0⟩,|α⟩,|β⟩,|αβ⟩.
constexpr int kDotN[4] = {0, 1, 1, 2};
inline bool trans_odd(int x, int y) {
    return ((kDotN[x] + kDotN[y]) & 1) != 0;
}
// (N, 2Sz) of a dot state — for the pair-element symmetry screen.
constexpr int kDotSz[4] = {0, 1, -1, 0};

DenseMatrix trans_mat(int x, int y) { // E_xy = |x⟩⟨y|
    DenseMatrix E(4, 4, 0.0);
    E(x, y) = 1.0;
    return E;
}

// Sector-parity diagonal over `secs` (the block-basis (−1)^N — the JW factor of an odd site
// operator joining to the RIGHT of the block).
BlockSparseOp parity_diag(const std::vector<SecRange>& secs, int dim) {
    std::vector<double> d(static_cast<std::size_t>(dim), 1.0);
    for (const SecRange& s : secs)
        if (s.q.n & 1)
            for (int i = 0; i < s.len; ++i)
                d[static_cast<std::size_t>(s.start + i)] = -1.0;
    return bs_diag(d, secs);
}

// The isometry of a chain-end bond: the single-site init block is never decimated, so the mapping
// onto its basis is the identity on the dot.
BlockC edge_isometry() {
    const int nd = n_dot_states();
    DenseMatrix I(nd, nd, 0.0);
    std::vector<SZ> qn;
    for (int a = 0; a < nd; ++a) {
        I(a, a) = 1.0;
        qn.push_back(dot_qn(a));
    }
    return blockc_from_dense(I, qn, /*blockDim=*/1, /*sysSide=*/true);
}
} // namespace

PairEntropy::PairEntropy(int K)
    : K_(K),
      s2_(static_cast<std::size_t>(K) * K, 0.0),
      aux_(static_cast<std::size_t>(K)),
      have_(static_cast<std::size_t>(K), false) {}

void PairEntropy::enumerate(const BondContext& bond) {
    const DotBlockVec& psi = bond.psi;
    const RenormBlock& Lb = bond.L;
    const int b = bond.b;
    // The isometry orbital b is absorbed through: the identity on the dot at b = 0, none at the
    // last bond (no later bond reads the aux set).
    BlockC edge;
    const BlockC* cs_next = nullptr;
    if (b == 0) {
        edge = edge_isometry();
        cs_next = K_ > 2 ? &edge : nullptr;
    }
    else if (b < K_ - 2) {
        cs_next = bond.cs;
    }
    const SiteMats& sm = site_mats();
    const int q = b + 1;
    const double n2 = dot(psi, psi);

    // ---- Every pair (p, q = b+1): q's transitions on the c2 dot (exact); p's on the c1 dot
    // (p == b) or via the renormalized aux transitions (p < b). Cross-factor JW: an odd q-op
    // inserts P on L and c1; normal-ordering it past an odd p-op flips the sign.
    std::vector<int> ps;
    for (int p = 0; p <= b; ++p)
        if (p == b || have_[static_cast<std::size_t>(p)])
            ps.push_back(p);
#pragma omp parallel for schedule(dynamic)
    for (std::size_t ip = 0; ip < ps.size(); ++ip) {
        const int p = ps[ip];
        DenseMatrix rho(16, 16, 0.0);
        for (int A = 0; A < 16; ++A)
            for (int B = A; B < 16; ++B) {
                const int ap = A / 4, aq = A % 4, bp = B / 4, bq = B % 4;
                // (N, Sz) conservation of the traced complement: element vanishes unless the
                // pair quantum numbers match.
                if (kDotN[bp] + kDotN[bq] != kDotN[ap] + kDotN[aq])
                    continue;
                if (kDotSz[bp] + kDotSz[bq] != kDotSz[ap] + kDotSz[aq])
                    continue;
                // ρ[A,B]: base value = the fermionic product ⟨E_{b_p a_p}(p)·E_{b_q a_q}(q)⟩
                // (order p, q). For odd×odd transitions that product is ANTIsymmetric in (A,B);
                // the true pair RDM (mode reordering + partial trace — matches Block2) is its
                // symmetric completion: an extra (−1)^{N(a_p)} (derived against exact
                // diagonalization; exactly one of a_p/b_p is odd, so ρ comes out symmetric).
                const bool op_odd = trans_odd(bp, ap), oq_odd = trans_odd(bq, aq);
                double sgn = (op_odd && oq_odd) ? -1.0 : 1.0;
                if (op_odd && oq_odd && (kDotN[ap] & 1))
                    sgn = -sgn;
                const int kq = oq_odd ? 1 : 0; // P from the q-op on the factors left of c2
                double v = 0.0;
                static const std::vector<SecRange> kNoSecs;
                if (p == b) {
                    DenseMatrix D1 = trans_mat(bp, ap);
                    if (kq)
                        D1 = matmul(sm.P, D1);
                    v = bond_sandwich(psi, Lb.secs, kNoSecs, nullptr, 0, D1, trans_mat(bq, aq), nullptr, 0);
                }
                else {
                    const BlockSparseOp& OL = aux_[static_cast<std::size_t>(p)][static_cast<std::size_t>(bp * 4 + ap)];
                    if (OL.nblocks() > 0) {
                        const DenseMatrix D1 = kq ? sm.P : sm.id;
                        v = bond_sandwich(psi, Lb.secs, kNoSecs, &OL, kq, D1, trans_mat(bq, aq), nullptr, 0);
                    }
                }
                rho(A, B) = sgn * v / n2;
                rho(B, A) = rho(A, B);
            }
        // von-Neumann entropy of the (symmetric, PSD) pair RDM.
        std::vector<double> ev;
        eigh(rho, ev);
        double S = 0.0;
        for (double e : ev)
            if (e > 1e-15)
                S -= e * std::log(e);
        s2_[static_cast<std::size_t>(p) * K_ + q] = S;
        s2_[static_cast<std::size_t>(q) * K_ + p] = S;
    }

    // ---- Absorb orbital b into the aux set: aux ops of p < b are carried through Cs[b]
    // (O_Y = Σ_a C_aᵀ O C_a — the dot is a spectator), orbital b's transitions are created as
    // O_Y = Σ_{a,c} E(a,c)·C_aᵀ·[P_L if odd]·C_c (the site op joins RIGHT of L → JW parity on L).
    if (!cs_next || cs_next->empty())
        return;
    const BlockC& C = *cs_next;
    const BlockSparseOp PL = parity_diag(C.blockSecs, C.blockDim);
    std::vector<BlockSparseOp> ct(4);
    for (int a = 0; a < n_dot_states(); ++a)
        ct[a] = bs_transpose(C.slice[a]);
    std::vector<int> grown;
    for (int p = 0; p < b; ++p)
        if (have_[static_cast<std::size_t>(p)])
            grown.push_back(p);
#pragma omp parallel for schedule(dynamic)
    for (std::size_t ip = 0; ip < grown.size(); ++ip) {
        auto& ops = aux_[static_cast<std::size_t>(grown[ip])];
        for (int t = 0; t < 16; ++t) {
            if (ops[static_cast<std::size_t>(t)].nblocks() == 0)
                continue;
            BlockSparseOp acc;
            for (int a = 0; a < n_dot_states(); ++a) {
                if (C.slice[a].nblocks() == 0)
                    continue;
                bs_axpy(acc, bs_matmul(ct[a], bs_matmul(ops[static_cast<std::size_t>(t)], C.slice[a])), 1.0);
            }
            ops[static_cast<std::size_t>(t)] = std::move(acc);
        }
    }
    { // orbital b's fresh transitions
        auto& ops = aux_[static_cast<std::size_t>(b)];
        for (int x = 0; x < n_dot_states(); ++x)
            for (int y = 0; y < n_dot_states(); ++y) {
                BlockSparseOp acc;
                const bool odd = trans_odd(x, y);
                // E_xy(a,c) = δ_ax δ_cy → single (a,c) = (x,y) term.
                if (C.slice[x].nblocks() && C.slice[y].nblocks()) {
                    const BlockSparseOp rhs = odd ? bs_diag_mul_left(PL, C.slice[y]) : C.slice[y];
                    acc = bs_matmul(ct[x], rhs);
                }
                ops[static_cast<std::size_t>(x * 4 + y)] = std::move(acc);
            }
        have_[static_cast<std::size_t>(b)] = true;
    }
}

} // namespace compop
