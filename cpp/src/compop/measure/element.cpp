// Copyright 2026 Algorithmiq
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The element evaluator: the factorization of an operator string over (L | c1 | c2 | R), the
// per-element sandwich and the grouped sandwich on the host and the device. See element.hpp.
#include "compop/measure/element.hpp"
#include "compop/core/coupled.hpp" // dot_pair / n_dot_states — the centre-site index space

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

#include "compop/algebra/resident_exec.hpp"
#include "compop/backend/device.hpp"
#include "compop/backend/kernels.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/site.hpp"
#include "compop/memory/query.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/cprof.hpp"
#include "element_internal.hpp"

namespace compop {

using namespace measure_detail;

namespace measure_detail {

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

} // namespace measure_detail

int rdm_bond(const std::vector<ElemOp>& ops, int K) {
    std::vector<int> o;
    o.reserve(ops.size());
    for (const ElemOp& e : ops)
        o.push_back(e.orb);
    std::sort(o.begin(), o.end());
    return std::min(o[1], K - 2); // second-smallest orbital → c1 (or dots at the right edge)
}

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
    for (int cc = 0; cc < kDotSlots; ++cc)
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
                        // the output start offset; identity keeps the block's own.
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

namespace measure_detail {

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
    for (std::size_t cc = 0; cc < static_cast<std::size_t>(kDotSlots); ++cc)
        for (const BlockVec::Blk& bk : psi.blk[cc].blocks) {
            const auto li = lof.find(bk.r0), ri = rof.find(bk.c0);
            if (li == lof.end() || ri == rof.end())
                throw std::runtime_error("rdm: wavefunction block outside the block's sectors");
            const int si = rowShared ? li->second : ri->second, ci = rowShared ? ri->second : li->second;
            v.blk[cc].push_back(
                {si,
                 ci,
                 bk.m.data().data(),
                 make_operand_id(make_op_id(local_block_id('P', -1), Fam::Psi, kViewPlain, static_cast<int>(cc)),
                                 si,
                                 ci)});
        }
    return v;
}

namespace {

// Colour band of the second stage: the W products read the T blocks the first stage writes, and
// colours run in ascending order, so this band is what orders the two stages (see the batch).
constexpr int kStageW = 1 << 20;

// One device call's worth of groups: the operand pool, the residual and output blocks, the
// products, the reductions that fold W's parity halves, and the traces waiting on the outputs.
struct DeviceBatch {
    std::vector<OperandHandle> op;
    std::vector<int> res_size, out_size;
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
using DevResolve = std::function<const double*(const OperandHandle&, bool*)>;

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
    std::vector<OperandHandle> op; // op pool, resolved through the ctx chain
    std::unordered_map<const double*, int> opidx;
    auto op_id = [&](const double* h, int n, bool stub = false, const OperandId& oid = {}) {
        const auto it = opidx.find(h);
        if (it != opidx.end())
            return it->second;
        const int id = static_cast<int>(op.size());
        op.push_back({h, n, stub, oid});
        opidx.emplace(h, id);
        return id;
    };
    std::vector<int> res_size, out_size;
    std::size_t res_doubles = 0; // the batch's real residual footprint, not an estimate: W
                                 // lives on the contracted side, so at a bond whose shared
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
                tent.push_back({0, op_id(k.m, ns * nc, false, k.id), V.rowShared ? ns : nc, V.rowShared ? nc : ns});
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
                if (!dev_of(operand_handle(*S.src, o), &str))
                    return false;             // operand not on the device
                const bool stt = str != S.tr; // storage orientation XOR the element's view
                const int sid = op_id(sb.data().data(), nsp * ns, S.src->shell(), operand_id(*S.src, o));
                const int pid = op_id(k.m, ns * nc, false, k.id);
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
        // The colours of the W products sit in a higher band than the T products': colours run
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
                    gm.a_idx = op_id(p.m, nsp * ncp, false, p.id);
                    gm.transA = true;
                    gm.b_pool = t[0];
                    gm.b_idx = t[1];
                    gm.transB = false;
                }
                else { // W(ncp×nc) += Ψ'(ncp×nsp)·T(nc×nsp)ᵀ
                    gm.a_pool = 0;
                    gm.a_idx = op_id(p.m, ncp * nsp, false, p.id);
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
                    bool otr = false;
                    const double* od = dev_of(operand_handle(*C.src, o), &otr);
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

} // namespace

bool rdm_groups_device(bool device,
                       long batch_mb,
                       const BondView& V,
                       const SideCache& scache,
                       const SideCache& ccache,
                       const std::vector<SandGroup>& groups,
                       const std::vector<SandDemand>& dem,
                       std::vector<double>& dval) {
    if (!device || groups.empty())
        return false;
    if (mem_device_total() == 0)
        return false; // no CUDA device in this build or on this host
    CProfScope _rd("measure/rdm-device");

    // ---- one context per bond: the wavefunction blocks plus any operator whose values live only
    // on the host (an A/B share hydrated in place). Everything else resolves in the cre/des or A/B
    // region through the chain's static fallback.
    GpuBondCtx ctx;
    std::vector<OperandHandle> up;
    for (std::size_t cc = 0; cc < 16; ++cc)
        for (const BondView::Blk& bk : V.blk[cc])
            up.push_back({bk.m, static_cast<long>(V.slen(bk.s)) * V.clen(bk.c), false, bk.id, 0});
    // An operator whose values live in a device region (the distributed cre/des, the frozen A/B
    // window) is referenced there. One that is full on the host is uploaded with the wavefunction;
    // a stub that no region resolves has no values anywhere, so the caller must run the host path.
    bool resolved = true;
    auto want_device = [&](const SideView& vw) {
        if (!vw.src)
            return;
        for (int o = 0; o < vw.src->nblocks(); ++o) {
            const DenseMatrix& m = vw.src->blk[static_cast<std::size_t>(o)];
            if (m.data().empty())
                continue;
            const double* h = m.data().data();
            const OperandHandle oh = operand_handle(*vw.src, o);
            if (compop_cd_lookup(oh) || compop_ab_lookup(oh))
                continue;
            if (vw.src->shell()) {
                resolved = false;
                return;
            }
            up.push_back({h, static_cast<long>(m.data().size()), false, operand_id(*vw.src, o), 0});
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
    for (const OperandHandle& u : up)
        need += static_cast<std::size_t>(u.size);
    const std::size_t free_b = mem_device_free();
    const std::size_t budget = batch_mb > 0
                                   ? static_cast<std::size_t>(batch_mb) << 20
                                   : std::max<std::size_t>(64u << 20, std::min<std::size_t>(1u << 30, free_b / 4));
    if ((need * sizeof(double) + 2 * budget) * 4 > free_b * 3)
        return false;
    ctx.add(up);
    ctx.ensure_uploaded();
    auto dev_of = [&](const OperandHandle& h, bool* tr) -> const double* {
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

    // ---- T[(s',c)] = Σ_s O_S[(s',s)]·Ψ[(s,c)]; an identity operator references Ψ (no copy).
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

} // namespace measure_detail

} // namespace compop
