// RDM element kernel + sweep pass — see rdm.hpp for the factorization/parity design.
#include "qops/rdm.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <stdexcept>

#include <cmath>

#include "common/linalg.hpp"
#include "common/site.hpp"
#include "qops/blockvec.hpp"
#include "qops/mpi.hpp"  // qops_pair_owner / allreduce — the per-element MPI distribution

namespace dmrg {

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
        if (X.e.orbs[i] == orb) return i;
    return -1;
}

// ≤2 normal-ordered elementary ops on a block, resolved to ONE block-sparse operator view.
struct SideOp {
    const BlockSparseOp* op = nullptr;  // nullptr && !zero → identity
    BlockSparseOp own;                  // storage when a transpose had to be materialized
    double sign = 1.0;
    bool zero = false;
};

SideOp resolve_side(const RenormBlock& X, const std::vector<ElemOp>& v) {
    SideOp r;
    if (v.empty()) return r;
    if (v.size() == 1) {
        const int li = local_index(X, v[0].orb);
        if (li < 0) { r.zero = true; return r; }
        const BlockSparseOp& o = v[0].dag ? X.cre[li][v[0].spin] : X.des[li][v[0].spin];
        if (o.nblocks() == 0) { r.zero = true; return r; }
        r.op = &o;
        return r;
    }
    if (v.size() != 2) throw std::runtime_error("rdm: side operator with >2 elementary ops");
    const ElemOp &x = v[0], &y = v[1];
    Fetched2 f{nullptr, 1.0, false};
    bool post_tr = false;  // transpose the FETCHED result (des·des = (cre·cre)†)
    if (x.dag && y.dag) {
        f = fetch_A(X, {x.orb, y.orb, x.spin, y.spin});
    } else if (x.dag && !y.dag) {
        f = fetch_B(X, {x.orb, y.orb, x.spin, y.spin});
    } else if (!x.dag && !y.dag) {
        // a_x a_y = (a†_y a†_x)†
        f = fetch_A(X, {y.orb, x.orb, y.spin, x.spin});
        post_tr = true;
    } else {
        throw std::runtime_error("rdm: non-normal-ordered side pair");  // never for RDM elements
    }
    if (!f.op || f.op->nblocks() == 0) { r.zero = true; return r; }
    r.sign = f.sign;
    const bool tr = f.tr != post_tr;  // net transpose
    if (tr) {
        r.own = bs_transpose(*f.op);
        r.op = &r.own;
    } else {
        r.op = f.op;
    }
    return r;
}

}  // namespace

int rdm_bond(const std::vector<ElemOp>& ops, int K) {
    std::vector<int> o;
    o.reserve(ops.size());
    for (const ElemOp& e : ops) o.push_back(e.orb);
    std::sort(o.begin(), o.end());
    return std::min(o[1], K - 2);  // second-smallest orbital → c1 (or dots at the right edge)
}

double rdm_eval(const std::vector<ElemOp>& ops, const DotBlockVec& psi, const RenormBlock& Lb,
                const RenormBlock& Rb, int b, int K) {
    const SiteMats& sm = site_mats();
    (void)K;

    // ---- Factorize the operator string over (L | c1 | c2 | R) with explicit parity markers.
    // seq[f]: the factor's symbol sequence; entries: −1 = parity marker P, else the op index.
    auto factor_of = [&](int orb) { return orb < b ? 0 : orb == b ? 1 : orb == b + 1 ? 2 : 3; };
    std::array<std::vector<int>, 4> seq;
    for (int j = 0; j < static_cast<int>(ops.size()); ++j) {
        const int f = factor_of(ops[j].orb);
        for (int g = 0; g < f; ++g) seq[g].push_back(-1);
        seq[f].push_back(j);
    }
    // Normal-order each factor to P^k · (locals in original order): every elementary op is odd,
    // so a P moved to the front flips the sign once per local it crosses.
    double sign = 1.0;
    std::array<int, 4> k{0, 0, 0, 0};
    std::array<std::vector<int>, 4> locals;
    for (int f = 0; f < 4; ++f) {
        int odd_before = 0;
        for (const int it : seq[f]) {
            if (it == -1) {
                if (odd_before & 1) sign = -sign;
                k[f] ^= 1;
            } else {
                ++odd_before;
                locals[f].push_back(it);
            }
        }
    }

    // ---- Dot factors: exact 4×4 products, P^k applied on the left.
    auto dot_mat = [&](int f) {
        DenseMatrix D = sm.id;
        for (const int j : locals[f]) {
            const ElemOp& e = ops[static_cast<std::size_t>(j)];
            D = matmul(D, e.dag ? sm.cre[e.spin] : sm.des[e.spin]);
        }
        if (k[f]) D = matmul(sm.P, D);
        return D;
    };
    const DenseMatrix D1 = dot_mat(1), D2 = dot_mat(2);

    // ---- L / R factors: stored-operator views (parity folded in at contraction, per bra sector).
    auto side_ops = [&](int f) {
        std::vector<ElemOp> v;
        for (const int j : locals[f]) v.push_back(ops[static_cast<std::size_t>(j)]);
        return v;
    };
    const SideOp OL = resolve_side(Lb, side_ops(0));
    if (OL.zero) return 0.0;
    const SideOp OR_ = resolve_side(Rb, side_ops(3));
    if (OR_.zero) return 0.0;
    sign *= OL.sign * OR_.sign;

    return sign * bond_sandwich(psi, Lb.secs, Rb.secs, OL.op, k[0], D1, D2, OR_.op, k[3]);
}

double bond_sandwich(const DotBlockVec& psi, const std::vector<SecRange>& Ls,
                     const std::vector<SecRange>& Rs, const BlockSparseOp* OL, int kL,
                     const DenseMatrix& D1, const DenseMatrix& D2, const BlockSparseOp* OR2,
                     int kR) {
    // ⟨Ψ| (P^kL·O_L) ⊗ D1 ⊗ D2 ⊗ (P^kR·O_R) |Ψ⟩ — the residual P^k are bra-sector parities.
    // Identity sides (no operator, no parity) bypass the sector maps entirely, so callers
    // without that side's sector list may pass an empty vector.
    const bool needL = OL != nullptr || kL != 0, needR = OR2 != nullptr || kR != 0;
    std::map<int, int> lOf, rOf;  // sector start offset → sector index
    if (needL)
        for (int i = 0; i < static_cast<int>(Ls.size()); ++i) lOf[Ls[i].start] = i;
    if (needR)
        for (int i = 0; i < static_cast<int>(Rs.size()); ++i) rOf[Rs[i].start] = i;
    auto lpar = [&](int sec) { return (Ls[sec].q.n & 1) ? -1.0 : 1.0; };
    auto rpar = [&](int sec) { return (Rs[sec].q.n & 1) ? -1.0 : 1.0; };

    std::array<std::map<std::pair<int, int>, const DenseMatrix*>, 16> in;
    for (int cc = 0; cc < 16; ++cc)
        for (const BlockVec::Blk& bk : psi.blk[cc].blocks) in[cc][{bk.r0, bk.c0}] = &bk.m;

    auto frob = [](const DenseMatrix& a, const DenseMatrix& c) {
        double f = 0.0;
        for (std::size_t e = 0; e < a.data().size(); ++e) f += a.data()[e] * c.data()[e];
        return f;
    };

    double val = 0.0;
    for (int c1p = 0; c1p < 4; ++c1p)
        for (int c1 = 0; c1 < 4; ++c1) {
            const double w1 = D1(c1p, c1);
            if (w1 == 0.0) continue;
            for (int c2p = 0; c2p < 4; ++c2p)
                for (int c2 = 0; c2 < 4; ++c2) {
                    const double w12 = w1 * D2(c2p, c2);
                    if (w12 == 0.0) continue;
                    const auto& out = in[c1p * 4 + c2p];
                    for (const BlockVec::Blk& bk : psi.blk[c1 * 4 + c2].blocks) {
                        // Enumerate the (l→l') and (r→r') channels of O_L / O_R (identity when
                        // no operator; the residual P^k is a bra-sector parity). Channels carry
                        // the OUTPUT start offset; identity keeps the block's own.
                        auto channel = [&](const BlockSparseOp* O, bool need, int ket_start,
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
                                                    O->bra[o], &O->blk[o]);
                            return ch;
                        };
                        for (const auto& [ls, lp, ML] : channel(OL, needL, bk.r0, lOf, Ls))
                            for (const auto& [rs, rp, MR] : channel(OR2, needR, bk.c0, rOf, Rs)) {
                                const auto it = out.find({ls, rs});
                                if (it == out.end()) continue;
                                double w = w12;
                                if (kL) w *= lpar(lp);
                                if (kR) w *= rpar(rp);
                                // tr(Ψ'ᵀ · [ML·] Ψ [·MRᵀ]) — apply the side transforms.
                                const DenseMatrix* src = &bk.m;
                                DenseMatrix t1;
                                if (ML) { t1 = matmul(*ML, *src); src = &t1; }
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

RdmPass::RdmPass(int K) : K_(K) {
    for (auto& g : g1_) g.assign(static_cast<std::size_t>(K) * K, 0.0);
    const std::size_t k4 = static_cast<std::size_t>(K) * K * K * K;
    for (auto& g : g2_) g.assign(k4, 0.0);
}

void RdmPass::bond(const DotBlockVec& psi, const RenormBlock& Lb, const RenormBlock& Rb, int b) {
    const int K = K_;
    // MPI distribution WITHOUT completing any store: the bond assignment min(o[1], K-2) puts
    // at most ONE elementary op (replicated cre/des) on L and at most ONE stored pair op
    // (owned-share A/B) on R — so an element's only owned-share dependence is its R-side pair,
    // and it can be evaluated ENTIRELY on that pair's owner rank. (nL = 2 requires the K-2
    // clamp, which forces the remaining ops onto the dots — never together with an R pair.)
    // Elements touching only replicated data round-robin for load balance; finish() sums the
    // per-rank partial arrays. No cross-rank operator traffic, no completed-store RAM.
    const int np = qops_mpi().size, rank = qops_mpi().rank;
    auto eval_owner = [&](std::initializer_list<std::pair<int, int>> os, long spread) {
        int mu[2];
        int nR = 0;
        for (const auto& [orb, spin] : os)
            if (orb > b + 1) {
                if (nR < 2) mu[nR] = orb * 2 + spin;
                ++nR;
            }
        if (nR == 2) return qops_pair_owner(mu[0], mu[1]);
        return static_cast<int>(spread % np);
    };
    // Normalize per bond (as MeasureSweep and SpatialMiPass do): the walk-transported Ψ loses
    // norm through the truncation at every step — without the 1/⟨Ψ|Ψ⟩ every element measured at
    // a far bond is systematically damped by that bond's accumulated norm loss (non-integer
    // 1-RDM traces, |E| from the reconstruction too small; ~mHa on loosely converged states,
    // catastrophic on unconverged ones). At the retention bond Ψ is normalized ⇒ inv = 1.
    const double n2 = dot(psi, psi);
    if (n2 <= 0.0) return;
    const double inv = 1.0 / n2;
    // ---- 1-RDM elements assigned to this bond: ⟨a†_{pσ} a_{qσ}⟩, p ≤ q (hermitian mirror in
    // finish()). Assignment = min(q, K−2) for p ≤ q.
    std::vector<std::array<int, 3>> e1;  // (p, q, σ)
    for (int p = 0; p < K; ++p)
        for (int q = p; q < K; ++q) {
            if (std::min(q, K - 2) != b) continue;
            for (int s = 0; s < 2; ++s) {
                // 1-RDM elements never carry an R-side pair op (q sits on a dot or clamps to
                // one) — pure round-robin.
                if (eval_owner({{p, s}, {q, s}}, static_cast<long>(p) * K + q) != rank) continue;
                e1.push_back({p, q, s});
            }
        }
    // ---- 2-RDM elements: g2[c][p,q,r,s] = ⟨a†_{pσ} a†_{qτ} a_{rτ} a_{sσ}⟩, computed only for
    // (p,q,r,s) ≤ lexicographic mirror (s,r,q,p).
    std::vector<std::array<int, 5>> e2;  // (p, q, r, s, c)
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            for (int r = 0; r < K; ++r)
                for (int s = 0; s < K; ++s) {
                    const std::array<int, 4> idx{p, q, r, s}, mir{s, r, q, p};
                    if (mir < idx) continue;
                    std::array<int, 4> o{p, q, r, s};
                    std::sort(o.begin(), o.end());
                    if (std::min(o[1], K - 2) != b) continue;
                    for (int c = 0; c < 3; ++c) {
                        const int sig = (c == 2) ? 1 : 0, tau = (c == 0) ? 0 : 1;
                        const long spread = ((static_cast<long>(p) * K + q) * K + r) * K + s + c;
                        if (eval_owner({{p, sig}, {q, tau}, {r, tau}, {s, sig}}, spread) != rank)
                            continue;
                        e2.push_back({p, q, r, s, c});
                    }
                }

#pragma omp parallel for schedule(dynamic, 8)
    for (std::size_t i = 0; i < e1.size(); ++i) {
        const auto [p, q, s] = std::array<int, 3>(e1[i]);
        const std::vector<ElemOp> ops{{p, s, true}, {q, s, false}};
        g1_[s][static_cast<std::size_t>(p) * K + q] = inv * rdm_eval(ops, psi, Lb, Rb, b, K);
    }
#pragma omp parallel for schedule(dynamic, 8)
    for (std::size_t i = 0; i < e2.size(); ++i) {
        const auto [p, q, r, s, c] = std::array<int, 5>(e2[i]);
        const int sig = (c == 2) ? 1 : 0;  // σ: αα/αβ → α, ββ → β
        const int tau = (c == 0) ? 0 : 1;  // τ: αα → α, αβ/ββ → β
        const std::vector<ElemOp> ops{
            {p, sig, true}, {q, tau, true}, {r, tau, false}, {s, sig, false}};
        g2_[c][((static_cast<std::size_t>(p) * K + q) * K + r) * K + s] =
            inv * rdm_eval(ops, psi, Lb, Rb, b, K);
    }
}

RdmResults RdmPass::finish() {
    const int K = K_;
    // Multi-rank: sum the per-rank partial element arrays (each element was evaluated on
    // exactly one rank) BEFORE the hermitian mirrors/repack — every rank then holds the full,
    // identical result. Collective; a 1-rank communicator makes these no-ops.
    if (qops_mpi().size > 1) {
        for (auto& g : g1_) qops_allreduce_sum(g.data(), g.size());
        for (auto& g : g2_) qops_allreduce_sum(g.data(), g.size());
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
                        if (mir < idx) at(g, p, q, r, s) = at(g, s, r, q, p);
                    }

    // ---- Repackage in the pyscf make_rdm12s conventions (see rdm.hpp).
    RdmResults res;
    res.K = K;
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
    return res;
}

// ---- SpatialMiPass — see rdm.hpp ------------------------------------------------------------

namespace {
// N and parity of the 4 dot states |0⟩,|α⟩,|β⟩,|αβ⟩.
constexpr int kDotN[4] = {0, 1, 1, 2};
inline bool trans_odd(int x, int y) { return ((kDotN[x] + kDotN[y]) & 1) != 0; }
// (N, 2Sz) of a dot state — for the pair-element symmetry screen.
constexpr int kDotSz[4] = {0, 1, -1, 0};

DenseMatrix trans_mat(int x, int y) {  // E_xy = |x⟩⟨y|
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
            for (int i = 0; i < s.len; ++i) d[static_cast<std::size_t>(s.start + i)] = -1.0;
    return bs_diag(d, secs);
}
}  // namespace

SpatialMiPass::SpatialMiPass(int K)
    : K_(K),
      s2_(static_cast<std::size_t>(K) * K, 0.0),
      aux_(static_cast<std::size_t>(K)),
      have_(static_cast<std::size_t>(K), false) {}

void SpatialMiPass::bond(const DotBlockVec& psi, const RenormBlock& Lb, int b,
                         const BlockC* cs_next) {
    const SiteMats& sm = site_mats();
    const int q = b + 1;
    const double n2 = dot(psi, psi);

    // ---- Every pair (p, q = b+1): q's transitions on the c2 dot (exact); p's on the c1 dot
    // (p == b) or via the renormalized aux transitions (p < b). Cross-factor JW: an odd q-op
    // inserts P on L and c1; normal-ordering it past an odd p-op flips the sign.
    std::vector<int> ps;
    for (int p = 0; p <= b; ++p)
        if (p == b || have_[static_cast<std::size_t>(p)]) ps.push_back(p);
#pragma omp parallel for schedule(dynamic)
    for (std::size_t ip = 0; ip < ps.size(); ++ip) {
        const int p = ps[ip];
        DenseMatrix rho(16, 16, 0.0);
        for (int A = 0; A < 16; ++A)
            for (int B = A; B < 16; ++B) {
                const int ap = A / 4, aq = A % 4, bp = B / 4, bq = B % 4;
                // (N, Sz) conservation of the traced complement: element vanishes unless the
                // pair quantum numbers match.
                if (kDotN[bp] + kDotN[bq] != kDotN[ap] + kDotN[aq]) continue;
                if (kDotSz[bp] + kDotSz[bq] != kDotSz[ap] + kDotSz[aq]) continue;
                // ρ[A,B]: base value = the fermionic product ⟨E_{b_p a_p}(p)·E_{b_q a_q}(q)⟩
                // (order p, q). For odd×odd transitions that product is ANTIsymmetric in (A,B);
                // the true pair RDM (mode reordering + partial trace — matches Block2) is its
                // symmetric completion: an extra (−1)^{N(a_p)} (derived against exact
                // diagonalization; exactly one of a_p/b_p is odd, so ρ comes out symmetric).
                const bool op_odd = trans_odd(bp, ap), oq_odd = trans_odd(bq, aq);
                double sgn = (op_odd && oq_odd) ? -1.0 : 1.0;
                if (op_odd && oq_odd && (kDotN[ap] & 1)) sgn = -sgn;
                const int kq = oq_odd ? 1 : 0;  // P from the q-op on the factors left of c2
                double v = 0.0;
                static const std::vector<SecRange> kNoSecs;
                if (p == b) {
                    DenseMatrix D1 = trans_mat(bp, ap);
                    if (kq) D1 = matmul(sm.P, D1);
                    v = bond_sandwich(psi, Lb.secs, kNoSecs, nullptr, 0, D1,
                                      trans_mat(bq, aq), nullptr, 0);
                } else {
                    const BlockSparseOp& OL = aux_[static_cast<std::size_t>(p)]
                                                  [static_cast<std::size_t>(bp * 4 + ap)];
                    if (OL.nblocks() > 0) {
                        const DenseMatrix D1 = kq ? sm.P : sm.id;
                        v = bond_sandwich(psi, Lb.secs, kNoSecs, &OL, kq, D1,
                                          trans_mat(bq, aq), nullptr, 0);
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
            if (e > 1e-15) S -= e * std::log(e);
        s2_[static_cast<std::size_t>(p) * K_ + q] = S;
        s2_[static_cast<std::size_t>(q) * K_ + p] = S;
    }

    // ---- Absorb orbital b into the aux set: aux ops of p < b are carried through Cs[b]
    // (O_Y = Σ_a C_aᵀ O C_a — the dot is a spectator), orbital b's transitions are created as
    // O_Y = Σ_{a,c} E(a,c)·C_aᵀ·[P_L if odd]·C_c (the site op joins RIGHT of L → JW parity on L).
    if (!cs_next || cs_next->empty()) return;
    const BlockC& C = *cs_next;
    const BlockSparseOp PL = parity_diag(C.blockSecs, C.blockDim);
    std::vector<BlockSparseOp> ct(4);
    for (int a = 0; a < 4; ++a) ct[a] = bs_transpose(C.slice[a]);
    std::vector<int> grown;
    for (int p = 0; p < b; ++p)
        if (have_[static_cast<std::size_t>(p)]) grown.push_back(p);
#pragma omp parallel for schedule(dynamic)
    for (std::size_t ip = 0; ip < grown.size(); ++ip) {
        auto& ops = aux_[static_cast<std::size_t>(grown[ip])];
        for (int t = 0; t < 16; ++t) {
            if (ops[static_cast<std::size_t>(t)].nblocks() == 0) continue;
            BlockSparseOp acc;
            for (int a = 0; a < 4; ++a) {
                if (C.slice[a].nblocks() == 0) continue;
                bs_axpy(acc,
                        bs_matmul(ct[a], bs_matmul(ops[static_cast<std::size_t>(t)], C.slice[a])),
                        1.0);
            }
            ops[static_cast<std::size_t>(t)] = std::move(acc);
        }
    }
    {  // orbital b's fresh transitions
        auto& ops = aux_[static_cast<std::size_t>(b)];
        for (int x = 0; x < 4; ++x)
            for (int y = 0; y < 4; ++y) {
                BlockSparseOp acc;
                const bool odd = trans_odd(x, y);
                // E_xy(a,c) = δ_ax δ_cy → single (a,c) = (x,y) term.
                if (C.slice[x].nblocks() && C.slice[y].nblocks()) {
                    const BlockSparseOp rhs =
                        odd ? bs_diag_mul_left(PL, C.slice[y]) : C.slice[y];
                    acc = bs_matmul(ct[x], rhs);
                }
                ops[static_cast<std::size_t>(x * 4 + y)] = std::move(acc);
            }
        have_[static_cast<std::size_t>(b)] = true;
    }
}

std::vector<double> SpatialMiPass::finish() { return std::move(s2_); }

}  // namespace dmrg
