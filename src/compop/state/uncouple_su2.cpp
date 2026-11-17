#include "compop/state/uncouple_su2.hpp"

#include <algorithm>
#include <stdexcept>

#include "compop/core/symmetry.hpp"
#include "compop/core/wigner.hpp"

namespace compop {

UncoupledLayout uncoupled_layout(const std::vector<SecRange>& su2secs) {
    struct St {
        int n, two_m, sec, idx;
    };
    std::vector<St> st;
    for (int s = 0; s < static_cast<int>(su2secs.size()); ++s) {
        const SecRange& sr = su2secs[static_cast<std::size_t>(s)];
        for (int two_m = sr.q.two_sz; two_m >= -sr.q.two_sz; two_m -= 2)
            for (int i = 0; i < sr.len; ++i)
                st.push_back({sr.q.n, two_m, s, i});
    }
    std::stable_sort(st.begin(), st.end(), [](const St& a, const St& b) {
        if (a.n != b.n)
            return a.n < b.n;
        if (a.two_m != b.two_m)
            return a.two_m < b.two_m;
        if (a.sec != b.sec)
            return a.sec < b.sec;
        return a.idx < b.idx;
    });
    UncoupledLayout L;
    for (int k = 0; k < static_cast<int>(st.size()); ++k) {
        L.qn.push_back(SZ{st[static_cast<std::size_t>(k)].n, st[static_cast<std::size_t>(k)].two_m});
        if (st[static_cast<std::size_t>(k)].idx == 0)
            L.run[{st[static_cast<std::size_t>(k)].sec, st[static_cast<std::size_t>(k)].two_m}] = k;
    }
    L.secs = sector_ranges(L.qn);
    L.dim = static_cast<int>(L.qn.size());
    return L;
}

namespace {

// The dense U(1) matrix of the spherical component q (doubled) of a reduced rank-k operator:
//   <N' S' M' i'| T^k_q |N S M i> = <S M; k q | S' M'> · <N' S' i' || T^k || N S i>
DenseMatrix component(const BlockSparseOp& red,
                      int two_k,
                      int two_q,
                      const std::vector<SecRange>& su2secs,
                      const UncoupledLayout& L) {
    DenseMatrix out(L.dim, L.dim, 0.0);
    for (int b = 0; b < red.nblocks(); ++b) {
        const int sb = red.bra[static_cast<std::size_t>(b)], sk = red.ket[static_cast<std::size_t>(b)];
        const SecRange& br = su2secs[static_cast<std::size_t>(sb)];
        const SecRange& kt = su2secs[static_cast<std::size_t>(sk)];
        const DenseMatrix& m = red.blk[static_cast<std::size_t>(b)];
        for (int two_mk = kt.q.two_sz; two_mk >= -kt.q.two_sz; two_mk -= 2) {
            const int two_mb = two_mk + two_q;
            if (std::abs(two_mb) > br.q.two_sz)
                continue;
            const double cg = clebsch_gordan(kt.q.two_sz, two_mk, two_k, two_q, br.q.two_sz, two_mb);
            if (cg == 0.0)
                continue;
            const int rb = L.run.at({sb, two_mb}), rk = L.run.at({sk, two_mk});
            for (int i = 0; i < m.rows(); ++i)
                for (int j = 0; j < m.cols(); ++j)
                    out(rb + i, rk + j) += cg * m(i, j);
        }
    }
    return out;
}

void axpy(DenseMatrix& y, const DenseMatrix& x, double a) {
    for (std::size_t e = 0; e < y.data().size(); ++e)
        y.data()[e] += a * x.data()[e];
}

} // namespace

RenormBlock uncouple_block(const RenormBlock& X) {
    const std::vector<SecRange>& S = X.secs;
    const UncoupledLayout L = uncoupled_layout(S);
    const int norb = static_cast<int>(X.e.orbs.size());
    // The spherical components of every stored tensor, dense over the uncoupled basis.
    std::vector<std::array<DenseMatrix, 2>> cre(static_cast<std::size_t>(norb)); // [i][2q = +1, -1]
    for (int i = 0; i < norb; ++i) {
        cre[static_cast<std::size_t>(i)][0] = component(X.cre[static_cast<std::size_t>(i)][0], 1, +1, S, L);
        cre[static_cast<std::size_t>(i)][1] = component(X.cre[static_cast<std::size_t>(i)][0], 1, -1, S, L);
    }
    auto pair_components = [&](const OpStore<std::array<int, 4>>& store, int i, int j, int two_k, bool anti) {
        // the 2k+1 components of A^k_ij / B^k_ij, through the store's partner rule
        std::map<int, DenseMatrix> comps;
        const Fetched2 f = fetch2(store, {i, j, two_k, 0}, anti);
        if (!f.op)
            return comps;
        BlockSparseOp op = f.tr ? bs_adjoint(*f.op, two_k, S) : *f.op;
        for (int two_q = -two_k; two_q <= two_k; two_q += 2) {
            DenseMatrix c = component(op, two_k, two_q, S, L);
            if (f.sign != 1.0)
                for (double& x : c.data())
                    x *= f.sign;
            comps.emplace(two_q, std::move(c));
        }
        return comps;
    };

    // Every reduced tensor's components first, while the mode is still SU(2) (fetch2's partner
    // rule and bs_adjoint read the mode); then the U(1) block in U(1) mode (its stores read
    // spins off the keys).
    std::map<std::array<int, 3>, std::map<int, DenseMatrix>> Acomp, Bcomp; // (i, j, 2k) → components
    for (int gi : X.e.orbs)
        for (int gj : X.e.orbs)
            for (const int two_k : {0, 2}) {
                if (!(two_k == 2 && gi == gj))
                    Acomp[{gi, gj, two_k}] = pair_components(X.A, gi, gj, two_k, /*anti=*/true);
                Bcomp[{gi, gj, two_k}] = pair_components(X.B, gi, gj, two_k, /*anti=*/false);
            }
    const SymModeScope scope(SymMode::U1);
    RenormBlock Y;
    Y.e.orbs = X.e.orbs;
    Y.e.dim = L.dim;
    Y.qn = L.qn;
    Y.setbasis();
    Y.cre.resize(static_cast<std::size_t>(norb));
    Y.des.resize(static_cast<std::size_t>(norb));
    for (int i = 0; i < norb; ++i)
        for (int s = 0; s < 2; ++s) {
            // a†_{iα} = T_{+1/2}, a†_{iβ} = T_{-1/2}; des = creᵀ (the U(1) invariant)
            Y.cre[static_cast<std::size_t>(i)][s] =
                to_blocksparse(cre[static_cast<std::size_t>(i)][s], Y.secs, Y.secs, sym_cre(s));
            Y.des[static_cast<std::size_t>(i)][s] = bs_transpose(Y.cre[static_cast<std::size_t>(i)][s]);
        }
    const int sz[2] = {+1, -1}; // 2σ of α, β
    for (int gi : X.e.orbs)
        for (int gj : X.e.orbs) {
            std::map<int, std::map<int, DenseMatrix>> A, B; // 2k → components
            for (const int two_k : {0, 2}) {
                if (!(two_k == 2 && gi == gj))
                    A[two_k] = Acomp.at({gi, gj, two_k});
                B[two_k] = Bcomp.at({gi, gj, two_k});
            }
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const bool canonA = gi * 2 + s < gj * 2 + t, canonB = gi * 2 + s <= gj * 2 + t;
                    if (canonA) {
                        // a†_{iσ} a†_{jτ} = Σ_k <½σ; ½τ | k σ+τ> A^k_{ij, σ+τ}
                        DenseMatrix m(L.dim, L.dim, 0.0);
                        for (const auto& [two_k, comps] : A) {
                            const auto it = comps.find(sz[s] + sz[t]);
                            if (it == comps.end())
                                continue;
                            const double cg = clebsch_gordan(1, sz[s], 1, sz[t], two_k, sz[s] + sz[t]);
                            if (cg != 0.0)
                                axpy(m, it->second, cg);
                        }
                        Y.A.set({gi, gj, s, t}, m);
                    }
                    if (canonB) {
                        // a†_{iσ} a_{jτ} = (−1)^{½+τ} Σ_K <½σ; ½ −τ | K σ−τ> [a†_i ⊗ ~a_j]^K_{σ−τ}
                        DenseMatrix m(L.dim, L.dim, 0.0);
                        const double ph = (t == 0) ? -1.0 : 1.0; // (−1)^{½+τ}: τ = +½ → −1, τ = −½ → +1
                        for (const auto& [two_k, comps] : B) {
                            const auto it = comps.find(sz[s] - sz[t]);
                            if (it == comps.end())
                                continue;
                            const double cg = clebsch_gordan(1, sz[s], 1, -sz[t], two_k, sz[s] - sz[t]);
                            if (cg != 0.0)
                                axpy(m, it->second, ph * cg);
                        }
                        Y.B.set({gi, gj, s, t}, m);
                    }
                }
        }
    return Y;
}

DotBlockVec uncouple_psi(const DotBlockVec& psi,
                         const CoupledBasis& cbL,
                         const CoupledBasis& cbR,
                         const std::vector<SecRange>& Lsecs,
                         const std::vector<SecRange>& Rsecs,
                         const RenormBlock& Lu,
                         const RenormBlock& Ru,
                         SZ target) {
    const UncoupledLayout LL = uncoupled_layout(Lsecs), LR = uncoupled_layout(Rsecs);
    if (LL.dim != Lu.dim() || LR.dim != Ru.dim())
        throw std::runtime_error("uncouple_psi: the uncoupled blocks do not match the bond's blocks");
    std::map<int, int> eL, eR; // entry start → entry index
    for (int i = 0; i < static_cast<int>(cbL.e.size()); ++i)
        eL[cbL.e[static_cast<std::size_t>(i)].start] = i;
    for (int i = 0; i < static_cast<int>(cbR.e.size()); ++i)
        eR[cbR.e[static_cast<std::size_t>(i)].start] = i;
    // the U(1) dot state of a dot multiplet member: |0>, |up>/|dn> (M = ±½), |updn>
    auto dot_state = [](int mult, int two_m) { return mult == 1 ? (two_m > 0 ? 1 : 2) : (mult == 0 ? 0 : 3); };
    const int MLu = LL.dim, MRu = LR.dim;
    DenseMatrix Psi(4 * MLu, 4 * MRu, 0.0); // sys row l*4+c1, env col c2*MR+r (the U(1) layout)
    const int two_S = target.two_sz;
    for (const BlockVec& bv : psi.blk)
        for (const BlockVec::Blk& pb : bv.blocks) {
            const CoupledEntry& e1 = cbL.e[static_cast<std::size_t>(eL.at(pb.r0))];
            const CoupledEntry& e2 = cbR.e[static_cast<std::size_t>(eR.at(pb.c0))];
            const SZ& ql = Lsecs[static_cast<std::size_t>(e1.bsec)].q; // (N_L, 2S_L)
            const SZ& qr = Rsecs[static_cast<std::size_t>(e2.bsec)].q;
            const int two_s1 = dot_qn(e1.dot).two_sz, two_s2 = dot_qn(e2.dot).two_sz;
            for (int two_ms = e1.q.two_sz; two_ms >= -e1.q.two_sz; two_ms -= 2) {
                const int two_me = two_S - two_ms;
                if (std::abs(two_me) > e2.q.two_sz)
                    continue;
                const double c0 = clebsch_gordan(e1.q.two_sz, two_ms, e2.q.two_sz, two_me, two_S, two_S);
                if (c0 == 0.0)
                    continue;
                for (int two_ml = ql.two_sz; two_ml >= -ql.two_sz; two_ml -= 2) {
                    const int two_m1 = two_ms - two_ml;
                    if (std::abs(two_m1) > two_s1)
                        continue;
                    const double c1 = clebsch_gordan(ql.two_sz, two_ml, two_s1, two_m1, e1.q.two_sz, two_ms);
                    if (c1 == 0.0)
                        continue;
                    for (int two_m2 = two_s2; two_m2 >= -two_s2; two_m2 -= 2) {
                        const int two_mr = two_me - two_m2;
                        if (std::abs(two_mr) > qr.two_sz)
                            continue;
                        const double c2 = clebsch_gordan(two_s2, two_m2, qr.two_sz, two_mr, e2.q.two_sz, two_me);
                        if (c2 == 0.0)
                            continue;
                        const double w = c0 * c1 * c2;
                        const int l0 = LL.run.at({e1.bsec, two_ml}), r0 = LR.run.at({e2.bsec, two_mr});
                        const int d1 = dot_state(e1.dot, two_m1), d2 = dot_state(e2.dot, two_m2);
                        for (int i = 0; i < pb.m.rows(); ++i)
                            for (int j = 0; j < pb.m.cols(); ++j)
                                Psi((l0 + i) * 4 + d1, d2 * MRu + (r0 + j)) += w * pb.m(i, j);
                    }
                }
            }
        }
    const SymModeScope scope(SymMode::U1);
    return DotBlockVec::from_dense(Psi, Lu.secs, Ru.secs, target);
}

} // namespace compop
