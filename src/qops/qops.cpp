#include "qops/qops.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "common/cprof.hpp"
#include "common/site.hpp"
#include "qops/cuda_gemm.hpp"  // GpuBondCtx (per-bond resident A,B for the complementary P,Q forming)
#include "qops/dotblocks.hpp"

namespace dmrg {

namespace {

// Embed a single-site 4x4 operator at local position `pos` of an m-site block:
// parity P on sites to the left (Jordan-Wigner string), the operator at `pos`,
// identity to the right. Site 0 is the most significant tensor factor. Matches
// build_full_hamiltonian so the two agree when the block spans all orbitals.
DenseMatrix embed(const DenseMatrix& op, int pos, int m, const DenseMatrix& P,
                  const DenseMatrix& I) {
    DenseMatrix full;
    bool started = false;
    for (int j = 0; j < m; ++j) {
        const DenseMatrix& f = (j < pos) ? P : (j == pos ? op : I);
        if (!started) {
            full = f;
            started = true;
        } else {
            full = kron(full, f);
        }
    }
    return full;
}

void add_scaled(DenseMatrix& dst, const DenseMatrix& src, double s) {
    for (std::size_t n = 0; n < dst.data().size(); ++n)
        dst.data()[n] += s * src.data()[n];
}

}  // namespace

ExplicitBlock build_explicit_block(const std::vector<int>& orbs) {
    const int m = static_cast<int>(orbs.size());
    if (m < 1 || m > 6)
        throw std::runtime_error("build_explicit_block: block size out of range");

    const SiteOperators so = make_site_operators();
    const DenseMatrix I = so.identity.to_dense();
    const DenseMatrix P = so.parity.to_dense();
    const std::array<DenseMatrix, 2> cre_site = {so.cre_up.to_dense(),
                                                 so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> des_site = {so.des_up.to_dense(),
                                                 so.des_dn.to_dense()};

    ExplicitBlock blk;
    blk.orbs = orbs;
    blk.dim = 1 << (2 * m);  // 4^m
    blk.des.resize(m);
    blk.cre.resize(m);
    for (int i = 0; i < m; ++i)
        for (int s = 0; s < 2; ++s) {
            blk.des[i][s] = embed(des_site[s], i, m, P, I);
            blk.cre[i][s] = embed(cre_site[s], i, m, P, I);
        }
    return blk;
}

ExplicitBlock grow_block(const ExplicitBlock& L, int new_orb,
                         const std::vector<int>* NL_in) {
    const SiteOperators so = make_site_operators();
    const std::array<DenseMatrix, 2> sc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> sd = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Isite = so.identity.to_dense();

    // Parity operator P^L = diag((-1)^N) on the left block. For a truncated/renormalized
    // L the basis index is not an occupation pattern, so the caller passes the correct
    // (qn-derived) particle numbers; otherwise fall back to decoding the index.
    const std::vector<int> NL = NL_in ? *NL_in : block_particle_numbers(L);
    DenseMatrix PL(L.dim, L.dim, 0.0);
    for (int i = 0; i < L.dim; ++i) PL(i, i) = (NL[i] & 1) ? -1.0 : 1.0;

    ExplicitBlock S;
    S.orbs = L.orbs;
    S.orbs.push_back(new_orb);
    const int nl = L.nloc();
    S.dim = L.dim * 4;
    S.des.resize(nl + 1);
    S.cre.resize(nl + 1);
    for (int i = 0; i < nl; ++i)
        for (int s = 0; s < 2; ++s) {
            S.des[i][s] = kron(L.des[i][s], Isite);  // a_iσ^L ⊗ I
            S.cre[i][s] = kron(L.cre[i][s], Isite);
        }
    for (int s = 0; s < 2; ++s) {
        S.des[nl][s] = kron(PL, sd[s]);  // P^L ⊗ a_pσ
        S.cre[nl][s] = kron(PL, sc[s]);
    }
    return S;
}

DenseMatrix block_hamiltonian(const ExplicitBlock& blk, const Integrals& ints) {
    const int m = blk.nloc();
    const int dim = blk.dim;
    DenseMatrix H(dim, dim, 0.0);

    // One-electron: Σ_{ij,σ} h_ij^σ a†_iσ a_jσ.
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j)
            for (int s = 0; s < 2; ++s) {
                const double hij = ints.h(blk.orbs[i], blk.orbs[j], s);
                if (hij != 0.0) add_scaled(H, matmul(blk.cre[i][s], blk.des[j][s]), hij);
            }

    // Two-electron: ½ Σ_{ijkl,στ} (ij|kl)^{στ} a†_iσ a†_kτ a_lτ a_jσ. e1 pair (i,j) → spin σ, e2 pair
    // (k,l) → spin τ. Precompute D[k][l][τ] = a†_kτ a_lτ, then G_{στ} = Σ_kl (ij|kl)^{στ}·D[k][l][τ].
    std::vector<DenseMatrix> D(static_cast<std::size_t>(m) * m * 2);
    auto Didx = [&](int k, int l, int t) { return (k * m + l) * 2 + t; };
    for (int k = 0; k < m; ++k)
        for (int l = 0; l < m; ++l)
            for (int t = 0; t < 2; ++t)
                D[Didx(k, l, t)] = matmul(blk.cre[k][t], blk.des[l][t]);

    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    DenseMatrix G(dim, dim, 0.0);
                    bool any = false;
                    for (int k = 0; k < m; ++k)
                        for (int l = 0; l < m; ++l) {
                            const double v = ints.v(blk.orbs[i], blk.orbs[j], blk.orbs[k],
                                                    blk.orbs[l], s, t);
                            if (v == 0.0) continue;
                            add_scaled(G, D[Didx(k, l, t)], v);
                            any = true;
                        }
                    if (any) add_scaled(H, matmul(matmul(blk.cre[i][s], G), blk.des[j][s]), 0.5);
                }

    return H;
}

std::vector<int> block_particle_numbers(const ExplicitBlock& blk) {
    static const int Nof[4] = {0, 1, 1, 2};
    const int m = blk.nloc();
    std::vector<int> N(blk.dim, 0);
    for (int idx = 0; idx < blk.dim; ++idx) {
        int n = 0;
        for (int j = 0; j < m; ++j)
            n += Nof[(idx >> (2 * (m - 1 - j))) & 3];
        N[idx] = n;
    }
    return N;
}

namespace {
// Local index of a global orbital in the block, or -1 if absent.
int loc(const ExplicitBlock& X, int global) {
    for (int a = 0; a < X.nloc(); ++a)
        if (X.orbs[a] == global) return a;
    return -1;
}
}  // namespace

DenseMatrix comp_S(const ExplicitBlock& X, const Integrals& ints, int i,
                   int sigma) {
    DenseMatrix S(X.dim, X.dim, 0.0);
    const int m = X.nloc();
    // ½ Σ_{j∈X} h_ij^σ a_jσ
    for (int j = 0; j < m; ++j) {
        const double h = ints.h(i, X.orbs[j], sigma);
        if (h != 0.0) add_scaled(S, X.des[j][sigma], 0.5 * h);
    }
    // Σ_{jkl∈X,τ} (ij|kl)^{στ} a†_kτ a_lτ a_jσ. e1 pair (i,j) → σ, e2 pair (k,l) → τ.
    for (int j = 0; j < m; ++j)
        for (int k = 0; k < m; ++k)
            for (int l = 0; l < m; ++l)
                for (int t = 0; t < 2; ++t) {
                    const double v = ints.v(i, X.orbs[j], X.orbs[k], X.orbs[l], sigma, t);
                    if (v == 0.0) continue;
                    add_scaled(S, matmul(matmul(X.cre[k][t], X.des[l][t]), X.des[j][sigma]), v);
                }
    return S;
}

DenseMatrix comp_P(const ExplicitBlock& X, const Integrals& ints, int i, int j,
                   int s, int t) {
    DenseMatrix P(X.dim, X.dim, 0.0);
    const int m = X.nloc();
    // P_ij^{στ} = ½ Σ_{kl∈X} (ik|jl) a_lτ a_kσ. The ½ (flat, NOT KY09's (1−½δ_στ))
    // is correct for our UNRESTRICTED i,j,σ,τ sum: each operator pair is counted
    // twice — via (i,j,σ,τ) and (j,i,τ,σ) — so ½+½=1 for both σ=τ and σ≠τ.
    // (ik|jl)^{στ}: a_lτ a_kσ ⇒ e1 pair (i,k) → σ=s, e2 pair (j,l) → τ=t.
    for (int k = 0; k < m; ++k)
        for (int l = 0; l < m; ++l) {
            const double v = ints.v(i, X.orbs[k], j, X.orbs[l], s, t);
            if (v == 0.0) continue;
            add_scaled(P, matmul(X.des[l][t], X.des[k][s]), 0.5 * v);
        }
    return P;
}

DenseMatrix comp_Q(const ExplicitBlock& X, const Integrals& ints, int i, int j,
                   int s, int t) {
    DenseMatrix Q(X.dim, X.dim, 0.0);
    const int m = X.nloc();
    // δ_στ Σ_{kl∈X,λ} (ij|kl) a†_kλ a_lλ   (Coulomb, spin-summed). The δ_στ (pairs
    // only with the equal-spin B^{σσ}) is required for the unrestricted Σ_{στ}
    // B^{στ}⊗Q^{στ} assembly in SZ; the σ≠τ B's pair with the exchange term only.
    // Coulomb (ij|kl)^{σλ}: e1 pair (i,j) → σ=s, e2 pair (k,l) → the B^{λλ} spin λ.
    if (s == t)
        for (int k = 0; k < m; ++k)
            for (int l = 0; l < m; ++l)
                for (int lam = 0; lam < 2; ++lam) {
                    const double v = ints.v(i, j, X.orbs[k], X.orbs[l], s, lam);
                    if (v != 0.0) add_scaled(Q, matmul(X.cre[k][lam], X.des[l][lam]), v);
                }
    // − Σ_{kl∈X} (il|kj)^{στ} a†_kτ a_lσ  (exchange): e1 pair (i,l) → σ=s, e2 pair (k,j) → τ=t.
    for (int k = 0; k < m; ++k)
        for (int l = 0; l < m; ++l) {
            const double v = ints.v(i, X.orbs[l], X.orbs[k], j, s, t);
            if (v == 0.0) continue;
            add_scaled(Q, matmul(X.cre[k][t], X.des[l][s]), -v);
        }
    return Q;
}

// ===========================  Renormalized blocks  =========================

namespace {

std::array<SZ, 4> site_quanta() {
    // Site basis order: |0>,|up>,|dn>,|updn>  →  (N, 2Sz).
    return {SZ(0, 0), SZ(1, 1), SZ(1, -1), SZ(2, 0)};
}

DenseMatrix parity_diag(const std::vector<SZ>& qn) {
    DenseMatrix P(static_cast<int>(qn.size()), static_cast<int>(qn.size()), 0.0);
    for (int i = 0; i < static_cast<int>(qn.size()); ++i)
        P(i, i) = (qn[i].n & 1) ? -1.0 : 1.0;
    return P;
}

// O' = Cᵀ O C  (truncate). Empty C (rows==0) → keep O unchanged (lossless).
DenseMatrix trunc(const DenseMatrix& O, const DenseMatrix& C) {
    if (C.rows() == 0) return O;
    return matmul(matmul(transpose(C), O), C);
}

}  // namespace

RenormBlock init_renorm_block(int orb, const Integrals& ints,
                              const std::vector<int>& externals) {
    RenormBlock B;
    B.e = build_explicit_block({orb});
    const auto sq = site_quanta();
    B.qn = {sq[0], sq[1], sq[2], sq[3]};
    B.setbasis();
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            // Base-only store (M2d): same-orbital keys — A canonical iff s<t (A^{ss}_ii = 0), B iff s<=t.
            if (s < t) B.A.set({orb, orb, s, t}, matmul(B.e.cre[0][s], B.e.cre[0][t]));
            if (s <= t) B.B.set({orb, orb, s, t}, matmul(B.e.cre[0][s], B.e.des[0][t]));
        }
    for (int i : externals) {
        for (int s = 0; s < 2; ++s) B.S.set({i, s}, comp_S(B.e, ints, i, s));
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    // Base-only store (M2d): P antisymmetric like A (strict), Q paired like B.
                    if (i * 2 + s < j * 2 + t) B.P.set({i, j, s, t}, comp_P(B.e, ints, i, j, s, t));
                    if (i * 2 + s <= j * 2 + t) B.Q.set({i, j, s, t}, comp_Q(B.e, ints, i, j, s, t));
                }
    }
    B.H = to_blocksparse(block_hamiltonian(B.e, ints), B.secs, B.secs, {SZ(0, 0)});
    // Block-sparse renormalized site operators (from this 1-orbital block's dense explicit ops).
    B.cre.resize(B.e.nloc());
    B.des.resize(B.e.nloc());
    for (int i = 0; i < B.e.nloc(); ++i)
        for (int s = 0; s < 2; ++s) {
            B.cre[i][s] = to_blocksparse(B.e.cre[i][s], B.secs, B.secs, {dq_cre(s)});
            // des = cre^T invariant (see truncate_block): bit-identical to extracting e.des
            // (both copy the same dense values), and it lets the serializer skip des.
            B.des[i][s] = bs_transpose(B.cre[i][s]);
        }
    return B;
}

// Empty (vacuum) block: dimension 1, the |0> state, no orbitals. Used as the boundary
// "L block" of bond 0 (sys = vacuum ⊗ dot c1) and "R block" of bond K-2 (env = dot c2 ⊗
// vacuum), so the edge bonds become regular build_sys/env_dotblocks calls and the complementary-operator
// matvec covers every bond uniformly. All block operators vanish (empty orbital sums): H=0,
// and the complementary S/P/Q are 1×1 zeros for every external orbital (no a,A,B — the block
// has no orbitals). build_sys/env_dotblocks then add only the dot-site contributions.
RenormBlock init_vacuum_block(const std::vector<int>& externals) {
    RenormBlock B;
    B.e.orbs = {};   // no orbitals
    B.e.dim = 1;     // the vacuum state |0>
    B.qn = {SZ(0, 0)};
    B.setbasis();
    const DenseMatrix zero(1, 1, 0.0);
    for (int i : externals) {
        for (int s = 0; s < 2; ++s) B.S.set({i, s}, zero);
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    B.P.set({i, j, s, t}, zero);
                    B.Q.set({i, j, s, t}, zero);
                }
    }
    B.H = to_blocksparse(zero, B.secs, B.secs, {SZ(0, 0)});  // 1×1 zero; cre/des empty (no orbitals)
    return B;
}

// Renormalize a block by adding orbital p to the RIGHT (system grow). Builds the (X ⊗ p)
// superblock operators in dot-transfer-block form (dim-sized, NO 4·dim materialization) via
// build_sys_dotblocks, then renormalizes each by the factored truncation
//     O_Y = Σ_{a,b} C_aᵀ O_{ab} C_b ,   C_a[x,m] = C[x*4 + a, m]   (dot = least significant)
// which equals Cᵀ·(4·dim operator)·C bit-for-bit but never forms it. `both=true` builds the
// full operator set (normal A,B AND complementary P,Q) the block must carry for either NC/CN
// at the next bond. ~10-18× faster than the old 4·dim raw build; verified to converge to the
// same energy (M=30 identical, M=40 sub-mEh); the dot-block construction is validated
// bit-exact vs the explicit recursion by test_qops_dotblocks.
RenormBlock grow_renorm(const RenormBlock& X, int p, const Integrals& ints,
                        const std::vector<int>& externals, const DenseMatrix& C) {
    const SysDotOps S = build_sys_dotblocks(X, p, ints, externals, /*with_factors=*/false,
                                            /*sys_normal=*/true, /*both=*/true);
    const int Dx = X.dim();
    const bool lossless = (C.rows() == 0);
    const int Mnew = lossless ? 4 * Dx : C.cols();

    std::array<DenseMatrix, 4> Ca;  // dot-slices of C: Ca[a](x,m) = C(x*4+a, m)
    if (!lossless)
        for (int a = 0; a < 4; ++a) {
            Ca[a] = DenseMatrix(Dx, Mnew, 0.0);
            for (int x = 0; x < Dx; ++x)
                for (int m = 0; m < Mnew; ++m) Ca[a](x, m) = C(x * 4 + a, m);
        }
    auto trunc_dot = [&](const DotOp& O) -> DenseMatrix {
        if (lossless) return materialize(O);
        DenseMatrix R(Mnew, Mnew, 0.0);
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) {
                if (!O.has(a, b)) continue;
                const DenseMatrix blk = O.dense(a, b);
                add_scaled(R, matmul(transpose(Ca[a]), matmul(blk, Ca[b])), 1.0);
            }
        return R;
    };

    RenormBlock Y;
    Y.e.orbs = S.orbs;
    Y.e.dim = Mnew;

    if (lossless) {
        Y.qn = S.qn;  // superblock (X ⊗ site) quanta
    } else {
        Y.qn.resize(Mnew);  // kept-state qn = dominant raw component of each column of C
        for (int m = 0; m < Mnew; ++m) {
            int best = 0;
            double bw = -1.0;
            for (int r = 0; r < C.rows(); ++r)
                if (std::fabs(C(r, m)) > bw) { bw = std::fabs(C(r, m)); best = r; }
            Y.qn[m] = S.qn[best];
        }
    }
    Y.setbasis();  // sector ranges of the renormalized basis (set before storing ops)

    const int nloc = static_cast<int>(S.orbs.size());
    Y.cre.resize(nloc);  // block-sparse renormalized site ops (e.cre/des stay empty: no dense store)
    Y.des.resize(nloc);
    for (int a = 0; a < nloc; ++a) {
        const int g = S.orbs[a];
        for (int s = 0; s < 2; ++s) {
            Y.cre[a][s] = to_blocksparse(trunc_dot(S.cre.at({g, s})), Y.secs, Y.secs, {dq_cre(s)});
            Y.des[a][s] = bs_transpose(Y.cre[a][s]);  // des = cre† (truncation commutes with ᵀ)
        }
    }
    for (const auto& kv : S.A) Y.A.set(kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.B) Y.B.set(kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.P) Y.P.set(kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.Q) Y.Q.set(kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.S) Y.S.set(kv.first, trunc_dot(kv.second));
    Y.H = to_blocksparse(trunc_dot(S.H), Y.secs, Y.secs, {SZ(0, 0)});
    return Y;
}

// Mirror of grow_renorm for adding orbital p to the LEFT (environment grow). The env dot is
// the MOST significant factor (materialize_env: index = c*dim + r), so the C dot-slices are
// CONTIGUOUS row blocks: C_c[r,m] = C[c*dim + r, m], and O_Y = Σ_{c,d} C_cᵀ O_{cd} C_d.
RenormBlock grow_renorm_left(const RenormBlock& X, int p, const Integrals& ints,
                             const std::vector<int>& externals, const DenseMatrix& C) {
    const EnvDotOps S = build_env_dotblocks(X, p, ints, externals, /*with_factors=*/false,
                                            /*sys_normal=*/true, /*both=*/true);
    const int Dx = X.dim();
    const bool lossless = (C.rows() == 0);
    const int Mnew = lossless ? 4 * Dx : C.cols();

    std::array<DenseMatrix, 4> Cc;  // dot-slices of C: Cc[c](r,m) = C(c*Dx+r, m)
    if (!lossless)
        for (int c = 0; c < 4; ++c) {
            Cc[c] = DenseMatrix(Dx, Mnew, 0.0);
            for (int r = 0; r < Dx; ++r)
                for (int m = 0; m < Mnew; ++m) Cc[c](r, m) = C(c * Dx + r, m);
        }
    auto trunc_dot = [&](const DotOp& O) -> DenseMatrix {
        if (lossless) return materialize_env(O);
        DenseMatrix R(Mnew, Mnew, 0.0);
        for (int c = 0; c < 4; ++c)
            for (int d = 0; d < 4; ++d) {
                if (!O.has(c, d)) continue;
                const DenseMatrix blk = O.dense(c, d);
                add_scaled(R, matmul(transpose(Cc[c]), matmul(blk, Cc[d])), 1.0);
            }
        return R;
    };

    RenormBlock Y;
    Y.e.orbs = S.orbs;
    Y.e.dim = Mnew;

    if (lossless) {
        Y.qn = S.qn;
    } else {
        Y.qn.resize(Mnew);
        for (int m = 0; m < Mnew; ++m) {
            int best = 0;
            double bw = -1.0;
            for (int r = 0; r < C.rows(); ++r)
                if (std::fabs(C(r, m)) > bw) { bw = std::fabs(C(r, m)); best = r; }
            Y.qn[m] = S.qn[best];
        }
    }
    Y.setbasis();  // sector ranges of the renormalized basis (set before storing ops)

    const int nloc = static_cast<int>(S.orbs.size());
    Y.cre.resize(nloc);  // block-sparse renormalized site ops (e.cre/des stay empty: no dense store)
    Y.des.resize(nloc);
    for (int a = 0; a < nloc; ++a) {
        const int g = S.orbs[a];
        for (int s = 0; s < 2; ++s) {
            Y.cre[a][s] = to_blocksparse(trunc_dot(S.cre.at({g, s})), Y.secs, Y.secs, {dq_cre(s)});
            Y.des[a][s] = bs_transpose(Y.cre[a][s]);
        }
    }
    for (const auto& kv : S.A) Y.A.set(kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.B) Y.B.set(kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.P) Y.P.set(kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.Q) Y.Q.set(kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.S) Y.S.set(kv.first, trunc_dot(kv.second));
    Y.H = to_blocksparse(trunc_dot(S.H), Y.secs, Y.secs, {SZ(0, 0)});
    return Y;
}

namespace {
// trunc_dot_bs (block-sparse Cᵀ·O·C projection of a dot-operator) now lives in dotblocks.cpp so the
// fused-grow build path can call it per operator; declared in dotblocks.hpp.

// Project ALL entries of a SysDotOps/EnvDotOps operator map (key -> DotOp) through C in parallel,
// then insert the block-sparse results serially (std::map insertion is not thread-safe). The
// per-operator trunc_dot_bs projections are independent and BLAS is pinned to one thread, so this
// OpenMP loop is where grow's parallelism comes from. schedule(dynamic) balances uneven operators.
template <class SrcMap, class DstStore>
void project_map_bs(const SrcMap& src, DstStore& dst, const BlockC& C) {
    using Entry = typename SrcMap::value_type;  // std::pair<const Key, DotOp>
    std::vector<const Entry*> ents;
    ents.reserve(src.size());
    for (const Entry& e : src) ents.push_back(&e);
    std::vector<BlockSparseOp> out(ents.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < static_cast<long>(ents.size()); ++i)
        out[i] = trunc_dot_bs(ents[i]->second, C);
    for (std::size_t i = 0; i < ents.size(); ++i) dst.set(ents[i]->first, std::move(out[i]));
}
// Expand kept-basis sector ranges to a per-state QN vector (sector_ranges(qn) == keptSecs again,
// since sector_vecs leaves the kept columns sector-contiguous).
std::vector<SZ> qn_from_secs(const std::vector<SecRange>& secs, int dim) {
    std::vector<SZ> qn(dim);
    for (const SecRange& s : secs)
        for (int i = 0; i < s.len; ++i) qn[s.start + i] = s.q;
    return qn;
}
}  // namespace

RenormBlock grow_renorm_bs(const RenormBlock& X, int p, const Integrals& ints,
                           const std::vector<int>& externals, const BlockC& C) {
    if (C.empty())  // lossless (warm-up, block dim ≤ max_bond): dense grow_renorm, ops stored bs
        return grow_renorm(X, p, ints, externals, DenseMatrix());
    // FUSED build+project (no full 4·M dot-extended operator set ever materialized — that was the
    // dominant per-bond host transient at large M): set up Y's kept basis, then build_sys_dotblocks
    // projects each operator into Y the moment it is built. Y.orbs = X.orbs ∪ {p} (sys dot p last),
    // matching build_sys_dotblocks's internal orb order so the cre/des index alignment is correct.
    RenormBlock Y;
    Y.e.orbs = X.e.orbs;
    Y.e.orbs.push_back(p);
    Y.e.dim = C.keptDim;
    Y.qn = qn_from_secs(C.keptSecs, C.keptDim);  // sector_ranges(Y.qn) == C.keptSecs
    Y.setbasis();
    CProfScope _c("grow/construct");  // build + per-operator project, fused
    build_sys_dotblocks(X, p, ints, externals, /*with_factors=*/false,
                        /*sys_normal=*/true, /*both=*/true, &C, &Y);
    return Y;
}

// Route B (no A,B round-trip): the fap projection already left the just-formed A,B DEVICE-resident in
// `ctx` (D2D-accumulated), keyed by {family,k0..3,bra,ket}→offset in `layout`. Map each host A,B block
// (Y.A/Y.B, same bytes as the device copy) to its device offset, so the 8 complementary W·Astack calls
// (P,Q × s,t) REFERENCE the resident A,B — no host concat, no re-upload. complementary-operator Fig 1c: formed
// intermediates stay on the GPU. Bit-identical to the host path (the device copy == the host download).
static void register_ops_resident(const RenormBlock& Y,
                                  const std::map<std::array<int, 7>, std::size_t>& layout,
                                  GpuBondCtx& ctx) {
    // Map each host A,B block of Y to its device offset in the resident stash (from the fap keep-loop, keyed
    // {family,k0..3,bra,ket} in `layout`), so the next grow REFERENCES the predecessor's A,B (G1) and this
    // bond's wastack references its own A,B (Route B) — no re-upload. Only A,B are stashed: extending to
    // cre/S/H was measured net-negative (the residual staging-concat is C.slice, not cre/S/H).
    auto reg = [&](int fam, const OpStore<std::array<int, 4>>& S) {
        for (const auto& kv : S.m) {
            const std::array<int, 4>& k = kv.first;
            const BlockSparseOp& op = kv.second;
            for (int x = 0; x < op.nblocks(); ++x) {
                auto it = layout.find({fam, k[0], k[1], k[2], k[3], op.bra[x], op.ket[x]});
                if (it != layout.end()) ctx.register_resident(op.blk[x].data().data(), it->second);
            }
        }
    };
    reg(1, Y.A);
    reg(2, Y.B);
}

// GPU renormalization (complementary-operator 1:1, Stage 1c/2): same result as grow_renorm_bs, but built in FACTOR
// form (with_factors=true → no blk[16] materialization) with the FULL folded H (keep_h_fold=true,
// since the factor build otherwise de-folds H for the matvec), then projected on the GPU straight
// from the facs via trunc_dot_facs_gpu — the dot-transfer blocks are never materialized. Bit-faithful
// to grow_renorm_bs up to GPU dgemm roundoff. The block-parts referenced by the facs are the stored
// operators (streaming model preserved); no chunking. NOTE: projects per-operator for now (correctness
// + RAM); batching the projection across the bond's operators is the speed follow-up.
RenormBlock grow_renorm_bs_gpu(const RenormBlock& X, int p, const Integrals& ints,
                               const std::vector<int>& externals, const BlockC& C,
                               const GpuBondCtx* in_ctx, GpuBondCtx* out_ctx,
                               const std::function<void()>& on_sources_done, bool form_pq) {
    if (out_ctx) out_ctx->reset();  // clear stale ping-pong contents FIRST, so even the early-return
                                    // (lossless) path leaves out_ctx empty ⇒ the caller sees no valid stash
    if (C.empty())  // lossless (warm-up): no truncation → dense grow_renorm (CPU, ops stored bs)
        return grow_renorm(X, p, ints, externals, DenseMatrix());
    // complementary-operator 1:1 grow: ALL families (cre/A/B + S + H) are formed DIRECTLY from X's stored qops and projected
    // in ONE chunked device-resident pass — NO host build_*_dotblocks (no dot-recursion / bs_axpy copies).
    RenormBlock Y;
    Y.e.orbs = X.e.orbs;
    Y.e.orbs.push_back(p);  // sys dot p last: X.orbs ∪ {p}
    Y.e.dim = C.keptDim;
    Y.qn = qn_from_secs(C.keptSecs, C.keptDim);
    Y.setbasis();
    const int nloc = static_cast<int>(Y.e.orbs.size());
    Y.cre.resize(nloc);
    Y.des.resize(nloc);
    // Route B: keep the just-projected A,B DEVICE-resident (in abctx) for the P,Q forming — no round-trip.
    // G1: abctx is the caller's out_ctx (persists to the next grow) when given, else a local (dies here). The
    // projection REFERENCES in_ctx (the predecessor block's resident A,B) instead of re-uploading them.
    GpuBondCtx local_abctx;
    GpuBondCtx& abctx = out_ctx ? *out_ctx : local_abctx;  // reset above; refilled by the projection below
    std::map<std::array<int, 7>, std::size_t> ab_layout;
    std::map<std::array<int, 5>, BlockSparseOp> R;
    { CProfScope _t("grow/gpu_proj"); R = form_project_all_sys_gpu(X, p, ints, externals, C, &abctx, &ab_layout, in_ctx); }
    // X's host data is fully consumed by the projection (everything below reads R / Y / abctx);
    // let the caller free the old block NOW instead of holding it next to the fully-built Y.
    if (on_sources_done) on_sources_done();
    auto take = [&](std::array<int, 5> k) {
        auto it = R.find(k);
        return it != R.end() ? std::move(it->second) : BlockSparseOp();
    };
    for (int a = 0; a < nloc; ++a)
        for (int s = 0; s < 2; ++s) {
            Y.cre[a][s] = take({0, Y.e.orbs[a], s, 0, 0});
            Y.des[a][s] = bs_transpose(Y.cre[a][s]);
        }
    for (int gi : Y.e.orbs)
        for (int gj : Y.e.orbs)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    // Base-only store (M2d): the recipes emit only the canonical half.
                    if (gi * 2 + s < gj * 2 + t) Y.A.set({gi, gj, s, t}, take({1, gi, gj, s, t}));
                    if (gi * 2 + s <= gj * 2 + t) Y.B.set({gi, gj, s, t}, take({2, gi, gj, s, t}));
                }
    for (int i : externals)
        for (int s = 0; s < 2; ++s) Y.S.set({i, s}, take({3, i, s, 0, 0}));
    Y.H = take({4, 0, 0, 0, 0});
    // Renormalize the stored complementary qops P,Q (Eq 19). P,Q are LINEAR in A,B (Eqs 22-23), so
    // renormalizing them (Eqs 15-18) equals forming them from the already-renormalized A,B — the W·Astack
    // GEMM on the GPU. The A,B it reads are the device-resident copies (register_ops_resident maps the host
    // Y.A/Y.B blocks to their offsets in abctx) → no GPU→host→GPU round-trip. Bit-identical to the direct
    // Eqs-15-18 projection (gated ~1e-13); P,Q stay STORED qops.
    register_ops_resident(Y, ab_layout, abctx);  // needed by the G1 chain regardless of form_pq
    if (form_pq) {
        { CProfScope _t("grow/gpu_formP"); Y.P = form_comp_P_gpu(Y, ints, externals, &abctx); }
        { CProfScope _t("grow/gpu_formQ"); Y.Q = form_comp_Q_gpu(Y, ints, externals, &abctx); }
    }
    return Y;
}

// Project a pre-built EnvDotOps through C → the renormalized (truncated) block. Shared by the sweep
// (grow_renorm_left_bs) and the block-sparse warm-up (which builds S once, derives C from S.H, then
// reuses this). All operators stay block-sparse (Cᵀ·O·C via trunc_dot_bs) — no dense intermediate.
RenormBlock project_env_dotblocks(const EnvDotOps& S, const BlockC& C) {
    const int Mnew = C.keptDim;
    RenormBlock Y;
    Y.e.orbs = S.orbs;
    Y.e.dim = Mnew;
    Y.qn = qn_from_secs(C.keptSecs, Mnew);
    Y.setbasis();

    const int nloc = static_cast<int>(S.orbs.size());
    Y.cre.resize(nloc);  // store the block-sparse projection DIRECTLY (no dense intermediate)
    Y.des.resize(nloc);
#pragma omp parallel for schedule(dynamic, 1)  // distinct Y.cre[a]/Y.des[a]; S.cre.at = const read
    for (int a = 0; a < nloc; ++a) {
        const int g = S.orbs[a];
        for (int s = 0; s < 2; ++s) {
            Y.cre[a][s] = trunc_dot_bs(S.cre.at({g, s}), C);
            Y.des[a][s] = bs_transpose(Y.cre[a][s]);
        }
    }
    project_map_bs(S.A, Y.A, C);  // each Cᵀ·O·C projection runs in parallel (see project_map_bs)
    project_map_bs(S.B, Y.B, C);
    project_map_bs(S.P, Y.P, C);
    project_map_bs(S.Q, Y.Q, C);
    project_map_bs(S.S, Y.S, C);
    Y.H = trunc_dot_bs(S.H, C);
    return Y;
}

RenormBlock grow_renorm_left_bs(const RenormBlock& X, int p, const Integrals& ints,
                                const std::vector<int>& externals, const BlockC& C) {
    if (C.empty()) return grow_renorm_left(X, p, ints, externals, DenseMatrix());
    // FUSED build+project (see grow_renorm_bs): Y.orbs = {p} ∪ X.orbs (env dot p first), matching
    // build_env_dotblocks's internal orb order for cre/des index alignment.
    RenormBlock Y;
    Y.e.orbs = X.e.orbs;
    Y.e.orbs.insert(Y.e.orbs.begin(), p);
    Y.e.dim = C.keptDim;
    Y.qn = qn_from_secs(C.keptSecs, C.keptDim);
    Y.setbasis();
    CProfScope _c("grow/construct");  // build + per-operator project, fused
    build_env_dotblocks(X, p, ints, externals, /*with_factors=*/false,
                        /*sys_normal=*/true, /*both=*/true, /*only_h=*/false, &C, &Y);
    return Y;
}

// GPU env renormalization (complementary-operator 1:1, Stage 1c/2) — env mirror of grow_renorm_bs_gpu. Full-factor
// build (keep_h_fold: full folded H + full A,B,P,Q) with no blk[16] materialization, projected on the
// GPU from the facs via trunc_dot_facs_gpu. Bit-faithful to grow_renorm_left_bs.
RenormBlock grow_renorm_left_bs_gpu(const RenormBlock& X, int p, const Integrals& ints,
                                    const std::vector<int>& externals, const BlockC& C,
                                    const GpuBondCtx* in_ctx, GpuBondCtx* out_ctx,
                                    const std::function<void()>& on_sources_done, bool form_pq) {
    if (out_ctx) out_ctx->reset();  // clear stale ping-pong contents FIRST (see grow_renorm_bs_gpu)
    if (C.empty()) return grow_renorm_left(X, p, ints, externals, DenseMatrix());
    // complementary-operator 1:1 grow: ALL families (cre/A/B + S + H) formed DIRECTLY from X's stored qops and projected in
    // ONE chunked device-resident pass — NO host build_*_dotblocks (no dot-recursion / bs_axpy copies).
    RenormBlock Y;
    Y.e.orbs = {p};  // env dot p first: {p} ∪ X.orbs
    Y.e.orbs.insert(Y.e.orbs.end(), X.e.orbs.begin(), X.e.orbs.end());
    Y.e.dim = C.keptDim;
    Y.qn = qn_from_secs(C.keptSecs, C.keptDim);
    Y.setbasis();
    const int nloc = static_cast<int>(Y.e.orbs.size());
    Y.cre.resize(nloc);
    Y.des.resize(nloc);
    // Route B: keep the just-projected A,B DEVICE-resident (in abctx) for the P,Q forming — no round-trip.
    // G1: abctx is the caller's out_ctx (persists) when given; the projection REFERENCES in_ctx (the
    // predecessor block's resident A,B) instead of re-uploading them. See grow_renorm_bs_gpu.
    GpuBondCtx local_abctx;
    GpuBondCtx& abctx = out_ctx ? *out_ctx : local_abctx;  // reset above; refilled by the projection below
    std::map<std::array<int, 7>, std::size_t> ab_layout;
    std::map<std::array<int, 5>, BlockSparseOp> R;
    { CProfScope _t("grow/gpu_proj"); R = form_project_all_env_gpu(X, p, ints, externals, C, &abctx, &ab_layout, in_ctx); }
    // X's host data is fully consumed by the projection (see grow_renorm_bs_gpu).
    if (on_sources_done) on_sources_done();
    auto take = [&](std::array<int, 5> k) {
        auto it = R.find(k);
        return it != R.end() ? std::move(it->second) : BlockSparseOp();
    };
    for (int a = 0; a < nloc; ++a)
        for (int s = 0; s < 2; ++s) {
            Y.cre[a][s] = take({0, Y.e.orbs[a], s, 0, 0});
            Y.des[a][s] = bs_transpose(Y.cre[a][s]);
        }
    for (int gi : Y.e.orbs)
        for (int gj : Y.e.orbs)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    // Base-only store (M2d): the recipes emit only the canonical half.
                    if (gi * 2 + s < gj * 2 + t) Y.A.set({gi, gj, s, t}, take({1, gi, gj, s, t}));
                    if (gi * 2 + s <= gj * 2 + t) Y.B.set({gi, gj, s, t}, take({2, gi, gj, s, t}));
                }
    for (int i : externals)
        for (int s = 0; s < 2; ++s) Y.S.set({i, s}, take({3, i, s, 0, 0}));
    Y.H = take({4, 0, 0, 0, 0});
    // Renormalize the stored complementary qops P,Q (Eq 19). P,Q are LINEAR in A,B (Eqs 22-23), so
    // renormalizing them (Eqs 15-18) equals forming them from the already-renormalized A,B — the W·Astack
    // GEMM on the GPU. The A,B it reads are the device-resident copies (register_ops_resident maps the host
    // Y.A/Y.B blocks to their offsets in abctx) → no GPU→host→GPU round-trip. Bit-identical to the direct
    // Eqs-15-18 projection (gated ~1e-13); P,Q stay STORED qops.
    register_ops_resident(Y, ab_layout, abctx);  // needed by the G1 chain regardless of form_pq
    if (form_pq) {
        { CProfScope _t("grow/gpu_formP"); Y.P = form_comp_P_gpu(Y, ints, externals, &abctx); }
        { CProfScope _t("grow/gpu_formQ"); Y.Q = form_comp_Q_gpu(Y, ints, externals, &abctx); }
    }
    return Y;
}

RenormBlock truncate_block(const RenormBlock& B, const DenseMatrix& C) {
    if (C.rows() == 0) return B;  // lossless
    RenormBlock Y;
    Y.e.orbs = B.e.orbs;
    Y.e.dim = C.cols();
    // kept-state quantum numbers: dominant component of each kept column.
    Y.qn.resize(C.cols());
    for (int m = 0; m < C.cols(); ++m) {
        int best = 0; double bw = -1.0;
        for (int r = 0; r < C.rows(); ++r)
            if (std::fabs(C(r, m)) > bw) { bw = std::fabs(C(r, m)); best = r; }
        Y.qn[m] = B.qn[best];
    }
    Y.setbasis();  // sector ranges of the truncated basis (set before storing ops)
    // Project the block-sparse site ops via dense Cᵀ O C (densify B's ops on read), store block-sparse.
    Y.des.resize(B.e.nloc());
    Y.cre.resize(B.e.nloc());
    for (int i = 0; i < B.e.nloc(); ++i)
        for (int s = 0; s < 2; ++s) {
            Y.cre[i][s] = to_blocksparse(trunc(B.cred(i, s), C), Y.secs, Y.secs, {dq_cre(s)});
            // des = cre^T is a global invariant (every grow/project site constructs it that way);
            // deriving it here too — instead of independently projecting desd — keeps the invariant
            // exact so the serializer can regenerate des on load instead of storing it.
            Y.des[i][s] = bs_transpose(Y.cre[i][s]);
        }
    for (const auto& kv : B.A.m) Y.A.set(kv.first, trunc(B.A.at(kv.first), C));
    for (const auto& kv : B.B.m) Y.B.set(kv.first, trunc(B.B.at(kv.first), C));
    for (const auto& kv : B.P.m) Y.P.set(kv.first, trunc(B.P.at(kv.first), C));
    for (const auto& kv : B.Q.m) Y.Q.set(kv.first, trunc(B.Q.at(kv.first), C));
    for (const auto& kv : B.S.m) Y.S.set(kv.first, trunc(B.S.at(kv.first), C));
    Y.H = to_blocksparse(trunc(B.Hd(), C), Y.secs, Y.secs, {SZ(0, 0)});
    return Y;
}

}  // namespace dmrg
