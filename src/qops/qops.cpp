#include "qops/qops.hpp"

#include "qops/coupled.hpp"      // dot_pair / n_dot_states — the centre-site index space
#include "qops/explicit_su2.hpp" // the SU(2) init block: reductions of the explicit operators
#include "qops/site_su2.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/cprof.hpp"
#include "common/site.hpp"
#include "qops/config.hpp"    // qops_cfg — pq_stored (mode-A recursive P/Q)
#include "qops/cuda_gemm.hpp" // GpuBondCtx (per-bond device-resident A,B for the P,Q forming)
#include "qops/dotblocks.hpp"
#include "qops/mpi.hpp"       // qops_pair_owner / allgather — distributed-grow A/B replication
#include "qops/mpi_ops.hpp"   // qops_allreduce_bsops — S/H partial completion
#include "qops/serialize.hpp" // write_bsop/read_bsop — the A/B allgather wire format

namespace dmrg {

namespace {

// Embed a single-site 4x4 operator at local position `pos` of an m-site block:
// parity P on sites to the left (Jordan-Wigner string), the operator at `pos`,
// identity to the right. Site 0 is the most significant tensor factor. Matches
// build_full_hamiltonian so the two agree when the block spans all orbitals.
DenseMatrix embed(const DenseMatrix& op, int pos, int m, const DenseMatrix& P, const DenseMatrix& I) {
    DenseMatrix full;
    bool started = false;
    for (int j = 0; j < m; ++j) {
        const DenseMatrix& f = (j < pos) ? P : (j == pos ? op : I);
        if (!started) {
            full = f;
            started = true;
        }
        else {
            full = kron(full, f);
        }
    }
    return full;
}

void add_scaled(DenseMatrix& dst, const DenseMatrix& src, double s) {
    for (std::size_t n = 0; n < dst.data().size(); ++n)
        dst.data()[n] += s * src.data()[n];
}

} // namespace

ExplicitBlock build_explicit_block(const std::vector<int>& orbs) {
    const int m = static_cast<int>(orbs.size());
    if (m < 1 || m > 6)
        throw std::runtime_error("build_explicit_block: block size out of range");

    const SiteOperators so = make_site_operators();
    const DenseMatrix I = so.identity.to_dense();
    const DenseMatrix P = so.parity.to_dense();
    const std::array<DenseMatrix, 2> cre_site = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> des_site = {so.des_up.to_dense(), so.des_dn.to_dense()};

    ExplicitBlock blk;
    blk.orbs = orbs;
    blk.dim = 1 << (2 * m); // 4^m
    blk.des.resize(m);
    blk.cre.resize(m);
    for (int i = 0; i < m; ++i)
        for (int s = 0; s < 2; ++s) {
            blk.des[i][s] = embed(des_site[s], i, m, P, I);
            blk.cre[i][s] = embed(cre_site[s], i, m, P, I);
        }
    return blk;
}

ExplicitBlock grow_block(const ExplicitBlock& L, int new_orb, const std::vector<int>* NL_in) {
    const SiteOperators so = make_site_operators();
    const std::array<DenseMatrix, 2> sc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> sd = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Isite = so.identity.to_dense();

    // Parity operator P^L = diag((-1)^N) on the left block. For a truncated/renormalized
    // L the basis index is not an occupation pattern, so the caller passes the correct
    // (qn-derived) particle numbers; otherwise fall back to decoding the index.
    const std::vector<int> NL = NL_in ? *NL_in : block_particle_numbers(L);
    DenseMatrix PL(L.dim, L.dim, 0.0);
    for (int i = 0; i < L.dim; ++i)
        PL(i, i) = (NL[i] & 1) ? -1.0 : 1.0;

    ExplicitBlock S;
    S.orbs = L.orbs;
    S.orbs.push_back(new_orb);
    const int nl = L.nloc();
    S.dim = L.dim * 4;
    S.des.resize(nl + 1);
    S.cre.resize(nl + 1);
    for (int i = 0; i < nl; ++i)
        for (int s = 0; s < 2; ++s) {
            S.des[i][s] = kron(L.des[i][s], Isite); // a_iσ^L ⊗ I
            S.cre[i][s] = kron(L.cre[i][s], Isite);
        }
    for (int s = 0; s < 2; ++s) {
        S.des[nl][s] = kron(PL, sd[s]); // P^L ⊗ a_pσ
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
                if (hij != 0.0)
                    add_scaled(H, matmul(blk.cre[i][s], blk.des[j][s]), hij);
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
                            const double v = ints.v(blk.orbs[i], blk.orbs[j], blk.orbs[k], blk.orbs[l], s, t);
                            if (v == 0.0)
                                continue;
                            add_scaled(G, D[Didx(k, l, t)], v);
                            any = true;
                        }
                    if (any)
                        add_scaled(H, matmul(matmul(blk.cre[i][s], G), blk.des[j][s]), 0.5);
                }

    return H;
}

std::vector<int> block_particle_numbers(const ExplicitBlock& blk) {
    const int m = blk.nloc();
    std::vector<int> N(blk.dim, 0);
    for (int idx = 0; idx < blk.dim; ++idx) {
        int n = 0;
        for (int j = 0; j < m; ++j)
            n += kSiteN[(idx >> (2 * (m - 1 - j))) & 3];
        N[idx] = n;
    }
    return N;
}

DenseMatrix comp_S(const ExplicitBlock& X, const Integrals& ints, int i, int sigma) {
    DenseMatrix S(X.dim, X.dim, 0.0);
    const int m = X.nloc();
    // ½ Σ_{j∈X} h_ij^σ a_jσ
    for (int j = 0; j < m; ++j) {
        const double h = ints.h(i, X.orbs[j], sigma);
        if (h != 0.0)
            add_scaled(S, X.des[j][sigma], 0.5 * h);
    }
    // Σ_{jkl∈X,τ} (ij|kl)^{στ} a†_kτ a_lτ a_jσ. e1 pair (i,j) → σ, e2 pair (k,l) → τ.
    for (int j = 0; j < m; ++j)
        for (int k = 0; k < m; ++k)
            for (int l = 0; l < m; ++l)
                for (int t = 0; t < 2; ++t) {
                    const double v = ints.v(i, X.orbs[j], X.orbs[k], X.orbs[l], sigma, t);
                    if (v == 0.0)
                        continue;
                    add_scaled(S, matmul(matmul(X.cre[k][t], X.des[l][t]), X.des[j][sigma]), v);
                }
    return S;
}

DenseMatrix comp_P(const ExplicitBlock& X, const Integrals& ints, int i, int j, int s, int t) {
    DenseMatrix P(X.dim, X.dim, 0.0);
    const int m = X.nloc();
    // P_ij^{στ} = ½ Σ_{kl∈X} (ik|jl) a_lτ a_kσ. The ½ (flat, NOT KY09's (1−½δ_στ))
    // is correct for our UNRESTRICTED i,j,σ,τ sum: each operator pair is counted
    // twice — via (i,j,σ,τ) and (j,i,τ,σ) — so ½+½=1 for both σ=τ and σ≠τ.
    // (ik|jl)^{στ}: a_lτ a_kσ ⇒ e1 pair (i,k) → σ=s, e2 pair (j,l) → τ=t.
    for (int k = 0; k < m; ++k)
        for (int l = 0; l < m; ++l) {
            const double v = ints.v(i, X.orbs[k], j, X.orbs[l], s, t);
            if (v == 0.0)
                continue;
            add_scaled(P, matmul(X.des[l][t], X.des[k][s]), 0.5 * v);
        }
    return P;
}

DenseMatrix comp_Q(const ExplicitBlock& X, const Integrals& ints, int i, int j, int s, int t) {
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
                    if (v != 0.0)
                        add_scaled(Q, matmul(X.cre[k][lam], X.des[l][lam]), v);
                }
    // − Σ_{kl∈X} (il|kj)^{στ} a†_kτ a_lσ  (exchange): e1 pair (i,l) → σ=s, e2 pair (k,j) → τ=t.
    for (int k = 0; k < m; ++k)
        for (int l = 0; l < m; ++l) {
            const double v = ints.v(i, X.orbs[l], X.orbs[k], j, s, t);
            if (v == 0.0)
                continue;
            add_scaled(Q, matmul(X.cre[k][t], X.des[l][s]), -v);
        }
    return Q;
}

// ===========================  Renormalized blocks  =========================

namespace {

// O' = Cᵀ O C  (truncate). Empty C (rows==0) → keep O unchanged (lossless).
DenseMatrix trunc(const DenseMatrix& O, const DenseMatrix& C) {
    if (C.rows() == 0)
        return O;
    return matmul(matmul(transpose(C), O), C);
}

// Kept-state quantum numbers of a truncation C: column m gets the QN of its dominant
// (largest |C(r,m)|) raw component r. rowQn holds one QN per row of C. Valid because the
// kept columns are sector-pure (sector_vecs / decimate output).
std::vector<SZ> dominant_qn(const DenseMatrix& C, const std::vector<SZ>& rowQn) {
    std::vector<SZ> qn(C.cols());
    for (int m = 0; m < C.cols(); ++m) {
        int best = 0;
        double bw = -1.0;
        for (int r = 0; r < C.rows(); ++r)
            if (std::fabs(C(r, m)) > bw) {
                bw = std::fabs(C(r, m));
                best = r;
            }
        qn[m] = rowQn[best];
    }
    return qn;
}

} // namespace

namespace {

// The SU(2) single-orbital block: every stored operator is the Wigner-Eckart reduction of the
// explicit one (site_su2 for the normal operators, the explicit complementary tensors for the
// externals), in the same stores and key slots the U(1) block uses — keys (i, j, 2k, 0) / (i, 0).
RenormBlock init_renorm_block_su2(int orb, const Integrals& ints, const std::vector<int>& externals) {
    RenormBlock B;
    B.e = build_explicit_block({orb});
    // The renormalized basis counts MULTIPLETS: three, not the four Fock states the explicit
    // operators (e.cre/e.des, still 4 × 4 and used below to form the complementary tensors) act on.
    B.e.dim = n_dot_states();
    for (int a = 0; a < n_dot_states(); ++a)
        B.qn.push_back(dot_qn(a));
    B.setbasis();
    const SiteSU2& site = site_su2();
    B.A.set({orb, orb, 0, 0}, from_reduced(site.a0, B.secs)); // A^1_pp vanishes identically
    B.B.set({orb, orb, 0, 0}, from_reduced(site.b0, B.secs));
    B.B.set({orb, orb, 2, 0}, from_reduced(site.b2, B.secs));
    const SU2Basis basis = explicit_su2_basis(1);
    for (int i : externals) {
        B.S.set({i, 0}, from_reduced(su2_reduce(basis, comp_S_su2(B.e, ints, i), 1, -1), B.secs));
        for (int j : externals)
            for (const int two_k : {0, 2}) {
                // Base-only store, canonical iff i <= j (fetch2); A^1-type pairs vanish on i == j.
                if (i < j || (i == j && two_k == 0))
                    B.P.set({i, j, two_k, 0},
                            from_reduced(su2_reduce(basis, comp_P_su2(B.e, ints, i, j, two_k), two_k, -2), B.secs));
                if (i <= j)
                    B.Q.set({i, j, two_k, 0},
                            from_reduced(su2_reduce(basis, comp_Q_su2(B.e, ints, i, j, two_k), two_k, 0), B.secs));
            }
    }
    B.H = from_reduced(site_su2_hamiltonian(ints.h(orb, orb), ints.v(orb, orb, orb, orb)), B.secs);
    B.cre.resize(1);
    B.des.resize(1);
    B.cre[0][0] = from_reduced(site.cre, B.secs);
    B.des[0][0] = bs_adjoint(B.cre[0][0], 1, B.secs); // ~a = adj(a†): c_adj per block
    return B;
}

} // namespace

RenormBlock init_renorm_block(int orb, const Integrals& ints, const std::vector<int>& externals) {
    if (sym_mode() == SymMode::SU2)
        return init_renorm_block_su2(orb, ints, externals);
    RenormBlock B;
    B.e = build_explicit_block({orb});
    B.qn.clear();
    for (int a = 0; a < n_dot_states(); ++a)
        B.qn.push_back(dot_qn(a));
    B.setbasis();
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            // Base-only store (KY09 §III.A): same-orbital keys — A canonical iff s<t
            // (A^{ss}_ii = 0), B iff s<=t.
            if (s < t)
                B.A.set({orb, orb, s, t}, matmul(B.e.cre[0][s], B.e.cre[0][t]));
            if (s <= t)
                B.B.set({orb, orb, s, t}, matmul(B.e.cre[0][s], B.e.des[0][t]));
        }
    for (int i : externals) {
        for (int s = 0; s < 2; ++s)
            B.S.set({i, s}, comp_S(B.e, ints, i, s));
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    // Base-only store: P antisymmetric like A (strict), Q paired like B.
                    if (i * 2 + s < j * 2 + t)
                        B.P.set({i, j, s, t}, comp_P(B.e, ints, i, j, s, t));
                    if (i * 2 + s <= j * 2 + t)
                        B.Q.set({i, j, s, t}, comp_Q(B.e, ints, i, j, s, t));
                }
    }
    B.H = to_blocksparse(block_hamiltonian(B.e, ints), B.secs, B.secs, {OpSym{0, 0}});
    // Block-sparse renormalized site operators (from this 1-orbital block's dense explicit ops).
    B.cre.resize(B.e.nloc());
    B.des.resize(B.e.nloc());
    for (int i = 0; i < B.e.nloc(); ++i)
        for (int s = 0; s < 2; ++s) {
            B.cre[i][s] = to_blocksparse(B.e.cre[i][s], B.secs, B.secs, sym_cre(s));
            // des = cre^T invariant (see RenormBlock): bit-identical to extracting e.des
            // (both copy the same dense values), and it lets the serializer skip des.
            B.des[i][s] = bs_transpose(B.cre[i][s]);
        }
    return B;
}

// Empty (vacuum) block: dimension 1, the |0> state, no orbitals. Used as the boundary
// "L block" of bond 0 (sys = vacuum ⊗ dot c1) and "R block" of bond K-2 (env = dot c2 ⊗
// vacuum), so the edge bonds become regular build_sys/env_dotblocks calls and the matvec
// covers every bond uniformly. All block operators vanish (empty orbital sums): H=0,
// and the complementary S/P/Q are 1×1 zeros for every external orbital (no a,A,B — the block
// has no orbitals). build_sys/env_dotblocks then add only the dot-site contributions.
RenormBlock init_vacuum_block(const std::vector<int>& externals) {
    RenormBlock B;
    B.e.orbs = {}; // no orbitals
    B.e.dim = 1;   // the vacuum state |0>
    B.qn = {SZ(0, 0)};
    B.setbasis();
    const DenseMatrix zero(1, 1, 0.0);
    for (int i : externals) {
        for (int s = 0; s < n_one_channels(); ++s)
            B.S.set({i, s}, zero);
        for (int j : externals)
            for (const std::array<int, 2>& st : pair_channels()) {
                B.P.set({i, j, st[0], st[1]}, zero);
                B.Q.set({i, j, st[0], st[1]}, zero);
            }
    }
    B.H = to_blocksparse(zero, B.secs, B.secs, {OpSym{0, 0}}); // 1×1 zero; cre/des empty (no orbitals)
    return B;
}

// Contract in qops.hpp: the resolved store-distribution mask.
int qops_dist_stores_mask() {
    const int d = qops_cfg().dist_stores;
    if (qops_mpi().size <= 1)
        return 0;
    return d < 0 ? 3 : d; // auto: everything the audit has cleared (S + cre/des)
}

namespace {

// Multi-rank completion of the grow's PARTIAL S/H: the grow paths assemble S/H from owned
// contribution subsets only (the CPU/dense builders via zero-weighted off-owner calls, the GPU
// grow via filter_sh_recipe); the rank-ordered union merge completes every S_p and H
// identically on every rank (the paper's "communication of Ŝp and Ĥ"). No-op at 1 rank.
//
// Completed in BUDGET-SIZED GROUPS of keys rather than in one call: the set is ~K·M² doubles and the
// flat merge packs a second copy of whatever it is handed, so a single call held the whole set TWICE
// — tens of GB per bond at production scale, and neither copy shrinks with the rank count.
// `stub_foreign` says the caller drops the foreign values right afterwards anyway (the
// distributed-store grow): then each group's foreign keys become stubs the moment that group is
// complete, so the resident set SHRINKS as the merge walks it instead of peaking at its full size.
// H is replicated — every rank keeps it — and rides in the final group.
void allreduce_grow_sh(RenormBlock& Y, bool stub_foreign = false) {
    if (qops_mpi().size <= 1)
        return;
    const std::size_t budget = qops_forming_budget_doubles();
    // Group sizes must be RANK-UNIFORM: the partials have divergent structures (that is what the
    // union merge repairs), so the local stored size differs per rank and grouping by it would give
    // the ranks different group boundaries — the collectives would then pair up across groups and
    // read each other's key streams as garbage. The Δq-allowed extent of S(i,s) over the block's
    // sectors depends only on the (rank-uniform) basis, so it is the same measure everywhere.
    const auto uniform_elems = [&Y](const std::array<int, 2>& k) {
        const SZ dq(-1, k[1] == 0 ? -1 : +1); // comp-S annihilates one electron of spin k[1]
        std::size_t n = 0;
        for (std::size_t ob = 0; ob < Y.secs.size(); ++ob)
            for (std::size_t ok = 0; ok < Y.secs.size(); ++ok)
                if (Y.secs[ob].q == Y.secs[ok].q + dq)
                    n += static_cast<std::size_t>(Y.secs[ob].len) * Y.secs[ok].len;
        return n;
    };
    std::vector<BlockSparseOp*> ops;
    std::vector<std::array<int, 2>> keys; // parallel to ops; {-1,-1} marks H
    std::size_t acc = 0;
    auto flush = [&]() {
        if (ops.empty())
            return;
        qops_allreduce_bsops(ops);
        if (stub_foreign)
            for (std::size_t i = 0; i < ops.size(); ++i)
                if (keys[i][0] >= 0 && qops_s_term_owner(keys[i][0], keys[i][1]) != qops_mpi().rank)
                    bs_to_stub(*ops[i]);
        ops.clear();
        keys.clear();
        acc = 0;
    };
    for (auto& kv : Y.S.m) {
        ops.push_back(&kv.second);
        keys.push_back(kv.first);
        acc += uniform_elems(kv.first);
        if (acc >= budget)
            flush(); // group full: complete it and release what this rank drops
    }
    ops.push_back(&Y.H);
    keys.push_back({-1, -1});
    flush();
}

// Distribution audit (DMRG_QOPS_POISON_FOREIGN, np>1): overwrite the VALUES of every cre/des/S
// entry whose (orbital, spin) this rank does not own (qops_s_term_owner — the key a distributed
// store would use) with NaN, right after the block is completed. A consumer that reads a foreign
// VALUE poisons its result and the gates fail loudly — enumerating exactly the reads a
// distributed store must eliminate or transport. Structure (keys, dims, Δq) is untouched: it
// stays replicated under distribution, and the rank-uniform recipe/region enumeration and the
// zero-weight completion slots depend on it. A/B are already owned-share; H stays replicated.
// Resolved distribution mask (config.hpp dist_stores): auto = distribute everything the audit
// has cleared. Applies only to the truncating GPU grow — lossless/warm-up blocks are small and
// stay replicated.

// Distributed store split: foreign-owned entries drop their VALUES and keep a structural stub
// (keys, dims, diagonal) — the rank-uniform recipe/region enumeration reads only structure, and
// every value consumer is owner-aligned (proven by the DMRG_QOPS_POISON_FOREIGN audit). The
// owner keeps the full operator; the union of owners reconstructs everything.
void distribute_stores(RenormBlock& Y) {
    const int mask = qops_dist_stores_mask();
    if (!mask)
        return;
    if (mask & 1)
        for (std::size_t a = 0; a < Y.e.orbs.size(); ++a)
            for (int s = 0; s < 2; ++s)
                if (qops_s_term_owner(Y.e.orbs[a], s) != qops_mpi().rank) {
                    if (a < Y.cre.size())
                        bs_to_stub(Y.cre[a][s]);
                    if (a < Y.des.size())
                        bs_to_stub(Y.des[a][s]);
                }
    if (mask & 2)
        for (auto& kv : Y.S.m)
            if (qops_s_term_owner(kv.first[0], kv.first[1]) != qops_mpi().rank)
                bs_to_stub(kv.second);
}

void poison_foreign_ops(RenormBlock& Y) {
    if (!qops_cfg().poison_foreign || qops_mpi().size <= 1)
        return;
    if (qops_cfg().debug)
        std::fprintf(stderr,
                     "[poison] rank %d: block nloc=%zu M=%d mask=%d\n",
                     qops_mpi().rank,
                     Y.e.orbs.size(),
                     Y.dim(),
                     qops_cfg().poison_foreign);
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    auto fill = [&](BlockSparseOp& op) {
        for (DenseMatrix& b : op.blk)
            std::fill(b.data().begin(), b.data().end(), qnan);
    };
    // Device mode: foreign cre/des are stubs whose only bytes are the bs_to_stub diagonals of
    // OFF-diagonal blocks — semantically dead, and provably result-inert (the device run equals
    // the host-window run exactly). Poisoning them just trips legitimate structural copies, so
    // the cd audit is a no-op here; the device design's sharp audit is the stub solve itself.
    if ((qops_cfg().poison_foreign & 1) && !qops_cd_device_mode())
        for (std::size_t a = 0; a < Y.e.orbs.size(); ++a)
            for (int s = 0; s < 2; ++s)
                if (qops_s_term_owner(Y.e.orbs[a], s) != qops_mpi().rank) {
                    // Sub-masks 4/8 poison only cre / only des — the audit's bisection knobs.
                    const int pf = qops_cfg().poison_foreign;
                    if (a < Y.cre.size() && !(pf & 8))
                        fill(Y.cre[a][s]);
                    if (a < Y.des.size() && !(pf & 4))
                        fill(Y.des[a][s]);
                }
    if (qops_cfg().poison_foreign & 2)
        for (auto& kv : Y.S.m)
            if (qops_s_term_owner(kv.first[0], kv.first[1]) != qops_mpi().rank)
                fill(kv.second);
}

} // namespace

// Transient rehydration of the distributed cre/des for a consumer window that needs foreign
// VALUES (the grow's new-site cross terms; the measurement/RDM passes): each entry's owner
// broadcasts its full operator, receivers restore the values in place; des is rebuilt as the
// transpose (the grow's own invariant), halving the wire volume. The pager copy was saved in the
// localized state, so nothing hydrated ever reaches disk. Collective when active — the mask and
// the audit flag decide identically on every rank.
void qops_hydrate_cd(RenormBlock& X, bool force_host) {
    const bool audit = (qops_cfg().poison_foreign & 1) != 0;
    if (qops_mpi().size <= 1 || X.dim() == 0 || !((qops_dist_stores_mask() & 1) || audit))
        return;
    // Device mode: the per-bond device region covers every executor read — no host window. The
    // measurement hook forces the host path (its passes read host values element-wise).
    if (!force_host && qops_cd_device_mode())
        return;
    if (X.cd_hydrated)
        return; // window already open (the solve's window feeds the grow)

    CProfScope _h("grow/hydrate_cd");
    // ONE packed collective, NO serialization: the block STRUCTURE (keys, dims) is rank-uniform —
    // stubs keep it — so the slot layout is computable locally and only the raw VALUES move.
    // Owners memcpy their blocks into the layout, a single region sum (device collective over
    // NVLink when NCCL is up; disjoint slots + zeros = an exact broadcast) completes it, and the
    // receivers memcpy back — rebuilding des as the transpose (the grow's own invariant, halving
    // the wire). The earlier write_bsop/stringstream round-trip copied every window several times
    // through host memory and dominated the hydration cost at scale.
    const std::size_t ne = X.e.orbs.size() * 2;
    std::vector<std::size_t> off(ne + 1, 0);
    for (std::size_t i = 0; i < ne; ++i) {
        std::size_t n = 0;
        if (i / 2 < X.cre.size()) {
            const BlockSparseOp& op = X.cre[i / 2][i & 1];
            for (int x = 0; x < op.nblocks(); ++x)
                n += static_cast<std::size_t>(op.brows(x)) * op.bcols(x);
        }
        off[i + 1] = off[i] + n;
    }
    if (off[ne] == 0) {
        X.cd_hydrated = true;
        return;
    }
    std::vector<double> region(off[ne], 0.0);
#pragma omp parallel for schedule(dynamic, 1)
    for (long ii = 0; ii < static_cast<long>(ne); ++ii) {
        const std::size_t i = static_cast<std::size_t>(ii);
        if (i / 2 >= X.cre.size())
            continue;
        if (qops_s_term_owner(X.e.orbs[i / 2], static_cast<int>(i & 1)) != qops_mpi().rank)
            continue;
        const BlockSparseOp& op = X.cre[i / 2][i & 1]; // owner's copy is FULL
        std::size_t o = off[i];
        for (int x = 0; x < op.nblocks(); ++x) {
            const std::size_t n = op.blk[x].data().size();
            std::memcpy(region.data() + o, op.blk[x].data().data(), n * sizeof(double));
            o += n;
        }
    }
    if (qops_nccl_available())
        gpu_allreduce_host_region(region.data(), region.size());
    else
        qops_allreduce_sum(region.data(), region.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (long ii = 0; ii < static_cast<long>(ne); ++ii) {
        const std::size_t i = static_cast<std::size_t>(ii);
        if (i / 2 >= X.cre.size())
            continue;
        const std::size_t a = i / 2;
        const int s2 = static_cast<int>(i & 1);
        if (qops_s_term_owner(X.e.orbs[a], s2) == qops_mpi().rank)
            continue;
        BlockSparseOp& op = X.cre[a][s2];
        std::size_t o = off[i];
        std::vector<const double*> dying; // replaced stub vectors — scrub their registry keys
        for (int x = 0; x < op.nblocks(); ++x) {
            const int r = op.brows(x), c = op.bcols(x);
            DenseMatrix m(r, c, 0.0);
            std::memcpy(m.data().data(), region.data() + o, static_cast<std::size_t>(r) * c * sizeof(double));
            if (!op.blk[static_cast<std::size_t>(x)].data().empty())
                dying.push_back(op.blk[static_cast<std::size_t>(x)].data().data());
            op.blk[static_cast<std::size_t>(x)] = std::move(m);
            o += static_cast<std::size_t>(r) * c;
        }
        op.vrows.clear(); // full again — no longer a stub
        op.vcols.clear();
        if (a < X.des.size()) {
            for (const DenseMatrix& b : X.des[a][s2].blk)
                if (!b.data().empty())
                    dying.push_back(b.data().data());
            X.des[a][s2] = bs_transpose(op);
        }
        qops_gpu_purge_host_keys(dying);
    }
    X.cd_hydrated = true;
}

// Resolved cd-device mode: hydrate the distributed cre/des into a DEVICE region instead of the
// host stores. Auto = on whenever the cre/des distribution is active (the whole point of the
// distribution is removing the foreign values from host RAM); 0 = host windows as before.
bool qops_cd_device_mode() {
    const int d = qops_cfg().cd_device;
    if (!(qops_dist_stores_mask() & 1))
        return false;
    return d < 0 ? true : d != 0; // auto = ON (validated end to end; 0 = host windows)
}

// Device-side hydration of BOTH solve blocks into one per-bond region (cuda_gemm.hpp
// qops_cd_ctx_set): rank-uniform slot layout from the stub structure — ALL cre slots first, then
// all des slots — owners H2D their full cre blocks, ONE region sum over the CRE HALF completes the
// union, a device transpose derives every des block from its cre block, and the STUB block pointers
// are registered — every GpuBondCtx chain resolves them as its last resort, so the matvec plan and
// the grow executor read the region while the host stores stay stubs for good. alloc_resident
// re-zeroes the region and clears the registry, so one call per bond covers both blocks.
namespace {
bool g_cd_pending = false;
} // namespace
void qops_hydrate_cd_wait() {
    if (!g_cd_pending)
        return;
    CProfScope _w("bond/hydrate_cd-wait");
    gpu_cd_allreduce_end();
    g_cd_pending = false;
}
// Each block is downloaded into its true dimensions; a key registered transposed (des on its cre
// slot) arrives transposed and is transposed back on the host.
// SINGLE-THREADED BY CONTRACT: the download bounces through one shared pinned staging buffer, so
// concurrent calls would read each other's bytes. Callers that need many operators materialize
// them in a serial pass before starting their threads.
namespace {
template <class Lookup>
BlockSparseOp fetch_host_via(const BlockSparseOp& stub, Lookup lookup, const char* missing) {
    BlockSparseOp out = stub;
    out.vrows.clear();
    out.vcols.clear();
    for (int x = 0; x < stub.nblocks(); ++x) {
        const int r = stub.brows(x), c = stub.bcols(x);
        const std::size_t n = static_cast<std::size_t>(r) * static_cast<std::size_t>(c);
        DenseMatrix m(r, c, 0.0);
        if (n) {
            bool tr = false;
            const double* dev = lookup(stub.blk[static_cast<std::size_t>(x)].data().data(), &tr);
            if (!dev)
                throw std::runtime_error(missing);
            if (!tr) {
                gpu_region_download(m.data().data(), dev, n);
            }
            else {
                DenseMatrix t(c, r, 0.0);
                gpu_region_download(t.data().data(), dev, n);
                m = transpose(t);
            }
        }
        out.blk[static_cast<std::size_t>(x)] = std::move(m);
    }
    return out;
}
} // namespace
BlockSparseOp qops_cd_fetch_host(const BlockSparseOp& stub) {
    return fetch_host_via(
        stub,
        [](const double* h, bool* tr) { return GpuBondCtx::cd_lookup(h, tr); },
        "qops_cd_fetch_host: operator block is not in the cre/des device window");
}
BlockSparseOp qops_ab_fetch_host(const BlockSparseOp& stub) {
    return fetch_host_via(
        stub,
        [](const double* h, bool* tr) { return qops_ab_lookup(h, tr); },
        "qops_ab_fetch_host: pair block is not in the A/B device window");
}
BlockSparseOp qops_ctx_fetch_host(const BlockSparseOp& stub, const GpuBondCtx& ctx) {
    return fetch_host_via(
        stub,
        [&ctx](const double* h, bool* tr) { return ctx.device(h, tr); },
        "qops_ctx_fetch_host: operator block is not in the device context");
}
namespace {
// One bond's cre/des region layout (rank-uniform: stub dims are the true dims). CRE SLOTS FIRST,
// then the des slots in the same order: only the cre half carries values into the collective (the
// des half is derived from it), so the region sum runs over the prefix and half the wire disappears.
// The two passes walk the blocks in one identical order.
struct CdSlot {
    const double* host;
    std::size_t off, n;
    bool is_des;
};
struct CdFill {
    const double* host;
    std::size_t off, n;
};
struct CdLayout {
    std::vector<CdSlot> reg;
    std::vector<std::array<long, 4>> tsegs; // des slots filled by transposing their cre slot
    std::vector<CdFill> fills;              // this rank's owned cre slots
    std::size_t cre_tot = 0, tot = 0;
    bool des_t = true;
};
CdLayout cd_layout(const RenormBlock* A, const RenormBlock* B) {
    const RenormBlock* bl[2] = {A, B};
    CdLayout lay;
    std::vector<CdSlot>& reg = lay.reg;
    std::vector<std::array<long, 4>>& tsegs = lay.tsegs;
    std::vector<CdFill>& fills = lay.fills;
    std::size_t& tot = lay.tot;
    // des resolved as the TRANSPOSE of its cre slot (config cd_des_transposed): the region then
    // holds cre only — half the bytes, half the memset, and nothing to transpose afterwards. des =
    // creᵀ is exact (the grow's own invariant), and both executors XOR their per-operand transpose
    // flag for a slot registered this way, so no consumer changes.
    const bool des_t = qops_cd_des_transposed();
    lay.des_t = des_t;
    auto walk = [&](bool des_pass) {
        for (const RenormBlock* Xp : bl) {
            if (!Xp || Xp->dim() == 0)
                continue;
            const RenormBlock& X = *Xp;
            for (std::size_t a = 0; a < X.cre.size() && a < X.e.orbs.size(); ++a)
                for (int sp = 0; sp < 2; ++sp) {
                    const BlockSparseOp& cre = X.cre[a][sp];
                    const bool owned = qops_s_term_owner(X.e.orbs[a], sp) == qops_mpi().rank;
                    const BlockSparseOp* des = a < X.des.size() ? &X.des[a][sp] : nullptr;
                    for (int x = 0; x < cre.nblocks(); ++x) {
                        const std::size_t n = static_cast<std::size_t>(cre.brows(x)) * cre.bcols(x);
                        if (!n)
                            continue;
                        if (!des_pass) {
                            reg.push_back({cre.blk[x].data().data(), tot, n, false});
                            if (owned)
                                fills.push_back({cre.blk[x].data().data(), tot, n});
                            tot += n;
                        }
                        else if (des && x < des->nblocks()) {
                            // Transposed mode: the des key rides on the cre slot (no bytes of its
                            // own, no transpose kernel). Otherwise it gets a slot that
                            // gpu_region_transpose fills from the cre one.
                            reg.push_back({des->blk[x].data().data(), des_t ? 0 : tot, n, true});
                            if (!des_t) {
                                tsegs.push_back({0, static_cast<long>(tot), cre.brows(x), cre.bcols(x)});
                                tot += n;
                            }
                        }
                    }
                }
        }
    };
    walk(/*des_pass=*/false);
    lay.cre_tot = tot; // the collective covers exactly this prefix
    walk(/*des_pass=*/true);
    // Pair each des entry with its cre slot: both passes emitted one entry per non-empty block in
    // the same order, so the k-th des entry belongs to the k-th cre slot. In transposed mode that
    // pairing IS the registration offset; otherwise it is the transpose kernel's source.
    {
        std::vector<std::size_t> cre_off;
        cre_off.reserve(reg.size());
        for (const CdSlot& sl : reg)
            if (!sl.is_des)
                cre_off.push_back(sl.off);
        std::size_t k = 0;
        for (CdSlot& sl : reg) {
            if (!sl.is_des)
                continue;
            if (k >= cre_off.size())
                throw std::runtime_error("qops_hydrate_cd_device: cre/des slot walks disagree");
            if (des_t)
                sl.off = cre_off[k];
            else
                tsegs[k][0] = static_cast<long>(cre_off[k]);
            ++k;
        }
        if (!des_t && k != tsegs.size())
            throw std::runtime_error("qops_hydrate_cd_device: cre/des slot walks disagree");
    }
    return lay;
}
} // namespace

void qops_hydrate_cd_device(const RenormBlock* A, const RenormBlock* B, GpuBondCtx& cd) {
    qops_cd_stream_end();
    if (const char* cr = std::getenv("CD_REG"))
        if (std::strcmp(cr, "skip") == 0)
            return; // debug: no region at all (pure stub solve)
    // Phase marks. A collective's wall time mixes wire time with the wait for the latest rank, and
    // the fills, the region zeroing and the layout walk all land in the same scope otherwise —
    // splitting them is the only way to tell a bandwidth problem from a load-imbalance one.
    const bool cd_prof = cprof_on() && prof_level() >= 3;
    const auto cd_mark = [cd_prof](const char* name, double t0) {
        if (!cd_prof)
            return;
        gpu_sync_for_profile();
        cprof_add(name, cprof_now() - t0);
    };
    const double t_layout = cd_prof ? cprof_now() : 0.0;
    const CdLayout lay = cd_layout(A, B);
    const std::vector<CdSlot>& reg = lay.reg;
    const std::vector<std::array<long, 4>>& tsegs = lay.tsegs;
    const std::vector<CdFill>& fills = lay.fills;
    const std::size_t tot = lay.tot, cre_tot = lay.cre_tot;
    const bool des_t = lay.des_t;
    if (cd_prof)
        cprof_add("cd/layout (host)", cprof_now() - t_layout);
    if (prof_level() >= 3 && qops_mpi().rank == 0)
        std::fprintf(stderr,
                     "    [cd] region %.2f MB (cre %.2f + des %.2f) · %s\n",
                     tot * 8 / 1048576.0,
                     cre_tot * 8 / 1048576.0,
                     (tot - cre_tot) * 8 / 1048576.0,
                     des_t ? "des = creᵀ on read" : "des materialized");
    {
        const double t0 = cd_prof ? cprof_now() : 0.0;
        cd.alloc_resident(tot); // zeroes + clears the registry (fresh bond)
        cd_mark("cd/alloc (zero)", t0);
    }
    if (!tot)
        return;
    double* base = cd.resident_base();
    std::size_t fill_n = 0;
    {
        const double t0 = cd_prof ? cprof_now() : 0.0;
        for (const CdFill& f : fills) {
            gpu_region_h2d(base, f.off, f.host, f.n);
            fill_n += f.n;
        }
        cd_mark("cd/fill (owner H2D)", t0);
    }
    // Disjoint owner slots + zeros: the sum IS the union. One collective over the whole prefix,
    // not one per owner run — a collective's cost at scale is dominated by the wire volume of the
    // aggregate, and NCCL's all-reduce aggregates inside the node before anything crosses the
    // network, which a sequence of small per-owner broadcasts cannot.
    // Its own scope, so the completion is charged to "cd/reduce" in the collective ledger (volume,
    // exposed time, arrival skew, achieved rate) rather than to the whole hydration. Issued
    // asynchronously when nothing here needs the values yet: the transpose pass and the content
    // check read them, so those keep the blocking form. The values are then first read by the
    // comp-S forming, and qops_hydrate_cd_wait() is called ahead of it — the P/Q forming in between
    // is what the transfer hides behind.
    const bool async_ok = qops_cfg().cd_async != 0 && des_t && !std::getenv("CD_VERIFY");
    g_cd_pending = false;
    {
        CProfScope _r("cd/reduce");
        if (async_ok)
            g_cd_pending = gpu_cd_allreduce_begin(base, cre_tot);
        else
            gpu_allreduce_region(base, cre_tot);
    }
    if (cd_prof && qops_mpi().rank == 0)
        std::fprintf(stderr, "    [cd] fill %zu slots / %.2f MB\n", fills.size(), fill_n * 8 / 1048576.0);
    if (!des_t) {
        const double t0 = cd_prof ? cprof_now() : 0.0;
        gpu_region_transpose(base, tsegs); // transposed mode derives des on read instead
        cd_mark("cd/transpose", t0);
    }
    // Debug bisection (CD_REG=cre|des): register only one family's pointers — the other falls
    // back to the host-upload path, isolating which family's consumption breaks.
    const char* creg = std::getenv("CD_REG");
    for (std::size_t i = 0; i < reg.size(); ++i) {
        if (creg) {
            if (std::strcmp(creg, "off") == 0)
                continue; // region built, nothing resolved
            if (std::strcmp(creg, "cre") == 0 && reg[i].is_des)
                continue;
            if (std::strcmp(creg, "des") == 0 && !reg[i].is_des)
                continue;
        }
        cd.register_resident(reg[i].host, reg[i].off, /*transposed=*/des_t && reg[i].is_des);
    }
    if (std::getenv("CD_VERIFY")) {
        // Region content check (collective): rebuild the expected region on the HOST — owners
        // memcpy their full cre values into their slots, one host allreduce completes the union,
        // des slots are transposed locally — then compare against the device region download.
        // The stub stores are never touched, so the checked bond still runs off the region.
        std::vector<double> exp(tot, 0.0);
        for (const CdFill& f : fills)
            std::memcpy(exp.data() + f.off, f.host, f.n * sizeof(double));
        qops_allreduce_sum(exp.data(), cre_tot); // mirrors the device collective's extent
        for (const auto& t : tsegs) {            // des slot = transpose of the cre slot (row-major r x c)
            // (no tsegs in transposed mode — the loop is then empty and only cre is compared)
            const long r = t[2], c = t[3];
            for (long i = 0; i < r; ++i)
                for (long j = 0; j < c; ++j)
                    exp[static_cast<std::size_t>(t[1]) + static_cast<std::size_t>(j * r + i)] =
                        exp[static_cast<std::size_t>(t[0]) + static_cast<std::size_t>(i * c + j)];
        }
        std::vector<double> back(tot);
        gpu_region_download(back.data(), cd.resident_base(), tot);
        int bad = 0;
        for (std::size_t i = 0; i < reg.size(); ++i) {
            double md = 0;
            for (std::size_t e = 0; e < reg[i].n; ++e)
                md = std::max(md, std::abs(back[reg[i].off + e] - exp[reg[i].off + e]));
            if (md > 1e-12 && bad < 12) {
                ++bad;
                std::fprintf(stderr,
                             "[cd-verify] rank %d slot %zu (%s) off=%zu n=%zu maxdiff=%.3e\n",
                             qops_mpi().rank,
                             i,
                             (i & 1) ? "des" : "cre",
                             reg[i].off,
                             reg[i].n,
                             md);
            }
        }
        if (bad)
            std::fprintf(stderr, "[cd-verify] rank %d: %d mismatched slots of %zu\n", qops_mpi().rank, bad, reg.size());
    }
    if (std::getenv("CD_REG")) { // full-region NaN scan (post allreduce + transpose)
        std::vector<double> back(tot);
        gpu_region_download(back.data(), cd.resident_base(), tot);
        std::size_t nan = 0, zero = 0;
        for (double v : back) {
            if (std::isnan(v))
                ++nan;
            if (v == 0.0)
                ++zero;
        }
        std::fprintf(stderr,
                     "[cd-dev] rank %d region scan: %zu doubles, nan=%zu zero=%zu\n",
                     qops_mpi().rank,
                     tot,
                     nan,
                     zero);
    }
    if (qops_cfg().debug) { // region self-check: owner slots must round-trip exactly
        int bad = 0, checked = 0;
        std::vector<double> back;
        for (const CdFill& f : fills) {
            if (checked >= 8)
                break;
            back.assign(f.n, 0.0);
            gpu_region_download(back.data(), cd.resident_base() + f.off, f.n);
            for (std::size_t e = 0; e < f.n; ++e)
                if (back[e] != f.host[e]) {
                    ++bad;
                    break;
                }
            ++checked;
        }
        std::fprintf(stderr,
                     "[cd-dev] rank %d region check: %d/%d owner slots mismatch\n",
                     qops_mpi().rank,
                     bad,
                     checked);
    }
    if (qops_cfg().debug)
        std::fprintf(stderr,
                     "[cd-dev] rank %d: region %.1f MB, %zu blocks registered, %zu owner slots\n",
                     qops_mpi().rank,
                     tot * 8.0 / 1e6,
                     reg.size(),
                     fills.size());
}

// ---- Streamed cre/des region -------------------------------------------------------------------
// The full union of both blocks' cre is K·D² doubles on every rank. With the matvec's forming
// resident, its foreign cre are read once, by the executor's constructor, so the union never has
// to be resident as a whole: the layout is kept, the executor records what it reads, and
// qops_cd_stream_run fills the union slice by slice (owners upload, one all-reduce per slice)
// while the executor copies its term operands and runs its forming from each slice. The grow reads
// only the cre its own new pairs need (and the owned ones): those land in a small per-rank need
// region, which the grow resolves like the full region.
namespace {
struct CdStream {
    bool active = false; // the layout is kept and the bond's matvec streams it
    bool served = false; // the stream ran for this bond: the grow reads the need region
    CdLayout lay;
    std::unordered_map<const double*, std::size_t> slot_of; // key → index into lay.reg
    std::vector<std::size_t> need;                          // indices into lay.reg (cre and des keys)
};
CdStream g_cds;
} // namespace

bool qops_cd_prepare(const RenormBlock* L,
                     const RenormBlock* R,
                     const RenormBlock* grow_src,
                     int grow_site,
                     GpuBondCtx& cd) {
    qops_cd_stream_end();
    const int mode = qops_cfg().cd_stream;
    const bool may_stream = mode != 0 && qops_mpi().size > 1 && qops_cd_des_transposed();
    if (may_stream) {
        CdLayout lay = cd_layout(L, R);
        const bool big = lay.cre_tot * sizeof(double) * 8 >= gpu_total_vram_bytes();
        if (mode == 1 || big) {
            g_cds.lay = std::move(lay);
            g_cds.active = true;
            for (std::size_t k = 0; k < g_cds.lay.reg.size(); ++k)
                g_cds.slot_of.emplace(g_cds.lay.reg[k].host, k);
            // The grow's need set: X's owned cre/des and those of every pair (i,p) this rank owns.
            if (grow_src && grow_site >= 0) {
                const RenormBlock& X = *grow_src;
                const int rank = qops_mpi().rank;
                for (std::size_t a = 0; a < X.cre.size() && a < X.e.orbs.size(); ++a)
                    for (int sp = 0; sp < 2; ++sp) {
                        const int i = X.e.orbs[a] * 2 + sp;
                        const bool want = qops_s_term_owner(X.e.orbs[a], sp) == rank
                                          || qops_pair_owner(i, grow_site * 2) == rank
                                          || qops_pair_owner(i, grow_site * 2 + 1) == rank;
                        if (!want)
                            continue;
                        auto take = [&](const BlockSparseOp& op) {
                            for (int x = 0; x < op.nblocks(); ++x) {
                                const auto it = g_cds.slot_of.find(op.blk[static_cast<std::size_t>(x)].data().data());
                                if (it != g_cds.slot_of.end())
                                    g_cds.need.push_back(it->second);
                            }
                        };
                        take(X.cre[a][sp]);
                        if (a < X.des.size())
                            take(X.des[a][sp]);
                    }
            }
            cd.release_buffer(); // no region until the stream runs: buffer and registry go
            return true;
        }
    }
    qops_hydrate_cd_device(L, R, cd);
    return false;
}

bool qops_cd_stream_active() {
    return g_cds.active;
}
std::size_t qops_cd_stream_reserve_bytes() {
    if (!g_cds.active)
        return 0;
    std::size_t need = 0;
    std::unordered_set<std::size_t> seen;
    for (std::size_t k : g_cds.need)
        if (seen.insert(g_cds.lay.reg[k].off).second)
            need += g_cds.lay.reg[k].n;
    const std::size_t slice =
        std::min(g_cds.lay.cre_tot, static_cast<std::size_t>(std::max(1L, qops_cfg().cd_stream_slice)));
    return (slice + need) * sizeof(double);
}
bool qops_cd_stream_served() {
    return g_cds.served;
}

bool qops_cd_stream_slot(const double* h, std::size_t* off, std::size_t* n, bool* transposed) {
    if (!g_cds.active)
        return false;
    const auto it = g_cds.slot_of.find(h);
    if (it == g_cds.slot_of.end())
        return false;
    const CdSlot& sl = g_cds.lay.reg[it->second];
    if (off)
        *off = sl.off;
    if (n)
        *n = sl.n;
    if (transposed)
        *transposed = sl.is_des;
    return true;
}

void qops_cd_stream_run(std::size_t budget, const std::function<void(const double*, std::size_t, std::size_t)>& visit) {
    if (!g_cds.active)
        return;
    CProfScope _s("cd/stream");
    const CdLayout& lay = g_cds.lay;
    // The need region: one slot per distinct cre slot, the des keys on it transposed.
    GpuBondCtx* cd = qops_cd_ctx_get();
    std::map<std::size_t, std::array<std::size_t, 2>> need_off; // cre-prefix offset → {need offset, length}
    std::size_t need_tot = 0;
    for (std::size_t k : g_cds.need) {
        const CdSlot& sl = lay.reg[k];
        if (need_off.emplace(sl.off, std::array<std::size_t, 2>{need_tot, sl.n}).second)
            need_tot += sl.n;
    }
    if (cd) {
        cd->alloc_resident(need_tot);
        for (std::size_t k : g_cds.need) {
            const CdSlot& sl = lay.reg[k];
            cd->register_resident(sl.host, need_off.at(sl.off)[0], /*transposed=*/sl.is_des);
        }
    }
    // Slices over the cre prefix, cut at slot ends (the cre slots tile [0, cre_tot) in order).
    std::vector<std::size_t> cuts{0};
    for (const CdSlot& sl : lay.reg) {
        if (sl.is_des)
            continue;
        const std::size_t end = sl.off + sl.n;
        if (end - cuts.back() > budget && sl.off > cuts.back())
            cuts.push_back(sl.off);
    }
    if (lay.cre_tot > cuts.back())
        cuts.push_back(lay.cre_tot);
    for (std::size_t c = 0; c + 1 < cuts.size(); ++c) {
        const std::size_t lo = cuts[c], hi = cuts[c + 1];
        double* dev = gpu_region_scratch_slot(hi - lo, 0); // zeroed
        for (const CdFill& f : lay.fills)
            if (f.off >= lo && f.off < hi)
                gpu_region_h2d(dev, f.off - lo, f.host, f.n);
        gpu_allreduce_region(dev, hi - lo); // disjoint owner slots + zeros: the sum is the union
        if (cd && need_tot) {
            std::vector<std::array<long, 3>> segs;
            for (auto it = need_off.lower_bound(lo); it != need_off.end() && it->first < hi; ++it)
                segs.push_back({static_cast<long>(it->second[0]),
                                static_cast<long>(it->first - lo),
                                static_cast<long>(it->second[1])});
            if (!segs.empty())
                gpu_region_copy(cd->resident_base(), dev, segs);
        }
        visit(dev, lo, hi);
    }
    gpu_region_scratch_trim(0);
    g_cds.active = false;
    g_cds.served = true;
}

void qops_cd_stream_full(GpuBondCtx& cd) {
    if (!g_cds.active)
        return;
    // Same layout, the whole union at once (a rolling forming reads its sources every apply).
    const CdLayout& lay = g_cds.lay;
    cd.alloc_resident(lay.tot);
    double* base = cd.resident_base();
    for (const CdFill& f : lay.fills)
        gpu_region_h2d(base, f.off, f.host, f.n);
    {
        CProfScope _r("cd/reduce");
        gpu_allreduce_region(base, lay.cre_tot);
    }
    if (!lay.des_t)
        gpu_region_transpose(base, lay.tsegs);
    for (const CdSlot& sl : lay.reg)
        cd.register_resident(sl.host, sl.off, /*transposed=*/lay.des_t && sl.is_des);
    qops_cd_stream_end();
}

void qops_cd_stream_end() {
    g_cds = CdStream{};
}

// Scrub every stored block-data pointer of a dying RenormBlock from the live GPU registries
// (cuda_gemm.hpp qops_gpu_purge_host_keys). The OOC driver frees whole blocks mid-run, so their
// heap addresses recycle into later blocks; a stale registry entry would then resolve the new
// block's data to another operator's device values — silently.
void qops_purge_block_keys(const RenormBlock& X) {
    if (X.dim() == 0)
        return;
    std::vector<const double*> ks;
    auto addop = [&](const BlockSparseOp& op) {
        for (const DenseMatrix& b : op.blk)
            if (!b.data().empty())
                ks.push_back(b.data().data());
    };
    for (const auto& pr : X.cre) {
        addop(pr[0]);
        addop(pr[1]);
    }
    for (const auto& pr : X.des) {
        addop(pr[0]);
        addop(pr[1]);
    }
    for (const auto& kv : X.A.m)
        addop(kv.second);
    for (const auto& kv : X.B.m)
        addop(kv.second);
    for (const auto& kv : X.P.m)
        addop(kv.second);
    for (const auto& kv : X.Q.m)
        addop(kv.second);
    for (const auto& kv : X.S.m)
        addop(kv.second);
    addop(X.H);
    qops_gpu_purge_host_keys(ks);
}

// Close a hydration window: foreign values fall back to NaN (audit) and stubs (distribution), so
// reads outside the window stay loud. Idempotent; no-op when neither mode is active.
void qops_localize_stores(RenormBlock& X) {
    if (X.dim() == 0)
        return;
    poison_foreign_ops(X);
    distribute_stores(X);
    X.cd_hydrated = false;
}

namespace {

// Shared body of the dense grow_renorm / grow_renorm_left (see qops.hpp for the algebra).
// S is the dot-extended operator set (SysDotOps / EnvDotOps — identical member layout);
// sysSide selects the C dot-slice row formula (sys: x*4+a, dot least significant; env:
// a*Dx+x, dot most significant) and the lossless materialization.
template <class DotOpsT>
RenormBlock grow_renorm_project(const DotOpsT& S, int Dx, const DenseMatrix& C, bool sysSide) {
    const DotLayout lay{n_dot_states(), Dx, sysSide};
    const bool lossless = (C.rows() == 0);
    const int Mnew = lossless ? lay.dim() : C.cols();

    std::array<DenseMatrix, 4> Ca; // dot-slices of C (see above)
    if (!lossless)
        for (int a = 0; a < n_dot_states(); ++a) {
            Ca[a] = DenseMatrix(Dx, Mnew, 0.0);
            for (int x = 0; x < Dx; ++x)
                for (int m = 0; m < Mnew; ++m)
                    Ca[a](x, m) = C(lay.flat(x, a), m);
        }
    // Factored truncation O_Y = Σ_{a,b} C_aᵀ O_{ab} C_b — equals Cᵀ·(4·dim operator)·C
    // bit-for-bit but never materializes the 4·dim operator.
    auto trunc_dot = [&](const DotOp& O) -> DenseMatrix {
        if (lossless)
            return sysSide ? materialize(O) : materialize_env(O);
        DenseMatrix R(Mnew, Mnew, 0.0);
        for (int a = 0; a < n_dot_states(); ++a)
            for (int b = 0; b < n_dot_states(); ++b) {
                if (!O.has(a, b))
                    continue;
                const DenseMatrix blk = O.dense(a, b);
                add_scaled(R, matmul(transpose(Ca[a]), matmul(blk, Ca[b])), 1.0);
            }
        return R;
    };

    RenormBlock Y;
    Y.e.orbs = S.orbs;
    Y.e.dim = Mnew;
    Y.qn = lossless ? S.qn : dominant_qn(C, S.qn); // lossless: superblock (X ⊗ site) quanta
    Y.setbasis();                                  // sector ranges of the renormalized basis (set before storing ops)

    const int nloc = static_cast<int>(S.orbs.size());
    Y.cre.resize(nloc); // block-sparse renormalized site ops (e.cre/des stay empty: no dense store)
    Y.des.resize(nloc);
    for (int a = 0; a < nloc; ++a) {
        const int g = S.orbs[a];
        for (int s = 0; s < 2; ++s) {
            Y.cre[a][s] = to_blocksparse(trunc_dot(S.cre.at({g, s})), Y.secs, Y.secs, sym_cre(s));
            Y.des[a][s] = bs_transpose(Y.cre[a][s]); // des = cre† (truncation commutes with ᵀ)
        }
    }
    for (const auto& kv : S.A)
        Y.A.set(kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.B)
        Y.B.set(kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.P)
        Y.P.set(kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.Q)
        Y.Q.set(kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.S)
        Y.S.set(kv.first, trunc_dot(kv.second));
    Y.H = to_blocksparse(trunc_dot(S.H), Y.secs, Y.secs, {OpSym{0, 0}});
    {
        CProfScope _t("grow/mpi_reduceSH");
        allreduce_grow_sh(Y);
    } // MPI S/H completion (no-op serially)
    return Y;
}

} // namespace

RenormBlock grow_renorm(const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const DenseMatrix& C) {
    const SysDotOps S = build_sys_dotblocks(X,
                                            p,
                                            ints,
                                            externals,
                                            /*with_factors=*/false,
                                            /*sys_normal=*/true,
                                            /*both=*/true);
    return grow_renorm_project(S, X.dim(), C, /*sysSide=*/true);
}

RenormBlock grow_renorm_left(const RenormBlock& X,
                             int p,
                             const Integrals& ints,
                             const std::vector<int>& externals,
                             const DenseMatrix& C) {
    const EnvDotOps S = build_env_dotblocks(X,
                                            p,
                                            ints,
                                            externals,
                                            /*with_factors=*/false,
                                            /*sys_normal=*/true,
                                            /*both=*/true);
    return grow_renorm_project(S, X.dim(), C, /*sysSide=*/false);
}

namespace {
// (The block-sparse per-operator projection trunc_dot_bs is declared in dotblocks.hpp and
// defined in dotblocks.cpp, next to the fused-grow build path that calls it per operator.)

// Project ALL entries of a SysDotOps/EnvDotOps operator map (key -> DotOp) through C in parallel,
// then insert the block-sparse results serially (std::map insertion is not thread-safe). The
// per-operator trunc_dot_bs projections are independent and BLAS is pinned to one thread, so this
// OpenMP loop is where grow's parallelism comes from. schedule(dynamic) balances uneven operators.
template <class SrcMap, class DstStore>
void project_map_bs(const SrcMap& src, DstStore& dst, const BlockC& C) {
    using Entry = typename SrcMap::value_type; // std::pair<const Key, DotOp>
    std::vector<const Entry*> ents;
    ents.reserve(src.size());
    for (const Entry& e : src)
        ents.push_back(&e);
    std::vector<BlockSparseOp> out(ents.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < static_cast<long>(ents.size()); ++i)
        out[i] = trunc_dot_bs(ents[i]->second, C);
    for (std::size_t i = 0; i < ents.size(); ++i)
        dst.set(ents[i]->first, std::move(out[i]));
}
// Expand kept-basis sector ranges to a per-state QN vector (sector_ranges(qn) == keptSecs again,
// since sector_vecs leaves the kept columns sector-contiguous).
std::vector<SZ> qn_from_secs(const std::vector<SecRange>& secs, int dim) {
    std::vector<SZ> qn(dim);
    for (const SecRange& s : secs)
        for (int i = 0; i < s.len; ++i)
            qn[s.start + i] = s.q;
    return qn;
}
} // namespace

RenormBlock grow_renorm_bs(const RenormBlock& X,
                           int p,
                           const Integrals& ints,
                           const std::vector<int>& externals,
                           const BlockC& C) {
    if (C.empty()) // lossless (warm-up, block dim ≤ max_bond): dense grow_renorm, ops stored bs
        return grow_renorm(X, p, ints, externals, DenseMatrix());
    // FUSED build+project (the full 4·M dot-extended operator set is never materialized — it is
    // the dominant per-bond host transient at large M): set up Y's kept basis, then
    // build_sys_dotblocks projects each operator into Y the moment it is built. Y.orbs =
    // X.orbs ∪ {p} (sys dot p last), matching build_sys_dotblocks's internal orb order so the
    // cre/des index alignment is correct.
    RenormBlock Y;
    Y.e.orbs = X.e.orbs;
    Y.e.orbs.push_back(p);
    Y.e.dim = C.keptDim;
    Y.qn = qn_from_secs(C.keptSecs, C.keptDim); // sector_ranges(Y.qn) == C.keptSecs
    Y.setbasis();
    {
        CProfScope _c("grow/construct"); // build + per-operator project, fused
        build_sys_dotblocks(X,
                            p,
                            ints,
                            externals,
                            /*with_factors=*/false,
                            /*sys_normal=*/true,
                            /*both=*/true,
                            &C,
                            &Y);
    }
    {
        CProfScope _t("grow/mpi_reduceSH");
        allreduce_grow_sh(Y);
    } // MPI S/H completion (no-op serially)
    return Y;
}

RenormBlock grow_renorm_left_bs(const RenormBlock& X,
                                int p,
                                const Integrals& ints,
                                const std::vector<int>& externals,
                                const BlockC& C) {
    if (C.empty())
        return grow_renorm_left(X, p, ints, externals, DenseMatrix());
    // FUSED build+project (see grow_renorm_bs): Y.orbs = {p} ∪ X.orbs (env dot p first), matching
    // build_env_dotblocks's internal orb order for cre/des index alignment.
    RenormBlock Y;
    Y.e.orbs = X.e.orbs;
    Y.e.orbs.insert(Y.e.orbs.begin(), p);
    Y.e.dim = C.keptDim;
    Y.qn = qn_from_secs(C.keptSecs, C.keptDim);
    Y.setbasis();
    {
        CProfScope _c("grow/construct"); // build + per-operator project, fused
        build_env_dotblocks(X,
                            p,
                            ints,
                            externals,
                            /*with_factors=*/false,
                            /*sys_normal=*/true,
                            /*both=*/true,
                            /*only_h=*/false,
                            &C,
                            &Y);
    }
    {
        CProfScope _t("grow/mpi_reduceSH");
        allreduce_grow_sh(Y);
    } // MPI S/H completion (no-op serially)
    return Y;
}

namespace {

// Map each host A,B block of Y to its device offset in the resident stash (filled by the GPU
// projection's keep-loop, keyed {family,k0..3,bra,ket} in `layout`), so (a) this bond's P,Q
// forming and (b) the NEXT grow's projection REFERENCE the device-resident A,B instead of
// re-uploading them. Only A,B are stashed — they are the P,Q forming inputs and the bulk of
// the re-upload traffic. Bit-identical to uploading from the host (same bytes).
void register_ops_resident(const RenormBlock& Y,
                           const std::map<std::array<int, 7>, std::size_t>& layout,
                           GpuBondCtx& ctx) {
    auto reg = [&](int fam, const OpStore<std::array<int, 4>>& S) {
        for (const auto& kv : S.m) {
            const std::array<int, 4>& k = kv.first;
            const BlockSparseOp& op = kv.second;
            for (int x = 0; x < op.nblocks(); ++x) {
                auto it = layout.find({fam, k[0], k[1], k[2], k[3], op.bra[x], op.ket[x]});
                if (it != layout.end())
                    ctx.register_resident(op.blk[x].data().data(), it->second);
            }
        }
    };
    reg(1, Y.A);
    reg(2, Y.B);
    if (qops_cfg().pq_stored) { // mode A: the recursive P/Q are stashed too (matvec operands)
        reg(5, Y.P);
        reg(6, Y.Q);
    }
}

// Shared body of grow_renorm_bs_gpu / grow_renorm_left_bs_gpu (contract in qops.hpp):
// device projection of ALL families directly from X's stored qops, take-out into the
// RenormBlock, A,B residency registration, optional on-device P,Q forming.
// The A/B host-offload step of the GPU grow: move the real operators into *spill (the caller's
// AbWriter streams them to disk), keep compact diagonal stubs in the block (the resident-stash
// registration happens on the stub pointers afterwards). Runs BEFORE register_ops_resident.
// GATED ON THE STASH: an op is stubbed ONLY when the device stash holds it (its blocks are in
// `layout` — all-or-nothing per grow, see the STASH_BUDGET decision) — every consumer of a stub
// (the matvec plan, the P/Q forming, the next grow's projection) reads the resident device copy,
// never host bytes. A grow whose stash did not fit keeps full host A/B (no spill, no saving —
// graceful degradation, never corruption).
void spill_ab(RenormBlock& Y,
              std::vector<std::pair<std::array<int, 5>, BlockSparseOp>>& spill,
              const std::map<std::array<int, 7>, std::size_t>& layout) {
    if (layout.empty())
        return; // stash skipped (VRAM budget) → keep full host A/B
    auto one = [&](int fam, OpStore<std::array<int, 4>>& S) {
        for (auto& kv : S.m) {
            if (kv.second.nblocks() == 0)
                continue; // foreign/empty pairs have nothing to spill
            // The payload MOVES to the spill (the writer streams it to disk) and the block keeps a
            // stub, so the owned A/B share is never resident twice — a copy here doubled it at the
            // grow's host peak. The registry keys are scrubbed because the addresses LEAVE the
            // block: they stay alive inside the spill, and a later block that reuses one must not
            // resolve it through this bond's stale device mapping.
            std::vector<const double*> leaving;
            leaving.reserve(static_cast<std::size_t>(kv.second.nblocks()));
            for (const DenseMatrix& b : kv.second.blk)
                if (!b.data().empty())
                    leaving.push_back(b.data().data());
            qops_gpu_purge_host_keys(leaving);
            BlockSparseOp full = std::move(kv.second);
            kv.second = bs_stub_of(full);
            spill.emplace_back(std::array<int, 5>{fam, kv.first[0], kv.first[1], kv.first[2], kv.first[3]},
                               std::move(full));
        }
    };
    one(1, Y.A);
    one(2, Y.B);
    Y.ab_stub = true;
}

RenormBlock grow_renorm_gpu(const RenormBlock& X,
                            int p,
                            const Integrals& ints,
                            const std::vector<int>& externals,
                            const BlockC& C,
                            const GpuBondCtx* in_ctx,
                            GpuBondCtx* out_ctx,
                            const std::function<void()>& on_sources_done,
                            bool form_pq,
                            bool sysSide,
                            std::vector<std::pair<std::array<int, 5>, BlockSparseOp>>* ab_spill) {
    if (out_ctx)
        out_ctx->reset(); // clear stale ping-pong contents FIRST, so even the early-return
                          // (lossless) path leaves out_ctx empty ⇒ the caller sees no valid stash
    if (C.empty())        // lossless (warm-up): no truncation → dense grow (CPU, ops stored bs)
        return sysSide ? grow_renorm(X, p, ints, externals, DenseMatrix())
                       : grow_renorm_left(X, p, ints, externals, DenseMatrix());
    RenormBlock Y;
    Y.e.orbs = X.e.orbs;
    if (sysSide)
        Y.e.orbs.push_back(p); // sys dot p last: X.orbs ∪ {p}
    else
        Y.e.orbs.insert(Y.e.orbs.begin(), p); // env dot p first: {p} ∪ X.orbs
    Y.e.dim = C.keptDim;
    Y.qn = qn_from_secs(C.keptSecs, C.keptDim);
    Y.setbasis();
    const int nloc = static_cast<int>(Y.e.orbs.size());
    Y.cre.resize(nloc);
    Y.des.resize(nloc);
    // The projection leaves the just-formed A,B DEVICE-resident in abctx (for the P,Q forming
    // and the next grow); it READS in_ctx (the predecessor block's resident A,B) instead of
    // re-uploading them. abctx is the caller's out_ctx (persists to the next grow) when given,
    // else a local (dies here).
    // The matvec may have handed the solve window's cre/des region to the Davidson
    // (DMRG_QOPS_CD_RELEASE): the projection's recipes read X's stored cre/des through that
    // region, so rebuild it here for X's side alone (half the solve hydration's volume). A live
    // region makes this a no-op; the policy is rank-uniform, so the collective stays aligned.
    if (qops_mpi().size > 1 && qops_cd_device_mode() && !qops_cd_stream_served()) {
        // A streamed region left the cre this grow reads in its need region. Otherwise:
        // the release may be rank-local (the plan arms it from per-rank VRAM state), and the
        // hydration is collective — agree first, then rebuild together (a rank with a live
        // region re-hydrates over it; alloc_resident starts fresh either way).
        int need = qops_cd_region_empty() ? 1 : 0;
        qops_allreduce_max(need);
        if (need) {
            CProfScope _rh("grow/cd-rehydrate");
            if (GpuBondCtx* cd = qops_cd_ctx_get())
                qops_hydrate_cd_device(&X, nullptr, *cd);
        }
    }
    GpuBondCtx local_abctx;
    GpuBondCtx& abctx = out_ctx ? *out_ctx : local_abctx; // reset above; refilled by the projection
    std::map<std::array<int, 7>, std::size_t> ab_layout;
    std::map<std::array<int, 5>, BlockSparseOp> R;
    // Multi-rank: complete the projected S/H on the device (ShDevice) — owned S keys and H come
    // back finished, foreign S keys as stubs; the host merge below is then skipped.
    ShDevice shd;
    shd.externals = externals;
    shd.out_secs = Y.secs;
    const bool sh_dev = qops_mpi().size > 1 && qops_cfg().sh_device != 0;
    {
        CProfScope _t("grow/gpu_proj");
        // ab_spill ⇒ the offload is active: lift the stash's perf budget (the stash gates the spill).
        R = sysSide ? form_project_all_sys_gpu(X,
                                               p,
                                               ints,
                                               externals,
                                               C,
                                               &abctx,
                                               &ab_layout,
                                               in_ctx,
                                               ab_spill != nullptr,
                                               sh_dev ? &shd : nullptr)
                    : form_project_all_env_gpu(X,
                                               p,
                                               ints,
                                               externals,
                                               C,
                                               &abctx,
                                               &ab_layout,
                                               in_ctx,
                                               ab_spill != nullptr,
                                               sh_dev ? &shd : nullptr);
    }
    // X's host data is fully consumed by the projection (everything below reads R / Y / abctx);
    // let the caller free the old block NOW instead of holding it next to the fully-built Y.
    if (on_sources_done)
        on_sources_done();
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
                    // Base-only store (KY09 §III.A): the recipes emit only the canonical half.
                    if (gi * 2 + s < gj * 2 + t)
                        Y.A.set({gi, gj, s, t}, take({1, gi, gj, s, t}));
                    if (gi * 2 + s <= gj * 2 + t)
                        Y.B.set({gi, gj, s, t}, take({2, gi, gj, s, t}));
                }
    if (shd.used) {
        for (int i : externals)
            for (int s = 0; s < 2; ++s)
                Y.S.set({i, s}, std::move(shd.S.at({i, s})));
        Y.H = std::move(shd.H);
    }
    else {
        for (int i : externals)
            for (int s = 0; s < 2; ++s)
                Y.S.set({i, s}, take({3, i, s, 0, 0}));
        Y.H = take({4, 0, 0, 0, 0});
    }
    if (qops_cfg().pq_stored) // mode A: the recursive P/Q outputs (families 5/6), owned share
        for (int gi : externals)
            for (int gj : externals)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        if (gi * 2 + s < gj * 2 + t)
                            Y.P.set({gi, gj, s, t}, take({5, gi, gj, s, t}));
                        if (gi * 2 + s <= gj * 2 + t)
                            Y.Q.set({gi, gj, s, t}, take({6, gi, gj, s, t}));
                    }
    // Renormalize the stored complementary qops P,Q (Eq. 19). P,Q are LINEAR in A,B (Eqs. 22-23),
    // so renormalizing them (Eqs. 15-18) equals forming them from the already-renormalized A,B —
    // the W·Astack GEMM on the GPU. The A,B it reads are the device-resident copies
    // (register_ops_resident) → no GPU→host→GPU round-trip. Bit-identical to the direct
    // Eqs.-15-18 projection; P,Q stay STORED qops.
    // Offload: stub the stash-covered A/B first (spill_ab is layout-gated), THEN register — the
    // registry keys must be the STUB pointers (they are what every later consumer looks up). The
    // stub allocations outlive the registry: the driver releases the slot's registrations at the
    // same points it frees the block (on_sources_done / the half-boundary g1_reset), so a
    // recycled address can never false-hit a live registry.
    if (ab_spill) {
        CProfScope _t("grow/ab_spill");
        spill_ab(Y, *ab_spill, ab_layout);
    }
    register_ops_resident(Y, ab_layout, abctx);
    if (form_pq) {
        {
            CProfScope _t("grow/gpu_formP");
            Y.P = form_comp_P_gpu(Y, ints, externals, &abctx);
        }
        {
            CProfScope _t("grow/gpu_formQ");
            Y.Q = form_comp_Q_gpu(Y, ints, externals, &abctx);
        }
    }
    // Multi-rank: complete the partial S/H (contribution-distributed). The A/B stores stay
    // OWNED-SHARE — every consumer is ownership-aligned (terms, forming sources, the next
    // grow's same-pair inputs); foreign pairs keep their empty entries.
    if (!shd.used) { // the device completion already delivered complete S/H (foreign S as stubs)
        CProfScope _t("grow/mpi_reduceSH");
        allreduce_grow_sh(Y, /*stub_foreign=*/(qops_dist_stores_mask() & 2) != 0);
    }
    poison_foreign_ops(Y);
    distribute_stores(Y);
    return Y;
}

} // namespace

RenormBlock grow_renorm_bs_gpu(const RenormBlock& X,
                               int p,
                               const Integrals& ints,
                               const std::vector<int>& externals,
                               const BlockC& C,
                               const GpuBondCtx* in_ctx,
                               GpuBondCtx* out_ctx,
                               const std::function<void()>& on_sources_done,
                               bool form_pq,
                               std::vector<std::pair<std::array<int, 5>, BlockSparseOp>>* ab_spill) {
    return grow_renorm_gpu(X,
                           p,
                           ints,
                           externals,
                           C,
                           in_ctx,
                           out_ctx,
                           on_sources_done,
                           form_pq,
                           /*sysSide=*/true,
                           ab_spill);
}

RenormBlock grow_renorm_left_bs_gpu(const RenormBlock& X,
                                    int p,
                                    const Integrals& ints,
                                    const std::vector<int>& externals,
                                    const BlockC& C,
                                    const GpuBondCtx* in_ctx,
                                    GpuBondCtx* out_ctx,
                                    const std::function<void()>& on_sources_done,
                                    bool form_pq,
                                    std::vector<std::pair<std::array<int, 5>, BlockSparseOp>>* ab_spill) {
    return grow_renorm_gpu(X,
                           p,
                           ints,
                           externals,
                           C,
                           in_ctx,
                           out_ctx,
                           on_sources_done,
                           form_pq,
                           /*sysSide=*/false,
                           ab_spill);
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
    Y.cre.resize(nloc); // store the block-sparse projection DIRECTLY (no dense intermediate)
    Y.des.resize(nloc);
#pragma omp parallel for schedule(dynamic, 1) // distinct Y.cre[a]/Y.des[a]; S.cre.at = const read
    for (int a = 0; a < nloc; ++a) {
        const int g = S.orbs[a];
        for (int s = 0; s < 2; ++s) {
            Y.cre[a][s] = trunc_dot_bs(S.cre.at({g, s}), C);
            Y.des[a][s] = bs_transpose(Y.cre[a][s]);
        }
    }
    project_map_bs(S.A, Y.A, C); // each Cᵀ·O·C projection runs in parallel (see project_map_bs)
    project_map_bs(S.B, Y.B, C);
    project_map_bs(S.P, Y.P, C);
    project_map_bs(S.Q, Y.Q, C);
    project_map_bs(S.S, Y.S, C);
    Y.H = trunc_dot_bs(S.H, C);
    {
        CProfScope _t("grow/mpi_reduceSH");
        allreduce_grow_sh(Y);
    } // MPI S/H completion (no-op serially)
    return Y;
}

RenormBlock truncate_block(const RenormBlock& B, const DenseMatrix& C) {
    if (C.rows() == 0)
        return B; // lossless
    RenormBlock Y;
    Y.e.orbs = B.e.orbs;
    Y.e.dim = C.cols();
    Y.qn = dominant_qn(C, B.qn); // kept-state QN: dominant component of each kept column
    Y.setbasis();                // sector ranges of the truncated basis (set before storing ops)
    // Project the block-sparse site ops via dense Cᵀ O C (densify B's ops on read), store block-sparse.
    Y.des.resize(B.e.nloc());
    Y.cre.resize(B.e.nloc());
    for (int i = 0; i < B.e.nloc(); ++i)
        for (int s = 0; s < 2; ++s) {
            Y.cre[i][s] = to_blocksparse(trunc(B.cred(i, s), C), Y.secs, Y.secs, sym_cre(s));
            // des = cre^T is a global invariant (every producer constructs it that way);
            // deriving it here too — instead of independently projecting desd — keeps the
            // invariant exact so the serializer can regenerate des on load.
            Y.des[i][s] = bs_transpose(Y.cre[i][s]);
        }
    for (const auto& kv : B.A.m)
        Y.A.set(kv.first, trunc(B.A.at(kv.first), C));
    for (const auto& kv : B.B.m)
        Y.B.set(kv.first, trunc(B.B.at(kv.first), C));
    for (const auto& kv : B.P.m)
        Y.P.set(kv.first, trunc(B.P.at(kv.first), C));
    for (const auto& kv : B.Q.m)
        Y.Q.set(kv.first, trunc(B.Q.at(kv.first), C));
    for (const auto& kv : B.S.m)
        Y.S.set(kv.first, trunc(B.S.at(kv.first), C));
    Y.H = to_blocksparse(trunc(B.Hd(), C), Y.secs, Y.secs, {OpSym{0, 0}});
    return Y;
}

} // namespace dmrg
