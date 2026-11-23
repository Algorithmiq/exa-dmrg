#include "compop/store/renorm_block.hpp"

#include "compop/core/coupled.hpp"      // dot_pair / n_dot_states — the centre-site index space
#include "compop/core/explicit_su2.hpp" // the SU(2) init block: reductions of the explicit operators
#include "compop/core/site_su2.hpp"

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
#include <utility>
#include <vector>

#include "compop/algebra/dotblocks.hpp"
#include "compop/algebra/dotblocks_internal.hpp" // the complementary recipes of the dense grow
#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"     // allgather — distributed-grow A/B replication
#include "compop/comm/mpi_ops.hpp" // compop_allreduce_bsops — S/H partial completion
#include "compop/core/site.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/matvec/executor.hpp" // gpu_bs_dop_slot_doubles
#include "compop/memory/planner.hpp"
#include "compop/memory/query.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/store/residency.hpp"
#include "compop/store/serialize.hpp" // write_bsop/read_bsop — the A/B allgather wire format
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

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
    // P_ij^{στ} = ½ Σ_{kl∈X} (ik|jl) a_lτ a_kσ. The ½ (flat, not KY09's (1−½δ_στ))
    // is correct for our unrestricted i,j,σ,τ sum: each operator pair is counted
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
    const SymmetryRules& rules = symmetry_rules(SymMode::SU2);
    RenormBlock B;
    B.e = build_explicit_block({orb});
    // The renormalized basis counts multiplets: three, not the four Fock states the explicit
    // operators (e.cre/e.des, still 4 × 4 and used below to form the complementary tensors) act on.
    B.e.dim = rules.n_dot_states;
    for (int a = 0; a < rules.n_dot_states; ++a)
        B.qn.push_back(rules.dot_qn(a));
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
    B.des[0][0] = bs_adjoint(rules, B.cre[0][0], 1, B.secs); // ~a = adj(a†): c_adj per block
    return B;
}

} // namespace

RenormBlock init_renorm_block(const SymmetryRules& rules,
                              int orb,
                              const Integrals& ints,
                              const std::vector<int>& externals,
                              char side) {
    if (rules.spin_adapted()) {
        RenormBlock B = init_renorm_block_su2(orb, ints, externals);
        B.id = issue_block_id(side, orb);
        seal_ids(B);
        return B;
    }
    RenormBlock B;
    B.id = issue_block_id(side, orb);
    B.e = build_explicit_block({orb});
    B.qn.clear();
    for (int a = 0; a < rules.n_dot_states; ++a)
        B.qn.push_back(rules.dot_qn(a));
    B.setbasis();
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            // Base-only store (KY09 §III.A): same-orbital keys — A canonical iff s<t
            // (A^{ss}_ii = 0), B iff s<=t.
            if (s < t)
                B.A.set(rules, {orb, orb, s, t}, matmul(B.e.cre[0][s], B.e.cre[0][t]));
            if (s <= t)
                B.B.set(rules, {orb, orb, s, t}, matmul(B.e.cre[0][s], B.e.des[0][t]));
        }
    for (int i : externals) {
        for (int s = 0; s < 2; ++s)
            B.S.set(rules, {i, s}, comp_S(B.e, ints, i, s));
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    // Base-only store: P antisymmetric like A (strict), Q paired like B.
                    if (i * 2 + s < j * 2 + t)
                        B.P.set(rules, {i, j, s, t}, comp_P(B.e, ints, i, j, s, t));
                    if (i * 2 + s <= j * 2 + t)
                        B.Q.set(rules, {i, j, s, t}, comp_Q(B.e, ints, i, j, s, t));
                }
    }
    B.H = to_blocksparse(rules, block_hamiltonian(B.e, ints), B.secs, B.secs, {OpSym{0, 0}});
    // Block-sparse renormalized site operators (from this 1-orbital block's dense explicit ops).
    B.cre.resize(B.e.nloc());
    B.des.resize(B.e.nloc());
    for (int i = 0; i < B.e.nloc(); ++i)
        for (int s = 0; s < 2; ++s) {
            B.cre[i][s] = to_blocksparse(rules, B.e.cre[i][s], B.secs, B.secs, sym_cre(rules, s));
            // des = cre^T invariant (see RenormBlock): bit-identical to extracting e.des
            // (both copy the same dense values), and it lets the serializer skip des.
            B.des[i][s] = bs_transpose(B.cre[i][s]);
        }
    seal_ids(B);
    return B;
}

// Empty (vacuum) block: dimension 1, the |0> state, no orbitals. Used as the boundary
// "L block" of bond 0 (sys = vacuum ⊗ dot c1) and "R block" of bond K-2 (env = dot c2 ⊗
// vacuum), so the edge bonds become regular dot-extended builds and the matvec covers every
// bond uniformly. All block operators vanish (empty orbital sums): H=0, and the complementary
// S/P/Q are 1×1 zeros for every external orbital (no a,A,B — the block has no orbitals). The
// dot extension then adds only the dot-site contributions.
RenormBlock init_vacuum_block(const SymmetryRules& rules, const std::vector<int>& externals) {
    RenormBlock B;
    B.id = issue_block_id('V', -1);
    B.e.orbs = {}; // no orbitals
    B.e.dim = 1;   // the vacuum state |0>
    B.qn = {SZ(0, 0)};
    B.setbasis();
    const DenseMatrix zero(1, 1, 0.0);
    for (int i : externals) {
        for (int s = 0; s < n_one_channels(rules); ++s)
            B.S.set(rules, {i, s}, zero);
        for (int j : externals)
            for (const std::array<int, 2>& st : pair_channels(rules)) {
                B.P.set(rules, {i, j, st[0], st[1]}, zero);
                B.Q.set(rules, {i, j, st[0], st[1]}, zero);
            }
    }
    B.H = to_blocksparse(rules, zero, B.secs, B.secs, {OpSym{0, 0}}); // 1×1 zero; cre/des empty (no orbitals)
    seal_ids(B);
    return B;
}

namespace {

// Multi-rank completion of the grow's partial S/H: the grow paths assemble S/H from owned
// contribution subsets only (the CPU/dense builders via zero-weighted off-owner calls, the GPU
// grow via filter_sh_recipe); the rank-ordered union merge completes every S_p and H
// identically on every rank. No-op at 1 rank.
//
// Completed in budget-sized groups of keys rather than in one call: the set is ~K·M² doubles and the
// flat merge packs a second copy of whatever it is handed, so a single call held the whole set twice
// — tens of GB per bond at production scale, and neither copy shrinks with the rank count.
// H is replicated — every rank keeps it — and rides in the final group.
void allreduce_grow_sh(const RunContext& run, RenormBlock& Y) {
    if (run.comm.size <= 1)
        return;
    const SymmetryRules& rules = run.sym;
    const std::size_t budget = forming_budget_doubles(run.cfg);
    // Group sizes must be rank-uniform: the partials have divergent structures (that is what the
    // union merge repairs), so the local stored size differs per rank and grouping by it would give
    // the ranks different group boundaries — the collectives would then pair up across groups and
    // read each other's key streams as garbage. The Δq-allowed extent of S(i,s) over the block's
    // sectors depends only on the (rank-uniform) basis, so it is the same measure everywhere.
    const auto uniform_elems = [&Y, &rules](const std::array<int, 2>& k) {
        const OpSymSet sym = op_sym(rules, OpKind::S, k[1], 0); // comp-S annihilates one electron (of spin k[1])
        std::size_t n = 0;
        for (std::size_t ob = 0; ob < Y.secs.size(); ++ob)
            for (std::size_t ok = 0; ok < Y.secs.size(); ++ok)
                if (rules.allows(sym, Y.secs[ob].q, Y.secs[ok].q))
                    n += static_cast<std::size_t>(Y.secs[ob].len) * Y.secs[ok].len;
        return n;
    };
    std::vector<BlockSparseOp*> ops;
    std::size_t acc = 0;
    auto flush = [&]() {
        if (ops.empty())
            return;
        compop_allreduce_bsops(ops);
        ops.clear();
        acc = 0;
    };
    for (auto& kv : Y.S.m) {
        ops.push_back(&kv.second);
        acc += uniform_elems(kv.first);
        if (acc >= budget)
            flush(); // group full: complete it
    }
    ops.push_back(&Y.H);
    flush();
}

// The owner of a stored operator: its identity names it (a store operator always has one).
int owner_of(const Distribution& dist, const BlockSparseOp& op) {
    if (!op.id.named())
        throw std::logic_error("a stored operator without its identity has no owner");
    return dist.owner(op.id.get());
}

// Distribution audit (COMPOP_POISON_FOREIGN, np>1): overwrite the values of every cre/des/S
// entry whose (orbital, spin) this rank does not own (Distribution::s_key_owner — the key a distributed
// store would use) with NaN, right after the block is completed. A consumer that reads a foreign
// value poisons its result and the gates fail loudly — enumerating exactly the reads a
// distributed store must eliminate or transport. Structure (keys, dims, Δq) is untouched: it
// stays replicated under distribution, and the rank-uniform recipe/region enumeration and the
// zero-weight completion slots depend on it. A/B are already owned-share; H stays replicated.
// Distributed store split: foreign-owned entries drop their values and keep a structural stub
// (keys, dims, diagonal) — the rank-uniform recipe/region enumeration reads only structure, and
// every value consumer is owner-aligned (proven by the COMPOP_POISON_FOREIGN audit). The
// owner keeps the full operator; the union of owners reconstructs everything. S always, cre/des
// where cd_distributed holds. Applies only to the truncating GPU grow at more than one rank —
// lossless and warm-up blocks are small and stay replicated.
void distribute_stores(const RunContext& run, RenormBlock& Y) {
    const Distribution& dist = run.dist;
    if (!dist.distributed())
        return;
    auto foreign = [&](const BlockSparseOp& op) { return owner_of(dist, op) != dist.rank(); };
    if (cd_distributed(run.sym, run.comm.size))
        for (std::size_t a = 0; a < Y.e.orbs.size(); ++a)
            for (int s = 0; s < 2; ++s) {
                if (a < Y.cre.size() && foreign(Y.cre[a][s]))
                    bs_to_stub(Y.cre[a][s], StubWhy::Foreign);
                if (a < Y.des.size() && foreign(Y.des[a][s]))
                    bs_to_stub(Y.des[a][s], StubWhy::Foreign);
            }
    for (auto& kv : Y.S.m)
        if (foreign(kv.second))
            bs_to_stub(kv.second, StubWhy::Foreign);
}

void poison_foreign_ops(const RunContext& run, RenormBlock& Y) {
    const Config& cfg = run.cfg;
    const Distribution& dist = run.dist;
    if (!cfg.poison_foreign || run.comm.size <= 1)
        return;
    if (cfg.debug)
        std::fprintf(stderr,
                     "[poison] rank %d: block nloc=%zu M=%d mask=%d\n",
                     run.comm.rank,
                     Y.e.orbs.size(),
                     Y.dim(),
                     cfg.poison_foreign);
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    auto fill = [&](BlockSparseOp& op) {
        for (DenseMatrix& b : op.blk)
            std::fill(b.data().begin(), b.data().end(), qnan);
    };
    // Device mode: foreign cre/des are stubs whose only bytes are the bs_to_stub diagonals of
    // off-diagonal blocks — semantically dead, and provably result-inert (the device run equals
    // the host-window run exactly). Poisoning them just trips legitimate structural copies, so
    // the cd audit is a no-op here; the device design's sharp audit is the stub solve itself.
    if ((cfg.poison_foreign & 1) && !cd_device_mode(cfg, run.comm.size) && cd_distributed(run.sym, run.comm.size))
        for (std::size_t a = 0; a < Y.e.orbs.size(); ++a)
            for (int s = 0; s < 2; ++s)
                if (dist.s_key_owner(Y.e.orbs[a], s) != dist.rank()) {
                    // Sub-masks 4/8 poison only cre / only des — the audit's bisection knobs.
                    const int pf = cfg.poison_foreign;
                    if (a < Y.cre.size() && !(pf & 8))
                        fill(Y.cre[a][s]);
                    if (a < Y.des.size() && !(pf & 4))
                        fill(Y.des[a][s]);
                }
    if (cfg.poison_foreign & 2)
        for (auto& kv : Y.S.m)
            if (dist.s_key_owner(kv.first[0], kv.first[1]) != dist.rank())
                fill(kv.second);
}

} // namespace

// Transient rehydration of the distributed cre/des for a consumer window that needs foreign
// values (the grow's new-site cross terms; the measurement/RDM passes): each entry's owner
// broadcasts its full operator, receivers restore the values in place; des is rebuilt as the
// transpose (the grow's own invariant), halving the wire volume. The pager copy was saved in the
// localized state, so nothing hydrated ever reaches disk. Collective at more than one rank.
void compop_hydrate_cd(const RunContext& run, RenormBlock& X, bool force_host) {
    if (run.comm.size <= 1 || X.dim() == 0)
        return;
    // Device mode: the per-bond device region covers every executor read — no host window. The
    // measurement hook forces the host path (its passes read host values element-wise).
    if (!force_host && cd_device_mode(run.cfg, run.comm.size))
        return;
    const Distribution& dist = run.dist;
    if (X.cd_hydrated)
        return; // window already open (the solve's window feeds the grow)

    CProfScope _h("grow/hydrate_cd");
    // One packed collective, no serialization: the block structure (keys, dims) is rank-uniform —
    // stubs keep it — so the slot layout is computable locally and only the raw values move.
    // Owners memcpy their blocks into the layout, a single region sum (device collective over
    // NVLink when NCCL is up; disjoint slots + zeros = an exact broadcast) completes it, and the
    // receivers memcpy back — rebuilding des as the transpose (the grow's own invariant, halving
    // the wire). A write_bsop/stringstream round-trip would copy every window several times
    // through host memory and dominate the hydration cost at scale.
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
        if (dist.s_key_owner(X.e.orbs[i / 2], static_cast<int>(i & 1)) != dist.rank())
            continue;
        const BlockSparseOp& op = X.cre[i / 2][i & 1]; // owner's copy is full
        std::size_t o = off[i];
        for (int x = 0; x < op.nblocks(); ++x) {
            const std::size_t n = op.blk[x].data().size();
            std::memcpy(region.data() + o, op.blk[x].data().data(), n * sizeof(double));
            o += n;
        }
    }
    if (compop_nccl_available())
        gpu_allreduce_host_region(region.data(), region.size());
    else
        compop_allreduce_sum(region.data(), region.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (long ii = 0; ii < static_cast<long>(ne); ++ii) {
        const std::size_t i = static_cast<std::size_t>(ii);
        if (i / 2 >= X.cre.size())
            continue;
        const std::size_t a = i / 2;
        const int s2 = static_cast<int>(i & 1);
        if (dist.s_key_owner(X.e.orbs[a], s2) == dist.rank())
            continue;
        BlockSparseOp& op = X.cre[a][s2];
        std::size_t o = off[i];
        for (int x = 0; x < op.nblocks(); ++x) {
            const int r = op.brows(x), c = op.bcols(x);
            DenseMatrix m(r, c, 0.0);
            std::memcpy(m.data().data(), region.data() + o, static_cast<std::size_t>(r) * c * sizeof(double));
            op.blk[static_cast<std::size_t>(x)] = std::move(m);
            o += static_cast<std::size_t>(r) * c;
        }
        op.vrows.clear(); // full again — no longer a stub
        op.vcols.clear();
        if (a < X.des.size())
            X.des[a][s2] = bs_transpose(op);
    }
    seal_ids(X); // des was rebuilt
    X.cd_hydrated = true;
}

// Resolved cd-device mode: hydrate the distributed cre/des into a device region instead of the
// host stores. Auto = on at more than one rank, where the cre/des are distributed (the whole point
// of the distribution is removing the foreign values from host RAM); 0 = host windows.
bool cd_device_mode(const Config& cfg, int ranks) {
    const int d = cfg.cd_device;
    if (ranks <= 1)
        return false;
    return d < 0 ? true : d != 0; // auto = on (validated end to end; 0 = host windows)
}

bool cd_distributed(const SymmetryRules& rules, int ranks) {
    return ranks > 1 && !rules.spin_adapted();
}

// Device-side hydration of both solve blocks into one per-bond region (residency.hpp
// compop_cd_ctx_set): rank-uniform slot layout from the stub structure — all cre slots first, then
// all des slots — owners H2D their full cre blocks, one region sum over the cre half completes the
// union, and the cre block ids are registered, each serving its des transposed — every GpuBondCtx
// chain resolves them as its last resort, so the matvec plan and
// the grow executor read the region while the host stores stay stubs for good. alloc_resident
// re-zeroes the region and clears the registry, so one call per bond covers both blocks.
void compop_hydrate_cd_wait() {
    if (!compop_residency().cd_pending)
        return;
    CProfScope _w("bond/hydrate_cd-wait");
    gpu_cd_allreduce_end();
    compop_residency().cd_pending = false;
}
// Each block is downloaded into its true dimensions; a key registered transposed (des on its cre
// slot) arrives transposed and is transposed back on the host.
// Single-threaded by contract: the download bounces through one shared pinned staging buffer, so
// concurrent calls would read each other's bytes. Callers that need many operators materialize
// them in a serial pass before starting their threads.
namespace {
template <class Lookup>
BlockSparseOp fetch_host_via(const BlockSparseOp& stub, Lookup lookup, const char* missing) {
    BlockSparseOp out = stub;
    out.id.set(stub.id.get()); // the same operator, its values on the host
    out.why = StubWhy::None;
    out.vrows.clear();
    out.vcols.clear();
    for (int x = 0; x < stub.nblocks(); ++x) {
        const int r = stub.brows(x), c = stub.bcols(x);
        const std::size_t n = static_cast<std::size_t>(r) * static_cast<std::size_t>(c);
        DenseMatrix m(r, c, 0.0);
        if (n) {
            bool tr = false;
            const double* dev = lookup(operand_handle(stub, x), &tr);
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
BlockSparseOp compop_cd_fetch_host(const BlockSparseOp& stub) {
    return fetch_host_via(
        stub,
        [](const OperandHandle& h, bool* tr) { return GpuBondCtx::cd_lookup(h, tr); },
        "compop_cd_fetch_host: operator block is not in the cre/des device window");
}
BlockSparseOp compop_ab_fetch_host(const BlockSparseOp& stub) {
    return fetch_host_via(
        stub,
        [](const OperandHandle& h, bool* tr) { return compop_ab_lookup(h, tr); },
        "compop_ab_fetch_host: pair block is not in the A/B device window");
}
BlockSparseOp compop_ctx_fetch_host(const BlockSparseOp& stub, const GpuBondCtx& ctx) {
    return fetch_host_via(
        stub,
        [&ctx](const OperandHandle& h, bool* tr) { return ctx.device(h, tr); },
        "compop_ctx_fetch_host: operator block is not in the device context");
}
// One bond's cre/des region layout (rank-uniform: stub dims are the true dims). The cre slots come first,
// then the des slots in the same order: only the cre half carries values into the collective (the
// des half is derived from it), so the region sum runs over the prefix and half the wire disappears.
// The two passes walk the blocks in one identical order.
struct CdSlot {
    std::size_t off, n;
    bool is_des;
    OperandId id;
    bool adj = false; // a cre slot whose des is registered on it
};
struct CdFill {
    const double* host;
    std::size_t off, n;
};
struct CdLayout {
    std::vector<CdSlot> reg;
    std::vector<CdFill> fills; // this rank's owned cre slots
    std::size_t cre_tot = 0;   // the region holds cre only
};
namespace {
// The region holds cre only, and each des key is registered on its cre slot as the transpose: des =
// creᵀ is the grow's own invariant, and both executors XOR their per-operand transpose flag for a
// slot registered this way, so no consumer changes.
CdLayout cd_layout(const Distribution& dist, const RenormBlock* A, const RenormBlock* B) {
    const RenormBlock* bl[2] = {A, B};
    CdLayout lay;
    std::vector<CdSlot>& reg = lay.reg;
    std::vector<CdFill>& fills = lay.fills;
    std::size_t tot = 0;
    auto walk = [&](bool des_pass) {
        for (const RenormBlock* Xp : bl) {
            if (!Xp || Xp->dim() == 0)
                continue;
            const RenormBlock& X = *Xp;
            for (std::size_t a = 0; a < X.cre.size() && a < X.e.orbs.size(); ++a)
                for (int sp = 0; sp < 2; ++sp) {
                    const BlockSparseOp& cre = X.cre[a][sp];
                    const bool owned = owner_of(dist, cre) == dist.rank();
                    const BlockSparseOp* des = a < X.des.size() ? &X.des[a][sp] : nullptr;
                    for (int x = 0; x < cre.nblocks(); ++x) {
                        const std::size_t n = static_cast<std::size_t>(cre.brows(x)) * cre.bcols(x);
                        if (!n)
                            continue;
                        if (!des_pass) {
                            reg.push_back({tot, n, false, operand_id(cre, x)});
                            if (owned)
                                fills.push_back({cre.blk[x].data().data(), tot, n});
                            tot += n;
                        }
                        else if (des && x < des->nblocks())
                            reg.push_back({0, n, true, operand_id(*des, x)});
                    }
                }
        }
    };
    walk(/*des_pass=*/false);
    lay.cre_tot = tot;
    walk(/*des_pass=*/true);
    // Pair each des entry with its cre slot: both passes emitted one entry per non-empty block in
    // the same order, so the k-th des entry belongs to the k-th cre slot.
    std::vector<std::size_t> cre_at;
    cre_at.reserve(reg.size());
    for (std::size_t i = 0; i < reg.size(); ++i)
        if (!reg[i].is_des)
            cre_at.push_back(i);
    std::size_t k = 0;
    for (CdSlot& sl : reg) {
        if (!sl.is_des)
            continue;
        if (k >= cre_at.size())
            throw std::runtime_error("compop_hydrate_cd_device: cre/des slot walks disagree");
        sl.off = reg[cre_at[k]].off;
        reg[cre_at[k++]].adj = true;
    }
    return lay;
}
} // namespace

std::size_t compop_cd_region_doubles(const RunContext& run, const RenormBlock* L, const RenormBlock* R) {
    return cd_layout(run.dist, L, R).cre_tot;
}

namespace {
// Visit every operator of X with the identity seal_ids gives it.
template <class Op, class Block, class F>
void each_op_id(Block& X, F&& f) {
    for (std::size_t a = 0; a < X.cre.size(); ++a) {
        const int orb = a < X.e.orbs.size() ? X.e.orbs[a] : static_cast<int>(a);
        for (int s = 0; s < 2; ++s) {
            f(static_cast<Op&>(X.cre[a][static_cast<std::size_t>(s)]), make_op_id(X.id, Fam::Cre, kViewPlain, orb, s));
            if (a < X.des.size())
                f(static_cast<Op&>(X.des[a][static_cast<std::size_t>(s)]),
                  make_op_id(X.id, Fam::Cre, kViewAdj, orb, s));
        }
    }
    auto pairs = [&](auto& st, Fam fam) {
        for (auto& kv : st.m)
            f(static_cast<Op&>(kv.second),
              make_op_id(X.id, fam, kViewPlain, kv.first[0], kv.first[1], kv.first[2], kv.first[3]));
    };
    pairs(X.A, Fam::A);
    pairs(X.B, Fam::B);
    pairs(X.P, Fam::P);
    pairs(X.Q, Fam::Q);
    for (auto& kv : X.S.m)
        f(static_cast<Op&>(kv.second), make_op_id(X.id, Fam::S, kViewPlain, kv.first[0], kv.first[1]));
    f(static_cast<Op&>(X.H), make_op_id(X.id, Fam::H, kViewPlain));
}
} // namespace

void seal_ids(RenormBlock& X) {
    each_op_id<BlockSparseOp>(X, [](BlockSparseOp& op, const OpId& id) { op.id.set(id); });
}

int verify_ids(const RenormBlock& X, std::string* first) {
    int bad = 0;
    each_op_id<const BlockSparseOp>(X, [&](const BlockSparseOp& op, const OpId& id) {
        if (op.id.get() == id)
            return;
        if (bad++ == 0 && first)
            *first = to_string(make_operand_id(id, 0, 0)) + (op.id.named() ? " carries another id" : " is anonymous");
    });
    return bad;
}

BlockShape block_shape(const SymmetryRules& rules, const RenormBlock& X, char side) {
    BlockShape s;
    s.side = side;
    s.orbs = X.e.orbs;
    s.secs = X.secs;
    std::size_t allowed = 0, held = 0;
    for (std::size_t a = 0; a < X.cre.size() && a < X.e.orbs.size(); ++a)
        for (int sp = 0; sp < n_one_channels(rules); ++sp) {
            const OpSymSet sym = sym_cre(rules, sp);
            for (const SecRange& bra : X.secs)
                for (const SecRange& ket : X.secs)
                    if (bra.len && ket.len && rules.allows(sym, bra.q, ket.q))
                        ++allowed;
            const BlockSparseOp& op = X.cre[a][static_cast<std::size_t>(sp)];
            for (int x = 0; x < op.nblocks(); ++x)
                if (op.brows(x) && op.bcols(x))
                    ++held;
        }
    s.fill = allowed ? static_cast<double>(held) / static_cast<double>(allowed) : 1.0;
    return s;
}

void compop_hydrate_cd_device(const RunContext& run, const RenormBlock* A, const RenormBlock* B, GpuBondCtx& cd) {
    compop_cd_stream_end();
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
    const CdLayout lay = cd_layout(run.dist, A, B);
    const std::vector<CdSlot>& reg = lay.reg;
    const std::vector<CdFill>& fills = lay.fills;
    const std::size_t tot = lay.cre_tot;
    if (cd_prof)
        cprof_add("cd/layout (host)", cprof_now() - t_layout);
    if (prof_level() >= 3 && run.comm.rank == 0)
        std::fprintf(stderr, "    [cd] region %.2f MB (cre; des = creᵀ on read)\n", tot * 8 / 1048576.0);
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
    // Disjoint owner slots + zeros: the sum is the union. One collective over the whole prefix,
    // not one per owner run — a collective's cost at scale is dominated by the wire volume of the
    // aggregate, and NCCL's all-reduce aggregates inside the node before anything crosses the
    // network, which a sequence of small per-owner broadcasts cannot.
    // Its own scope, so the completion is charged to "cd/reduce" in the collective ledger (volume,
    // exposed time, arrival skew, achieved rate) rather than to the whole hydration. Issued
    // asynchronously: the values are first read by the comp-S forming, and compop_hydrate_cd_wait()
    // is called ahead of it, so the P/Q forming in between is what the transfer hides behind.
    {
        CProfScope _r("cd/reduce");
        compop_residency().cd_pending = gpu_cd_allreduce_begin(base, tot);
    }
    if (cd_prof && run.comm.rank == 0)
        std::fprintf(stderr, "    [cd] fill %zu slots / %.2f MB\n", fills.size(), fill_n * 8 / 1048576.0);
    for (const CdSlot& sl : reg)
        if (!sl.is_des)
            cd.register_resident(sl.id, sl.off, sl.adj);
    if (run.cfg.debug) { // region self-check: owner slots must round-trip exactly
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
                     run.comm.rank,
                     bad,
                     checked);
    }
    if (run.cfg.debug)
        std::fprintf(stderr,
                     "[cd-dev] rank %d: region %.1f MB, %zu blocks registered, %zu owner slots\n",
                     run.comm.rank,
                     tot * 8.0 / 1e6,
                     reg.size(),
                     fills.size());
}

// ---- Streamed cre/des region -------------------------------------------------------------------
// The full union of both blocks' cre is K·D² doubles on every rank. With the matvec's forming
// resident, its foreign cre are read once, by the executor's constructor, so the union never has
// to be resident as a whole: the layout is kept, the executor records what it reads, and
// compop_cd_stream_run fills the union slice by slice (owners upload, one all-reduce per slice)
// while the executor copies its term operands and runs its forming from each slice. The grow reads
// only the cre its own new pairs need (and the owned ones): those land in a small per-rank need
// region, which the grow resolves like the full region.
struct CdStreamState {
    bool active = false; // the layout is kept and the bond's matvec streams it
    bool served = false; // the stream ran for this bond: the grow reads the need region
    CdLayout lay;
    std::unordered_map<OperandId, std::size_t, OperandIdHash> slot_of; // key → index into lay.reg
    std::vector<std::size_t> need;                                     // indices into lay.reg (cre and des keys)
};

Residency::Residency() : cds(std::make_unique<CdStreamState>()) {}
Residency::~Residency() = default;

Residency& compop_residency() {
    if (const RunContext* run = current_run())
        return run->res;
    static Residency process;
    return process;
}

namespace {
CdStreamState& cds() {
    return *compop_residency().cds;
}

// The layout slot of h (-1: none; a row slice and an anonymous handle have none).
long cds_slot(const OperandHandle& h) {
    if (!h.id.named() || h.off != 0)
        return -1;
    const auto it = cds().slot_of.find(h.id);
    return it == cds().slot_of.end() ? -1 : static_cast<long>(it->second);
}
} // namespace

bool compop_cd_prepare(const RunContext& run,
                       const RenormBlock* L,
                       const RenormBlock* R,
                       const RenormBlock* grow_src,
                       int grow_site,
                       GpuBondCtx& cd) {
    compop_cd_stream_end();
    const int mode = run.cfg.cd_stream;
    const bool may_stream = mode != 0 && run.comm.size > 1;
    if (may_stream) {
        CdLayout lay = cd_layout(run.dist, L, R);
        const bool big = lay.cre_tot * sizeof(double) * 8 >= mem_device_total();
        if (mode == 1 || big) {
            cds().lay = std::move(lay);
            cds().active = true;
            for (std::size_t k = 0; k < cds().lay.reg.size(); ++k)
                if (cds().lay.reg[k].id.named())
                    cds().slot_of.emplace(cds().lay.reg[k].id, k);
            // The grow's need set: X's owned cre/des and those of every pair (i,p) this rank owns.
            if (grow_src && grow_site >= 0) {
                const RenormBlock& X = *grow_src;
                const Distribution& dist = run.dist;
                const int rank = dist.rank();
                for (std::size_t a = 0; a < X.cre.size() && a < X.e.orbs.size(); ++a)
                    for (int sp = 0; sp < 2; ++sp) {
                        const int i = X.e.orbs[a] * 2 + sp;
                        const bool want = dist.s_key_owner(X.e.orbs[a], sp) == rank
                                          || dist.pair_owner(i, grow_site * 2) == rank
                                          || dist.pair_owner(i, grow_site * 2 + 1) == rank;
                        if (!want)
                            continue;
                        auto take = [&](const BlockSparseOp& op) {
                            for (int x = 0; x < op.nblocks(); ++x) {
                                const long k = cds_slot(operand_handle(op, x));
                                if (k >= 0)
                                    cds().need.push_back(static_cast<std::size_t>(k));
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
    compop_hydrate_cd_device(run, L, R, cd);
    return false;
}

bool compop_cd_stream_active() {
    return cds().active;
}
std::size_t compop_cd_stream_reserve_bytes() {
    if (!cds().active)
        return 0;
    std::size_t need = 0;
    std::unordered_set<std::size_t> seen;
    for (std::size_t k : cds().need)
        if (seen.insert(cds().lay.reg[k].off).second)
            need += cds().lay.reg[k].n;
    const std::size_t slice =
        std::min(cds().lay.cre_tot, static_cast<std::size_t>(std::max(1L, compop_cfg().cd_stream_slice)));
    return (slice + need) * sizeof(double);
}
bool compop_cd_stream_served() {
    return cds().served;
}

bool compop_cd_stream_slot(const OperandHandle& h, std::size_t* off, std::size_t* n, bool* transposed) {
    if (!cds().active)
        return false;
    const long k = cds_slot(h);
    if (k < 0)
        return false;
    const CdSlot& sl = cds().lay.reg[static_cast<std::size_t>(k)];
    if (off)
        *off = sl.off;
    if (n)
        *n = sl.n;
    if (transposed)
        *transposed = sl.is_des;
    return true;
}

void compop_cd_stream_run(std::size_t budget,
                          const std::function<void(const double*, std::size_t, std::size_t)>& visit) {
    if (!cds().active)
        return;
    CProfScope _s("cd/stream");
    const CdLayout& lay = cds().lay;
    // The need region: one slot per distinct cre slot, the des keys on it transposed.
    GpuBondCtx* cd = compop_cd_ctx_get();
    std::map<std::size_t, std::array<std::size_t, 2>> need_off; // cre-prefix offset → {need offset, length}
    std::size_t need_tot = 0;
    for (std::size_t k : cds().need) {
        const CdSlot& sl = lay.reg[k];
        if (need_off.emplace(sl.off, std::array<std::size_t, 2>{need_tot, sl.n}).second)
            need_tot += sl.n;
    }
    if (cd) {
        cd->alloc_resident(need_tot);
        for (std::size_t k : cds().need) {
            const CdSlot& sl = lay.reg[k];
            if (!sl.is_des)
                cd->register_resident(sl.id, need_off.at(sl.off)[0], sl.adj);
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
    cds().active = false;
    cds().served = true;
}

void compop_cd_stream_full(GpuBondCtx& cd) {
    if (!cds().active)
        return;
    // Same layout, the whole union at once (a rolling forming reads its sources every apply).
    const CdLayout& lay = cds().lay;
    cd.alloc_resident(lay.cre_tot);
    double* base = cd.resident_base();
    for (const CdFill& f : lay.fills)
        gpu_region_h2d(base, f.off, f.host, f.n);
    {
        CProfScope _r("cd/reduce");
        gpu_allreduce_region(base, lay.cre_tot);
    }
    for (const CdSlot& sl : lay.reg)
        if (!sl.is_des)
            cd.register_resident(sl.id, sl.off, sl.adj);
    compop_cd_stream_end();
}

void compop_cd_stream_end() {
    cds() = CdStreamState{};
}

// Close a hydration window: foreign values fall back to NaN (audit) and stubs (distribution), so
// reads outside the window stay loud. Idempotent; no-op when neither mode is active.
void compop_localize_stores(const RunContext& run, RenormBlock& X) {
    if (X.dim() == 0)
        return;
    poison_foreign_ops(run, X);
    distribute_stores(run, X);
    X.cd_hydrated = false;
}

namespace {

// Shared body of the dense grow_renorm / grow_renorm_left (see renorm_block.hpp for the algebra).
// S is the dot-extended operator set (SysDotOps / EnvDotOps — identical member layout);
// sysSide selects the C dot-slice row formula (sys: x*4+a, dot least significant; env:
// a*Dx+x, dot most significant) and the lossless materialization.
template <class DotOpsT>
RenormBlock grow_renorm_project(const RunContext& run, const DotOpsT& S, int Dx, const DenseMatrix& C, bool sysSide) {
    const SymmetryRules& rules = run.sym;
    const DotLayout lay{DotOp::kDots, Dx, sysSide};
    const bool lossless = (C.rows() == 0);
    const int Mnew = lossless ? lay.dim() : C.cols();

    std::array<DenseMatrix, 4> Ca; // dot-slices of C (see above)
    if (!lossless)
        for (int a = 0; a < DotOp::kDots; ++a) {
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
        for (int a = 0; a < DotOp::kDots; ++a)
            for (int b = 0; b < DotOp::kDots; ++b) {
                if (!O.has(a, b))
                    continue;
                const DenseMatrix blk = O.dense(a, b);
                add_scaled(R, matmul(transpose(Ca[a]), matmul(blk, Ca[b])), 1.0);
            }
        return R;
    };

    RenormBlock Y;
    Y.id = issue_block_id(sysSide ? 'L' : 'R', sysSide ? S.orbs.back() : S.orbs.front());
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
            Y.cre[a][s] = to_blocksparse(rules, trunc_dot(S.cre.at({g, s})), Y.secs, Y.secs, sym_cre(rules, s));
            Y.des[a][s] = bs_transpose(Y.cre[a][s]); // des = cre† (truncation commutes with ᵀ)
        }
    }
    for (const auto& kv : S.A)
        Y.A.set(rules, kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.B)
        Y.B.set(rules, kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.P)
        Y.P.set(rules, kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.Q)
        Y.Q.set(rules, kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.S)
        Y.S.set(rules, kv.first, trunc_dot(kv.second));
    Y.H = to_blocksparse(rules, trunc_dot(S.H), Y.secs, Y.secs, {OpSym{0, 0}});
    {
        CProfScope _t("grow/mpi_reduceSH");
        allreduce_grow_sh(run, Y);
    } // MPI S/H completion (no-op serially)
    seal_ids(Y);
    return Y;
}

} // namespace

namespace {
// The complementary S/P/Q of the dense grow: the recipe factor lists, materialized on the host and
// expanded to dot-transfer blocks.
template <class DotOpsT>
void add_comp_dot_blocks(const RunContext& run,
                         DotOpsT& S,
                         const RenormBlock& X,
                         int p,
                         const Integrals& ints,
                         const std::vector<int>& externals,
                         bool sysSide) {
    const BSBlock bx = bs_block(X);
    S.S = comp_S_facs(run, X, p, ints, externals, bx, sysSide, /*shells=*/false, nullptr);
    CompPQFacs pq = comp_PQ_facs(run, X, p, ints, externals, bx, sysSide, /*shells=*/false, nullptr);
    S.P = std::move(pq.P);
    S.Q = std::move(pq.Q);
    for (auto* ops : {&S.P, &S.Q})
        for (auto& kv : *ops)
            expand_dot_blocks(kv.second);
    for (auto& kv : S.S)
        expand_dot_blocks(kv.second);
}
} // namespace

RenormBlock grow_renorm(const RunContext& run,
                        const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const DenseMatrix& C) {
    SysDotOps S = build_sys_dotblocks(run, X, p, ints);
    add_comp_dot_blocks(run, S, X, p, ints, externals, /*sysSide=*/true);
    return grow_renorm_project(run, S, X.dim(), C, /*sysSide=*/true);
}

RenormBlock grow_renorm_left(const RunContext& run,
                             const RenormBlock& X,
                             int p,
                             const Integrals& ints,
                             const std::vector<int>& externals,
                             const DenseMatrix& C) {
    EnvDotOps S = build_env_dotblocks(run, X, p, ints);
    add_comp_dot_blocks(run, S, X, p, ints, externals, /*sysSide=*/false);
    return grow_renorm_project(run, S, X.dim(), C, /*sysSide=*/false);
}

namespace {
// Expand kept-basis sector ranges to a per-state QN vector (sector_ranges(qn) == keptSecs again,
// since sector_vecs leaves the kept columns sector-contiguous).
std::vector<SZ> qn_from_secs(const std::vector<SecRange>& secs, int dim) {
    std::vector<SZ> qn(dim);
    for (const SecRange& s : secs)
        for (int i = 0; i < s.len; ++i)
            qn[s.start + i] = s.q;
    return qn;
}

// The kept basis of the block grown from X by the site p: X.orbs ∪ {p} on the system side (p last),
// {p} ∪ X.orbs on the environment side (p first), with the sectors of C's kept basis. The orbital
// order is the recipes' order, which the cre/des index alignment relies on.
RenormBlock grown_basis(const RenormBlock& X, int p, const BlockC& C, bool sysSide) {
    RenormBlock Y;
    Y.id = issue_block_id(sysSide ? 'L' : 'R', p);
    Y.e.orbs = X.e.orbs;
    if (sysSide)
        Y.e.orbs.push_back(p);
    else
        Y.e.orbs.insert(Y.e.orbs.begin(), p);
    Y.e.dim = C.keptDim;
    Y.qn = qn_from_secs(C.keptSecs, C.keptDim); // sector_ranges(Y.qn) == C.keptSecs
    Y.setbasis();
    return Y;
}

// A partial S(i, spin) (is_s) or H of the host grow on the rank-uniform layout of the device S/H
// completion: every allowed block of S (one electron, of `spin`, annihilated), the diagonal blocks
// of H, in (bra, ket) order, zero where this rank formed none. Blocks outside the layout (none
// expected) follow in their own order.
void to_sh_layout(const SymmetryRules& rules,
                  BlockSparseOp& op,
                  const std::vector<SecRange>& secs,
                  bool is_s,
                  int spin) {
    std::map<std::array<int, 2>, int> have;
    for (int b = 0; b < op.nblocks(); ++b)
        have[{op.bra[b], op.ket[b]}] = b;
    std::vector<char> used(op.blk.size(), 0);
    const OpSymSet s_sym = op_sym(rules, OpKind::S, spin, 0);
    const int ns = static_cast<int>(secs.size());
    BlockSparseOp out;
    for (int ob = 0; ob < ns; ++ob)
        for (int ok = 0; ok < ns; ++ok) {
            if (is_s ? !rules.allows(s_sym, secs[ob].q, secs[ok].q) : ob != ok)
                continue;
            out.bra.push_back(ob);
            out.ket.push_back(ok);
            const auto it = have.find({ob, ok});
            if (it == have.end()) {
                out.blk.emplace_back(secs[ob].len, secs[ok].len, 0.0);
                continue;
            }
            out.blk.push_back(std::move(op.blk[it->second]));
            used[it->second] = 1;
        }
    for (int b = 0; b < op.nblocks(); ++b)
        if (!used[b]) {
            out.bra.push_back(op.bra[b]);
            out.ket.push_back(op.ket[b]);
            out.blk.push_back(std::move(op.blk[b]));
        }
    op = std::move(out);
}

// Move the projected recipe result R (keyed {family, k0..3}: cre 0, A 1, B 2, S 3, H 4) into the
// grown block Y: cre (des its adjoint) for every orbital, the canonical A/B pairs, S for every
// external orbital and H, over the key channels of the run's mode. A key missing from R (another
// rank's A/B pair) leaves an empty operator. `shd` is the device S/H completion of the GPU grow; when
// it ran, S and H come from it. The host grow passes none: S and H come from R and are completed
// across ranks here, on the device completion's layout so that every rank hands the merge the same
// structure.
void take_projected(const RunContext& run,
                    RenormBlock& Y,
                    std::map<std::array<int, 5>, BlockSparseOp>& R,
                    const std::vector<int>& externals,
                    ShDevice* shd) {
    const SymmetryRules& rules = run.sym;
    const int nloc = static_cast<int>(Y.e.orbs.size());
    const int n1 = n_one_channels(rules);
    Y.cre.resize(nloc);
    Y.des.resize(nloc);
    auto take = [&](std::array<int, 5> k) {
        auto it = R.find(k);
        return it != R.end() ? std::move(it->second) : BlockSparseOp();
    };
    for (int a = 0; a < nloc; ++a)
        for (int s = 0; s < n1; ++s)
            Y.cre[a][s] = take({recipe_code(Fam::Cre), Y.e.orbs[a], s, 0, 0});
    // every des is the adjoint of its own cre: one orbital and channel per iteration
    const int nad = nloc * n1;
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < nad; ++i)
        Y.des[i / n1][i % n1] = bs_adjoint(rules, Y.cre[i / n1][i % n1], 1, Y.secs);
    // Base-only store (KY09 §III.A): the recipes emit only the canonical half, the pairs of sites
    // μ_i <= μ_j, A off the diagonal and on it where it exists.
    for (int gi : Y.e.orbs)
        for (int gj : Y.e.orbs)
            for (const std::array<int, 2>& st : pair_channels(rules)) {
                const int mi = rules.pair_site(gi, st[0]), mj = rules.pair_site(gj, st[1]);
                if (mi > mj)
                    continue;
                if (mi < mj || rules.diagonal_a(st[0]))
                    Y.A.set({gi, gj, st[0], st[1]}, take({recipe_code(Fam::A), gi, gj, st[0], st[1]}));
                Y.B.set({gi, gj, st[0], st[1]}, take({recipe_code(Fam::B), gi, gj, st[0], st[1]}));
            }
    if (shd && shd->used) {
        for (int i : externals)
            for (int s = 0; s < n1; ++s)
                Y.S.set({i, s}, std::move(shd->S.at({i, s})));
        Y.H = std::move(shd->H);
        return;
    }
    for (int i : externals)
        for (int s = 0; s < n1; ++s)
            Y.S.set({i, s}, take({recipe_code(Fam::S), i, s, 0, 0}));
    Y.H = take({recipe_code(Fam::H), 0, 0, 0, 0});
    if (!shd) {
        CProfScope _t("grow/mpi_reduceSH");
        if (run.comm.size > 1) {
            for (auto& kv : Y.S.m)
                to_sh_layout(rules, kv.second, Y.secs, /*is_s=*/true, kv.first[1]);
            to_sh_layout(rules, Y.H, Y.secs, /*is_s=*/false, 0);
        }
        allreduce_grow_sh(run, Y); // MPI S/H completion (no-op serially)
    }
}

// The host grow: the recipe of the GPU grow (form_project_all_host), then the shared take-out.
RenormBlock grow_renorm_host(const RunContext& run,
                             const RenormBlock& X,
                             int p,
                             const Integrals& ints,
                             const std::vector<int>& externals,
                             const BlockC& C,
                             bool form_pq,
                             bool sysSide) {
    if (C.empty()) // lossless (warm-up, block dim ≤ max_bond): dense grow, ops stored block-sparse
        return sysSide ? grow_renorm(run, X, p, ints, externals, DenseMatrix())
                       : grow_renorm_left(run, X, p, ints, externals, DenseMatrix());
    RenormBlock Y = grown_basis(X, p, C, sysSide);
    std::map<std::array<int, 5>, BlockSparseOp> R = form_project_all_host(run, X, p, ints, externals, C, sysSide);
    take_projected(run, Y, R, externals, nullptr);
    if (form_pq) {
        CProfScope _t("grow/formPQ");
        Y.P = form_comp_P(run, Y, ints, externals);
        Y.Q = form_comp_Q(run, Y, ints, externals);
    }
    seal_ids(Y);
    return Y;
}
} // namespace

RenormBlock grow_renorm_bs(const RunContext& run,
                           const RenormBlock& X,
                           int p,
                           const Integrals& ints,
                           const std::vector<int>& externals,
                           const BlockC& C,
                           bool form_pq) {
    return grow_renorm_host(run, X, p, ints, externals, C, form_pq, /*sysSide=*/true);
}

RenormBlock grow_renorm_left_bs(const RunContext& run,
                                const RenormBlock& X,
                                int p,
                                const Integrals& ints,
                                const std::vector<int>& externals,
                                const BlockC& C,
                                bool form_pq) {
    return grow_renorm_host(run, X, p, ints, externals, C, form_pq, /*sysSide=*/false);
}

RenormBlock grow_h_only(const RunContext& run,
                        const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const BlockC& C,
                        bool sysSide,
                        bool gpu) {
    RenormBlock Y = grown_basis(X, p, C, sysSide);
    const BSBlock bx = bs_block(X);
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _r("grow/recipe");
        comp_grow_recipe(run, X, p, ints, {}, bx, sysSide, recipe, dots, /*h_only=*/true);
    }
    const bool device = gpu && gpu_available();
    ShDevice shd;
    shd.out_secs = Y.secs;
    std::map<std::array<int, 5>, BlockSparseOp> R;
    if (device) {
        CProfScope _t("grow/gpu_proj");
        R = form_project_facs_gpu(run, recipe, dots, bx.secs, C, run.comm.size > 1 ? &shd : nullptr);
    }
    else {
        CProfScope _t("grow/construct");
        R = form_and_project_facs_host(run.sym, recipe, dots, bx.secs, C);
    }
    take_projected(run, Y, R, {}, device ? &shd : nullptr);
    seal_ids(Y);
    return Y;
}

namespace {

// Register every A,B block of Y at its device offset in the resident stash (filled by the GPU
// projection's keep-loop, keyed {family,k0..3,bra,ket} in `layout`), so (a) this bond's P,Q
// forming and (b) the next grow's projection reference the device-resident A,B instead of
// re-uploading them. Only A,B are stashed — they are the P,Q forming inputs and the bulk of
// the re-upload traffic. The layout names each block completely; the host stores are not read.
void register_ops_resident(const RenormBlock& Y,
                           const std::map<std::array<int, 7>, std::size_t>& layout,
                           GpuBondCtx& ctx) {
    for (const auto& [k, off] : layout)
        ctx.register_resident(
            make_operand_id(make_op_id(Y.id, recipe_fam(k[0]), kViewPlain, k[1], k[2], k[3], k[4]), k[5], k[6]),
            off);
}

// Shared body of grow_renorm_bs_gpu / grow_renorm_left_bs_gpu (contract in renorm_block.hpp):
// device projection of all families directly from X's stored compop, take-out into the
// RenormBlock, A,B residency registration, optional on-device P,Q forming.
// The A/B host-offload step of the GPU grow: move the real operators into *spill (the caller's
// AbWriter streams them to disk), keep compact diagonal stubs in the block (the stubs keep the
// operators' ids, under which the stash registers them). Runs before register_ops_resident.
// Gated on the stash: an op is stubbed only when the device stash holds it (its blocks are in
// `layout` — all-or-nothing per grow, see the stash cap) — every consumer of a stub (the matvec
// plan, the P/Q forming, the next grow's projection) reads the resident device copy, never host
// bytes. A grow whose stash did not fit keeps its A/B, on the host or streamed to the caller's sink.
void spill_ab(RenormBlock& Y, AbOps& spill, const std::map<std::array<int, 7>, std::size_t>& layout) {
    if (layout.empty())
        return; // stash skipped → the A/B stay where the projection left them
    auto one = [&](int fam, OpStore<std::array<int, 4>>& S) {
        for (auto& kv : S.m) {
            if (kv.second.nblocks() == 0)
                continue; // foreign/empty pairs have nothing to spill
            // The payload moves to the spill (the writer streams it to disk) and the block keeps a
            // stub, so the owned A/B share is never resident twice — a copy here doubled it at the
            // grow's host peak.
            BlockSparseOp full = std::move(kv.second);
            kv.second = bs_stub_of(full, StubWhy::Offloaded);
            spill.emplace_back(std::array<int, 5>{fam, kv.first[0], kv.first[1], kv.first[2], kv.first[3]},
                               std::move(full));
        }
    };
    one(recipe_code(Fam::A), Y.A);
    one(recipe_code(Fam::B), Y.B);
    Y.ab_stub = true;
}

RenormBlock grow_renorm_gpu(const RunContext& run,
                            const RenormBlock& X,
                            int p,
                            const Integrals& ints,
                            const std::vector<int>& externals,
                            const BlockC& C,
                            const GpuBondCtx* in_ctx,
                            GpuBondCtx* out_ctx,
                            const std::function<void()>& on_sources_done,
                            bool form_pq,
                            bool sysSide,
                            AbOps* ab_spill,
                            const GrowAb& ab) {
    if (out_ctx)
        out_ctx->reset(); // clear stale ping-pong contents first, so even the early-return
                          // (lossless) path leaves out_ctx empty ⇒ the caller sees no valid stash
    if (C.empty())        // lossless (warm-up): no truncation → dense grow (CPU, ops stored bs)
        return sysSide ? grow_renorm(run, X, p, ints, externals, DenseMatrix())
                       : grow_renorm_left(run, X, p, ints, externals, DenseMatrix());
    RenormBlock Y = grown_basis(X, p, C, sysSide);
    // The projection leaves the just-formed A,B device-resident in abctx (for the P,Q forming
    // and the next grow); it reads in_ctx (the predecessor block's resident A,B) instead of
    // re-uploading them. abctx is the caller's out_ctx (persists to the next grow) when given,
    // else a local (dies here).
    // The matvec may have handed the solve window's cre/des region to the Davidson
    // (COMPOP_CD_RELEASE): the projection's recipes read X's stored cre/des through that
    // region, so rebuild it here for X's side alone (half the solve hydration's volume). A live
    // region makes this a no-op; the policy is rank-uniform, so the collective stays aligned.
    if (run.comm.size > 1 && cd_device_mode(run.cfg, run.comm.size) && cd_distributed(run.sym, run.comm.size)
        && !compop_cd_stream_served()) {
        // A streamed region left the cre this grow reads in its need region. Otherwise:
        // the release may be rank-local (the plan arms it from per-rank VRAM state), and the
        // hydration is collective — the ranks agreed on it with the solve's plan, else they agree
        // now; then they rebuild together (a rank with a live region re-hydrates over it;
        // alloc_resident starts fresh either way).
        const SolvePlan* plan = run.mem.solve_plan();
        int need = compop_cd_region_empty() ? 1 : 0;
        if (plan)
            need = plan->rehydrate ? 1 : 0;
        else
            compop_allreduce_max(need);
        if (need) {
            CProfScope _rh("grow/cd-rehydrate");
            if (GpuBondCtx* cd = compop_cd_ctx_get())
                compop_hydrate_cd_device(run, &X, nullptr, *cd);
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
    const bool sh_dev = run.comm.size > 1;
    // The stash cap: the caller's, else the budget (ab_spill ⇒ the offload is active, which lifts the
    // budget's default: the stash gates the spill).
    std::size_t stash_cap = ab.stash_cap;
    if (stash_cap == kStashByBudget) {
        BondInputs bi;
        bi.ab_offload = ab_spill != nullptr;
        bi.total = mem_device_total();
        bi.dop_slot = gpu_bs_dop_slot_doubles();
        stash_cap = plan_stash_budget(bi, PlannerKnobs::of(run.cfg));
    }
    // The streamed A/B carry the grown block's identities.
    bool streamed = false;
    const AbSink sink = [&](AbOps&& ops) {
        for (auto& kv : ops) {
            const std::array<int, 5>& k = kv.first;
            kv.second.id.set(make_op_id(Y.id, recipe_fam(k[0]), kViewPlain, k[1], k[2], k[3], k[4]));
        }
        streamed = true;
        (*ab.sink)(std::move(ops));
    };
    {
        CProfScope _t("grow/gpu_proj");
        R = sysSide ? form_project_all_sys_gpu(run,
                                               X,
                                               p,
                                               ints,
                                               externals,
                                               C,
                                               &abctx,
                                               &ab_layout,
                                               in_ctx,
                                               stash_cap,
                                               sh_dev ? &shd : nullptr,
                                               ab.sink ? &sink : nullptr)
                    : form_project_all_env_gpu(run,
                                               X,
                                               p,
                                               ints,
                                               externals,
                                               C,
                                               &abctx,
                                               &ab_layout,
                                               in_ctx,
                                               stash_cap,
                                               sh_dev ? &shd : nullptr,
                                               ab.sink ? &sink : nullptr);
    }
    // X's host data is fully consumed by the projection (everything below reads R / Y / abctx);
    // let the caller free the old block now instead of holding it next to the fully-built Y.
    if (on_sources_done)
        on_sources_done();
    {
        CProfScope _t("grow/take");
        take_projected(run, Y, R, externals, &shd);
        if (streamed)
            Y.ab_stub = true;
        seal_ids(Y); // the spill's stubs and the stash registration carry the identities
    }
    // Renormalize the stored complementary compop P,Q. P,Q are linear in A,B,
    // so renormalizing them equals forming them from the already-renormalized A,B —
    // the W·Astack GEMM on the GPU. The A,B it reads are the device-resident copies
    // (register_ops_resident) → no GPU→host→GPU round-trip. Bit-identical to the direct
    // Eqs.-15-18 projection; P,Q stay stored compop.
    // Offload: stub the stash-covered A/B first (spill_ab is layout-gated), then register them
    // under their ids, which the stubs carry and every later consumer looks up.
    if (ab_spill) {
        CProfScope _t("grow/ab_spill");
        spill_ab(Y, *ab_spill, ab_layout);
    }
    {
        CProfScope _t("grow/finish");
        register_ops_resident(Y, ab_layout, abctx);
    }
    if (form_pq) {
        {
            CProfScope _t("grow/gpu_formP");
            Y.P = form_comp_P_gpu(run, Y, ints, externals, &abctx);
        }
        {
            CProfScope _t("grow/gpu_formQ");
            Y.Q = form_comp_Q_gpu(run, Y, ints, externals, &abctx);
        }
    }
    CProfScope _t("grow/finish");
    poison_foreign_ops(run, Y);
    distribute_stores(run, Y);
    seal_ids(Y);
    return Y;
}

} // namespace

RenormBlock grow_renorm_bs_gpu(const RunContext& run,
                               const RenormBlock& X,
                               int p,
                               const Integrals& ints,
                               const std::vector<int>& externals,
                               const BlockC& C,
                               const GpuBondCtx* in_ctx,
                               GpuBondCtx* out_ctx,
                               const std::function<void()>& on_sources_done,
                               bool form_pq,
                               AbOps* ab_spill,
                               const GrowAb& ab) {
    return grow_renorm_gpu(run,
                           X,
                           p,
                           ints,
                           externals,
                           C,
                           in_ctx,
                           out_ctx,
                           on_sources_done,
                           form_pq,
                           /*sysSide=*/true,
                           ab_spill,
                           ab);
}

RenormBlock grow_renorm_left_bs_gpu(const RunContext& run,
                                    const RenormBlock& X,
                                    int p,
                                    const Integrals& ints,
                                    const std::vector<int>& externals,
                                    const BlockC& C,
                                    const GpuBondCtx* in_ctx,
                                    GpuBondCtx* out_ctx,
                                    const std::function<void()>& on_sources_done,
                                    bool form_pq,
                                    AbOps* ab_spill,
                                    const GrowAb& ab) {
    return grow_renorm_gpu(run,
                           X,
                           p,
                           ints,
                           externals,
                           C,
                           in_ctx,
                           out_ctx,
                           on_sources_done,
                           form_pq,
                           /*sysSide=*/false,
                           ab_spill,
                           ab);
}

RenormBlock truncate_block(const SymmetryRules& rules, const RenormBlock& B, const DenseMatrix& C) {
    if (C.rows() == 0) { // lossless: the same block
        RenormBlock Y = B;
        seal_ids(Y);
        return Y;
    }
    RenormBlock Y;
    Y.id = issue_block_id(B.id.side, B.id.site);
    Y.e.orbs = B.e.orbs;
    Y.e.dim = C.cols();
    Y.qn = dominant_qn(C, B.qn); // kept-state QN: dominant component of each kept column
    Y.setbasis();                // sector ranges of the truncated basis (set before storing ops)
    // Project the block-sparse site ops via dense Cᵀ O C (densify B's ops on read), store block-sparse.
    Y.des.resize(B.e.nloc());
    Y.cre.resize(B.e.nloc());
    for (int i = 0; i < B.e.nloc(); ++i)
        for (int s = 0; s < 2; ++s) {
            Y.cre[i][s] = to_blocksparse(rules, trunc(B.cred(i, s), C), Y.secs, Y.secs, sym_cre(rules, s));
            // des = cre^T is a global invariant (every producer constructs it that way);
            // deriving it here too — instead of independently projecting desd — keeps the
            // invariant exact so the serializer can regenerate des on load.
            Y.des[i][s] = bs_transpose(Y.cre[i][s]);
        }
    for (const auto& kv : B.A.m)
        Y.A.set(rules, kv.first, trunc(B.A.at(kv.first), C));
    for (const auto& kv : B.B.m)
        Y.B.set(rules, kv.first, trunc(B.B.at(kv.first), C));
    for (const auto& kv : B.P.m)
        Y.P.set(rules, kv.first, trunc(B.P.at(kv.first), C));
    for (const auto& kv : B.Q.m)
        Y.Q.set(rules, kv.first, trunc(B.Q.at(kv.first), C));
    for (const auto& kv : B.S.m)
        Y.S.set(rules, kv.first, trunc(B.S.at(kv.first), C));
    Y.H = to_blocksparse(rules, trunc(B.Hd(), C), Y.secs, Y.secs, {OpSym{0, 0}});
    seal_ids(Y);
    return Y;
}

} // namespace compop
