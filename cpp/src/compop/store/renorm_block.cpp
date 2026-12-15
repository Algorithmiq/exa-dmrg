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
#include <set>
#include <span>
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
#include "compop/comm/commledger.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"     // the host reductions
#include "compop/comm/mpi_ops.hpp" // compop_allreduce_bsops — S/H partial completion
#include "compop/core/site.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/matvec/executor.hpp" // gpu_bs_dop_slot_doubles
#include "compop/matvec/row_forming.hpp"
#include "compop/memory/planner.hpp"
#include "compop/memory/query.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/store/residency.hpp"
#include "compop/store/serialize.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/lawcount.hpp"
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

// Completes the partial S and H of a host or dense grow: every rank formed the contributions it owns
// and the merge over the ranks gives every S and H, the same on every rank. S goes in groups of keys
// of about the forming budget (the merge packs a second copy of what it is handed), H with the last
// group. Collective; no-op at 1 rank.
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
        // comp-S annihilates one electron (of spin k[1])
        const OpSymSet sym = op_sym(rules, OpKind::S, k[1], 0);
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

// The index of op's block (bra, ket), -1 if op has none.
int block_at(const BlockSparseOp& op, int bra, int ket) {
    for (int x = 0; x < op.nblocks(); ++x)
        if (op.bra[static_cast<std::size_t>(x)] == bra && op.ket[static_cast<std::size_t>(x)] == ket)
            return x;
    return -1;
}

// The values of cre block x of orbital a and spin s, where this rank holds them: the owner's operator,
// or with the cre rows divided (cd_rows) the held block of its row sector; nullptr elsewhere.
const double* cre_values_here(const Distribution& dist, const RenormBlock& X, std::size_t a, int s, int x) {
    const BlockSparseOp& cre = X.cre[a][static_cast<std::size_t>(s)];
    if (X.cre_rows.empty())
        return owner_of(dist, cre) == dist.rank() ? cre.blk[static_cast<std::size_t>(x)].data().data() : nullptr;
    if (X.s_rows[static_cast<std::size_t>(cre.bra[static_cast<std::size_t>(x)])] != dist.rank())
        return nullptr;
    const BlockSparseOp& h = X.cre_rows[a][static_cast<std::size_t>(s)];
    const int y = block_at(h, cre.bra[static_cast<std::size_t>(x)], cre.ket[static_cast<std::size_t>(x)]);
    return h.blk[static_cast<std::size_t>(y)].data().data();
}

// Whether X holds its cre by rows: the sector rows of the growth by panels, or row tiles.
bool cre_by_rows(const RenormBlock& X) {
    return !X.cre_rows.empty() || !X.cre_tiles.empty();
}

// Who holds block x of the cre key (a, s) of X, by rows relative to the block's first row: its key's owner the whole
// block, with the cre rows divided the holder of its row sector, with row tiles the tiles that meet its row sector.
std::vector<RowPart> cre_parts(const Distribution& dist, const RenormBlock& X, std::size_t a, int s, int x) {
    const BlockSparseOp& cre = X.cre[a][static_cast<std::size_t>(s)];
    const int bra = cre.bra[static_cast<std::size_t>(x)];
    if (!X.cre_tiles.empty())
        return X.cre_tiles.at({X.e.orbs[a], s}).parts(X.secs[static_cast<std::size_t>(bra)]);
    const int h = X.cre_rows.empty() ? owner_of(dist, cre) : X.s_rows[static_cast<std::size_t>(bra)];
    return {RowPart{h, 0, cre.brows(x)}};
}

// The values of this rank's part of block x of the cre key (a, s) (cre_parts), nullptr where it holds none.
const double* cre_part_here(const Distribution& dist, const RenormBlock& X, std::size_t a, int s, int x) {
    if (X.cre_tiles.empty())
        return cre_values_here(dist, X, a, s, x);
    const BlockSparseOp& cre = X.cre[a][static_cast<std::size_t>(s)];
    const auto it = X.cre_held.find({X.e.orbs[a], s});
    if (it == X.cre_held.end())
        return nullptr;
    const HeldRows::Win* w =
        it->second.find(cre.bra[static_cast<std::size_t>(x)], cre.ket[static_cast<std::size_t>(x)]);
    return w ? w->m.data().data() : nullptr;
}

// Distributed store split: the S operators another rank owns, and the cre and des where cd_distributed
// holds, drop their values and keep a structural stub (keys, dims, diagonal); the owner keeps the full
// operator (with the cre held by rows no rank does). The recipe and region enumerations read only the
// structure, which stays the same on every rank. No-op unless the stores are distributed.
void distribute_stores(const RunContext& run, RenormBlock& Y) {
    const Distribution& dist = run.dist;
    if (!dist.distributed())
        return;
    auto foreign = [&](const BlockSparseOp& op) { return owner_of(dist, op) != dist.rank(); };
    const bool rows = cre_by_rows(Y);
    if (cd_distributed(run.sym, run.comm.size))
        for (std::size_t a = 0; a < Y.e.orbs.size(); ++a)
            for (int s = 0; s < 2; ++s) {
                if (a < Y.cre.size() && (rows || foreign(Y.cre[a][s])))
                    bs_to_stub(Y.cre[a][s], StubWhy::Foreign);
                if (a < Y.des.size() && (rows || foreign(Y.des[a][s])))
                    bs_to_stub(Y.des[a][s], StubWhy::Foreign);
            }
    if (Y.s_rows.empty()) // with the S rows divided every rank keeps its rows
        for (auto& kv : Y.S.m)
            if (foreign(kv.second) || !Y.s_tiles.empty()) // held by tiles: S is structure only
                bs_to_stub(kv.second, StubWhy::Foreign);
}

// Distribution audit (COMPOP_POISON_FOREIGN, more than 1 rank): overwrites with NaN the values of the
// operators whose (orbital, spin) this rank does not own (Distribution::s_key_owner), so that a read of
// a foreign value shows in the result. Mask 1: cre and des (with mask 4 cre only, with mask 8 des only),
// mask 2: S. The structure (keys, dims) is untouched.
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
    // In cd-device mode the foreign cre/des stay stubs, which hold no operator values, and without
    // cd_distributed every rank holds them all: the cre/des part is skipped.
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
    if ((cfg.poison_foreign & 2) && Y.s_rows.empty())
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
    // the wire).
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
    const bool rows = cre_by_rows(X); // every block from the holders of its rows
#pragma omp parallel for schedule(dynamic, 1)
    for (long ii = 0; ii < static_cast<long>(ne); ++ii) {
        const std::size_t i = static_cast<std::size_t>(ii);
        if (i / 2 >= X.cre.size())
            continue;
        if (!rows && dist.s_key_owner(X.e.orbs[i / 2], static_cast<int>(i & 1)) != dist.rank())
            continue;
        const BlockSparseOp& op = X.cre[i / 2][i & 1]; // owner's copy is full
        std::size_t o = off[i];
        for (int x = 0; x < op.nblocks(); ++x) {
            const std::size_t c = static_cast<std::size_t>(op.bcols(x)), n = static_cast<std::size_t>(op.brows(x)) * c;
            if (!rows) {
                if (const double* h = op.blk[x].data().data())
                    std::memcpy(region.data() + o, h, n * sizeof(double));
            }
            else if (const double* h = cre_part_here(dist, X, i / 2, static_cast<int>(i & 1), x))
                for (const RowPart& p : cre_parts(dist, X, i / 2, static_cast<int>(i & 1), x))
                    if (p.holder == dist.rank())
                        std::memcpy(region.data() + o + static_cast<std::size_t>(p.lo) * c,
                                    h,
                                    static_cast<std::size_t>(p.hi - p.lo) * c * sizeof(double));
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
        if (!rows && dist.s_key_owner(X.e.orbs[a], s2) == dist.rank())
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

bool cd_device_mode(const Config& cfg, int ranks) {
    const int d = cfg.cd_device;
    if (ranks <= 1)
        return false;
    return d < 0 ? true : d != 0; // auto = on, 0 = host windows
}

bool cd_distributed(const SymmetryRules& rules, int ranks) {
    return ranks > 1 && !rules.spin_adapted();
}

bool host_stores_distributed(const RunContext& run) {
    return !run.dev.gpu && run.dist.distributed() && !run.dist.cells_run();
}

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
    int owner = -1;   // the rank of its key (with the cre rows divided: the holder of its row sector)
    int key = -1;     // its operator: the index of (block, orbital, spin) in the walk
    int blk = -1;     // its block (0 or 1) and its bra and ket sectors there
    int bra = -1, ket = -1;
    int part0 = 0, parts = 0; // a cre slot's parts in CdLayout::parts
};
// The rows of a cre slot one rank holds: the doubles [at, at + n) of the slot (whole rows), and on that rank their
// values.
struct CdPart {
    int holder = -1;
    std::size_t at = 0, n = 0;
    const double* host = nullptr;
};
struct CdFill {
    const double* host;
    std::size_t off, n;
};
struct CdLayout {
    std::vector<CdSlot> reg;
    std::vector<CdPart> parts; // per cre slot in order, its parts in row order: they cover it once
    std::vector<CdFill> fills; // this rank's parts of the cre slots
    std::size_t cre_tot = 0;   // the region holds cre only
    int keys = 0;              // the cre operators
    // per block the rows of its sectors
    std::array<std::vector<int>, 2> sec_rows;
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
    for (int b = 0; b < 2; ++b)
        if (bl[b])
            for (const SecRange& sr : bl[b]->secs)
                lay.sec_rows[static_cast<std::size_t>(b)].push_back(sr.len);
    auto walk = [&](bool des_pass) {
        int key = 0;
        for (int b = 0; b < 2; ++b) {
            const RenormBlock* Xp = bl[b];
            if (!Xp || Xp->dim() == 0)
                continue;
            const RenormBlock& X = *Xp;
            for (std::size_t a = 0; a < X.cre.size() && a < X.e.orbs.size(); ++a)
                for (int sp = 0; sp < 2; ++sp, ++key) {
                    const BlockSparseOp& cre = X.cre[a][sp];
                    const int key_owner = owner_of(dist, cre);
                    const BlockSparseOp* des = a < X.des.size() ? &X.des[a][sp] : nullptr;
                    for (int x = 0; x < cre.nblocks(); ++x) {
                        const std::size_t n = static_cast<std::size_t>(cre.brows(x)) * cre.bcols(x);
                        if (!n)
                            continue;
                        // with the cre rows divided a slot's owner is the holder of its row sector
                        const int owner =
                            X.cre_rows.empty() ? key_owner : X.s_rows[static_cast<std::size_t>(cre.bra[x])];
                        if (!des_pass) {
                            CdSlot sl{tot, n, false, operand_id(cre, x), false, owner, key, b, cre.bra[x], cre.ket[x]};
                            sl.part0 = static_cast<int>(lay.parts.size());
                            const std::size_t cols = static_cast<std::size_t>(cre.bcols(x));
                            const double* here = cre_part_here(dist, X, a, sp, x);
                            for (const RowPart& p : cre_parts(dist, X, a, sp, x)) {
                                const bool mine = p.holder == dist.rank();
                                const CdPart part{p.holder,
                                                  static_cast<std::size_t>(p.lo) * cols,
                                                  static_cast<std::size_t>(p.hi - p.lo) * cols,
                                                  mine ? here : nullptr};
                                lay.parts.push_back(part);
                                if (mine)
                                    fills.push_back({part.host, tot + part.at, part.n});
                            }
                            sl.parts = static_cast<int>(lay.parts.size()) - sl.part0;
                            reg.push_back(sl);
                            tot += n;
                        }
                        else if (des && x < des->nblocks())
                            reg.push_back(
                                {0, n, true, operand_id(*des, x), false, owner, key, b, cre.bra[x], cre.ket[x]});
                    }
                }
        }
        lay.keys = key;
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
    // the whole region reaches every rank (an all-reduce: about twice the region in)
    if (run.comm.size > 1)
        law_add("cd/in", "B", 2.0 * (run.comm.size - 1.0) / run.comm.size * static_cast<double>(tot) * 8.0);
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
    std::size_t extra = 0;                                             // compop_cd_stream_set_extra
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
        // dotext_cells under the matvec by cells: the stream, whose windows bring each column only the
        // rows and columns of its cells of the forming sources (the whole region goes to every rank)
        const bool cells_windows = run.cfg.dotext_cells != 0 && run.cfg.dist2d == 2 && run.dist.grid().cols > 1;
        if (mode == 1 || big || cells_windows) {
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
    std::size_t slice =
        std::min(cds().lay.cre_tot, static_cast<std::size_t>(std::max(1L, compop_cfg().cd_stream_slice)));
    // the gather holds a slice in equal chunks over the ranks plus this rank's chunk to send
    const std::size_t np = static_cast<std::size_t>(std::max(1, compop_mpi().size));
    if (compop_cfg().cd_gather != 0 && np > 1)
        slice = (slice / np + 1) * (np + 1);
    return (slice + need) * sizeof(double) + cds().extra;
}
void compop_cd_stream_set_extra(std::size_t bytes) {
    cds().extra = bytes;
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

bool compop_cd_stream_slot_sectors(const OperandHandle& h, int* blk, int* bra, int* ket) {
    if (!cds().active)
        return false;
    const long k = cds_slot(h);
    if (k < 0)
        return false;
    const CdSlot& sl = cds().lay.reg[static_cast<std::size_t>(k)];
    *blk = sl.blk;
    *bra = sl.bra;
    *ket = sl.ket;
    return true;
}

std::vector<int> compop_cd_stream_sec_rows(int blk) {
    if (!cds().active || blk < 0 || blk > 1)
        return {};
    return cds().lay.sec_rows[static_cast<std::size_t>(blk)];
}

const double* CdSlice::find(std::size_t off) const {
    const auto it =
        std::lower_bound(slots.begin(),
                         slots.end(),
                         off,
                         [](const std::pair<std::size_t, const double*>& a, std::size_t o) { return a.first < o; });
    return it != slots.end() && it->first == off ? it->second : nullptr;
}

namespace {
// Cuts of a run of slots of the given lengths into slices of at most `budget` doubles at slot ends
// (a longer slot is a slice of its own): the slot indices where the slices start, and the count.
std::vector<std::size_t> slice_cuts(const std::vector<std::size_t>& len, std::size_t budget) {
    std::vector<std::size_t> cuts{0};
    std::size_t acc = 0;
    for (std::size_t i = 0; i < len.size(); ++i) {
        if (acc + len[i] > budget && i > cuts.back()) {
            cuts.push_back(i);
            acc = 0;
        }
        acc += len[i];
    }
    cuts.push_back(len.size());
    return cuts;
}

// The streamed region's slices as the all-reduce of the whole cre prefix: every slice [lo, hi) of the
// prefix, the owners' slots uploaded into zeros and summed over the ranks.
void cd_stream_reduce(const CdLayout& lay,
                      std::size_t budget,
                      const std::function<void(const CdSlice&)>& keep,
                      const std::function<void(const CdSlice&)>& visit) {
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
        const double np = static_cast<double>(std::max(1, compop_mpi().size));
        cprof_add("cd/in-GB", 2.0 * (np - 1.0) / np * static_cast<double>(hi - lo) * 8e-9);
        law_add("cd/in", "B", 2.0 * (np - 1.0) / np * static_cast<double>(hi - lo) * 8.0);
        CdSlice sl;
        for (const CdSlot& r : lay.reg)
            if (!r.is_des && r.off >= lo && r.off < hi)
                sl.slots.push_back({r.off, dev + (r.off - lo)});
        keep(sl);
        visit(sl);
    }
}

// The streamed region's slices as the cre operators each rank reads. The ranks first share which
// operators they read and how: whole (a term operand, the grow's need region) or as a forming source.
// An operator that more than a quarter of the ranks read besides its owner is wide: the wide slots are
// laid end to end, and per slice the owners scatter their slots in equal chunks over the ranks (host
// MPI, from the host stores) and an all-gather assembles the slice on every rank. Under the matvec by
// cells with cd_windows a forming source of the complementary block is read only in the rows and the
// columns of its column's cells (a formed block holds the rows of its cells; a source read transposed
// gives them from its columns), so a wide slot of that block goes to each column as these windows,
// scattered over the column's ranks and all-gathered in the column, into a zeroed slice. The others,
// and every slot a rank reads whole that the slices do not hold whole, go from their owners to their
// readers (host MPI, by rounds of at most `budget` doubles), and every rank uploads what it reads.
// The wire volume per rank is the wide slots once (their windows: about 2/P_c of them) plus its
// narrow ones, where the all-reduce of the whole prefix moves both blocks' cre twice.
void cd_stream_gather(const CdLayout& lay,
                      std::size_t budget,
                      const std::vector<char>& read_kind,
                      const std::function<void(const CdSlice&)>& keep,
                      const std::function<void(const CdSlice&)>& visit) {
    const Comm& comm = compop_mpi();
    const int np = comm.size, me = comm.rank;
    const std::size_t nkeys = static_cast<std::size_t>(lay.keys), stride = std::max<std::size_t>(nkeys, 1);
    // Who reads which operator and how: 0 not, 1 as a forming source, 2 whole.
    std::vector<double> mine(stride, 0.0), all(stride * static_cast<std::size_t>(np), 0.0);
    for (std::size_t k = 0; k < nkeys; ++k)
        mine[k] = static_cast<double>(read_kind[k]);
    {
        CommLabel _l("cd/need");
        compop_allgather_doubles(mine.data(), all.data(), stride, comm);
    }
    const auto kind = [&](int r, int key) {
        return static_cast<int>(all[static_cast<std::size_t>(r) * stride + static_cast<std::size_t>(key)]);
    };
    // A key's owner: the owner of all its slots, -1 when they have several (the cre rows divided). Under row tiles it
    // is the key's owner, so which operators are wide does not depend on the tiles.
    std::vector<int> key_owner(nkeys, -2), key_blk(nkeys, -1);
    std::vector<std::vector<int>> readers(nkeys); // the ranks besides the owner that read a key
    std::vector<const CdSlot*> cre;
    for (const CdSlot& r : lay.reg)
        if (!r.is_des) {
            cre.push_back(&r);
            int& ko = key_owner[static_cast<std::size_t>(r.key)];
            ko = ko == -2 || ko == r.owner ? r.owner : -1;
            key_blk[static_cast<std::size_t>(r.key)] = r.blk;
        }
    for (std::size_t k = 0; k < nkeys; ++k)
        for (int r = 0; r < np; ++r)
            if (r != key_owner[k] && kind(r, static_cast<int>(k)) != 0)
                readers[k].push_back(r);
    const auto wide = [&](int key) { return static_cast<int>(readers[static_cast<std::size_t>(key)].size()) * 4 > np; };
    // The windows: the block whose operators some rank reads as forming sources, when it is one block
    // and the bond's matvec runs by cells.
    const RunContext* run = current_run();
    int win_blk = -1;
    if (run && run->dist.cells() && run->dist.grid().cols > 1 && compop_cfg().cd_windows != 0) {
        std::array<bool, 2> formed{false, false};
        for (std::size_t k = 0; k < nkeys; ++k)
            for (int r = 0; r < np && key_blk[k] >= 0; ++r)
                if (kind(r, static_cast<int>(k)) == 1)
                    formed[static_cast<std::size_t>(key_blk[k])] = true;
        if (formed[0] != formed[1])
            win_blk = formed[0] ? 0 : 1;
    }
    const auto windowed = [&](const CdSlot& r) { return r.blk == win_blk && wide(r.key); };
    const auto parts_of = [&](const CdSlot& r) {
        return std::span<const CdPart>(lay.parts.data() + r.part0, static_cast<std::size_t>(r.parts));
    };
    const auto holds = [&](const CdSlot& r) {
        for (const CdPart& p : parts_of(r))
            if (p.holder == me)
                return true;
        return false;
    };

    // The cells' rows of the windowed block per column and sector: [lo, hi).
    const Grid grid = run ? run->dist.grid() : Grid{np, 1};
    std::vector<std::vector<std::array<int, 2>>> cut;
    if (win_blk >= 0) {
        const std::vector<int>& rows = lay.sec_rows[static_cast<std::size_t>(win_blk)];
        // under the fine forming a column's part of its panel (Distribution::fine_cut), else its panel or its cells
        const CellCut cc = fine_forming(compop_cfg(), run->dist) ? run->dist.fine_cut(rows) : run->dist.cell_cut(rows);
        cut.assign(static_cast<std::size_t>(grid.cols), std::vector<std::array<int, 2>>(rows.size(), {0, 0}));
        for (int c = 0; c < grid.cols; ++c)
            for (const RowRange& rr : cc[static_cast<std::size_t>(c)])
                cut[static_cast<std::size_t>(c)][static_cast<std::size_t>(rr.sector)] = {rr.lo, rr.hi};
    }
    const int my_col = grid.col_of(me), my_row = grid.row_of(me);
    // A windowed slot's windows for column c: its rows of the cells (whole rows) and its columns of the
    // cells (whole columns), as {first row, rows, first column, columns} of the block.
    struct Win {
        long r0, nr, c0, nc;
        long size(long rows, long cols) const { return nr * cols + rows * nc; }
    };
    const auto win = [&](const CdSlot& r, int c) {
        const std::array<int, 2> a = cut[static_cast<std::size_t>(c)][static_cast<std::size_t>(r.bra)];
        const std::array<int, 2> b = cut[static_cast<std::size_t>(c)][static_cast<std::size_t>(r.ket)];
        return Win{a[0], a[1] - a[0], b[0], b[1] - b[0]};
    };
    const auto dims = [&](const CdSlot& r) {
        const std::vector<int>& rows = lay.sec_rows[static_cast<std::size_t>(r.blk)];
        return std::array<long, 2>{rows[static_cast<std::size_t>(r.bra)], rows[static_cast<std::size_t>(r.ket)]};
    };
    // A slot's part of lane g by its holders: segments [s, e) of the slot's place in the lane layout, in order,
    // each from one part. Whole: one per part. Windowed: per part its rows of the window's rows, then per part its
    // rows of the window's columns. A segment's values on its holder: `from` doubles into the part's values,
    // contiguous, or (`cols`) the window's columns of the part's rows.
    struct Seg {
        int holder;
        std::size_t s, e, from;
        const CdPart* part;
        bool cols;
    };
    const auto segs_of = [&](const CdSlot& r, int g) {
        std::vector<Seg> v;
        const bool wd = win_blk >= 0 && windowed(r);
        for (const CdPart& p : parts_of(r)) {
            if (!wd) {
                v.push_back({p.holder, p.at, p.at + p.n, 0, &p, false});
                continue;
            }
            const std::array<long, 2> d = dims(r);
            const Win wi = win(r, g);
            const long t0 = static_cast<long>(p.at) / d[1], t1 = static_cast<long>(p.at + p.n) / d[1];
            const long lo = std::max(wi.r0, t0), hi = std::min(wi.r0 + wi.nr, t1);
            if (hi > lo)
                v.push_back({p.holder,
                             static_cast<std::size_t>((lo - wi.r0) * d[1]),
                             static_cast<std::size_t>((hi - wi.r0) * d[1]),
                             static_cast<std::size_t>((lo - t0) * d[1]),
                             &p,
                             false});
        }
        if (wd) {
            const std::array<long, 2> d = dims(r);
            const Win wi = win(r, g);
            for (const CdPart& p : parts_of(r)) {
                const long t0 = static_cast<long>(p.at) / d[1], t1 = static_cast<long>(p.at + p.n) / d[1];
                if (wi.nc && t1 > t0)
                    v.push_back({p.holder,
                                 static_cast<std::size_t>(wi.nr * d[1] + t0 * wi.nc),
                                 static_cast<std::size_t>(wi.nr * d[1] + t1 * wi.nc),
                                 0,
                                 &p,
                                 true});
            }
        }
        return v;
    };
    // A segment's values on its holder: the part's values, or its rows of the window's columns packed into `buf`.
    const auto seg_values = [&](const CdSlot& r, int g, const Seg& sg, std::vector<double>& buf) -> const double* {
        if (!sg.cols)
            return sg.part->host + sg.from;
        const std::array<long, 2> d = dims(r);
        const Win wi = win(r, g);
        const long rows = static_cast<long>(sg.part->n) / d[1];
        buf.resize(static_cast<std::size_t>(rows * wi.nc));
        for (long i = 0; i < rows; ++i)
            std::memcpy(buf.data() + i * wi.nc,
                        sg.part->host + i * d[1] + wi.c0,
                        static_cast<std::size_t>(wi.nc) * sizeof(double));
        return buf.data();
    };

    // Wide: the slots end to end, slices cut at slot ends (a third of the budget with windows: the
    // column's layout and its chunk lie beside the slice, and the three stay within the budget).
    std::vector<const CdSlot*> w;
    std::vector<std::size_t> wlen;
    for (const CdSlot* r : cre)
        if (wide(r->key)) {
            w.push_back(r);
            wlen.push_back(r->n);
        }
    const std::vector<std::size_t> wcut =
        slice_cuts(wlen, win_blk >= 0 ? std::max<std::size_t>(budget / 3, 1) : budget);
    for (std::size_t c = 0; c + 1 < wcut.size(); ++c) {
        const std::size_t a = wcut[c], b = wcut[c + 1];
        std::vector<std::size_t> pos(b - a + 1, 0); // slice positions of the slots
        for (std::size_t i = a; i < b; ++i)
            pos[i - a + 1] = pos[i - a] + w[i]->n;
        const std::size_t len = pos.back();
        if (!len)
            continue;
        // The layout to scatter and gather: the whole slots, or per column its windows of the windowed
        // slots and the others whole; `wp[col][i - a]` a slot's start in it, `glen[col]` its length.
        const int lanes = win_blk >= 0 ? grid.cols : 1;
        std::vector<std::vector<std::size_t>> wp(static_cast<std::size_t>(lanes),
                                                 std::vector<std::size_t>(b - a + 1, 0));
        for (int g = 0; g < lanes; ++g)
            for (std::size_t i = a; i < b; ++i) {
                const std::array<long, 2> d = dims(*w[i]);
                const std::size_t n = win_blk >= 0 && windowed(*w[i])
                                          ? static_cast<std::size_t>(win(*w[i], g).size(d[0], d[1]))
                                          : w[i]->n;
                wp[static_cast<std::size_t>(g)][i - a + 1] = wp[static_cast<std::size_t>(g)][i - a] + n;
            }
        // the ranks of a lane (all ranks, or a column ranked by row) and a lane's chunks over them
        const int lane_np = win_blk >= 0 ? grid.rows : np;
        const auto lane_rank = [&](int g, int q) { return win_blk >= 0 ? grid.at(q, g) : q; };
        const int my_lane = win_blk >= 0 ? my_col : 0, my_q = win_blk >= 0 ? my_row : me;
        {
            // what this rank's lane carries: the windows of the forming sources, and the slots that go whole
            const std::vector<std::size_t>& lp = wp[static_cast<std::size_t>(my_lane)];
            std::size_t in_win = 0;
            for (std::size_t i = a; i < b; ++i)
                if (win_blk >= 0 && windowed(*w[i]))
                    in_win += lp[i - a + 1] - lp[i - a];
            law_add("cd/lane/windows", "B", static_cast<double>(in_win) * 8.0);
            law_add("cd/lane/whole", "B", static_cast<double>(lp.back() - in_win) * 8.0);
        }
        std::vector<std::size_t> chunk(static_cast<std::size_t>(lanes));
        for (int g = 0; g < lanes; ++g)
            chunk[static_cast<std::size_t>(g)] =
                std::max<std::size_t>(1, (wp[static_cast<std::size_t>(g)].back() + lane_np - 1) / lane_np);
        // Scatter: every piece of a slot's part of a lane inside the chunk of the lane's rank q, from the holders of
        // its segments to q.
        std::vector<std::size_t> so(np, 0), sn(np, 0), ro(np, 0), rn(np, 0);
        const auto each_piece = [&](std::size_t i, int g, auto&& f) {
            const std::size_t p0 = wp[static_cast<std::size_t>(g)][i - a],
                              p1 = wp[static_cast<std::size_t>(g)][i - a + 1];
            const std::size_t ch = chunk[static_cast<std::size_t>(g)];
            for (std::size_t q = p0 / ch; q * ch < p1 && q < static_cast<std::size_t>(lane_np); ++q) {
                const std::size_t lo = std::max(p0, q * ch), hi = std::min(p1, (q + 1) * ch);
                f(static_cast<int>(q), lo, hi, p0);
            }
        };
        // the overlap of a piece [lo, hi) of the lane with a segment of the slot that starts at p0 in it
        const auto overlap = [](std::size_t lo, std::size_t hi, std::size_t p0, const Seg& sg) {
            return std::array<std::size_t, 2>{std::max(lo, p0 + sg.s), std::min(hi, p0 + sg.e)};
        };
        for (std::size_t i = a; i < b; ++i)
            for (int g = 0; g < lanes; ++g) {
                const std::vector<Seg> sgs = segs_of(*w[i], g);
                each_piece(i, g, [&](int q, std::size_t lo, std::size_t hi, std::size_t p0) {
                    const int dst = lane_rank(g, q);
                    for (const Seg& sg : sgs) {
                        const std::array<std::size_t, 2> o = overlap(lo, hi, p0, sg);
                        if (o[1] <= o[0])
                            continue;
                        if (sg.holder == me && dst != me)
                            sn[static_cast<std::size_t>(dst)] += o[1] - o[0];
                        if (dst == me && sg.holder != me)
                            rn[static_cast<std::size_t>(sg.holder)] += o[1] - o[0];
                    }
                });
            }
        for (int q = 1; q < np; ++q) {
            so[q] = so[q - 1] + sn[q - 1];
            ro[q] = ro[q - 1] + rn[q - 1];
        }
        std::vector<double> sbuf(std::max<std::size_t>(so[np - 1] + sn[np - 1], 1));
        std::vector<double> rbuf(std::max<std::size_t>(ro[np - 1] + rn[np - 1], 1));
        const std::size_t my_chunk = chunk[static_cast<std::size_t>(my_lane)];
        std::vector<double> part(my_chunk, 0.0); // this rank's chunk of its lane
        std::vector<std::size_t> sat = so;
        std::vector<double> packed;
        for (std::size_t i = a; i < b; ++i) {
            if (!holds(*w[i]))
                continue;
            for (int g = 0; g < lanes; ++g) {
                const std::vector<Seg> sgs = segs_of(*w[i], g);
                for (const Seg& sg : sgs) {
                    if (sg.holder != me)
                        continue;
                    const double* src = seg_values(*w[i], g, sg, packed);
                    each_piece(i, g, [&](int q, std::size_t lo, std::size_t hi, std::size_t p0) {
                        const std::array<std::size_t, 2> o = overlap(lo, hi, p0, sg);
                        if (o[1] <= o[0])
                            return;
                        const int dst = lane_rank(g, q);
                        const double* from = src + (o[0] - p0 - sg.s);
                        if (dst == me)
                            std::memcpy(
                                part.data() + (o[0] - static_cast<std::size_t>(q) * chunk[static_cast<std::size_t>(g)]),
                                from,
                                (o[1] - o[0]) * sizeof(double));
                        else {
                            std::memcpy(sbuf.data() + sat[static_cast<std::size_t>(dst)],
                                        from,
                                        (o[1] - o[0]) * sizeof(double));
                            sat[static_cast<std::size_t>(dst)] += o[1] - o[0];
                        }
                    });
                }
            }
        }
        {
            CommLabel _l("cd/scatter");
            compop_alltoallv_doubles_large(sbuf.data(), so, sn, rbuf.data(), ro, rn, comm);
        }
        cprof_add("cd/in-GB", static_cast<double>(ro[np - 1] + rn[np - 1]) * 8e-9);
        law_add("cd/in", "B", static_cast<double>(ro[np - 1] + rn[np - 1]) * 8.0);
        std::vector<std::size_t> rat = ro;
        for (std::size_t i = a; i < b; ++i) {
            const std::vector<Seg> sgs = segs_of(*w[i], my_lane);
            for (const Seg& sg : sgs) {
                if (sg.holder == me)
                    continue;
                const std::size_t h = static_cast<std::size_t>(sg.holder);
                each_piece(i, my_lane, [&](int q, std::size_t lo, std::size_t hi, std::size_t p0) {
                    const std::array<std::size_t, 2> o = overlap(lo, hi, p0, sg);
                    if (q != my_q || o[1] <= o[0])
                        return;
                    std::memcpy(part.data() + (o[0] - static_cast<std::size_t>(q) * my_chunk),
                                rbuf.data() + rat[h],
                                (o[1] - o[0]) * sizeof(double));
                    rat[h] += o[1] - o[0];
                });
            }
        }
        CdSlice sl;
        if (win_blk < 0) { // every rank the whole slice
            double* dev = gpu_region_scratch_slot((static_cast<std::size_t>(np) + 1) * my_chunk, 0);
            double* send = dev + static_cast<std::size_t>(np) * my_chunk;
            gpu_region_upload(send, part.data(), my_chunk);
            gpu_allgather_region(send, dev, my_chunk, comm);
            cprof_add("cd/in-GB", static_cast<double>(np - 1) * static_cast<double>(my_chunk) * 8e-9);
            law_add("cd/in", "B", static_cast<double>(np - 1) * static_cast<double>(my_chunk) * 8.0);
            for (std::size_t i = a; i < b; ++i)
                sl.slots.push_back({w[i]->off, dev + pos[i - a]});
        }
        else { // the column's layout gathered in the column, the windows placed into the zeroed slice
            const std::size_t ln = static_cast<std::size_t>(lane_np);
            double* dev = gpu_region_scratch_slot(len + (ln + 1) * my_chunk, 0);
            double* lane = dev + len;
            double* send = lane + ln * my_chunk;
            gpu_region_upload(send, part.data(), my_chunk);
            run->dist.axis_allgather_device(Distribution::Axis::Col, send, lane, my_chunk);
            cprof_add("cd/in-GB", static_cast<double>(ln - 1) * static_cast<double>(my_chunk) * 8e-9);
            law_add("cd/in", "B", static_cast<double>(ln - 1) * static_cast<double>(my_chunk) * 8.0);
            std::vector<std::array<long, 3>> segs;
            const std::vector<std::size_t>& lp = wp[static_cast<std::size_t>(my_lane)];
            for (std::size_t i = a; i < b; ++i) {
                const long at = static_cast<long>(pos[i - a]), from = static_cast<long>(lp[i - a]);
                if (!windowed(*w[i])) {
                    segs.push_back({at, from, static_cast<long>(w[i]->n)});
                    continue;
                }
                const std::array<long, 2> d = dims(*w[i]);
                const Win wi = win(*w[i], my_lane);
                if (wi.nr)
                    segs.push_back({at + wi.r0 * d[1], from, wi.nr * d[1]});
                if (wi.nc)
                    for (long r = 0; r < d[0]; ++r)
                        segs.push_back({at + r * d[1] + wi.c0, from + wi.nr * d[1] + r * wi.nc, wi.nc});
            }
            gpu_region_copy_batched(dev, lane, segs);
            // a rank that reads a windowed slot whole takes it whole from its owner below
            for (std::size_t i = a; i < b; ++i)
                if (!windowed(*w[i]) || kind(me, w[i]->key) != 2)
                    sl.slots.push_back({w[i]->off, dev + pos[i - a]});
        }
        keep(sl);
        visit(sl);
    }

    // Narrow: rounds over the slots that go whole from their holders: those of the narrow operators
    // that some rank reads, and the windowed ones that a rank reads whole. targets: the ranks that
    // take a slot this way, its owner included when it reads it; each part goes from its holder.
    const auto targets = [&](const CdSlot& r) {
        std::vector<int> t;
        if (!wide(r.key)) {
            if (kind(r.owner, r.key) != 0)
                t.push_back(r.owner);
            for (int q : readers[static_cast<std::size_t>(r.key)])
                if (q != r.owner)
                    t.push_back(q);
        }
        else if (windowed(r))
            for (int q = 0; q < np; ++q)
                if (kind(q, r.key) == 2)
                    t.push_back(q);
        return t;
    };
    std::vector<const CdSlot*> nw;
    std::vector<std::vector<int>> nt;
    std::vector<std::size_t> nlen;
    for (const CdSlot* r : cre) {
        std::vector<int> t = targets(*r);
        if (t.empty())
            continue;
        nw.push_back(r);
        nt.push_back(std::move(t));
        nlen.push_back(r->n);
    }
    const std::vector<std::size_t> ncut = slice_cuts(nlen, budget);
    for (std::size_t c = 0; c + 1 < ncut.size(); ++c) {
        const std::size_t a = ncut[c], b = ncut[c + 1];
        std::vector<std::size_t> so(np, 0), sn(np, 0), ro(np, 0), rn(np, 0);
        std::size_t local = 0; // the doubles this rank takes in the round
        const auto takes = [&](std::size_t i) { return std::find(nt[i].begin(), nt[i].end(), me) != nt[i].end(); };
        for (std::size_t i = a; i < b; ++i) {
            const CdSlot& r = *nw[i];
            if (takes(i))
                local += r.n;
            for (const CdPart& p : parts_of(r)) {
                if (p.holder == me) {
                    for (int q : nt[i])
                        if (q != me)
                            sn[q] += p.n;
                }
                else if (takes(i))
                    rn[static_cast<std::size_t>(p.holder)] += p.n;
            }
        }
        for (int q = 1; q < np; ++q) {
            so[q] = so[q - 1] + sn[q - 1];
            ro[q] = ro[q - 1] + rn[q - 1];
        }
        std::vector<double> sbuf(std::max<std::size_t>(so[np - 1] + sn[np - 1], 1));
        std::vector<double> rbuf(std::max<std::size_t>(ro[np - 1] + rn[np - 1], 1));
        std::vector<std::size_t> sat = so;
        for (std::size_t i = a; i < b; ++i)
            for (const CdPart& p : parts_of(*nw[i])) {
                if (p.holder != me)
                    continue;
                for (int q : nt[i])
                    if (q != me) {
                        std::memcpy(sbuf.data() + sat[q], p.host, p.n * sizeof(double));
                        sat[q] += p.n;
                    }
            }
        {
            CommLabel _l("cd/narrow");
            compop_alltoallv_doubles_large(sbuf.data(), so, sn, rbuf.data(), ro, rn, comm);
        }
        cprof_add("cd/in-GB", static_cast<double>(ro[np - 1] + rn[np - 1]) * 8e-9);
        law_add("cd/in", "B", static_cast<double>(ro[np - 1] + rn[np - 1]) * 8.0);
        if (!local)
            continue;
        // every slot this rank takes straight from its host source: the store, or what arrived
        double* dev = gpu_region_scratch_slot(local, 0);
        std::vector<std::size_t> rat = ro;
        CdSlice sl;
        std::size_t fill = 0;
        for (std::size_t i = a; i < b; ++i) {
            const CdSlot& r = *nw[i];
            if (!takes(i))
                continue;
            for (const CdPart& p : parts_of(r)) {
                const double* h = nullptr;
                if (p.holder == me)
                    h = p.host;
                else {
                    h = rbuf.data() + rat[static_cast<std::size_t>(p.holder)];
                    rat[static_cast<std::size_t>(p.holder)] += p.n;
                }
                gpu_region_h2d(dev, fill + p.at, h, p.n);
            }
            sl.slots.push_back({r.off, dev + fill});
            fill += r.n;
        }
        keep(sl);
        visit(sl);
    }
}
} // namespace

void compop_cd_stream_run(std::size_t budget,
                          const std::vector<std::size_t>& reads,
                          const std::vector<std::size_t>& form_reads,
                          const std::function<void(const CdSlice&)>& visit) {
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
    // A slice's slots of the need region land there.
    const auto keep = [&](const CdSlice& sl) {
        if (!cd || !need_tot)
            return;
        for (const auto& [off, dev] : sl.slots) {
            const auto it = need_off.find(off);
            if (it != need_off.end())
                gpu_region_copy(cd->resident_base(),
                                dev,
                                {{static_cast<long>(it->second[0]), 0, static_cast<long>(it->second[1])}});
        }
    };
    if (compop_cfg().cd_gather != 0 && compop_mpi().size > 1) {
        // The operators read here: the caller's slots and the need region's.
        std::vector<std::size_t> cre_off;
        std::vector<int> cre_key;
        for (const CdSlot& r : lay.reg)
            if (!r.is_des) {
                cre_off.push_back(r.off);
                cre_key.push_back(r.key);
            }
        // per operator: 1 read as a forming source, 2 read whole
        std::vector<char> read_kind(static_cast<std::size_t>(std::max(lay.keys, 0)), 0);
        const auto mark = [&](std::size_t off, char how) {
            const auto it = std::lower_bound(cre_off.begin(), cre_off.end(), off);
            if (it == cre_off.end() || *it != off)
                return;
            char& k = read_kind[static_cast<std::size_t>(cre_key[static_cast<std::size_t>(it - cre_off.begin())])];
            k = std::max(k, how);
        };
        for (std::size_t off : form_reads)
            mark(off, 1);
        for (std::size_t off : reads)
            mark(off, 2);
        for (const auto& kv : need_off)
            mark(kv.first, 2);
        cd_stream_gather(lay, budget, read_kind, keep, visit);
    }
    else
        cd_stream_reduce(lay, budget, keep, visit);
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

void compop_cd_rows_own(const RunContext& run, RenormBlock& X, const char* label) {
    if (!cre_by_rows(X) || run.comm.size <= 1)
        return;
    CProfScope _o(label);
    const Distribution& dist = run.dist;
    const int me = run.comm.rank;
    const std::size_t up = static_cast<std::size_t>(run.comm.size);
    // per operator and block in the order of cre, this rank's part of it to the key's owner
    std::vector<std::vector<double>> send(up);
    for (std::size_t a = 0; a < X.cre.size() && a < X.e.orbs.size(); ++a)
        for (int s = 0; s < 2; ++s) {
            const BlockSparseOp& cre = X.cre[a][static_cast<std::size_t>(s)];
            const int ow = owner_of(dist, cre);
            if (ow == me)
                continue;
            for (int x = 0; x < cre.nblocks(); ++x)
                if (const double* h = cre_part_here(dist, X, a, s, x))
                    for (const RowPart& p : cre_parts(dist, X, a, s, x))
                        if (p.holder == me)
                            send[static_cast<std::size_t>(ow)].insert(
                                send[static_cast<std::size_t>(ow)].end(),
                                h,
                                h + static_cast<std::size_t>(p.hi - p.lo) * cre.bcols(x));
        }
    std::vector<std::vector<double>> got;
    {
        CommLabel _l(label);
        got = exchange_doubles(send, run.comm);
    }
    double in = 0.0;
    std::vector<std::size_t> at(up, 0);
    for (std::size_t a = 0; a < X.cre.size() && a < X.e.orbs.size(); ++a)
        for (int s = 0; s < 2; ++s) {
            BlockSparseOp& cre = X.cre[a][static_cast<std::size_t>(s)];
            if (owner_of(dist, cre) != me)
                continue;
            for (int x = 0; x < cre.nblocks(); ++x) {
                const int r = cre.brows(x), c = cre.bcols(x);
                DenseMatrix m(r, c, 0.0);
                const double* here = cre_part_here(dist, X, a, s, x);
                for (const RowPart& p : cre_parts(dist, X, a, s, x)) {
                    const std::size_t n = static_cast<std::size_t>(p.hi - p.lo) * static_cast<std::size_t>(c);
                    const std::size_t q = static_cast<std::size_t>(p.holder);
                    const double* h = p.holder == me ? here : got[q].data() + at[q];
                    if (p.holder != me) {
                        at[q] += n;
                        in += static_cast<double>(n) * sizeof(double);
                    }
                    if (n)
                        std::copy(h, h + n, m.data().begin() + static_cast<std::ptrdiff_t>(p.lo) * c);
                }
                cre.blk[static_cast<std::size_t>(x)] = std::move(m);
            }
            cre.vrows.clear(); // whole: no longer a stub
            cre.vcols.clear();
            cre.why = StubWhy::None;
            if (a < X.des.size())
                X.des[a][static_cast<std::size_t>(s)] = bs_transpose(cre);
        }
    seal_ids(X); // des was rebuilt
    law_add(label, "B", in);
}

std::size_t cd_rows_owned_doubles(const RunContext& run, const RenormBlock& X) {
    std::size_t n = 0;
    if (!cre_by_rows(X) || run.comm.size <= 1)
        return n;
    for (std::size_t a = 0; a < X.cre.size() && a < X.e.orbs.size(); ++a)
        for (int s = 0; s < 2; ++s) {
            const BlockSparseOp& cre = X.cre[a][static_cast<std::size_t>(s)];
            if (owner_of(run.dist, cre) == run.comm.rank)
                n += 2 * cre.velems(); // cre and des
        }
    return n;
}

void compop_s_tiles_own(const RunContext& run, RenormBlock& X, const std::vector<int>& orbs) {
    if (X.s_tiles.empty() || run.comm.size <= 1)
        return;
    CProfScope _t("grow/s-gather");
    const Distribution& dist = run.dist;
    const int me = run.comm.rank;
    // per window: key spin, sector pair, first row, rows, columns, then its values
    std::vector<std::vector<double>> send(static_cast<std::size_t>(run.comm.size));
    double sent = 0.0;
    for (const int p : orbs)
        for (int s = 0; s < 2; ++s) {
            const auto it = X.s_held.find({p, s});
            if (!X.s_tiles.count({p, s}) || it == X.s_held.end())
                continue;
            const int ow = dist.s_key_owner(p, s);
            for (const HeldRows::Win& w : it->second.win) {
                std::vector<double>& v = send[static_cast<std::size_t>(ow)];
                v.insert(v.end(),
                         {static_cast<double>(p),
                          static_cast<double>(s),
                          static_cast<double>(w.bra),
                          static_cast<double>(w.ket),
                          static_cast<double>(w.r0),
                          static_cast<double>(w.m.rows()),
                          static_cast<double>(w.m.cols())});
                v.insert(v.end(), w.m.data().begin(), w.m.data().end());
                if (ow != me)
                    sent += static_cast<double>(w.m.data().size()) * 8.0;
            }
        }
    std::vector<std::vector<double>> got;
    {
        const CommLabel _l("grow/s-gather");
        got = exchange_doubles(send, run.comm);
    }
    law_add("grow/s-gather", "B", sent);
    // the owner lays the windows into whole blocks of the key's structure
    for (const int p : orbs)
        for (int s = 0; s < 2; ++s) {
            const auto it = X.S.m.find({p, s});
            if (it == X.S.m.end() || !X.s_tiles.count({p, s}) || dist.s_key_owner(p, s) != me)
                continue;
            BlockSparseOp whole;
            whole.id = std::move(it->second.id);
            const BlockSparseOp& st = it->second;
            std::map<std::array<int, 2>, int> at;
            for (int x = 0; x < st.nblocks(); ++x) {
                whole.bra.push_back(st.bra[static_cast<std::size_t>(x)]);
                whole.ket.push_back(st.ket[static_cast<std::size_t>(x)]);
                whole.blk.emplace_back(st.brows(x), st.bcols(x), 0.0);
                at[{st.bra[static_cast<std::size_t>(x)], st.ket[static_cast<std::size_t>(x)]}] = x;
            }
            for (const std::vector<double>& v : got)
                for (std::size_t o = 0; o < v.size();) {
                    const int po = static_cast<int>(v[o]), sp = static_cast<int>(v[o + 1]);
                    const int bra = static_cast<int>(v[o + 2]), ket = static_cast<int>(v[o + 3]);
                    const int r0 = static_cast<int>(v[o + 4]), rows = static_cast<int>(v[o + 5]);
                    const int cols = static_cast<int>(v[o + 6]);
                    const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
                    if (po == p && sp == s) {
                        DenseMatrix& m = whole.blk[static_cast<std::size_t>(at.at({bra, ket}))];
                        std::copy(v.begin() + static_cast<std::ptrdiff_t>(o + 7),
                                  v.begin() + static_cast<std::ptrdiff_t>(o + 7 + n),
                                  m.data().begin() + static_cast<std::ptrdiff_t>(r0) * cols);
                    }
                    o += 7 + n;
                }
            it->second = std::move(whole);
        }
}

std::size_t s_tiles_owned_doubles(const RunContext& run, const RenormBlock& X, const std::vector<int>& orbs) {
    std::size_t n = 0;
    if (X.s_tiles.empty() || run.comm.size <= 1)
        return n;
    for (const int p : orbs)
        for (int s = 0; s < 2; ++s) {
            const auto it = X.S.m.find({p, s});
            if (it == X.S.m.end() || !X.s_tiles.count({p, s}) || run.dist.s_key_owner(p, s) != run.comm.rank)
                continue;
            for (int x = 0; x < it->second.nblocks(); ++x)
                n += static_cast<std::size_t>(it->second.brows(x)) * static_cast<std::size_t>(it->second.bcols(x));
        }
    return n;
}

namespace {
// The ranks that hold the tiles of a key of `owner` among `keys` keys: max(1, ranks / keys) ranks from the owner on
// (at least Config::s_split_parts with the split on, at most every rank), ascending.
std::vector<int> tile_holders(const RunContext& run, int owner, int keys) {
    const int np = run.comm.size;
    int h = std::max(1, np / std::max(1, keys));
    if (run.cfg.s_split != 0 && run.cfg.s_split_parts > 1)
        h = std::max(h, run.cfg.s_split_parts);
    h = std::min(h, np);
    std::vector<int> holders;
    for (int j = 0; j < h; ++j)
        holders.push_back((owner + j) % np);
    std::sort(holders.begin(), holders.end());
    return holders;
}

// Every key of ops, whole on its owner (Distribution::s_key_owner), cut into row tiles over tile_holders; each owner
// sends every other holder its windows (one exchange under `label`), and every key becomes structure only. Returns
// the bytes this rank sent.
double hold_by_tiles(const RunContext& run,
                     const std::vector<SecRange>& secs,
                     const std::vector<std::pair<std::array<int, 2>, BlockSparseOp*>>& ops,
                     std::map<std::array<int, 2>, RowTiles>& tiles,
                     std::map<std::array<int, 2>, HeldRows>& held,
                     const char* label) {
    const int np = run.comm.size, me = run.comm.rank;
    const Distribution& dist = run.dist;
    // per window: key, sector pair, first row, rows, columns, then its values
    std::vector<std::vector<double>> send(static_cast<std::size_t>(np));
    double sent = 0.0;
    for (const auto& [k, op] : ops) {
        const int ow = dist.s_key_owner(k[0], k[1]);
        const std::vector<int> holders = tile_holders(run, ow, static_cast<int>(ops.size()));
        std::vector<std::array<int, 4>> blocks;
        for (int x = 0; x < op->nblocks(); ++x)
            blocks.push_back({op->bra[static_cast<std::size_t>(x)],
                              op->ket[static_cast<std::size_t>(x)],
                              op->brows(x),
                              op->bcols(x)});
        std::sort(blocks.begin(), blocks.end());
        const RowTiles& t = tiles[k] = row_tiles(blocks, secs, holders);
        if (ow != me)
            continue;
        for (const int q : holders) {
            HeldRows hr = held_rows(*op, secs, t, q);
            if (q == me) {
                held[k] = std::move(hr);
                continue;
            }
            std::vector<double>& v = send[static_cast<std::size_t>(q)];
            for (const HeldRows::Win& w : hr.win) {
                v.insert(v.end(),
                         {static_cast<double>(k[0]),
                          static_cast<double>(k[1]),
                          static_cast<double>(w.bra),
                          static_cast<double>(w.ket),
                          static_cast<double>(w.r0),
                          static_cast<double>(w.m.rows()),
                          static_cast<double>(w.m.cols())});
                v.insert(v.end(), w.m.data().begin(), w.m.data().end());
                sent += static_cast<double>(w.m.data().size()) * sizeof(double);
            }
        }
    }
    std::vector<std::vector<double>> got;
    {
        const CommLabel _l(label);
        got = exchange_doubles(send, run.comm);
    }
    for (const std::vector<double>& v : got)
        for (std::size_t o = 0; o < v.size();) {
            const std::array<int, 2> k{static_cast<int>(v[o]), static_cast<int>(v[o + 1])};
            HeldRows::Win w;
            w.bra = static_cast<int>(v[o + 2]);
            w.ket = static_cast<int>(v[o + 3]);
            w.r0 = static_cast<int>(v[o + 4]);
            const int rows = static_cast<int>(v[o + 5]), cols = static_cast<int>(v[o + 6]);
            const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
            w.m = DenseMatrix(rows, cols, 0.0);
            std::copy(v.begin() + static_cast<std::ptrdiff_t>(o + 7),
                      v.begin() + static_cast<std::ptrdiff_t>(o + 7 + n),
                      w.m.data().begin());
            held[k].win.push_back(std::move(w));
            o += 7 + n;
        }
    for (const auto& kv : ops)
        bs_to_stub(*kv.second, StubWhy::Foreign);
    return sent;
}
} // namespace

void compop_s_tiles_hold(const RunContext& run, RenormBlock& X) {
    if (run.comm.size <= 1 || X.S.m.empty() || !X.s_tiles.empty() || !X.s_rows.empty())
        return;
    CProfScope _t("warmup/s-tiles");
    std::vector<std::pair<std::array<int, 2>, BlockSparseOp*>> ops;
    for (auto& [k, op] : X.S.m)
        ops.emplace_back(k, &op);
    law_add("warmup/s-tiles", "B", hold_by_tiles(run, X.secs, ops, X.s_tiles, X.s_held, "warmup/s-tiles"));
    law_max("store/s-tiles", "B", static_cast<double>(held_doubles(X.s_held)) * sizeof(double));
}

void compop_cre_tiles_hold(const RunContext& run, RenormBlock& X, const char* label) {
    if (run.comm.size <= 1 || X.cre.empty() || cre_by_rows(X))
        return;
    CProfScope _t(label);
    std::vector<std::pair<std::array<int, 2>, BlockSparseOp*>> ops;
    for (std::size_t a = 0; a < X.cre.size() && a < X.e.orbs.size(); ++a)
        for (int s = 0; s < 2; ++s)
            ops.emplace_back(std::array<int, 2>{X.e.orbs[a], s}, &X.cre[a][static_cast<std::size_t>(s)]);
    law_add(label, "B", hold_by_tiles(run, X.secs, ops, X.cre_tiles, X.cre_held, label));
    for (auto& pair : X.des)
        for (BlockSparseOp& op : pair)
            bs_to_stub(op, StubWhy::Foreign);
    law_max("store/cre-tiles", "B", static_cast<double>(held_doubles(X.cre_held)) * sizeof(double));
}

void compop_s_tiles_drop(RenormBlock& X, const std::vector<int>& orbs) {
    if (X.s_tiles.empty())
        return;
    for (const int p : orbs)
        for (int s = 0; s < 2; ++s) {
            const auto it = X.S.m.find({p, s});
            if (it != X.S.m.end() && X.s_tiles.count({p, s}))
                bs_to_stub(it->second, StubWhy::Foreign);
        }
}

void compop_cd_rows_drop(RenormBlock& X) {
    if (!cre_by_rows(X))
        return;
    for (std::size_t a = 0; a < X.cre.size(); ++a)
        for (int s = 0; s < 2; ++s) {
            bs_to_stub(X.cre[a][static_cast<std::size_t>(s)], StubWhy::Foreign);
            if (a < X.des.size())
                bs_to_stub(X.des[a][static_cast<std::size_t>(s)], StubWhy::Foreign);
        }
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
    // A host run keeps the stores the device grow keeps: its own S keys (and in U(1) cre/des) with
    // values, the others as stubs.
    seal_ids(Y); // the owners follow from the identities
    if (host_stores_distributed(run)) {
        poison_foreign_ops(run, Y);
        distribute_stores(run, Y);
        seal_ids(Y);
    }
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
            // stub, so the owned A/B share is held once.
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

// The largest |a - b| and |a| over the blocks of two operators on the same sectors, a block missing
// from one side read as zero.
void bs_diff(const BlockSparseOp& a, const BlockSparseOp& b, double& d, double& m) {
    std::map<std::array<int, 2>, const DenseMatrix*> bb;
    for (int x = 0; x < b.nblocks(); ++x)
        bb[{b.bra[static_cast<std::size_t>(x)], b.ket[static_cast<std::size_t>(x)]}] =
            &b.blk[static_cast<std::size_t>(x)];
    for (int x = 0; x < a.nblocks(); ++x) {
        const std::vector<double>& va = a.blk[static_cast<std::size_t>(x)].data();
        const auto it = bb.find({a.bra[static_cast<std::size_t>(x)], a.ket[static_cast<std::size_t>(x)]});
        const std::vector<double>* vb = it == bb.end() ? nullptr : &it->second->data();
        if (vb && vb->size() != va.size())
            throw std::runtime_error("grow S check: blocks of different shape");
        for (std::size_t e = 0; e < va.size(); ++e) {
            m = std::max(m, std::fabs(va[e]));
            d = std::max(d, std::fabs(va[e] - (vb ? (*vb)[e] : 0.0)));
        }
        if (it != bb.end())
            bb.erase(it);
    }
    for (const auto& kv : bb)
        for (double v : kv.second->data()) {
            m = std::max(m, std::fabs(v));
            d = std::max(d, std::fabs(v));
        }
}

// The check of grow_s_mv = 2, before the projection: the grow's recipe of S' from X at the grow, formed
// and completed onto the rows the kept S' holds, against the kept S' factor by factor (matched by
// their dot). Returns {max |Δ|, max |S'|, factors compared} of this rank. Collective.
std::array<double, 3> grow_s_check_pre(const RunContext& run,
                                       const RenormBlock& X,
                                       int p,
                                       const Integrals& ints,
                                       const std::vector<int>& externals,
                                       const GpuBondCtx* ctx,
                                       const KeptS& kept,
                                       bool sysSide) {
    const SSplit* sp = kept.split.empty() ? nullptr : &kept.split;
    const SPlacer place =
        [sp](const SLayout&, const std::vector<DenseMatrix>&, const std::vector<std::array<int, 3>>&) { return sp; };
    const std::map<std::array<int, 2>, DotOp> G =
        sysSide ? build_comp_S_facs_sys_gpu_reduced(run, X, p, ints, externals, ctx, place)
                : build_comp_S_facs_env_gpu_reduced(run, X, p, ints, externals, ctx, place);
    gpu_tagged_scratch_release(MemTag::ColRegion);
    gpu_tagged_scratch_release(MemTag::SrcSlices);
    std::array<double, 3> r{0.0, 0.0, 0.0};
    const auto same = [](const DenseMatrix& a, const DenseMatrix& b) {
        return a.rows() == b.rows() && a.cols() == b.cols() && a.data() == b.data();
    };
    std::set<std::array<int, 2>> keys;
    for (const auto& kv : kept.S)
        keys.insert(kv.first);
    for (const auto& kv : G)
        keys.insert(kv.first);
    const DotOp none;
    for (const std::array<int, 2>& k : keys) {
        const auto ka = kept.S.find(k);
        const auto kb = G.find(k);
        const DotOp& a = ka == kept.S.end() ? none : ka->second;
        const DotOp& b = kb == G.end() ? none : kb->second;
        std::vector<char> used(b.facs.size(), 0);
        for (const Fac& fa : a.facs) {
            const BlockSparseOp empty;
            const BlockSparseOp* ob = &empty;
            for (std::size_t y = 0; y < b.facs.size(); ++y)
                if (!used[y] && same(fa.dot, b.facs[y].dot)) {
                    used[y] = 1;
                    ob = &b.facs[y].ref();
                    break;
                }
            BlockSparseOp sa = fa.ref();
            if (fa.coeff != 1.0)
                for (DenseMatrix& m : sa.blk)
                    for (double& v : m.data())
                        v *= fa.coeff;
            bs_diff(sa, *ob, r[0], r[1]);
            r[2] += 1.0;
        }
        for (std::size_t y = 0; y < b.facs.size(); ++y)
            if (!used[y]) {
                bs_diff(BlockSparseOp(), b.facs[y].ref(), r[0], r[1]);
                r[2] += 1.0;
            }
    }
    return r;
}

// Shared body of grow_renorm_bs_gpu / grow_renorm_left_bs_gpu (contract in renorm_block.hpp): the
// device projection of all families from X's stored operators, the take-out into the block, the
// registration of the stashed A/B and the optional P/Q forming on the device.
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
                            const GrowAb& ab,
                            const KeptS* s_kept) {
    if (out_ctx)
        out_ctx->reset(); // clear stale ping-pong contents first, so even the early-return
                          // (lossless) path leaves out_ctx empty ⇒ the caller sees no valid stash
    if (C.empty())        // lossless (warm-up): no truncation → dense grow (CPU, ops stored bs)
        return sysSide ? grow_renorm(run, X, p, ints, externals, DenseMatrix())
                       : grow_renorm_left(run, X, p, ints, externals, DenseMatrix());
    RenormBlock Y = grown_basis(X, p, C, sysSide);
    // By panels: every rank projects every output for the rows of its kept sectors.
    const bool panels = grow_by_panels(run);
    // The projection leaves the just-formed A,B device-resident in abctx (for the P,Q forming
    // and the next grow); it reads in_ctx (the predecessor block's resident A,B) instead of
    // re-uploading them. abctx is the caller's out_ctx (persists to the next grow) when given,
    // else a local (dies here).
    // The matvec may have handed the solve window's cre/des region to the Davidson
    // (COMPOP_CD_RELEASE): the projection's recipes read X's stored cre/des through that
    // region, so rebuild it here for X's side alone (half the solve hydration's volume). A live
    // region makes this a no-op; the policy is rank-uniform, so the collective stays aligned.
    if (!panels && run.comm.size > 1 && cd_device_mode(run.cfg, run.comm.size) && cd_distributed(run.sym, run.comm.size)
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
    // The grown S from the matvec's kept S' of this half (U(1), above one rank): the projection
    // completes H only; the check (grow_s_mv = 2) runs the old path and compares.
    const bool s_from = sh_dev && s_kept && s_kept->valid && !run.sym.spin_adapted();
    const bool s_mv = s_from && run.cfg.grow_s_mv == 1 && !panels;
    const bool s_check = s_from && run.cfg.grow_s_mv == 2 && !panels;
    // The grown S held by row tiles over the ranks of its S′ parts (s_rows with the grown S from S′).
    const bool s_tiled = s_mv && run.cfg.s_rows != 0 && run.cfg.grow_s_rs != 0;
    std::map<std::array<int, 2>, RowTiles> s_tiles;
    std::map<std::array<int, 2>, HeldRows> s_held;
    shd.h_only = s_mv;
    const std::vector<SecRange> xsecs = s_from ? sector_ranges(X.qn) : std::vector<SecRange>();
    std::array<double, 3> check_pre{0.0, 0.0, 0.0};
    if (s_check) {
        CProfScope _c("grow/s_check");
        gpu_bs_release_matvec_buffers();
        check_pre = grow_s_check_pre(run, X, p, ints, externals, in_ctx, *s_kept, sysSide);
    }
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
    if (panels) {
        CProfScope _t("grow/gpu_proj");
        R = form_project_panels_gpu(run, X, p, ints, externals, C, sysSide, in_ctx, shd, abctx, ab_layout, stash_cap);
        if (ab_layout.empty() && ab.sink) { // not stashed: the A/B go to the caller's sink, the block keeps stubs
            AbOps done;
            for (auto& [k, op] : R)
                if ((k[0] == recipe_code(Fam::A) || k[0] == recipe_code(Fam::B)) && op.nblocks() > 0) {
                    BlockSparseOp full = std::move(op);
                    op = bs_stub_of(full, StubWhy::Offloaded);
                    done.emplace_back(k, std::move(full));
                }
            if (!done.empty()) {
                CProfScope _s("grow/ab_stream");
                sink(std::move(done));
            }
        }
    }
    else {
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
                                               ab.sink ? &sink : nullptr,
                                               /*with_s=*/!s_mv)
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
                                               ab.sink ? &sink : nullptr,
                                               /*with_s=*/!s_mv);
        if (s_mv) {
            CProfScope _s("grow/s_mv");
            shd.S = project_kept_s(run,
                                   *s_kept,
                                   xsecs,
                                   C,
                                   Y.secs,
                                   externals,
                                   s_tiled ? &s_tiles : nullptr,
                                   s_tiled ? &s_held : nullptr);
        }
    }
    // X's host data is fully consumed by the projection (everything below reads R / Y / abctx);
    // let the caller free the old block now instead of holding it next to the fully-built Y.
    if (on_sources_done)
        on_sources_done();
    {
        CProfScope _t("grow/take");
        take_projected(run, Y, R, externals, &shd);
        Y.s_rows = std::move(shd.s_rows);
        Y.s_tiles = std::move(s_tiles);
        Y.s_held = std::move(s_held);
        law_max("store/s-tiles", "B", static_cast<double>(held_doubles(Y.s_held)) * 8.0);
        if (!Y.s_rows.empty() && run.cfg.cd_rows != 0) { // the rows of cre this rank holds
            Y.cre_rows.resize(Y.cre.size());
            for (std::size_t a = 0; a < Y.cre.size(); ++a)
                for (int s = 0; s < 2; ++s) {
                    const auto it = shd.cre_rows.find({Y.e.orbs[a], s});
                    if (it != shd.cre_rows.end())
                        Y.cre_rows[a][static_cast<std::size_t>(s)] = std::move(it->second);
                }
        }
        if (streamed)
            Y.ab_stub = true;
        seal_ids(Y); // the spill's stubs and the stash registration carry the identities
    }
    // With cd_rows the grown cre are held by row tiles too, on the rule of the warm-up's tiles: the owners send
    // their keys' windows.
    if (s_tiled && run.cfg.cd_rows != 0)
        compop_cre_tiles_hold(run, Y, "grow/cre-tiles");
    if (s_check) {
        // After the projection: the kept S' projected against the grown S of the old path, on the
        // keys this rank owns.
        CProfScope _c("grow/s_check");
        const std::map<std::array<int, 2>, BlockSparseOp> S2 =
            project_kept_s(run, *s_kept, xsecs, C, Y.secs, externals);
        double post[2] = {0.0, 0.0};
        for (const auto& [k, op] : S2)
            if (run.dist.s_key_owner(k[0], k[1]) == run.dist.rank())
                bs_diff(op, Y.S.m.at(k), post[0], post[1]);
        double v[5] = {check_pre[0], check_pre[1], post[0], post[1], 0.0};
        double n = check_pre[2];
        compop_allreduce_max_doubles(v, 4);
        compop_allreduce_sum(&n, 1);
        if (run.comm.rank == 0)
            std::fprintf(stderr,
                         "[grow-s-check] %s site %d: S' kept vs grow max|d| %.3e (max|S'| %.3e, %.0f factors) · "
                         "projected max|d| %.3e (max|S| %.3e)\n",
                         sysSide ? "sys" : "env",
                         p,
                         v[0],
                         v[1],
                         n,
                         v[2],
                         v[3]);
        // the same figures on every rank: every rank stops together
        if (v[0] > 1e-8 * std::max(1.0, v[1]) || v[2] > 1e-8 * std::max(1.0, v[3]))
            throw std::runtime_error("grow S check: the matvec's S' and the grow's S differ beyond roundoff");
    }
    // P and Q are linear in A and B, so renormalizing them equals forming them from the renormalized
    // A/B (form_comp_P/Q_gpu), which reads the device copies registered below (register_ops_resident).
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
                               const GrowAb& ab,
                               const KeptS* s_kept) {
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
                           ab,
                           s_kept);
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
                                    const GrowAb& ab,
                                    const KeptS* s_kept) {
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
                           ab,
                           s_kept);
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
