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

#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/decimate/renorm_bs.hpp" // BlockC (block-sparse truncation matrix) for grow_renorm_bs
#include "compop/memory/shape.hpp"
#include "compop/store/row_tiles.hpp"
#include "compop/util/run_context.hpp"

// Renormalized blocks: the explicit operators of a small block in its full Fock space (dense, dimension
// 4^m: the exact reference of the tests and the source of the single-site operators), the block
// container RenormBlock with its normal a/A/B and complementary S/P/Q operator stores, the initial
// blocks and the growth of a block by one orbital. The explicit operators carry α/β labels (KY09); the
// store keys and symmetries cover the U(1)/UHF and the SU(2) mode.

namespace compop {

// Spin label: 0 = alpha (up), 1 = beta (down).
enum SpinLabel { ALPHA = 0, BETA = 1 };

// Integral access in chemist notation. h(p,q,σ) = t_pq^σ; v(p,q,r,s,σ,τ) = (pq|rs)^στ, where σ is the
// spin of the electron-1 pair (p,q) and τ of the electron-2 pair (r,s). Thin non-owning view over an
// FCIDUMP. Restricted (fd->uhf=false): the spin args are ignored (one block). UHF: the spins select
// the α/β one-electron and αα/ββ/αβ two-electron blocks (see FCIDUMP).
struct Integrals {
    const FCIDUMP* fd = nullptr;
    double h(int p, int q, int sp = 0) const { return fd->h1(p, q, sp); }
    double v(int p, int q, int r, int s, int s1 = 0, int s2 = 0) const { return fd->h2(p, q, r, s, s1, s2); }
};

// Elementary second-quantized operators of one block (a contiguous set of
// orbitals), built explicitly in the block's full Fock space (dim 4^m). Creation
// operators are the transpose of the annihilation operators. Jordan-Wigner
// convention matches build_full_hamiltonian: the first orbital of the block is the
// most significant tensor factor, the parity string sits on orbitals to the left.
struct ExplicitBlock {
    std::vector<int> orbs; // global orbital indices, ascending
    int dim = 0;           // 4^orbs.size()

    // des[i][s] = a_{orbs[i], s}; cre[i][s] = a†_{orbs[i], s}  (dim x dim).
    std::vector<std::array<DenseMatrix, 2>> des;
    std::vector<std::array<DenseMatrix, 2>> cre;

    int nloc() const { return static_cast<int>(orbs.size()); }
};

// Build the elementary operators of a block over its full Fock space. m = orbs
// must be small (4^m working dimension): throws unless 1 <= m <= 6.
ExplicitBlock build_explicit_block(const std::vector<int>& orbs);

// Grow a block to the right by one orbital (the DMRG blocking step), L* = L ⊗ p,
// via the renormalization recursion on the elementary operators:
//   a_iσ^{L*} = a_iσ^L ⊗ I_site   (i ∈ L, left of the new site)
//   a_pσ^{L*} = P^L ⊗ a_pσ        (new site, Jordan-Wigner string over all of L)
// new_orb must be greater than every orbital already in L. Without truncation the
// result equals build_explicit_block of the combined orbital set — the recursion
// oracle the tests gate against.
//
// NL: particle number per state of L, used for the new site's Jordan-Wigner parity
// P^L = diag((-1)^N). For a truncated/renormalized L the basis index is not an
// occupation pattern, so the caller must pass the qn-derived N here; nullptr falls
// back to decoding the index (valid only for an untruncated, occupation-indexed L).
ExplicitBlock grow_block(const ExplicitBlock& L, int new_orb, const std::vector<int>* NL = nullptr);

// Block Hamiltonian on a block X (only the orbitals in the block contribute):
//   H^X = Σ_{ij∈X,σ} h_ij a†_iσ a_jσ
//       + ½ Σ_{ijkl∈X,στ} (ij|kl) a†_iσ a†_kτ a_lτ a_jσ
// (KY09 Eq. 14a / Table I). Dense (dim x dim).
DenseMatrix block_hamiltonian(const ExplicitBlock& blk, const Integrals& ints);

// Particle number N of each Fock state of the block (length blk.dim), used for the
// Jordan-Wigner parity sign when combining a left- and a right-block operator.
std::vector<int> block_particle_numbers(const ExplicitBlock& blk);

// Complementary operators on block X for external orbital indices i,j (global,
// living in the other block), built explicitly (dense), per KY09 Table I / Block2
// Eq. B7, spin-resolved:
//   S_iσ^X = ½ Σ_{j∈X} h_ij a_jσ + Σ_{jkl∈X,τ} (ij|kl) a†_kτ a_lτ a_jσ
//   P_ij^{X,στ} = ½ Σ_{kl∈X} (ik|jl) a_lτ a_kσ   (flat ½, not KY09's (1−½δ_στ): the full operator
//                is recovered by the unrestricted Σ_{ij,στ} assembly, which sums both (i,j,σ,τ)
//                and (j,i,τ,σ) → ½+½=1 for σ=τ and σ≠τ alike)
//   Q_ij^{X,στ} = δ_στ Σ_{kl∈X,λ} (ij|kl) a†_kλ a_lλ − Σ_{kl∈X} (il|kj) a†_kτ a_lσ
//                (the δ_στ on the Coulomb term: it pairs only with the equal-spin B^{σσ})
DenseMatrix comp_S(const ExplicitBlock& X, const Integrals& ints, int i, int sigma);
DenseMatrix comp_P(const ExplicitBlock& X, const Integrals& ints, int i, int j, int s, int t);
DenseMatrix comp_Q(const ExplicitBlock& X, const Integrals& ints, int i, int j, int s, int t);

// Operator family and its symmetry (the structural block-sparsity pattern; no magnitude
// tolerance). a† adds (ΔN,Δ2Sz) = (+1, σ), with σ(↑)=+1, σ(↓)=−1.
//   A=a†a† : (+2, σs+σt)   B=a†a : (0, σs−σt)   P=aa : (−2, −σs−σt)   S : (−1, −σs)
//   Q = Σ_λ a†_λ a_λ − a†_t a_s : {(0,0), (0, σt−σs)}  (two shifts unless s=t)   H : (0,0)
enum class OpKind { A, B, P, Q, S, H };

// 2Sz of a spin label: +1 for alpha (0), −1 for beta (1).
inline int two_sz_of_spin(int s) {
    return s == 0 ? +1 : -1;
}

// The symmetry of one operator of a family, read off its store key. U1/UHF: the key's spin
// labels s, t give the exact (dN, d2Sz) shift(s). SU2: the same key slots mean (2k, 0) — the
// doubled spin rank of the tensor operator — for the two-index families and are unused for the
// one-index ones (a† and S are rank-1/2 tensors), so the store layout is shared by both modes.
inline OpSymSet op_sym(const SymmetryRules& rules, OpKind kind, int s, int t) {
    if (rules.spin_adapted()) {
        switch (kind) {
            case OpKind::A:
                return {OpSym{+2, s}};
            case OpKind::B:
                return {OpSym{0, s}};
            case OpKind::P:
                return {OpSym{-2, s}};
            case OpKind::Q:
                return {OpSym{0, s}};
            case OpKind::S:
                return {OpSym{-1, 1}};
            case OpKind::H:
                return {OpSym{0, 0}};
        }
        return {};
    }
    const int ss = two_sz_of_spin(s);
    switch (kind) {
        case OpKind::A:
            return {OpSym{+2, ss + two_sz_of_spin(t)}};
        case OpKind::B:
            return {OpSym{0, ss - two_sz_of_spin(t)}};
        case OpKind::P:
            return {OpSym{-2, -ss - two_sz_of_spin(t)}};
        case OpKind::S:
            return {OpSym{-1, -ss}};
        case OpKind::Q: {
            OpSymSet v{OpSym{0, 0}};
            const OpSym d{0, two_sz_of_spin(t) - ss};
            if (!(d == v[0]))
                v.push_back(d);
            return v;
        }
        case OpKind::H:
            return {OpSym{0, 0}};
    }
    return {};
}

// Spins carried by an operator key: A/B/P/Q keys are (gi,gj,s,t); S keys are (gi,s).
inline void op_key_spins(const std::array<int, 4>& k, int& s, int& t) {
    s = k[2];
    t = k[3];
}
inline void op_key_spins(const std::array<int, 2>& k, int& s, int& t) {
    s = k[1];
    t = 0;
}

// Block-sparse store for a family of operators that all share one renormalized
// basis on both indices (bra == ket): the block's sectored M-dim basis.
// Each operator is held as a BlockSparseOp, its blocks chosen by symmetry (its QN selection rule;
// no magnitude tolerance) over the basis's contiguous sector ranges. at() returns the dense M×M
// matrix of an operator. Producers call setbasis() once, then set() per operator.
template <class Key>
struct OpStore {
    std::map<Key, BlockSparseOp> m;
    std::vector<SecRange> secs; // sector ranges of the (shared) bra=ket basis
    int dim = 0;                // M (basis dimension)
    OpKind kind = OpKind::H;    // operator family → QN selection rule

    void setbasis(std::vector<SecRange> s, int d, OpKind k) {
        secs = std::move(s);
        dim = d;
        kind = k;
    }
    void set(const SymmetryRules& rules, const Key& k, const DenseMatrix& dense) {
        int s = 0, t = 0;
        op_key_spins(k, s, t);
        m[k] = to_blocksparse(rules, dense, secs, secs, op_sym(rules, kind, s, t));
    }
    // Store a pre-built block-sparse operator directly (no dense intermediate). The op's
    // bra/ket must already index `secs` (the renormalized-basis sector ranges). Used by the
    // block-sparse renormalization (grow_renorm_bs) where Cᵀ O C is formed via bs_matmul.
    void set(const Key& k, BlockSparseOp op) { m[k] = std::move(op); }
    DenseMatrix at(const Key& k) const { return m.at(k).to_dense(secs, dim, secs, dim); }
    bool empty() const { return m.empty(); }
};

// QN selection shifts of the elementary site operators (braS.q − ketS.q):
// cre = a†_σ adds an electron of spin σ (α→+1, β→−1).
inline SZ dq_cre(int s) {
    return SZ(+1, s == 0 ? +1 : -1);
}

// The same as an operator symmetry, for the block-sparse builders. In SU(2) mode a† is one
// rank-1/2 tensor per orbital (stored at spin slot 0), so the spin argument is ignored there.
inline OpSymSet sym_cre(const SymmetryRules& rules, int s) {
    if (rules.spin_adapted())
        return {OpSym{+1, 1}};
    return {u1_sym(dq_cre(s))};
}

// The key channels of a mode: the values the "spin" slots of the store keys run over.
//   U1/UHF: one-index keys carry a spin s in {0,1}; two-index keys a spin pair (s, t).
//   SU2:    one-index keys carry nothing (slot 0); two-index keys the doubled rank 2k in {0, 2}
//           in the first slot and 0 in the second.
inline int n_one_channels(const SymmetryRules& rules) {
    return rules.spin_adapted() ? 1 : 2;
}
inline std::vector<std::array<int, 2>> pair_channels(const SymmetryRules& rules) {
    if (rules.spin_adapted())
        return {{0, 0}, {2, 0}};
    return {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
}

// A renormalized DMRG block: the operators carried by a block of orbitals in its
// (possibly truncated, M-dimensional) renormalized many-body basis. Normal
// operators a,A,B are kept for in-block orbitals; complementary operators S,P,Q for
// external orbitals (those on the other side). Keyed by global orbital indices.
// All operators are stored block-sparse. Invariant: des = cre^T exactly (every producer
// constructs it that way), which lets the serializer regenerate des on load.
struct RenormBlock {
    BlockId id;                             // this instance: issued by its producer, kept by moves, copies and
                                            // the pager
    ExplicitBlock e;                        // orbs, dim; e.des/e.cre are the dense explicit ops, populated only
                                            // during the explicit construction (init m=1) — not for renormalized
                                            // blocks, which carry the block-sparse cre/des/H below.
    std::vector<SZ> qn;                     // SZ quantum number of each basis state (length dim)
    std::vector<SecRange> secs;             // sector ranges of the renormalized basis
    OpStore<std::array<int, 4>> A, B, P, Q; // (gi,gj,s,t)
    OpStore<std::array<int, 2>> S;          // (gi,s)
    // Block-sparse renormalized site operators (the M²-scaling storage, kept block-sparse so a
    // renormalized block is ~M²/S, not dense M²). cre[i][s] = a†, des[i][s] = a, over `secs`.
    std::vector<std::array<BlockSparseOp, 2>> cre, des;
    BlockSparseOp H; // block H, block-sparse (Δq = 0)
    // A/B host-offload marker: the A/B stores hold compact stubs (diag column + true dims,
    // bs_to_stub) — the real data lives in the pager's per-op AB file and/or the device stash.
    // Consumers that read A/B values from the host must hydrate first (ChainStore::hydrate_ab);
    // structural readers (term lists, forming layouts, fetch dims) work on stubs unchanged.
    bool ab_stub = false;
    // Transient: the distributed cre/des of this block are currently hydrated (full foreign
    // values in RAM — inside a solve/grow window). Never serialized: the pager always holds the
    // localized state, and a reloaded block starts localized.
    bool cd_hydrated = false;
    // With s_rows: the rank that holds each sector's rows of every S key (indexed like secs); the S of
    // this rank then holds the rows of its sectors. Empty: every S key whole on its S-key owner.
    std::vector<int> s_rows;
    // With cd_rows: per orbital and spin the blocks of cre whose row sector this rank holds (s_rows), with values, in
    // the order of cre. cre and des are then structure only on every rank (des block (k, b) is the transpose of the
    // cre block (b, k), held by the holder of b). Empty: the cre/des values on their S-key owner.
    std::vector<std::array<BlockSparseOp, 2>> cre_rows;
    // With S held by row tiles (s_rows with the grown S from the matvec's S′): per S key its tiles over secs
    // and the windows of them this rank holds; S then holds every key as structure only. Empty: S as above.
    std::map<std::array<int, 2>, RowTiles> s_tiles;
    std::map<std::array<int, 2>, HeldRows> s_held;
    // With cd_rows on the S tiles: per cre key (orbital, spin) its row tiles over secs and the windows of them this
    // rank holds; cre and des then hold structure only on every rank (des block (k, b) is the transpose of the cre
    // block (b, k)). Empty: cre as above.
    std::map<std::array<int, 2>, RowTiles> cre_tiles;
    std::map<std::array<int, 2>, HeldRows> cre_held;
    int dim() const { return e.dim; }

    // Dense-on-read reconstructions for the remaining dense consumers (the dense reference
    // matvec in the tests, truncate_block) — the storage stays block-sparse.
    DenseMatrix Hd() const { return H.to_dense(secs, e.dim, secs, e.dim); }
    DenseMatrix cred(int i, int s) const { return cre[i][s].to_dense(secs, e.dim, secs, e.dim); }
    DenseMatrix desd(int i, int s) const { return des[i][s].to_dense(secs, e.dim, secs, e.dim); }

    // Set the (N,2Sz) sector ranges of the renormalized basis on all op stores from
    // qn. Call after e.dim and qn are final, before storing any operator via set().
    void setbasis() {
        secs = sector_ranges(qn);
        A.setbasis(secs, e.dim, OpKind::A);
        B.setbasis(secs, e.dim, OpKind::B);
        P.setbasis(secs, e.dim, OpKind::P);
        Q.setbasis(secs, e.dim, OpKind::Q);
        S.setbasis(secs, e.dim, OpKind::S);
    }
};

// Stamp every operator of X with its identity under X.id: cre as (Cre, Plain), des as (Cre, Adj),
// the stores under their keys, H. Producers call it after the last change of an operator's values.
void seal_ids(RenormBlock& X);
// The number of X's operators whose identity is not the one seal_ids gives them; first (when
// given) names the first.
int verify_ids(const RenormBlock& X, std::string* first = nullptr);

// The shape of block X on `side` (memory/shape.hpp): its orbitals, its sectors and the share of
// the allowed sector pairs its creation operators hold.
BlockShape block_shape(const SymmetryRules& rules, const RenormBlock& X, char side);

// Base-only (triangle) access to a stored two-index family (KY09 §III.A): the store keeps
// only the canonical half (μ = 2·orb+spin; antisymmetric A/P: μ_i < μ_j; hermitian-paired B/Q:
// μ_i ≤ μ_j) and the partner is regenerated at the read site via
//   A_ji^{ts} = −A_ij^{st} (pure sign, same matrix — no transpose),
//   B_ji^{ts} = (B_ij^{st})^T (transpose flag).
// Returns {op, sign, tr}; op == nullptr ⇒ the key is structurally zero / absent (skip the
// contribution). `tr` composes with a caller's own transpose as XOR; `sign` multiplies the
// coefficient.
struct Fetched2 {
    const BlockSparseOp* op;
    double sign;
    bool tr;
};
inline Fetched2 fetch2(const SymmetryRules& rules,
                       const OpStore<std::array<int, 4>>& S,
                       std::array<int, 4> k,
                       bool anti) {
    if (rules.spin_adapted()) {
        // Keys (i, j, 2k, 0); canonical iff i <= j. The partner of a rank-k tensor pair:
        //   A^k_ji = (-1)^k A^k_ij            (same matrix, a sign),
        //   B^k_ji = (-1)^k · adj(B^k_ij)     (the adjoint tensor: transpose with c_adj per block —
        //                                     `tr` means bs_adjoint(rules, op, 2k, secs) in this mode).
        if (k[0] <= k[1]) {
            const auto it = S.m.find(k);
            return {it == S.m.end() ? nullptr : &it->second, 1.0, false};
        }
        const auto it = S.m.find({k[1], k[0], k[2], k[3]});
        if (it == S.m.end())
            return {nullptr, 1.0, false};
        const double ph = (k[2] / 2) & 1 ? -1.0 : 1.0;
        return anti ? Fetched2{&it->second, ph, false} : Fetched2{&it->second, ph, true};
    }
    const int mi = k[0] * 2 + k[2], mj = k[1] * 2 + k[3];
    if (mi <= mj) {
        // canonical (or the anti diagonal, which is a zero op — return the direct hit if stored)
        const auto it = S.m.find(k);
        return {it == S.m.end() ? nullptr : &it->second, 1.0, false};
    }
    const auto it = S.m.find({k[1], k[0], k[3], k[2]});
    if (it == S.m.end())
        return {nullptr, 1.0, false};
    return anti ? Fetched2{&it->second, -1.0, false} : Fetched2{&it->second, 1.0, true};
}
// fetch2 on X's A store (the partner by a sign) and on X's B store (the partner transposed).
inline Fetched2 fetch_A(const SymmetryRules& rules, const RenormBlock& X, std::array<int, 4> k) {
    return fetch2(rules, X.A, k, true);
}
inline Fetched2 fetch_B(const SymmetryRules& rules, const RenormBlock& X, std::array<int, 4> k) {
    return fetch2(rules, X.B, k, false);
}

// Initial single-orbital block (explicit), with complementary operators built for
// the given external orbitals. side: the chain side its identity names ('L' or 'R').
RenormBlock init_renorm_block(const SymmetryRules& rules,
                              int orb,
                              const Integrals& ints,
                              const std::vector<int>& externals,
                              char side = 'L');

// Vacuum boundary block (dim 1, |0>, no orbitals): the "L block" before bond 0 and the
// "R block" after bond K-2, so edge bonds become regular dot-block builds and the matvec
// covers every bond uniformly. All block operators vanish; complementary S/P/Q are 1×1
// zeros for each external orbital.
RenormBlock init_vacuum_block(const SymmetryRules& rules, const std::vector<int>& externals);

// Grow a block to the right by orbital p (must exceed all of X.e.orbs), updating all
// operators via the renormalization recursion, then truncating with C if given.
// C is (4*X.dim x M): the kept basis (e.g. density-matrix eigenvectors); pass an
// empty matrix (rows==0) for the lossless case (keep all 4*X.dim states).
// `externals` are the orbitals to keep complementary operators for (not in X∪{p}).
// The (X ⊗ p) superblock operators are built in dot-transfer-block form (dim-sized, no
// 4·dim materialization) and renormalized by the factored truncation
//     O_Y = Σ_{a,b} C_aᵀ O_{ab} C_b ,   C_a[x,m] = C[x*4 + a, m]
// which equals Cᵀ·(4·dim operator)·C bit-for-bit but never forms it.
RenormBlock grow_renorm(const RunContext& run,
                        const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const DenseMatrix& C);

// Grow a block to the left by orbital p (must be smaller than all of X.e.orbs):
// X' = {p} ⊗ X, with p the most-significant (leftmost) tensor factor. The mirror of
// grow_renorm — the environment block of a backward two-site sweep. Same C / externals
// conventions; env dot slices are C_c[r,m] = C[c*dim + r, m] (dot most significant).
RenormBlock grow_renorm_left(const RunContext& run,
                             const RenormBlock& X,
                             int p,
                             const Integrals& ints,
                             const std::vector<int>& externals,
                             const DenseMatrix& C);

// Block-sparse counterparts of grow_renorm / grow_renorm_left on the host: the truncation is a
// BlockC (the 4 dot-slices of C, block-sparse), and the grown block's cre/A/B/S/H are formed from
// X's stored operators by the same recipes as the GPU grow and projected Cᵀ O C operator by operator
// (form_project_all_host), so neither a dense M×M intermediate nor the full 4·M operator set is ever
// formed. At more than one rank every rank keeps every operator; S and H are completed across ranks.
// form_pq forms P/Q from the grown A/B (form_comp_P/Q); without it the block carries no P/Q and the
// consumer forms them, as with the GPU grow. An empty C (lossless) delegates to the dense
// grow_renorm (warm-up only, block dim ≤ max_bond). Equal to the dense grow up to roundoff.
RenormBlock grow_renorm_bs(const RunContext& run,
                           const RenormBlock& X,
                           int p,
                           const Integrals& ints,
                           const std::vector<int>& externals,
                           const BlockC& C,
                           bool form_pq = true);
RenormBlock grow_renorm_left_bs(const RunContext& run,
                                const RenormBlock& X,
                                int p,
                                const Integrals& ints,
                                const std::vector<int>& externals,
                                const BlockC& C,
                                bool form_pq = true);

// The block grown from X by the site p (sysSide: p last, else p first) through C with its basis and
// Hamiltonian only, every other store empty: what choosing the kept states of a block needs. The H
// recipe of the run's symmetry is formed and projected on the device when `gpu` is set and a device is
// present, else on the host; above one rank every rank forms its own contributions and H is completed
// across the ranks.
RenormBlock grow_h_only(const RunContext& run,
                        const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const BlockC& C,
                        bool sysSide,
                        bool gpu);

class GpuBondCtx; // per-bond device-resident operator context (store/residency.hpp)
struct Config;

// Distributed stores (more than one rank, GPU engine): the truncating grow keeps the full S values,
// and the cre/des values where cd_distributed holds, only on their owner (Distribution::s_key_owner)
// and stubs elsewhere. A consumer that needs the foreign cre/des values (the grow's new-site cross
// terms, the measurement passes) opens a window: in host memory (compop_hydrate_cd) or as a device
// region (compop_hydrate_cd_device).

// Opens the host window of X: restores the values of the cre/des other ranks own (the owners' blocks
// summed over the ranks, des rebuilt as the transpose) and sets X.cd_hydrated. No-op at one rank, for an
// open window, and in cd-device mode unless force_host. Collective.
void compop_hydrate_cd(const RunContext& run, RenormBlock& X, bool force_host = false);
// Closes the window of X: the foreign cre, des and S are stubs again where the stores are distributed
// (NaN in the poison audit), and X.cd_hydrated is cleared. Idempotent.
void compop_localize_stores(const RunContext& run, RenormBlock& X);
// With the cre held by rows (cd_rows: sector rows or row tiles): every S-key owner gets its keys' cre (and des)
// whole on the host, sent by the holders of their rows. The comp-S forming reads its own keys' values from the
// host while the cre/des stream has not run yet; the factor lists and the plan built from them borrow these host
// blocks, so they stay until the plan is gone. The perturbative noise reads them there too. `label` names the
// exchange (ledger) and the bytes received (law report). No-op unless X holds its cre by rows. Collective.
void compop_cd_rows_own(const RunContext& run, RenormBlock& X, const char* label = "cd/rows-own");
// Drops what compop_cd_rows_own gathered: the cre and des of X are structure only again. Only after every plan
// built over them is gone.
void compop_cd_rows_drop(RenormBlock& X);
// The doubles of the cre and des that compop_cd_rows_own gathers whole on this rank.
std::size_t cd_rows_owned_doubles(const RunContext& run, const RenormBlock& X);
// A block whose S is held by row tiles (RenormBlock::s_tiles): the S keys of the orbitals orbs whole on their
// S-key owners, gathered from the tiles' holders (the matvec's couplings of the dot's S, the grow's S_p ⊗ a†_p
// and the perturbative noise read them there). An orbital without an S key in X is skipped. Collective.
void compop_s_tiles_own(const RunContext& run, RenormBlock& X, const std::vector<int>& orbs);
// The S keys of the orbitals orbs back to structure only.
void compop_s_tiles_drop(RenormBlock& X, const std::vector<int>& orbs);
// A block whose S keys are whole on their owners: every key held by row tiles from here (RenormBlock::s_tiles),
// cut over max(1, ranks / keys) ranks from its owner on (at least Config::s_split_parts with the split on, at most
// every rank); each owner sends every other holder its windows (warmup/s-tiles), and S holds structure only.
// Collective.
void compop_s_tiles_hold(const RunContext& run, RenormBlock& X);
// A block whose cre are whole on their S-key owners: every cre key held by row tiles from here
// (RenormBlock::cre_tiles), on the holder rule of compop_s_tiles_hold over the block's cre keys; each owner sends
// every other holder its windows (one exchange, `label` in the ledger and the law report), and cre and des hold
// structure only. No-op at one rank and for a block that holds its cre by rows already. Collective.
void compop_cre_tiles_hold(const RunContext& run, RenormBlock& X, const char* label);
// The doubles of the S keys of the orbitals orbs that compop_s_tiles_own gathers whole on this rank.
std::size_t s_tiles_owned_doubles(const RunContext& run, const RenormBlock& X, const std::vector<int>& orbs);
// Whether a run with configuration cfg on `ranks` ranks keeps the distributed cre/des in a device
// region instead of host windows (above one rank unless cfg.cd_device is 0).
bool cd_device_mode(const Config& cfg, int ranks);
// Whether the truncating grow keeps the cre/des values on their S-key owners only (a consumer then
// reads foreign ones through the windows above), for a run in symmetry `rules` on `ranks` ranks. SU2
// keeps them on every rank: its P'/Q' dot extensions and normal-side cross pairs read every one.
bool cd_distributed(const SymmetryRules& rules, int ranks);
// Whether a host run keeps only its own operators, as the device path leaves them: above one rank,
// except the matvec by cells, which reads its column's rows of every operator of its row.
bool host_stores_distributed(const RunContext& run);
// Doubles of the whole cre/des device region of the solve window (L, R): the cre blocks, each des
// riding on its cre slot.
std::size_t compop_cd_region_doubles(const RunContext& run, const RenormBlock* L, const RenormBlock* R);
// Fills the device region cd with the cre of blocks A and B (either may be null): every rank uploads
// the blocks it owns and one sum over the ranks completes the region; each des is registered on its cre
// slot, transposed. The host stores keep their stubs. The sum is started here and completed by
// compop_hydrate_cd_wait. Ends a stream. Collective.
void compop_hydrate_cd_device(const RunContext& run, const RenormBlock* A, const RenormBlock* B, GpuBondCtx& cd);
// The solve window's cre/des region (collective): the whole union of L and R on the device, or --
// when it is large and the config allows (cd_stream) -- only its layout, which the bond's matvec
// streams (compop_cd_stream_run) and from which the grow of grow_src by grow_site keeps its need set.
// True when the layout is kept for streaming.
bool compop_cd_prepare(const RunContext& run,
                       const RenormBlock* L,
                       const RenormBlock* R,
                       const RenormBlock* grow_src,
                       int grow_site,
                       GpuBondCtx& cd);
// The kept layout as the whole region after all (a rolling forming reads its sources every apply);
// the stream ends. Collective.
void compop_cd_stream_full(GpuBondCtx& cd);
void compop_cd_stream_end(); // drops the kept layout and the served mark
// Complete a hydration that compop_hydrate_cd_device issued asynchronously. Must run before the
// region's values are read (the comp-S forming, the matvec plan); a no-op when nothing is pending.
void compop_hydrate_cd_wait();
// A host copy of one device-resident cre/des operator whose store entry is a structure-only stub:
// the values sit in the open device window (compop_hydrate_cd_device). O(M²) per call — how a
// host-side consumer reads single operators without hydrating the K·M² union on the host.
// Single-threaded by contract: the download bounces through one shared pinned staging buffer.
// A caller that needs many operators materializes them in a serial pass before its threads start.
BlockSparseOp compop_cd_fetch_host(const BlockSparseOp& stub);
// The same for a stubbed pair in the A/B device window, and for an operator held by a device
// context (its stash, its parents and both regions).
BlockSparseOp compop_ab_fetch_host(const BlockSparseOp& stub);
BlockSparseOp compop_ctx_fetch_host(const BlockSparseOp& stub, const GpuBondCtx& ctx);

// A grow's A/B operators keyed {family, k0..3}, as the A/B offload writes them to the pager.
using AbOps = std::vector<std::pair<std::array<int, 5>, BlockSparseOp>>;
// Takes A/B operators the projection has completed.
using AbSink = std::function<void(AbOps&&)>;
// The stash cap that stands for the budget (plan_stash_budget).
constexpr std::size_t kStashByBudget = static_cast<std::size_t>(-1);
// Where the grown A/B of a device grow go.
struct GrowAb {
    std::size_t stash_cap = kStashByBudget; // doubles the device stash may take
    const AbSink* sink = nullptr;           // the A/B the stash does not hold, streamed
};
struct KeptS; // algebra/dotblocks.hpp

// The growth of X by site p on the device (grow_renorm_bs_gpu: X ⊗ p, grow_renorm_left_bs_gpu: p ⊗ X),
// projected with C: the result of grow_renorm_bs / grow_renorm_left_bs up to roundoff. All families
// (cre, A, B, S, H) are formed from X's stored operators and projected in one chunked device pass
// (form_project_all_sys/env_gpu). Requires a device, except for an empty C (lossless), which runs the
// dense host grow.
// in_ctx: the device stash of X's A/B from the previous grow, read instead of uploaded.
// out_ctx: receives the stash of the grown A/B, the next grow's in_ctx and the source of this block's
// P/Q forming. It is reset first and stays empty when the A/B do not fit the cap.
// on_sources_done: called after the projection pass, when X's host data are not read any more, so
// that the caller can free X before the grown block is complete. Not called for an empty C.
// form_pq: form P/Q from the grown A/B. With false the block carries no P/Q and the consumer forms
// them at its bond (form_comp_P/Q_gpu).
// ab_spill (the A/B host-offload): when given and the stash holds the grown A/B, they are moved into it
// (key {fam, gi, gj, s, t}; fam 1 = A, 2 = B) and the block keeps stubs under the same operator ids
// (Y.ab_stub is set). The caller writes the spill to disk (AbWriter).
// ab: the cap of the stash in doubles (the default applies plan_stash_budget) and a sink that takes the
// A/B the stash does not hold, operator by operator as the projection completes them. The block then
// keeps stubs (Y.ab_stub).
// s_kept: the matvec's completed S' of this half (KeptS). Above one rank with grow_s_mv = 1 the grown
// S is its projection (project_kept_s) and the grow forms and completes H only; with grow_s_mv = 2 the
// grow takes the old path and compares ([grow-s-check]). Ignored when absent or not valid.
// Above one rank only the owned A/B are formed, S and H are completed across the ranks, and the cre,
// des and S of other ranks are left as stubs where the stores are distributed. Collective.
RenormBlock grow_renorm_bs_gpu(const RunContext& run,
                               const RenormBlock& X,
                               int p,
                               const Integrals& ints,
                               const std::vector<int>& externals,
                               const BlockC& C,
                               const GpuBondCtx* in_ctx = nullptr,
                               GpuBondCtx* out_ctx = nullptr,
                               const std::function<void()>& on_sources_done = {},
                               bool form_pq = true,
                               AbOps* ab_spill = nullptr,
                               const GrowAb& ab = {},
                               const KeptS* s_kept = nullptr);
RenormBlock grow_renorm_left_bs_gpu(const RunContext& run,
                                    const RenormBlock& X,
                                    int p,
                                    const Integrals& ints,
                                    const std::vector<int>& externals,
                                    const BlockC& C,
                                    const GpuBondCtx* in_ctx = nullptr,
                                    GpuBondCtx* out_ctx = nullptr,
                                    const std::function<void()>& on_sources_done = {},
                                    bool form_pq = true,
                                    AbOps* ab_spill = nullptr,
                                    const GrowAb& ab = {},
                                    const KeptS* s_kept = nullptr);

// Apply a truncation C (dim x M) to every operator of an already-built block:
// O -> Cᵀ O C, through dense matrices. An empty C (rows == 0) returns the block unchanged.
RenormBlock truncate_block(const SymmetryRules& rules, const RenormBlock& B, const DenseMatrix& C);

} // namespace compop
