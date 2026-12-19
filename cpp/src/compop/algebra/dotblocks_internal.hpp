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

// Internals shared by the dot-block, recipe and device-forming translation units (algebra, the grows, the
// matvec's comp-S/H forming and SU(2) term list). Not installed — private to cpp/src/compop.
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compop/algebra/dotblocks.hpp"
#include "compop/core/coupled.hpp" // the dot-extended basis of a block
#include "compop/core/site.hpp"    // SiteOperators (recipe signatures)
#include "compop/dist/distribution.hpp"
#include "compop/store/operand.hpp"
#include "compop/store/stack_layout.hpp"

namespace compop {

// --- shared primitives (defined in dotblocks_build.cpp) --------------------------------------

// Block-sparse building blocks of a renormalized block X for the dot-block recursion:
// sector ranges, identity, parity diag, and the elementary site ops a†/a as block-sparse.
// Block-sparse view of a renormalized block: the site-extended identity/parity are built here
// (diagonals, cheap), while the block Hamiltonian and the per-orbital cre/des are referenced — they
// already are block-sparse over the same sector ranges. Copying them instead would duplicate the
// whole cre/des store on every call (gigabytes at production bond dimension, several calls per
// bond). The view therefore must not outlive the block it was built from; every consumer takes it
// as a local of the same scope.
struct BSBlock {
    std::vector<SecRange> secs;
    int M = 0;
    BlockSparseOp IX, PX; // identity, diag((-1)^N) — owned (built from the QN list)
    const BlockSparseOp& H() const { return *Hp; }
    const BlockSparseOp& cre(int l, int s) const { return *crep[l][s]; }
    const BlockSparseOp& des(int l, int s) const { return *desp[l][s]; }
    const BlockSparseOp* Hp = nullptr;
    std::vector<std::array<const BlockSparseOp*, 2>> crep, desp; // [loc][spin]
};
BSBlock bs_block(const RenormBlock& X);

// Local index of global orbital g in X (-1 if absent).
int loc(const RenormBlock& X, int g);

// Exact value-equality of two dot matrices. The dots within one operator's factor list are
// produced by identical matmul()/site-op calls, so factors that share a dot are bit-identical
// — exact equality is the correct, robust merge key (no tolerance needed).
bool dot_eq(const DenseMatrix& a, const DenseMatrix& b);

// Hash index over a shared `dots` pool: id(D) is the index of the dot equal to D by value (dot_eq),
// appended when new, as a linear scan would give it. The hash takes the content with -0.0 as +0.0;
// a builder makes a local index over the pool, re-indexing what earlier builders appended.
struct DotIndex {
    std::vector<DenseMatrix>& dots;
    std::unordered_map<std::uint64_t, std::vector<int>> h;
    explicit DotIndex(std::vector<DenseMatrix>& d) : dots(d) {
        for (int k = 0; k < static_cast<int>(d.size()); ++k)
            h[hash(d[static_cast<std::size_t>(k)])].push_back(k);
    }
    static std::uint64_t hash(const DenseMatrix& D) {
        std::uint64_t x = 1469598103934665603ull
                          ^ (static_cast<std::uint64_t>(D.rows()) << 32 ^ static_cast<std::uint64_t>(D.cols()));
        for (const double v : D.data()) {
            const double z = v + 0.0;
            std::uint64_t b;
            std::memcpy(&b, &z, sizeof b);
            x = (x ^ b) * 1099511628211ull;
        }
        return x;
    }
    int id(const DenseMatrix& D) {
        std::vector<int>& bucket = h[hash(D)];
        for (const int k : bucket)
            if (dot_eq(dots[static_cast<std::size_t>(k)], D))
                return k;
        dots.push_back(D);
        bucket.push_back(static_cast<int>(dots.size()) - 1);
        return static_cast<int>(dots.size()) - 1;
    }
};

// Fill the 16 dot-transfer blocks from the factor list, blk[a,b] += coeff · dot(a,b) · block per
// factor, and drop the factors (the dense grow's form of an operator).
void expand_dot_blocks(DotOp& O);

// Borrow-fac insert (factor mode only): the fac references the stored operator instead of
// copying it. B must outlive the CompH/plan (stored RenormBlock ops, or the build's Y.IX/Y.PX).
void addf_ref(DotOp& O,
              const BlockSparseOp& B,
              const DenseMatrix& D,
              double coeff,
              const std::vector<SecRange>& secs,
              int M);
// The same borrow of an operand with the open (-1)^{N_L} ket scale (Fac::oddL): B·PX ⊗ D.
void addf_ref_oddL(DotOp& O,
                   const BlockSparseOp& B,
                   const DenseMatrix& D,
                   double coeff,
                   const std::vector<SecRange>& secs,
                   int M);

// Structure-only factor insert (zero-weight contribution above one rank, factor mode): find or
// create the fac for dot D and add src's (tr-mapped) block structure as zeros — the blocks a
// zero-weight bs_axpy would create, without the O(M²) work, so the fac stays rank-uniform for
// the order-aligned rank merge.
inline void addf_struct(DotOp& O,
                        const BlockSparseOp& src,
                        const DenseMatrix& D,
                        bool tr,
                        const std::vector<SecRange>& secs,
                        int M) {
    if (O.secs.empty()) {
        O.secs = secs;
        O.M = M;
    }
    for (Fac& f : O.facs)
        if (dot_eq(f.dot, D)) {
            if (f.src) {
                // Resolving a borrow materializes its values — impossible for a shell/stub
                // source (only the diagonal exists on this rank). A borrow on a shell can only
                // carry weight on the entry's owner (where the store is full), so here the
                // structure is all the merge needs.
                if (f.src->shell())
                    bs_axpy_structure(f.block, *f.src, false);
                else
                    bs_axpy(f.block, *f.src, f.coeff);
                f.src = nullptr;
                f.coeff = 1.0;
            }
            bs_axpy_structure(f.block, src, tr);
            return;
        }
    Fac nf;
    nf.dot = D;
    nf.coeff = 1.0;
    bs_axpy_structure(nf.block, src, tr);
    O.facs.push_back(std::move(nf));
}

// O += coeff · kron(block, dot) in dot-transfer-block form: O_{ab} += coeff·dot(a,b)·block,
// accumulated block-sparse (no dense M×M ever formed). Optionally (rec) records the (block,dot)
// factor for the four-operator term list instead of filling blk[16] — see the body.
template <class BlockT>
void addf_impl(DotOp& O,
               BlockT&& B,
               const DenseMatrix& D,
               double coeff,
               bool rec,
               const std::vector<SecRange>& secs,
               int M) {
    if (O.secs.empty()) {
        O.secs = secs;
        O.M = M;
    }
    if (rec) {
        // MPI zero-weight fast path: a non-owned contribution (weight folded to 0 by shwp/shw0)
        // only needs to preserve structure — create the blocks, skip the axpy. Equivalent to
        // bs_axpy(f.block, B, 0.0) but O(nblocks) not O(M²).
        if (coeff == 0.0) {
            addf_struct(O, B, D, /*tr=*/false, secs, M);
            return;
        }
        // Factor mode (build_comp → the matvec): the σ-vector consumes only .facs (the
        // (block,dot) factor list, via the term list and its units). The materialized dot-transfer blocks
        // blk[16] are never read on this path, so skip the bs_axpy that fills them — it is
        // the bulk of build_comp and also the bulk of its host RAM. blk[16] is built only in
        // block mode (rec=false: grow_renorm/project + the warm-up materialize path).
        //
        // Consolidate on insert: merge into the existing factor that shares this dot —
        // O_{·} = (Σ_k c_k·B_k) ⊗ D — instead of appending a fresh factor per term, so .facs
        // stays at O(distinct dots). Bit-exactness: factors arrive in a fixed order (each
        // operator is filled by a single thread), so the first-seen-dot ordering and per-dot
        // accumulation are stable. coeff is folded into the block (stored coeff stays 1.0).
        // (No CProfScope here — addf runs inside the OpenMP-parallel construction loops, so a
        // cprof map write would race; the single-threaded region scopes attribute this cost.)
        for (Fac& f : O.facs)
            if (dot_eq(f.dot, D)) {
                if (f.src) {
                    // Dot collision with a borrow-fac (addf_ref): never hit by construction — the
                    // trivial dots (Idot/oP) are disjoint from every reduction dot. Defensive:
                    // materialize the borrow, then accumulate as usual.
                    bs_axpy(f.block, *f.src, f.coeff);
                    f.src = nullptr;
                    f.coeff = 1.0;
                }
                bs_axpy(f.block, B, coeff);
                return;
            }
        Fac nf;
        nf.dot = D;
        nf.coeff = 1.0;
        bs_axpy(nf.block, B, coeff); // nf.block = coeff·B (accumulates into the empty block)
        O.facs.push_back(std::move(nf));
        return;
    }
    // Block mode (U(1) only, see DotOp): O_{ab} += coeff·D(a,b)·B, one scalar per dot transition.
    // A zero-weighted contribution (another rank's) adds nothing to a fold the ranks complete by a
    // sum, and its operator may be a stub without values.
    if (coeff == 0.0)
        return;
    for (int a = 0; a < DotOp::kDots; ++a)
        for (int b = 0; b < DotOp::kDots; ++b) {
            const double d = D(a, b);
            if (d == 0.0)
                continue;
            bs_axpy(O.blk[DotOp::slot(a, b)], B, coeff * d);
        }
}

// --- GPU-forming shared helpers ---------------------------------------------------------------

// FNV-1a hash of a small int array for the unordered lookup tables of the device forming and
// projection. The tables assign indices in first-seen order, so the hash does not affect any result
// (the same GEMM and reduction arrays reach the device).
struct ArrayHash {
    template <std::size_t N>
    std::size_t operator()(const std::array<int, N>& a) const {
        std::size_t h = 1469598103934665603ull; // FNV offset basis
        for (int v : a) {
            h ^= static_cast<std::size_t>(static_cast<unsigned int>(v));
            h *= 1099511628211ull; // FNV prime
        }
        return h;
    }
};

// Dedup operator blocks by data ptr into a resident op pool (single copy each).
struct OpPool {
    std::unordered_map<const double*, int> idx;
    std::vector<OperandHandle> ops;
    int add(const DenseMatrix& m) { return add_ptr(m.data().data(), static_cast<int>(m.data().size())); }
    // Block x of op.
    int add(const BlockSparseOp& op, int x) {
        const DenseMatrix& m = op.blk[static_cast<std::size_t>(x)];
        return add_ptr(m.data().data(), static_cast<int>(m.data().size()), false, operand_id(op, x));
    }
    // Register a raw (sub-)pointer + length — for gathering a contiguous row slice of a source block
    // (the wastack row-chunking) without materializing the slice. Deduped by pointer like add(); a
    // full-block slice (offset 0, full length) yields the block's own pointer, so it still matches a
    // ctx-resident copy. stub: the host buffer holds only the block's diagonal (sz is the full block).
    // id: the block the pointer is in, off: the slice's first element in it.
    int add_ptr(const double* p, int sz, bool stub = false, const OperandId& id = {}, long off = 0) {
        auto it = idx.find(p);
        if (it != idx.end())
            return it->second;
        const int i = static_cast<int>(ops.size());
        idx.emplace(p, i);
        ops.push_back({p, sz, stub, id, off});
        return i;
    }
};

// The GEMMs of the forming's column paths for the profile: col_gemm_count adds one GEMM of m·n
// outputs and depth k of the P/Q (pq) or the comp-S forming (<family>/col-gflop, col-gmn,
// col-calls), col_gemm_time adds the device time of the closed spans (gpu_span_seconds) under
// `name`. Only with the profile on.
void col_gemm_count(bool pq, double mn, double k);
void col_gemm_time(const char* name);

// One row slice of the forming's column paths: rows [r0, r1) of op(block x of src), its transpose
// when tr, rows × cols in that orientation, scaled by w and added at dst + at.
struct RowSlice {
    const BlockSparseOp* src;
    int x;
    bool tr;
    int r0, r1;
    long rows, cols;
    double w;
    long at;
};
// Add the row slices into the device buffer dst (comp_pq_forming.cpp), each into its own range: the
// sources resolved on the device through ctx and the run's regions, uploaded otherwise (gpu_pack_slices).
void pack_row_slices(const std::vector<RowSlice>& todo, double* dst, const GpuBondCtx* ctx);

// --- forming recipes (defined in recipes_u1.cpp; consumed by the GPU and host grows, the matvec's
// complementary factor lists and the comp-S/H device forming) ---

// One recorded factor contribution for a family operator (cre/A/B/S/H/P/Q): reduce `src` (transposed
// for an A^T term) into the output operator `key` — the family key: {i,s,0,0} for cre/S,
// {i,j,s,t} for A/B/P/Q, {0,0,0,0} for the single H — at dot-id `did`, with weight w. parBra/parKet
// fold the sys-order block parity (bx.PX = diag((-1)^N), sector-constant) into the weight per
// sector block: bs_diag_mul_left(PX,·) scales rows by parity(src.bra), _right(·,PX) scales cols
// by parity(src.ket); with a transpose the post-transpose bra is src.ket. The env order needs neither
// flag. src is a stored block-sparse op (alive through the reduction).
struct SContrib {
    std::array<int, 4> key;
    int did;
    const BlockSparseOp* src;
    double w;
    bool tr, parBra, parKet;
    int family = 0; // recipe_code of the output family — disambiguates keys in the unified fused call
                    // (S {i,s,0,0} would collide with A {i,0,0,0}); ignored by reduce_facs_gpu
                    // (single-family).
    // Spin ranks (doubled) of the source block operator, the dot operator and their coupled
    // product — the labels the SU(2) recoupling scalar of each (source block, dot transition) →
    // output block GEMM is computed from (SymmetryRules::block_dot). All 0 in U1 mode.
    int two_k_src = 0, two_k_dot = 0, two_k_out = 0;
    // The hermitian partner of a rank-0 cross term is the literal transpose of the assembled term:
    // the effective block operator (adjoint if `tr`, parities applied) and the parity-included dot
    // plainly transposed, and the recoupling scalar evaluated with the bra/ket roles of the
    // untransposed term.
    bool hc_pair = false;
    // The contribution is a stored operator on its own (X's P/Q on the identity dot): the factor-list
    // reducer borrows it instead of forming it. The device grow treats it as any contribution.
    bool borrow = false;
    // Set when an owner split zeroed w on this rank (the factor is completed over the ranks after
    // the reduction): its weight before.
    bool zeroed = false;
    double w_owned = 0.0;
};

// --- SU(2) growth recipes (recipes_su2.cpp): the same SContrib, ranks set, spatial coupling order ---
// The normal operators of the grown block: cre for every orbital, A^k/B^k for every canonical pair
// (i <= j), keys (i, j, 2k, 0) / (i, 0). Families: cre, A, B (SContrib::family, recipe_code).
// with_pairs = false emits cre only (a consumer that reads no A^k/B^k of this side).
void comp_normal_recipe_su2(const RenormBlock& X,
                            int p,
                            const BSBlock& bx,
                            bool sysSide,
                            std::vector<SContrib>& recipe,
                            std::vector<DenseMatrix>& dots,
                            bool with_pairs = true);

// The Hamiltonian of the grown block: H_X ⊗ 1 + 1 ⊗ h_p + the cross terms of the bipartition
// X | p — Σ_i [a†_i ⊗ S'_i(p)]⁰, [S'_p(X) ⊗ a†_p]⁰, Σ_ij Σ_k [A^k_ij ⊗ P'^k_ij(p)]⁰ and
// [B^k_ij ⊗ Q'^k_ij(p)]⁰ over all ordered pairs, every term plus its literal transpose, all
// with the scalar 1 (the Hamiltonian scalars are folded into the complementary tensors).
// Family 4, key (0,0,0,0).
void comp_H_recipe_su2(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const BSBlock& bx,
                       bool sysSide,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots);

// The complementary S of the grown block for every external orbital i: S'_i(X ⊗ p) as the recursion
// over X's stored S'_i, the site's own S'_i(p), and the cross terms of Σ_jkl (ij|kl) n_kl ~a_j with
// one to two indices on p — each in its spin-rank channels with the weights the oracle fitted
// (tests/data/su2_ref/su2_recipe_coeffs.json; they differ by side on the rank-1 channels of the
// terms whose X-side product is coupled). Family 3, keys (i, 0, 0, 0).
void comp_S_recipe_su2(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const std::vector<int>& externals,
                       const BSBlock& bx,
                       bool sysSide,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots);

// The contributions of one stored class of X (kind A, B or Cre; s, t) under one dot, orientation and
// parity in class form: output key c gains Σ_m W[m + members·c] · op(member m) ⊗ dot. members are
// the store keys of the class's operators (a cre: (orbital, 0, spin, 0)), keys the output keys; both
// rank-uniform. owner_key: slot 3 of an output key is the owner of the members summed into it.
// cre_owner: the rank that forms a cre group's factors (-1: every rank, the class being complete on
// every rank).
struct SGroup {
    OpKind kind = OpKind::A;
    int s = 0, t = 0;
    int did = 0;
    bool tr = false, parBra = false, parKet = false, hc_pair = false;
    bool owner_key = false;
    int cre_owner = -1;
    int family = 0;
    int two_k_src = 0, two_k_dot = 0, two_k_out = 0;
    std::vector<std::array<int, 4>> members;
    std::vector<std::array<int, 4>> keys;
    std::vector<double> W; // members × keys, column-major
};

// comp_S_recipe_su2 with the A/B cross terms in class form: those go to groups, the rest to recipe.
void comp_S_groups_su2(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const std::vector<int>& externals,
                       const BSBlock& bx,
                       bool sysSide,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots,
                       std::vector<SGroup>& groups);

// comp_H_recipe_su2 with the pair sums Σ_ij [A^k_ij ⊗ P'^k_ij(p)]⁰ and [B^k_ij ⊗ Q'^k_ij(p)]⁰ in class
// form: one group per class, transpose and partner (key (0,0,0,0)), the rest to recipe.
void comp_H_groups_su2(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const BSBlock& bx,
                       bool sysSide,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots,
                       std::vector<SGroup>& groups);

// The contributions of groups, appended to recipe in group order (members of X's stores that are
// absent and zero weights left out).
void expand_groups(const RenormBlock& X, const std::vector<SGroup>& groups, std::vector<SContrib>& recipe);

// The complementary P'^k / Q'^k of the grown block for external i, j (the recursion over X's stored P'/Q'):
// X's own operator extended by the identity, the site's own on the identity of X, and the cross
// pairs with one index on p in their rank channels — weights fitted per side and rank
// (tests/data/su2_ref/su2_recipe_coeffs.json). Families P = 5, Q = 6; keys (i, j, 2k, 0), base-only i <= j.
// X's own P'^k/Q'^k are read from P and Q (default: X's stores) when they hold any, else expanded
// from X's A^k/B^k. one_leg: the cross pairs with one index on p are left out of P'/Q' and given
// instead as the one-leg factors of the matvec, family kLegCode, keys (l, type, 2k, 0) with weight
// 1: type 0 ~a_l(X) ⊗ ~a_p, 1 ~a_l(X) ⊗ a†_p, 2 a†_l(X) ⊗ ~a_p, for every l of X. groups (without
// one_leg): the cross pairs in class form over X's cre class instead, one group per type and rank.
void comp_PQ_recipe_su2(const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const BSBlock& bx,
                        bool sysSide,
                        std::vector<SContrib>& recipe,
                        std::vector<DenseMatrix>& dots,
                        const OpStore<std::array<int, 4>>* P = nullptr,
                        const OpStore<std::array<int, 4>>* Q = nullptr,
                        bool one_leg = false,
                        std::vector<SGroup>* groups = nullptr);

// The recipe code of the one-leg factors of the SU(2) pair coupling (outside the grow's families).
inline constexpr int kLegCode = 7;

// The weights of the one-leg parts of P'^k_ij (type 0) and Q'^k_ij (types 1, 2) for the orbital l of
// X, the site p and the side of X (see comp_PQ_recipe_su2): P'^k_ij ⊃ w[0] ~a_l ⊗ ~a_p,
// Q'^k_ij ⊃ w[1] ~a_l ⊗ a†_p + w[2] a†_l ⊗ ~a_p.
std::array<double, 3> pq_leg_weights_su2(const Integrals& ints, int i, int j, int k, int l, int p, bool sysSide);

// The complementary-S forming recipe, env/sys dot order. Env order: the JW parity lives
// in the 4×4 dot → pure reduction (one transpose flag for X.A^T). Sys order: the dot folds the JW
// block parity via bs_diag_mul(PX,·) — sector-constant ±1 folded into the weight (parBra/parKet).
// `bx` must outlive the recipe (it holds the srcs).
void comp_S_recipe_env(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const std::vector<int>& externals,
                       const BSBlock& bx,
                       const SiteOperators& so,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots);
void comp_S_recipe_sys(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const std::vector<int>& externals,
                       const BSBlock& bx,
                       const SiteOperators& so,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots);
// comp_S_recipe_sys (sysSide) or comp_S_recipe_env with the A/B cross terms in class form: those go
// to groups (one per class, dot, orientation, parities and key spin), the rest to recipe.
void comp_S_groups_u1(const RenormBlock& X,
                      int p,
                      const Integrals& ints,
                      const std::vector<int>& externals,
                      const BSBlock& bx,
                      const SiteOperators& so,
                      bool sysSide,
                      std::vector<SContrib>& recipe,
                      std::vector<DenseMatrix>& dots,
                      std::vector<SGroup>& groups);

// A cross term of a complementary P/Q with one summed index on the site p and the other, g, in X:
// pair key {i, j, s, t}, term class (0, 1: P; 3, 4: Q), g, the spins u (on X) and v (on p), weight.
// Class 0 is a_gu(X) with a_v(p) right of the block parity, 1 a_gu(X) with a_v(p) left of it,
// 3 a_gu(X) with a†_v(p) left of it, 4 a†_gu(X) with a_v(p) right of it (comp_PQ_recipe_env).
struct PQLeg {
    std::array<int, 4> key;
    int cls, g, u, v;
    double w;
};
// The one-leg cross terms taken out of the complementary P/Q: those of the pairs without an index
// on `site` (the others stay in their P/Q).
struct PQLegs {
    int site = -1;
    std::vector<PQLeg> terms;
};

// The complementary P/Q forming recipe, env/sys dot order: for every external pair (base-only, P for
// μ_i < μ_j, Q for μ_i ≤ μ_j with μ = 2·orb + spin; above one rank this rank's pairs, with the matvec
// by cells those of its grid row) X's own P/Q on the identity dot (a borrow) and the cross terms with
// one or two summed indices on the site p. With `legs` the cross terms with one index on p go there
// instead of the recipe (the one-leg regroup of the U(1) matvec), but for the pairs on legs->site.
// Families P = 5, Q = 6; keys {i, j, s, t}. `bx` must outlive the recipe.
void comp_PQ_recipe_env(const Distribution& dist,
                        const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const BSBlock& bx,
                        const SiteOperators& so,
                        std::vector<SContrib>& recipe,
                        std::vector<DenseMatrix>& dots,
                        PQLegs* legs = nullptr);
void comp_PQ_recipe_sys(const Distribution& dist,
                        const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const BSBlock& bx,
                        const SiteOperators& so,
                        std::vector<SContrib>& recipe,
                        std::vector<DenseMatrix>& dots,
                        PQLegs* legs = nullptr);

// The folded block Hamiltonian H forming recipe (keep_h_fold=true), env/sys dot order: the centre-site h,
// the renormalized block H and the block-site coupling. Family 4, key {0,0,0,0}.
void comp_H_recipe_env(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const BSBlock& bx,
                       const SiteOperators& so,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots);
void comp_H_recipe_sys(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const BSBlock& bx,
                       const SiteOperators& so,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots);

// The normal families' forming recipe (cre = 0, A = 1, B = 2), env/sys dot order: the dot-extension of
// X's stored operators by the site p, one contribution per key, base-only A/B.
void comp_normal_recipe_env(const RenormBlock& X,
                            int p,
                            const BSBlock& bx,
                            const SiteOperators& so,
                            std::vector<SContrib>& recipe,
                            std::vector<DenseMatrix>& dots);
void comp_normal_recipe_sys(const RenormBlock& X,
                            int p,
                            const BSBlock& bx,
                            const SiteOperators& so,
                            std::vector<SContrib>& recipe,
                            std::vector<DenseMatrix>& dots);

// Multi-rank owner filter for the S/H recipe: a 2-index (A/B)-sourced contribution
// belongs to its pair's owner rank, a replicated-sourced one to rank 0 — so every contribution is
// summed exactly once across ranks and the device forming produces a per-rank partial S/H
// (completed by a rank merge / device reduce). No-op at 1 rank. Sources matched by address against
// X's stored A/B.
//   zero_weight=false (grow): drop the non-owned contributions. Valid where the result is projected
//     (Cᵀ·S·C — C is rank-identical), which uniformizes the block structure regardless of which
//     partial blocks each rank formed.
//   zero_weight=true (matvec): keep every contribution but zero the non-owned weights. The raw
//     (unprojected) comp-S needs a rank-uniform block structure for the flat merge — the replicated
//     X.S base term (kept, w=0 off rank 0) lays down the full structure on every rank, values stay
//     owner-partial.
// The owners come from `dist`.
void filter_sh_recipe(const Distribution& dist,
                      std::vector<SContrib>& recipe,
                      const RenormBlock& X,
                      bool zero_weight = false);
// Drop the A/B/P/Q outputs whose pair another rank owns (Distribution::pair_owner of the output's
// sites): a rank then forms and projects only its own share of the 2-index operators. No-op at one
// rank.
void filter_pair_outputs(const Distribution& dist, const SymmetryRules& rules, std::vector<SContrib>& recipe);
// The rank that forms an S/H contribution under filter_sh_recipe: the owner of its source when the
// source is a stored operator of X, else the owner of the replicated sources.
int sh_contrib_owner(const Distribution& dist, const SContrib& c, const RenormBlock& X);
// The same for a contribution with source src.
int sh_source_owner(const Distribution& dist, const BlockSparseOp& src, const RenormBlock& X);

// The growth recipe of the block X grown by the site p (sysSide: p last, else p first) in the run's
// symmetry: the normal cre/A/B, the complementary S for every external orbital and the folded H, the
// S/H contributions owner-filtered across ranks (filter_sh_recipe, dropping). h_only: the H
// contributions alone. groups: the S cross terms over X's A/B classes there (comp_S_groups_su2,
// comp_S_groups_u1), unfiltered: a rank reads the members it holds. `bx` must outlive the recipe.
void comp_grow_recipe(const RunContext& run,
                      const RenormBlock& X,
                      int p,
                      const Integrals& ints,
                      const std::vector<int>& externals,
                      const BSBlock& bx,
                      bool sysSide,
                      std::vector<SContrib>& recipe,
                      std::vector<DenseMatrix>& dots,
                      bool h_only = false,
                      std::vector<SGroup>* groups = nullptr);

// The output operator of a recipe contribution: (family, key).
using RecipeKey = std::pair<int, std::array<int, 4>>;

// The factor lists of a recipe, keyed (family, key), in either symmetry. The contributions of an
// output operator merge into one factor per (dot, ranks, partner class), (Σ_k w_k B_k) ⊗ D, the
// factors in the order of first appearance. A borrow contribution is a factor of its own that
// references its stored operator; in SU(2) mode so is a factor of a single trivial contribution
// (weight 1, no transpose, parity or partner). Every other factor is formed, per block
// Σ w · scale · op(src) in recipe order (FormEntry): op(src) the stored block or its transpose
// (adjoint, partner), w the weight with the sector parities of the stored block, scale the
// adjoint's per-block scale.
// Without `shells` the factor is materialized on the host (form_block_host); `forms` may receive
// the reductions as well. With `shells` it is a compact shell (block structure and block
// diagonals) whose values the device forms from the reductions per block in `forms` (keyed by
// the block's data pointer). A zero weight adds the block to the structure and never reads the
// source. `live` (per block sector) restricts the formed blocks to those between live sectors.
std::map<RecipeKey, DotOp> reduce_recipe(const SymmetryRules& rules,
                                         const std::vector<SContrib>& recipe,
                                         const std::vector<DenseMatrix>& dots,
                                         const std::vector<SecRange>& secs,
                                         int M,
                                         bool shells = false,
                                         FormingEntries* forms = nullptr,
                                         const std::vector<char>* live = nullptr);

// The materialized reduce_recipe, every output operator handed to `take` as soon as it is formed,
// with the dot id of each factor. `take` runs once per operator, on several threads at once.
void reduce_recipe_each(const SymmetryRules& rules,
                        const std::vector<SContrib>& recipe,
                        const std::vector<DenseMatrix>& dots,
                        const std::vector<SecRange>& secs,
                        int M,
                        const std::function<void(const RecipeKey&, DotOp&, const std::vector<int>&)>& take);

// A stacked class on the device: the address of its member 0 and its layout.
struct ClassView {
    const double* base = nullptr;
    const StackClass* cls = nullptr;
};

// The factors of class groups (the shells of reduce_recipe, formed from the stacked classes): per
// group and key column one factor per owner of the members with a nonzero weight, owners
// ascending. The factor of this rank (me) holds the blocks of its members (between live sectors),
// each formed by one class entry over the class from class_of with the members' weights in
// forms.wcls; another owner's factor holds no blocks (that owner applies it). Factors in group,
// key and owner order, each with its output operator (family, key).
std::vector<std::pair<RecipeKey, Fac>> reduce_groups(const SymmetryRules& rules,
                                                     const std::vector<SGroup>& groups,
                                                     const std::vector<DenseMatrix>& dots,
                                                     const RenormBlock& X,
                                                     const std::vector<SecRange>& secs,
                                                     const std::vector<char>* live,
                                                     const std::function<ClassView(const SGroup&)>& class_of,
                                                     const std::function<int(const BlockSparseOp&)>& owner_of,
                                                     int me,
                                                     FormingEntries& forms);

// The host forming of one block: out = Σ_e w_e · (scale_e · op(src_e)) over the entries in order,
// the first written and the others added. out keeps its shape and is zero without entries.
void form_block_host(DenseMatrix& out, const std::vector<FormEntry>& es);

// The complementary S of the block X grown by the site p (sysSide: p last) as factor lists, keyed
// {i, s} for every external orbital: comp_S_recipe_* reduced by reduce_recipe. Above one rank the
// contributions this rank does not own keep their structure at zero weight (filter_sh_recipe), so a
// rank merge completes S. `bx` must outlive the factors while `forms` is in use.
std::map<std::array<int, 2>, DotOp> comp_S_facs(const RunContext& run,
                                                const RenormBlock& X,
                                                int p,
                                                const Integrals& ints,
                                                const std::vector<int>& externals,
                                                const BSBlock& bx,
                                                bool sysSide,
                                                bool shells,
                                                FormingEntries* forms);

// The complementary P/Q of the block X grown by the site p as factor lists: comp_PQ_recipe_* reduced
// by reduce_recipe. Every canonical external pair has an entry; above one rank another rank's
// pairs stay empty.
struct CompPQFacs {
    std::map<std::array<int, 4>, DotOp> P, Q;
};
CompPQFacs comp_PQ_facs(const RunContext& run,
                        const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const BSBlock& bx,
                        bool sysSide,
                        bool shells,
                        FormingEntries* forms,
                        PQLegs* legs = nullptr);

// The fused device forming + projection of a recipe (grow_gpu.cpp) for a caller that builds its own
// recipe: every family formed from the stored operators and projected with C in one chunked
// device-resident pass, the recoupling scalar of each chain on its reduction, as the grow's. Above
// one rank this rank keeps its own A/B/P/Q outputs only, and the S/H outputs are completed by the
// device slabs into `shd` when given. Returns the projected operators keyed {family, k0..3}.
// Requires a device.
std::map<std::array<int, 5>, BlockSparseOp> form_project_facs_gpu(const RunContext& run,
                                                                  const std::vector<SContrib>& recipe,
                                                                  const std::vector<DenseMatrix>& dots,
                                                                  const std::vector<SecRange>& secs,
                                                                  const BlockC& C,
                                                                  ShDevice* shd = nullptr);

// The host executor of a recipe (grow_host.cpp): every output operator materialized by
// reduce_recipe and projected with C, U(1) through its dot-transfer blocks (factors in ascending
// dot id) and trunc_dot_bs, SU(2) by trunc_dot_facs_su2. Returns the projected operators keyed
// {family, k0..3}, one per distinct key of the recipe, on every rank. Same result as the device
// executor up to roundoff.
std::map<std::array<int, 5>, BlockSparseOp> form_and_project_facs_host(const SymmetryRules& rules,
                                                                       const std::vector<SContrib>& recipe,
                                                                       const std::vector<DenseMatrix>& dots,
                                                                       const std::vector<SecRange>& secs,
                                                                       const BlockC& C);

} // namespace compop
