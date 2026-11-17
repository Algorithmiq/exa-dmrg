// Internals shared by the dot-block, recipe and device-forming translation units (algebra, the grows, the
// matvec's comp-S/H forming and SU(2) term list). Not installed — private to src/compop.
#pragma once

#include <array>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "compop/algebra/dotblocks.hpp"
#include "compop/core/coupled.hpp" // dot_pair / n_dot_states — the centre-site index space
#include "compop/core/site.hpp"    // SiteOperators (recipe signatures)

namespace compop {

// --- shared primitives (defined in dotblocks_build.cpp) --------------------------------------

// Block-sparse building blocks of a renormalized block X for the dot-block recursion:
// sector ranges, identity, parity diag, and the elementary site ops a†/a as block-sparse.
// Block-sparse VIEW of a renormalized block: the site-extended identity/parity are built here
// (diagonals, cheap), while the block Hamiltonian and the per-orbital cre/des are REFERENCED — they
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
// produced by identical matmul()/site-op calls, so factors that share a dot are BIT-identical
// — exact equality is the correct, robust merge key (no tolerance needed).
bool dot_eq(const DenseMatrix& a, const DenseMatrix& b);

// Borrow-fac insert (factor mode only): the fac REFERENCES the stored operator instead of
// copying it. B must outlive the CompH/plan (stored RenormBlock ops, or the build's Y.IX/Y.PX).
void addf_ref(DotOp& O,
              const BlockSparseOp& B,
              const DenseMatrix& D,
              double coeff,
              const std::vector<SecRange>& secs,
              int M);

// Shell contribution WITHOUT materializing the operand: structure = src's (bra,ket) (swapped
// when transposed); diagonal += coeff · sign(sector) · diag(src). See dotblocks_build.cpp.
void addf_shell(DotOp& O,
                const BlockSparseOp& src,
                const DenseMatrix& D,
                double coeff,
                bool transpose,
                bool netpar,
                const std::vector<SecRange>& secs,
                int M);

// O += coeff · kron(block, dot) in dot-transfer-block form: O_{ab} += coeff·dot(a,b)·block,
// accumulated BLOCK-SPARSE (no dense M×M ever formed). Optionally (rec) records the (block,dot)
// factor for the four-operator term list instead of filling blk[16] — see the body.
// Structure-only factor insert (MPI zero-weight fast path, factor/rec mode): find-or-create the
// fac for dot D and add src's (tr-mapped) block STRUCTURE as zeros — the blocks a zero-weight
// bs_axpy would create, but without the O(M²) transpose/parity/axpy. Byte-for-byte the fac
// layout addf_impl(coeff=0) / adds(coeff=0) would leave, so the fac stays rank-uniform for the
// flat cross-rank merge while a non-owned S contribution costs ~nothing. Non-shell only (the
// distributed S is materialized at np>1; shell ops keep the shell path).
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
        // bs_axpy(f.block, B, 0.0) but O(nblocks) not O(M²). Shell ops keep their own path.
        if (coeff == 0.0 && !O.shell_mode) {
            addf_struct(O, B, D, /*tr=*/false, secs, M);
            return;
        }
        // Factor mode (build_comp → the matvec): the σ-vector consumes ONLY .facs (the
        // (block,dot) factor list, via h.mu / Terms). The materialized dot-transfer blocks
        // blk[16] are never read on this path, so skip the bs_axpy that fills them — it is
        // the bulk of build_comp and also the bulk of its host RAM. blk[16] is built only in
        // block mode (rec=false: grow_renorm/project + the warm-up materialize path).
        //
        // CONSOLIDATE ON INSERT: merge into the existing factor that shares this dot —
        // O_{·} = (Σ_k c_k·B_k) ⊗ D — instead of appending a fresh factor per term. The
        // complementary P/Q accumulate ~k factors and S accumulates ~k² that differ ONLY in the
        // block while sharing the dot; collapsing on insert keeps .facs at O(distinct dots)=O(K²)
        // throughout, so an inflated O(K³) pre-consolidation factor list is never materialized
        // (freed-but-allocator-retained transients of that size would dominate the per-bond host
        // RAM). Bit-exactness: factors arrive in a fixed order (each operator is filled by a
        // single thread), so the first-seen-dot ordering and per-dot accumulation are stable.
        // coeff is folded into the block (stored coeff stays 1.0).
        // (No CProfScope here — addf runs inside the OpenMP-parallel construction loops, so a
        // cprof map write would race; the single-threaded region scopes attribute this cost.)
        for (Fac& f : O.facs)
            if (dot_eq(f.dot, D)) {
                if (f.src) {
                    // Dot collision with a borrow-fac (addf_ref): never hit by construction — the
                    // trivial dots (Idot/oP) are disjoint from every reduction dot. Defensive:
                    // materialize the borrow (full data, NOT shell — a materialized fac is an
                    // upload, no forming recipe targets it), then accumulate as usual.
                    bs_axpy(f.block, *f.src, f.coeff);
                    f.src = nullptr;
                    f.coeff = 1.0;
                }
                if (O.shell_mode)
                    bs_axpy_shell(f.block, B, coeff); // shape + diagonal; GPU forms the rest
                else
                    bs_axpy(f.block, B, coeff);
                return;
            }
        Fac nf;
        nf.dot = D;
        nf.coeff = 1.0;
        if (O.shell_mode)
            bs_axpy_shell(nf.block, B, coeff);
        else
            bs_axpy(nf.block, B, coeff); // nf.block = coeff·B (accumulates into the empty block)
        O.facs.push_back(std::move(nf));
        return;
    }
    // Block mode: O_{ab} += coeff·D(a,b)·B, one scalar per dot transition. In SU(2) mode the
    // output is indexed by the COUPLED sector, which (block sector, dot) does not determine, and
    // every (block sector pair, coupled sector pair) block carries its own recoupling scalar
    // (block_dot_factor) — a different output structure, not a different weight.
    if (sym_mode() == SymMode::SU2)
        throw std::runtime_error("compop: the dot-transfer block build "
                                 + std::string("is not available in SU(2) mode yet"));
    for (int a = 0; a < n_dot_states(); ++a)
        for (int b = 0; b < n_dot_states(); ++b) {
            const double d = D(a, b);
            if (d == 0.0)
                continue;
            bs_axpy(O.blk[dot_pair(a, b)], B, coeff * d);
        }
}

// --- GPU-forming shared helpers ---------------------------------------------------------------

// FNV-1a hash for small int arrays — lets the per-block dedup tables in the GPU forming/
// projection path use unordered_map (O(1)) instead of std::map (O(log n) tree, a dominant grow
// host cost at large K). Pure lookup tables: the assigned indices depend only on first-seen
// (insertion) order, which the unchanged loops fix → bit-identical to a std::map version
// (the same GEMM/reduction arrays reach the GPU).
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
    std::vector<const double*> data;
    std::vector<int> size;
    int add(const DenseMatrix& m) { return add_ptr(m.data().data(), static_cast<int>(m.data().size())); }
    // Register a raw (sub-)pointer + length — for gathering a contiguous ROW SLICE of a source block
    // (the wastack row-chunking) without materializing the slice. Deduped by pointer like add(); a
    // full-block slice (offset 0, full length) yields the block's own pointer, so it still matches a
    // ctx-resident copy.
    int add_ptr(const double* p, int sz) {
        auto it = idx.find(p);
        if (it != idx.end())
            return it->second;
        const int i = static_cast<int>(data.size());
        idx.emplace(p, i);
        data.push_back(p);
        size.push_back(sz);
        return i;
    }
};

// --- forming recipes (defined in recipes_u1.cpp; consumed by the GPU and host grows, the comp-S/H
// forming and comp_forming_match.cpp) ---

// One recorded factor contribution for a family operator (cre/A/B/S/H): reduce `src` (transposed
// for an A^T term) into the output operator `key` — the family key: {i,s,0,0} for cre/S,
// {i,j,s,t} for A/B, {0,0,0,0} for the single H — at dot-id `did`, with weight w. parBra/parKet
// fold the SYS-order block parity (bx.PX = diag((-1)^N), sector-constant) into the weight per
// sector block: bs_diag_mul_left(PX,·) scales rows by parity(src.bra), _right(·,PX) scales cols
// by parity(src.ket); with a transpose the post-transpose bra is src.ket. ENV order needs neither
// flag. src is a stored block-sparse op (alive through the reduction).
struct SContrib {
    std::array<int, 4> key;
    int did;
    const BlockSparseOp* src;
    double w;
    bool tr, parBra, parKet;
    int family = 0; // operator family (cre=0, A=1, B=2, S=3, H=4) — disambiguates keys in the
                    // UNIFIED fused call (S {i,s,0,0} would collide with A {i,0,0,0}); ignored by
                    // reduce_facs_gpu (single-family).
    // Spin ranks (doubled) of the source block operator, the dot operator and their coupled
    // product — the labels the SU(2) recoupling scalar of each (source block, dot transition) →
    // output block GEMM is computed from (block_dot_factor, coupled.hpp). All 0 in U1 mode.
    int two_k_src = 0, two_k_dot = 0, two_k_out = 0;
    // The hermitian partner of a rank-0 cross term is the LITERAL transpose of the assembled term:
    // the effective block operator (adjoint if `tr`, parities applied) and the parity-included dot
    // plainly transposed, and the recoupling scalar evaluated with the bra/ket roles of the
    // untransposed term.
    bool hc_pair = false;
};

// --- SU(2) growth recipes (recipes_su2.cpp): the same SContrib, ranks set, spatial coupling order ---
// The normal operators of the grown block: cre for every orbital, A^k/B^k for every canonical pair
// (i <= j), keys (i, j, 2k, 0) / (i, 0). Families: cre = 0, A = 1, B = 2 (SContrib::family).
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

// The complementary P'^k / Q'^k of the grown block for external i, j (the recursion, mode A):
// X's own operator extended by the identity, the site's own on the identity of X, and the cross
// pairs with one index on p in their rank channels — weights fitted per side and rank
// (ref/su2_recipe_coeffs.json). Families P = 5, Q = 6; keys (i, j, 2k, 0), base-only i <= j.
void comp_PQ_recipe_su2(const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const BSBlock& bx,
                        bool sysSide,
                        std::vector<SContrib>& recipe,
                        std::vector<DenseMatrix>& dots);

// The factor lists of an SU(2) recipe. Contributions merge by (family, key, dot, ranks, partner
// class); a merged factor of a single trivial contribution BORROWS its stored operator. With
// `forms` set, every other factor is a compact SHELL (structure + block diagonals) and `forms`
// receives, per shell block (its data pointer), the weighted reductions of stored blocks that
// produce it (the device forming); otherwise it is materialized on the host. With `stacks` set
// instead, the shells' forming goes there as stacked GEMMs (SU2StackForm), one per factor class
// and sector pair. `live` (per block sector) restricts the shells to the blocks between live
// sectors — those a wavefunction can reach; the others are never read.
std::map<std::pair<int, std::array<int, 4>>, DotOp> reduce_recipe_su2(
    const std::vector<SContrib>& recipe,
    const std::vector<DenseMatrix>& dots,
    const BSBlock& bx,
    std::map<const double*, std::vector<SU2FormEntry>>* forms = nullptr,
    std::vector<SU2StackForm>* stacks = nullptr,
    const std::vector<char>* live = nullptr);

// The complementary-S forming recipe (Eq. 24), env/sys dot order. Env order: the JW parity lives
// in the 4×4 dot → pure reduction (one transpose flag for X.A^T). Sys order: the dot folds the JW
// block parity via bs_diag_mul(PX,·) — sector-constant ±1 folded into the weight (parBra/parKet).
// Both mirror the S loop of the corresponding build_*_dotblocks term-for-term. `bx` must outlive
// the recipe (it holds the srcs).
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

// Multi-rank owner filter for the S/H (family 3/4) recipe: a 2-index (A/B)-sourced contribution
// belongs to its pair's OWNER rank, a replicated-sourced one to rank 0 — so every contribution is
// summed exactly once across ranks and the device forming produces a per-rank PARTIAL S/H
// (completed by a rank merge / device reduce). No-op at 1 rank. Sources matched by ADDRESS against
// X's stored A/B.
//   zero_weight=false (grow): DROP the non-owned contributions. Valid where the result is PROJECTED
//     (Cᵀ·S·C — C is rank-identical), which uniformizes the block structure regardless of which
//     partial blocks each rank formed.
//   zero_weight=true (matvec): KEEP every contribution but ZERO the non-owned weights. The raw
//     (unprojected) comp-S needs a rank-uniform block structure for the FLAT merge — the replicated
//     X.S base term (kept, w=0 off rank 0) lays down the full structure on every rank, values stay
//     owner-partial (mirrors the host materialization's shw0/shwp + addf_struct).
void filter_sh_recipe(std::vector<SContrib>& recipe, const RenormBlock& X, bool zero_weight = false);

// The U(1) growth recipe of the block X grown by the site p (sysSide: p last, else p first): the normal
// cre/A/B, the complementary S for every external orbital and the folded H, the S/H contributions
// owner-filtered across ranks (filter_sh_recipe, dropping). `bx` must outlive the recipe.
void comp_grow_recipe(const RenormBlock& X,
                      int p,
                      const Integrals& ints,
                      const std::vector<int>& externals,
                      const BSBlock& bx,
                      bool sysSide,
                      std::vector<SContrib>& recipe,
                      std::vector<DenseMatrix>& dots);

// The fused device forming + projection of a recipe (grow_gpu.cpp) for a caller that builds its own
// recipe — the spin-adapted grow: every family formed from the stored operators and projected with
// C in one chunked device-resident pass, the recoupling scalar of each chain on its reduction.
// Returns the projected operators keyed {family, k0..3}. Requires a device. on_sources_planned runs
// once every source block is resident on the device and the plan no longer reads their host copies:
// the caller may release them there (the projection then resolves them on the device only).
// src_ctx: a device context that already holds (some of) the sources — referenced, not re-uploaded.
std::map<std::array<int, 5>, BlockSparseOp> form_project_facs_gpu(const std::vector<SContrib>& recipe,
                                                                  const std::vector<DenseMatrix>& dots,
                                                                  const std::vector<SecRange>& secs,
                                                                  const BlockC& C,
                                                                  const std::function<void()>& on_sources_planned = {},
                                                                  const GpuBondCtx* src_ctx = nullptr);

// The host executor of a U(1) recipe (grow_host.cpp): every output operator formed from the stored
// operators, Σ w · op(src) per (dot, sector pair) in recipe order with the parity flags applied per
// source block, and projected with C. Returns the projected operators keyed {family, k0..3}, one per
// distinct key of the recipe, on every rank. Same result as the device executor up to roundoff.
std::map<std::array<int, 5>, BlockSparseOp> form_and_project_facs_host(const std::vector<SContrib>& recipe,
                                                                       const std::vector<DenseMatrix>& dots,
                                                                       const std::vector<SecRange>& secs,
                                                                       const BlockC& C);

} // namespace compop
