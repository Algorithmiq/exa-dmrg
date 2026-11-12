#pragma once

#include <array>
#include <map>
#include <memory>
#include <vector>

#include "common/matrix.hpp"
#include "qops/coupled.hpp" // dot_pair / n_dot_states — the centre-site index space
#include "qops/qops.hpp"

// Dot-transfer blocks: build a renormalized block's operators as DOT-TRANSFER BLOCKS,
// directly from the M-dimensional block + one explicit dot site, WITHOUT ever
// forming the 4M-dimensional combined operator. A combined operator on (block ⊗ dot)
// decomposes uniquely as O = Σ_{a,b} kron(O_{ab}, |a⟩⟨b|), where a,b are the dot
// states and each O_{ab} is an M×M block-level operator. The blocking recursion
// (grow_renorm) builds O = Σ kron(blockpart, dotpart); we instead accumulate
// dotpart(a,b)·blockpart into O_{ab}. This is the construction that removes the
// per-bond 4M materialization. Verified by materialize(DotOp) == grow_renorm output.

namespace dmrg {

class GpuBondCtx; // per-bond device-resident operator context (defined in qops/cuda_gemm.hpp)

// A single (block ⊗ dot) factor of an operator: O += coeff · kron(block, dot) (for
// the system, dot is the least-significant factor; for the environment, most-
// significant). Used to build the complementary-operator 4-separate-operator term list without
// re-deriving the blocking recursion. The block-side / dot-side Jordan-Wigner parity
// operators are already folded into `block` / `dot`.
struct Fac {
    BlockSparseOp block; // owned M × M block-sparse storage (multi-term reductions, shells)
    // Borrow-fac: a trivial single-term factor
    // REFERENCES the stored operator of the renormalized block (X.A/X.B/X.P/X.Q/X.cre/X.H, or the
    // build's once-owned IX/PX) instead of deep-copying it into `block` — the loaded qops ARE the
    // GEMM operands (paper Eqs. 9-13). `coeff` then carries the scalar (owned facs fold it into the
    // data on insert and keep coeff == 1.0; every consumer multiplies by coeff, so both modes read
    // identically). Lifetime: the source RenormBlock outlives the CompH + plan — both die inside
    // solve() before the block is OOC-freed. Written by addf_ref; addf_impl materializes a borrow
    // on a dot-collision merge (never hit by the trivial dots — defensive only).
    const BlockSparseOp* src = nullptr;
    DenseMatrix dot; // 4 × 4 (on the centre site)
    double coeff = 1.0;
    // Spin ranks (doubled) of block, dot and their coupled product (see SContrib); 0 in U1 mode.
    // Factors are merged by dot on insert; in SU(2) mode the ranks are part of that merge key.
    int two_k_src = 0, two_k_dot = 0, two_k_out = 0;
    bool hc_pair = false; // the literal-transpose partner of a rank-0 cross term (SContrib::hc_pair)
    // Borrowed operand carries an OPEN (-1)^{N_L} ket scale (the sys JW parity the fold used to
    // bake into the block via ·PX): the fac means (src·PX) ⊗ dot with `dot` kept PURE. The µ
    // emission realizes it as the Quad's odd flag plus a dot·oP copy (odd's (-1)^{N_L+N_c1}
    // times oP's (-1)^{N_c1} = (-1)^{N_L} — the c1-coupling identity); the factor projection
    // realizes it as a per-source-block ket-parity sign in its stage-A weights. Keeps dot-pair
    // facs pure borrows, so a distributed store's values never materialize on a foreign rank.
    bool oddL = false;
    const BlockSparseOp& ref() const { return src ? *src : block; } // borrow-transparent read
    const BlockSparseOp* ptr() const { return src ? src : &block; }
};

// One operator on (block ⊗ dot) as its 16 dot-transfer blocks (most are empty). Each
// dot-transfer block O_{ab} is block-sparse (M×M) over the block's (N,2Sz) sector ranges
// `secs` — the operator pipeline never materializes a dense M×M.
struct DotOp {
    int M = 0;                         // block dimension
    std::vector<SecRange> secs;        // block (M-dim) sector ranges (bra == ket basis)
    std::array<BlockSparseOp, 16> blk; // blk[dot_pair(a, b)] = O_{ab} (block-sparse, M×M)
    std::vector<Fac> facs;             // (block,dot) factors (only if with_factors)
    // Device-resident matvec forming: when set, addf builds each factor's block as a ZERO-filled shell
    // (bs_axpy_shell — structure, no host reduction) instead of materializing Σ coeff·B. Used for the
    // complementary comp-op facs that the GPU forms IN d_op (build_comp_{S,PQ}_forming): the ~O(K³) host
    // bs_axpy is skipped, only the shape is kept for the plan. The trivial identity-extension fac (= a
    // single stored op, uploaded not formed) is built BEFORE this is set, so it stays materialized.
    bool shell_mode = false;
    bool has(int a, int b) const { return blk[dot_pair(a, b)].nblocks() > 0; }
    DenseMatrix dense(int a, int b) const { // reconstruct the (a,b) M×M block, dense
        return blk[dot_pair(a, b)].to_dense(secs, M, secs, M);
    }
};

// System block S = X ⊗ {p} (p the dot, to the RIGHT of X — the rightward-grown
// system L+c1). Operators carried, in DOT-TRANSFER form on (X ⊗ dot):
//   cre[{i,s}]      a†_{iσ}        for i ∈ X.orbs ∪ {p}      (normal)
//   A[{i,j,s,t}]    a†_iσ a†_jτ     for i,j ∈ X.orbs ∪ {p}    (normal)
//   B[{i,j,s,t}]    a†_iσ a_jτ      for i,j ∈ X.orbs ∪ {p}    (normal)
//   S[{i,s}]        complementary S_{iσ}  for i ∈ externals   (complementary)
//   P,Q[{i,j,s,t}]  complementary  for i,j ∈ externals (for dynamic NC/CN — let the
//                   env carry the normal A,B and the sys the complementary P,Q)
//   H               block Hamiltonian
struct SysDotOps {
    std::vector<int> orbs; // X.orbs ∪ {p}
    std::vector<SZ> qn;    // quantum number of each (X ⊗ dot) state
    int M = 0;             // = X.dim() (block dim, NOT 4M)
    std::map<std::array<int, 2>, DotOp> cre, S;
    std::map<std::array<int, 4>, DotOp> A, B, P, Q;
    DotOp H;
    // Identity / JW-parity diagonal on X's basis, owned ONCE per side so borrow-facs can reference
    // them. HEAP-owned (shared_ptr):
    // Fac::src stores the OBJECT address, and Sys/EnvDotOps is moved (return-by-value, CompH →
    // CompBatched::build(std::move)) — a direct member would relocate and dangle every borrow.
    // Filled only in the factor build (with_factors); null on the grow/materialize paths.
    std::shared_ptr<const BlockSparseOp> IX, PX;
};

struct BlockC; // renorm_bs.hpp — block-sparse truncation matrix (forward decl; pointer/ref only here)

// Block-sparse truncation of a grown dot-operator: R = Σ_{a,b} C_aᵀ · O_{ab} · C_b, entirely via
// bs_matmul (no dense intermediate). Exposed so the fused grow path (build_*_dotblocks with a
// projC) can project each operator the moment it is built, instead of materializing the whole
// 4M-dim operator set first. Result indexes the kept-basis sectors (== C.keptSecs).
BlockSparseOp trunc_dot_bs(const DotOp& O, const BlockC& C);

// GPU counterpart of trunc_dot_bs (Eqs. 15-18): the dense
// per-sector-block GEMMs of the C^T O C projection run on the GPU via gpu_batched_gemm. Result is
// bit-faithful to trunc_dot_bs up to GPU-vs-CPU dgemm FP rounding. Requires a CUDA device (the
// no-CUDA stub throws); the qops_gpu_renorm test gates it bit-exact against trunc_dot_bs.
BlockSparseOp trunc_dot_bs_gpu(const DotOp& O, const BlockC& C);

// Batched GPU renormalization : project a whole bond's operator list through C in two
// batched_gemm passes total (instead of O(K²) per-operator GPU round-trips) — the actual speedup.
// Returns one renormalized BlockSparseOp per input op, in order. Bit-faithful to trunc_dot_bs per op.
std::vector<BlockSparseOp> trunc_dot_bs_gpu_batch(const std::vector<const DotOp*>& ops, const BlockC& C);

// GPU renormalization straight from the FACTOR form (the paper's "form on the fly, never materialize"):
// project Σ_f (f.block ⊗ f.dot) through C as R = Σ_a C_a^T·[Σ_{f,b} f.coeff·f.dot(a,b)·f.block·C.slice[b]]
// on the GPU, WITHOUT building the 16 dense dot-transfer blocks (the per-bond host-RAM spike of the
// fused CPU grow). Bit-faithful to trunc_dot_bs(materialized O, C). Inputs reference the stored block
// operators → stored-operator / disk->GPU-streaming model preserved. No chunking.
// block_secs (the BLOCK basis' sector ranges, DotOp::secs) is required whenever a fac carries
// oddL — its open (-1)^{N_L} ket scale folds into the stage-A GEMM weights per source block.
BlockSparseOp trunc_dot_facs_gpu(const std::vector<Fac>& facs,
                                 const BlockC& C,
                                 const std::vector<SecRange>* block_secs = nullptr);

// Batched fac projection across a whole bond's operators (the GPU-grow speedup): project the list
// `ops` (each = one operator's facs) through C in two batched_gemm passes total. One BlockSparseOp
// per input op, in order. Same math as trunc_dot_facs_gpu per op.
std::vector<BlockSparseOp> trunc_dot_facs_gpu_batch(const std::vector<const std::vector<Fac>*>& ops,
                                                    const std::vector<SecRange>* block_secs,
                                                    const BlockC& C);

// DEVICE-RESIDENT projection: same result as trunc_dot_facs_gpu_batch
// but operand blocks are uploaded ONCE (single copy, pointer-referenced via gpu_resident_batched_gemm)
// and the per-(f,a,b) weights go into a reduction — VRAM = Σ distinct op blocks + the P1/M result pool
// (no packing/duplication). Bit-faithful; processed in byte-bounded chunks (DMRG_RESIDENT_CHUNK).
std::vector<BlockSparseOp> trunc_dot_facs_resident_batch(const std::vector<const std::vector<Fac>*>& ops,
                                                         const std::vector<SecRange>* block_secs,
                                                         const BlockC& C);

// Complementary-operator FORMING (P,Q are linear in A,B — Eqs. 22-23): the complementary P,Q are LINEAR in the stored
// normal A,B (Eqs. 22-24), so the engine forms them on the fly instead of storing/recursing them:
//   P_ij^{st} = ½ Σ_{kl∈X.orbs} (ik|jl)·A_kl^{st,T}
//   Q_ij^{st} = δ_st Σ_kl (ij|kl) Σ_λ B_kl^{λλ}  −  Σ_kl (il|kj)·B_kl^{ts}
// i,j ∈ externals; k,l ∈ X.orbs. CPU reference (weighted block-sparse sum) — the oracle the GPU
// W·Astack GEMM is gated against, and the no-CUDA fallback. Bit-faithful to the recursion-grown
// X.P/X.Q (P,Q renormalize as A,B do and are linear in them).
OpStore<std::array<int, 4>> form_comp_P(const RenormBlock& X, const Integrals& ints, const std::vector<int>& externals);
OpStore<std::array<int, 4>> form_comp_Q(const RenormBlock& X, const Integrals& ints, const std::vector<int>& externals);

// GPU counterparts (the P/Q forming, the W·Astack batched GEMM): for each (s,t) all external (i,j)
// outputs reduce over the SAME stored-block stack and differ only in the integral weight rows W, so
// they form as ONE batched matrix-matrix product per output sector pair (compute-bound, batchable)
// rather than N_out bandwidth-bound GEMVs. Integral weights baked into W on the host (no integrals on
// the GPU); block-parts are the stored A,B (streaming model preserved). Bit-faithful to form_comp_P/Q
// up to GPU-vs-CPU dgemm roundoff. Require a CUDA device (the no-CUDA gpu_batched_gemm stub throws).
// ctx (optional): a per-bond device-resident context holding the block's A,B qop blocks (uploaded once).
// When given, the W·Astack executor REFERENCES the resident A,B blocks instead of re-uploading them on
// each of the 8 (P/Q × s,t) calls — the paper Fig. 1c "operators resident, form intermediates on GPU"
// upload amortization. Bit-identical to ctx=nullptr (reference-only). See GpuBondCtx in cuda_gemm.hpp.
OpStore<std::array<int, 4>> form_comp_P_gpu(const RenormBlock& X,
                                            const Integrals& ints,
                                            const std::vector<int>& externals,
                                            const GpuBondCtx* ctx = nullptr,
                                            GpuBondCtx* out_ctx = nullptr);
OpStore<std::array<int, 4>> form_comp_Q_gpu(const RenormBlock& X,
                                            const Integrals& ints,
                                            const std::vector<int>& externals,
                                            const GpuBondCtx* ctx = nullptr,
                                            GpuBondCtx* out_ctx = nullptr);

// Device-resident matvec forming: one forming reduction for a complementary-operator OUTPUT block —
// out += w · op(src) (transpose ⇒ out[r,c] += w·src[c,r]). GpuCompBs forms the comp-op IN d_op from the
// stored operators via these, instead of the host bs_diag_mul/bs_axpy materialization + the upload.
struct CompFormRed {
    const double* src; // host ptr of a forming-input sector block (uploaded to d_op)
    double w;          // recipe weight × sector parity (parBra/parKet folded to a scalar)
    int transpose;
    int rows, cols; // OUTPUT block dims
};
// Build the comp-S device-forming recipe: for each host comp-S factor block (in `hostS`, keyed by its
// data ptr) the reductions Σ w·op(src) that reproduce it from the stored ops (matched from comp_S_recipe).
// `sys` selects the dot order. Derived (non-stored) forming-source sector blocks are COPIED into
// `derived_store` (the caller keeps it alive; stored-op sources are referenced directly, so X's A/B/S are
// not duplicated). Bit-faithful to the host comp-S build → validated by reconstructing Σ w·op(src).
std::map<const double*, std::vector<CompFormRed>> build_comp_S_forming(const RenormBlock& X,
                                                                       int p,
                                                                       const Integrals& ints,
                                                                       const std::vector<int>& externals,
                                                                       bool sys,
                                                                       const std::map<std::array<int, 2>, DotOp>& hostS,
                                                                       std::vector<DenseMatrix>& derived_store);

// Build the comp-P/Q device-forming recipe: for each host comp-P/Q factor block (in `hostP`/`hostQ`, keyed
// by its data ptr) the reductions Σ w·src that reproduce it from the stored ops. Mirrors the P/Q dot-block
// build (build_{sys,env}_dotblocks, with_factors=true): each per-dot consolidated factor is Σ coeff·B, so
// the forming is a pure sector-matched reduction (no transpose — bs_axpy adds block (bra,ket) 1:1). `sys`
// selects the dot order + the P/Q build loop. Derived (bx.des/cre/IX) sources are COPIED into
// `derived_store`; stored X.P/Q sources are referenced directly. Validated by reconstructing Σ w·src.
std::map<const double*, std::vector<CompFormRed>> build_comp_PQ_forming(
    const RenormBlock& X,
    int p,
    const Integrals& ints,
    const std::vector<int>& externals,
    bool sys,
    const std::map<std::array<int, 4>, DotOp>& hostP,
    const std::map<std::array<int, 4>, DotOp>& hostQ,
    std::vector<DenseMatrix>& derived_store);

// GPU forming of the complementary S factor list (ENV dot order) — "form intermediates on the
// fly" (Eq. 24). Same result as the S family of build_env_dotblocks (with_factors=true) — the per-dot
// consolidated (block,dot) factors — but the Σ_k coeff_k·src_k consolidation is a device-resident
// weighted reduction over the stored qops (X.S, X.B, X.A^T, bx.cre/des/IX) instead of the host bs_axpy.
// In the env order the JW parity lives in the dot, so S is a PURE reduction (no parity-scaled blocks).
// Keyed {i,s} (i ∈ externals). Bit-faithful up to GPU-reduction roundoff; requires a CUDA device.
// `ctx` (optional): the A/B device stash — source blocks found in it are REFERENCED instead of
// re-uploaded (the executor's ctx resolution), killing the per-bond H2D of the stored sources.
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_env_gpu(const RenormBlock& X,
                                                              int p,
                                                              const Integrals& ints,
                                                              const std::vector<int>& externals,
                                                              const GpuBondCtx* ctx = nullptr);
// SYS dot order counterpart: the dot folds JW parity into the block (bs_diag_mul), which is sector-
// constant ((-1)^N) → a per-block ±1 in the reduction weight. Mirrors the S loop of build_sys_dotblocks.
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_sys_gpu(const RenormBlock& X,
                                                              int p,
                                                              const Integrals& ints,
                                                              const std::vector<int>& externals,
                                                              const GpuBondCtx* ctx = nullptr);

// Multi-rank DEVICE-REGION-REDUCED comp-S (§4.1-2, MPI.md): forms the owner-partial S into a
// rank-uniform Δq device region, completes it with a single gpu_allreduce_region (NCCL/CUDA-aware
// — the transfer win), and returns the OWNED (i,s) sub-regions as host DotOps (foreign ones stay
// empty — see qops_s_term_owner). Replaces the host qops_allreduce_bsops merge on the owner-
// partial S (build_comp's compS-merge). The owner-partial S never materializes on the host.
// Requires a CUDA device; multi-rank only (at 1 rank the reduce is a no-op, but the plain
// build_comp_S_facs_*_gpu is used there). `ctx` as above (A/B stash source resolution).
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_env_gpu_reduced(const RenormBlock& X,
                                                                      int p,
                                                                      const Integrals& ints,
                                                                      const std::vector<int>& externals,
                                                                      const GpuBondCtx* ctx = nullptr);
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_sys_gpu_reduced(const RenormBlock& X,
                                                                      int p,
                                                                      const Integrals& ints,
                                                                      const std::vector<int>& externals,
                                                                      const GpuBondCtx* ctx = nullptr);

// GPU forming of the FOLDED block Hamiltonian H factor list (keep_h_fold=true) — the centre-site h, the
// renormalized H^L/R, and the internal coupling (cre·comp_S, S_p·cre, A·comp_P, B·comp_Q + h.c.) as a
// device-resident reduction over the stored qops. Same result as the H of build_{env,sys}_dotblocks with
// keep_h_fold=true. Single DotOp; requires a CUDA device.
DotOp build_comp_H_facs_env_gpu(const RenormBlock& X, int p, const Integrals& ints);
DotOp build_comp_H_facs_sys_gpu(const RenormBlock& X, int p, const Integrals& ints);

// FUSED form+project of the folded H (Eqs. 15-18 in ONE device-resident pass): form H's factor
// blocks from the stored qops AND project Cᵀ·H·C in a single executor call — the formed H never leaves
// the GPU (no form→download→reupload round-trip). == trunc_dot_facs(build_comp_H_facs_*_gpu(...).facs, C).
BlockSparseOp form_project_H_env_gpu(const RenormBlock& X, int p, const Integrals& ints, const BlockC& C);
BlockSparseOp form_project_H_sys_gpu(const RenormBlock& X, int p, const Integrals& ints, const BlockC& C);

// sys_normal selects which 2-index set to build (dynamic NC/CN): true builds the normal
// A,B (sys is the shorter/normal block), false builds the complementary P,Q (sys is the
// longer/complementary block). The unused set is skipped to save build time + memory.
//
// FUSED GROW (projC != nullptr): instead of returning the full dot-extended operator set on the
// 4·M product basis (the dominant per-bond host transient at large M), each operator is PROJECTED
// through *projC the moment it is built (Cᵀ·O·C → block-sparse renormalized op) and stored into
// *projOut; the 4M-dim operator is freed immediately. The peak transient drops from "all families ×
// 4M" to "one operator per thread × 4M" + the (M-dim) result. *projOut must be pre-set by the caller
// (e.orbs, qn, setbasis) to the kept basis; the returned struct is then empty/unused. projC == nullptr
// keeps the original behaviour (build the full set, return it) — used by the matvec (factor mode).
// skip_s: do NOT build the complementary S facs. For the MATVEC build at np>1 with comp_shell they
// are materialized and then thrown away wholesale — build_comp replaces them with the device-formed,
// owner-partial + rank-completed S — so their O(K·k²) shell reductions per bond are dead work on
// every rank. Ignored on the fused (grow) path, where the S projection is the output.
// skip_pq (test gate): do NOT build the complementary P,Q families (they are formed from the
// renormalized A,B on the fly — form_comp_P/Q — so the grow need not build/recurse them). The H
// assembly and S use only A,B,S, so skipping P,Q is safe; the caller forms P,Q afterward.
SysDotOps build_sys_dotblocks(const RenormBlock& X,
                              int p,
                              const Integrals& ints,
                              const std::vector<int>& externals,
                              bool with_factors = false,
                              bool sys_normal = true,
                              bool both = false,
                              const BlockC* projC = nullptr,
                              RenormBlock* projOut = nullptr,
                              bool keep_h_fold = false,
                              bool skip_pq = false,
                              bool comp_shell = false,
                              bool skip_s = false);

// Environment block E = {p} ⊗ X (p the dot, to the LEFT of X — the leftward-grown
// environment c2+R). Mirror of SysDotOps; the dot is now the MOST significant tensor
// factor, so operators decompose as O = Σ_{c,d} kron(|c⟩⟨d|, O_{cd}) and reassemble
// with materialize_env. Carries the NC complementary set on the environment:
//   cre[{i,s}]      a†_{iσ}        for i ∈ {p} ∪ X.orbs       (normal)
//   A,B[{i,j,s,t}]  a†a†, a†a       for i,j ∈ {p} ∪ X.orbs    (normal — for CN)
//   S[{i,s}]        complementary S_{iσ}  for i ∈ externals
//   P[{i,j,s,t}]    complementary P        for i,j ∈ externals
//   Q[{i,j,s,t}]    complementary Q        for i,j ∈ externals
//   H               block Hamiltonian
struct EnvDotOps {
    std::vector<int> orbs; // {p} ∪ X.orbs
    std::vector<SZ> qn;    // quantum number of each (dot ⊗ X) state
    int M = 0;             // = X.dim()
    std::map<std::array<int, 2>, DotOp> cre, S;
    std::map<std::array<int, 4>, DotOp> P, Q, A, B;
    DotOp H;
    // Identity / JW-parity diagonal on X's basis (see SysDotOps::IX/PX — heap-owned borrow targets).
    std::shared_ptr<const BlockSparseOp> IX, PX;
};

// sys_normal as in build_sys_dotblocks, from the SYSTEM's perspective: true builds the
// env complementary P,Q (env is the longer block), false builds the env normal A,B (env
// is the shorter block). The unused set is skipped.
// FUSED GROW: same projC/projOut contract as build_sys_dotblocks (see there). only_h builds ONLY
// the block Hamiltonian H (+ qn), skipping cre/A/B/P/Q/S — used by the block-sparse warm-up to get
// H cheaply for the truncation C, then it calls grow_renorm_left_bs (the FUSED path) so the full
// dot-extended operator set is never materialized (no warm-up RAM spike).
EnvDotOps build_env_dotblocks(const RenormBlock& X,
                              int p,
                              const Integrals& ints,
                              const std::vector<int>& externals,
                              bool with_factors = false,
                              bool sys_normal = true,
                              bool both = false,
                              bool only_h = false,
                              const BlockC* projC = nullptr,
                              RenormBlock* projOut = nullptr,
                              bool keep_h_fold = false,
                              bool skip_pq = false,
                              bool comp_shell = false,
                              bool skip_s = false);

// FULL UNIFIED fused form+project (Eqs. 15-18): ALL families (normal cre/A/B + complementary S + the
// folded H) formed DIRECTLY from X's stored qops (no host build_*_dotblocks / bs_axpy materialization) and
// projected in ONE chunked device-resident pass that shares the op pool. Returns the projected
// (renormalized) ops keyed {family, k0..3}: cre=0, A=1, B=2, S=3, H=4 — the grow demuxes into Y. Same
// result as the host grow; requires a CUDA device. Y.orbs = {p}∪X.orbs (env) or X.orbs∪{p} (sys).
// ab_ctx / ab_layout (optional): keep the projected A,B (families 1,2) DEVICE-resident in ab_ctx's
// buffer and report {family,k0..3,bra,ket}→offset(doubles) in ab_layout, so the grow hands A,B straight to
// the complementary P,Q forming without a GPU→host→GPU round-trip. A,B still download to the returned map.
// src_ctx (optional): the PREDECESSOR block's resident stash (from the previous grow). Its A,B blocks
// are REFERENCED as projection sources instead of being re-staged+re-uploaded — renormalized operators
// stay on the GPU across bonds. Bit-identical (the resident copy == the host source).
// ab_offload: the A/B host-offload is ACTIVE for this grow (the caller will spill stash-covered
// A/B to disk). The stash then GATES the RAM saving, so its budget is the VRAM-aware cap alone —
// the moderate 8-GB perf default would cut the offload off exactly where the blocks get big.
// Device-resident S/H completion of the grow (multi-rank): the projected S and H output blocks
// are accumulated into rank-uniform device regions (slabs of whole keys, laid out from the
// output basis by Δq), completed with a device allreduce, and only this rank's owned S keys
// plus the replicated H come back to the host — the per-bond K·M² download of every partial
// and the host union merge disappear. Foreign S keys return as structural stubs. The caller
// fills `externals` and `out_secs` (the kept basis); `used` reports that the device path ran
// (else the outputs are in the returned map and need the host merge as before).
struct ShDevice {
    std::vector<int> externals;
    std::vector<SecRange> out_secs;
    std::map<std::array<int, 2>, BlockSparseOp> S;
    BlockSparseOp H;
    bool used = false;
};
std::map<std::array<int, 5>, BlockSparseOp> form_project_all_sys_gpu(
    const RenormBlock& X,
    int p,
    const Integrals& ints,
    const std::vector<int>& externals,
    const BlockC& C,
    GpuBondCtx* ab_ctx = nullptr,
    std::map<std::array<int, 7>, std::size_t>* ab_layout = nullptr,
    const GpuBondCtx* src_ctx = nullptr,
    bool ab_offload = false,
    ShDevice* shd = nullptr);
std::map<std::array<int, 5>, BlockSparseOp> form_project_all_env_gpu(
    const RenormBlock& X,
    int p,
    const Integrals& ints,
    const std::vector<int>& externals,
    const BlockC& C,
    GpuBondCtx* ab_ctx = nullptr,
    std::map<std::array<int, 7>, std::size_t>* ab_layout = nullptr,
    const GpuBondCtx* src_ctx = nullptr,
    bool ab_offload = false,
    ShDevice* shd = nullptr);

// Per-sweep counters of the comp-S stack former, for the profile's forming rows: 0 = gather
// pieces, 1 = gather segments, 2 = doubles gathered, 3 = entries left to the executor (thin +
// unresolved), 4 = executor residual calls. Accumulated in comp_S_region_reduce; the per-sweep
// print takes deltas.
void comps_form_counts(double out[8]);
// This rank's matvec comp-S forming work so far by source class [A/B, cre/des, S, replicated]:
// Σ over its weighted contributions of the elements of the region slot each is formed into.
void comps_form_work(double out[4]);

// Reassemble a DotOp into the full 4M×4M operator (for gating). materialize: dot is
// the LEAST significant factor (system, X⊗dot); materialize_env: dot MOST significant
// (environment, dot⊗X).
DenseMatrix materialize(const DotOp& O);
DenseMatrix materialize_env(const DotOp& O);

// Project a freshly built EnvDotOps through a BlockC into the renormalized (truncated) block —
// the body of grow_renorm_left_bs after build_env_dotblocks. Exposed so the block-sparse warm-up
// can build the dot-ops once, derive its own C from the block Hamiltonian, and reuse this projection
// (instead of rebuilding the dot-ops). C must be non-empty (truncating); see grow_renorm_left_bs.
RenormBlock project_env_dotblocks(const EnvDotOps& S, const BlockC& C);

} // namespace dmrg
