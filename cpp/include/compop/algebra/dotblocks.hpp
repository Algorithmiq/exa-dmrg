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
#include <memory>
#include <vector>

#include "compop/core/coupled.hpp" // the dot-extended basis of a block
#include "compop/core/matrix.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/util/run_context.hpp"

// Dot-transfer blocks: an operator on (block ⊗ dot) written as O = Σ_{a,b} kron(O_ab, |a⟩⟨b|)
// (system side; kron(|a⟩⟨b|, O_ab) on the environment side), a, b the dot states and each O_ab an
// M × M block-sparse operator over the block's sectors. Grown operators are built and projected in
// this form, so the operator on the dot-extended basis is never formed.

namespace compop {

class GpuBondCtx; // per-bond device-resident operator context (store/residency.hpp)

// One (block ⊗ dot) factor of an operator: O += coeff · kron(block, dot) on the system side,
// kron(dot, block) on the environment side. A µ-term of the matvec is one system factor times one
// environment factor. The Jordan-Wigner parities are in block and dot, unless oddL is set.
struct Fac {
    BlockSparseOp block; // owned M × M block-sparse storage (multi-term reductions, shells)
    // src (borrowed factor): the factor is the stored operator *src times coeff, and block is
    // empty. An owned factor has the coefficient folded into block and coeff == 1. Every reader goes
    // through ref() or ptr() and multiplies by coeff. *src must outlive the factor list and every
    // plan built from it. Written by addf_ref; addf_impl turns a borrowed factor into an owned one
    // when a second contribution with the same dot arrives.
    const BlockSparseOp* src = nullptr;
    DenseMatrix dot; // 4 × 4 (on the centre site)
    double coeff = 1.0;
    // Spin ranks (doubled) of block, dot and their coupled product (see SContrib); 0 in U1 mode.
    // Factors are merged by dot on insert; in SU(2) mode the ranks are part of that merge key.
    int two_k_src = 0, two_k_dot = 0, two_k_out = 0;
    bool hc_pair = false; // the literal-transpose partner of a rank-0 cross term (SContrib::hc_pair)
    // Borrowed operand carries an open (-1)^{N_L} ket scale (the sys JW parity a fold would otherwise
    // bake into the block via ·PX): the fac means (src·PX) ⊗ dot with `dot` kept pure. The µ emission
    // realizes it as the term's sys_jw flag plus a dot·oP copy (sys_jw's (-1)^{N_L+N_c1} times oP's
    // (-1)^{N_c1} = (-1)^{N_L} — the c1-coupling identity); the factor projection realizes it as a
    // per-source-block ket-parity sign in its stage-A weights. Keeps dot-pair facs pure borrows, so a
    // distributed store's values never materialize on a foreign rank.
    bool oddL = false;
    // The identity of its first source, on every rank whether or not the rank holds its values.
    OpId src_id;
    const BlockSparseOp& ref() const { return src ? *src : block; } // borrow-transparent read
    const BlockSparseOp* ptr() const { return src ? src : &block; }
};

// One operator on (block ⊗ dot) as its 16 dot-transfer blocks (most are empty). Each
// dot-transfer block O_{ab} is block-sparse (M×M) over the block's (N,2Sz) sector ranges
// `secs` — the operator pipeline never materializes a dense M×M. The dot-transfer blocks are a
// U(1) form over the four dot states; an SU(2) operator is held as its factors only.
struct DotOp {
    static constexpr int kDots = 4;
    static constexpr int slot(int a, int b) { return a * kDots + b; }
    int M = 0;                                    // block dimension
    std::vector<SecRange> secs;                   // block (M-dim) sector ranges (bra == ket basis)
    std::array<BlockSparseOp, kDots * kDots> blk; // blk[slot(a, b)] = O_{ab} (block-sparse, M×M)
    std::vector<Fac> facs;                        // (block,dot) factors (only if with_factors)
    bool has(int a, int b) const { return blk[slot(a, b)].nblocks() > 0; }
    DenseMatrix dense(int a, int b) const { // reconstruct the (a,b) M×M block, dense
        return blk[slot(a, b)].to_dense(secs, M, secs, M);
    }
};

// System block S = X ⊗ {p} (p the dot, to the right of X — the rightward-grown
// system L+c1). Operators carried, in dot-transfer form on (X ⊗ dot):
//   cre[{i,s}]      a†_{iσ}        for i ∈ X.orbs ∪ {p}      (normal)
//   A[{i,j,s,t}]    a†_iσ a†_jτ     for i,j ∈ X.orbs ∪ {p}    (normal)
//   B[{i,j,s,t}]    a†_iσ a_jτ      for i,j ∈ X.orbs ∪ {p}    (normal)
//   S[{i,s}]        complementary S_{iσ}  for i ∈ externals   (complementary)
//   P,Q[{i,j,s,t}]  complementary  for i,j ∈ externals (for dynamic NC/CN — let the
//                   env carry the normal A,B and the sys the complementary P,Q)
//   H               block Hamiltonian
// build_sys_dotblocks fills cre, A, B and H; S, P and Q come from the complementary recipes
// (comp_S_facs / comp_PQ_facs), filled by the matvec build and the dense grow.
struct SysDotOps {
    std::vector<int> orbs; // X.orbs ∪ {p}
    std::vector<SZ> qn;    // quantum number of each (X ⊗ dot) state
    int M = 0;             // = X.dim() (block dim, not 4M)
    std::map<std::array<int, 2>, DotOp> cre, S;
    std::map<std::array<int, 4>, DotOp> A, B, P, Q;
    DotOp H;
    // Identity / JW-parity diagonal on X's basis, owned once per side so borrow-facs can reference
    // them. Heap-owned (shared_ptr):
    // Fac::src stores the object address, and Sys/EnvDotOps is moved (return-by-value, CompH →
    // CompMatvec::build(std::move)) — a direct member would relocate and dangle every borrow.
    // Filled only in the factor build (with_factors); null on the grow/materialize paths.
    std::shared_ptr<const BlockSparseOp> IX, PX;
};

struct BlockC; // renorm_bs.hpp — block-sparse truncation matrix (forward decl; pointer/ref only here)

// Block-sparse truncation of a grown dot-operator: R = Σ_{a,b} C_aᵀ · O_{ab} · C_b, entirely via
// bs_matmul (no dense intermediate). The host executor of the grow recipes projects each formed
// operator with it. Result indexes the kept-basis sectors (== C.keptSecs).
BlockSparseOp trunc_dot_bs(const DotOp& O, const BlockC& C);

// Complementary-operator forming: the complementary P,Q are linear in the stored
// normal A,B, so the engine forms them on the fly instead of storing/recursing them:
//   P_ij^{st} = ½ Σ_{kl∈X.orbs} (ik|jl)·A_kl^{st,T}
//   Q_ij^{st} = δ_st Σ_kl (ij|kl) Σ_λ B_kl^{λλ}  −  Σ_kl (il|kj)·B_kl^{ts}
// i,j ∈ externals; k,l ∈ X.orbs. CPU reference (weighted block-sparse sum) — the oracle the GPU
// W·Astack GEMM is gated against, and the no-CUDA fallback. Bit-faithful to the recursion-grown
// X.P/X.Q (P,Q renormalize as A,B do and are linear in them).
OpStore<std::array<int, 4>> form_comp_P(const RunContext& run,
                                        const RenormBlock& X,
                                        const Integrals& ints,
                                        const std::vector<int>& externals);
OpStore<std::array<int, 4>> form_comp_Q(const RunContext& run,
                                        const RenormBlock& X,
                                        const Integrals& ints,
                                        const std::vector<int>& externals);
// The host forming of the sweep (gpu=False): the groups of the device forming, every source
// transposed once and every output the weighted sum of its group's sources. Same values as
// form_comp_P/Q up to the order of the cross-rank completion.
OpStore<std::array<int, 4>> form_comp_P_host(const RunContext& run,
                                             const RenormBlock& X,
                                             const Integrals& ints,
                                             const std::vector<int>& externals);
OpStore<std::array<int, 4>> form_comp_Q_host(const RunContext& run,
                                             const RenormBlock& X,
                                             const Integrals& ints,
                                             const std::vector<int>& externals);

// GPU counterparts (the P/Q forming, the W·Astack batched GEMM): for each (s,t) (in SU(2) each rank
// k) all external (i,j) outputs reduce over the same stored-block stack and differ only in the
// integral weight rows W, so they form as one batched matrix-matrix product per output sector pair
// (compute-bound, batchable) rather than N_out bandwidth-bound GEMVs. Integral weights baked into W
// on the host (no integrals on the GPU); block-parts are the stored A,B (streaming model preserved).
// Bit-faithful to form_comp_P/Q up to GPU-vs-CPU dgemm roundoff. Require a CUDA device.
// ctx (optional): a per-bond device-resident context holding the block's A,B qop blocks (uploaded once).
// When given, the W·Astack executor references the resident A,B blocks instead of re-uploading them on
// each forming call, so the upload is paid once per bond. Bit-identical to ctx=nullptr (reference-only).
// See GpuBondCtx in store/residency.hpp.
OpStore<std::array<int, 4>> form_comp_P_gpu(const RunContext& run,
                                            const RenormBlock& X,
                                            const Integrals& ints,
                                            const std::vector<int>& externals,
                                            const GpuBondCtx* ctx = nullptr,
                                            GpuBondCtx* out_ctx = nullptr);
OpStore<std::array<int, 4>> form_comp_Q_gpu(const RunContext& run,
                                            const RenormBlock& X,
                                            const Integrals& ints,
                                            const std::vector<int>& externals,
                                            const GpuBondCtx* ctx = nullptr,
                                            GpuBondCtx* out_ctx = nullptr);
// Doubles the resident P (or Q) outputs of a block with sectors `secs` occupy on `rank` of `np`:
// every key channel's group: its output pairs (the rank's owned share above one rank) times the group's
// allowed sector pairs, as the two formings lay them out. The block overload is this rank's.
std::size_t comp_pq_resident_doubles(const RunContext& run,
                                     const std::vector<SecRange>& secs,
                                     const std::vector<int>& externals,
                                     bool p,
                                     int rank,
                                     int np);
std::size_t comp_pq_resident_doubles(const RunContext& run,
                                     const RenormBlock& X,
                                     const std::vector<int>& externals,
                                     bool p);
// The largest slab of the multi-rank resident P (or Q) forming under a slab budget of `budget`
// doubles: every group's region cut as the forming cuts it.
std::size_t comp_pq_max_slab_doubles(const RunContext& run,
                                     const std::vector<SecRange>& secs,
                                     const std::vector<int>& externals,
                                     bool p,
                                     long budget);

// Whether the multi-rank P/Q forming takes the column path (a 2D grid of several columns, or the
// pq_scatter completion onto the owners).
bool comp_pq_columns(const RunContext& run);
// Whether the multi-rank comp-S forming of the matvec takes the column path (a U(1) grid of several
// columns).
bool comp_s_by_columns(const RunContext& run);
// The column path's device doubles on `rank` for the P (or Q) of a block with sectors `secs` and
// orbitals `orbs` under a slab budget of `budget` doubles, the largest group's: {the column region
// (formed slab, its member-major layout, the completed piece, the gathered slices), the source
// slices (sent, received, received by entry, the weights)}. {0, 0} off the column path.
std::array<std::size_t, 2> comp_pq_column_doubles(const RunContext& run,
                                                  const std::vector<SecRange>& secs,
                                                  const std::vector<int>& orbs,
                                                  const std::vector<int>& externals,
                                                  bool p,
                                                  long budget,
                                                  int rank);

// One weighted reduction of the forming of a factor block: out += w · scale · op(src), op(src) the
// stored source block (src_rows × src_cols) or its transpose (transpose ⇒ out[r, c] += w · scale ·
// src[c, r]); rows × cols are the formed block's. w is the recipe weight with the sector parities of
// the stored block, scale the adjoint's per-block scale (1 for a plain block and in U(1) mode). The
// recipe reducer emits them per formed block; the device forms the block with the weight w · scale
// in place of an upload, the host materializes it as w · (scale · op(src)) (form_block_host).
// src_stub: the source's host buffer holds only its diagonal (its values live on the device).
struct FormEntry {
    const double* src;
    double w;
    double scale;
    bool transpose;
    int rows, cols;
    int src_rows, src_cols;
    bool src_stub = false;
    OperandId src_id{}; // the source block
};

// GPU forming of the complementary S factor list (env dot order) — formed on the
// fly. Same result as the host S factor lists of the matvec build (comp_S_recipe_env
// reduced on the host) — the per-dot consolidated (block,dot) factors — but the Σ_k coeff_k·src_k
// consolidation is a device-resident weighted reduction over the stored operators (X.S, X.B, X.A^T,
// bx.cre/des/IX) instead of the host sum.
// In the env order the JW parity lives in the dot, so S is a pure reduction (no parity-scaled blocks).
// Keyed {i,s} (i ∈ externals). Bit-faithful up to GPU-reduction roundoff; requires a CUDA device.
// `ctx` (optional): the A/B device stash — source blocks found in it are read on the device and not
// uploaded.
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_env_gpu(const RunContext& run,
                                                              const RenormBlock& X,
                                                              int p,
                                                              const Integrals& ints,
                                                              const std::vector<int>& externals,
                                                              const GpuBondCtx* ctx = nullptr);
// The sys dot order counterpart: the dot folds JW parity into the block (bs_diag_mul), which is sector-
// constant ((-1)^N) → a per-block ±1 in the reduction weight (comp_S_recipe_sys).
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_sys_gpu(const RunContext& run,
                                                              const RenormBlock& X,
                                                              int p,
                                                              const Integrals& ints,
                                                              const std::vector<int>& externals,
                                                              const GpuBondCtx* ctx = nullptr);

// The region slots of a comp-S key in region order: dot id, row and column sector, offset, dims.
struct SSlot {
    int did, ob, ok;
    long off;
    int rows, cols;
};
using SLayout = std::map<std::array<int, 2>, std::vector<SSlot>>;
// Called once a call's region layout is known, with the dots its slots refer to and, in SU(2), the
// source, dot and coupled ranks of each (empty in U(1)): the S split of the call's keys, or nullptr for
// whole keys on their S-key owners. A rank then downloads and returns the rows of its parts only.
using SPlacer = std::function<
    const SSplit*(const SLayout&, const std::vector<DenseMatrix>& dots, const std::vector<std::array<int, 3>>& ranks)>;
// The comp-S keys of block X's half (its orbitals `externals`) that a rank holds whole, kept as the panels
// of its row box (Config::s_panels): the device-region forming copies the windows (box_windows of the
// rank's panel k) of every factor block out of the completed region into `ctx`, and returns the keys'
// factors as stubs of their structure, named (X's id, family S, view kViewExt, key (i, s, factor index)),
// instead of downloading the keys; the carried rows of X's own S arrive as windows too. `held` lists
// every named block whose window is not empty, with its offset in `ctx`. Set per bond around build_comp
// (Residency::s_panels), the same on every rank.
struct SPanelSink {
    const RenormBlock* X = nullptr;
    std::vector<int> externals;
    GpuBondCtx* ctx = nullptr;
    struct Held {
        OperandId id;
        BoxWindows w;
        long off = 0;
    };
    std::vector<Held> held;
};
// Comp-S above one rank, formed and completed on the device: every rank forms its owned
// contributions into a device region with the same layout on all ranks, the region is completed
// across ranks through the run's distribution, and the S of the (i, s) keys this rank owns come back
// as host DotOps (the others stay empty, see Distribution::s_key_owner); with `place` the rows of the
// rank's parts instead. Collective.
// Requires a CUDA device; multi-rank only (at 1 rank the reduce is a no-op, but the plain
// build_comp_S_facs_*_gpu is used there). `ctx` as above (A/B stash source resolution).
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_env_gpu_reduced(const RunContext& run,
                                                                      const RenormBlock& X,
                                                                      int p,
                                                                      const Integrals& ints,
                                                                      const std::vector<int>& externals,
                                                                      const GpuBondCtx* ctx = nullptr,
                                                                      const SPlacer& place = {});
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_sys_gpu_reduced(const RunContext& run,
                                                                      const RenormBlock& X,
                                                                      int p,
                                                                      const Integrals& ints,
                                                                      const std::vector<int>& externals,
                                                                      const GpuBondCtx* ctx = nullptr,
                                                                      const SPlacer& place = {});

// The SU(2) complementary S' of the block X grown by the site p (sysSide: p last) by the same
// device-region forming and completion, keyed {i, 0}: the rank's S-key-owned keys with their
// factors (one per dot and rank pattern, ranks set), every other key empty; with `place` the rows of
// the rank's parts instead. Every rank forms its share from the sources it owns. Requires a CUDA
// device; any rank count.
std::map<std::array<int, 2>, DotOp> comp_S_facs_su2_gpu_reduced(const RunContext& run,
                                                                const RenormBlock& X,
                                                                int p,
                                                                const Integrals& ints,
                                                                const std::vector<int>& externals,
                                                                bool sysSide,
                                                                const GpuBondCtx* ctx = nullptr,
                                                                const SPlacer& place = {});

// GPU forming of the folded block Hamiltonian H factor list (keep_h_fold=true) — the centre-site h, the
// renormalized H^L/R, and the internal coupling (cre·comp_S, S_p·cre, A·comp_P, B·comp_Q + h.c.) as a
// device-resident reduction over the stored compop. Same result as the H of build_{env,sys}_dotblocks with
// keep_h_fold=true. Single DotOp; requires a CUDA device.
DotOp build_comp_H_facs_env_gpu(const RunContext& run, const RenormBlock& X, int p, const Integrals& ints);
DotOp build_comp_H_facs_sys_gpu(const RunContext& run, const RenormBlock& X, int p, const Integrals& ints);

// The normal families (cre, and with with_pairs the base-only A, B) and the block Hamiltonian H of
// X ⊗ {p} on the 4·M product basis: the factor lists of the matvec (with_factors) or the
// dot-transfer blocks of the dense grow. keep_h_fold: the factor build also folds the block-site
// coupling into H (the reference of the device H forming).
SysDotOps build_sys_dotblocks(const RunContext& run,
                              const RenormBlock& X,
                              int p,
                              const Integrals& ints,
                              bool with_factors = false,
                              bool with_pairs = true,
                              bool keep_h_fold = false);

// Environment block E = {p} ⊗ X (p the dot, to the left of X — the leftward-grown
// environment c2+R). Mirror of SysDotOps; the dot is now the most significant tensor
// factor, so operators decompose as O = Σ_{c,d} kron(|c⟩⟨d|, O_{cd}) and reassemble
// with materialize_env (build_env_dotblocks fills cre, A, B and H). Carries the NC
// complementary set on the environment:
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

// The environment counterpart of build_sys_dotblocks. only_h builds only the block Hamiltonian H
// (+ qn), skipping cre/A/B — used by the warm-up to get H cheaply for the truncation C before it
// grows the block with grow_renorm_left_bs.
EnvDotOps build_env_dotblocks(const RunContext& run,
                              const RenormBlock& X,
                              int p,
                              const Integrals& ints,
                              bool with_factors = false,
                              bool with_pairs = true,
                              bool only_h = false,
                              bool keep_h_fold = false);

// Full unified fused form+project: all families (normal cre/A/B + complementary S + the
// folded H) formed directly from X's stored compop (no host build_*_dotblocks / bs_axpy materialization) and
// projected in one chunked device-resident pass that shares the op pool. Returns the projected
// (renormalized) ops keyed {family, k0..3}: cre=0, A=1, B=2, S=3, H=4 — the grow demuxes into Y. Same
// result as the host grow; requires a CUDA device. Y.orbs = {p}∪X.orbs (env) or X.orbs∪{p} (sys).
// ab_ctx / ab_layout (optional): keep the projected A,B (families 1,2) device-resident in ab_ctx's
// buffer and report {family,k0..3,bra,ket}→offset(doubles) in ab_layout, so the grow hands A,B straight to
// the complementary P,Q forming without a GPU→host→GPU round-trip. A,B still download to the returned map.
// src_ctx (optional): the predecessor block's resident stash (from the previous grow). Its A,B blocks
// are referenced as projection sources instead of being re-staged+re-uploaded — renormalized operators
// stay on the GPU across bonds. Bit-identical (the resident copy == the host source).
// stash_cap: the doubles the A/B stash may take (the grown A/B stay on the device when they fit).
// ab_sink: takes the A/B the stash does not hold, each operator once the projection has completed
// it; the returned map keeps its stub.
// with_s = false (U(1)): no complementary S is formed or projected (the caller takes it from the
// matvec's S', project_kept_s).
// Device-resident S/H completion of the grow (multi-rank): the projected S and H output blocks
// are accumulated into rank-uniform device regions (slabs of whole keys, laid out from the
// output basis by Δq), completed with a device allreduce, and only this rank's owned S keys
// plus the replicated H come back to the host — no per-bond K·M² download of every partial
// and no host union merge. Foreign S keys return as structural stubs. The caller
// fills `externals` and `out_secs` (the kept basis); `used` reports that the device path ran
// (else the outputs are in the returned map and need the host merge).
struct ShDevice {
    std::vector<int> externals;
    std::vector<SecRange> out_secs;
    std::map<std::array<int, 2>, BlockSparseOp> S;
    BlockSparseOp H;
    bool used = false;
    // Complete H only: the caller fills S (project_kept_s).
    bool h_only = false;
    // Set by the growth by panels with s_rows: the rank that holds each output sector's rows of S.
    std::vector<int> s_rows;
    // Set by the growth by panels with cd_rows: per (orbital, spin) the rows of cre this rank holds.
    std::map<std::array<int, 2>, BlockSparseOp> cre_rows;
};

// The completed complementary S' of one dot-extended half of a bond, as the matvec built it, kept
// through the solve for the grow of that half (U(1), above one rank). S: per key (i, s) the factors
// this rank holds, on the block's sectors: the whole key on its S-key owner, or with the S split the
// rows of this rank's parts (split, the bond's parts of the half's keys). Other keys are empty.
struct KeptS {
    std::map<std::array<int, 2>, DotOp> S;
    SSplit split;
    bool valid = false;
};

// The grown block's complementary S from the kept S' of its half: every rank projects the factor rows
// it holds with C (Σ_dot C_aᵀ·S'_ab·C_b on the device), the ranks of a split key's parts send their
// partial projections to the key's S-key owner, which sums them. Returns S(i, s) for every external i
// and channel s: on the S-key owner every Δq-allowed sector pair of out_secs (zeros included), on the
// other ranks the structural stub of the same blocks — the layout the device S/H completion returns.
// secs: the block's sectors (the factors' basis). Collective.
// tiles/held (with grow_s_rs = 1): every key is held by row tiles instead (row_tiles over the ranks of
// its parts, or its S-key owner alone): holder j keeps the j-th tile it summed and nothing is sent to
// the owner; tiles receives every key's tiles, held this rank's windows, and every key comes back as
// its structural stub.
std::map<std::array<int, 2>, BlockSparseOp> project_kept_s(const RunContext& run,
                                                           const KeptS& kept,
                                                           const std::vector<SecRange>& secs,
                                                           const BlockC& C,
                                                           const std::vector<SecRange>& out_secs,
                                                           const std::vector<int>& externals,
                                                           std::map<std::array<int, 2>, RowTiles>* tiles = nullptr,
                                                           std::map<std::array<int, 2>, HeldRows>* held = nullptr);
// The doubles of the S(i, s) region over out_secs: every sector pair the annihilation of channel s
// allows.
long kept_s_key_doubles(const SymmetryRules& rules, const std::vector<SecRange>& out_secs, int s);
// Whether the device growth runs by panels (grow_panels, U(1), above one rank).
bool grow_by_panels(const RunContext& run);
// Whether the device growth forms the factors of H by the grid's columns (h_sum and h_cols, U(1), above one
// rank, not by panels).
bool grow_h_by_cols(const RunContext& run);
// Whether the growth by panels keeps the grown S divided by the rows of its panels (grow_panels and s_rows, U(1),
// above one rank): the device growth then sets RenormBlock::s_rows.
bool grow_keeps_s_rows(const RunContext& run);
// Whether the device growth keeps the grown S as the row tiles of its S′ parts (s_rows with the grown S from the
// matvec's S′, grow_s_mv = 1 and grow_s_rs = 1, not by panels; U(1), above one rank): the growth then sets
// RenormBlock::s_tiles, and the warm-up's blocks hold their S by tiles too.
bool grow_keeps_s_tiles(const RunContext& run);
// The cut of the panel rule: the sectors `kept` in (N, 2Sz) order cut into np contiguous runs, rank r taking
// the r-th. The runs keep the largest run's work (work[k] of sector k) at its least possible value, and each
// run ends at the cut nearest the even share of the work that keeps that bound and leaves runs enough for
// the ranks after it (an earlier cut on a tie). With at least np sectors every rank takes one at least; with
// fewer, ranks are left without one. The rank of each sector, indexed like kept.
std::vector<int> grow_panel_cut(const std::vector<SecRange>& kept, const std::vector<double>& work, int np);
// The panel rule of the growth by panels: the kept sectors of C cut by grow_panel_cut, a sector's work the
// elements of its isometry blocks. A source sector then feeds the panels of one or two neighbouring runs.
// Reads the blocks' dimensions only. The holder of each kept sector, indexed like C.keptSecs.
std::vector<int> grow_panel_holders(const BlockC& C, int np);
// X's S held by the rows of `holders` (RenormBlock::s_rows, indexed like X.secs), as the growth by panels leaves
// it: every rank keeps, of every S key, the blocks of its sectors' rows on the Δq-allowed layout (zeros included).
// The values come from each key's S-key owner, which holds the key whole. Collective.
void hold_s_rows(const RunContext& run, RenormBlock& X, std::vector<int> holders);
// The growth by panels (Config::grow_panels), U(1), above one rank: the kept sectors of C are dealt to
// the ranks by the panel rule (grow_panel_holders), and every rank forms and projects every output operator
// of the grown block (cre, A, B, S, H) for the rows of its kept sectors. The stored operators of X reach a
// rank on the device by the rows it reads (from their owners: the A/B pairs, cre and S; H every rank
// holds), the isometry by the kept sectors those rows reach (iso_view). The projected A/B rows go to their
// pair owners on the device and land in ab_ctx; ab_layout receives each owned block's place there
// ({family, key, bra, ket} → offset in doubles) when the owned A/B fit stash_cap doubles (else ab_ctx is
// released and ab_layout stays empty). The projected cre and S rows go to their S-key owners, H to every
// rank. Returns this rank's A/B (on the host too) and cre (the others' as stubs of their layouts); S and
// H go into shd (out_secs and externals set by the caller; used set here), S on its Δq-allowed layout as
// the device completion leaves it. src_ctx: where this rank's stubbed A/B of X are resident. Collective.
std::map<std::array<int, 5>, BlockSparseOp> form_project_panels_gpu(
    const RunContext& run,
    const RenormBlock& X,
    int p,
    const Integrals& ints,
    const std::vector<int>& externals,
    const BlockC& C,
    bool sysSide,
    const GpuBondCtx* src_ctx,
    ShDevice& shd,
    GpuBondCtx& ab_ctx,
    std::map<std::array<int, 7>, std::size_t>& ab_layout,
    std::size_t stash_cap);
std::map<std::array<int, 5>, BlockSparseOp> form_project_all_sys_gpu(
    const RunContext& run,
    const RenormBlock& X,
    int p,
    const Integrals& ints,
    const std::vector<int>& externals,
    const BlockC& C,
    GpuBondCtx* ab_ctx = nullptr,
    std::map<std::array<int, 7>, std::size_t>* ab_layout = nullptr,
    const GpuBondCtx* src_ctx = nullptr,
    std::size_t stash_cap = 0,
    ShDevice* shd = nullptr,
    const AbSink* ab_sink = nullptr,
    bool with_s = true);
std::map<std::array<int, 5>, BlockSparseOp> form_project_all_env_gpu(
    const RunContext& run,
    const RenormBlock& X,
    int p,
    const Integrals& ints,
    const std::vector<int>& externals,
    const BlockC& C,
    GpuBondCtx* ab_ctx = nullptr,
    std::map<std::array<int, 7>, std::size_t>* ab_layout = nullptr,
    const GpuBondCtx* src_ctx = nullptr,
    std::size_t stash_cap = 0,
    ShDevice* shd = nullptr,
    const AbSink* ab_sink = nullptr,
    bool with_s = true);

// The projection GEMM flops of the device grows so far on this rank, by output family (cre, A, B,
// S, H, P, Q), counted with profiling or debug output on.
void grow_family_flops(double out[7]);

// Host counterpart of form_project_all_sys_gpu / form_project_all_env_gpu (sysSide selects the dot
// order): the same recipe, formed and projected by the host executor. Returns the projected cre/A/B/S/H
// keyed {family, k0..3} as the device version does, but every output on every rank; at more than one
// rank S and H are partial (owned contributions only) and the caller completes them.
std::map<std::array<int, 5>, BlockSparseOp> form_project_all_host(const RunContext& run,
                                                                  const RenormBlock& X,
                                                                  int p,
                                                                  const Integrals& ints,
                                                                  const std::vector<int>& externals,
                                                                  const BlockC& C,
                                                                  bool sysSide);

// Per-sweep counters of the comp-S stack former, for the profile's forming rows: 0 = gather
// pieces, 1 = gather segments, 2 = doubles gathered, 3 = entries left to the executor (thin +
// unresolved), 4 = executor residual calls. Accumulated in comp_S_region_reduce; the per-sweep
// print takes deltas.
void comps_form_counts(double out[8]);
// This rank's matvec comp-S forming work so far by source class [A/B, cre/des, S, replicated]:
// Σ over its weighted contributions of the elements of the region slot each is formed into.
void comps_form_work(double out[4]);

// Reassemble a DotOp into the full 4M×4M operator (for gating). materialize: dot is
// the least significant factor (system, X⊗dot); materialize_env: dot most significant
// (environment, dot⊗X).
DenseMatrix materialize(const DotOp& O);
DenseMatrix materialize_env(const DotOp& O);

// The centre site's reduced matrices over its three multiplets, in SymmetryRules::dot_qn order.
struct SU2Dots {
    DenseMatrix I, P;     // identity, (-1)^N
    DenseMatrix cre, des; // a†, ~a          (rank 1/2)
    DenseMatrix ndes;     // n ~a            (rank 1/2)
    DenseMatrix a0;       // [a† ⊗ a†]^0      (rank 0; the rank-1 pair vanishes on one orbital)
    DenseMatrix aa0;      // [~a ⊗ ~a]^0      (= −adj(a0), the pinned annihilator-pair relation)
    DenseMatrix b0, b2;   // [a† ⊗ ~a]^0, ^1  (rank 0, 1)
};
const SU2Dots& su2_dots();

} // namespace compop
