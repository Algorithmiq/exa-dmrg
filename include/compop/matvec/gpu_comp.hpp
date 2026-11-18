#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace compop {

class GpuBondCtx; // per-bond device-resident operator context (store/residency.hpp)

// Block-sparse matvec plan for the device executor: Ψ/σ and the stage intermediates U/V are
// BLOCK-SPARSE (packed per (sector,sector) block) instead of dense per-term M_L×M_R — VRAM is
// ~S× smaller (the operators are block-diagonal in the SZ sectors). It is the device form of
// CompBatched::apply_bs: per term, stage-1 GEMMs U = op(Ψ_block)·op(O^R_block), stage-2
// V = op(O^L_block)·U, then ζ-reduction into the canonical σ blocks. Ψ/σ are packed in
// DotBlockVec canonical order; U/V slots are assigned per (term, sector-pair). All offsets are
// element offsets into the packed buffers (GPU-ready). Validated on the CPU
// (apply_bs_via_plan == apply_bs) before the device executor consumes it.
struct GpuCompBsPlan {
    int total_psi = 0, total_U = 0, total_V = 0, total_sig = 0; // packed buffer sizes (doubles)

    std::vector<const double*> op_data; // deduped operator blocks (host row-major)
    std::vector<int> op_size;
    // d_op bytes (doubles) per operator family, for the [BSMEM] diagnostic / VRAM tuning (which
    // family dominates d_op). 0=a(cre) 1=A 2=B 3=S 4=P 5=Q 6=H. Accumulated as each distinct
    // block is added to d_op (post content-dedup), so it sums to op_size.
    long op_fam[7] = {0, 0, 0, 0, 0, 0, 0};
    std::unordered_map<const double*, signed char> op_fam_dbg; // audit only: ptr → family
    // Profiling ≥ 3, parallel to op_data: (origin, family, owned) of each operand (OpTag in
    // comp.hpp; origin −1 = untagged) — the executor's [vram-ledger] attribution.
    std::vector<std::array<signed char, 3>> op_tag;
    // COMPOP_COST_DUMP: (Quad::key, Σ 2·m·n·k of the key's g1/g2 entries) per apply.
    std::vector<std::pair<int, double>> key_flops;

    struct Blk {
        int off, rows, cols;
    };
    std::vector<Blk> psi_blk; // packed input layout (DotBlockVec canonical order; ld = cols)
    std::vector<Blk> sig_blk; // packed output layout (canonical order)

    // Stage-1: U[u_off] (rows×cols, ld=cols) = sgn · A · op(B). A = packed Ψ block at a_off
    // (rows×k, ld=a_ld); B = op_data[b_op] (b_ld-wide), transB. Identity O^R terms emit NO stage-1
    // entry — their stage-2 GEMMs read the packed Ψ directly (G2::b_psi), so b_op is always ≥ 0.
    struct G1 {
        int color, rows, cols, k;
        int a_off, a_ld;
        double sgn;
        int b_op, b_ld;
        bool transB;
        int u_off;
    };
    std::vector<G1> g1;

    // Stage-2: V[v_off] (rows×cols, ld=cols) = sgn · op(A) · B. A = op_data[a_op] (a_ld-wide),
    // transA; B = U[b_off] (k×cols, ld=cols) — or the packed Ψ at b_off when b_psi (identity-O^R
    // term: the stage-1 copy is skipped; the input coupling parity rides in sgn). Identity O^L
    // terms emit NO stage-2 entry (the reduction reads U, Red::from_u), so a_op is always ≥ 0.
    // sgn = the odd-h.c. column parity (-1)^{N_L(ket)} × the b_psi input parity — constant per
    // operand block — as the batched-GEMM group alpha; no parity-scaled operator copies exist.
    struct G2 {
        int color, rows, cols, k;
        int a_op, a_ld;
        bool transA;
        int b_off, v_off;
        double sgn = 1.0;
        bool b_psi = false;
    };
    std::vector<G2> g2;

    // ζ-reduction: sig[s_off] (rows×cols) += zeta · SRC[v_off]; SRC = V, or U when from_u
    // (identity-O^L term — its stage-2 copy is skipped; O^R is non-null there, so the U slot is
    // a real GEMM output, never Ψ-backed).
    struct Red {
        int v_off, s_off, rows, cols;
        double zeta;
        bool from_u = false;
    };
    std::vector<Red> red;

    // Term chunking (the VRAM bound): terms are processed in chunks so the U/V intermediates are
    // REUSED across chunks — total_U/total_V is one chunk's worth (bounded), not Σ over all nterm.
    // Within a chunk the g1/g2 u_off/v_off are LOCAL to the reused [0,total_U)/[0,total_V) buffers;
    // s_off (into σ) and a_off (into Ψ) stay global. Each Chunk is a contiguous [lo,hi) range into
    // g1/g2/red. A consumer zeroes U/V, runs the chunk's g1→U / g2→V / red(+=ζV→σ), reuses, repeats.
    // Rolling forming: formed comp-op blocks are chunk-local too — win_doubles is the chunk's
    // window footprint, [w_lo,w_hi) slices cwin_op/cwin_off (this chunk's formed op ids + their
    // window offsets) and [f_lo,f_hi) slices cform (the forming entries the executor re-runs into
    // the window right before this chunk's GEMMs, inside EVERY apply).
    struct Chunk {
        int g1_lo, g1_hi, g2_lo, g2_hi, red_lo, red_hi;
        int u_used = 0, v_used = 0; // this chunk's U/V extents — the executor zeroes only these
                                    // prefixes (total_U/total_V is the max, most chunks use less)
        long win_doubles = 0;
        int w_lo = 0, w_hi = 0, f_lo = 0, f_hi = 0;
    };
    std::vector<Chunk> chunks;

    // Device FORMING: op_data blocks flagged op_formed are NOT uploaded — they are formed IN d_op
    // from OTHER op_data blocks (the forming inputs, which ARE uploaded) via weighted reductions,
    // BEFORE the σ-GEMMs. out_op is a formed block = Σ over its Form entries of w · op(op_data[src_op])
    // (transpose ⇒ out[r,c] += w·src[c,r]). This is the complementary-operator forming
    // (P/Q/S = Σ integral·stored-op) done on the GPU from the resident operators — no host
    // materialization, no separate forming-input round-trip. Empty ⇒ every op block is uploaded.
    struct Form {
        int out_op; // op_data index of the FORMED block (op_formed[out_op] == 1)
        int src_op; // op_data index of an uploaded source block
        double w;
        int transpose;  // 1 ⇒ out[r,c] += w·src[c,r] (src is cols×rows)
        int rows, cols; // out block dims
    };
    std::vector<Form> form;
    // STACKED device forming (the spin-adapted plan): every out_op block (rows × cols, formed) of
    // one SForm is out_g += Σ_s W[g, s] · op(op_data[src_op[s]]), op = transpose when src_tr[s] —
    // one gather + GEMM + scatter instead of n_out × n_src Form entries. W is row-major
    // out_op.size() × src_op.size(). Ctor-formed like `form` (resident forming only).
    struct SForm {
        int rows = 0, cols = 0;
        std::vector<int> out_op, src_op;
        std::vector<char> src_tr;
        std::vector<double> W;
    };
    std::vector<SForm> sform;
    // Per op_data block: 0 = uploaded; 1 = formed in the rolling window (re-formed per chunk
    // inside every apply); 2 = formed ONCE into its d_op slot by the executor ctor (the partial
    // residency of rolling mode — see form_resident below).
    std::vector<char> op_formed;

    // RESIDENT (default whenever it fits) vs ROLLING forming. Resident: formed blocks get d_op
    // slots and ONE forming pass per bond in the ctor (cwin/cform stay empty). Rolling
    // (form_resident=false): formed blocks live in a reused window buffer (window_doubles = max
    // chunk footprint) that each chunk RE-FORMS as part of every apply — the paper's "form
    // intermediates" step, run per contraction batch so the formed comp-ops never sit resident
    // through the Davidson. PARTIAL residency softens the re-forming cost: the plan promotes
    // the formed blocks with the largest window footprint (size × chunk appearances) to
    // ctor-formed d_op residents (op_formed == 2) within the spare-VRAM budget, so a block that
    // many chunks reference is formed once per bond, not once per chunk per apply.
    bool form_resident = true;
    std::vector<int> cwin_op;   // per-chunk formed op ids (sliced by Chunk.w_lo/w_hi)
    std::vector<long> cwin_off; // parallel: the op's offset in the chunk window
    struct CForm {              // per-chunk forming entries (sliced by Chunk.f_lo/f_hi)
        long out_off;           // window offset of the formed block (chunk-local)
        int src_op;             // op_data index of an uploaded source block
        double w;
        int transpose;
        int rows, cols;
    };
    std::vector<CForm> cform;
    long window_doubles = 0; // window buffer size = max over chunks of win_doubles

    // Free the heavy build-time descriptor arrays once the GpuCompBs ctor has uploaded them to
    // the device; pack_psi/unpack_sig only need total_psi/sig + psi_blk/sig_blk afterwards.
    void release_build_arrays() {
        g1 = {};
        g2 = {};
        red = {};
        sform = {};
        op_data = {};
        op_size = {};
        chunks = {};
    }
};

// A hash of everything the executor reads from a compiled plan (entries, chunks, operand sizes,
// forming entries and stacks, colours; not the operand addresses). Two plans with the same
// fingerprint run the same GEMMs and reductions.
std::uint64_t plan_fingerprint(const GpuCompBsPlan& plan);
// With COMPOP_PLAN_HASH set, one [planhash] line per compiled plan on stderr: rank, symmetry, a
// per-process sequence number, the entry counts and the fingerprint.
void plan_fingerprint_report(const GpuCompBsPlan& plan, const char* sym);

// Host replay of a plan on packed buffers — the stage-1/stage-2 GEMMs and the ζ-reduction in
// exactly the device kernels' arithmetic, chunk by chunk over the reused U/V buffers. The
// executor's reference, and the validation of every plan builder against its matvec.
std::vector<double> replay_plan_host(const GpuCompBsPlan& plan, const std::vector<double>& packed_psi);

// The plan run on the HOST for production: BLAS GEMMs, the entries of a stage grouped by output
// slot so slots run in parallel and the GEMMs into one slot accumulate in plan order. Built once
// per bond over a plan whose operands are host-materialized; apply() is the bond's matvec.
class HostPlanExec {
public:
    explicit HostPlanExec(const GpuCompBsPlan& plan);
    std::vector<double> apply(const std::vector<double>& packed_psi) const;

private:
    const GpuCompBsPlan& plan_;
    // per chunk: the stage-1 / stage-2 / reduction entry indices sorted by output slot, and the
    // [lo, hi) ranges of equal slots
    struct Stage {
        std::vector<int> order;
        std::vector<int> group;
    };
    std::vector<Stage> g1_, g2_, red_;
};

// Block-sparse GPU executor: runs a GpuCompBsPlan on the device. The ctor uploads the operator
// blocks + builds the colored/scaled batched-GEMM pointer arrays and the identity/reduction
// descriptor arrays once; apply() transfers only the PACKED Ψ (in) and σ (out) — VRAM is the
// packed block-sparse U/V (~S× smaller than a flat per-term nterm×M_L×M_R layout). Parity signs
// are carried as the per-group GEMM alpha (cublasDgemmBatched shares one alpha, so GEMMs are
// grouped by sign too).
class GpuCompBs {
public:
    // op_ctx (optional): operator blocks whose host ptr is in the ctx are REFERENCED at their
    // resident device address instead of being uploaded to d_op — comp-ops formed on the GPU are
    // never host-materialized. nullptr ⇒ upload everything. Bit-identical either way (same
    // device bytes).
    explicit GpuCompBs(const GpuCompBsPlan& plan, const GpuBondCtx* op_ctx = nullptr);
    ~GpuCompBs();
    GpuCompBs(const GpuCompBs&) = delete;
    GpuCompBs& operator=(const GpuCompBs&) = delete;

    // psi = packed input (plan.total_psi doubles, canonical order); sig = packed output
    // (plan.total_sig doubles). The caller packs/unpacks the DotBlockVec (CompBatched helpers).
    void apply(const double* psi, double* sig);
    // Device-pointer variant (device Davidson): d_psi/d_sig are DEVICE buffers; no PCIe
    // transfer. The ctor's pointer arrays bake in the internal buffers, so this D2D-copies
    // in/out of them — negligible next to the GEMMs.
    void apply_dev(const double* d_psi, double* d_sig);
    // One slice of the streamed cre/des region (compop_cd_stream_run): dev holds the cre prefix
    // [lo, hi). Copies this executor's term operands from it and runs the forming that reads it.
    void stream_slice(const double* dev, std::size_t lo, std::size_t hi);

private:
    void pipeline_();    // the chunked stage-1/stage-2/ζ pipeline over the internal buffers
    void audit_apply_(); // config nan_check
    void report_nonfinite_ops_(const std::vector<int>& bad, const char* when) const; // config nan_check
    struct Impl;
    Impl* impl_;
};

// Collective-safe device-Davidson bail-out: gpu_davidson_ground throws THIS type only at points
// where all MPI ranks throw together (the resource votes at subspace setup), so the caller can
// fall back to the host loop in lockstep. Any other exception from the device loop is
// rank-local and must not be swallowed under MPI (the other ranks sit in collectives).
struct GpuDavidsonFallback : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Device-resident Davidson: the Krylov subspace (V and W = H·V, up to maxdim columns) lives on
// the GPU; per iteration only the k×k Rayleigh matrix and scalars cross PCIe — the σ-vector
// round-trips to the host only for the multi-rank Allreduce (the µ-terms are rank-distributed,
// so each rank's matvec yields a partial σ that is summed before the subspace update). The k×k
// eigh stays on the host. h_diag/h_psi are the PACKED preconditioner diagonal and guess (h_psi
// receives the converged vector). maxdim is clamped to the free VRAM (collectively — all ranks
// agree on the minimum); resource exhaustion at setup throws GpuDavidsonFallback on ALL ranks
// (the caller falls back to the host Davidson in lockstep). Convergence/restart decisions are
// rank-synchronized (rank 0's residual norms, restart by all-rank vote). Gram-Schmidt is
// classical-twice (CGS2) vs the host's modified-twice — equally robust, last-digit numeric
// differences (the GPU path is tolerance-gated anyway).
// diag_partial: h_diag holds only this rank's TERM SHARE of the preconditioner diagonal, and the
// solver completes it across the ranks itself — into the slice it actually preconditions with, so
// the completion costs a reduce-scatter instead of an all-reduce plus a host pack round-trip. Pass
// false when the caller already summed it.
double gpu_davidson_ground(GpuCompBs& hx,
                           int n,
                           const double* h_diag,
                           double* h_psi,
                           int max_it,
                           int maxdim,
                           double rtol,
                           bool diag_partial = false);
// Iteration count of the most recent gpu_davidson_ground solve (the driver's [bondT] line).
int gpu_davidson_last_iters();

// Peak device memory observed this process (0 on the CPU-only stub). pool = Σ data-buffer slots
// (isolates the chunking effect); vram = peak (total−free) via cudaMemGetInfo (incl. CUDA/cuBLAS
// context — the true VRAM, WSL2-reliable unlike the nvidia-smi CLI). Both in bytes.
std::size_t gpu_bs_pool_peak_bytes();
std::size_t gpu_bs_vram_peak_bytes();
double gpu_comp_gemm_flops(); // cumulative 2mnk executed by GpuCompBs::apply (TFLOPS counter)
// The same work split by the operand family of each GEMM (stage 1: the env operator, stage 2: the
// sys operator; a A B S P Q H, index 7 = untagged). Profiling >= 3 only (the plan's op_tag).
void gpu_comp_gemm_flops_by_family(double out[8]);
// The work executed since the last call, per term key (Quad::key; COMPOP_COST_DUMP only), and reset.
std::vector<std::pair<int, double>> gpu_comp_take_key_flops();
std::size_t gpu_bs_op_peak_bytes(); // running max d_op (resident operator pool) — the meaningful
                                    // operator VRAM (total VRAM is dominated by the dynamic U/V budget)
// The device Davidson's hard minimum subspace: below this it falls back to the host (see the
// fit check in gpu_davidson_ground). The PLAN reserves VRAM for exactly this many Krylov
// vectors — the runtime clamp then grows the subspace opportunistically into whatever is
// really free, so the reserve needs no per-system tuning.
inline constexpr int kDavMinSubspace = 8;
// VRAM the device Davidson leaves untouched next to its subspace: library workspaces (cuBLAS,
// NCCL) and allocator granularity. The plan reserves it together with the minimum subspace, and
// the runtime fit subtracts it from the free VRAM — the two must agree, or the plan hands U/V a
// budget that the solve cannot live in.
constexpr std::size_t kDavVramMarginBytes = std::size_t{1} << 30;
// The device Davidson distributes its subspace by ROWS: every rank owns one contiguous slice of
// each vector, so the replicated V/W cost (2·dim·n per rank) becomes 2·dim·n/np. The packed
// length is padded up to a multiple of np — the tail entries are zero everywhere and drop out of
// every dot product — so all slices have equal length and the collectives take equal counts.
// Above one rank the solver additionally holds two FULL vectors: the matvec reads a whole input
// and writes a whole partial output. At one rank there is no slicing and no full pair (the
// Krylov columns are passed to the matvec directly).
inline std::size_t dav_slice_len(int n, int np) {
    return np <= 1 ? static_cast<std::size_t>(n)
                   : (static_cast<std::size_t>(n) + np - 1) / static_cast<std::size_t>(np);
}
// Working-set bytes of a `dim`-vector subspace: V+W slices, the six work vectors on the slice,
// the full pair above one rank, and the library margin. The plan reserves this for the minimum
// subspace and the solver's fit rule inverts it — one formula, so a plan that promises residency
// always leaves the solve room to live in.
inline std::size_t dav_working_bytes(int dim, int n, int np) {
    const std::size_t nl = dav_slice_len(n, np);
    const std::size_t full = np <= 1 ? std::size_t{0} : 2 * nl * static_cast<std::size_t>(np);
    return ((2 * static_cast<std::size_t>(dim) + 6) * nl + full) * sizeof(double) + kDavVramMarginBytes;
}
// What the device Davidson allocates at most for a subspace of `maxdim` columns: V and W slices,
// four work vectors, the coefficients and the projected matrix, and the full pair above one rank.
inline std::size_t dav_device_bytes(int maxdim, int n, int np) {
    const std::size_t nl = dav_slice_len(n, np), d = static_cast<std::size_t>(maxdim);
    const std::size_t full = np <= 1 ? std::size_t{0} : 2 * nl * static_cast<std::size_t>(np);
    return ((2 * d + 4) * nl + d + d * d + full) * sizeof(double);
}
// Largest subspace dimension whose working set fits `free_bytes` (0 when even one does not).
inline long dav_fit_dim(std::size_t free_bytes, int n, int np) {
    const std::size_t base = dav_working_bytes(0, n, np);
    if (free_bytes <= base)
        return 0;
    return static_cast<long>((free_bytes - base) / (2 * dav_slice_len(n, np) * sizeof(double)));
}
std::size_t gpu_bs_clean_free_bytes(); // LIVE free VRAM + the matvec's own pool holds (0 = no device)
std::size_t gpu_bs_pool_bytes();       // the matvec pool's current holds (VRAM accounting)
// Plan-driven cre/des-region release: the plan arms it when formed-set residency fails by no
// more than the region's size; the matvec ctor takes the arming and frees the region before
// its U/V allocation (its region operands were copied into d_op). Cleared every bond.
void gpu_bs_cd_release_arm();
bool gpu_bs_cd_release_take();
bool gpu_bs_cd_release_armed(); // the arming, read without consuming it
// True while the live matvec executor reads operands in place from the cre/des region (it kept
// the region instead of copying them): the region must not be freed then.
bool gpu_bs_cd_region_referenced();
// Matvec kernel split (process-cumulative, profiling mode): seconds per class
// [win-memset+forming | memset-U | memset-V | zeta-reduction] and counters
// [applies | chunk iterations | forming launches | zeta launches].
void gpu_mv_kern_split(double out[4], long cnt[4]); // free VRAM baseline captured before the pool grew (0 = no device)
std::size_t gpu_bs_dop_slot_doubles(); // grow-only d_op pool-slot size (doubles); the U/V budget reserves it

// Free the matvec device-buffer pool (between the matvec and the grow) so the matvec and grow phases
// SHARE VRAM — peak ≈ max(matvec, grow) ≈ operators+U/V, not their sum. Keeps the d_op reserve for the
// U/V budget. Call at the start of the GPU grow. No-op without CUDA.
void gpu_bs_release_matvec_buffers();

// Adaptive U/V chunk budget (doubles per stage buffer): reserve `reserve_doubles` (op_data + ψ + σ) +
// a 12.5% safety margin out of the clean free VRAM (captured at the first call, pool empty), then split
// the remainder between the two reused U/V buffers. So the chunks shrink as d_op grows, keeping the
// whole per-bond footprint inside VRAM (→ plain device memory). Returns 0 (→ caller keeps the fixed
// 16M floor) when there is no device or d_op + ψ/σ already (nearly) fill the card; the GpuCompBs ctor
// then decides plain-vs-managed on the EXACT op_tot. COMPOP_GPU_CHUNK_DOUBLES overrides it.
std::size_t gpu_adaptive_uv_budget_doubles(std::size_t reserve_doubles);
// Ledger of the resident device buffers that live OUTSIDE the executor pool through the solve
// window (formed P/Q outputs, the cre/des and A/B regions, the A/B stash, the forming scratch).
// The driver sets it before each bond's GPU plan; the plan reserves it next to d_op, Ψ/σ and
// the Davidson subspace so the U/V budget never hands out VRAM these buffers already hold.
void gpu_bs_set_external_resident_bytes(std::size_t bytes);
std::size_t gpu_bs_external_resident_bytes();
// Largest per-bond FORMED operator set seen so far (bytes). This is the set a solve either holds
// resident on the device or would have to stream in per apply, so it is the numerator of the
// streaming bandwidth demand the profile reports.
std::size_t gpu_bs_formed_peak_bytes();

} // namespace compop
