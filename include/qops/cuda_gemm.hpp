#pragma once

#include <array>
#include <functional>
#include <unordered_map>
#include <vector>

#include "common/matrix.hpp" // BatchGemm (the shared CPU/GPU batched-GEMM spec)

// qops GPU batched-GEMM backend (arXiv:2311.02854): the generic shape-grouped batched GEMM and
// the device-resident executor (operators uploaded once per bond, GEMMs reference them by pointer,
// weighted reductions on the device). Used only by the qops engine (the comp plan/executor and the
// grow/forming TUs); the shared cuda_available() lives in common/cuda_runtime.hpp.

namespace dmrg {

// Free the resident-executor device pool (gpu_resident_batched_gemm's g_res buffers) so the GROW phase
// (which uses it) and the matvec phase SHARE VRAM. Call at the start of the matvec GPU plan build. No-op
// without CUDA. (Peak VRAM ≈ max(matvec, grow), not their sum.)
void gpu_res_release_buffers();

// Select the CUDA device for this process (cudaSetDevice). Must run BEFORE the first CUDA call:
// the shared cuBLAS handle is a first-use static that pins the then-current device, and all
// device pools are per-process singletons on that device. Under MPI this is the local-rank →
// device mapping hook (one call per rank, before the engine touches the GPU). Returns false
// (and leaves the default device active) on error or without CUDA.
bool gpu_set_device(int device);
// Diagnostic sibling: nullptr on success, else the CUDA error string (identifies broken nodes).
const char* gpu_set_device_error(int device);
int gpu_device_count();   // visible CUDA devices; -1 = the runtime itself failed (cuInit-level)
int gpu_current_device(); // cudaGetDevice (-1 without CUDA)

// PCI bus id of the current device ("0000:65:00.0"), NUL-terminated into `out`; false (and "")
// without CUDA or on error. This -- not the ordinal -- is the key the NCCL 1-rank-per-GPU check
// compares: CUDA_VISIBLE_DEVICES, the standard way to bind one card per rank, renumbers every
// rank's card to ordinal 0, so ordinals cannot tell a correct 1:1 binding from a shared card.
constexpr int kGpuPciBusIdBytes = 16; // CUDA's format is 12 chars + NUL
bool gpu_device_pci_bus_id(char* out, int len);

// Sum a device-resident region across MPI ranks in place (the distributed P/Q + comp-S forming's
// partial union region — the layout is identical on every rank). Transport preference: NCCL (NVLink/
// GPUDirect) if a comm was bootstrapped, else CUDA-aware MPI (device pointers direct), else host
// staging. No-op at 1 rank / n == 0.
void gpu_allreduce_region(double* d_region, std::size_t n);
// Depth bound of the region pipelines (slab scratch slots and collective tickets alike).
int gpu_region_max_inflight();
// Owned-key download lane (see cuda_gemm.cu): pinned staging (grow-only), an asynchronous D2H
// from a slab slot tagged with that slot, a stream-0 fence before the slot is written again, and
// a drain before the host reads the staging.
double* gpu_pinned_stage(std::size_t doubles);
std::size_t gpu_pinned_stage_bytes();
void gpu_region_download_async(double* host_pinned, const double* dev, std::size_t n, int slot);
void gpu_region_slot_reuse_fence(int slot);
// Staged upload lane: two pinned buffers of gpu_upload_stage_doubles() each. begin() orders the
// lane after stream 0; stage(i) waits until buffer i's previous copy has left it and returns it;
// issue(i, dev, n) copies its first n doubles to `dev`; drain() waits for every copy.
std::size_t gpu_upload_stage_doubles();
void gpu_upload_stage_begin();
double* gpu_upload_stage(int i);
void gpu_upload_stage_issue(int i, double* dev, std::size_t n);
void gpu_upload_stage_drain();
void gpu_region_download_drain();
// The cre/des hydration's collective on its own ticket: begin returns true when it was issued
// asynchronously (NCCL) and end must be called before the region's VALUES are read; false means
// it completed inside begin (blocking transports).
bool gpu_cd_allreduce_begin(double* d_region, std::size_t n);
void gpu_cd_allreduce_end();
// Asynchronous variant (the compS slab pipeline): begin() enqueues the NCCL sum on a dedicated
// stream, ordered after the producer's stream-0 work, and returns a ticket; end() waits it out.
// The non-NCCL fallbacks are blocking inside begin() and return -1 (end(-1) is a no-op) -- the
// pipeline degrades to the blocking transports' serial order, never to a wrong sum.
int gpu_allreduce_region_begin(double* d_region, std::size_t n);
// Directed variant: the sum lands on `root` only, so the collective moves half of what an
// all-reduce moves. Use it wherever a single rank consumes the region. Same ticket protocol —
// gpu_allreduce_region_end waits for either begin.
int gpu_reduce_region_begin(double* d_region, std::size_t n, int root);
void gpu_allreduce_region_end(int ticket);

// Broadcast a device-resident region from `root` in place — the device-Davidson Krylov vector each
// iteration (rank 0 authoritative → the subspaces stay in lockstep). Same transport preference as
// gpu_allreduce_region: NCCL → CUDA-aware MPI → host staging. No-op at 1 rank / n == 0.
void gpu_bcast_region(double* d_region, std::size_t n, int root = 0);
// Broadcast within this rank's HOST only, from its node leader. Pairs with a directed reduce to
// that leader: the two together complete a region for one node at half an all-reduce's wire cost,
// and the second hop stays on the node's own links. True only when the node-local device
// communicator came up (else the caller must fall back to an all-reduce).
bool qops_nccl_node_available();
void gpu_bcast_region_node(double* d_region, std::size_t n);
// Distributed-vector pair of the region collectives, same transports (NCCL → CUDA-aware MPI →
// host-staged): reduce-scatter sums n_loc·size device doubles and leaves this rank's block in
// d_recv; allgather concatenates every rank's n_loc doubles into d_recv (n_loc·size long). At one
// rank both are a device-to-device copy. The distributed Davidson subspace uses them in place of
// the σ all-reduce and the Krylov broadcast — same wire volume, 1/size of the memory.
void gpu_reduce_scatter_region(const double* d_send, double* d_recv, std::size_t n_loc);
void gpu_allgather_region(const double* d_send, double* d_recv, std::size_t n_loc);

// Sum a HOST buffer across MPI ranks THROUGH the device collective: stage a chunk H2D, NCCL-sum it
// on the device (NVLink/GPUDirect), stage back — the flat rank-merges of host-assembled operators
// (grow S/H, matvec-S fallback). Beats the host MPI_Allreduce when the MPI transport is the
// containerized shared-memory copy-in/copy-out path while the GPUs share NVLink (MPI.md §4.1).
// Call ONLY when qops_nccl_available() — there is no gain routing through the GPU otherwise, and
// the caller keeps the plain host allreduce as its general path.
void gpu_allreduce_host_region(double* h_region, std::size_t n);

// NCCL device-collective transport (MPI.md §4.1 Stufe 1). ncclUniqueId is 128 bytes (stable across
// NCCL 2.x; a static_assert in the .cu pins it). The comm is bootstrapped over MPI: rank 0 generates
// the id, it is broadcast, every rank ncclCommInitRank's on its already-set GPU. No-ops (id zeroed,
// available=false) when built without NCCL (QOPS_USE_NCCL) → gpu_allreduce_region falls back.
inline constexpr int kQopsNcclIdBytes = 128;
void qops_nccl_gen_unique_id(char* out /* kQopsNcclIdBytes */);  // rank 0
void qops_nccl_comm_init(int rank, int size, const char* id128); // all ranks (device must be set)
bool qops_nccl_available();
void qops_nccl_finalize();

// Device-to-device gather: for each {dst_off, src_off, len} copy len doubles src+src_off →
// dst+dst_off. Compacts this rank's OWNED P/Q output blocks out of the full reduced forming
// region into a smaller resident region (F2: owned-only residency → VRAM/np in the matvec).
void gpu_region_copy(double* dst, const double* src, const std::vector<std::array<long, 3>>& segs);

// Plain D2H copy of a device region (n doubles) into a host buffer — the matvec-S device-region
// reduce downloads the reduced full S back to host DotOps (§4.1-2). No-op / caller-zeroed without CUDA.
void gpu_region_download(double* host, const double* dev, std::size_t n);
// The H2D mirror of gpu_region_download: host -> cached pinned bounce (parallel copy-in) -> one
// DMA per chunk into a resident region; pageable direct when pinning is unavailable.
void gpu_region_upload(double* dev, const double* host, std::size_t n);

// Cached, ZEROED device scratch region of n doubles (process lifetime, grow-only — like the
// executor pools). The matvec-S region reduce needs a fresh zeroed region EVERY bond; a per-call
// cudaMalloc/cudaFree pair costs tens of ms each (Free device-syncs) — the cached buffer reduces
// that to one cudaMemset. Contents are invalidated by the next call. Throws without CUDA.
double* gpu_region_scratch(std::size_t n);
// Same cache, two independent slots (the compS slab pipeline's ping-pong: slab k+1 forms into
// one while slab k reduces out of the other). Slot 0 IS gpu_region_scratch's buffer.
double* gpu_region_scratch_slot(std::size_t n, int slot);
// Host seconds spent (re)allocating the region scratch slots so far (cudaFree + cudaMalloc, which
// wait for the device to drain).
double gpu_region_scratch_alloc_seconds();
// Release the cached region scratch when it grew past keep_bytes (0 = always release). The cache
// avoids per-bond cudaMalloc churn for the ~GB comp-S regions — but the P/Q forming regions at a
// CN bond reach tens of GB, and RETAINING that through the rest of the sweep starves the
// matvec/Davidson of VRAM (the BD=3000 OOM). Callers trim right after the monster use; a later
// small region simply re-allocates.
void gpu_region_scratch_trim(std::size_t keep_bytes);
// VRAM accounting (0 without CUDA): the process-lifetime forming scratch (gpu_region_scratch) and
// the host-collective staging buffer. Both live OUTSIDE the executor pool, so the [vram] pool-peak
// misses them — the per-bond [vram2] breakdown reports them to attribute the non-pool footprint.
std::size_t gpu_region_scratch_bytes();
std::size_t gpu_hr_staging_bytes();

// Current free device memory in bytes (0 without CUDA) — resident-forming backoff gate.
std::size_t gpu_free_vram_bytes();
// Strided D2H of a square device block's diagonal (len doubles) — the Q diag for the shells.
void gpu_download_diag(const double* dev_block, int len, int cols, double* host_diag);
std::size_t gpu_total_vram_bytes(); // total device memory (bytes), 0 without CUDA (stash-gate bound)
// Dense symmetric eigensolve on the device (cusolverDnDsyevd): ascending eigenvalues in w[n],
// eigenvectors as COLUMNS of the column-major v[n*n] (the CPU eigh's LAPACK convention). `a` is
// read as column-major, which equals the row-major bytes for a symmetric matrix. Returns false
// without a device -- the caller falls back to the host eigh. Deterministic per device model.
bool gpu_eigh(int n, const double* a, double* w, double* v);

// Resident-executor (the GROW's GPU work) device-time profiling — the analogue of the matvec's [BSGPU].
// Enable accumulation (driven by DMRG_QOPS_PROF), then read the cumulative seconds [h2d, gemm, kern, d2h]
// (gemm+kern = GPU compute; h2d+d2h = transfer; host prep = grow-phase wall minus these). No-op w/o CUDA.
void gpu_res_prof_set_enabled(bool on);
void gpu_res_prof_seconds(double out[5]); // [h2d, gemm, kern, d2h, host-prep] cumulative seconds
double gpu_res_gemm_flops();              // cumulative 2mnk of the resident executor (TFLOPS)
long gpu_res_call_count();                // cumulative executor invocations (fragmentation probe)
// Region-broadcast volume/count: bytes moved and collectives posted. Together with the elapsed
// time they separate a latency-bound transfer (many small collectives, poor effective rate) from a
// bandwidth-bound one.
double gpu_bcast_bytes_total();
long gpu_bcast_call_count();
// exec-kern decomposition (cumulative seconds): [res-zero, source gather, output reduce, region
// accumulate]. The four parts have different fixes, so the summary reports them separately.
void gpu_res_kern_split(double out[4]);
class GpuBondCtx; // declared below

// Distributed cre/des device region: the per-bond LAST-RESORT resolution context — every
// GpuBondCtx chain falls through to it, so the region needs no per-call-site wiring. Set once by
// the sweep driver (nullptr clears). The region itself is an ordinary GpuBondCtx filled via
// alloc_resident + gpu_region_h2d + gpu_allreduce_region + gpu_region_transpose and keyed by the
// STUB block pointers (register_resident).
void qops_cd_ctx_set(GpuBondCtx* ctx); // implemented as GpuBondCtx::set_cd (friend access)
// Direct lookup in the process-wide cd region (nullptr on miss / when unset) — the fallback for
// resolution sites that run WITHOUT a per-bond ctx object.
const double* qops_cd_lookup(const double* h, bool* transposed = nullptr);
// Streamed region (qops.cpp, qops_cd_prepare): the layout is kept but not resident. A key of the
// layout reports its offset and length in the cre prefix and whether it reads its slot transposed.
bool qops_cd_stream_active();
bool qops_cd_stream_served(); // the stream ran for this bond: the grow's need region is installed
bool qops_cd_stream_slot(const double* h, std::size_t* off, std::size_t* n, bool* transposed);
// What a kept layout will occupy while it streams: one slice and the grow's need region (0 otherwise).
std::size_t qops_cd_stream_reserve_bytes();
// Fill the region slice by slice (≤ budget doubles each, cut at slot ends) and hand every slice to
// visit(dev, lo, hi): dev holds the cre prefix [lo, hi). Fills the grow's need region on the way.
// Collective: every rank runs it with the same budget.
void qops_cd_stream_run(std::size_t budget, const std::function<void(const double*, std::size_t, std::size_t)>& visit);
// Second process-wide fallback region, same contract as the cre/des pair above: the frozen
// solve block's owned A/B, streamed disk->device per bond (the host store keeps its stubs).
// Every GpuBondCtx chain falls through to it, so consumers need no per-call-site wiring.
void qops_ab_ctx_set(GpuBondCtx* ctx);
const double* qops_ab_lookup(const double* h, bool* transposed = nullptr);
// The installed cre/des region as an object: the matvec's deferred release (the Davidson-phase
// VRAM handback, DMRG_QOPS_CD_RELEASE) and the grow's re-hydration need its owner, emptiness
// and size. All rank-uniform by construction (the region layout is).
GpuBondCtx* qops_cd_ctx_get();
bool qops_cd_region_empty();
std::size_t qops_cd_region_bytes();
void qops_cd_region_release();
// The installed A/B region's size and its release (the matvec hands it to the Davidson when none
// of the bond's operands lives there).
std::size_t qops_ab_region_bytes();
void qops_ab_region_release();
// The grow source the next grow will read (the device stash of the block being grown), installed by
// the driver for the bond's solve: the matvec parks it when none of its operands lives there, and the
// driver brings it back before the grow. nullptr = none.
void qops_park_stash_set(GpuBondCtx* ctx);
GpuBondCtx* qops_park_stash_get();
// The plan's decision to park the installed stash for this bond's solve (the executor parks it only
// when planned, so the U/V budget and the device agree), and whether the host can take `bytes`: a
// parked copy lives in ordinary host memory for the solve, so it must fit well inside this rank's
// share of the node's available memory.
void qops_park_plan(bool park);
bool qops_park_planned();
bool qops_park_fits(std::size_t bytes);
// Scrub dying host keys from EVERY live ctx registry (resolution maps and pending uploads). All
// registries key device residency by host block pointers, so any producer of dying block data —
// block frees, stubbing, hydration value swaps — must purge, or a recycled heap address can
// false-hit a stale entry and silently resolve to another operator's values.
void qops_gpu_purge_host_keys(const std::vector<const double*>& keys);
// Transpose many blocks inside one device region ({src_off, dst_off, rows, cols} per segment):
// dst = srcᵀ — derives every des block from its cre block device-side during the hydration.
void gpu_region_transpose(double* base, const std::vector<std::array<long, 4>>& segs);
// Stack-GEMM support (the S former in grow_gpu): a grow-only scratch for the gathered stack and
// the weight matrices, a batched block gather into it (segs = {dst_off, rows, cols, transpose};
// a null source zero-fills its block), and one column-major accumulating DGEMM
// C[elems x nkeys] += alpha * Stack[elems x nc](ld_stack) * V[nc x nkeys].
double* gpu_stack_scratch(std::size_t doubles);
void gpu_stack_scratch_release();
// Block until the work queued on the DEFAULT stream is done. Device launches are asynchronous, so
// a wall-clock scope around them measures only the launch unless the scope also waits — call this
// at the end of a scope that is meant to time GPU work. Deliberately not a device-wide sync: the
// region collectives run on their own stream so a phase's timing must not absorb — nor serialize —
// a collective that is meant to overlap it. No-op without CUDA.
void gpu_sync_for_profile();
// Measured host-to-device rate over a PINNED staging buffer, in GB/s (0 when it cannot be
// measured). One probe per process, cached. This is the rate that decides whether an operator set
// held in host memory can be streamed to the device per solve iteration instead of being resident.
double gpu_pinned_h2d_gbs(); // the forming is per bond; nothing lingers into the solve
void gpu_stack_gather(const std::vector<const double*>& src, double* dst, const std::vector<std::array<long, 4>>& segs);
void gpu_stack_gemm(int elems,
                    int nkeys,
                    int nc,
                    double alpha,
                    const double* stack,
                    long ld_stack,
                    const double* v,
                    double* out,
                    long ld_out,
                    double beta = 1.0);
// Stacked forming (the spin-adapted complementary factors): for every form, each output block g
// (rows × cols, row-major, on the device) gets += Σ_s W[g, s] · op(src_s), op(src_s) the device
// source brought into the output's layout — its memory is rows × cols, or cols × rows when tr[s]
// (transposed on the gather). Sources are gathered into a stack piece by piece and contracted with
// the weights in one GEMM per piece; the result columns are added onto the outputs. The pieces
// stay within budget_doubles of the stack scratch (one source and one output at least). Fixed
// piece order and one writer per output element per launch → deterministic.
struct GpuStackForm {
    int rows = 0, cols = 0;
    std::vector<const double*> src;
    std::vector<char> tr;
    std::vector<double*> out;
    const double* W = nullptr; // host, out.size() × src.size(), row-major
};
void gpu_stack_form(const std::vector<GpuStackForm>& forms, std::size_t budget_doubles);
// Scatter-add of a piece product T[sum × nkeys] (column-major, ld = sum) into the slab region:
// block b's rows [rowoff_b, rowoff_b + elems_b) of every key column k go to
// out + dstoff_b + k·col_stride, scaled by alpha_b. One writer per element (deterministic).
void gpu_stack_scatter(const std::vector<long>& rowoff,
                       const std::vector<int>& elems,
                       const std::vector<long>& dstoff,
                       const std::vector<double>& alpha,
                       const double* t,
                       long ld_t,
                       int nkeys,
                       double* out,
                       long col_stride);

// A batch of dense ROW-MAJOR GEMMs with host operands, run on the device in one pass: register
// the host blocks (uploaded once each), declare zero-initialized device outputs, queue
// C[m×n](ldc) += alpha · op(A)[m×k] · op(B)[k×n] with A/B/C any registered host block or output
// (outputs feed later GEMMs device-side — the two-stage prediction never round-trips), run, and
// download the outputs you need. Accumulation into a target happens in queue order, so the
// per-element summation order is fixed (deterministic); the GEMM's own inner order differs from
// the host BLAS, so results match the host path to roundoff, not bitwise. The decimation's ρ
// build and the White prediction use it where the host BLAS would run single-threaded on a
// handful of large blocks per rank. The device memory lives with the batch object (freed by the
// destructor), so nothing lingers into the solve window's VRAM budget.
class GpuDenseBatch {
public:
    GpuDenseBatch() = default;
    ~GpuDenseBatch();
    GpuDenseBatch(const GpuDenseBatch&) = delete;
    GpuDenseBatch& operator=(const GpuDenseBatch&) = delete;
    int host(const double* p, std::size_t n); // operand id for a host block (dedup by pointer)
    int out(std::size_t n);                   // zeroed device output, operand id
    void gemm(int A,
              bool tA,
              int lda,
              int B,
              bool tB,
              int ldb,
              int m,
              int n,
              int k,
              int C,
              long c_off,
              int ldc,
              double alpha);
    double flops() const { return flops_; }
    void run(); // upload, execute in order, keep outputs resident
    void download(int id, double* dst, std::size_t n) const;

private:
    struct Op {
        const double* host;
        std::size_t n;
        long off;
    };
    struct Task {
        int A, B, C;
        bool tA, tB;
        int lda, ldb, ldc, m, n, k;
        long c_off;
        double alpha;
    };
    std::vector<Op> ops_;
    std::unordered_map<const double*, int> host_id_; // registered host blocks by pointer
    std::vector<Task> tasks_;
    double flops_ = 0.0;
    double* dev_ = nullptr;
    std::size_t total_ = 0;
};
// Plain H2D into a device region at an offset (doubles) — the hydration's owner-slot fill.
void gpu_region_h2d(double* base, std::size_t off, const double* host, std::size_t n);

// Measure this machine's collective throughput for the patterns the engine posts (in-place region
// allreduce and broadcast, at several sizes) and print an [net] report on rank 0 — the reference a
// rate in the sweep summary is read against.
// COLLECTIVE; resets the broadcast counters so the probe's own traffic stays out of the sweep.
void qops_net_probe();
void gpu_res_prof_hpsplit(double out[7]); // host-prep breakdown (op_dptr..out-split), profiling=3 detail

// GPU batched GEMM with the same contract as batched_gemm: a list of row-major BatchGemm specs whose
// A/B/C are HOST pointers. Operands are uploaded, the GEMMs run grouped by shape via cublasDgemmBatched
// (the GPU analogue of MKL's cblas_dgemm_batch), and the C results are downloaded.
//
// NOTE: unlike the CPU batched_gemm, this does NOT support several GEMMs accumulating (beta=1) into one
// shared C pointer within a single batch -- each task gets an independent device buffer. The matvec plan
// does not rely on that (stage GEMMs use beta=0 into per-task scratch; the sum is a separate reduce).
// Throws std::runtime_error if built without CUDA or no device is available.
void gpu_batched_gemm(const std::vector<BatchGemm>& batch);

// One GEMM of a DEVICE-RESIDENT batch: C = op(A)·op(B) (+= if beta=1),
// alpha=1. Operands live in TWO resident pools — pool 0 = `op` (the uploaded-once distinct operator
// blocks, ONE copy each; read-only) and pool 1 = `res` (the result blocks, re-readable as inputs for
// chained stages). A/B name their block by (pool, index); C writes res[c_idx]. NO per-GEMM operand
// copy/packing: many GEMMs may point at the SAME resident block → VRAM = Σ distinct op blocks + Σ res
// blocks, nothing else (per-term coefficients belong in the caller's reduction, not scaled operands).
// Each resident block is stored row-major as its natural rows×cols (ld = its column count: A's ld =
// transA?m:k, B's ld = transB?k:n, C's ld = n). GEMMs of the same `color` have pairwise-disjoint C and
// run as ONE cublasDgemmBatched (pointer arrays); colors run in ascending order so cross-color beta=1
// accumulation is ordered/safe (≥2 GEMMs into one res block must use distinct colors with beta=1).
struct ResidentGemm {
    bool transA = false, transB = false;
    int m = 0, n = 0, k = 0;
    int a_pool = 0, a_idx = 0; // pool: 0 = op (read-only), 1 = res
    int b_pool = 0, b_idx = 0;
    int c_idx = 0;     // into res (output pool)
    double beta = 0.0; // 0 overwrite, 1 accumulate
    int color = 0;
};
// One weighted reduction: out[dst] += weight · res[src] (element-wise; src/dst blocks same length).
// Several reds may target the same `out` block (atomicAdd) — the ζ-reduction (the per-term
// coefficients live HERE, so the GEMMs run alpha=1 on the shared resident operands). C†OC's
// f.coeff·f.dot(a,b) weights, or the matvec ζ.
struct ResidentRed {
    int res_src = 0; // index into the SOURCE pool (src_pool: 0=op, 1=res)
    int out_idx = 0; // index into the out pool (the final accumulated block)
    double weight = 1.0;
    int src_pool = 1;       // 0 = op pool (read a stored operator directly), 1 = res pool (a GEMM result)
    bool transpose = false; // out[r,c] += w·src[c,r] (for the complementary P = Σ w·A^T forming)
    int rows = 0, cols = 0; // out block dims — required when transpose (else element-wise over the len)
    // Element offset applied to the RESOLVED source pointer (op pool only). A stub source (A/B
    // host-offload) has no host bytes to sub-point into — the pool entry carries the block's BASE
    // ptr (ctx-resident) and the row-slice offset rides here instead.
    long src_off = 0;
};
// Per-bond device-resident operator context (paper Fig. 1c): the bond's stored qop blocks
// uploaded ONCE to a resident device buffer, then SHARED by the matvec and the grow (one upload/bond
// instead of each re-uploading). add() bulk-copies the distinct blocks (deduped by host data ptr) and
// records host-ptr → device-ptr; gpu_resident_batched_gemm(..., ctx) references a ctx block instead of
// re-uploading it (blocks not in the ctx — e.g. derived/transformed ones — still upload to the op pool).
// reset() starts a new bond (the device buffer is pooled/reused). Non-copyable. No-op without CUDA.
class GpuBondCtx {
public:
    GpuBondCtx();
    ~GpuBondCtx();
    GpuBondCtx(const GpuBondCtx&) = delete;
    GpuBondCtx& operator=(const GpuBondCtx&) = delete;
    void reset();
    void add(const std::vector<const double*>& blocks, const std::vector<int>& sizes);
    void ensure_uploaded() const; // force the lazy bulk H2D now (so it is timed as transfer, not host-prep)
    const double* device(const double* host) const; // device ptr for a cached host block, else nullptr
    // Same, also reporting whether the resolved slot holds the block TRANSPOSED (register_resident).
    const double* device(const double* host, bool* transposed) const;
    bool has(const double* host) const; // resident here or in the parent chain (no finalize/upload)
    double* resident_base() const;      // raw device buffer (alloc_resident target; keep_dev for the executor)
    std::size_t resident_bytes() const; // allocated device stash size (VRAM accounting; 0 without CUDA)

    // Device-RESIDENT stash mode (no host concat/H2D): instead of uploading host blocks, the ctx
    // owns a device buffer that a producer fills IN PLACE (e.g. the grow's fap executor D2D-accumulates the
    // just-formed A,B outputs into it). alloc_resident sizes+zeros the buffer; stash_buffer() hands it to the
    // producer; register_resident maps a host block ptr → its offset (doubles) so device() resolves it. This
    // keeps the formed A,B on the GPU for the complementary P,Q forming instead of the GPU→host→GPU round-trip.
    void alloc_resident(std::size_t doubles);
    double* stash_buffer();
    // transposed: the device copy holds the TRANSPOSE of the named host block. The hydrated
    // cre/des region registers each des key on its cre slot (des = creᵀ, the grow's own
    // invariant), which removes half of that per-bond ~4·K·M² region — the largest device
    // allocation that does NOT shrink with the rank count. Consumers resolve stored operators
    // through one point per executor and XOR their per-operand transpose flag there.
    void register_resident(const double* host, std::size_t offset_doubles, bool transposed = false);

    // Cross-bond chaining: chain a PARENT ctx = the predecessor block's resident stash. add()
    // then skips blocks already resident in the parent (no re-upload) and device() falls back to it, so the
    // grow's projection REFERENCES the predecessor's device-resident A,B instead of re-staging+re-uploading
    // them. empty() reports whether this ctx registered any resident block (⇒ a valid source for the next bond).
    void set_parent(const GpuBondCtx* p);
    // Install/clear this ctx as the process-wide last-resort resolution context (the distributed
    // cre/des region — see qops_cd_ctx_set). Static: affects every chain's fallback.
    static void set_cd(GpuBondCtx* ctx);
    static const double* cd_lookup(const double* h, bool* transposed = nullptr); // see qops_cd_lookup
    // The frozen-side A/B region â see qops_ab_ctx_set. Same static-fallback mechanics as set_cd.
    static void set_ab(GpuBondCtx* ctx);
    static const double* ab_lookup(const double* h, bool* transposed = nullptr); // see qops_ab_lookup
    // Scrub dying host keys from EVERY live ctx registry (see qops_gpu_purge_host_keys).
    static void purge_host_keys(const std::vector<const double*>& keys);
    bool empty() const;
    void release_buffer(); // free the device stash entirely (VRAM back to the pool for the matvec's U/V)
    // Park the device buffer in host memory (its device memory freed, its registry kept) and bring it
    // back (the host copy is freed then): a resident set nothing reads for a while — the grow source
    // while the Davidson runs — leaves the device meanwhile. Reading a parked context throws; has()
    // still answers.
    void park();
    void unpark();
    bool parked() const;
    bool has_own(const double* host) const; // resident in THIS context (no parent chain)

private:
    struct Impl;
    Impl* impl_;
};

// Upload op_data (distinct blocks, op_size[i] doubles each) ONCE to the resident op pool; allocate the
// res pool (res_size[j] doubles, zeroed); run `gemms` (pointer arrays into op/res, shape+color grouped
// → cublasDgemmBatched). Then EITHER (reds empty) download res into `out`; OR run the weighted
// reductions into an out pool (out_size[j] doubles, zeroed; out[r.out_idx] += r.weight·res[r.res_src])
// and download THAT into `out`. res_src/out_idx blocks must share length. Throws without CUDA.
// ctx (optional): for an op_data[i] whose host ptr is in the ctx, reference the ctx's resident device
// block instead of uploading it (the shared per-bond qops). Blocks not in the ctx upload to
// the op pool as usual. Bit-identical to ctx=nullptr.
// pre_reds (optional, the FORM-on-GPU fusion): weighted reductions run BEFORE the GEMMs that write into
// the RES pool (res[pre.out_idx] += pre.weight·op_or_res[pre.res_src]) — i.e. they FORM intermediate res
// blocks (e.g. the complementary operators Σ_k coeff_k·src_k) that the GEMMs then consume as inputs
// (a_pool/b_pool=1), so a formed operator is projected without a host round-trip. Run after the res
// memset, synced before the GEMMs. The caller must place formed blocks in res indices disjoint from the
// GEMM outputs. Empty ⇒ unchanged behaviour.
// keep_dev / keep (optional): after the final reduction, ACCUMULATE (atomicAdd) selected output
// blocks into a caller-owned persistent device buffer — keep[i] = {out_idx, offset_doubles}. Lets the grow
// stash the just-formed A,B outputs device-resident (for the complementary P,Q forming) without a host
// round-trip; the accumulate is correct even if an output block spans chunks. No-op if keep_dev is null.
// Weighted Frobenius traces against a resident region. For output slot i the entries
// [beg[i], beg[i+1]) are summed IN ORDER, each contributing weight·Σ_ab op[a,b]·W[a,b], where W is
// the (rows × cols) block at region offset spec[0] and spec = {offset, rows, cols}. A null operator
// sums the block's diagonal instead (an identity side), and trans reads the operator transposed (a
// des key riding on its cre slot). One thread block per slot with a fixed reduction tree, so the
// result does not depend on the launch order; `out` is sized to the slot count and downloaded once.
void gpu_block_dots(const double* d_region,
                    const std::vector<const double*>& ops,
                    const std::vector<std::array<long, 3>>& spec,
                    const std::vector<double>& weight,
                    const std::vector<char>& trans,
                    const std::vector<int>& beg,
                    std::vector<double>& out);

void gpu_resident_batched_gemm(const std::vector<const double*>& op_data,
                               const std::vector<int>& op_size,
                               const std::vector<int>& res_size,
                               const std::vector<ResidentGemm>& gemms,
                               std::vector<std::vector<double>>& out,
                               const std::vector<int>& out_size = {},
                               const std::vector<ResidentRed>& reds = {},
                               const GpuBondCtx* ctx = nullptr,
                               const std::vector<ResidentRed>& pre_reds = {},
                               double* keep_dev = nullptr,
                               // keep entries: {out_idx, dst_off, height, src_pitch, dst_pitch}
                               // (height=1 ⇒ contiguous copy of the whole out block; height>1 ⇒
                               // STRIDED placement: row r of width out_size/height goes to
                               // dst_off + r·dst_pitch — the resident wastack's oi-interleaving)
                               const std::vector<std::array<long, 5>>& keep = {},
                               bool keep_only = false, // true ⇒ resident outputs only (no D2H)
                               // route (optional): {out_idx, device dst} — those output blocks are
                               // ACCUMULATED device-side into dst (a pre-zeroed region; a key that
                               // spans chunks sums up across calls) and EXCLUDED from the host
                               // download, so a distributed completion can run on the device
                               // (the grow's S/H) instead of the K·M² round-trip per bond.
                               const std::vector<std::pair<int, double*>>* route = nullptr);

} // namespace dmrg
