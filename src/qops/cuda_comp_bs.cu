#include "qops/cuda_comp.hpp"

#include "common/cprof.hpp"  // prof_level() — gate the per-bond [BSMEM] VRAM line at profiling>=2
#include "qops/bsprof.hpp"
#include "qops/cuda_gemm.hpp"  // GpuBondCtx (device-resident operator reference, Stage 3)
#include "common/cuda_runtime.hpp"  // cuda_available()
#include "common/cuda_util.cuh"
#include "common/linalg.hpp"  // eigh (the k×k Rayleigh problem of the device Davidson stays on host)

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <tuple>
#include <vector>

namespace dmrg {

// Block-sparse device executor for one bond's complementary-operator matvec (Eqs. 9-13) — the device form of
// CompBatched::apply_bs. Ψ/σ and the stage intermediates U/V are PACKED per (sector,sector) block
// (VRAM ~S× smaller than a flat per-term nterm×M_L×M_R layout). Per apply: copy identity-O^R blocks +
// colored/scaled O^R GEMMs into U, identity-O^L + O^L GEMMs into V, ζ-reduction into σ. The parity
// sign is the per-group GEMM alpha (cublasDgemmBatched shares one alpha → GEMMs are grouped by sign).
// Validated against CompBatched::apply_bs_via_plan (CPU replay) / apply_bs.

namespace {

// Identity-O^R: U[dst+e] += sgn · psi[src+e]  (one descriptor per U slot; slots are disjoint).
__global__ void idr_kernel(const double* psi, double* U, const int* src, const int* dst,
                           const int* len, const double* sgn, int n) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const double a = sgn[r];
    const double* s = psi + src[r];
    double* d = U + dst[r];
    for (int e = threadIdx.x; e < len[r]; e += blockDim.x) d[e] += a * s[e];
}

// Identity-O^L: V[dst+e] += U[src+e]  (disjoint V slots).
__global__ void idl_kernel(const double* U, double* V, const int* src, const int* dst,
                           const int* len, int n) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const double* s = U + src[r];
    double* d = V + dst[r];
    for (int e = threadIdx.x; e < len[r]; e += blockDim.x) d[e] += s[e];
}

// ζ-reduction: σ[soff+e] += zeta · V[voff+e]. Several V blocks (different terms) target the same σ
// block → atomicAdd (nondeterministic add order → roundoff-level run-to-run variation, not a race).
__global__ void red_kernel(const double* V, double* sig, const int* voff, const int* soff,
                           const int* len, const double* zeta, int n) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const double z = zeta[r];
    const double* v = V + voff[r];
    double* s = sig + soff[r];
    for (int e = threadIdx.x; e < len[r]; e += blockDim.x) atomicAdd(&s[e], z * v[e]);
}

// Zero the formed op slots in ONE launch (one block per slot) — replaces a per-slot cudaMemset loop,
// which on WSL2 is hundreds of separate API calls per bond (dominant launch overhead in the forming pass).
__global__ void zero_kernel(double* const* slot, const int* len, int n) {
    const int b = blockIdx.x;
    if (b >= n) return;
    double* p = slot[b];
    for (int e = threadIdx.x; e < len[b]; e += blockDim.x) p[e] = 0.0;
}

// Device forming (Stage 3), GROUPED: one OUTPUT block per grid.x (element tiles over grid.y), sequential register
// accumulation over its [clo,chi) contributions, then ONE write — replaces the per-contribution
// atomicAdd kernel: a comp-op can have ~K² contributions hitting the SAME elements, and the
// atomics serialized exactly there (measured @M=1500 once forming ran per apply: matvec.kern
// 64 → 1473 s). Write semantics: entry-carrying outputs need no pre-zeroing; zero-contribution
// outputs are covered by zero_kernel (resident) / the window memset (rolling).
// tr[j] ⇒ the output is rows×cols row-major and src[j] holds its transpose (cols×rows).
__global__ void form_grouped_kernel(double* const* dst, const int* elems, const int* rows,
                                    const int* cols, const int* clo, const int* chi,
                                    const double* const* src, const double* w, const int* tr,
                                    int nout) {
    const int o = blockIdx.x;
    if (o >= nout) return;
    const int n = elems[o], rw = rows[o], cl = cols[o], lo = clo[o], hi = chi[o];
    double* d = dst[o];
    for (int e = blockIdx.y * blockDim.x + threadIdx.x; e < n; e += gridDim.y * blockDim.x) {
        double acc = 0.0;
        const int r = e / cl, c = e % cl;
        for (int j = lo; j < hi; ++j) acc += w[j] * (tr[j] ? src[j][c * rw + r] : src[j][e]);
        d[e] = acc;
    }
}

// One shape group of identical (color, trans, m, n, k, op-ld, alpha) GEMMs at [off, off+cnt).
struct Group {
    cublasOperation_t opA, opB;
    int m, n, k, lda, ldb, ldc, off, cnt;
    double alpha;
};

// Grow-only device-buffer pool. In the sweep exactly one GpuCompBs is alive at a time, so it can
// reuse a process-global set of buffers across bonds — killing the per-bond cudaMalloc/cudaFree
// churn (the dominant build cost). Each slot grows monotonically to the largest size requested;
// the GpuCompBs::Impl borrows the pointers and frees nothing. Process-lifetime peak == the largest
// bond (same as before, which freed/realloc'd every bond). 29 slots (see GpuCompBs ctor):
// 0-21 = the original d_op/psi/U/V/sig/descriptor/GEMM-ptr slots, 22 = the M3a rolling forming
// window, 23-28 = the per-chunk forming descriptor arrays (re-run inside every apply).
struct PoolSlot {
    void* p = nullptr;
    std::size_t cap = 0;
};
PoolSlot g_pool[29];
// Persistent PINNED staging pair for the d_op upload (process lifetime, like the pool): fill
// one buffer while the other's async H2D is in flight — the upload was fill→sync-copy
// serialized through one pageable buffer (ctorAlloc ~110 s at M=3000, ~half of it the host
// gather). Falls back to the pageable path when cudaHostAlloc is unavailable.
struct PinnedPair {
    double* p[2] = {nullptr, nullptr};
    std::size_t cap = 0;  // doubles per buffer
    cudaEvent_t ev[2] = {nullptr, nullptr};
    bool ensure(std::size_t doubles) {
        if (doubles <= cap) return p[0] != nullptr;
        for (int b = 0; b < 2; ++b) {
            if (p[b]) cudaFreeHost(p[b]);
            p[b] = nullptr;
            if (!ev[b]) {
                if (cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming) != cudaSuccess) {
                    cudaGetLastError();
                    ev[b] = nullptr;
                    return false;
                }
            }
        }
        cap = 0;
        for (int b = 0; b < 2; ++b)
            if (cudaMallocHost(&p[b], doubles * sizeof(double)) != cudaSuccess) {
                cudaGetLastError();
                if (b == 1) { cudaFreeHost(p[0]); p[0] = nullptr; }
                return false;
            }
        cap = doubles;
        return true;
    }
};
PinnedPair g_pin;
std::size_t g_pool_peak = 0;  // peak Σ slot caps (the data buffers — isolates the chunking effect)
// The grow-only d_op slot (slot 0) RESERVE in bytes — the running max d_op size. Tracked separately
// from g_pool[0].cap so it SURVIVES gpu_bs_release_matvec_buffers() (which frees the buffers between the
// matvec and the grow to share VRAM): the U/V-budget reservation (make_gpu_comp_plan_bs) must still see
// the largest d_op even when the buffer is momentarily freed, else U/V is over-budgeted → OOM at high D.
std::size_t g_dop_reserve = 0;
std::size_t g_vram_peak = 0;  // peak (total−free) device bytes via cudaMemGetInfo (incl. CUDA/cuBLAS
                              // context; the true VRAM, and WSL2-reliable unlike the nvidia-smi CLI)
void pool_track_peak() {
    std::size_t tot = 0;
    for (const PoolSlot& ps : g_pool) tot += ps.cap;
    if (tot > g_pool_peak) g_pool_peak = tot;
    std::size_t freeB = 0, totB = 0;
    if (cudaMemGetInfo(&freeB, &totB) == cudaSuccess && totB - freeB > g_vram_peak)
        g_vram_peak = totB - freeB;
}
void* pool_get(int slot, std::size_t bytes) {  // GROW-ONLY: d_op (slot 0), Ψ/σ, descriptors
    PoolSlot& s = g_pool[slot];
    if (slot == 0 && bytes > g_dop_reserve) g_dop_reserve = bytes;  // running max d_op (survives release)
    if (bytes > s.cap) {
        cudaFree(s.p);  // cudaFree(nullptr) is a no-op
        check_cuda(cudaMalloc(&s.p, bytes), "pool cudaMalloc");
        s.cap = bytes;
        pool_track_peak();
    }
    return s.p;
}
// EXACT-FIT (grows AND shrinks): for the U/V stage buffers only. They must track the per-bond
// reserve-aware budget, NOT retain a peak — the budget reserves the (grow-only) d_op slot, so as d_op
// grows over the sweeps the U/V budget shrinks and these buffers must shrink with it to keep
// d_op + U + V ≤ VRAM. A retained U/V peak from an early low-d_op bond was what OOM'd benzene M=3000.
// Reallocs only when the size actually changes (cheap: 2 slots; stable once the basis converges).
void* pool_get_shrink(int slot, std::size_t bytes) {
    PoolSlot& s = g_pool[slot];
    if (bytes != s.cap) {
        cudaFree(s.p);
        s.p = nullptr;
        s.cap = 0;
        if (bytes) {
            check_cuda(cudaMalloc(&s.p, bytes), "pool cudaMalloc");
            s.cap = bytes;
            pool_track_peak();
        }
    }
    return s.p;
}

// Managed (Unified Memory) buffer for the operator block data (d_op), used ONLY when the bond would
// not fit VRAM as plain device allocations (see the GpuCompBs ctor). The renormalized operators are
// the dominant per-bond VRAM consumer and grow ∝M²; at high bond dimension they exceed a single GPU's
// VRAM (e.g. ~24 GB+ at benzene M=3000 on a 64 GB A100 — the [pool cudaMalloc: out of memory]). Held
// as managed memory the driver keeps them resident while they fit (no migration → as fast as a plain
// device buffer) and only pages them in/out when over-subscribed (graceful degradation, not an OOM).
// The operators are READ-ONLY during the matvec and re-used across the bond's ~40 Davidson applies, so
// ReadMostly + a device preferred-location keep them device-side without write-back. A dedicated grow-
// only buffer (the 22 g_pool slots are all in use); cudaFree handles managed memory too.
void* g_managed_op = nullptr;
std::size_t g_managed_op_cap = 0;
void* pool_get_managed_op(std::size_t bytes) {
    if (bytes > g_managed_op_cap) {
        cudaFree(g_managed_op);
        check_cuda(cudaMallocManaged(&g_managed_op, bytes), "cudaMallocManaged d_op");
        g_managed_op_cap = bytes;
        int dev = 0;
        cudaGetDevice(&dev);
        cudaMemAdvise(g_managed_op, bytes, cudaMemAdviseSetReadMostly, dev);
        cudaMemAdvise(g_managed_op, bytes, cudaMemAdviseSetPreferredLocation, dev);
        cudaGetLastError();  // advise hints are optional (unsupported on e.g. WSL2) — clear, don't fail
    }
    return g_managed_op;
}
void managed_op_release() {  // drop the managed buffer when a bond reverts to plain d_op (no double-hold)
    if (g_managed_op) { cudaFree(g_managed_op); g_managed_op = nullptr; g_managed_op_cap = 0; }
}
void pool_release(int slot) {  // drop a plain pool slot when a bond switches to managed d_op
    PoolSlot& s = g_pool[slot];
    if (s.p) { cudaFree(s.p); s.p = nullptr; s.cap = 0; }
}

// Clean free VRAM (≈ total − CUDA/cuBLAS context), captured ONCE the first time it is queried — which
// is the first plan build / first bond ctor, before any pool allocation. Because the device-buffer
// pool is grow-only and REUSED across bonds, the peak per-bond footprint (d_op + U/V + Ψ/σ + descriptor
// arrays) is what must fit here. 0 without a device. FREE (not TOTAL) is the MPI/MPS-safe baseline.
std::size_t clean_free_bytes() {
    static bool done = false;
    static std::size_t free_cached = 0;
    if (!done) {
        done = true;
        cudaFree(nullptr);  // force primary-context init so cudaMemGetInfo accounts for it
        std::size_t freeB = 0, totB = 0;
        if (cudaMemGetInfo(&freeB, &totB) == cudaSuccess) free_cached = freeB;
    }
    return free_cached;
}

}  // namespace

// Peak device memory observed this process (see globals above). Exposed for the [BSGPU] profiler.
std::size_t gpu_bs_pool_peak_bytes() { return g_pool_peak; }
std::size_t gpu_bs_vram_peak_bytes() { return g_vram_peak; }
std::size_t gpu_bs_op_peak_bytes() { return g_dop_reserve; }  // running max d_op (resident operator pool)

// Clean free VRAM baseline (exposed for the [BSMEM] diagnostic in the ctor / dmrg_qops profiler).
std::size_t gpu_bs_clean_free_bytes() { return clean_free_bytes(); }
// Current d_op pool-slot capacity in doubles (grow-only running max of op_tot). make_gpu_comp_plan_bs
// reserves this — not just the current bond's d_op — so the U/V budget leaves room for the LARGEST
// d_op the grow-only slot will hold (d_op grows over the sweeps as the basis converges). 0 = slot empty.
std::size_t gpu_bs_dop_slot_doubles() { return g_dop_reserve / sizeof(double); }

// Free the matvec device-buffer pool (g_pool slots + the managed d_op) but KEEP the d_op reserve
// (g_dop_reserve) for the U/V budget. Called at the start of the GPU grow: the matvec is done for this
// bond and the grow's resident-executor pool needs the VRAM — so the two phases SHARE device memory
// (peak VRAM ≈ max(matvec, grow) ≈ operators+U/V, not their sum). Each pool slot re-allocs lazily on the
// next bond's matvec (pool_get reallocs when bytes>cap, and cap is now 0). Safe: exactly one GpuCompBs
// is alive per bond and it is NOT applied during the grow (its borrowed pointers are rebuilt next bond).
void gpu_bs_release_matvec_buffers() {
    for (PoolSlot& s : g_pool) {
        if (s.p) cudaFree(s.p);
        s.p = nullptr;
        s.cap = 0;
    }
    managed_op_release();  // frees g_managed_op + zeros g_managed_op_cap
}

// Adaptive U/V chunk budget (doubles per buffer): RESERVE d_op + Ψ/σ (+12.5% safety) out of the clean
// free VRAM and split only the remainder between the two reused stage buffers. So the chunks shrink as
// d_op grows (∝M²), keeping the whole per-bond footprint (d_op + U/V + Ψ/σ + descriptors) inside VRAM
// as PLAIN device memory. Returns 0 (→ caller keeps the fixed 16M floor) when there is no device or
// d_op + Ψ/σ already (nearly) fills the card — the ctor then decides plain-vs-managed on the exact
// op_tot. The clean free is the right baseline because the device-buffer pool is grow-only and reused
// across bonds, so the peak per-bond footprint is what must fit. DMRG_COMP_GPU_CHUNK overrides this.
std::size_t gpu_adaptive_uv_budget_doubles(std::size_t reserve_doubles) {
    const std::size_t freeB = clean_free_bytes();
    if (freeB == 0) return 0;  // no device → caller keeps the fixed floor, plain
    const std::size_t reserve_b = reserve_doubles * sizeof(double) + freeB / 8;
    if (reserve_b >= freeB) return 0;  // d_op + Ψ/σ ~ fills the card → floor U/V; ctor picks plain/managed
    return (freeB - reserve_b) / 2 / sizeof(double);
}

struct GpuCompBs::Impl {
    int total_psi = 0, total_U = 0, total_V = 0, total_sig = 0;
    int nidR = 0, nidL = 0, nred = 0;

    double* d_op = nullptr;
    double* d_psi = nullptr;
    double* d_U = nullptr;
    double* d_V = nullptr;
    double* d_sig = nullptr;
    int* d_idR_src = nullptr;
    int* d_idR_dst = nullptr;
    int* d_idR_len = nullptr;
    double* d_idR_sgn = nullptr;
    int* d_idL_src = nullptr;
    int* d_idL_dst = nullptr;
    int* d_idL_len = nullptr;
    int* d_red_voff = nullptr;
    int* d_red_soff = nullptr;
    int* d_red_len = nullptr;
    double* d_red_zeta = nullptr;

    const double **d_A1 = nullptr, **d_B1 = nullptr;
    double** d_C1 = nullptr;
    const double **d_A2 = nullptr, **d_B2 = nullptr;
    double** d_C2 = nullptr;
    std::vector<Group> g1, g2;

    // M3a forming descriptors: contribution arrays (src/w/tr) + output-grouped arrays for
    // form_grouped_kernel. RESIDENT mode: one launch in the ctor over all groups (dst = d_op
    // slots). ROLLING mode: per-chunk slices (fg_lo/fg_hi) launched inside every apply
    // (dst = window offsets).
    double* d_win = nullptr;
    const double** d_cf_src = nullptr;
    double* d_cf_w = nullptr;
    int* d_cf_tr = nullptr;
    double** d_fg_dst = nullptr;
    std::vector<int> chunks_fg;  // rolling: per-chunk [lo,hi) group-range pairs (host side)
    int* d_fg_elems = nullptr;  // segments of ONE packed pool slot: [elems|rows|cols|clo|chi]
    int* d_fg_rows = nullptr;
    int* d_fg_cols = nullptr;
    int* d_fg_clo = nullptr;
    int* d_fg_chi = nullptr;
    bool form_resident = true;

    // Per-chunk execution ranges (term chunking → reused U/V buffers). idR/idL index the flat
    // identity-copy descriptor arrays; red indexes the flat reduction arrays; g1g/g2g index the
    // Group vectors. apply() zeroes U/V then runs each chunk's idR+g1 → U, idL+g2 → V, red → σ.
    // fg_lo/fg_hi slice the forming GROUP arrays (rolling mode); win_doubles = window prefix to zero.
    struct CExec {
        int idR_lo, idR_hi, idL_lo, idL_hi, red_lo, red_hi, g1g_lo, g1g_hi, g2g_lo, g2g_hi;
        int fg_lo = 0, fg_hi = 0;
        long win_doubles = 0;
    };
    std::vector<CExec> chunks;

    double plan_flops = 0.0;  // Σ 2·m·n·k over the plan's real GEMMs (per apply; P6 TFLOPS counter)

    // Buffers are borrowed from g_pool (reused across bonds) — nothing to free here.
    ~Impl() = default;
};

GpuCompBs::GpuCompBs(const GpuCompBsPlan& plan, const GpuBondCtx* op_ctx) : impl_(new Impl) {
    if (!cuda_available()) throw std::runtime_error("GpuCompBs: no CUDA device");
    const bool prof = bsprof_on();
    const double t_ctor0 = prof ? bsprof_now() : 0.0;
    Impl& im = *impl_;
    im.total_psi = plan.total_psi; im.total_U = plan.total_U;
    im.total_V = plan.total_V; im.total_sig = plan.total_sig;
    // P6: the plan's FP64 GEMM work per apply (identity copies excluded — they are memcpys).
    for (const auto& g : plan.g1)
        if (g.b_op >= 0) im.plan_flops += 2.0 * g.rows * g.cols * g.k;
    for (const auto& g : plan.g2)
        if (g.a_op >= 0) im.plan_flops += 2.0 * g.rows * g.cols * g.k;

    auto up_i = [](int* d, const std::vector<int>& v) {
        if (!v.empty()) check_cuda(cudaMemcpy(d, v.data(), v.size() * sizeof(int),
                                              cudaMemcpyHostToDevice), "H2D int");
    };
    auto up_d = [](double* d, const std::vector<double>& v) {
        if (!v.empty()) check_cuda(cudaMemcpy(d, v.data(), v.size() * sizeof(double),
                                              cudaMemcpyHostToDevice), "H2D double");
    };
    auto pd = [](int slot, std::size_t n) { return static_cast<double*>(pool_get(slot, n * sizeof(double))); };
    auto pii = [](int slot, std::size_t n) { return static_cast<int*>(pool_get(slot, n * sizeof(int))); };

    // Operator blocks: upload via a BOUNDED host staging buffer (one memcpy per filled span), not a
    // full op_tot host duplicate. A single big memcpy needs a host copy as large as d_op (op_tot
    // doubles ≈ GBs at large M — this was the dominant per-bond HOST RSS spike, ~870 MB at N2 M=120
    // and far worse at benzene scale); one memcpy per block avoids the copy but is ~1e5 tiny H2D
    // calls (the original per-bond build cost). Chunked staging keeps both wins: O(STAGE) host
    // transient and only ~op_tot/STAGE memcpys. Blocks are concatenated in op_data order, so a run
    // of consecutive blocks maps to the contiguous device span [opoff[span_blk], opoff[span_blk]+filled).
    // 64-bit offsets into d_op: op_tot is the total operator doubles, which exceeds INT_MAX (2^31,
    // ~17 GB) around benzene BD≈2270 (base-only) and reaches ~53 GB at BD=4000. opoff[i]/op_tot must
    // be size_t so the d_op pointer arithmetic below (im.d_op + opoff[...]) stays correct. Individual
    // op_size[i] (one sector block) is small and stays int.
    // Stage 3: a block whose host ptr is in op_ctx is REFERENCED at its resident device address (no d_op
    // space, no upload); the rest are concatenated into d_op as before. op_ctxptr[i] = the ctx device ptr
    // or null; opoff[i] is the d_op offset of the non-ctx blocks only.
    // A block is: FORMED in d_op (Stage 3 — op_formed[i]; gets d_op space, filled by the forming pass,
    // not uploaded), or REFERENCED from op_ctx (no d_op space), or UPLOADED (default). Forming inputs are
    // ordinary uploaded blocks. Formed blocks are never ctx-referenced (they live in this bond's d_op).
    auto is_formed = [&](std::size_t i) {
        return i < plan.op_formed.size() && plan.op_formed[i];
    };
    std::vector<std::size_t> opoff(plan.op_data.size(), 0);
    std::vector<const double*> op_ctxptr(plan.op_data.size(), nullptr);
    std::size_t op_tot = 0;
    for (std::size_t i = 0; i < plan.op_data.size(); ++i) {
        if (is_formed(i)) {
            if (!plan.form_resident) continue;  // rolling: formed blocks live in the window, NOT d_op
            opoff[i] = op_tot;                  // resident: a d_op slot, filled by the ctor forming pass
            op_tot += static_cast<std::size_t>(plan.op_size[i]);
            continue;
        }
        const double* c = op_ctx ? op_ctx->device(plan.op_data[i]) : nullptr;
        if (c) { op_ctxptr[i] = c; continue; }
        opoff[i] = op_tot;
        op_tot += static_cast<std::size_t>(plan.op_size[i]);
    }
    // d_op allocation: PREFER plain device memory (slot 0 is reused across bonds, so growing it frees
    // the prior bond's d_op first — no double-hold). Managed (Unified Memory) is a LAST RESORT, taken
    // only when d_op + Ψ/σ + the floor U/V cannot fit the card even plain: it allocates a SEPARATE
    // buffer (the stale plain slot 0 must be released, see below) and, on systems without managed
    // over-subscription (e.g. Leonardo), still OOMs — so it buys nothing once d_op alone exceeds VRAM.
    // The clean free VRAM is the baseline: the grow-only reused pool means the peak per-bond footprint
    // (d_op + U/V + Ψ/σ + descriptors) is what must fit. DMRG_QOPS_GPU_MANAGED forces 1/0 (test/bench).
    const std::size_t op_bytes = op_tot * sizeof(double);
    const std::size_t win_bytes = static_cast<std::size_t>(plan.window_doubles) * sizeof(double);
    const std::size_t clean_free = clean_free_bytes();
    const std::size_t floor_uv = 2u * (16u << 20) * sizeof(double);  // 2 × 16M-double floor buffers
    const std::size_t fixed = op_bytes + win_bytes +
                              (static_cast<std::size_t>(im.total_psi) + im.total_sig)
                                  * sizeof(double) + floor_uv;
    bool managed_op = clean_free && (fixed + clean_free / 16 > clean_free);  // can't fit even plain
    if (const char* e = std::getenv("DMRG_QOPS_GPU_MANAGED")) managed_op = (std::atoi(e) != 0);
    if (prof_level() >= 2) {  // per-bond VRAM line (profiling>=2)
        std::size_t cf = 0, ct = 0;
        cudaMemGetInfo(&cf, &ct);  // current free (reveals pool occupancy vs the clean baseline)
        cudaGetLastError();
        const double fmb = sizeof(double) / 1048576.0;  // doubles → MB
        std::fprintf(stderr, "  [vram] op %.0fMB[a%.0f A%.0f B%.0f S%.0f P%.0f Q%.0f H%.0f] · win %.0fMB · "
                     "U/V %.0fMB · psi/sig %.0fMB · pool-peak %.0fMB · free %.0f→%.0f/%.0fMB [%s]\n",
                     op_bytes / 1048576.0,
                     plan.op_fam[0] * fmb, plan.op_fam[1] * fmb, plan.op_fam[2] * fmb, plan.op_fam[3] * fmb,
                     plan.op_fam[4] * fmb, plan.op_fam[5] * fmb, plan.op_fam[6] * fmb,
                     win_bytes / 1048576.0,
                     (static_cast<std::size_t>(im.total_U) + im.total_V) * sizeof(double) / 1048576.0,
                     (static_cast<std::size_t>(im.total_psi) + im.total_sig) * sizeof(double) / 1048576.0,
                     g_pool_peak / 1048576.0, clean_free / 1048576.0, cf / 1048576.0, ct / 1048576.0,
                     managed_op ? "MANAGED" : "plain");
    }
    if (managed_op) {
        pool_release(0);  // release the stale plain d_op slot so the separate managed buffer has room
        im.d_op = static_cast<double*>(pool_get_managed_op(op_bytes));
    } else {
        managed_op_release();  // release any stale managed buffer from a prior bond
        im.d_op = static_cast<double*>(pool_get(0, op_bytes));
    }
    if (op_tot) {
        std::size_t cap = 4u << 20;  // 4M doubles = 32 MB host staging cap
        for (int sz : plan.op_size) cap = std::max(cap, static_cast<std::size_t>(sz));  // a block must fit
        // Pinned double-buffer (overlap host gather with the async H2D); pageable fallback.
        const bool pinned = g_pin.ensure(cap);
        std::vector<double> pageable;
        if (!pinned) pageable.resize(cap);
        int cur = 0;  // active pinned buffer
        double* stage = pinned ? g_pin.p[0] : pageable.data();
        std::size_t filled = 0;
        int span_blk = 0;  // first block index of the span currently in `stage`
        auto flush = [&] {
            if (!filled) return;
            if (pinned) {
                check_cuda(cudaMemcpyAsync(im.d_op + opoff[span_blk], stage, filled * sizeof(double),
                                           cudaMemcpyHostToDevice),
                           "H2D op (async)");
                check_cuda(cudaEventRecord(g_pin.ev[cur]), "H2D op event");
                cur ^= 1;  // switch buffers; wait until ITS previous copy drained before refilling
                check_cuda(cudaEventSynchronize(g_pin.ev[cur]), "H2D op drain");
                stage = g_pin.p[cur];
            } else {
                check_cuda(cudaMemcpy(im.d_op + opoff[span_blk], stage, filled * sizeof(double),
                                      cudaMemcpyHostToDevice),
                           "H2D op");
            }
            filled = 0;
        };
        for (std::size_t i = 0; i < plan.op_data.size(); ++i) {
            if (op_ctxptr[i] || is_formed(i)) { flush(); continue; }  // ctx-ref or formed → not uploaded
            const std::size_t sz = plan.op_size[i];
            if (filled && filled + sz > cap) flush();  // span full → flush, start a new one
            if (filled == 0) span_blk = static_cast<int>(i);
            std::copy(plan.op_data[i], plan.op_data[i] + sz, stage + filled);
            filled += sz;
        }
        flush();
        if (pinned) check_cuda(cudaDeviceSynchronize(), "H2D op final drain");
        // Managed only: stage the operators device-side up front (avoids a page-fault storm on the
        // first apply's GEMMs). A migration HINT — if op_tot exceeds free VRAM the driver brings what
        // fits and pages the rest on demand, so a failure here is non-fatal; clear it and demand-page.
        if (managed_op) {
            int dev = 0;
            cudaGetDevice(&dev);
            cudaMemPrefetchAsync(im.d_op, op_bytes, dev);
            cudaGetLastError();
        }
    }

    // Device pointer of each operator block: the resident ctx address (Stage 3 reference) or its d_op slot.
    // The GEMM pointer arrays below index this instead of (im.d_op + opoff[...]) so ctx and d_op blocks mix.
    std::vector<const double*> op_dev(plan.op_data.size());
    for (std::size_t i = 0; i < plan.op_data.size(); ++i)
        op_dev[i] = op_ctxptr[i] ? op_ctxptr[i] : (im.d_op + opoff[i]);

    // Stage 3 forming — two modes (plan.form_resident, decided in the plan build):
    //   RESIDENT: formed blocks own d_op slots; ONE zero_kernel + ONE grouped forming launch here
    //             in the ctor; every apply just reads them (the pre-M3a behaviour, kern-cheap).
    //   ROLLING:  formed blocks live in the reused window (slot 22); the ctor bakes per-chunk
    //             GROUP descriptor slices and pipeline_ re-forms each chunk inside every apply.
    // Both use form_grouped_kernel (register accumulation — no atomics). Sources are uploaded/ctx
    // blocks (never formed) → op_dev is valid for them.
    double form_time = 0.0;  // CtorForm: isolated from CtorAlloc (subtracted below) for the profiler
    const double t_form0 = prof ? bsprof_now() : 0.0;
    im.form_resident = plan.form_resident;
    im.d_win = (!plan.form_resident && plan.window_doubles)
                   ? static_cast<double*>(pool_get(22, static_cast<std::size_t>(plan.window_doubles)
                                                           * sizeof(double)))
                   : nullptr;
    {
        // Contribution + output-group descriptors from whichever list is active: plan.form
        // (resident; entries contiguous per out_op, dst = d_op slot) or plan.cform (rolling;
        // entries contiguous per out_off within each chunk, dst = window offset).
        std::vector<const double*> hs;
        std::vector<double> hw;
        std::vector<int> htr;
        std::vector<double*> gd;                 // per group: dst
        std::vector<int> ge, gr, gc, glo, ghi;   // per group: elems/rows/cols/clo/chi
        auto add_entry = [&](const double* s, double w, int tr) {
            hs.push_back(s);
            hw.push_back(w);
            htr.push_back(tr);
        };
        auto open_group = [&](double* dst, int rows, int cols) {
            gd.push_back(dst);
            ge.push_back(rows * cols);
            gr.push_back(rows);
            gc.push_back(cols);
            glo.push_back(static_cast<int>(hs.size()));
            ghi.push_back(0);  // patched on close
        };
        if (plan.form_resident) {
            for (std::size_t j = 0; j < plan.form.size(); ++j) {
                const auto& f = plan.form[j];
                if (j == 0 || plan.form[j - 1].out_op != f.out_op)
                    open_group(im.d_op + opoff[f.out_op], f.rows, f.cols);
                add_entry(op_dev[f.src_op], f.w, f.transpose);
                ghi.back() = static_cast<int>(hs.size());
            }
        } else {
            for (std::size_t c = 0; c < plan.chunks.size(); ++c) {
                im.chunks_fg.push_back(static_cast<int>(gd.size()));
                for (int j = plan.chunks[c].f_lo; j < plan.chunks[c].f_hi; ++j) {
                    const auto& f = plan.cform[j];
                    if (j == plan.chunks[c].f_lo || plan.cform[j - 1].out_off != f.out_off)
                        open_group(im.d_win + f.out_off, f.rows, f.cols);
                    add_entry(op_dev[f.src_op], f.w, f.transpose);
                    ghi.back() = static_cast<int>(hs.size());
                }
                im.chunks_fg.push_back(static_cast<int>(gd.size()));
            }
        }
        const int nf = static_cast<int>(hs.size()), ng = static_cast<int>(gd.size());
        if (nf) {
            im.d_cf_src = static_cast<const double**>(pool_get(23, nf * sizeof(double*)));
            im.d_cf_w = static_cast<double*>(pool_get(24, nf * sizeof(double)));
            im.d_cf_tr = static_cast<int*>(pool_get(25, nf * sizeof(int)));
            im.d_fg_dst = static_cast<double**>(pool_get(26, ng * sizeof(double*)));
            int* gi = static_cast<int*>(pool_get(27, 5ul * ng * sizeof(int)));
            im.d_fg_elems = gi;
            im.d_fg_rows = gi + ng;
            im.d_fg_cols = gi + 2ul * ng;
            im.d_fg_clo = gi + 3ul * ng;
            im.d_fg_chi = gi + 4ul * ng;
            check_cuda(cudaMemcpy(im.d_cf_src, hs.data(), nf * sizeof(double*), cudaMemcpyHostToDevice), "H2D fs");
            check_cuda(cudaMemcpy(im.d_cf_w, hw.data(), nf * sizeof(double), cudaMemcpyHostToDevice), "H2D fw");
            check_cuda(cudaMemcpy(im.d_cf_tr, htr.data(), nf * sizeof(int), cudaMemcpyHostToDevice), "H2D ft");
            check_cuda(cudaMemcpy(im.d_fg_dst, gd.data(), ng * sizeof(double*), cudaMemcpyHostToDevice), "H2D gd");
            up_i(im.d_fg_elems, ge);
            up_i(im.d_fg_rows, gr);
            up_i(im.d_fg_cols, gc);
            up_i(im.d_fg_clo, glo);
            up_i(im.d_fg_chi, ghi);
        }
        if (plan.form_resident && !plan.op_formed.empty()) {
            // Zero ALL formed slots once (covers zero-contribution outputs), then form.
            std::vector<double*> zo;
            std::vector<int> zn;
            for (std::size_t i = 0; i < plan.op_data.size(); ++i)
                if (is_formed(i)) { zo.push_back(im.d_op + opoff[i]); zn.push_back(plan.op_size[i]); }
            if (!zo.empty()) {
                double** dzo = static_cast<double**>(pool_get(28, zo.size() * sizeof(double*) +
                                                                      zo.size() * sizeof(int)));
                int* dzn = reinterpret_cast<int*>(dzo + zo.size());
                check_cuda(cudaMemcpy(dzo, zo.data(), zo.size() * sizeof(double*), cudaMemcpyHostToDevice),
                           "H2D zo");
                check_cuda(cudaMemcpy(dzn, zn.data(), zo.size() * sizeof(int), cudaMemcpyHostToDevice),
                           "H2D zn");
                zero_kernel<<<static_cast<int>(zo.size()), 128>>>(dzo, dzn, static_cast<int>(zo.size()));
                check_cuda(cudaGetLastError(), "zero_kernel");
            }
            if (ng) {
                form_grouped_kernel<<<dim3(ng, 32), 128>>>(im.d_fg_dst, im.d_fg_elems, im.d_fg_rows,
                                                           im.d_fg_cols, im.d_fg_clo, im.d_fg_chi,
                                                           im.d_cf_src, im.d_cf_w, im.d_cf_tr, ng);
                check_cuda(cudaGetLastError(), "form_grouped ctor");
                check_cuda(cudaDeviceSynchronize(), "sync form");
            }
        }
    }
    if (prof) { form_time = bsprof_now() - t_form0; bsprof_add(BsPhase::CtorForm, form_time); }

    im.d_psi = pd(1, im.total_psi);
    // U/V use the EXACT-FIT allocator (shrink as well as grow): the reserve-aware budget reserves the
    // grow-only d_op slot, so as d_op grows over the sweeps the U/V budget shrinks and these buffers
    // must shrink too, else a retained U/V peak + the grown d_op overruns VRAM (the M=3000 sweep-2 OOM).
    im.d_U = static_cast<double*>(pool_get_shrink(2, static_cast<std::size_t>(im.total_U) * sizeof(double)));
    im.d_V = static_cast<double*>(pool_get_shrink(3, static_cast<std::size_t>(im.total_V) * sizeof(double)));
    im.d_sig = pd(4, im.total_sig);

    im.chunks.resize(plan.chunks.size());
    for (std::size_t c = 0; c < plan.chunks.size(); ++c) {  // M3a per-chunk forming GROUP ranges
        if (im.chunks_fg.size() == 2 * plan.chunks.size()) {
            im.chunks[c].fg_lo = im.chunks_fg[2 * c];
            im.chunks[c].fg_hi = im.chunks_fg[2 * c + 1];
        }
        im.chunks[c].win_doubles = plan.form_resident ? 0 : plan.chunks[c].win_doubles;
    }
    // Identity-O^R descriptors (g1 with b_op<0): scaled block-add psi → U. Built in chunk order
    // with per-chunk ranges, so apply() can run just one chunk's copies into the reused U buffer.
    {
        std::vector<int> src, dst, len;
        std::vector<double> sgn;
        for (std::size_t c = 0; c < plan.chunks.size(); ++c) {
            im.chunks[c].idR_lo = static_cast<int>(src.size());
            for (int i = plan.chunks[c].g1_lo; i < plan.chunks[c].g1_hi; ++i) {
                const auto& e = plan.g1[i];
                if (e.b_op < 0) { src.push_back(e.a_off); dst.push_back(e.u_off);
                                  len.push_back(e.rows * e.cols); sgn.push_back(e.sgn); }
            }
            im.chunks[c].idR_hi = static_cast<int>(src.size());
        }
        im.nidR = static_cast<int>(src.size());
        im.d_idR_src = pii(5, src.size()); im.d_idR_dst = pii(6, src.size());
        im.d_idR_len = pii(7, src.size()); im.d_idR_sgn = pd(8, sgn.size());
        up_i(im.d_idR_src, src); up_i(im.d_idR_dst, dst); up_i(im.d_idR_len, len); up_d(im.d_idR_sgn, sgn);
    }
    // Identity-O^L descriptors (g2 with a_op<0): block-add U → V. Per-chunk ranges.
    {
        std::vector<int> src, dst, len;
        for (std::size_t c = 0; c < plan.chunks.size(); ++c) {
            im.chunks[c].idL_lo = static_cast<int>(src.size());
            for (int i = plan.chunks[c].g2_lo; i < plan.chunks[c].g2_hi; ++i) {
                const auto& e = plan.g2[i];
                if (e.a_op < 0) { src.push_back(e.b_off); dst.push_back(e.v_off);
                                  len.push_back(e.rows * e.cols); }
            }
            im.chunks[c].idL_hi = static_cast<int>(src.size());
        }
        im.nidL = static_cast<int>(src.size());
        im.d_idL_src = pii(9, src.size()); im.d_idL_dst = pii(10, src.size()); im.d_idL_len = pii(11, src.size());
        up_i(im.d_idL_src, src); up_i(im.d_idL_dst, dst); up_i(im.d_idL_len, len);
    }
    // ζ-reduction descriptors (flat, in plan.red order). red is 1:1 with plan.red, so a chunk's
    // reduction range is just plan.chunks[c].red_lo/hi (V is chunk-local, s_off accumulates into σ).
    {
        std::vector<int> voff, soff, len;
        std::vector<double> zeta;
        for (const auto& r : plan.red) { voff.push_back(r.v_off); soff.push_back(r.s_off);
                                         len.push_back(r.rows * r.cols); zeta.push_back(r.zeta); }
        for (std::size_t c = 0; c < plan.chunks.size(); ++c) {
            im.chunks[c].red_lo = plan.chunks[c].red_lo;
            im.chunks[c].red_hi = plan.chunks[c].red_hi;
        }
        im.nred = static_cast<int>(voff.size());
        im.d_red_voff = pii(12, voff.size()); im.d_red_soff = pii(13, voff.size());
        im.d_red_len = pii(14, voff.size()); im.d_red_zeta = pd(15, zeta.size());
        up_i(im.d_red_voff, voff); up_i(im.d_red_soff, soff); up_i(im.d_red_len, len); up_d(im.d_red_zeta, zeta);
    }

    // Build a stage's colored/scaled GEMM groups + device pointer arrays, GROUPED WITHIN EACH CHUNK
    // (cross-chunk grouping is impossible — chunks reuse the same U/V offsets). Within a chunk, Key
    // orders by color (cross-color beta=1 accumulation runs ascending), then alpha (one sign/group).
    // Identity GEMMs (op index <0) are handled by the kernels above. Records per-chunk group ranges.
    auto build_stage = [&](bool stage2, std::vector<Group>& groups, const double*** dA,
                           const double*** dB, double*** dC, int slotBase) {
        struct Key {
            int color, trans, m, n, k, opld, sgnbit;
            bool operator<(const Key& o) const {
                return std::tie(color, trans, m, n, k, opld, sgnbit) <
                       std::tie(o.color, o.trans, o.m, o.n, o.k, o.opld, o.sgnbit);
            }
        };
        std::vector<const double*> hA, hB;
        std::vector<double*> hC;
        // One entry per non-identity GEMM — reserve upfront (the incremental growth of these
        // multi-million-entry vectors was a visible ctorGroup cost at small-M bonds).
        const std::size_t nres = stage2 ? plan.g2.size() : plan.g1.size();
        hA.reserve(nres);
        hB.reserve(nres);
        hC.reserve(nres);
        int pos = 0;
        for (std::size_t c = 0; c < plan.chunks.size(); ++c) {
            const int glo = stage2 ? plan.chunks[c].g2_lo : plan.chunks[c].g1_lo;
            const int ghi = stage2 ? plan.chunks[c].g2_hi : plan.chunks[c].g1_hi;
            // M3a: ROLLING formed op ids resolve to THIS chunk's window offsets; RESIDENT formed
            // blocks own d_op slots, so op_dev already points at them.
            std::unordered_map<int, const double*> wmap;
            if (!plan.form_resident)
                for (int w = plan.chunks[c].w_lo; w < plan.chunks[c].w_hi; ++w)
                    wmap.emplace(plan.cwin_op[w], im.d_win + plan.cwin_off[w]);
            auto opres = [&](int id) -> const double* {
                if (!plan.form_resident && is_formed(static_cast<std::size_t>(id))) return wmap.at(id);
                return op_dev[id];
            };
            // Sort-based grouping (bit-identical to the former std::map: ascending Key order,
            // entries within a key in original i order via stable_sort) — the map's per-entry
            // node allocations dominated the ctor host time at millions of g1/g2 entries.
            std::vector<std::pair<Key, int>> ent;
            ent.reserve(static_cast<std::size_t>(ghi - glo));
            for (int i = glo; i < ghi; ++i) {
                if (!stage2) {
                    const auto& e = plan.g1[i];
                    if (e.b_op < 0) continue;  // identity → kernel
                    ent.push_back({{e.color, e.transB, e.rows, e.cols, e.k, e.b_ld, e.sgn < 0 ? 1 : 0}, i});
                } else {
                    const auto& e = plan.g2[i];
                    if (e.a_op < 0) continue;
                    // P2-V6: the odd-h.c. column parity groups by sign into the batch alpha (as g1).
                    ent.push_back({{e.color, e.transA, e.rows, e.cols, e.k, e.a_ld, e.sgn < 0 ? 1 : 0}, i});
                }
            }
            std::stable_sort(ent.begin(), ent.end(),
                             [](const auto& x, const auto& y) { return x.first < y.first; });
            const int grp_lo = static_cast<int>(groups.size());
            for (std::size_t r0 = 0; r0 < ent.size();) {
                std::size_t r1 = r0;
                while (r1 < ent.size() && !(ent[r0].first < ent[r1].first)) ++r1;  // equal-key run
                const Key& key = ent[r0].first;
                Group grp;
                grp.m = key.m; grp.n = key.n; grp.k = key.k;
                grp.off = pos; grp.cnt = static_cast<int>(r1 - r0);
                if (!stage2) {  // C(U) = sgn · A(psi) · op(B = O^R)
                    grp.opA = CUBLAS_OP_N;
                    grp.opB = key.trans ? CUBLAS_OP_T : CUBLAS_OP_N;
                    grp.lda = key.k; grp.ldb = key.opld; grp.ldc = key.n;
                    grp.alpha = key.sgnbit ? -1.0 : 1.0;
                } else {  // C(V) = sgn · op(A = O^L) · B(U)
                    grp.opA = key.trans ? CUBLAS_OP_T : CUBLAS_OP_N;
                    grp.opB = CUBLAS_OP_N;
                    grp.lda = key.opld; grp.ldb = key.n; grp.ldc = key.n;
                    grp.alpha = key.sgnbit ? -1.0 : 1.0;  // P2-V6 odd-h.c. column parity
                }
                for (std::size_t r = r0; r < r1; ++r) {
                    const int i = ent[r].second;
                    if (!stage2) {
                        const auto& e = plan.g1[i];
                        hA.push_back(im.d_psi + e.a_off);
                        hB.push_back(opres(e.b_op));
                        hC.push_back(im.d_U + e.u_off);
                    } else {
                        const auto& e = plan.g2[i];
                        hA.push_back(opres(e.a_op));
                        hB.push_back(im.d_U + e.b_off);
                        hC.push_back(im.d_V + e.v_off);
                    }
                }
                pos += grp.cnt;
                groups.push_back(grp);
                r0 = r1;
            }
            if (!stage2) { im.chunks[c].g1g_lo = grp_lo; im.chunks[c].g1g_hi = (int)groups.size(); }
            else { im.chunks[c].g2g_lo = grp_lo; im.chunks[c].g2g_hi = (int)groups.size(); }
        }
        const int n = (int)hA.size();
        if (n) {
            *dA = static_cast<const double**>(pool_get(slotBase, n * sizeof(double*)));
            *dB = static_cast<const double**>(pool_get(slotBase + 1, n * sizeof(double*)));
            *dC = static_cast<double**>(pool_get(slotBase + 2, n * sizeof(double*)));
            check_cuda(cudaMemcpy(*dA, hA.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "H2D dA");
            check_cuda(cudaMemcpy(*dB, hB.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "H2D dB");
            check_cuda(cudaMemcpy(*dC, hC.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "H2D dC");
        }
    };
    const double t_grp0 = prof ? bsprof_now() : 0.0;
    if (prof) bsprof_add(BsPhase::CtorAlloc, t_grp0 - t_ctor0 - form_time);  // forming split into CtorForm
    build_stage(false, im.g1, &im.d_A1, &im.d_B1, &im.d_C1, 16);
    build_stage(true, im.g2, &im.d_A2, &im.d_B2, &im.d_C2, 19);
    if (prof) bsprof_add(BsPhase::CtorGroup, bsprof_now() - t_grp0);
}

GpuCompBs::~GpuCompBs() { delete impl_; }

// Cumulative FP64 GEMM work executed by GpuCompBs::apply (P6): Σ 2·m·n·k over the plan's real
// GEMMs (identity copies excluded), accumulated per apply. The sweep summary divides the delta by
// the gemm seconds → achieved TFLOPS (the paper reaches 13-15 on an A100 via FP64 tensor cores).
namespace { double g_comp_flops = 0.0; }
double gpu_comp_gemm_flops() { return g_comp_flops; }

// The chunked stage-1/stage-2/ζ pipeline over the internal buffers (im.d_psi → im.d_sig).
// Shared by apply (host pointers, PCIe in/out) and apply_dev (device pointers, D2D in/out).
void GpuCompBs::pipeline_() {
    Impl& im = *impl_;
    g_comp_flops += im.plan_flops;
    const double one = 1.0;

    // Per-phase timing (DMRG_QOPS_PROF): a sync-then-clock so each region's wall-clock is its real
    // GPU execution, not just the async launch. The syncs serialize the (already non-overlapped)
    // pipeline — profiling-mode only; correctness/result unchanged.
    const bool prof = bsprof_on();
    auto mark = [&]() -> double {
        if (prof) check_cuda(cudaDeviceSynchronize(), "prof sync");
        return prof ? bsprof_now() : 0.0;
    };
    double tp = prof ? bsprof_now() : 0.0;

    // σ accumulates across chunks → zero it once, up front.
    check_cuda(cudaMemset(im.d_sig, 0, im.total_sig * sizeof(double)), "memset sig");

    // Process terms chunk-by-chunk, REUSING the bounded U/V buffers (the VRAM fix): per chunk, zero
    // U/V, run the chunk's identity copies + colored GEMMs (stage 1 → U, stage 2 → V), then
    // accumulate ζ·V into σ. Equivalent to the old all-terms pass, but VRAM ~ one chunk, not nterm.
    for (const Impl::CExec& c : im.chunks) {
        // M3a rolling forming (resident mode: win_doubles == 0 and fg ranges empty → no-ops):
        // zero the chunk's window prefix (covers zero-contribution outputs), then re-form this
        // chunk's comp-op blocks (grouped kernel, register accumulation). Runs inside EVERY
        // apply, same stream ⇒ ordered before the GEMMs that read the window.
        if (c.win_doubles)
            check_cuda(cudaMemset(im.d_win, 0, static_cast<std::size_t>(c.win_doubles) * sizeof(double)),
                       "memset win");
        const int nfo = c.fg_hi - c.fg_lo;
        if (nfo) {
            form_grouped_kernel<<<dim3(nfo, 32), 128>>>(
                im.d_fg_dst + c.fg_lo, im.d_fg_elems + c.fg_lo, im.d_fg_rows + c.fg_lo,
                im.d_fg_cols + c.fg_lo, im.d_fg_clo + c.fg_lo, im.d_fg_chi + c.fg_lo,
                im.d_cf_src, im.d_cf_w, im.d_cf_tr, nfo);
        }
        // Stage 1: U = sgn · Ψ_block · op(O^R).
        if (im.total_U) check_cuda(cudaMemset(im.d_U, 0, im.total_U * sizeof(double)), "memset U");
        const int nR = c.idR_hi - c.idR_lo;
        if (nR)
            idr_kernel<<<nR, 128>>>(im.d_psi, im.d_U, im.d_idR_src + c.idR_lo, im.d_idR_dst + c.idR_lo,
                                    im.d_idR_len + c.idR_lo, im.d_idR_sgn + c.idR_lo, nR);
        { double t = mark(); if (prof) { bsprof_add(BsPhase::Kern, t - tp); tp = t; } }
        for (int gi = c.g1g_lo; gi < c.g1g_hi; ++gi) {
            const Group& g = im.g1[gi];
            check_cublas(cublasDgemmBatched(cublas_handle(), g.opB, g.opA, g.n, g.m, g.k, &g.alpha,
                                            im.d_B1 + g.off, g.ldb, im.d_A1 + g.off, g.lda, &one,
                                            im.d_C1 + g.off, g.ldc, g.cnt), "bs stage1");
        }
        { double t = mark(); if (prof) { bsprof_add(BsPhase::Gemm, t - tp); tp = t; } }

        // Stage 2: V = op(O^L) · U.
        if (im.total_V) check_cuda(cudaMemset(im.d_V, 0, im.total_V * sizeof(double)), "memset V");
        const int nL = c.idL_hi - c.idL_lo;
        if (nL)
            idl_kernel<<<nL, 128>>>(im.d_U, im.d_V, im.d_idL_src + c.idL_lo, im.d_idL_dst + c.idL_lo,
                                    im.d_idL_len + c.idL_lo, nL);
        { double t = mark(); if (prof) { bsprof_add(BsPhase::Kern, t - tp); tp = t; } }
        for (int gi = c.g2g_lo; gi < c.g2g_hi; ++gi) {
            const Group& g = im.g2[gi];
            check_cublas(cublasDgemmBatched(cublas_handle(), g.opB, g.opA, g.n, g.m, g.k, &g.alpha,
                                            im.d_B2 + g.off, g.ldb, im.d_A2 + g.off, g.lda, &one,
                                            im.d_C2 + g.off, g.ldc, g.cnt), "bs stage2");
        }
        { double t = mark(); if (prof) { bsprof_add(BsPhase::Gemm, t - tp); tp = t; } }

        // ζ-reduction: σ += ζ · V (this chunk's terms; s_off is global, V is chunk-local).
        const int nr = c.red_hi - c.red_lo;
        if (nr)
            red_kernel<<<nr, 128>>>(im.d_V, im.d_sig, im.d_red_voff + c.red_lo, im.d_red_soff + c.red_lo,
                                    im.d_red_len + c.red_lo, im.d_red_zeta + c.red_lo, nr);
        { double t = mark(); if (prof) { bsprof_add(BsPhase::Kern, t - tp); tp = t; } }
    }
    check_cuda(cudaGetLastError(), "bs kernel launch");
}

void GpuCompBs::apply(const double* psi, double* sig) {
    Impl& im = *impl_;
    if (im.total_sig == 0) return;
    const bool prof = bsprof_on();
    double tp = prof ? bsprof_now() : 0.0;
    check_cuda(cudaMemcpy(im.d_psi, psi, im.total_psi * sizeof(double), cudaMemcpyHostToDevice), "H2D psi");
    if (prof) { check_cuda(cudaDeviceSynchronize(), "prof sync"); const double t = bsprof_now();
                bsprof_add(BsPhase::H2D, t - tp); }
    pipeline_();
    tp = prof ? bsprof_now() : 0.0;
    check_cuda(cudaMemcpy(sig, im.d_sig, im.total_sig * sizeof(double), cudaMemcpyDeviceToHost), "D2H sig");
    check_cuda(cudaDeviceSynchronize(), "sync");
    if (prof) bsprof_add(BsPhase::D2H, bsprof_now() - tp);
}

void GpuCompBs::apply_dev(const double* d_psi, double* d_sig) {
    Impl& im = *impl_;
    if (im.total_sig == 0) return;
    check_cuda(cudaMemcpy(im.d_psi, d_psi, im.total_psi * sizeof(double), cudaMemcpyDeviceToDevice),
               "D2D psi");
    pipeline_();
    check_cuda(cudaMemcpy(d_sig, im.d_sig, im.total_sig * sizeof(double), cudaMemcpyDeviceToDevice),
               "D2D sig");
}

// ---- Device-resident Davidson (P5/RC4) ---------------------------------------------------------
// Mirrors davidson_ground_bs (dmrg_qops.cpp) with the subspace on the GPU: V, W = H·V as n×k
// column-major device matrices; Hss = VᵀW via one Dgemm per iteration (k² ≤ 1600 doubles D2H);
// the k×k eigh on the host; the preconditioner as an elementwise kernel. Differences from the
// host loop, both tolerance-safe: cuBLAS reductions (dot/nrm2 orders) and CGS2 orthogonalization
// instead of MGS2.

namespace {
__global__ void precond_kernel(double* t, const double* r, const double* diag, double lam, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double den = diag[i] - lam;
    if (fabs(den) < 1e-6) den = den < 0 ? -1e-6 : 1e-6;
    t[i] = r[i] / den;
}
// RAII device buffer for the Davidson working set (dedicated cudaMalloc — freed before the grow).
struct DevBufD {
    double* p = nullptr;
    explicit DevBufD(std::size_t n) {
        if (cudaMalloc(&p, n * sizeof(double)) != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error("gpu_davidson: cudaMalloc failed (VRAM)");
        }
    }
    ~DevBufD() { if (p) cudaFree(p); }
    DevBufD(const DevBufD&) = delete;
    DevBufD& operator=(const DevBufD&) = delete;
};
// Growable column-major (n rows) device matrix for the Krylov basis V/W. A warm-started solve
// converges in far fewer than maxdim iterations, so committing 2·maxdim·n upfront wastes the
// peak; instead start at a few columns and double on demand (D2D move). A failed grow is NOT
// fatal — the caller restarts the subspace from the current Ritz vector and keeps iterating.
struct DevGrowBufD {
    double* p = nullptr;
    std::size_t rows = 0, cap = 0;  // capacity in columns
    DevGrowBufD(std::size_t n, std::size_t cols0) : rows(n) {
        if (cudaMalloc(&p, rows * cols0 * sizeof(double)) != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error("gpu_davidson: cudaMalloc failed (VRAM)");
        }
        cap = cols0;
    }
    ~DevGrowBufD() { if (p) cudaFree(p); }
    DevGrowBufD(const DevGrowBufD&) = delete;
    DevGrowBufD& operator=(const DevGrowBufD&) = delete;
    // Make room for `cols` columns preserving the first `live`; false on VRAM exhaustion
    // (the old buffer stays valid so the caller can restart instead of dying).
    bool ensure(std::size_t cols, std::size_t live) {
        if (cols <= cap) return true;
        std::size_t want = cap * 2 > cols ? cap * 2 : cols;
        double* np = nullptr;
        while (cudaMalloc(&np, rows * want * sizeof(double)) != cudaSuccess) {
            cudaGetLastError();
            if (want == cols) return false;
            want = want / 2 > cols ? want / 2 : cols;
        }
        if (live && cudaMemcpy(np, p, rows * live * sizeof(double), cudaMemcpyDeviceToDevice) !=
                        cudaSuccess) {
            cudaGetLastError();
            cudaFree(np);
            return false;
        }
        cudaFree(p);
        p = np;
        cap = want;
        return true;
    }
};
}  // namespace

double gpu_davidson_ground(GpuCompBs& hx, int n, const double* h_diag, double* h_psi,
                           int max_it, int maxdim, double rtol) {
    if (!cuda_available() || n <= 0) throw std::runtime_error("gpu_davidson: no device / empty");
    cublasHandle_t h = cublas_handle();
    // Clamp the subspace to the free VRAM: V+W (2·maxdim·n) + diag/x/Hx/r/Hss (~6n) must fit in
    // half of what is currently free (the other half stays for apply_dev's own U/V traffic).
    std::size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    cudaGetLastError();
    const std::size_t nb = static_cast<std::size_t>(n) * sizeof(double);
    const long fit = static_cast<long>(((free_b / 2) > 6 * nb ? (free_b / 2) - 6 * nb : 0) / (2 * nb));
    if (fit < 8) throw std::runtime_error("gpu_davidson: VRAM too tight for the subspace");
    if (maxdim > fit) maxdim = static_cast<int>(fit);

    // Lazy Krylov basis: commit 8 columns, grow on demand (a VRAM-exhausted grow restarts the
    // subspace below instead of falling back to the host).
    const std::size_t cols0 = static_cast<std::size_t>(maxdim < 8 ? maxdim : 8);
    DevGrowBufD dV(static_cast<std::size_t>(n), cols0), dW(static_cast<std::size_t>(n), cols0);
    DevBufD dDiag(n), dX(n), dHx(n), dR(n), dC(maxdim);
    DevBufD dHss(static_cast<std::size_t>(maxdim) * maxdim);
    check_cuda(cudaMemcpy(dDiag.p, h_diag, nb, cudaMemcpyHostToDevice), "H2D diag");
    check_cuda(cudaMemcpy(dV.p, h_psi, nb, cudaMemcpyHostToDevice), "H2D guess");

    const double one = 1.0, zero = 0.0, mone = -1.0;
    auto nrm2 = [&](const double* v) {
        double r = 0.0;
        check_cublas(cublasDnrm2(h, n, v, 1, &r), "dnrm2");
        return r;
    };
    double nr = nrm2(dV.p);
    if (nr < 1e-300) {  // stale/empty guess → the host path's xorshift randomize, then upload
        std::vector<double> tmp(n);
        unsigned long sd = 12345;
        for (double& x : tmp) {
            sd ^= sd << 13; sd ^= sd >> 7; sd ^= sd << 17;
            x = (sd % 20001) / 10000.0 - 1.0;
        }
        check_cuda(cudaMemcpy(dV.p, tmp.data(), nb, cudaMemcpyHostToDevice), "H2D rand");
        nr = nrm2(dV.p);
    }
    if (nr < 1e-300) return 1e18;  // empty in-sector (no blocks) — mirror the host path
    { const double s = 1.0 / nr; check_cublas(cublasDscal(h, n, &s, dV.p, 1), "dscal v0"); }

    double lam = 0.0;
    int k = 0;
    bool have_x = false;
    for (int it = 0; it < max_it; ++it) {
        // W_k = H · V_k (device-resident matvec; the pack layout is shared: total_psi == total_sig).
        hx.apply_dev(dV.p + static_cast<std::size_t>(k) * n, dW.p + static_cast<std::size_t>(k) * n);
        ++k;
        // Hss = Vᵀ·W (k×k, column-major) — one GEMM; only k² doubles cross PCIe. Same matrix the
        // host loop builds from k² block-sparse dots (dot(V_i, W_j)).
        check_cublas(cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, k, k, n, &one, dV.p, n, dW.p, n, &zero,
                                 dHss.p, k), "hss gemm");
        std::vector<double> hss(static_cast<std::size_t>(k) * k);
        check_cuda(cudaMemcpy(hss.data(), dHss.p, hss.size() * sizeof(double), cudaMemcpyDeviceToHost),
                   "D2H hss");
        DenseMatrix A(k, k, 0.0);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j) A(i, j) = hss[static_cast<std::size_t>(j) * k + i];
        std::vector<double> ev;
        DenseMatrix S;
        eigh(A, ev, &S);
        lam = ev[0];
        std::vector<double> s0(k);
        for (int i = 0; i < k; ++i) s0[i] = S(i, 0);
        check_cuda(cudaMemcpy(dC.p, s0.data(), k * sizeof(double), cudaMemcpyHostToDevice), "H2D s0");
        // x = V·s0 ; Hx = W·s0 ; r = Hx − λ·x
        check_cublas(cublasDgemv(h, CUBLAS_OP_N, n, k, &one, dV.p, n, dC.p, 1, &zero, dX.p, 1), "x=Vs");
        check_cublas(cublasDgemv(h, CUBLAS_OP_N, n, k, &one, dW.p, n, dC.p, 1, &zero, dHx.p, 1), "Hx=Ws");
        have_x = true;
        check_cublas(cublasDcopy(h, n, dHx.p, 1, dR.p, 1), "r=Hx");
        { const double nl = -lam; check_cublas(cublasDaxpy(h, n, &nl, dX.p, 1, dR.p, 1), "r-=lx"); }
        const double rn = nrm2(dR.p);
        // Converge on the true residual only (see davidson_ground_bs — |Δλ| early-stop false-plateaus).
        if (rn < rtol) break;
        // Diagonal preconditioner t = r / (diag − λ), in place on dR.
        precond_kernel<<<(n + 255) / 256, 256>>>(dR.p, dR.p, dDiag.p, lam, n);
        check_cuda(cudaGetLastError(), "precond");
        // Restart when the subspace hits maxdim OR the lazy basis cannot grow (VRAM exhausted
        // mid-solve — degrade to a restart, never die): V = {x}, W = {Hx}.
        const std::size_t knext = static_cast<std::size_t>(k) + 1;
        if (k >= maxdim || !dV.ensure(knext, k) || !dW.ensure(knext, k)) {
            check_cublas(cublasDcopy(h, n, dX.p, 1, dV.p, 1), "restart V");
            check_cublas(cublasDcopy(h, n, dHx.p, 1, dW.p, 1), "restart W");
            k = 1;
        }
        // Orthogonalize t against V: classical Gram-Schmidt, twice (CGS2) — two GEMVs per pass.
        for (int pass = 0; pass < 2; ++pass) {
            check_cublas(cublasDgemv(h, CUBLAS_OP_T, n, k, &one, dV.p, n, dR.p, 1, &zero, dC.p, 1),
                         "gs c=V't");
            check_cublas(cublasDgemv(h, CUBLAS_OP_N, n, k, &mone, dV.p, n, dC.p, 1, &one, dR.p, 1),
                         "gs t-=Vc");
        }
        const double tn = nrm2(dR.p);
        if (tn < 1e-12) break;
        { const double s = 1.0 / tn; check_cublas(cublasDscal(h, n, &s, dR.p, 1), "dscal t"); }
        check_cublas(cublasDcopy(h, n, dR.p, 1, dV.p + static_cast<std::size_t>(k) * n, 1), "append v");
    }
    if (!have_x) throw std::runtime_error("gpu_davidson: no iteration completed");
    check_cuda(cudaMemcpy(h_psi, dX.p, nb, cudaMemcpyDeviceToHost), "D2H x");
    return lam;
}

}  // namespace dmrg
