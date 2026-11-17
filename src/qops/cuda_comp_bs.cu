#include "qops/cuda_comp.hpp"

#include "common/cprof.hpp"        // prof_level() — gate the per-bond [BSMEM] VRAM line at profiling>=2
#include "common/cuda_runtime.hpp" // cuda_available()
#include "common/cuda_util.cuh"
#include "common/rssmark.hpp" // rss_mem_total_mb — the host-memory share the form cache may take
#include "qops/bsprof.hpp"
#include "qops/config.hpp"    // qops_cfg — gpu_managed override
#include "qops/cuda_gemm.hpp" // GpuBondCtx (device-resident operator reference)
#include "qops/mpi.hpp"       // qops_mpi / qops_node_local_size — rank id and ranks per host

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace dmrg {

// Block-sparse device executor for one bond's complementary-operator matvec (Eqs. 9-13) — the device form of
// CompBatched::apply_bs. Ψ/σ and the stage intermediates U/V are PACKED per (sector,sector) block
// (VRAM ~S× smaller than a flat per-term nterm×M_L×M_R layout). Per apply: colored/scaled O^R GEMMs
// into U, O^L GEMMs into V, ζ-reduction into σ. Identity factors are never materialized: an
// identity-O^R term's stage-2 GEMM reads the packed Ψ directly (G2::b_psi) and an identity-O^L
// term's reduction reads U (Red::from_u) — no copy kernels, no U/V space for them. The parity
// sign is the per-group GEMM alpha (cublasDgemmBatched shares one alpha → GEMMs are grouped by sign).
// Validated against CompBatched::apply_bs_via_plan (CPU replay) / apply_bs.

namespace {

// ζ-reduction, GROUPED per output σ block: σ[soff+e] += Σ_j ζ_j·V[voff_j+e]. One group = all of a
// chunk's reduction entries targeting the same σ block; each element is read-modified-written by
// exactly ONE thread and the ζ-sum runs in the fixed entry order (the CPU replay's per-element
// order) → the σ sum is DETERMINISTIC run-to-run. Replaces a per-entry atomicAdd kernel whose
// scheduler-dependent add order caused roundoff-level run-to-run energy flips — and which paid a
// σ read-modify-write per ENTRY instead of per group (~multiplicity× more σ traffic). σ
// accumulates across chunks through the sequential same-stream launches.
// voff entries < 0 are U-BACKED (~offset — an identity-O^L term reduces its stage-1 output
// directly, no stage-2 copy).
// σ block lengths span orders of magnitude (a dominant sector against an edge one), so BLOCKS
// CLAIM FIXED-SIZE CHUNKS OF THE TOTAL WORK and binary-search the per-group chunk prefix for their
// group — a fixed grid per group would give the longest block the same threads as the shortest and
// leave the device idle on it. All threads of a block stay in one group (coalesced), and each
// element keeps exactly one owner, so the accumulation order is unchanged (deterministic).
constexpr int kRedChunk = 1024;
__global__ void red_gather_kernel(const double* V,
                                  const double* U,
                                  double* sig,
                                  const int* g_soff,
                                  const int* g_len,
                                  const int* g_elo,
                                  const int* g_ehi,
                                  const int* g_cpre,
                                  const int* voff,
                                  const double* zeta,
                                  int ng,
                                  long nchunk) {
    const int cbase = g_cpre[0]; // the descriptors are a slice of the run's global arrays
    for (long ch = blockIdx.x; ch < nchunk; ch += gridDim.x) {
        int blo = 0, bhi = ng - 1;
        while (blo < bhi) {
            const int mid = (blo + bhi + 1) / 2;
            if (g_cpre[mid] - cbase <= ch)
                blo = mid;
            else
                bhi = mid - 1;
        }
        const int g = blo;
        const int len = g_len[g], lo = g_elo[g], hi = g_ehi[g];
        const long e0 = (ch - (g_cpre[g] - cbase)) * kRedChunk;
        const int e1 = static_cast<int>(e0 + kRedChunk < len ? e0 + kRedChunk : len);
        double* s = sig + g_soff[g];
        for (int e = static_cast<int>(e0) + threadIdx.x; e < e1; e += blockDim.x) {
            double acc = s[e];
            for (int j = lo; j < hi; ++j) {
                const int o = voff[j];
                acc += zeta[j] * (o >= 0 ? V[o + e] : U[~o + e]);
            }
            s[e] = acc;
        }
    }
}

// Non-finite audit (config nan_check): flags[b] = 1 when slot b holds a NaN or an Inf. One block
// row per slot, grid.y tiles a long slot; a hit only ever writes 1, so the races are benign.
__global__ void nonfinite_kernel(const double* const* slot, const long* len, int n, int* flags) {
    const int b = blockIdx.x;
    if (b >= n || !slot[b])
        return;
    const double* p = slot[b];
    for (long e = blockIdx.y * static_cast<long>(blockDim.x) + threadIdx.x; e < len[b];
         e += static_cast<long>(gridDim.y) * blockDim.x)
        if (!isfinite(p[e])) {
            flags[b] = 1;
            return;
        }
}

// Which of the device slots (ptr, length in doubles) hold a non-finite value. Synchronous; temporary
// device arrays (an audit path, not the pool).
std::vector<int> nonfinite_slots(const std::vector<const double*>& ptr, const std::vector<long>& len) {
    const int n = static_cast<int>(ptr.size());
    std::vector<int> flags(static_cast<std::size_t>(n), 0);
    if (n == 0)
        return flags;
    const double** dp = nullptr;
    long* dl = nullptr;
    int* df = nullptr;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&dp), n * sizeof(double*)), "nan audit ptrs");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&dl), n * sizeof(long)), "nan audit lens");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&df), n * sizeof(int)), "nan audit flags");
    check_cuda(cudaMemcpy(dp, ptr.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "nan audit H2D");
    check_cuda(cudaMemcpy(dl, len.data(), n * sizeof(long), cudaMemcpyHostToDevice), "nan audit H2D");
    check_cuda(cudaMemset(df, 0, n * sizeof(int)), "nan audit zero");
    nonfinite_kernel<<<dim3(static_cast<unsigned>(n), 8), 256>>>(dp, dl, n, df);
    check_cuda(cudaGetLastError(), "nan audit kernel");
    check_cuda(cudaMemcpy(flags.data(), df, n * sizeof(int), cudaMemcpyDeviceToHost), "nan audit D2H");
    cudaFree(dp);
    cudaFree(dl);
    cudaFree(df);
    return flags;
}

// Zero the formed op slots in ONE launch (one block per slot) — replaces a per-slot cudaMemset loop,
// which on WSL2 is hundreds of separate API calls per bond (dominant launch overhead in the forming pass).
__global__ void zero_kernel(double* const* slot, const int* len, int n) {
    // grid.y spreads a long slot over several blocks; the slot lengths differ by orders of
    // magnitude, so one block per slot would let the longest one set the kernel's duration.
    const int b = blockIdx.x;
    if (b >= n)
        return;
    double* p = slot[b];
    for (int e = blockIdx.y * blockDim.x + threadIdx.x; e < len[b]; e += gridDim.y * blockDim.x)
        p[e] = 0.0;
}

// Device forming, GROUPED: one OUTPUT block per grid.x (element tiles over grid.y), sequential
// register accumulation over its [clo,chi) contributions, then ONE write. A per-contribution
// atomicAdd kernel would serialize exactly where a comp-op's ~K² contributions hit the SAME
// elements — with per-apply (rolling) forming that serialization dominates the kernel time.
// Write semantics: entry-carrying outputs need no pre-zeroing; zero-contribution
// outputs are covered by zero_kernel (resident) / the window memset (rolling).
// tr[j] ⇒ the output is rows×cols row-major and src[j] holds its transpose (cols×rows).
__global__ void form_grouped_kernel(double* const* dst,
                                    const int* elems,
                                    const int* rows,
                                    const int* cols,
                                    const int* clo,
                                    const int* chi,
                                    const double* const* src,
                                    const double* w,
                                    const int* tr,
                                    int nout,
                                    int accumulate) {
    const int o = blockIdx.x;
    if (o >= nout)
        return;
    const int n = elems[o], rw = rows[o], cl = cols[o], lo = clo[o], hi = chi[o];
    double* d = dst[o];
    if (rw > 0 && cl > 0 && static_cast<long>(rw) * cl == n) {
        // Iterate (row, column) instead of a flat index: the transposed source needs r and c, and
        // deriving them from a flat index costs an integer division AND modulo per element (the
        // device emulates both). Rows over grid.y, columns over the threads (coalesced).
        for (int r = blockIdx.y; r < rw; r += gridDim.y)
            for (int c = threadIdx.x; c < cl; c += blockDim.x) {
                const int e = r * cl + c;
                double acc = 0.0;
                for (int j = lo; j < hi; ++j)
                    acc += w[j] * (tr[j] ? src[j][c * rw + r] : src[j][e]);
                d[e] = accumulate ? d[e] + acc : acc;
            }
        return;
    }
    for (int e = blockIdx.y * blockDim.x + threadIdx.x; e < n; e += gridDim.y * blockDim.x) {
        double acc = 0.0;
        const int r = cl > 0 ? e / cl : 0, c = cl > 0 ? e % cl : 0;
        for (int j = lo; j < hi; ++j)
            acc += w[j] * (tr[j] ? src[j][c * rw + r] : src[j][e]);
        d[e] = accumulate ? d[e] + acc : acc;
    }
}

// One shape group of identical (color, trans, m, n, k, op-ld, alpha) GEMMs at [off, off+cnt).
// color = the per-C-slot occurrence index: same-color groups write DISJOINT C slots (concurrent-
// safe); cross-color groups accumulate into the same slots (must stay ordered).
struct Group {
    cublasOperation_t opA, opB;
    int m, n, k, lda, ldb, ldc, off, cnt, color;
    double alpha;
};

// Concurrent-GEMM streams (paper §2.3: "combine the use of batched GEMM with CUDA streams" — at
// small batchCounts/block sizes a single stream leaves the device underfilled between launches).
// One cuBLAS handle PER stream: a shared handle's workspace must not be used from concurrent
// streams. Lazy init, process lifetime; any failure → sequential fallback (default stream/handle).
struct GemmStreams {
    static constexpr int N = 4;
    cudaStream_t str[N] = {};
    cublasHandle_t hb[N] = {};
    cudaEvent_t ev[N] = {};
    cudaEvent_t fork_ev = nullptr;
    bool ok = false, tried = false;
    bool ensure() {
        if (tried)
            return ok;
        tried = true;
        ok = true;
        for (int i = 0; i < N && ok; ++i)
            ok = cudaStreamCreateWithFlags(&str[i], cudaStreamNonBlocking) == cudaSuccess
                 && cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming) == cudaSuccess
                 && cublasCreate(&hb[i]) == CUBLAS_STATUS_SUCCESS
                 && cublasSetStream(hb[i], str[i]) == CUBLAS_STATUS_SUCCESS;
        ok = ok && cudaEventCreateWithFlags(&fork_ev, cudaEventDisableTiming) == cudaSuccess;
        if (!ok)
            cudaGetLastError();
        return ok;
    }
};
GemmStreams g_gs;

// The zeta reduction's own lane (mv_overlap): chunk k's reduction runs here while stream 0 and
// the GEMM streams process chunk k+1's stages on the other U/V half. All reductions stay on this
// ONE stream in chunk order, so every sigma element accumulates in the serial order (bit-identical).
struct ZetaStream {
    cudaStream_t z = nullptr;                       // the reduction lane
    cudaStream_t f = nullptr;                       // the rolling-forming lane (window ping-pong)
    cudaEvent_t stage_done[2] = {nullptr, nullptr}; // per buffer half: stages finished (stream 0)
    cudaEvent_t zeta_done[2] = {nullptr, nullptr};  // per buffer half: reduction finished (z)
    cudaEvent_t form_done[2] = {nullptr, nullptr};  // per window half: forming finished (f)
    bool ok = false, tried = false;
    bool ensure() {
        if (tried)
            return ok;
        tried = true;
        ok = cudaStreamCreateWithFlags(&z, cudaStreamNonBlocking) == cudaSuccess
             && cudaStreamCreateWithFlags(&f, cudaStreamNonBlocking) == cudaSuccess;
        for (int i = 0; i < 2 && ok; ++i)
            ok = cudaEventCreateWithFlags(&stage_done[i], cudaEventDisableTiming) == cudaSuccess
                 && cudaEventCreateWithFlags(&zeta_done[i], cudaEventDisableTiming) == cudaSuccess
                 && cudaEventCreateWithFlags(&form_done[i], cudaEventDisableTiming) == cudaSuccess;
        if (!ok)
            cudaGetLastError();
        return ok;
    }
};
ZetaStream g_zeta;

// Grow-only device-buffer pool. In the sweep exactly one GpuCompBs is alive at a time, so it can
// reuse a process-global set of buffers across bonds — killing the per-bond cudaMalloc/cudaFree
// churn (a dominant build cost). Each slot grows monotonically to the largest size requested;
// the GpuCompBs::Impl borrows the pointers and frees nothing. Process-lifetime peak == the
// largest bond. 29 slots (see the GpuCompBs ctor): 0-4 = d_op/psi/U/V/sig, 5-7 = the ζ-reduction
// gather descriptors (8-15 currently unused), 16-21 = GEMM pointer arrays, 22 = the rolling
// forming window, 23-28 = the per-chunk forming descriptor arrays (re-run inside every apply in
// rolling mode).
struct PoolSlot {
    void* p = nullptr;
    std::size_t cap = 0;
};
PoolSlot g_pool[29];
// Persistent PINNED staging pair for the d_op upload (process lifetime, like the pool): fill
// one buffer while the other's async H2D is in flight, instead of fill→sync-copy serialized
// through one pageable buffer. Falls back to the pageable path when cudaHostAlloc is unavailable.
struct PinnedPair {
    double* p[2] = {nullptr, nullptr};
    std::size_t cap = 0; // doubles per buffer
    cudaEvent_t ev[2] = {nullptr, nullptr};
    bool ensure(std::size_t doubles) {
        if (doubles <= cap)
            return p[0] != nullptr;
        for (int b = 0; b < 2; ++b) {
            if (p[b])
                cudaFreeHost(p[b]);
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
                if (b == 1) {
                    cudaFreeHost(p[0]);
                    p[0] = nullptr;
                }
                return false;
            }
        cap = doubles;
        return true;
    }
};
PinnedPair g_pin;
std::size_t g_pool_peak = 0; // peak Σ slot caps (the data buffers — isolates the chunking effect)
// The grow-only d_op slot (slot 0) RESERVE in bytes — the running max d_op size. Tracked separately
// from g_pool[0].cap so it SURVIVES gpu_bs_release_matvec_buffers() (which frees the buffers between the
// matvec and the grow to share VRAM): the U/V-budget reservation (make_gpu_comp_plan_bs) must still see
// the largest d_op even when the buffer is momentarily freed, else U/V is over-budgeted → OOM at high D.
std::size_t g_dop_reserve = 0;
std::size_t g_vram_peak = 0; // peak (total−free) device bytes via cudaMemGetInfo (incl. CUDA/cuBLAS
                             // context; the true VRAM, and WSL2-reliable unlike the nvidia-smi CLI)
void pool_track_peak() {
    std::size_t tot = 0;
    for (const PoolSlot& ps : g_pool)
        tot += ps.cap;
    if (tot > g_pool_peak)
        g_pool_peak = tot;
    std::size_t freeB = 0, totB = 0;
    if (cudaMemGetInfo(&freeB, &totB) == cudaSuccess && totB - freeB > g_vram_peak)
        g_vram_peak = totB - freeB;
}
void* pool_get(int slot, std::size_t bytes) { // GROW-ONLY: d_op (slot 0), Ψ/σ, descriptors
    PoolSlot& s = g_pool[slot];
    if (slot == 0 && bytes > g_dop_reserve)
        g_dop_reserve = bytes; // running max d_op (survives release)
    if (bytes > s.cap) {
        cudaFree(s.p); // cudaFree(nullptr) is a no-op
        check_cuda(cudaMalloc(&s.p, bytes), "pool cudaMalloc");
        s.cap = bytes;
        pool_track_peak();
    }
    return s.p;
}
// EXACT-FIT (grows AND shrinks): for the U/V stage buffers only. They must track the per-bond
// reserve-aware budget, NOT retain a peak — the budget reserves the (grow-only) d_op slot, so as d_op
// grows over the sweeps the U/V budget shrinks and these buffers must shrink with it to keep
// d_op + U + V ≤ VRAM (a retained U/V peak from an early low-d_op bond would overrun the card).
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
// the dominant per-bond VRAM consumer and grow ∝M²; at high bond dimension they exceed a single
// GPU's VRAM. Held
// as managed memory the driver keeps them resident while they fit (no migration → as fast as a plain
// device buffer) and only pages them in/out when over-subscribed (graceful degradation, not an OOM).
// The operators are READ-ONLY during the matvec and re-used across the bond's ~40 Davidson applies, so
// ReadMostly + a device preferred-location keep them device-side without write-back. A dedicated grow-
// only buffer (the g_pool slots are all in use); cudaFree handles managed memory too.
// Managed-memory hints on the current device. From CUDA 13 on the hint APIs take a cudaMemLocation
// (and the prefetch a flags word) instead of a device ordinal.
void advise_on_device(const void* p, std::size_t n, cudaMemoryAdvise advice, int dev) {
#if CUDART_VERSION >= 13000
    cudaMemLocation loc{};
    loc.type = cudaMemLocationTypeDevice;
    loc.id = dev;
    cudaMemAdvise(p, n, advice, loc);
#else
    cudaMemAdvise(p, n, advice, dev);
#endif
}
void prefetch_to_device(const void* p, std::size_t n, int dev) {
#if CUDART_VERSION >= 13000
    cudaMemLocation loc{};
    loc.type = cudaMemLocationTypeDevice;
    loc.id = dev;
    cudaMemPrefetchAsync(p, n, loc, 0, 0);
#else
    cudaMemPrefetchAsync(p, n, dev);
#endif
}

void* g_managed_op = nullptr;
std::size_t g_managed_op_cap = 0;
void* pool_get_managed_op(std::size_t bytes) {
    if (bytes > g_managed_op_cap) {
        cudaFree(g_managed_op);
        check_cuda(cudaMallocManaged(&g_managed_op, bytes), "cudaMallocManaged d_op");
        g_managed_op_cap = bytes;
        int dev = 0;
        cudaGetDevice(&dev);
        advise_on_device(g_managed_op, bytes, cudaMemAdviseSetReadMostly, dev);
        advise_on_device(g_managed_op, bytes, cudaMemAdviseSetPreferredLocation, dev);
        cudaGetLastError(); // advise hints are optional (unsupported on e.g. WSL2) — clear, don't fail
    }
    return g_managed_op;
}
void managed_op_release() { // drop the managed buffer when a bond reverts to plain d_op (no double-hold)
    if (g_managed_op) {
        cudaFree(g_managed_op);
        g_managed_op = nullptr;
        g_managed_op_cap = 0;
    }
}
void pool_release(int slot) { // drop a plain pool slot when a bond switches to managed d_op
    PoolSlot& s = g_pool[slot];
    if (s.p) {
        cudaFree(s.p);
        s.p = nullptr;
        s.cap = 0;
    }
}

// Clean free VRAM (≈ total − CUDA/cuBLAS context), captured ONCE the first time it is queried — which
// is the first plan build / first bond ctor, before any pool allocation. Because the device-buffer
// pool is grow-only and REUSED across bonds, the peak per-bond footprint (d_op + U/V + Ψ/σ + descriptor
// arrays) is what must fit here. 0 without a device. FREE (not TOTAL) is the MPI/MPS-safe baseline.
// The ONCE-CACHED baseline free VRAM. Deliberately not live: a live figure (free + the matvec's
// own pool holds) collapses the U/V and window budgets once the pool holds most of the card — the reserves are
// worst-case overestimates that the downstream mechanisms absorb (the Davidson clamps its
// subspace, the U/V pool shrink-fits, managed is the last resort), so subtracting the live
// regions on top double-punishes and drove the rolling window to ~1000 chunks per apply. The one
// true overcommit hole — the Davidson subspace abort — is healed AT that check instead (it
// releases the cre/des region and re-measures before giving up).
std::size_t clean_free_bytes() {
    static bool done = false;
    static std::size_t free_cached = 0;
    if (!done) {
        done = true;
        cudaFree(nullptr); // force primary-context init so cudaMemGetInfo accounts for it
        std::size_t freeB = 0, totB = 0;
        if (cudaMemGetInfo(&freeB, &totB) == cudaSuccess)
            free_cached = freeB;
    }
    return free_cached;
}

} // namespace

// Peak device memory observed this process (see globals above). Exposed for the [BSGPU] profiler.
std::size_t gpu_bs_pool_peak_bytes() {
    return g_pool_peak;
}
std::size_t gpu_bs_vram_peak_bytes() {
    return g_vram_peak;
}
std::size_t gpu_bs_op_peak_bytes() {
    return g_dop_reserve;
} // running max d_op (resident operator pool)

// Clean free VRAM baseline (exposed for the [BSMEM] diagnostic in the ctor / dmrg_qops profiler).
std::size_t gpu_bs_clean_free_bytes() {
    return clean_free_bytes();
}
std::size_t gpu_bs_pool_bytes() {
    std::size_t pool = 0;
    for (const PoolSlot& sl : g_pool)
        pool += sl.cap;
    return pool;
}
namespace {
bool g_cd_release_armed = false;
bool g_cd_referenced = false; // the live executor reads operands in place from the cre/des region
} // namespace
bool gpu_bs_cd_region_referenced() {
    return g_cd_referenced;
}
void gpu_bs_cd_release_arm() {
    g_cd_release_armed = true;
}
bool gpu_bs_cd_release_armed() {
    return g_cd_release_armed;
}
bool gpu_bs_cd_release_take() {
    const bool a = g_cd_release_armed;
    g_cd_release_armed = false;
    return a;
}
// Current d_op pool-slot capacity in doubles (grow-only running max of op_tot). make_gpu_comp_plan_bs
// reserves this — not just the current bond's d_op — so the U/V budget leaves room for the LARGEST
// d_op the grow-only slot will hold (d_op grows over the sweeps as the basis converges). 0 = slot empty.
std::size_t gpu_bs_dop_slot_doubles() {
    return g_dop_reserve / sizeof(double);
}

// Free the matvec device-buffer pool (g_pool slots + the managed d_op) but KEEP the d_op reserve
// (g_dop_reserve) for the U/V budget. Called at the start of the GPU grow: the matvec is done for this
// bond and the grow's resident-executor pool needs the VRAM — so the two phases SHARE device memory
// (peak VRAM ≈ max(matvec, grow) ≈ operators+U/V, not their sum). Each pool slot re-allocs lazily on the
// next bond's matvec (pool_get reallocs when bytes>cap, and cap is now 0). Safe: exactly one GpuCompBs
// is alive per bond and it is NOT applied during the grow (its borrowed pointers are rebuilt next bond).
void gpu_bs_release_matvec_buffers() {
    for (PoolSlot& s : g_pool) {
        if (s.p)
            cudaFree(s.p);
        s.p = nullptr;
        s.cap = 0;
    }
    managed_op_release(); // frees g_managed_op + zeros g_managed_op_cap
}

// Adaptive U/V chunk budget (doubles per buffer): RESERVE d_op + Ψ/σ (+12.5% safety) out of the clean
// free VRAM and split only the remainder between the two reused stage buffers. So the chunks shrink as
// d_op grows (∝M²), keeping the whole per-bond footprint (d_op + U/V + Ψ/σ + descriptors) inside VRAM
// as PLAIN device memory. Returns 0 (→ caller keeps the fixed 16M floor) when there is no device or
// d_op + Ψ/σ already (nearly) fills the card — the ctor then decides plain-vs-managed on the exact
// op_tot. The clean free is the right baseline because the device-buffer pool is grow-only and reused
// across bonds, so the peak per-bond footprint is what must fit. DMRG_COMP_GPU_CHUNK overrides this.
namespace {
std::size_t g_external_resident = 0;
std::size_t g_formed_peak = 0;
} // namespace
void gpu_bs_set_external_resident_bytes(std::size_t bytes) {
    g_external_resident = bytes;
}
std::size_t gpu_bs_external_resident_bytes() {
    return g_external_resident;
}
std::size_t gpu_bs_formed_peak_bytes() {
    return g_formed_peak;
}

std::size_t gpu_adaptive_uv_budget_doubles(std::size_t reserve_doubles) {
    const std::size_t freeB = clean_free_bytes();
    if (freeB == 0)
        return 0; // no device → caller keeps the fixed floor, plain
    // Headroom on top of the caller's reserve: library workspaces, descriptor buffers and
    // allocator fragmentation. The caller's reserve names the resident buffers explicitly (d_op
    // slot, Davidson subspace, Ψ/σ, the out-of-pool ledger), so this is a fragmentation cushion,
    // not a stand-in for unknown consumers — a fraction of the card with a floor for small cards.
    const std::size_t cushion = std::max<std::size_t>(freeB / 16, std::size_t{2} << 30);
    const std::size_t reserve_b = reserve_doubles * sizeof(double) + cushion;
    if (reserve_b >= freeB)
        return 0; // d_op + Ψ/σ ~ fills the card → floor U/V; ctor picks plain/managed
    return (freeB - reserve_b) / 2 / sizeof(double);
}

// Matvec kernel split (see cuda_comp.hpp): what the apply's "kern" bucket is made of, plus how
// often each kernel class launches -- the chunk count per apply is the lever the VRAM budget
// pulls, and this split says which class actually pays for it.
namespace {
double g_mv_kern[4] = {0, 0, 0, 0};
long g_mv_cnt[4] = {0, 0, 0, 0};
} // namespace
void gpu_mv_kern_split(double out[4], long cnt[4]) {
    for (int i = 0; i < 4; ++i) {
        out[i] = g_mv_kern[i];
        cnt[i] = g_mv_cnt[i];
    }
}

struct GpuCompBs::Impl {
    int total_psi = 0, total_U = 0, total_V = 0, total_sig = 0;
    bool uv_pp = false;  // U/V ping-pong halves (mv_overlap): chunk parity picks the buffer set
    bool win_pp = false; // rolling mode: the forming window ping-pongs too (its own lane)
    long win_half = 0;   // doubles between the two window halves (== the plan's window size)
    // Pinned-host copy of the rolling window (config form_cache_bytes). The formed comp-op set is
    // a function of the BOND only — it does not depend on Ψ — so re-forming it inside every apply
    // is repeated work. The first apply keeps each chunk's window in host memory and the later
    // ones copy it back over the link, which is the same trade as holding the set resident except
    // that the memory is host memory. Chunks that did not fit the budget keep re-forming.
    double* h_cache = nullptr;
    std::size_t cache_cap = 0;
    std::vector<long> cache_off; // per chunk: offset into h_cache, or -1 (not cached)
    bool cache_filled = false;

    double* d_op = nullptr;
    double* d_psi = nullptr;
    double* d_U = nullptr;
    double* d_V = nullptr;
    double* d_sig = nullptr;
    // ζ-reduction in GATHER form: per-entry (v_off, ζ) permuted into group order (v_off < 0 =
    // U-backed, ~offset); per group (= one σ block per chunk) the packed
    // [σ-offset | len | entry-lo | entry-hi] descriptors.
    int* d_red_voff = nullptr;
    double* d_red_zeta = nullptr;
    int* d_rg_soff = nullptr;
    int* d_rg_len = nullptr;
    int* d_rg_cpre = nullptr;              // per-group chunk prefix (the reduction kernel's work map)
    std::vector<GpuCompBsPlan::G2> dbg_g2; // CD_REG audit: V-NaN back-mapping
    std::vector<char> dbg_ctx;             // CD_REG audit: per-op ctx-resolved flag
    std::vector<const double*> dbg_ptr;    // CD_REG audit: per-op host pointer
    std::vector<signed char> dbg_fam;      // CD_REG audit: per-op family tag
    std::vector<signed char> dbg_formed;   // CD_REG audit: per-op formed classification
    std::vector<int> h_rg_cpre;            // host copy — the launch needs the chunk count of its range
    // nan_check audit: every operand's device address and size, its class and family, the stage
    // descriptors (to name the GEMM behind a non-finite U/V value) and the chunk entry ranges.
    std::vector<const double*> aud_dev;
    std::vector<long> aud_len;
    std::vector<char>
        aud_cls; // 'u' uploaded · 'f' formed · 'd' cre/des region copy · 'a' A/B region · 'c' other context
    std::vector<signed char> aud_fam;
    std::vector<GpuCompBsPlan::G1> aud_g1;
    std::vector<GpuCompBsPlan::Chunk> aud_chunks;
    int aud_bond_applies = 0;
    int* d_rg_elo = nullptr;
    int* d_rg_ehi = nullptr;

    const double **d_A1 = nullptr, **d_B1 = nullptr;
    double** d_C1 = nullptr;
    const double **d_A2 = nullptr, **d_B2 = nullptr;
    double** d_C2 = nullptr;
    std::vector<Group> g1, g2;

    // Forming descriptors: contribution arrays (src/w/tr) + output-grouped arrays for
    // form_grouped_kernel. RESIDENT mode: one launch in the ctor over all groups (dst = d_op
    // slots). ROLLING mode: per-chunk slices (fg_lo/fg_hi) launched inside every apply
    // (dst = window offsets).
    double* d_win = nullptr;
    const double** d_cf_src = nullptr;
    double* d_cf_w = nullptr;
    int* d_cf_tr = nullptr;
    double** d_fg_dst = nullptr;
    std::vector<int> chunks_fg; // rolling: per-chunk [lo,hi) group-range pairs (host side)
    int* d_fg_elems = nullptr;  // segments of ONE packed pool slot: [elems|rows|cols|clo|chi]
    int* d_fg_rows = nullptr;
    int fg_max_rows = 1; // tallest forming group — sizes the kernel's row parallelism
    int* d_fg_cols = nullptr;
    int* d_fg_clo = nullptr;
    int* d_fg_chi = nullptr;
    bool form_resident = true;
    // Streamed cre/des region (qops_cd_stream_run): what the ctor left to the slices. Term operands
    // land in their d_op slots by device copy, forming contributions accumulate into the formed
    // slots, and the stacked formings run their region columns per slice.
    struct StreamCopy {
        std::size_t off, n, dst; // cre-prefix [off, off+n) → d_op + dst
    };
    std::vector<StreamCopy> s_copy;
    struct StreamForm {
        double* dst;
        int rows, cols, tr;
        std::size_t off; // the source's cre-prefix offset
        double w;
    };
    std::vector<StreamForm> s_form; // in plan order: contiguous per output
    struct StreamStack {
        int rows, cols;
        std::vector<double*> out;
        std::vector<std::size_t> off; // per region column: its cre-prefix offset
        std::vector<char> tr;
        std::vector<double> W; // out × region columns, row-major
    };
    std::vector<StreamStack> s_stack;

    // Per-chunk execution ranges (term chunking → reused U/V buffers). rg indexes the ζ-reduction
    // GROUP arrays; g1g/g2g index the Group vectors. apply() zeroes U/V then runs each chunk's
    // g1 → U, g2 → V, red → σ.
    // fg_lo/fg_hi slice the forming GROUP arrays (rolling mode); win_doubles = window prefix to zero.
    struct CExec {
        int rg_lo, rg_hi, g1g_lo, g1g_hi, g2g_lo, g2g_hi;
        int u_used = 0, v_used = 0; // U/V prefix this chunk actually writes (memset extent)
        int fg_lo = 0, fg_hi = 0;
        long win_doubles = 0;
    };
    std::vector<CExec> chunks;

    double plan_flops = 0.0;                       // Σ 2·m·n·k over the plan's real GEMMs (per apply; TFLOPS counter)
    double fam_flops[8] = {};                      // plan_flops by operand family (profiling >= 3)
    std::vector<std::pair<int, double>> key_flops; // plan_flops by term key (DMRG_QOPS_COST_DUMP)

    // Buffers are borrowed from g_pool (reused across bonds). The pinned window cache is this
    // executor's own.
    ~Impl() {
        if (h_cache)
            cudaFreeHost(h_cache);
        g_cd_referenced = false;
    }
};

GpuCompBs::GpuCompBs(const GpuCompBsPlan& plan, const GpuBondCtx* op_ctx) : impl_(new Impl) {
    if (!cuda_available())
        throw std::runtime_error("GpuCompBs: no CUDA device");
    const bool prof = bsprof_on();
    const double t_ctor0 = prof ? bsprof_now() : 0.0;
    Impl& im = *impl_;
    im.total_psi = plan.total_psi;
    im.total_U = plan.total_U;
    im.total_V = plan.total_V;
    im.total_sig = plan.total_sig;
    // The plan's FP64 GEMM work per apply (every g1/g2 entry is a real GEMM — identity factors
    // never materialize as entries).
    for (const auto& g : plan.g1)
        im.plan_flops += 2.0 * g.rows * g.cols * g.k;
    for (const auto& g : plan.g2)
        im.plan_flops += 2.0 * g.rows * g.cols * g.k;
    im.key_flops = plan.key_flops;
    if (!plan.op_tag.empty()) { // the same work by the family of each GEMM's stored operand
        const auto fam = [&](int op) {
            const int f = op >= 0 && static_cast<std::size_t>(op) < plan.op_tag.size() ? plan.op_tag[op][1] : -1;
            return f < 0 || f > 6 ? 7 : f;
        };
        for (const auto& g : plan.g1)
            im.fam_flops[fam(g.b_op)] += 2.0 * g.rows * g.cols * g.k;
        for (const auto& g : plan.g2)
            im.fam_flops[fam(g.a_op)] += 2.0 * g.rows * g.cols * g.k;
    }

    auto up_i = [](int* d, const std::vector<int>& v) {
        if (!v.empty())
            check_cuda(cudaMemcpy(d, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D int");
    };
    auto up_d = [](double* d, const std::vector<double>& v) {
        if (!v.empty())
            check_cuda(cudaMemcpy(d, v.data(), v.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D double");
    };
    auto pd = [](int slot, std::size_t n) { return static_cast<double*>(pool_get(slot, n * sizeof(double))); };
    auto pii = [](int slot, std::size_t n) { return static_cast<int*>(pool_get(slot, n * sizeof(int))); };

    // Operator blocks: upload via a BOUNDED host staging buffer (one memcpy per filled span), not a
    // full op_tot host duplicate. A single big memcpy needs a host copy as large as d_op (op_tot
    // doubles ≈ GBs at large M — a dominant per-bond HOST RSS spike); one memcpy per block avoids
    // the copy but is ~1e5 tiny H2D calls. Chunked staging keeps both wins: O(STAGE) host
    // transient and only ~op_tot/STAGE memcpys. Blocks are concatenated in op_data order, so a run
    // of consecutive blocks maps to the contiguous device span [opoff[span_blk], opoff[span_blk]+filled).
    // 64-bit offsets into d_op: op_tot is the total operator doubles, which exceeds INT_MAX
    // (2^31 doubles ≈ 17 GB) at large bond dimension. opoff[i]/op_tot must
    // be size_t so the d_op pointer arithmetic below (im.d_op + opoff[...]) stays correct. Individual
    // op_size[i] (one sector block) is small and stays int.
    // A block whose host ptr is in op_ctx is REFERENCED at its resident device address (no d_op
    // space, no upload); the rest are concatenated into d_op. op_ctxptr[i] = the ctx device ptr
    // or null; opoff[i] is the d_op offset of the non-ctx blocks only.
    // A block is: FORMED in d_op (op_formed[i]; gets d_op space, filled by the forming pass,
    // not uploaded), or REFERENCED from op_ctx (no d_op space), or UPLOADED (default). Forming inputs are
    // ordinary uploaded blocks. Formed blocks are never ctx-referenced (they live in this bond's d_op).
    auto is_formed = [&](std::size_t i) { return i < plan.op_formed.size() && plan.op_formed[i]; };
    std::vector<std::size_t> opoff(plan.op_data.size(), 0);
    std::vector<const double*> op_ctxptr(plan.op_data.size(), nullptr);
    // op_tr_[i]: the resolved slot stores block i TRANSPOSED — a des key riding on its cre slot in
    // the hydrated cre/des region (GpuBondCtx::register_resident). Every consumer of a stored
    // operand below carries its own transpose flag, so the storage orientation is XORed into it and
    // the operand's leading dimension becomes the other of its two dims (the invariant
    // ld == (trans ? k : cols) for stage 1, ld == (trans ? rows : k) for stage 2 makes that
    // derivable from the entry itself).
    std::vector<char> op_tr_(plan.op_data.size(), 0);
    // cre/des-region hits are COPIED into d_op (D2D after the host uploads) instead of referenced:
    // the region may be handed to this bond's Davidson (DMRG_QOPS_CD_RELEASE) once the plan holds
    // no live pointer into it. The rank's stored cre/des slice is small (its 1-index term share);
    // at np=1 the region is never released, so the reference stays the cheaper choice there.
    std::vector<char> cd_copy_(plan.op_data.size(), 0);
    std::vector<std::pair<std::size_t, const double*>> cd_copies;
    // The region is handed to the Davidson (see config.hpp cd_release) when forced, when the plan
    // armed it, or when it is a large slice of the card — decided HERE, before resolution: only a
    // region that goes away needs its operands copied; a kept region is referenced like any
    // resident set. Rank-uniform: the policy is config, the region's size the rank-uniform union
    // layout and the arming a rank-uniform plan decision.
    const std::size_t cd_rb = qops_mpi().size > 1 && qops_cfg().cd_release != 0 ? qops_cd_region_bytes() : 0;
    const bool cd_forced = qops_cfg().cd_release == 1;
    const bool cd_armed = gpu_bs_cd_release_armed();
    const bool cd_by_size = cd_rb * 8 >= gpu_total_vram_bytes();
    const bool cd_release = cd_rb && (cd_forced || cd_armed || cd_by_size);
    // A des key resolves to its cre slot (transposed): both share ONE d_op copy.
    std::unordered_map<const double*, std::size_t> cd_slot;
    // The operands a σ-GEMM reads in every apply. The others are forming sources: with the formed
    // set resident they are read once, by this constructor's forming, before any region goes —
    // so a region that is released only needs copies of its TERM operands.
    std::vector<char> term_op(plan.op_data.size(), 0);
    for (const GpuCompBsPlan::G1& e : plan.g1)
        term_op[static_cast<std::size_t>(e.b_op)] = 1;
    for (const GpuCompBsPlan::G2& e : plan.g2)
        term_op[static_cast<std::size_t>(e.a_op)] = 1;
    auto read_after_forming = [&](std::size_t i) { return term_op[i] != 0 || !plan.form_resident; };
    const bool streaming = qops_cd_stream_active();
    std::vector<std::size_t> s_src(plan.op_data.size(), static_cast<std::size_t>(-1)); // streamed: prefix offset
    std::unordered_map<std::size_t, std::size_t> s_slot; // streamed term operand: prefix offset → d_op slot
    auto streamed = [&](int op) { return s_src[static_cast<std::size_t>(op)] != static_cast<std::size_t>(-1); };
    std::size_t op_tot = 0;
    // [vram-ledger] route of each operand: 0 uploaded, 1 formed, 2 cre/des region, 3 the bond's
    // context chain, 4 the A/B region
    std::vector<signed char> route(plan.op_data.size(), 0);
    for (std::size_t i = 0; i < plan.op_data.size(); ++i) {
        if (is_formed(i)) {
            route[i] = 1;
            if (!plan.form_resident && plan.op_formed[i] != 2)
                continue;      // rolling-window block: lives in the reused window, NOT d_op
            opoff[i] = op_tot; // ctor-formed: a d_op slot, filled by the ctor forming pass below
            op_tot += static_cast<std::size_t>(plan.op_size[i]);
            continue;
        }
        bool tr = false;
        // A key of the streamed region: a term operand gets a d_op slot that its slice fills, a
        // forming source is read slice by slice. A rolling forming would read it every apply.
        if (streaming) {
            std::size_t so = 0, sn = 0;
            bool str = false;
            if (qops_cd_stream_slot(plan.op_data[i], &so, &sn, &str)) {
                route[i] = 2;
                if (!plan.form_resident)
                    throw std::runtime_error("GpuCompBs: the streamed cre/des region needs a resident forming");
                if (str)
                    op_tr_[i] = 1;
                s_src[i] = so;
                if (term_op[i]) {
                    cd_copy_[i] = 1;
                    const auto [slot, fresh] = s_slot.try_emplace(so, op_tot);
                    opoff[i] = slot->second;
                    if (fresh) {
                        im.s_copy.push_back({so, sn, op_tot});
                        op_tot += static_cast<std::size_t>(plan.op_size[i]);
                    }
                }
                continue;
            }
        }
        // The region lookup runs FIRST: a chained ctx falls through to the same region, and a hit
        // must take the copy route above all reference routes.
        const double* c = qops_cd_lookup(plan.op_data[i], &tr);
        if (c)
            route[i] = 2;
        if (c && cd_release && read_after_forming(i)) {
            if (tr)
                op_tr_[i] = 1; // the D2D copy preserves the slot's (transposed) layout
            cd_copy_[i] = 1;
            const auto [slot, fresh] = cd_slot.try_emplace(c, op_tot);
            opoff[i] = slot->second;
            if (fresh) {
                cd_copies.emplace_back(i, c);
                op_tot += static_cast<std::size_t>(plan.op_size[i]);
            }
            continue;
        }
        if (!c && op_ctx) {
            c = op_ctx->device(plan.op_data[i], &tr);
            if (c)
                route[i] = 3;
        }
        if (!c) {
            c = qops_ab_lookup(plan.op_data[i], &tr); // frozen-side A/B device region
            if (c)
                route[i] = 4;
        }
        if (tr)
            op_tr_[i] = 1; // the slot stores this block TRANSPOSED (a des key on its cre slot)
        if (c) {
            op_ctxptr[i] = c;
            continue;
        }
        if (std::getenv("CD_REG")) {
            auto hit = plan.op_hostsz.find(plan.op_data[i]);
            if (hit != plan.op_hostsz.end())
                std::fprintf(stderr,
                             "[cd-dev] rank %d UNRESOLVED STUB UPLOAD: op %zu size %d host %d\n",
                             qops_mpi().rank,
                             i,
                             plan.op_size[i],
                             hit->second);
        }
        opoff[i] = op_tot;
        op_tot += static_cast<std::size_t>(plan.op_size[i]);
    }
    if (!plan.op_tag.empty() && qops_mpi().rank == 0) {
        // [vram-ledger]: every operand's bytes by route × origin × family × key ownership (a cre and
        // its des key both count, though a released region's copy serves them from one d_op slot).
        static const char* rname[5] = {"upload", "formed", "cd-region", "bond-ctx", "ab-region"};
        static const char* oname[5] = {"L", "R", "Ls", "Re", "?"};
        static const char* fname[8] = {"a", "A", "B", "S", "P", "Q", "H", "?"};
        static const char* wname[3] = {"-", "f", "o"};
        std::map<std::array<int, 4>, double> acc; // (route, origin, fam, owned) → bytes
        double tot[5] = {0, 0, 0, 0, 0};
        for (std::size_t i = 0; i < plan.op_data.size(); ++i) {
            const auto& t = plan.op_tag[i];
            const double b = static_cast<double>(plan.op_size[i]) * sizeof(double);
            const int r = route[i];
            acc[{r, t[0] < 0 ? 4 : t[0], t[1] < 0 ? 7 : t[1], t[2] + 1}] += b;
            tot[r] += b;
        }
        for (int r = 0; r < 5; ++r) {
            if (tot[r] == 0.0)
                continue;
            std::vector<std::pair<double, std::string>> parts;
            for (const auto& [k, b] : acc)
                if (k[0] == r && b >= 0.005 * tot[r])
                    parts.emplace_back(b, std::string(oname[k[1]]) + "." + fname[k[2]] + "." + wname[k[3]]);
            std::sort(parts.begin(), parts.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
            std::string line;
            for (const auto& [b, n] : parts) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%s%s %.2f", line.empty() ? "" : " · ", n.c_str(), b / 1e9);
                line += buf;
            }
            std::fprintf(stderr, "    [vram-ledger] %-9s %6.2f GB = %s\n", rname[r], tot[r] / 1e9, line.c_str());
        }
    }
    { // the formed operator set of this bond, wherever it lives (d_op resident or the window)
        std::size_t formed_b = 0;
        for (std::size_t i = 0; i < plan.op_data.size(); ++i)
            if (is_formed(i))
                formed_b += static_cast<std::size_t>(plan.op_size[i]) * sizeof(double);
        if (formed_b > g_formed_peak)
            g_formed_peak = formed_b;
    }
    if (qops_cfg().debug) {
        std::size_t nctx = 0;
        for (const double* p2 : op_ctxptr)
            nctx += p2 != nullptr;
        std::fprintf(stderr,
                     "[cd-dev] rank %d matvec ctor: %zu/%zu ops ctx-resolved (op_ctx=%d)\n",
                     qops_mpi().rank,
                     nctx,
                     op_ctxptr.size(),
                     op_ctx != nullptr);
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
    const std::size_t floor_uv = 2u * (16u << 20) * sizeof(double); // 2 × 16M-double floor buffers
    const std::size_t fixed =
        op_bytes + win_bytes + (static_cast<std::size_t>(im.total_psi) + im.total_sig) * sizeof(double) + floor_uv;
    bool managed_op = clean_free && (fixed + clean_free / 16 > clean_free); // can't fit even plain
    if (qops_cfg().gpu_managed >= 0)
        managed_op = qops_cfg().gpu_managed != 0;
    if (prof_level() >= 2) {        // per-bond VRAM line (profiling>=2)
        std::size_t form_res_b = 0; // ctor-formed (promoted) share of op_bytes in rolling mode
        if (!plan.form_resident)
            for (std::size_t i = 0; i < plan.op_formed.size(); ++i)
                if (plan.op_formed[i] == 2)
                    form_res_b += static_cast<std::size_t>(plan.op_size[i]) * sizeof(double);
        std::size_t cf = 0, ct = 0;
        cudaMemGetInfo(&cf, &ct); // current free (reveals pool occupancy vs the clean baseline)
        cudaGetLastError();
        const double fmb = sizeof(double) / 1048576.0; // doubles → MB
        // The family split covers the PLAN's operator set, so it sums to more than d_op by
        // exactly the blocks the ctor resolved in a resident context (formed P/Q outputs, the A/B
        // stash, the cre/des and A/B regions) — those occupy no d_op space. ctx-ref names that gap.
        std::size_t ctx_ref = 0;
        for (std::size_t i = 0; i < op_ctxptr.size(); ++i)
            if (op_ctxptr[i])
                ctx_ref += static_cast<std::size_t>(plan.op_size[i]);
        std::fprintf(stderr,
                     "  [vram] op %.0fMB[a%.0f A%.0f B%.0f S%.0f P%.0f Q%.0f H%.0f] · ctx-ref %.0fMB · win %.0fMB · "
                     "formRes %.0fMB · U/V %.0fMB · psi/sig %.0fMB · pool-peak %.0fMB · free %.0f→%.0f/%.0fMB [%s]\n",
                     op_bytes / 1048576.0,
                     plan.op_fam[0] * fmb,
                     plan.op_fam[1] * fmb,
                     plan.op_fam[2] * fmb,
                     plan.op_fam[3] * fmb,
                     plan.op_fam[4] * fmb,
                     plan.op_fam[5] * fmb,
                     plan.op_fam[6] * fmb,
                     ctx_ref * fmb,
                     win_bytes / 1048576.0,
                     form_res_b / 1048576.0,
                     (static_cast<std::size_t>(im.total_U) + im.total_V) * sizeof(double) / 1048576.0,
                     (static_cast<std::size_t>(im.total_psi) + im.total_sig) * sizeof(double) / 1048576.0,
                     g_pool_peak / 1048576.0,
                     clean_free / 1048576.0,
                     cf / 1048576.0,
                     ct / 1048576.0,
                     managed_op ? "MANAGED" : "plain");
    }
    if (managed_op) {
        pool_release(0); // release the stale plain d_op slot so the separate managed buffer has room
        im.d_op = static_cast<double*>(pool_get_managed_op(op_bytes));
    }
    else {
        managed_op_release(); // release any stale managed buffer from a prior bond
        im.d_op = static_cast<double*>(pool_get(0, op_bytes));
    }
    if (op_tot) {
        std::size_t cap = 4u << 20; // 4M doubles = 32 MB host staging cap
        for (int sz : plan.op_size)
            cap = std::max(cap, static_cast<std::size_t>(sz)); // a block must fit
        // Pinned double-buffer (overlap host gather with the async H2D); pageable fallback.
        const bool pinned = g_pin.ensure(cap);
        std::vector<double> pageable;
        if (!pinned)
            pageable.resize(cap);
        int cur = 0; // active pinned buffer
        double* stage = pinned ? g_pin.p[0] : pageable.data();
        std::size_t filled = 0;
        int span_blk = 0; // first block index of the span currently in `stage`
        auto flush = [&] {
            if (!filled)
                return;
            if (pinned) {
                check_cuda(
                    cudaMemcpyAsync(im.d_op + opoff[span_blk], stage, filled * sizeof(double), cudaMemcpyHostToDevice),
                    "H2D op (async)");
                check_cuda(cudaEventRecord(g_pin.ev[cur]), "H2D op event");
                cur ^= 1; // switch buffers; wait until ITS previous copy drained before refilling
                check_cuda(cudaEventSynchronize(g_pin.ev[cur]), "H2D op drain");
                stage = g_pin.p[cur];
            }
            else {
                check_cuda(
                    cudaMemcpy(im.d_op + opoff[span_blk], stage, filled * sizeof(double), cudaMemcpyHostToDevice),
                    "H2D op");
            }
            filled = 0;
        };
        for (std::size_t i = 0; i < plan.op_data.size(); ++i) {
            if (op_ctxptr[i] || is_formed(i) || cd_copy_[i] || s_src[i] != static_cast<std::size_t>(-1)) {
                flush();
                continue;
            } // ctx-ref, formed, D2D-copied below or read from the streamed region
            const std::size_t sz = plan.op_size[i];
            if (qops_cfg().poison_foreign || std::getenv("CD_REG")) { // audit: NaN uploads
                bool bad = false;
                for (std::size_t e = 0; e < sz && !bad; ++e)
                    bad = std::isnan(plan.op_data[i][e]);
                if (bad)
                    std::fprintf(stderr,
                                 "[poison] rank %d matvec op upload %zu (size %zu) is NaN\n",
                                 qops_mpi().rank,
                                 i,
                                 sz);
            }
            if (filled && filled + sz > cap)
                flush(); // span full → flush, start a new one
            if (filled == 0)
                span_blk = static_cast<int>(i);
            std::copy(plan.op_data[i], plan.op_data[i] + sz, stage + filled);
            filled += sz;
        }
        flush();
        if (pinned)
            check_cuda(cudaDeviceSynchronize(), "H2D op final drain");
        // Managed only: stage the operators device-side up front (avoids a page-fault storm on the
        // first apply's GEMMs). A migration HINT — if op_tot exceeds free VRAM the driver brings what
        // fits and pages the rest on demand, so a failure here is non-fatal; clear it and demand-page.
        if (managed_op) {
            int dev = 0;
            cudaGetDevice(&dev);
            prefetch_to_device(im.d_op, op_bytes, dev);
            cudaGetLastError();
        }
    }

    // cre/des-region operands land in their d_op slots by device copy (see the resolution loop);
    // afterwards only forming sources point into the region, until the forming below is done.
    for (const auto& cc : cd_copies)
        check_cuda(cudaMemcpy(im.d_op + opoff[cc.first],
                              cc.second,
                              static_cast<std::size_t>(plan.op_size[cc.first]) * sizeof(double),
                              cudaMemcpyDeviceToDevice),
                   "cd operand D2D");
    // The copies run on the legacy stream; the plan's GEMM and reduction streams are non-blocking
    // and take no implicit order from it. Without this drain an apply can read a d_op slot before
    // its copy has landed — the host upload above ends in the same drain for the same reason.
    if (!cd_copies.empty())
        check_cuda(cudaDeviceSynchronize(), "cd operand D2D landed");
    // Device pointer of each operator block: the resident ctx address or its d_op slot.
    // The GEMM pointer arrays below index this instead of (im.d_op + opoff[...]) so ctx and d_op blocks mix.
    std::vector<const double*> op_dev(plan.op_data.size());
    for (std::size_t i = 0; i < plan.op_data.size(); ++i)
        op_dev[i] = op_ctxptr[i] ? op_ctxptr[i] : (im.d_op + opoff[i]);
    if (qops_cfg().nan_check) {
        im.aud_dev = op_dev;
        im.aud_len.assign(plan.op_size.begin(), plan.op_size.end());
        im.aud_cls.assign(plan.op_data.size(), 'u');
        im.aud_fam.assign(plan.op_data.size(), -1);
        for (std::size_t i = 0; i < plan.op_data.size(); ++i) {
            if (is_formed(i))
                im.aud_cls[i] = 'f';
            else if (cd_copy_[i])
                im.aud_cls[i] = 'd'; // copied out of the cre/des region into d_op
            else if (op_ctxptr[i])
                im.aud_cls[i] = qops_ab_lookup(plan.op_data[i]) ? 'a' : 'c';
            const auto it = plan.op_fam_dbg.find(plan.op_data[i]);
            if (it != plan.op_fam_dbg.end())
                im.aud_fam[i] = it->second;
        }
        im.aud_g1 = plan.g1;
        im.dbg_g2 = plan.g2;
        im.aud_chunks = plan.chunks;
    }
    if (std::getenv("CD_REG")) {
        im.dbg_g2 = plan.g2;
        im.dbg_ctx.assign(op_ctxptr.size(), 0);
        for (std::size_t i = 0; i < op_ctxptr.size(); ++i)
            im.dbg_ctx[i] = op_ctxptr[i] != nullptr;
        im.dbg_ptr = plan.op_data;
        im.dbg_formed.assign(plan.op_data.size(), 0);
        for (std::size_t i = 0; i < plan.op_formed.size() && i < im.dbg_formed.size(); ++i)
            im.dbg_formed[i] = plan.op_formed[i];
        im.dbg_fam.assign(plan.op_data.size(), -1);
        for (std::size_t i = 0; i < plan.op_data.size(); ++i) {
            auto it = plan.op_fam_dbg.find(plan.op_data[i]);
            if (it != plan.op_fam_dbg.end())
                im.dbg_fam[i] = it->second;
        }
    }

    // Device forming — two modes (plan.form_resident, decided in the plan build):
    //   RESIDENT: formed blocks own d_op slots; ONE zero_kernel + ONE grouped forming launch here
    //             in the ctor; every apply just reads them (kern-cheap).
    //   ROLLING:  formed blocks live in the reused window (slot 22); the ctor bakes per-chunk
    //             GROUP descriptor slices and pipeline_ re-forms each chunk inside every apply.
    // Both use form_grouped_kernel (register accumulation — no atomics). Sources are uploaded/ctx
    // blocks (never formed) → op_dev is valid for them.
    double form_time = 0.0; // CtorForm: isolated from CtorAlloc (subtracted below) for the profiler
    const double t_form0 = prof ? bsprof_now() : 0.0;
    im.form_resident = plan.form_resident;
    // Ping-pong halves (mv_overlap; the plan halved the corresponding budgets, so each pair
    // keeps the single serial buffer's footprint). A single-chunk plan has nothing to overlap.
    // Decided HERE, before anything derived from it exists: the window allocation below, the
    // forming-destination bake and the wmap bake must all see the same answer — a late decision
    // left the window single-sized while the odd chunks were baked into a second half.
    im.uv_pp = qops_cfg().mv_overlap != 0 && plan.chunks.size() > 1;
    im.win_pp = im.uv_pp && !plan.form_resident && plan.window_doubles > 0;
    im.win_half = im.win_pp ? plan.window_doubles : 0;
    im.d_win =
        (!plan.form_resident && plan.window_doubles)
            ? static_cast<double*>(
                  pool_get(22, (im.win_pp ? 2u : 1u) * static_cast<std::size_t>(plan.window_doubles) * sizeof(double)))
            : nullptr;
    {
        // Contribution + output-group descriptors. CTOR-FORMED groups come first (dst = a d_op
        // slot; formed ONCE below): every formed block in resident mode, or the promoted
        // op_formed == 2 subset in rolling mode. The rolling per-chunk groups follow (dst = a
        // window offset; re-formed inside every apply) — their chunk ranges start after the
        // ctor groups, which pipeline_ never touches.
        std::vector<const double*> hs;
        std::vector<double> hw;
        std::vector<int> htr;
        std::vector<double*> gd;               // per group: dst
        std::vector<int> ge, gr, gc, glo, ghi; // per group: elems/rows/cols/clo/chi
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
            ghi.push_back(0); // patched on close
        };
        int prev_out = -1;
        for (std::size_t j = 0; j < plan.form.size(); ++j) {
            const auto& f = plan.form[j]; // entries are contiguous per out_op (plan Pass B)
            if (!plan.form_resident && plan.op_formed[f.out_op] != 2)
                continue;
            if (streamed(f.src_op)) { // accumulated from its slice after the zeroing below
                im.s_form.push_back({im.d_op + opoff[f.out_op],
                                     f.rows,
                                     f.cols,
                                     f.transpose != (op_tr_[static_cast<std::size_t>(f.src_op)] != 0) ? 1 : 0,
                                     s_src[static_cast<std::size_t>(f.src_op)],
                                     f.w});
                continue;
            }
            if (f.out_op != prev_out)
                open_group(im.d_op + opoff[f.out_op], f.rows, f.cols);
            prev_out = f.out_op;
            // The storage orientation composes with the forming entry's own transpose.
            add_entry(op_dev[f.src_op], f.w, f.transpose != (op_tr_[static_cast<std::size_t>(f.src_op)] != 0));
            ghi.back() = static_cast<int>(hs.size());
        }
        const int ng_ctor = static_cast<int>(gd.size());
        if (!plan.form_resident) {
            for (std::size_t c = 0; c < plan.chunks.size(); ++c) {
                im.chunks_fg.push_back(static_cast<int>(gd.size()));
                for (int j = plan.chunks[c].f_lo; j < plan.chunks[c].f_hi; ++j) {
                    const auto& f = plan.cform[j];
                    if (j == plan.chunks[c].f_lo || plan.cform[j - 1].out_off != f.out_off)
                        open_group(im.d_win + ((im.win_pp && (c & 1)) ? im.win_half : 0) + f.out_off, f.rows, f.cols);
                    // The storage orientation composes with the forming entry's own transpose.
                    add_entry(op_dev[f.src_op], f.w, f.transpose != (op_tr_[static_cast<std::size_t>(f.src_op)] != 0));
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
            // The tallest group decides how much row parallelism the launch needs: sizing grid.y
            // by the group COUNT (as before) gave a 7000-row output the same threads as a 10-row
            // one. Short groups only leave block slots idle, which is cheap.
            im.fg_max_rows = 1;
            for (int v : gr)
                im.fg_max_rows = std::max(im.fg_max_rows, v);
            up_i(im.d_fg_elems, ge);
            up_i(im.d_fg_rows, gr);
            up_i(im.d_fg_cols, gc);
            up_i(im.d_fg_clo, glo);
            up_i(im.d_fg_chi, ghi);
        }
        if (!plan.op_formed.empty()) {
            // Zero all CTOR-FORMED slots once (covers zero-contribution outputs), then form them.
            std::vector<double*> zo;
            std::vector<int> zn;
            for (std::size_t i = 0; i < plan.op_data.size(); ++i)
                if (is_formed(i) && (plan.form_resident || plan.op_formed[i] == 2)) {
                    zo.push_back(im.d_op + opoff[i]);
                    zn.push_back(plan.op_size[i]);
                }
            if (!zo.empty()) {
                double** dzo =
                    static_cast<double**>(pool_get(28, zo.size() * sizeof(double*) + zo.size() * sizeof(int)));
                int* dzn = reinterpret_cast<int*>(dzo + zo.size());
                check_cuda(cudaMemcpy(dzo, zo.data(), zo.size() * sizeof(double*), cudaMemcpyHostToDevice), "H2D zo");
                check_cuda(cudaMemcpy(dzn, zn.data(), zo.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D zn");
                int zmax = 1;
                for (int v : zn)
                    zmax = std::max(zmax, v);
                zero_kernel<<<dim3(static_cast<int>(zo.size()), std::min((zmax + 127) / 128, 64)), 128>>>(
                    dzo,
                    dzn,
                    static_cast<int>(zo.size()));
                check_cuda(cudaGetLastError(), "zero_kernel");
            }
            if (ng_ctor) {
                const int fy = std::min(im.fg_max_rows, 128);
                form_grouped_kernel<<<dim3(ng_ctor, fy), 128>>>(im.d_fg_dst,
                                                                im.d_fg_elems,
                                                                im.d_fg_rows,
                                                                im.d_fg_cols,
                                                                im.d_fg_clo,
                                                                im.d_fg_chi,
                                                                im.d_cf_src,
                                                                im.d_cf_w,
                                                                im.d_cf_tr,
                                                                ng_ctor,
                                                                /*accumulate=*/0);
                check_cuda(cudaGetLastError(), "form_grouped ctor");
                // Keep the constructor's forming INSIDE this phase. Dropping this sync does not
                // save the work — it lets it run past the phase boundary, where the next
                // collective (which synchronises the stream) waits for it and reports the time as
                // its own. Measured: removing it moved ~60 s per sweep into the comp-S allreduce.
                check_cuda(cudaDeviceSynchronize(), "sync form");
            }
            if (!plan.sform.empty()) {
                // The stacked forming: per class and sector pair one gather + GEMM + scatter. The
                // storage orientation of a source composes with its own transpose, as above.
                std::vector<GpuStackForm> sf(plan.sform.size());
                // A stacked forming with streamed columns keeps them for the slices: its W is
                // split by column, and both parts add into the zeroed outputs.
                std::vector<std::vector<double>> w_kept(plan.sform.size());
                for (std::size_t i = 0; i < plan.sform.size(); ++i) {
                    const GpuCompBsPlan::SForm& f = plan.sform[i];
                    GpuStackForm& g = sf[i];
                    g.rows = f.rows;
                    g.cols = f.cols;
                    std::vector<std::size_t> keep_c, str_c;
                    for (std::size_t c = 0; c < f.src_op.size(); ++c)
                        (streamed(f.src_op[c]) ? str_c : keep_c).push_back(c);
                    const std::size_t nout = f.out_op.size(), ncol = f.src_op.size();
                    for (std::size_t c : keep_c) {
                        const std::size_t op = static_cast<std::size_t>(f.src_op[c]);
                        g.src.push_back(op_dev[op]);
                        g.tr.push_back((f.src_tr[c] != 0) != (op_tr_[op] != 0) ? 1 : 0);
                    }
                    for (int o : f.out_op)
                        g.out.push_back(im.d_op + opoff[static_cast<std::size_t>(o)]);
                    if (str_c.empty()) {
                        g.W = f.W.data();
                        continue;
                    }
                    auto sub_w = [&](const std::vector<std::size_t>& cols) {
                        std::vector<double> w(nout * cols.size());
                        for (std::size_t r = 0; r < nout; ++r)
                            for (std::size_t k = 0; k < cols.size(); ++k)
                                w[r * cols.size() + k] = f.W[r * ncol + cols[k]];
                        return w;
                    };
                    w_kept[i] = sub_w(keep_c);
                    g.W = w_kept[i].data();
                    Impl::StreamStack st;
                    st.rows = f.rows;
                    st.cols = f.cols;
                    st.out = g.out;
                    for (std::size_t c : str_c) {
                        const std::size_t op = static_cast<std::size_t>(f.src_op[c]);
                        st.off.push_back(s_src[op]);
                        st.tr.push_back((f.src_tr[c] != 0) != (op_tr_[op] != 0) ? 1 : 0);
                    }
                    st.W = sub_w(str_c);
                    im.s_stack.push_back(std::move(st));
                }
                const std::size_t budget =
                    std::min<std::size_t>(static_cast<std::size_t>(std::max(1L, qops_cfg().stack_budget_doubles)),
                                          gpu_free_vram_bytes() / sizeof(double) / 4);
                gpu_stack_form(sf, budget);
                check_cuda(cudaDeviceSynchronize(), "sync stack form");
                gpu_stack_scratch_release();
            }
        }
    }
    if (prof) {
        form_time = bsprof_now() - t_form0;
        bsprof_add(BsPhase::CtorForm, form_time);
    }
    if (qops_cfg().nan_check) { // every operand of this bond, after the forming (rolling windows excepted)
        check_cuda(cudaDeviceSynchronize(), "nan audit drain");
        std::vector<const double*> p = im.aud_dev;
        for (std::size_t i = 0; i < p.size(); ++i)
            if (im.aud_cls[i] == 'f' && !plan.form_resident && plan.op_formed[i] != 2)
                p[i] = nullptr; // lives in the per-chunk window, formed inside every apply
        const std::vector<int> bad = nonfinite_slots(p, im.aud_len);
        report_nonfinite_ops_(bad, "after the bond's forming");
    }

    // Hand the cre/des region to the Davidson (see config.hpp cd_release; decided before the
    // resolution, which copied the operands read after this point). Rank-uniform: the policy is
    // config, and the region's size is the rank-uniform union layout -- so the grow-side
    // re-hydration collective stays aligned across ranks. The reason is reported: the plan's own
    // marker only shows its arming, and a release by size would otherwise happen silently.
    if (cd_release) {
        qops_cd_region_release();
        if (prof_level() >= 3 && qops_mpi().rank == 0)
            std::fprintf(stderr,
                         "    [cd] region released before the solve: %.2f GB (%s)\n",
                         cd_rb / 1e9,
                         cd_forced  ? "forced"
                         : cd_armed ? "plan-armed"
                                    : "size >= VRAM/8");
    }
    else if (cd_rb && prof_level() >= 3 && qops_mpi().rank == 0) {
        std::fprintf(stderr, "    [cd] region kept through the solve: %.2f GB\n", cd_rb / 1e9);
    }
    gpu_bs_cd_release_take(); // an arming that could not fire must not leak into the next bond
    // A kept region is read in place by this executor (its term operands, and in rolling mode the
    // forming sources of every apply), so nothing may free it while the executor lives.
    g_cd_referenced = false;
    for (std::size_t i = 0; i < plan.op_data.size() && !g_cd_referenced; ++i)
        g_cd_referenced = route[i] == 2 && !cd_copy_[i] && s_src[i] == static_cast<std::size_t>(-1);
    // The A/B region (the frozen block's owned A/B, re-filled every bond) feeds the bond's forming
    // and the normal side's operands. When nothing read after this point lives there, its VRAM goes
    // to the Davidson.
    if (qops_cfg().ab_release != 0 && qops_ab_region_bytes() > 0) {
        bool used = false;
        for (std::size_t i = 0; i < plan.op_data.size() && !used; ++i)
            used = !is_formed(i) && read_after_forming(i) && qops_ab_lookup(plan.op_data[i]) != nullptr;
        if (!used) {
            const std::size_t rb = qops_ab_region_bytes();
            qops_ab_region_release();
            if (prof_level() >= 3 && qops_mpi().rank == 0)
                std::fprintf(stderr, "    [ab] region released before the solve: %.2f GB\n", rb / 1e9);
        }
    }
    // The grow source (the stash of the block being grown) waits for the grow after the solve; when the
    // plan found nothing of its own in it and room on the host, it leaves the device for the Davidson
    // (the driver brings it back before the grow). The test is repeated over every operand read from
    // here on, so a plan/executor mismatch keeps the stash rather than losing an operand.
    if (qops_park_planned())
        if (GpuBondCtx* st = qops_park_stash_get(); st && !st->parked() && st->resident_bytes() > 0) {
            bool used = false;
            for (std::size_t i = 0; i < plan.op_data.size() && !used; ++i)
                used = !is_formed(i) && read_after_forming(i) && st->has_own(plan.op_data[i]);
            if (!used) {
                const std::size_t sb = st->resident_bytes();
                st->park();
                if (prof_level() >= 3 && qops_mpi().rank == 0)
                    std::fprintf(stderr,
                                 "    [stash] grow source parked in host memory for the solve: %.2f GB\n",
                                 sb / 1e9);
            }
        }

    im.d_psi = pd(1, im.total_psi);
    // U/V use the EXACT-FIT allocator (shrink as well as grow): the reserve-aware budget reserves the
    // grow-only d_op slot, so as d_op grows over the sweeps the U/V budget shrinks and these buffers
    // must shrink too, else a retained U/V peak + the grown d_op overruns VRAM (the M=3000 sweep-2 OOM).
    const std::size_t uv_f = im.uv_pp ? 2 : 1;
    im.d_U = static_cast<double*>(pool_get_shrink(2, uv_f * static_cast<std::size_t>(im.total_U) * sizeof(double)));
    im.d_V = static_cast<double*>(pool_get_shrink(3, uv_f * static_cast<std::size_t>(im.total_V) * sizeof(double)));
    im.d_sig = pd(4, im.total_sig);

    im.chunks.resize(plan.chunks.size());
    for (std::size_t c = 0; c < plan.chunks.size(); ++c) { // per-chunk forming GROUP ranges
        if (im.chunks_fg.size() == 2 * plan.chunks.size()) {
            im.chunks[c].fg_lo = im.chunks_fg[2 * c];
            im.chunks[c].fg_hi = im.chunks_fg[2 * c + 1];
        }
        im.chunks[c].win_doubles = plan.form_resident ? 0 : plan.chunks[c].win_doubles;
        im.chunks[c].u_used = plan.chunks[c].u_used;
        im.chunks[c].v_used = plan.chunks[c].v_used;
    }
    // Pinned-host cache of the rolling window, chunk by chunk while the budget lasts: the formed
    // set is a function of the bond, so the applies after the first read it back instead of
    // re-forming it. A chunk that does not fit keeps re-forming, which costs what the uncached window costs —
    // so a small budget degrades gracefully instead of failing.
    im.cache_off.clear();
    im.cache_filled = false;
    if (!plan.form_resident) {
        // Budget: an explicit byte count, or a conservative share of THIS RANK's slice of the
        // machine's memory. The cache is held for the process lifetime while the rest of the
        // working set still grows with the bond dimension, so the share is taken from the total
        // (a fraction of what is momentarily available would grow with how early it is asked).
        const long cfg = qops_cfg().form_cache_bytes;
        std::size_t budget = static_cast<std::size_t>(cfg > 0 ? cfg : 0);
        if (cfg < 0) {
            const double tot_mb = rss_mem_total_mb();
            const int per_host = std::max(1, qops_node_local_size());
            budget =
                tot_mb > 0 ? static_cast<std::size_t>(tot_mb / per_host / 8.0) * 1048576ull : (std::size_t{8} << 30);
        }
        std::size_t need = 0;
        im.cache_off.assign(im.chunks.size(), -1);
        for (std::size_t c = 0; c < im.chunks.size(); ++c) {
            const std::size_t w = static_cast<std::size_t>(im.chunks[c].win_doubles);
            if (!w || (need + w) * sizeof(double) > budget)
                continue;
            im.cache_off[c] = static_cast<long>(need);
            need += w;
        }
        if (need > im.cache_cap) { // grow-only, pinned so the copies are real DMA
            if (im.h_cache)
                cudaFreeHost(im.h_cache);
            im.h_cache = nullptr;
            im.cache_cap = 0;
            if (cudaMallocHost(&im.h_cache, need * sizeof(double)) != cudaSuccess) {
                cudaGetLastError();
                im.h_cache = nullptr;
                im.cache_off.assign(im.chunks.size(), -1); // no cache: re-form as before
            }
            else {
                im.cache_cap = need;
            }
        }
        if (prof_level() >= 3 && qops_mpi().rank == 0) {
            std::size_t cached = 0, total_w = 0;
            for (std::size_t c = 0; c < im.chunks.size(); ++c) {
                total_w += static_cast<std::size_t>(im.chunks[c].win_doubles);
                if (im.cache_off[c] >= 0)
                    cached += static_cast<std::size_t>(im.chunks[c].win_doubles);
            }
            std::fprintf(stderr,
                         "    [formcache] %.2f of %.2f GB of the rolling window in host memory "
                         "(budget %.1f GB · host %.0f/%.0f GB free/total)\n",
                         cached * 8 / 1e9,
                         total_w * 8 / 1e9,
                         budget / 1e9,
                         rss_mem_available_mb() / 1024.0,
                         rss_mem_total_mb() / 1024.0);
        }
    }
    // ζ-reduction descriptors, GROUPED BY OUTPUT σ BLOCK (the deterministic gather kernel). Per
    // chunk, plan.red entries are bucketed by s_off in first-occurrence order with the original
    // entry order kept inside each group — every σ element then accumulates its contributions in
    // exactly the CPU-replay order (apply_bs_via_plan), reproducible run-to-run. The entry arrays
    // (v_off, ζ) are permuted into group order (e_lo/e_hi index them absolutely); a chunk's group
    // range is rg_lo/rg_hi. Chunks have disjoint entry ranges → grouped in parallel, concatenated
    // in chunk order (bit-identical to a serial pass).
    {
        const int nck = static_cast<int>(plan.chunks.size());
        struct Local {
            std::vector<int> voff, gs, gl, ge0, ge1;
            std::vector<double> zeta;
        };
        std::vector<Local> loc(nck);
#pragma omp parallel for schedule(dynamic, 1)
        for (int c = 0; c < nck; ++c) {
            Local& L = loc[c];
            const int lo = plan.chunks[c].red_lo, hi = plan.chunks[c].red_hi;
            std::unordered_map<int, int> gidx; // s_off → local group index (first occurrence)
            std::vector<std::vector<int>> ent; // per group: plan.red indices, original order
            for (int i = lo; i < hi; ++i) {
                const auto [it, ins] = gidx.emplace(plan.red[i].s_off, static_cast<int>(ent.size()));
                if (ins)
                    ent.emplace_back();
                ent[it->second].push_back(i);
            }
            for (const std::vector<int>& g : ent) {
                const GpuCompBsPlan::Red& r0 = plan.red[g.front()];
                L.gs.push_back(r0.s_off);
                L.gl.push_back(r0.rows * r0.cols); // all entries of a group share the σ block dims
                L.ge0.push_back(static_cast<int>(L.voff.size()));
                for (int i : g) {
                    const GpuCompBsPlan::Red& r = plan.red[i];
                    L.voff.push_back(r.from_u ? ~r.v_off : r.v_off); // <0 = U-backed (kernel decode)
                    L.zeta.push_back(r.zeta);
                }
                L.ge1.push_back(static_cast<int>(L.voff.size()));
            }
        }
        std::vector<int> voff, gs, gl, ge0, ge1;
        std::vector<double> zeta;
        for (int c = 0; c < nck; ++c) {
            Local& L = loc[c];
            const int ebase = static_cast<int>(voff.size());
            im.chunks[c].rg_lo = static_cast<int>(gs.size());
            voff.insert(voff.end(), L.voff.begin(), L.voff.end());
            zeta.insert(zeta.end(), L.zeta.begin(), L.zeta.end());
            for (std::size_t g = 0; g < L.gs.size(); ++g) {
                gs.push_back(L.gs[g]);
                gl.push_back(L.gl[g]);
                ge0.push_back(L.ge0[g] + ebase); // rebase the entry ranges onto the global arrays
                ge1.push_back(L.ge1[g] + ebase);
            }
            im.chunks[c].rg_hi = static_cast<int>(gs.size());
        }
        const std::size_t ng = gs.size();
        im.d_red_voff = pii(5, voff.size());
        im.d_red_zeta = pd(6, zeta.size());
        // Chunk prefix over ALL groups (the kernel's work map; a chunk range slices it like the
        // other descriptors).
        std::vector<int> gcp(ng + 1, 0);
        long acc_ch = 0;
        for (std::size_t g = 0; g < ng; ++g) {
            gcp[g] = static_cast<int>(acc_ch);
            acc_ch += (gl[g] + kRedChunk - 1) / kRedChunk;
        }
        gcp[ng] = static_cast<int>(acc_ch);
        int* gi4 = pii(7, 5 * ng + 1); // [σ-offsets | lens | entry-lo | entry-hi | chunk-prefix]
        im.d_rg_soff = gi4;
        im.d_rg_len = gi4 + ng;
        im.d_rg_elo = gi4 + 2 * ng;
        im.d_rg_ehi = gi4 + 3 * ng;
        im.d_rg_cpre = gi4 + 4 * ng;
        up_i(im.d_red_voff, voff);
        up_d(im.d_red_zeta, zeta);
        up_i(im.d_rg_soff, gs);
        up_i(im.d_rg_len, gl);
        up_i(im.d_rg_elo, ge0);
        up_i(im.d_rg_ehi, ge1);
        up_i(im.d_rg_cpre, gcp);
        im.h_rg_cpre = gcp;
    }

    // Build a stage's colored/scaled GEMM groups + device pointer arrays, GROUPED WITHIN EACH CHUNK
    // (cross-chunk grouping is impossible — chunks reuse the same U/V offsets). Within a chunk, Key
    // orders by color (cross-color beta=1 accumulation runs ascending), then alpha (one sign/group).
    // Identity GEMMs (op index <0) are handled by the kernels above. Records per-chunk group ranges.
    auto build_stage = [&](bool stage2,
                           std::vector<Group>& groups,
                           const double*** dA,
                           const double*** dB,
                           double*** dC,
                           int slotBase) {
        struct Key {
            int color, trans, m, n, k, opld, sgnbit;
            bool operator<(const Key& o) const {
                return std::tie(color, trans, m, n, k, opld, sgnbit)
                       < std::tie(o.color, o.trans, o.m, o.n, o.k, o.opld, o.sgnbit);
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
        // Per-chunk grouping is INDEPENDENT (chunks reuse the same U/V offsets → never grouped
        // across chunks), so build each chunk's groups + pointer fragments in PARALLEL into local
        // buffers, then concat in chunk order. The per-chunk stable_sort of the g1/g2 entries was
        // the ctorGroup host cost at large K; parallel over chunks cuts it in the rolling/multi-
        // chunk regime. Bit-identical: same chunk order, same stable_sort within a chunk, same
        // within-group pointer order — only the sort/fill moves off the serial path.
        const int nck = static_cast<int>(plan.chunks.size());
        struct Local {
            std::vector<Group> g;
            std::vector<const double*> A, B;
            std::vector<double*> C;
        };
        std::vector<Local> loc(nck);
#pragma omp parallel for schedule(dynamic, 1)
        for (int c = 0; c < nck; ++c) {
            Local& L = loc[c];
            const int glo = stage2 ? plan.chunks[c].g2_lo : plan.chunks[c].g1_lo;
            const int ghi = stage2 ? plan.chunks[c].g2_hi : plan.chunks[c].g1_hi;
            // ROLLING formed op ids resolve to THIS chunk's window offsets; RESIDENT formed
            // blocks own d_op slots, so op_dev already points at them.
            std::unordered_map<int, const double*> wmap;
            if (!plan.form_resident)
                for (int w = plan.chunks[c].w_lo; w < plan.chunks[c].w_hi; ++w)
                    wmap.emplace(plan.cwin_op[w],
                                 im.d_win + ((im.win_pp && (c & 1)) ? im.win_half : 0) + plan.cwin_off[w]);
            auto opres = [&](int id) -> const double* {
                if (!plan.form_resident && static_cast<std::size_t>(id) < plan.op_formed.size()
                    && plan.op_formed[static_cast<std::size_t>(id)] == 1)
                    return wmap.at(id); // rolling-window block → this chunk's window offset
                return op_dev[id];      // uploaded, ctx-resident or ctor-formed (d_op slot)
            };
            // Ping-pong bases: every descriptor of this chunk is used by this chunk alone, so the
            // buffer half bakes in here -- the apply pays nothing for the alternation.
            double* const ub = im.d_U + ((im.uv_pp && (c & 1)) ? im.total_U : 0);
            double* const vb = im.d_V + ((im.uv_pp && (c & 1)) ? im.total_V : 0);
            // Sort-based grouping (ascending Key order, entries within a key in original i order
            // via stable_sort — the same order a std::map would give, without the per-entry node
            // allocations that dominate the host time at millions of g1/g2 entries).
            std::vector<std::pair<Key, int>> ent;
            ent.reserve(static_cast<std::size_t>(ghi - glo));
            for (int i = glo; i < ghi; ++i) {
                if (!stage2) {
                    const auto& e = plan.g1[i];
                    const bool str = e.b_op >= 0 && op_tr_[static_cast<std::size_t>(e.b_op)] != 0;
                    const bool tB = e.transB != str;
                    ent.push_back(
                        {{e.color, tB, e.rows, e.cols, e.k, str ? (tB ? e.k : e.cols) : e.b_ld, e.sgn < 0 ? 1 : 0}, i});
                }
                else {
                    const auto& e = plan.g2[i];
                    // The odd-h.c. column parity groups by sign into the batch alpha (as g1).
                    // b_psi is NOT in the key: a Ψ-backed B has the same shape/ld (the packed Ψ
                    // block ld == cols == n, like a U slot), so it batches with U-backed GEMMs.
                    if (qops_cfg().poison_foreign || std::getenv("CD_REG"))
                        if ((!e.transA && e.a_ld < e.k) || (e.transA && e.a_ld < e.rows)) {
                            const auto fit = plan.op_fam_dbg.find(static_cast<std::size_t>(e.a_op) < plan.op_data.size()
                                                                      ? plan.op_data[static_cast<std::size_t>(e.a_op)]
                                                                      : nullptr);
                            std::fprintf(stderr,
                                         "[cd-dev] rank %d BAD G2 ENTRY: rows=%d cols=%d k=%d "
                                         "a_ld=%d transA=%d a_op=%d fam=%d\n",
                                         qops_mpi().rank,
                                         e.rows,
                                         e.cols,
                                         e.k,
                                         e.a_ld,
                                         e.transA,
                                         e.a_op,
                                         fit != plan.op_fam_dbg.end() ? fit->second : -1);
                        }
                    const bool str = e.a_op >= 0 && op_tr_[static_cast<std::size_t>(e.a_op)] != 0;
                    const bool tA = e.transA != str;
                    ent.push_back(
                        {{e.color, tA, e.rows, e.cols, e.k, str ? (tA ? e.rows : e.k) : e.a_ld, e.sgn < 0 ? 1 : 0}, i});
                }
            }
            std::stable_sort(ent.begin(), ent.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
            int lpos = 0; // pointer offset LOCAL to this chunk's fragment (rebased in the merge)
            for (std::size_t r0 = 0; r0 < ent.size();) {
                std::size_t r1 = r0;
                while (r1 < ent.size() && !(ent[r0].first < ent[r1].first))
                    ++r1; // equal-key run
                const Key& key = ent[r0].first;
                Group grp;
                grp.m = key.m;
                grp.n = key.n;
                grp.k = key.k;
                grp.off = lpos;
                grp.cnt = static_cast<int>(r1 - r0);
                grp.color = key.color; // pipeline_ joins the streams at color boundaries
                if (!stage2) {         // C(U) = sgn · A(psi) · op(B = O^R)
                    grp.opA = CUBLAS_OP_N;
                    grp.opB = key.trans ? CUBLAS_OP_T : CUBLAS_OP_N;
                    grp.lda = key.k;
                    grp.ldb = key.opld;
                    grp.ldc = key.n;
                    grp.alpha = key.sgnbit ? -1.0 : 1.0;
                }
                else { // C(V) = sgn · op(A = O^L) · B(U)
                    grp.opA = key.trans ? CUBLAS_OP_T : CUBLAS_OP_N;
                    grp.opB = CUBLAS_OP_N;
                    grp.lda = key.opld;
                    grp.ldb = key.n;
                    grp.ldc = key.n;
                    grp.alpha = key.sgnbit ? -1.0 : 1.0; // odd-h.c. column parity
                }
                for (std::size_t r = r0; r < r1; ++r) {
                    const int i = ent[r].second;
                    if (!stage2) {
                        const auto& e = plan.g1[i];
                        L.A.push_back(im.d_psi + e.a_off);
                        L.B.push_back(opres(e.b_op));
                        L.C.push_back(ub + e.u_off);
                    }
                    else {
                        const auto& e = plan.g2[i];
                        L.A.push_back(opres(e.a_op));
                        L.B.push_back((e.b_psi ? im.d_psi : ub) + e.b_off);
                        L.C.push_back(vb + e.v_off);
                    }
                }
                lpos += grp.cnt;
                L.g.push_back(grp);
                r0 = r1;
            }
        }
        // Serial concat in chunk order: rebase each chunk's group pointer-offsets onto the global
        // hA/hB/hC arrays (base = running pointer count == the original serial `pos`) and record
        // the chunk's global group range. im.chunks[c] is written ONLY here (no parallel race).
        for (int c = 0; c < nck; ++c) {
            Local& L = loc[c];
            const int base = static_cast<int>(hA.size());
            const int grp_lo = static_cast<int>(groups.size());
            for (Group g : L.g) {
                g.off += base;
                groups.push_back(g);
            }
            hA.insert(hA.end(), L.A.begin(), L.A.end());
            hB.insert(hB.end(), L.B.begin(), L.B.end());
            hC.insert(hC.end(), L.C.begin(), L.C.end());
            if (!stage2) {
                im.chunks[c].g1g_lo = grp_lo;
                im.chunks[c].g1g_hi = (int)groups.size();
            }
            else {
                im.chunks[c].g2g_lo = grp_lo;
                im.chunks[c].g2g_hi = (int)groups.size();
            }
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
    if (prof)
        bsprof_add(BsPhase::CtorAlloc, t_grp0 - t_ctor0 - form_time); // forming split into CtorForm
    build_stage(false, im.g1, &im.d_A1, &im.d_B1, &im.d_C1, 16);
    build_stage(true, im.g2, &im.d_A2, &im.d_B2, &im.d_C2, 19);
    if (prof)
        bsprof_add(BsPhase::CtorGroup, bsprof_now() - t_grp0);
}

void GpuCompBs::stream_slice(const double* dev, std::size_t lo, std::size_t hi) {
    Impl& im = *impl_;
    const auto in = [lo, hi](std::size_t off) { return off >= lo && off < hi; };
    std::vector<std::array<long, 3>> segs;
    for (const Impl::StreamCopy& c : im.s_copy)
        if (in(c.off))
            segs.push_back({static_cast<long>(c.dst), static_cast<long>(c.off - lo), static_cast<long>(c.n)});
    if (!segs.empty())
        gpu_region_copy(im.d_op, dev, segs);
    // Grouped contributions, one group per formed block (its entries are contiguous): they add to
    // what the constructor and the earlier slices formed.
    std::vector<const double*> hs;
    std::vector<double> hw;
    std::vector<int> htr, ge, gr, gc, glo, ghi;
    std::vector<double*> gd;
    int max_rows = 1;
    for (const Impl::StreamForm& f : im.s_form) {
        if (!in(f.off))
            continue;
        if (gd.empty() || gd.back() != f.dst) {
            gd.push_back(f.dst);
            ge.push_back(f.rows * f.cols);
            gr.push_back(f.rows);
            gc.push_back(f.cols);
            glo.push_back(static_cast<int>(hs.size()));
            ghi.push_back(0);
            max_rows = std::max(max_rows, f.rows);
        }
        hs.push_back(dev + (f.off - lo));
        hw.push_back(f.w);
        htr.push_back(f.tr);
        ghi.back() = static_cast<int>(hs.size());
    }
    if (!gd.empty()) {
        const int nf = static_cast<int>(hs.size()), ng = static_cast<int>(gd.size());
        const std::size_t bytes =
            nf * (sizeof(double*) + sizeof(double) + sizeof(int)) + ng * sizeof(double*) + 5ul * ng * sizeof(int) + 64;
        char* buf = nullptr;
        check_cuda(cudaMalloc(&buf, bytes), "stream forming descriptors");
        char* p = buf;
        auto take = [&p](std::size_t n) {
            char* q = p;
            p += (n + 7) & ~std::size_t{7};
            return q;
        };
        auto* d_src = reinterpret_cast<const double**>(take(nf * sizeof(double*)));
        auto* d_w = reinterpret_cast<double*>(take(nf * sizeof(double)));
        auto* d_tr = reinterpret_cast<int*>(take(nf * sizeof(int)));
        auto* d_dst = reinterpret_cast<double**>(take(ng * sizeof(double*)));
        auto* d_gi = reinterpret_cast<int*>(take(5ul * ng * sizeof(int)));
        check_cuda(cudaMemcpy(d_src, hs.data(), nf * sizeof(double*), cudaMemcpyHostToDevice), "H2D stream src");
        check_cuda(cudaMemcpy(d_w, hw.data(), nf * sizeof(double), cudaMemcpyHostToDevice), "H2D stream w");
        check_cuda(cudaMemcpy(d_tr, htr.data(), nf * sizeof(int), cudaMemcpyHostToDevice), "H2D stream tr");
        check_cuda(cudaMemcpy(d_dst, gd.data(), ng * sizeof(double*), cudaMemcpyHostToDevice), "H2D stream dst");
        std::vector<int> gi;
        gi.reserve(5ul * ng);
        for (const std::vector<int>* v : {&ge, &gr, &gc, &glo, &ghi})
            gi.insert(gi.end(), v->begin(), v->end());
        check_cuda(cudaMemcpy(d_gi, gi.data(), gi.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D stream groups");
        form_grouped_kernel<<<dim3(ng, std::min(max_rows, 128)), 128>>>(d_dst,
                                                                        d_gi,
                                                                        d_gi + ng,
                                                                        d_gi + 2ul * ng,
                                                                        d_gi + 3ul * ng,
                                                                        d_gi + 4ul * ng,
                                                                        d_src,
                                                                        d_w,
                                                                        d_tr,
                                                                        ng,
                                                                        /*accumulate=*/1);
        check_cuda(cudaGetLastError(), "form_grouped stream");
        check_cuda(cudaDeviceSynchronize(), "sync stream form");
        cudaFree(buf);
    }
    // Stacked formings: the region columns that live in this slice.
    std::vector<GpuStackForm> sf;
    std::vector<std::vector<double>> wsub;
    wsub.reserve(im.s_stack.size());
    for (const Impl::StreamStack& st : im.s_stack) {
        std::vector<std::size_t> cols;
        for (std::size_t k = 0; k < st.off.size(); ++k)
            if (in(st.off[k]))
                cols.push_back(k);
        if (cols.empty())
            continue;
        GpuStackForm g;
        g.rows = st.rows;
        g.cols = st.cols;
        g.out = st.out;
        for (std::size_t k : cols) {
            g.src.push_back(dev + (st.off[k] - lo));
            g.tr.push_back(st.tr[k]);
        }
        const std::size_t nout = st.out.size(), ncol = st.off.size();
        std::vector<double> w(nout * cols.size());
        for (std::size_t r = 0; r < nout; ++r)
            for (std::size_t k = 0; k < cols.size(); ++k)
                w[r * cols.size() + k] = st.W[r * ncol + cols[k]];
        wsub.push_back(std::move(w));
        g.W = wsub.back().data();
        sf.push_back(std::move(g));
    }
    if (!sf.empty()) {
        const std::size_t budget =
            std::min<std::size_t>(static_cast<std::size_t>(std::max(1L, qops_cfg().stack_budget_doubles)),
                                  gpu_free_vram_bytes() / sizeof(double) / 4);
        gpu_stack_form(sf, budget);
        check_cuda(cudaDeviceSynchronize(), "sync stream stack form");
        gpu_stack_scratch_release();
    }
    check_cuda(cudaDeviceSynchronize(), "stream slice done");
}

GpuCompBs::~GpuCompBs() {
    delete impl_;
}

// Cumulative FP64 GEMM work executed by GpuCompBs::apply: Σ 2·m·n·k over the plan's real
// GEMMs (identity copies excluded), accumulated per apply. The sweep summary divides the delta by
// the gemm seconds → achieved TFLOPS (the paper reaches 13-15 on an A100 via FP64 tensor cores).
namespace {
double g_comp_flops = 0.0;
double g_comp_fam_flops[8] = {};
std::unordered_map<int, double> g_comp_key_flops;
} // namespace
double gpu_comp_gemm_flops() {
    return g_comp_flops;
}
void gpu_comp_gemm_flops_by_family(double out[8]) {
    for (int i = 0; i < 8; ++i)
        out[i] = g_comp_fam_flops[i];
}
std::vector<std::pair<int, double>> gpu_comp_take_key_flops() {
    std::vector<std::pair<int, double>> out(g_comp_key_flops.begin(), g_comp_key_flops.end());
    g_comp_key_flops.clear();
    return out;
}

// The chunked stage-1/stage-2/ζ pipeline over the internal buffers (im.d_psi → im.d_sig).
// Shared by apply (host pointers, PCIe in/out) and apply_dev (device pointers, D2D in/out).
void GpuCompBs::pipeline_() {
    Impl& im = *impl_;
    g_comp_flops += im.plan_flops;
    for (int i = 0; i < 8; ++i)
        g_comp_fam_flops[i] += im.fam_flops[i];
    for (const auto& kf : im.key_flops)
        g_comp_key_flops[kf.first] += kf.second;
    const double one = 1.0;

    // One GEMM stage's groups, issued over the concurrent streams (fork from / join back into the
    // default stream, so the memsets/kernels around the stage stay ordered). Same-color groups
    // write disjoint C slots → round-robin; a color boundary joins first (cross-color GEMMs
    // accumulate into the SAME slots — the sort keeps colors ascending and contiguous). The
    // stream assignment never changes any C slot's accumulation order → bit-identical to the
    // sequential issue. Kill switch DMRG_COMP_GEMM_STREAMS=0 (or failed setup) → default stream.
    const bool multi = qops_cfg().gemm_streams != 0 && g_gs.ensure();
    auto run_stage =
        [&](const std::vector<Group>& gs, int lo, int hi, const double** dA, const double** dB, double** dC) {
            if (lo >= hi)
                return;
            if (!multi || hi - lo == 1) {
                for (int gi = lo; gi < hi; ++gi) {
                    const Group& g = gs[gi];
                    check_cublas(cublasDgemmBatched(cublas_handle(),
                                                    g.opB,
                                                    g.opA,
                                                    g.n,
                                                    g.m,
                                                    g.k,
                                                    &g.alpha,
                                                    dB + g.off,
                                                    g.ldb,
                                                    dA + g.off,
                                                    g.lda,
                                                    &one,
                                                    dC + g.off,
                                                    g.ldc,
                                                    g.cnt),
                                 "bs stage");
                }
                return;
            }
            auto fork = [&] {
                check_cuda(cudaEventRecord(g_gs.fork_ev, 0), "gemm fork");
                for (int s = 0; s < GemmStreams::N; ++s)
                    check_cuda(cudaStreamWaitEvent(g_gs.str[s], g_gs.fork_ev, 0), "gemm fork wait");
            };
            auto join = [&] {
                for (int s = 0; s < GemmStreams::N; ++s) {
                    check_cuda(cudaEventRecord(g_gs.ev[s], g_gs.str[s]), "gemm join ev");
                    check_cuda(cudaStreamWaitEvent(0, g_gs.ev[s], 0), "gemm join wait");
                }
            };
            fork();
            int s = 0;
            for (int gi = lo; gi < hi; ++gi) {
                const Group& g = gs[gi];
                if (gi > lo && g.color != gs[gi - 1].color) {
                    join();
                    fork();
                } // ordered accumulation
                {
                    const cublasStatus_t st = cublasDgemmBatched(g_gs.hb[s],
                                                                 g.opB,
                                                                 g.opA,
                                                                 g.n,
                                                                 g.m,
                                                                 g.k,
                                                                 &g.alpha,
                                                                 dB + g.off,
                                                                 g.ldb,
                                                                 dA + g.off,
                                                                 g.lda,
                                                                 &one,
                                                                 dC + g.off,
                                                                 g.ldc,
                                                                 g.cnt);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        std::fprintf(stderr,
                                     "[cd-dev] rank %d BAD GROUP: m=%d n=%d k=%d lda=%d ldb=%d ldc=%d "
                                     "cnt=%d opA=%d opB=%d alpha=%.3g\n",
                                     qops_mpi().rank,
                                     g.m,
                                     g.n,
                                     g.k,
                                     g.lda,
                                     g.ldb,
                                     g.ldc,
                                     g.cnt,
                                     int(g.opA),
                                     int(g.opB),
                                     g.alpha);
                        check_cublas(st, "bs stage (stream)");
                    }
                }
                s = (s + 1) % GemmStreams::N;
            }
            join();
        };

    // Per-phase timing (DMRG_QOPS_PROF): a sync-then-clock so each region's wall-clock is its real
    // GPU execution, not just the async launch. The syncs serialize the (already non-overlapped)
    // pipeline — profiling-mode only; correctness/result unchanged.
    const bool prof = bsprof_on();
    // The label names the PRECEDING async phase — an illegal-access fault surfacing at this sync
    // then identifies the faulting kernel (async errors are reported at the next sync point).
    auto mark = [&](const char* phase) -> double {
        if (prof)
            check_cuda(cudaStreamSynchronize(0), phase);
        return prof ? bsprof_now() : 0.0;
    };
    double tp = prof ? bsprof_now() : 0.0;

    // σ accumulates across chunks → zero it once, up front.
    check_cuda(cudaMemset(im.d_sig, 0, im.total_sig * sizeof(double)), "memset sig");

    // Overlap mode (mv_overlap, U/V ping-pong baked in the ctor): chunk k's zeta reduction runs
    // on its own stream while stream 0 + the GEMM streams process chunk k+1 on the other buffer
    // half. Every reduction stays on that ONE stream in chunk order → σ accumulates in the serial
    // order, bit-identical. The per-phase profiling marks stay serial-mode only (each one is a
    // device sync — running them here would serialize exactly what the overlap hides); the
    // overlapped GPU time books as one gemm-bucket sync at the end.
    const bool overlap = im.uv_pp && g_zeta.ensure();
    const bool pser = prof && !overlap;

    // Process terms chunk-by-chunk, REUSING the bounded U/V buffers (the VRAM fix): per chunk, zero
    // U/V, run the chunk's identity copies + colored GEMMs (stage 1 → U, stage 2 → V), then
    // accumulate ζ·V into σ. Equivalent to the old all-terms pass, but VRAM ~ one chunk, not nterm.
    for (std::size_t kc = 0; kc < im.chunks.size(); ++kc) {
        const Impl::CExec& c = im.chunks[kc];
        const int pb = static_cast<int>(kc & 1);
        double* const ub = im.d_U + ((im.uv_pp && pb) ? im.total_U : 0);
        double* const vb = im.d_V + ((im.uv_pp && pb) ? im.total_V : 0);
        // This buffer half frees when ITS previous reduction (chunk kc-2) completes. A never-
        // recorded event satisfies the wait immediately (the first two chunks).
        if (overlap)
            check_cuda(cudaStreamWaitEvent(0, g_zeta.zeta_done[pb], 0), "wait uv half");
        // Rolling forming (resident mode: win_doubles == 0 and fg ranges empty → no-ops):
        // zero the chunk's window prefix (covers zero-contribution outputs), then re-form this
        // chunk's comp-op blocks (grouped kernel, register accumulation). Runs inside EVERY
        // apply. With the window ping-pong it runs on the FORMING LANE into this parity's half,
        // concurrent with the OTHER half's stages/reduction; its half was last read by chunk
        // kc-2's stages, so the lane waits that half's stage event first. Serial mode keeps the
        // old stream-0 order (the bases still alternate — they are baked into the descriptors).
        const bool fl = overlap && im.win_pp; // forming on its own lane this chunk
        double* const wb = im.d_win + ((im.win_pp && pb) ? im.win_half : 0);
        const int nfo = c.fg_hi - c.fg_lo;
        if (fl && (c.win_doubles || nfo))
            check_cuda(cudaStreamWaitEvent(g_zeta.f, g_zeta.stage_done[pb], 0), "form wait readers");
        // Cached window (see Impl::h_cache): once this chunk's window has been formed, later
        // applies copy it back instead of re-forming it. The copy rides the same lane and the same
        // events as the forming it replaces, so the stage ordering below is unchanged.
        const long coff = (im.cache_off.size() > kc) ? im.cache_off[kc] : -1;
        const bool from_cache = im.cache_filled && coff >= 0 && c.win_doubles > 0;
        if (from_cache) {
            check_cuda(cudaMemcpyAsync(wb,
                                       im.h_cache + coff,
                                       static_cast<std::size_t>(c.win_doubles) * sizeof(double),
                                       cudaMemcpyHostToDevice,
                                       fl ? g_zeta.f : cudaStream_t{0}),
                       "H2D cached window");
        }
        else {
            if (c.win_doubles)
                check_cuda(cudaMemsetAsync(wb,
                                           0,
                                           static_cast<std::size_t>(c.win_doubles) * sizeof(double),
                                           fl ? g_zeta.f : cudaStream_t{0}),
                           "memset win");
            if (nfo) {
                form_grouped_kernel<<<dim3(nfo, std::min(im.fg_max_rows, 128)),
                                      128,
                                      0,
                                      fl ? g_zeta.f : cudaStream_t{0}>>>(im.d_fg_dst + c.fg_lo,
                                                                         im.d_fg_elems + c.fg_lo,
                                                                         im.d_fg_rows + c.fg_lo,
                                                                         im.d_fg_cols + c.fg_lo,
                                                                         im.d_fg_clo + c.fg_lo,
                                                                         im.d_fg_chi + c.fg_lo,
                                                                         im.d_cf_src,
                                                                         im.d_cf_w,
                                                                         im.d_cf_tr,
                                                                         nfo,
                                                                         /*accumulate=*/0);
            }
            if (coff >= 0 && c.win_doubles > 0) // first pass: keep it for the applies to come
                check_cuda(cudaMemcpyAsync(im.h_cache + coff,
                                           wb,
                                           static_cast<std::size_t>(c.win_doubles) * sizeof(double),
                                           cudaMemcpyDeviceToHost,
                                           fl ? g_zeta.f : cudaStream_t{0}),
                           "D2H window cache");
        }
        if (fl && (c.win_doubles || nfo)) { // the stages of THIS chunk read the fresh window half
            check_cuda(cudaEventRecord(g_zeta.form_done[pb], g_zeta.f), "form done");
            check_cuda(cudaStreamWaitEvent(0, g_zeta.form_done[pb], 0), "stages wait forming");
        }
        {
            double t = pser ? mark("prof sync (forming)") : 0.0;
            if (pser) {
                bsprof_add(BsPhase::Kern, t - tp);
                g_mv_kern[0] += t - tp;
                tp = t;
            }
        }
        // Stage 1: U = sgn · Ψ_block · op(O^R). (Identity-O^R terms have no stage-1 entries —
        // their stage-2 GEMMs read the packed Ψ directly.) Zero only THIS chunk's U extent.
        if (c.u_used)
            check_cuda(cudaMemsetAsync(ub, 0, c.u_used * sizeof(double), 0), "memset U");
        {
            double t = pser ? mark("prof sync (memset U)") : 0.0;
            if (pser) {
                bsprof_add(BsPhase::Kern, t - tp);
                g_mv_kern[1] += t - tp;
                tp = t;
            }
        }
        run_stage(im.g1, c.g1g_lo, c.g1g_hi, im.d_A1, im.d_B1, im.d_C1);
        {
            double t = pser ? mark("prof sync (stage-1 gemm)") : 0.0;
            if (pser) {
                bsprof_add(BsPhase::Gemm, t - tp);
                tp = t;
            }
        }

        // Stage 2: V = op(O^L) · (U | packed Ψ). (Identity-O^L terms have no stage-2 entries —
        // the reduction reads their U slots directly.) Zero only THIS chunk's V extent.
        if (c.v_used)
            check_cuda(cudaMemsetAsync(vb, 0, c.v_used * sizeof(double), 0), "memset V");
        {
            double t = pser ? mark("prof sync (memset V)") : 0.0;
            if (pser) {
                bsprof_add(BsPhase::Kern, t - tp);
                g_mv_kern[2] += t - tp;
                tp = t;
            }
        }
        run_stage(im.g2, c.g2g_lo, c.g2g_hi, im.d_A2, im.d_B2, im.d_C2);
        {
            double t = pser ? mark("prof sync (stage-2 gemm)") : 0.0;
            if (pser) {
                bsprof_add(BsPhase::Gemm, t - tp);
                tp = t;
            }
        }

        // ζ-reduction: σ += Σ ζ·(V | U), one gather group per σ block (deterministic — see the
        // kernel). The entry ranges (e_lo/e_hi) index the permuted arrays absolutely; only the
        // group descriptors are chunk-sliced. In overlap mode it runs on the zeta lane, ordered
        // after this chunk's stages by event.
        if (overlap) {
            check_cuda(cudaEventRecord(g_zeta.stage_done[pb], 0), "stage done");
            check_cuda(cudaStreamWaitEvent(g_zeta.z, g_zeta.stage_done[pb], 0), "zeta wait stages");
        }
        const int nrg = c.rg_hi - c.rg_lo;
        if (nrg) {
            // Adaptive element tiles: parallelism is nrg×tiles×128 threads — few-σ-block bonds
            // (edge/low-sector) need more tiles to fill the device. Determinism is unaffected
            // (each element is still owned by exactly one thread).
            const long nchunk = im.h_rg_cpre[c.rg_hi] - im.h_rg_cpre[c.rg_lo];
            const int blocks = static_cast<int>(std::min<long>(nchunk > 0 ? nchunk : 1, 131072));
            red_gather_kernel<<<blocks, 128, 0, overlap ? g_zeta.z : cudaStream_t{0}>>>(vb,
                                                                                        ub,
                                                                                        im.d_sig,
                                                                                        im.d_rg_soff + c.rg_lo,
                                                                                        im.d_rg_len + c.rg_lo,
                                                                                        im.d_rg_elo + c.rg_lo,
                                                                                        im.d_rg_ehi + c.rg_lo,
                                                                                        im.d_rg_cpre + c.rg_lo,
                                                                                        im.d_red_voff,
                                                                                        im.d_red_zeta,
                                                                                        nrg,
                                                                                        nchunk);
        }
        if (overlap)
            check_cuda(cudaEventRecord(g_zeta.zeta_done[pb], g_zeta.z), "zeta done");
        {
            double t = pser ? mark("prof sync (zeta reduction)") : 0.0;
            if (pser) {
                bsprof_add(BsPhase::Kern, t - tp);
                g_mv_kern[3] += t - tp;
                tp = t;
            }
        }
        if (prof) {
            ++g_mv_cnt[1];
            if (nfo)
                ++g_mv_cnt[2];
            if (nrg)
                ++g_mv_cnt[3];
        }
    }
    if (overlap) // σ complete only when the zeta lane drained; the caller's D2H rides stream 0
        for (int pb = 0; pb < 2; ++pb)
            check_cuda(cudaStreamWaitEvent(0, g_zeta.zeta_done[pb], 0), "drain zeta lane");
    if (prof && overlap) { // the overlapped GPU time, booked coarsely (per-class needs serial mode)
        double t = mark("prof sync (overlapped pipeline)");
        bsprof_add(BsPhase::Gemm, t - tp);
        tp = t;
    }
    if (prof)
        ++g_mv_cnt[0];
    // The window copies are queued on the forming lane; the next apply's H2D reads them from the
    // same lane, so the ordering holds without an extra fence. From here on the cached chunks are
    // served from host memory.
    if (!im.cache_off.empty())
        im.cache_filled = true;
    check_cuda(cudaGetLastError(), "bs kernel launch");
}

void GpuCompBs::apply(const double* psi, double* sig) {
    Impl& im = *impl_;
    if (im.total_sig == 0)
        return;
    const bool prof = bsprof_on();
    double tp = prof ? bsprof_now() : 0.0;
    check_cuda(cudaMemcpy(im.d_psi, psi, im.total_psi * sizeof(double), cudaMemcpyHostToDevice), "H2D psi");
    if (prof) {
        check_cuda(cudaStreamSynchronize(0), "prof sync");
        const double t = bsprof_now();
        bsprof_add(BsPhase::H2D, t - tp);
    }
    pipeline_();
    if (qops_cfg().nan_check)
        audit_apply_();
    if (std::getenv("CD_REG")) { // stage-level NaN localization (audit only, one scan per apply)
        static int shots = 0;
        if (shots < 6) {
            auto scan = [](const double* d, int n, const char* tag) {
                if (!d || n <= 0)
                    return;
                std::vector<double> h(static_cast<std::size_t>(n));
                cudaMemcpy(h.data(), d, static_cast<std::size_t>(n) * sizeof(double), cudaMemcpyDeviceToHost);
                std::size_t nan = 0;
                for (double v : h)
                    if (v != v)
                        ++nan;
                if (nan)
                    std::fprintf(stderr, "[cd-dev] rank %d apply %s: nan=%zu/%d\n", qops_mpi().rank, tag, nan, n);
            };
            scan(im.d_U, im.total_U, "U(stage1)");
            scan(im.d_V, im.total_V, "V(stage2)");
            scan(im.d_sig, im.total_sig, "sigma");
            if (im.total_V > 0) { // map the first V NaN back to its writing G2 entry
                std::vector<double> hv(static_cast<std::size_t>(im.total_V));
                cudaMemcpy(hv.data(), im.d_V, hv.size() * sizeof(double), cudaMemcpyDeviceToHost);
                long pos = -1;
                for (std::size_t e = 0; e < hv.size(); ++e)
                    if (hv[e] != hv[e]) {
                        pos = static_cast<long>(e);
                        break;
                    }
                if (pos >= 0) {
                    int hits = 0;
                    for (const auto& e : im.dbg_g2) {
                        const long lo2 = e.v_off, hi2 = e.v_off + static_cast<long>(e.rows) * e.cols;
                        if (pos >= lo2 && pos < hi2 && hits < 3) {
                            std::fprintf(stderr,
                                         "[cd-dev] rank %d V-NaN@%ld <- G2 rows=%d cols=%d k=%d "
                                         "a_op=%d a_ld=%d psi=%d ctx=%d fam=%d formed=%d ptr=%p\n",
                                         qops_mpi().rank,
                                         pos,
                                         e.rows,
                                         e.cols,
                                         e.k,
                                         e.a_op,
                                         e.a_ld,
                                         e.b_psi,
                                         static_cast<std::size_t>(e.a_op) < im.dbg_ctx.size()
                                             ? im.dbg_ctx[static_cast<std::size_t>(e.a_op)]
                                             : -1,
                                         static_cast<std::size_t>(e.a_op) < im.dbg_fam.size()
                                             ? im.dbg_fam[static_cast<std::size_t>(e.a_op)]
                                             : -1,
                                         static_cast<std::size_t>(e.a_op) < im.dbg_formed.size()
                                             ? im.dbg_formed[static_cast<std::size_t>(e.a_op)]
                                             : -1,
                                         static_cast<std::size_t>(e.a_op) < im.dbg_ptr.size()
                                             ? static_cast<const void*>(im.dbg_ptr[static_cast<std::size_t>(e.a_op)])
                                             : nullptr);
                            ++hits;
                        }
                    }
                }
            }
            ++shots;
        }
    }
    tp = prof ? bsprof_now() : 0.0;
    check_cuda(cudaMemcpy(sig, im.d_sig, im.total_sig * sizeof(double), cudaMemcpyDeviceToHost), "D2H sig");
    check_cuda(cudaStreamSynchronize(0), "apply drain");
    if (prof)
        bsprof_add(BsPhase::D2H, bsprof_now() - tp);
}

void GpuCompBs::apply_dev(const double* d_psi, double* d_sig) {
    Impl& im = *impl_;
    if (im.total_sig == 0)
        return;
    check_cuda(cudaMemcpy(im.d_psi, d_psi, im.total_psi * sizeof(double), cudaMemcpyDeviceToDevice), "D2D psi");
    pipeline_();
    if (qops_cfg().nan_check)
        audit_apply_();
    check_cuda(cudaMemcpy(d_sig, im.d_sig, im.total_sig * sizeof(double), cudaMemcpyDeviceToDevice), "D2D sig");
}

// Name the operands holding non-finite values (nan_check) and stop: a non-finite operand makes every
// σ of the bond wrong, so going on would only bury the first evidence.
void GpuCompBs::report_nonfinite_ops_(const std::vector<int>& bad, const char* when) const {
    const Impl& im = *impl_;
    long n_bad = 0;
    long by_cls[5] = {0, 0, 0, 0, 0};
    long by_fam[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const char* cls_name = "ufdac";
    int first = -1;
    for (std::size_t i = 0; i < bad.size(); ++i)
        if (bad[i]) {
            ++n_bad;
            const char c = im.aud_cls[i];
            for (int k = 0; k < 5; ++k)
                if (cls_name[k] == c)
                    ++by_cls[k];
            ++by_fam[im.aud_fam[i] >= 0 && im.aud_fam[i] < 7 ? im.aud_fam[i] : 7];
            // name a SOURCE first: a formed operand inherits non-finite values from its inputs
            if (first < 0 || (im.aud_cls[static_cast<std::size_t>(first)] == 'f' && c != 'f'))
                first = static_cast<int>(i);
        }
    if (!n_bad)
        return;
    std::fprintf(stderr,
                 "[nan] rank %d %s: %ld of %zu operands non-finite · uploaded %ld · formed %ld · cre/des region %ld · "
                 "A/B region %ld · other resident %ld · by family a/A/B/S/P/Q/H/? %ld/%ld/%ld/%ld/%ld/%ld/%ld/%ld · "
                 "first source op %d (class %c, family %d, %ld doubles at %p)\n",
                 qops_mpi().rank,
                 when,
                 n_bad,
                 bad.size(),
                 by_cls[0],
                 by_cls[1],
                 by_cls[2],
                 by_cls[3],
                 by_cls[4],
                 by_fam[0],
                 by_fam[1],
                 by_fam[2],
                 by_fam[3],
                 by_fam[4],
                 by_fam[5],
                 by_fam[6],
                 by_fam[7],
                 first,
                 im.aud_cls[static_cast<std::size_t>(first)],
                 im.aud_fam[static_cast<std::size_t>(first)],
                 im.aud_len[static_cast<std::size_t>(first)],
                 static_cast<const void*>(im.aud_dev[static_cast<std::size_t>(first)]));
    throw std::runtime_error(std::string("non-finite matvec operands ") + when + " (see the [nan] line)");
}

// After an apply (nan_check): σ finite → nothing. Otherwise locate the first evidence: Ψ, the
// operands, the stage buffers of the last chunk (with the GEMM that wrote the first bad value).
void GpuCompBs::audit_apply_() {
    Impl& im = *impl_;
    ++im.aud_bond_applies;
    check_cuda(cudaDeviceSynchronize(), "nan audit drain");
    if (!nonfinite_slots({im.d_sig}, {im.total_sig})[0])
        return;
    const bool psi_bad = nonfinite_slots({im.d_psi}, {im.total_psi})[0] != 0;
    const std::vector<int> bad_op = nonfinite_slots(im.aud_dev, im.aud_len);
    long n_op = 0;
    for (int b : bad_op)
        n_op += b;
    // the stage buffers hold the LAST chunk only
    const GpuCompBsPlan::Chunk* lc = im.aud_chunks.empty() ? nullptr : &im.aud_chunks.back();
    const long u_used = lc ? lc->u_used : 0, v_used = lc ? lc->v_used : 0;
    auto first_bad = [](const double* d, long n) -> long {
        if (!d || n <= 0)
            return -1;
        std::vector<double> h(static_cast<std::size_t>(n));
        cudaMemcpy(h.data(), d, static_cast<std::size_t>(n) * sizeof(double), cudaMemcpyDeviceToHost);
        for (long e = 0; e < n; ++e)
            if (!std::isfinite(h[static_cast<std::size_t>(e)]))
                return e;
        return -1;
    };
    const long ub = first_bad(im.d_U, u_used), vb = first_bad(im.d_V, v_used);
    std::fprintf(stderr,
                 "[nan] rank %d: non-finite σ at apply %d of this bond · Ψ %s · operands non-finite %ld of %zu · "
                 "last chunk (of %zu): U first bad %ld of %ld · V first bad %ld of %ld\n",
                 qops_mpi().rank,
                 im.aud_bond_applies,
                 psi_bad ? "NON-FINITE" : "finite",
                 n_op,
                 bad_op.size(),
                 im.aud_chunks.size(),
                 ub,
                 u_used,
                 vb,
                 v_used);
    auto name_writer = [&](long pos, bool stage2) {
        if (pos < 0 || !lc)
            return;
        int shown = 0;
        if (!stage2) {
            for (int i = lc->g1_lo; i < lc->g1_hi && shown < 3; ++i) {
                const GpuCompBsPlan::G1& e = im.aud_g1[static_cast<std::size_t>(i)];
                if (pos >= e.u_off && pos < e.u_off + static_cast<long>(e.rows) * e.cols) {
                    std::fprintf(stderr,
                                 "[nan]   U@%ld <- G1 %dx%d k=%d a_off=%d b_op=%d (%c fam %d, operand %s)\n",
                                 pos,
                                 e.rows,
                                 e.cols,
                                 e.k,
                                 e.a_off,
                                 e.b_op,
                                 im.aud_cls[static_cast<std::size_t>(e.b_op)],
                                 im.aud_fam[static_cast<std::size_t>(e.b_op)],
                                 bad_op[static_cast<std::size_t>(e.b_op)] ? "non-finite" : "finite");
                    ++shown;
                }
            }
            return;
        }
        for (int i = lc->g2_lo; i < lc->g2_hi && shown < 3; ++i) {
            const GpuCompBsPlan::G2& e = im.dbg_g2[static_cast<std::size_t>(i)];
            if (pos >= e.v_off && pos < e.v_off + static_cast<long>(e.rows) * e.cols) {
                std::fprintf(stderr,
                             "[nan]   V@%ld <- G2 %dx%d k=%d a_op=%d (%c fam %d, operand %s) b_off=%d from %s\n",
                             pos,
                             e.rows,
                             e.cols,
                             e.k,
                             e.a_op,
                             im.aud_cls[static_cast<std::size_t>(e.a_op)],
                             im.aud_fam[static_cast<std::size_t>(e.a_op)],
                             bad_op[static_cast<std::size_t>(e.a_op)] ? "non-finite" : "finite",
                             e.b_off,
                             e.b_psi ? "Ψ" : "U");
                ++shown;
            }
        }
    };
    name_writer(ub, false);
    name_writer(vb, true);
    if (n_op)
        report_nonfinite_ops_(bad_op, "at the failing apply");
    throw std::runtime_error("non-finite σ from the device matvec (see the [nan] lines)");
}

} // namespace dmrg
