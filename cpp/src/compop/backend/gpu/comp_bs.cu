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

#include "compop/matvec/executor.hpp"
#include "compop/matvec/gemm_dump.hpp"
#include "compop/matvec/schedule.hpp"

#include "compop/backend/device.hpp"
#include "compop/backend/gpu/util.hpp"
#include "compop/backend/gpu_runtime.hpp" // gpu_available()
#include "compop/backend/kernels.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/mpi.hpp" // compop_mpi / compop_node_local_size — rank id and ranks per host
#include "compop/store/residency.hpp"
#include "compop/util/bsprof.hpp"
#include "compop/util/config.hpp"  // compop_cfg — gpu_managed override
#include "compop/util/cprof.hpp"   // prof_level(): the [vram] line prints from level 2
#include "compop/util/rssmark.hpp" // rss_mem_total_mb — the host-memory share the form cache may take

#include "compop/backend/gpu/gather_kernel.cuh"
#include "compop/backend/gpu/port.hpp"
#include "compop/backend/gpu/tile_kernel.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <omp.h>

namespace compop {

// Block-sparse device executor for one bond's complementary-operator matvec — the device form of
// CompMatvec::apply_bs. Ψ/σ and the stage intermediates U/V are packed per (sector,sector) block
// (VRAM ~S× smaller than a flat per-term nterm×M_L×M_R layout). Per apply: colored/scaled O^R GEMMs
// into U, O^L GEMMs into V (for a chain in the other order O^L GEMMs into U and O^R GEMMs into V),
// ζ-reduction into σ. Identity factors are never materialized: an identity-O^R term's stage-2 GEMM
// reads the packed Ψ directly (G2::b_psi) and an identity-O^L term's reduction reads U
// (Red::from_u) — no copy kernels, no U/V space for them. The parity sign is the per-group GEMM
// alpha (cublasDgemmBatched shares one alpha → GEMMs are grouped by sign).
// Validated against CompMatvec::apply_bs_via_plan (CPU replay) / apply_bs.

namespace {

using gather::kRedChunk;
using gather::red_gather_kernel;

// The stage pointers of a columns from those of one: a pointer into [base, base + len) moves to
// base + a · (its offset); one outside it lies in the second buffer base2 (in [base2, base2 + len2)
// when there is a third buffer base3, else in base3) and moves the same way there.
__global__ void widen_ptr_kernel(const double* const* one,
                                 double** wide,
                                 int n,
                                 const double* base,
                                 long len,
                                 const double* base2,
                                 long len2,
                                 const double* base3,
                                 long a) {
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n; q += gridDim.x * blockDim.x) {
        const double* p = one[q];
        const long off = p - base;
        if (!base2 || (off >= 0 && off < len))
            wide[q] = const_cast<double*>(base) + a * off;
        else if (!base3 || (p - base2 >= 0 && p - base2 < len2))
            wide[q] = const_cast<double*>(base2) + a * (p - base2);
        else
            wide[q] = const_cast<double*>(base3) + a * (p - base3);
    }
}

// Between columns in a BlockLayout (a columns, slices of `slice`) and the wide layout of the packed
// blocks (blk_off: the n_blk block offsets and the packed length after them; blk_cols: their
// widths). to_wide: X → wide, else wide → X.
__global__ void wide_copy_kernel(double* X,
                                 double* wide,
                                 const int* blk_off,
                                 const int* blk_cols,
                                 int n_blk,
                                 long a,
                                 long slice,
                                 int to_wide) {
    const long total = a * blk_off[n_blk];
    for (long w = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; w < total;
         w += static_cast<long>(gridDim.x) * blockDim.x) {
        int lo = 0, hi = n_blk - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (a * blk_off[mid] <= w)
                lo = mid;
            else
                hi = mid - 1;
        }
        const long cols = blk_cols[lo];
        const long local = w - a * blk_off[lo];
        const long r = local / (a * cols), rem = local - r * a * cols;
        const long i = rem / cols, c = rem - i * cols;
        const long j = blk_off[lo] + r * cols + c;
        const long x = (j / slice) * a * slice + i * slice + j % slice;
        if (to_wide)
            wide[w] = X[x];
        else
            X[x] = wide[w];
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
    check_gpu(gpu_malloc(&dp, n * sizeof(double*), MemTag::Probe), "nan audit ptrs");
    check_gpu(gpu_malloc(&dl, n * sizeof(long), MemTag::Probe), "nan audit lens");
    check_gpu(gpu_malloc(&df, n * sizeof(int), MemTag::Probe), "nan audit flags");
    check_gpu(cudaMemcpy(dp, ptr.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "nan audit H2D");
    check_gpu(cudaMemcpy(dl, len.data(), n * sizeof(long), cudaMemcpyHostToDevice), "nan audit H2D");
    check_gpu(cudaMemset(df, 0, n * sizeof(int)), "nan audit zero");
    nonfinite_kernel<<<dim3(static_cast<unsigned>(n), 8), 256>>>(dp, dl, n, df);
    check_gpu(cudaGetLastError(), "nan audit kernel");
    check_gpu(cudaMemcpy(flags.data(), df, n * sizeof(int), cudaMemcpyDeviceToHost), "nan audit D2H");
    gpu_free(dp);
    gpu_free(dl);
    gpu_free(df);
    return flags;
}

// Zero the formed operand slots in one launch (one block per slot) instead of one memset call per
// slot.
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

// Device forming, grouped: one output block per grid.x (element tiles over grid.y), sequential
// register accumulation over its [clo,chi) contributions, then one write. A per-contribution
// atomicAdd kernel would serialize exactly where a comp-op's ~K² contributions hit the same
// elements — with per-apply (rolling) forming that serialization dominates the kernel time.
// Write semantics: entry-carrying outputs need no pre-zeroing; zero-contribution
// outputs are covered by zero_kernel (resident) / the window memset (rolling).
// tr[j] ⇒ the output is rows×cols row-major and src[j] holds its transpose (cols×rows).
// A class entry (cnt[j] > 0) sums cnt[j] members, member m at src[j] + m · stride[j] with the weight
// wv[j][m]; cnt null: none.
__device__ inline double form_entry(int j,
                                    const double* const* src,
                                    const double* w,
                                    const int* tr,
                                    const int* cnt,
                                    const long* stride,
                                    const double* const* wv,
                                    int k_plain,
                                    int k_tr) {
    const double* s = src[j];
    const long k = tr[j] ? k_tr : k_plain;
    if (cnt && cnt[j] > 0) {
        const double* wm = wv[j];
        const long st = stride[j];
        double a = 0.0;
        for (int m = 0; m < cnt[j]; ++m)
            a += wm[m] * s[m * st + k];
        return w[j] * a;
    }
    return w[j] * s[k];
}

__global__ void form_grouped_kernel(double* const* dst,
                                    const int* elems,
                                    const int* rows,
                                    const int* cols,
                                    const int* clo,
                                    const int* chi,
                                    const double* const* src,
                                    const double* w,
                                    const int* tr,
                                    const int* cnt,
                                    const long* stride,
                                    const double* const* wv,
                                    int nout,
                                    int accumulate) {
    const int o = blockIdx.x;
    if (o >= nout)
        return;
    const int n = elems[o], rw = rows[o], cl = cols[o], lo = clo[o], hi = chi[o];
    double* d = dst[o];
    if (rw > 0 && cl > 0 && static_cast<long>(rw) * cl == n) {
        // Iterate (row, column) instead of a flat index: the transposed source needs r and c, and
        // deriving them from a flat index costs an integer division and modulo per element (the
        // device emulates both). Rows over grid.y, columns over the threads (coalesced).
        for (int r = blockIdx.y; r < rw; r += gridDim.y)
            for (int c = threadIdx.x; c < cl; c += blockDim.x) {
                const int e = r * cl + c;
                double acc = 0.0;
                for (int j = lo; j < hi; ++j)
                    acc += form_entry(j, src, w, tr, cnt, stride, wv, e, c * rw + r);
                d[e] = accumulate ? d[e] + acc : acc;
            }
        return;
    }
    for (int e = blockIdx.y * blockDim.x + threadIdx.x; e < n; e += gridDim.y * blockDim.x) {
        double acc = 0.0;
        const int r = cl > 0 ? e / cl : 0, c = cl > 0 ? e % cl : 0;
        for (int j = lo; j < hi; ++j)
            acc += form_entry(j, src, w, tr, cnt, stride, wv, e, c * rw + r);
        d[e] = accumulate ? d[e] + acc : acc;
    }
}

// The cuBLAS arguments of a schedule run (one batched GEMM over the run's pointer-array range):
// C = sgn · X · op(O), or C = sgn · op(O) · X when the stored operand O is the left factor
// (op_left). X is the packed Ψ or a U slot. The operands are row-major, so the column-major call
// swaps A and B.
struct GemmArgs {
    cublasOperation_t opA, opB;
    int lda, ldb, ldc;
};
// a columns (the wide layout): X · op(O) has a times the rows, op(O) · X a times the columns and
// the leading dimensions of X and C.
GemmArgs gemm_args(const GemmRun& r, int a = 1) {
    if (!r.op_left)
        return {CUBLAS_OP_N, r.trans ? CUBLAS_OP_T : CUBLAS_OP_N, r.x_ld, r.op_ld, r.n};
    return {r.trans ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, r.op_ld, r.x_ld * a, r.n * a};
}

// Concurrent-GEMM streams: batched GEMMs on several streams (at
// small batchCounts/block sizes a single stream leaves the device underfilled between launches).
// One cuBLAS handle per stream: a shared handle's workspace must not be used from concurrent
// streams. Lazy init, process lifetime; any failure → sequential fallback (default stream/handle).
struct GemmStreams {
    static constexpr int N = 4;
    cudaStream_t str[N] = {};
    cublasHandle_t hb[N] = {};
    cudaEvent_t ev[N] = {};
    cudaEvent_t fork_ev = nullptr;
    // The stream a GEMM stage is captured on (matvec_graph).
    cudaStream_t cap = nullptr;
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
        ok = ok && cudaEventCreateWithFlags(&fork_ev, cudaEventDisableTiming) == cudaSuccess
             && cudaStreamCreateWithFlags(&cap, cudaStreamNonBlocking) == cudaSuccess;
        if (!ok)
            cudaGetLastError();
        return ok;
    }
};
GemmStreams g_gs;

// Device-buffer pool of the matvec. One GpuExecutor is alive at a time, so the buffers are
// process-global and reused across bonds; the executor borrows the pointers and frees nothing.
// Slots: 0 d_op, 1 Ψ, 2 U, 3 V, 4 σ, 5-7 reduction descriptors, 8-11 pointer arrays of the wide
// layout, 12 the block table of the wide layout, 13 the reduction windows, 14, 15 and 29 the pre-sum
// descriptors, 16-18 and 19-21 the stage-1 and stage-2 pointer arrays, 22 the rolling window, 23-27
// forming descriptors, 28 the zero list, 32-33 the class entries of the forming.
struct PoolSlot {
    void* p = nullptr;
    std::size_t cap = 0;
};
PoolSlot g_pool[34];
// Cumulative operand bytes uploaded by the executor constructors.
double g_comp_upload = 0.0;
// Persistent pinned staging pair for the d_op upload (process lifetime, like the pool): fill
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
                gpu_free_host(p[b]);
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
            if (gpu_malloc_host(&p[b], doubles * sizeof(double), MemTag::Staging) != cudaSuccess) {
                cudaGetLastError();
                if (b == 1) {
                    gpu_free_host(p[0]);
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
// The grow-only d_op slot (slot 0) reserve in bytes — the running max d_op size. Tracked separately
// from g_pool[0].cap so it survives gpu_bs_release_matvec_buffers() (which frees the buffers between the
// matvec and the grow to share VRAM): the U/V-budget reservation (make_device_plan) must still see
// the largest d_op even when the buffer is momentarily freed, else U/V is over-budgeted → OOM at high D.
std::size_t g_dop_reserve = 0;
std::size_t g_vram_peak = 0; // peak of (total − free) device bytes from cudaMemGetInfo; includes the
                             // CUDA context and the library handles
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
// The ledger tag of a pool slot: the operator pool (slot 0), the rolling window (slot 22) or the
// matvec work buffers.
MemTag pool_tag(int slot) {
    return slot == 0 ? MemTag::OpPool : (slot == 22 ? MemTag::FormWindow : MemTag::MatvecWork);
}
void* pool_get(int slot, std::size_t bytes) { // grow-only: d_op (slot 0), Ψ/σ, descriptors
    PoolSlot& s = g_pool[slot];
    if (slot == 0 && bytes > g_dop_reserve)
        g_dop_reserve = bytes; // running max d_op (survives release)
    if (bytes > s.cap) {
        gpu_free(s.p); // a null pointer is a no-op
        check_gpu(gpu_malloc(&s.p, bytes, pool_tag(slot)), "pool cudaMalloc");
        s.cap = bytes;
        pool_track_peak();
    }
    return s.p;
}
// Exact-fit (grows and shrinks): for the U/V stage buffers only. They must track the per-bond
// reserve-aware budget, not retain a peak — the budget reserves the (grow-only) d_op slot, so as d_op
// grows over the sweeps the U/V budget shrinks and these buffers must shrink with it to keep
// d_op + U + V ≤ VRAM (a retained U/V peak from an early low-d_op bond would overrun the card).
// Reallocs only when the size actually changes (cheap: 2 slots; stable once the basis converges).
void* pool_get_shrink(int slot, std::size_t bytes) {
    PoolSlot& s = g_pool[slot];
    if (bytes != s.cap) {
        gpu_free(s.p);
        s.p = nullptr;
        s.cap = 0;
        if (bytes) {
            check_gpu(gpu_malloc(&s.p, bytes, pool_tag(slot)), "pool cudaMalloc");
            s.cap = bytes;
            pool_track_peak();
        }
    }
    return s.p;
}

double* pool_doubles(int slot, std::size_t n) {
    return static_cast<double*>(pool_get(slot, n * sizeof(double)));
}
int* pool_ints(int slot, std::size_t n) {
    return static_cast<int*>(pool_get(slot, n * sizeof(int)));
}
void upload_ints(int* d, const std::vector<int>& v) {
    if (!v.empty())
        check_gpu(cudaMemcpy(d, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D int");
}
void upload_doubles(double* d, const std::vector<double>& v) {
    if (!v.empty())
        check_gpu(cudaMemcpy(d, v.data(), v.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D double");
}

// Managed (unified) buffer for d_op, used only when the bond does not fit as plain device memory
// (see upload). The driver keeps managed pages on the device while they fit and pages them when
// they do not. The operators are read-only during the solve, so the buffer is advised read-mostly
// with the device as preferred location. Grow-only; cudaFree releases it.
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
        gpu_free(g_managed_op);
        check_gpu(gpu_malloc_managed(&g_managed_op, bytes, MemTag::OpPool), "cudaMallocManaged d_op");
        g_managed_op_cap = bytes;
        int dev = 0;
        cudaGetDevice(&dev);
        advise_on_device(g_managed_op, bytes, cudaMemAdviseSetReadMostly, dev);
        advise_on_device(g_managed_op, bytes, cudaMemAdviseSetPreferredLocation, dev);
        cudaGetLastError(); // the hints are optional: clear the error
    }
    return g_managed_op;
}
void managed_op_release() { // drop the managed buffer when a bond reverts to plain d_op (no double-hold)
    if (g_managed_op) {
        gpu_free(g_managed_op);
        g_managed_op = nullptr;
        g_managed_op_cap = 0;
    }
}
void pool_release(int slot) { // drop a plain pool slot when a bond switches to managed d_op
    PoolSlot& s = g_pool[slot];
    if (s.p) {
        gpu_free(s.p);
        s.p = nullptr;
        s.cap = 0;
    }
}

// The free device memory at the first query of the process, which comes before any pool
// allocation; 0 without a device. Budgets are taken against this baseline and not against the live
// figure: the pool is reused across bonds, so a bond's whole footprint has to fit the baseline, and
// the live figure would subtract what the pool itself holds.
bool g_clean_free_done = false;
std::size_t clean_free_bytes() {
    static std::size_t free_cached = 0;
    if (!g_clean_free_done) {
        g_clean_free_done = true;
        cudaFree(nullptr); // force primary-context init so cudaMemGetInfo accounts for it
        std::size_t freeB = 0, totB = 0;
        if (cudaMemGetInfo(&freeB, &totB) == cudaSuccess)
            free_cached = freeB;
    }
    return free_cached;
}

} // namespace

// Peak device memory of the process, for the sweep summary and the Python accessors.
std::size_t gpu_bs_pool_peak_bytes() {
    return g_pool_peak;
}
std::size_t gpu_bs_vram_peak_bytes() {
    return g_vram_peak;
}
std::size_t gpu_bs_op_peak_bytes() {
    return g_dop_reserve;
} // running max d_op (resident operator pool)

// The baseline free device memory, for the [vram] line and the memory queries.
std::size_t gpu_bs_clean_free_bytes() {
    return clean_free_bytes();
}
std::size_t gpu_bs_clean_free_known() {
    return g_clean_free_done ? clean_free_bytes() : 0;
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
// Current d_op pool-slot capacity in doubles (grow-only running max of op_tot). make_device_plan
// reserves this — not just the current bond's d_op — so the U/V budget leaves room for the largest
// d_op the grow-only slot will hold (d_op grows over the sweeps as the basis converges). 0 = slot empty.
std::size_t gpu_bs_dop_slot_doubles() {
    return g_dop_reserve / sizeof(double);
}
// Contract in matvec/executor.hpp; 0 before the first upload.
std::size_t gpu_bs_upload_pair_bytes() {
    return 2 * g_pin.cap * sizeof(double);
}

// Free the matvec device-buffer pool (g_pool slots + the managed d_op) but keep the d_op reserve
// (g_dop_reserve) for the U/V budget. Called at the start of the GPU grow: the matvec is done for this
// bond and the grow's resident-executor pool needs the VRAM — so the two phases share device memory
// (peak VRAM ≈ max(matvec, grow) ≈ operators+U/V, not their sum). Each pool slot re-allocs lazily on the
// next bond's matvec (pool_get reallocs when bytes>cap, and cap is now 0). Safe: exactly one GpuExecutor
// is alive per bond and it is not applied during the grow (its borrowed pointers are rebuilt next bond).
void gpu_bs_release_matvec_buffers() {
    for (PoolSlot& s : g_pool) {
        if (s.p)
            gpu_free(s.p);
        s.p = nullptr;
        s.cap = 0;
    }
    managed_op_release(); // frees g_managed_op + zeros g_managed_op_cap
}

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

// Matvec kernel split (see matvec/executor.hpp): what the apply's "kern" bucket is made of, plus how
// often each kernel class launches -- the chunk count per apply is the lever the VRAM budget
// pulls, and this split says which class actually pays for it.
namespace {
double g_mv_kern[2] = {0, 0};
long g_mv_cnt[4] = {0, 0, 0, 0};
} // namespace
void gpu_mv_kern_split(double out[2], long cnt[4]) {
    out[0] = g_mv_kern[0];
    out[1] = g_mv_kern[1];
    for (int i = 0; i < 4; ++i)
        cnt[i] = g_mv_cnt[i];
}

namespace {
// Where each plan operand lives on the device, decided by the operand resolution. The upload,
// the forming, the region policy and the binding read it.
struct OperandRoutes {
    static constexpr std::size_t npos = static_cast<std::size_t>(-1);
    const MatvecPlan* plan = nullptr;
    std::vector<std::size_t> opoff;     // d_op offset (uploaded, constructor-formed, region copies)
    std::vector<const double*> ctx_ptr; // resident device address read in place, or null
    std::vector<const double*> dev;     // the device address of every operand (after the upload)
    // op_tr[i]: the resolved slot stores block i transposed — a des key riding on its cre slot in
    // the hydrated cre/des region (GpuBondCtx::register_resident). Every consumer of a stored
    // operand carries its own transpose flag, so the storage orientation is XORed into it and the
    // operand's leading dimension becomes the other of its two dims (the invariant
    // ld == (trans ? k : cols) for stage 1, ld == (trans ? rows : k) for stage 2 makes that
    // derivable from the entry itself).
    std::vector<char> op_tr;
    // cre/des-region hits are copied into d_op (D2D after the host uploads) instead of referenced
    // when the region is handed to this bond's Davidson (COMPOP_CD_RELEASE): the plan then holds
    // no live pointer into it. The rank's stored cre/des slice is small (its 1-index term share).
    std::vector<char> cd_copy;
    std::vector<std::pair<std::size_t, const double*>> cd_copies; // (operand, region address) per copy
    // The operands a σ-GEMM reads in every apply. The others are forming sources: with the formed
    // set resident they are read once, by the constructor's forming, before any region goes — so a
    // region that is released only needs copies of its term operands.
    std::vector<char> term_op;
    std::vector<std::size_t> s_src; // streamed operand: its cre-prefix offset (npos: not streamed)
    // [vram-ledger] route of each operand: 0 uploaded, 1 formed, 2 cre/des region, 3 the bond's
    // context chain, 4 the A/B region
    std::vector<signed char> route;
    std::size_t op_tot = 0; // d_op doubles
    CdRegionFate cd_fate;
    bool cd_armed = false, cd_release = false;

    bool is_formed(std::size_t i) const { return i < plan->op_formed.size() && plan->op_formed[i]; }
    bool streamed(int op) const { return s_src[static_cast<std::size_t>(op)] != npos; }
    bool read_after_forming(std::size_t i) const { return term_op[i] != 0 || !plan->form_resident; }
};
} // namespace

struct GpuExecutor::Impl {
    int total_psi = 0, total_sig = 0;
    long total_U = 0, total_V = 0;
    // Pinned-host copy of the rolling window (config form_cache_bytes). The formed comp-op set is
    // a function of the bond only — it does not depend on Ψ — so re-forming it inside every apply
    // is repeated work. The first apply keeps each chunk's window in host memory and the later
    // ones copy it back over the link, which is the same trade as holding the set resident except
    // that the memory is host memory. Chunks that did not fit the budget keep re-forming.
    double* h_cache = nullptr;
    std::size_t cache_cap = 0;
    std::vector<long> cache_off; // per chunk: offset into h_cache, or -1 (not cached)
    bool cache_filled = false;

    // Columns per apply: Ψ, σ, U and V are held kcap times, and the stage pointer arrays of a > 1
    // columns are derived from those of one (bound_a: the count they hold).
    int kcap = 1, bound_a = 1;
    // The GEMM stages as CUDA graphs (matvec_graph): per chunk the stage-1 and stage-2 graph of
    // graph_a columns, null until captured.
    std::vector<cudaGraphExec_t> graphs;
    // The column count of the graphs and the applies with it so far.
    int graph_a = 0, graph_applies = 0;
    // Whether the executor has applied at all.
    bool applied = false;
    // Whether a capture failed: the stages run as direct calls for the rest of the executor's life.
    bool graph_off = false;
    void drop_graphs() {
        for (cudaGraphExec_t& g : graphs)
            if (g) {
                cudaGraphExecDestroy(g);
                g = nullptr;
            }
    }
    const double **d_A1w = nullptr, **d_B2w = nullptr;
    double **d_C1w = nullptr, **d_C2w = nullptr;
    int* d_blk = nullptr; // the packed blocks: offsets (and the length after them), then widths
    int n_blk = 0;
    std::vector<int> h_blk_off, h_blk_cols; // the same on the host (block applies from the host)
    int n_g1 = 0, n_g2 = 0;

    double* d_op = nullptr;
    double* d_psi = nullptr;
    double* d_U = nullptr;
    double* d_V = nullptr;
    double* d_sig = nullptr;
    // ζ-reduction in gather form: per-entry (v_off, ζ) permuted into group order (v_off < 0 =
    // U-backed, ~offset); per group (= one σ block per chunk) the packed
    // [σ-offset | len | entry-lo | entry-hi] descriptors.
    int* d_red_voff = nullptr;
    double* d_red_zeta = nullptr;
    int* d_rg_soff = nullptr;
    int* d_rg_len = nullptr;
    int* d_rg_cpre = nullptr; // per-group chunk prefix (the reduction kernel's work map)
    // Per group its rectangle of the σ block (ReduceRun: cols, r0, c0, rc).
    int* d_rg_rect = nullptr;
    // Per entry its σ window (first row, first column, rows, cols).
    int* d_red_win = nullptr;
    std::vector<MatvecPlan::G2> dbg_g2; // nan_check audit: V-NaN back-mapping
    std::vector<int> h_rg_cpre;         // host copy — the launch needs the chunk count of its range
    // Σ over the reduction runs of elements × entries (one apply).
    double red_pairs = 0.0;
    // nan_check audit: every operand's device address and size, its class and family, the stage
    // descriptors (to name the GEMM behind a non-finite U/V value) and the chunk entry ranges.
    std::vector<const double*> aud_dev;
    std::vector<long> aud_len;
    std::vector<char>
        aud_cls; // 'u' uploaded · 'f' formed · 'd' cre/des region copy · 'a' A/B region · 'c' other context
    std::vector<signed char> aud_fam;
    std::vector<MatvecPlan::G1> aud_g1;
    std::vector<MatvecPlan::Chunk> aud_chunks;
    int aud_bond_applies = 0;
    int* d_rg_elo = nullptr;
    int* d_rg_ehi = nullptr;
    // The pre-sums in the same gather form: per entry (source, ζ), the source ≥ 0 a Ψ offset and
    // < 0 a U offset (~offset); per group (one pre-sum slot of V per chunk) its descriptors.
    int* d_pre_voff = nullptr;
    double* d_pre_zeta = nullptr;
    int *d_pg_soff = nullptr, *d_pg_len = nullptr, *d_pg_elo = nullptr, *d_pg_ehi = nullptr, *d_pg_cpre = nullptr,
        *d_pg_nt = nullptr;
    std::vector<int> h_pg_cpre;
    // The fused stages (matvec_fused; one column per apply, no reduction windows): per chunk the tile
    // program of stage 1 (one block per U slot, its writers in colour order) and of stage 2 straight
    // into σ (one block per σ block: every product of a V block the chunk reduces into it, with the
    // reduction's weight, in plan order, then the reductions of U slots and pre-sum slots as additions),
    // bound from the plan's entries. The tiles of chunk c are [f1[c], f2[c]) and [f2[c], f1[c + 1]) of
    // d_ft; their products index d_fp. batched: the batched issue (not fused, or more than one column),
    // which needs the GEMM runs, the σ reduction descriptors and the pointer arrays.
    bool fused = false, batched = true;
    tile::Tile* d_ft = nullptr;
    tile::Prod* d_fp = nullptr;
    std::vector<int> f1, f2;

    // The schedule pipeline runs (its entry orders dropped once bound) and the stage pointer
    // arrays bound to it, in run order.
    ExecSchedule run_schedule;
    const double **d_A1 = nullptr, **d_B1 = nullptr;
    double** d_C1 = nullptr;
    const double **d_A2 = nullptr, **d_B2 = nullptr;
    double** d_C2 = nullptr;

    // Forming descriptors: contribution arrays (src/w/tr) + output-grouped arrays for
    // form_grouped_kernel. Resident mode: one launch in the ctor over the constructor groups
    // (dst = d_op slots). Rolling mode: the schedule's per-chunk runs, at fg_base + their run
    // index, launched inside every apply (dst = window offsets).
    double* d_win = nullptr;
    const double** d_cf_src = nullptr;
    double* d_cf_w = nullptr;
    int* d_cf_tr = nullptr;
    // the class entries: per entry the member count (0: a plain entry), stride and weights
    int* d_cf_cnt = nullptr;
    long* d_cf_stride = nullptr;
    const double** d_cf_wv = nullptr;
    double** d_fg_dst = nullptr;
    int fg_base = 0;           // the constructor forming groups come first
    int* d_fg_elems = nullptr; // segments of one packed pool slot: [elems|rows|cols|clo|chi]
    int* d_fg_rows = nullptr;
    int fg_max_rows = 1; // tallest forming group — sizes the kernel's row parallelism
    int* d_fg_cols = nullptr;
    int* d_fg_clo = nullptr;
    int* d_fg_chi = nullptr;
    // Streamed cre/des region (compop_cd_stream_run): what the ctor left to the slices. Term operands
    // land in their d_op slots by device copy and forming contributions accumulate into the formed
    // slots.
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

    double plan_flops = 0.0; // Σ 2·m·n·k over the plan's real GEMMs (per apply; TFLOPS counter)
    // COMPOP_GEMM_DUMP: this executor's dump file.
    std::string dump_path;
    // What the applies measured, appended to the dump file at the end.
    GemmDump::Meas dump_meas;
    double fam_flops[8] = {};                      // plan_flops by operand family (profiling >= 3)
    std::vector<std::pair<int, double>> key_flops; // plan_flops by term key (COMPOP_COST_DUMP)

    // Buffers are borrowed from g_pool (reused across bonds). The pinned window cache is this
    // executor's own.
    ~Impl() {
        if (h_cache)
            gpu_free_host(h_cache);
        g_cd_referenced = false;
        if (!dump_path.empty())
            gemm_dump_measured(dump_path, dump_meas);
    }

    // The constructor phases, in order.
    void init(const MatvecPlan& plan);
    OperandRoutes resolve(const MatvecPlan& plan, const GpuBondCtx* op_ctx, bool quiet = false);
    void upload(const MatvecPlan& plan, OperandRoutes& r);
    // stages: with the GEMM, σ reduction and pre-sum runs (GemmScheduler::schedule).
    ExecSchedule schedule(const MatvecPlan& plan, const OperandRoutes& r, bool stages) const;
    void form(const MatvecPlan& plan, const OperandRoutes& r, const ExecSchedule& sched);
    void release_regions(const MatvecPlan& plan, const OperandRoutes& r) const;
    void alloc_buffers(const MatvecPlan& plan, const ExecSchedule& sched);
    void bind(const MatvecPlan& plan, const OperandRoutes& r, ExecSchedule sched);
};

// The constructor runs the phases in order: operand resolution, upload, the schedule, device
// forming, the region and park policy, the buffers, and the binding of the schedule to the
// device addresses. Every sync point of a phase stays inside it.
namespace {

// How the executor stores the plan's operands (the schedule's keys read it).
OperandStorage storage_of(const MatvecPlan& plan, const OperandRoutes& r) {
    OperandStorage storage;
    storage.transposed = r.op_tr;
    storage.streamed.assign(plan.ops.size(), 0);
    for (std::size_t i = 0; i < plan.ops.size(); ++i)
        storage.streamed[i] = r.streamed(static_cast<int>(i));
    return storage;
}

// Whether a reduction of the plan adds into a window of its σ block (the matvec by cells).
bool red_windows(const MatvecPlan& plan) {
    return std::any_of(plan.red.begin(), plan.red.end(), [](const MatvecPlan::Red& e) { return e.s_rows > 0; });
}

} // namespace

GpuExecutor::GpuExecutor(const MatvecPlan& plan, const GpuBondCtx* op_ctx, int kcap) : impl_(new Impl) {
    if (!gpu_available())
        throw std::runtime_error("GpuExecutor: no CUDA device");
    const bool prof = bsprof_on();
    const double t_ctor0 = prof ? bsprof_now() : 0.0;
    Impl& im = *impl_;
    im.kcap = plan.sub_blocks ? 1 : std::max(1, kcap); // row ranges of blocks: one column per apply
    im.init(plan);
    OperandRoutes r = im.resolve(plan, op_ctx);
    const double t_up0 = prof ? bsprof_now() : 0.0;
    if (prof)
        cprof_add("mvctor/resolve", t_up0 - t_ctor0);
    im.upload(plan, r);
    const double t_sched0 = prof ? bsprof_now() : 0.0;
    if (prof)
        cprof_add("mvctor/upload", t_sched0 - t_up0);
    // The fused stages serve applies of one column; with more columns the batched issue runs.
    im.fused = fused_issue(plan);
    im.batched = !im.fused || im.kcap > 1;
    im.dump_path = gemm_dump_target();
    ExecSchedule sched = [&] {
        CProfScope _s("mvctor/schedule");
        return im.schedule(plan, r, im.batched || !im.dump_path.empty());
    }();
    if (!im.dump_path.empty()) {
        GemmDumpRoutes routes;
        routes.route.assign(r.route.begin(), r.route.end());
        routes.transposed.assign(r.op_tr.begin(), r.op_tr.end());
        gemm_dump_write(im.dump_path, plan, sched, routes, GemmStreams::N, im.kcap);
    }
    const double t_form0 = prof ? bsprof_now() : 0.0;
    im.form(plan, r, sched);
    const double t_form1 = prof ? bsprof_now() : 0.0;
    if (prof)
        bsprof_add(BsPhase::CtorForm, t_form1 - t_form0);
    if (compop_cfg().nan_check) { // every operand of this bond, after the forming (rolling windows excepted)
        check_gpu(cudaDeviceSynchronize(), "nan audit drain");
        std::vector<const double*> p = im.aud_dev;
        for (std::size_t i = 0; i < p.size(); ++i)
            if (im.aud_cls[i] == 'f' && !plan.form_resident && plan.op_formed[i] != 2)
                p[i] = nullptr; // lives in the per-chunk window, formed inside every apply
        const std::vector<int> bad = nonfinite_slots(p, im.aud_len);
        report_nonfinite_ops(bad, "after the bond's forming");
    }
    const double t_rel0 = prof ? bsprof_now() : 0.0;
    im.release_regions(plan, r);
    const double t_buf0 = prof ? bsprof_now() : 0.0;
    im.alloc_buffers(plan, sched);
    const double t_bind0 = prof ? bsprof_now() : 0.0;
    if (prof) {
        cprof_add("mvctor/release", t_buf0 - t_rel0);
        cprof_add("mvctor/buffers", t_bind0 - t_buf0);
    }
    im.bind(plan, r, std::move(sched));
    if (prof) { // the schedule and the binding are the grouping; the forming is timed apart
        const double t_end = bsprof_now();
        bsprof_add(BsPhase::CtorAlloc, (t_bind0 - t_ctor0) - (t_form1 - t_sched0));
        bsprof_add(BsPhase::CtorGroup, (t_end - t_bind0) + (t_form0 - t_sched0));
    }
}

namespace {

// Bytes of the pinned cache of the rolling window: an explicit byte count, or a conservative share
// of this rank's slice of the machine's memory. The cache is held while the rest of the working set
// still grows with the bond dimension, so the share is taken from the total (a fraction of what is
// momentarily available would grow with how early it is asked).
std::size_t form_cache_budget() {
    const long cfg = compop_cfg().form_cache_bytes;
    if (cfg >= 0)
        return static_cast<std::size_t>(cfg);
    const double tot_mb = rss_mem_total_mb();
    const int per_host = std::max(1, compop_node_local_size());
    return tot_mb > 0 ? static_cast<std::size_t>(tot_mb / per_host / 8.0) * 1048576ull : (std::size_t{8} << 30);
}

} // namespace

std::size_t GpuExecutor::form_cache_doubles(const MatvecPlan& plan) {
    if (plan.form_resident)
        return 0;
    const std::size_t budget = form_cache_budget();
    std::size_t need = 0;
    for (const MatvecPlan::Chunk& c : plan.chunks) {
        const std::size_t w = static_cast<std::size_t>(c.win_doubles);
        if (w && (need + w) * sizeof(double) <= budget)
            need += w;
    }
    return need;
}

std::size_t GpuExecutor::op_doubles(const MatvecPlan& plan, const GpuBondCtx* op_ctx) {
    const bool referenced = g_cd_referenced; // a scratch Impl must not clear the live executor's mark
    std::size_t n = 0;
    {
        Impl im;
        n = im.resolve(plan, op_ctx, /*quiet=*/true).op_tot;
    }
    g_cd_referenced = referenced;
    return n;
}

bool GpuExecutor::fused_issue(const MatvecPlan& plan) {
    return compop_cfg().matvec_fused != 0 && !red_windows(plan);
}

std::size_t GpuExecutor::tile_program_bytes(const MatvecPlan& plan) {
    // Per chunk, stage 1: a block per U slot, a product per entry with depth; stage 2: a block per σ
    // block, per reduction a product per stage-2 entry that writes its V slot, else an addition.
    long tiles = 0, prods = 0;
#pragma omp parallel for schedule(dynamic) reduction(+ : tiles, prods)
    for (long c = 0; c < static_cast<long>(plan.chunks.size()); ++c) {
        const MatvecPlan::Chunk& ck = plan.chunks[static_cast<std::size_t>(c)];
        std::vector<std::pair<long, long>> blk; // (output offset, its tiles)
        const auto blocks = [&blk] {
            std::sort(blk.begin(), blk.end());
            long n = 0;
            for (std::size_t i = 0; i < blk.size(); ++i)
                if (i + 1 == blk.size() || blk[i + 1].first != blk[i].first)
                    n += blk[i].second; // the largest of an offset's shapes
            blk.clear();
            return n;
        };
        for (int i = ck.g1_lo; i < ck.g1_hi; ++i) {
            const MatvecPlan::G1& e = plan.g1[static_cast<std::size_t>(i)];
            prods += e.k > 0 ? 1 : 0;
            blk.push_back({e.u_off, tile::tile_count(e.rows, e.cols)});
        }
        tiles += blocks();
        std::vector<long> written;
        for (int i = ck.g2_lo; i < ck.g2_hi; ++i)
            written.push_back(plan.g2[static_cast<std::size_t>(i)].v_off);
        std::sort(written.begin(), written.end());
        for (int i = ck.red_lo; i < ck.red_hi; ++i) {
            const MatvecPlan::Red& e = plan.red[static_cast<std::size_t>(i)];
            const auto [lo, hi] = std::equal_range(written.begin(), written.end(), e.v_off);
            prods += e.from_u ? 1 : std::max<long>(hi - lo, 1);
            blk.push_back({e.s_off, tile::tile_count(e.rows, e.cols)});
        }
        tiles += blocks();
    }
    return static_cast<std::size_t>(std::max(tiles, 1L)) * sizeof(tile::Tile)
           + static_cast<std::size_t>(std::max(prods, 1L)) * sizeof(tile::Prod);
}

void GpuExecutor::Impl::init(const MatvecPlan& plan) {
    Impl& im = *this;
    im.total_psi = plan.total_psi;
    im.total_U = plan.total_U;
    im.total_V = plan.total_V;
    im.total_sig = plan.total_sig;
    // The reduction descriptors hold 32-bit offsets into U, V and σ: a longer buffer would wrap
    // into out-of-bounds device writes.
    if (plan.total_U > std::numeric_limits<int>::max() || plan.total_V > std::numeric_limits<int>::max())
        throw std::runtime_error("GpuExecutor: a U/V chunk extent passes the 32-bit offsets of the reduction "
                                 "descriptors (U "
                                 + std::to_string(plan.total_U) + ", V " + std::to_string(plan.total_V) + " doubles)");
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
}

OperandRoutes GpuExecutor::Impl::resolve(const MatvecPlan& plan, const GpuBondCtx* op_ctx, bool quiet) {
    // 64-bit offsets into d_op: r.op_tot, the total operator doubles, passes INT_MAX (2^31 doubles ≈
    // 17 GB) at large bond dimension, so the offsets are size_t. Individual operand sizes (one
    // sector block) are small.
    // A block is formed in d_op (op_formed[i]: a d_op slot filled by the forming pass, not uploaded),
    // referenced at its resident device address (ctx_ptr; no d_op space, no upload) or uploaded (the
    // default; concatenated into d_op). Forming inputs are ordinary uploaded blocks. Formed blocks are
    // never referenced (they live in this bond's d_op).
    Impl& im = *this;
    OperandRoutes r;
    const std::size_t n = plan.ops.size();
    r.plan = &plan;
    r.opoff.assign(n, 0);
    r.ctx_ptr.assign(n, nullptr);
    r.op_tr.assign(n, 0);
    r.cd_copy.assign(n, 0);
    // The region is handed to the Davidson (see config.hpp cd_release) when forced, when the plan
    // armed it, or when it is a large slice of the card — decided here, before resolution: only a
    // region that goes away needs its operands copied; a kept region is referenced like any
    // resident set. Rank-uniform: the policy is config, the region's size the rank-uniform union
    // layout and the arming a rank-uniform plan decision.
    r.cd_fate = cd_region_fate();
    r.cd_armed = gpu_bs_cd_release_armed();
    r.cd_release = r.cd_fate.release(r.cd_armed);
    // A des key resolves to its cre slot (transposed): both share one d_op copy.
    std::unordered_map<const double*, std::size_t> cd_slot;
    r.term_op.assign(n, 0);
    for (const MatvecPlan::G1& e : plan.g1)
        r.term_op[static_cast<std::size_t>(e.b_op)] = 1;
    for (const MatvecPlan::G2& e : plan.g2)
        r.term_op[static_cast<std::size_t>(e.a_op)] = 1;
    r.s_src.assign(n, OperandRoutes::npos);
    std::unordered_map<std::size_t, std::size_t> s_slot; // streamed term operand: prefix offset → d_op slot
    r.route.assign(n, 0);
    // The cre/des region resolves before the context chain: a chained ctx falls through to the
    // same region, and a hit must take the copy route above all reference routes.
    const OperandResolver resolver(op_ctx);
    // the sites first, in parallel (the context chain uploaded once, the lookups then only read); an operand
    // whose lookup throws is looked up again below, where it throws in order
    if (op_ctx)
        op_ctx->ensure_chain_uploaded();
    std::vector<OperandLoc> locs(n);
    std::vector<char> failed(n, 0);
#pragma omp parallel for schedule(dynamic, 1024)
    for (long i = 0; i < static_cast<long>(n); ++i) {
        try {
            locs[static_cast<std::size_t>(i)] =
                resolver.locate(plan.ops[static_cast<std::size_t>(i)], r.is_formed(static_cast<std::size_t>(i)));
        }
        catch (const std::exception&) {
            failed[static_cast<std::size_t>(i)] = 1;
        }
    }
    for (std::size_t i = 0; i < plan.ops.size(); ++i) {
        const std::size_t sz = static_cast<std::size_t>(plan.ops[i].size);
        const OperandLoc loc = failed[i] ? resolver.locate(plan.ops[i], r.is_formed(i)) : locs[i];
        switch (loc.site) {
            case OperandSite::Formed:
                r.route[i] = 1;
                if (!plan.form_resident && plan.op_formed[i] != 2)
                    break;             // rolling-window block: lives in the reused window, not d_op
                r.opoff[i] = r.op_tot; // ctor-formed: a d_op slot, filled by the ctor forming pass below
                r.op_tot += sz;
                break;
            case OperandSite::CdStream:
                // A key of the streamed region: a term operand gets a d_op slot that its slice fills, a
                // forming source is read slice by slice. A rolling forming would read it every apply.
                r.route[i] = 2;
                if (!plan.form_resident)
                    throw std::runtime_error("GpuExecutor: the streamed cre/des region needs a resident forming");
                if (loc.transposed)
                    r.op_tr[i] = 1;
                r.s_src[i] = loc.stream_off;
                if (r.term_op[i]) {
                    r.cd_copy[i] = 1;
                    const auto [slot, fresh] = s_slot.try_emplace(loc.stream_off, r.op_tot);
                    r.opoff[i] = slot->second;
                    if (fresh) {
                        im.s_copy.push_back({loc.stream_off, loc.stream_n, r.op_tot});
                        r.op_tot += sz;
                    }
                }
                break;
            case OperandSite::CdRegion:
                r.route[i] = 2;
                if (loc.transposed)
                    r.op_tr[i] = 1; // the slot (and a D2D copy of it) stores this block transposed
                if (r.cd_release && r.read_after_forming(i)) {
                    r.cd_copy[i] = 1;
                    const auto [slot, fresh] = cd_slot.try_emplace(loc.dev, r.op_tot);
                    r.opoff[i] = slot->second;
                    if (fresh) {
                        r.cd_copies.emplace_back(i, loc.dev);
                        r.op_tot += sz;
                    }
                    break;
                }
                r.ctx_ptr[i] = loc.dev;
                break;
            case OperandSite::BondCtx:
            case OperandSite::AbRegion:
                r.route[i] = loc.site == OperandSite::BondCtx ? 3 : 4;
                if (loc.transposed)
                    r.op_tr[i] = 1; // the slot stores this block transposed (a des key on its cre slot)
                r.ctx_ptr[i] = loc.dev;
                break;
            case OperandSite::Upload:
                r.opoff[i] = r.op_tot;
                r.op_tot += sz;
                break;
        }
    }
    if (quiet)
        return r;
    if (!plan.op_tag.empty() && compop_mpi().rank == 0) {
        // [vram-ledger]: every operand's bytes by route × origin × family × key ownership (a cre and
        // its des key both count, though a released region's copy serves them from one d_op slot).
        static const char* rname[5] = {"upload", "formed", "cd-region", "bond-ctx", "ab-region"};
        static const char* oname[5] = {"L", "R", "Ls", "Re", "?"};
        static const char* fname[8] = {"a", "A", "B", "S", "P", "Q", "H", "?"};
        static const char* wname[3] = {"-", "f", "o"};
        std::map<std::array<int, 4>, double> acc; // (route, origin, fam, owned) → bytes
        double tot[5] = {0, 0, 0, 0, 0};
        for (std::size_t i = 0; i < plan.ops.size(); ++i) {
            const auto& t = plan.op_tag[i];
            const double b = static_cast<double>(plan.ops[i].size) * sizeof(double);
            const int rt = r.route[i];
            acc[{rt, t[0] < 0 ? 4 : t[0], t[1] < 0 ? 7 : t[1], t[2] + 1}] += b;
            tot[rt] += b;
        }
        for (int rt = 0; rt < 5; ++rt) {
            if (tot[rt] == 0.0)
                continue;
            std::vector<std::pair<double, std::string>> parts;
            for (const auto& [k, b] : acc)
                if (k[0] == rt && b >= 0.005 * tot[rt])
                    parts.emplace_back(b, std::string(oname[k[1]]) + "." + fname[k[2]] + "." + wname[k[3]]);
            std::sort(parts.begin(), parts.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
            std::string line;
            for (const auto& [b, nm] : parts) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%s%s %.2f", line.empty() ? "" : " · ", nm.c_str(), b / 1e9);
                line += buf;
            }
            std::fprintf(stderr, "    [vram-ledger] %-9s %6.2f GB = %s\n", rname[rt], tot[rt] / 1e9, line.c_str());
        }
    }
    { // the formed operator set of this bond, wherever it lives (d_op resident or the window)
        std::size_t formed_b = 0;
        for (std::size_t i = 0; i < plan.ops.size(); ++i)
            if (r.is_formed(i))
                formed_b += static_cast<std::size_t>(plan.ops[i].size) * sizeof(double);
        if (formed_b > g_formed_peak)
            g_formed_peak = formed_b;
    }
    if (compop_cfg().debug) {
        std::size_t nctx = 0;
        for (const double* p2 : r.ctx_ptr)
            nctx += p2 != nullptr;
        std::fprintf(stderr,
                     "[cd-dev] rank %d matvec ctor: %zu/%zu ops ctx-resolved (op_ctx=%d)\n",
                     compop_mpi().rank,
                     nctx,
                     r.ctx_ptr.size(),
                     op_ctx != nullptr);
    }
    return r;
}

void GpuExecutor::Impl::upload(const MatvecPlan& plan, OperandRoutes& r) {
    Impl& im = *this;
    // d_op allocation: prefer plain device memory (slot 0 is reused across bonds, so growing it frees
    // the prior bond's d_op first — no double-hold). Managed (Unified Memory) is a last resort, taken
    // only when d_op + Ψ/σ + the floor U/V cannot fit the card even plain: it allocates a separate
    // buffer (the stale plain slot 0 must be released, see below) and, on systems without managed
    // over-subscription, still OOMs — so it buys nothing once d_op alone exceeds VRAM.
    // The clean free VRAM is the baseline: the grow-only reused pool means the peak per-bond footprint
    // (d_op + U/V + Ψ/σ + descriptors) is what must fit. COMPOP_GPU_MANAGED forces 1/0 (test/bench).
    const std::size_t op_bytes = r.op_tot * sizeof(double);
    const std::size_t win_bytes = static_cast<std::size_t>(plan.window_doubles) * sizeof(double);
    const std::size_t clean_free = clean_free_bytes();
    const std::size_t floor_uv = 2u * (16u << 20) * sizeof(double); // 2 × 16M-double floor buffers
    const std::size_t fixed =
        op_bytes + win_bytes + (static_cast<std::size_t>(im.total_psi) + im.total_sig) * sizeof(double) + floor_uv;
    bool managed_op = clean_free && (fixed + clean_free / 16 > clean_free); // can't fit even plain
    if (compop_cfg().gpu_managed >= 0)
        managed_op = compop_cfg().gpu_managed != 0;
    if (prof_level() >= 2) {        // per-bond VRAM line (profiling>=2)
        std::size_t form_res_b = 0; // ctor-formed (promoted) share of op_bytes in rolling mode
        if (!plan.form_resident)
            for (std::size_t i = 0; i < plan.op_formed.size(); ++i)
                if (plan.op_formed[i] == 2)
                    form_res_b += static_cast<std::size_t>(plan.ops[i].size) * sizeof(double);
        std::size_t cf = 0, ct = 0;
        cudaMemGetInfo(&cf, &ct); // current free (reveals pool occupancy vs the clean baseline)
        cudaGetLastError();
        const double fmb = sizeof(double) / 1048576.0; // doubles → MB
        // The family split covers the plan's operator set, so it sums to more than d_op by
        // exactly the blocks the ctor resolved in a resident context (formed P/Q outputs, the A/B
        // stash, the cre/des and A/B regions) — those occupy no d_op space. ctx-ref names that gap.
        std::size_t ctx_ref = 0;
        for (std::size_t i = 0; i < r.ctx_ptr.size(); ++i)
            if (r.ctx_ptr[i])
                ctx_ref += static_cast<std::size_t>(plan.ops[i].size);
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
    // Operator blocks go up through a bounded host staging buffer: a host duplicate of d_op would
    // cost as much host memory as d_op, and a copy per block one call per block. The uploaded blocks
    // are packed in ops order into stage fills of at most `cap` doubles; every thread gathers a share
    // of a fill, which goes up as one copy per run of blocks contiguous in d_op. Two pinned buffers
    // take turns, so a fill is gathered while the previous one copies.
    if (r.op_tot) {
        std::size_t cap = 4u << 20; // 4M doubles = 32 MB host staging cap
        for (const OperandHandle& o : plan.ops)
            cap = std::max(cap, static_cast<std::size_t>(o.size)); // a block must fit
        const bool pinned = g_pin.ensure(cap);
        std::vector<double> pageable;
        if (!pinned)
            pageable.resize(cap);
        // The uploaded blocks, in ops order: not ctx-ref, formed, D2D-copied below or read from the
        // streamed region.
        std::vector<std::size_t> up;
        for (std::size_t i = 0; i < plan.ops.size(); ++i)
            if (!r.ctx_ptr[i] && !r.is_formed(i) && !r.cd_copy[i] && r.s_src[i] == static_cast<std::size_t>(-1))
                up.push_back(i);
        if (compop_cfg().poison_foreign) // audit: NaN uploads
            for (const std::size_t i : up) {
                const std::size_t sz = static_cast<std::size_t>(plan.ops[i].size);
                bool bad = false;
                for (std::size_t e = 0; e < sz && !bad; ++e)
                    bad = std::isnan(plan.ops[i].host[e]);
                if (bad)
                    std::fprintf(stderr,
                                 "[poison] rank %d matvec op upload %zu (size %zu) is NaN\n",
                                 compop_mpi().rank,
                                 i,
                                 sz);
            }
        // The stage offset of each uploaded block in its fill.
        std::vector<std::size_t> soff(up.size());
        // The active pinned buffer.
        int cur = 0;
        for (std::size_t k0 = 0; k0 < up.size();) {
            std::size_t k1 = k0, filled = 0;
            while (k1 < up.size() && (k1 == k0 || filled + static_cast<std::size_t>(plan.ops[up[k1]].size) <= cap)) {
                soff[k1] = filled;
                filled += static_cast<std::size_t>(plan.ops[up[k1]].size);
                ++k1;
            }
            if (pinned) // the buffer's copies of two fills ago have drained
                check_gpu(cudaEventSynchronize(g_pin.ev[cur]), "H2D op drain");
            double* stage = pinned ? g_pin.p[cur] : pageable.data();
            const long n0 = static_cast<long>(k0), n1 = static_cast<long>(k1);
#pragma omp parallel for schedule(dynamic, 16) if (n1 - n0 > 64)
            for (long k = n0; k < n1; ++k) {
                const OperandHandle& o = plan.ops[up[static_cast<std::size_t>(k)]];
                std::copy(o.host, o.host + o.size, stage + soff[static_cast<std::size_t>(k)]);
            }
            for (std::size_t a = k0; a < k1;) {
                std::size_t e = a + 1;
                while (e < k1
                       && r.opoff[up[e]] == r.opoff[up[e - 1]] + static_cast<std::size_t>(plan.ops[up[e - 1]].size))
                    ++e;
                const std::size_t n = soff[e - 1] + static_cast<std::size_t>(plan.ops[up[e - 1]].size) - soff[a];
                if (pinned)
                    check_gpu(cudaMemcpyAsync(im.d_op + r.opoff[up[a]],
                                              stage + soff[a],
                                              n * sizeof(double),
                                              cudaMemcpyHostToDevice),
                              "H2D op (async)");
                else
                    check_gpu(cudaMemcpy(im.d_op + r.opoff[up[a]],
                                         stage + soff[a],
                                         n * sizeof(double),
                                         cudaMemcpyHostToDevice),
                              "H2D op");
                a = e;
            }
            if (pinned) {
                check_gpu(cudaEventRecord(g_pin.ev[cur]), "H2D op event");
                cur ^= 1;
            }
            g_comp_upload += static_cast<double>(filled) * sizeof(double);
            k0 = k1;
        }
        if (pinned)
            check_gpu(cudaDeviceSynchronize(), "H2D op final drain");
        // Managed only: stage the operators device-side up front (avoids a page-fault storm on the
        // first apply's GEMMs). A migration hint — if op_tot exceeds free VRAM the driver brings what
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
    for (const auto& cc : r.cd_copies)
        check_gpu(cudaMemcpy(im.d_op + r.opoff[cc.first],
                             cc.second,
                             static_cast<std::size_t>(plan.ops[cc.first].size) * sizeof(double),
                             cudaMemcpyDeviceToDevice),
                  "cd operand D2D");
    // The copies run on the legacy stream; the plan's GEMM and reduction streams are non-blocking
    // and take no implicit order from it. Without this drain an apply can read a d_op slot before
    // its copy has landed — the host upload above ends in the same drain for the same reason.
    if (!r.cd_copies.empty())
        check_gpu(cudaDeviceSynchronize(), "cd operand D2D landed");
    // Device pointer of each operator block: the resident ctx address or its d_op slot. The GEMM
    // pointer arrays index this instead of (im.d_op + opoff[...]) so ctx and d_op blocks mix.
    r.dev.assign(plan.ops.size(), nullptr);
    for (std::size_t i = 0; i < plan.ops.size(); ++i)
        r.dev[i] = r.ctx_ptr[i] ? r.ctx_ptr[i] : (im.d_op + r.opoff[i]);
    if (compop_cfg().nan_check) {
        im.aud_dev = r.dev;
        im.aud_len.resize(plan.ops.size());
        for (std::size_t i = 0; i < plan.ops.size(); ++i)
            im.aud_len[i] = plan.ops[i].size;
        im.aud_cls.assign(plan.ops.size(), 'u');
        im.aud_fam.assign(plan.ops.size(), -1);
        for (std::size_t i = 0; i < plan.ops.size(); ++i) {
            if (r.is_formed(i))
                im.aud_cls[i] = 'f';
            else if (r.cd_copy[i])
                im.aud_cls[i] = 'd'; // copied out of the cre/des region into d_op
            else if (r.ctx_ptr[i])
                im.aud_cls[i] = operand_in_ab_region(plan.ops[i]) ? 'a' : 'c';
            const auto it = plan.op_fam_dbg.find(plan.ops[i].host);
            if (it != plan.op_fam_dbg.end())
                im.aud_fam[i] = it->second;
        }
        im.aud_g1.assign(plan.g1.begin(), plan.g1.end());
        im.dbg_g2.assign(plan.g2.begin(), plan.g2.end());
        im.aud_chunks = plan.chunks;
    }
}

ExecSchedule GpuExecutor::Impl::schedule(const MatvecPlan& plan, const OperandRoutes& r, bool stages) const {
    return GemmScheduler(ScheduleStrategy::DeviceBatched, GemmStreams::N).schedule(plan, storage_of(plan, r), stages);
}

void GpuExecutor::Impl::form(const MatvecPlan& plan, const OperandRoutes& r, const ExecSchedule& sched) {
    Impl& im = *this;
    // Device forming — two modes (plan.form_resident, decided in the plan build):
    //   Resident: formed blocks own d_op slots; one zero_kernel + one grouped forming launch here
    //             in the ctor; every apply just reads them (kern-cheap).
    //   Rolling:  formed blocks live in the reused window (slot 22); the ctor bakes per-chunk
    //             group descriptor slices and pipeline re-forms each chunk inside every apply.
    // Both use form_grouped_kernel (register accumulation — no atomics). Sources are uploaded/ctx
    // blocks (never formed) → r.dev is valid for them.
    im.d_win = (!plan.form_resident && plan.window_doubles)
                   ? static_cast<double*>(pool_get(22, static_cast<std::size_t>(plan.window_doubles) * sizeof(double)))
                   : nullptr;
    {
        // Contribution + output-group descriptors. Ctor-formed groups come first (dst = a d_op
        // slot; formed once below): every formed block in resident mode, or the promoted
        // op_formed == 2 subset in rolling mode. The rolling per-chunk groups follow (dst = a
        // window offset; re-formed inside every apply) — their chunk ranges start after the
        // ctor groups, which pipeline never touches.
        std::vector<const double*> hs;
        std::vector<double> hw;
        std::vector<int> htr;
        std::vector<int> hcnt;
        std::vector<long> hstride;
        std::vector<const double*> hwv;
        std::vector<double*> gd;               // per group: dst
        std::vector<int> ge, gr, gc, glo, ghi; // per group: elems/rows/cols/clo/chi
        hs.reserve(plan.form.size() + plan.cform.size());
        hw.reserve(hs.capacity());
        htr.reserve(hs.capacity());
        hcnt.reserve(hs.capacity());
        hstride.reserve(hs.capacity());
        hwv.reserve(hs.capacity());
        // the class entries' member weights, on the device
        const double* d_form_w = plan.form_w.empty()
                                     ? nullptr
                                     : static_cast<const double*>(pool_get(32, plan.form_w.size() * sizeof(double)));
        if (d_form_w)
            check_gpu(cudaMemcpy(const_cast<double*>(d_form_w),
                                 plan.form_w.data(),
                                 plan.form_w.size() * sizeof(double),
                                 cudaMemcpyHostToDevice),
                      "H2D form_w");
        bool any_cls = false;
        auto add_entry = [&](const double* s, double w, int tr) {
            hs.push_back(s);
            hw.push_back(w);
            htr.push_back(tr);
            hcnt.push_back(0);
            hstride.push_back(0);
            hwv.push_back(nullptr);
        };
        // a class entry: its members read in their stored orientation
        auto add_class = [&](const double* s, double w, int tr, int nm, long stride, long woff) {
            hs.push_back(s);
            hw.push_back(w);
            htr.push_back(tr);
            hcnt.push_back(nm);
            hstride.push_back(stride);
            hwv.push_back(d_form_w + woff);
            any_cls = true;
        };
        auto open_group = [&](double* dst, int rows, int cols) {
            gd.push_back(dst);
            ge.push_back(rows * cols);
            gr.push_back(rows);
            gc.push_back(cols);
            glo.push_back(static_cast<int>(hs.size()));
            ghi.push_back(0); // patched on close
        };
        // Entries whose source streams in are added by the slices, onto the zeroed outputs.
        for (const MatvecPlan::Form& f : plan.form) {
            if (f.src_op >= 0 && (plan.form_resident || plan.op_formed[f.out_op] == 2) && r.streamed(f.src_op))
                im.s_form.push_back({im.d_op + r.opoff[f.out_op],
                                     f.rows,
                                     f.cols,
                                     f.transpose != (r.op_tr[static_cast<std::size_t>(f.src_op)] != 0) ? 1 : 0,
                                     r.s_src[static_cast<std::size_t>(f.src_op)],
                                     f.w});
        }
        // The storage orientation composes with the forming entry's own transpose.
        for (const FormRun& run : sched.form) {
            open_group(im.d_op + r.opoff[static_cast<std::size_t>(run.out)], run.rows, run.cols);
            for (int q = run.lo; q < run.hi; ++q) {
                const MatvecPlan::Form& f = plan.form[static_cast<std::size_t>(sched.form_order[q])];
                if (f.src_op < 0)
                    add_class(f.cls, f.w, f.transpose, f.nm, f.stride, f.woff);
                else
                    add_entry(r.dev[f.src_op], f.w, f.transpose != (r.op_tr[static_cast<std::size_t>(f.src_op)] != 0));
            }
            ghi.back() = static_cast<int>(hs.size());
        }
        const int ng_ctor = static_cast<int>(gd.size());
        im.fg_base = ng_ctor;
        if (!plan.form_resident) {
            for (const ExecChunk& ck : sched.chunks) {
                for (int k = ck.cform_lo; k < ck.cform_hi; ++k) {
                    const FormRun& run = sched.cform[static_cast<std::size_t>(k)];
                    open_group(im.d_win + run.out, run.rows, run.cols);
                    for (int j = run.lo; j < run.hi; ++j) {
                        const MatvecPlan::CForm& f = plan.cform[static_cast<std::size_t>(j)];
                        if (f.src_op < 0)
                            add_class(f.cls, f.w, f.transpose, f.nm, f.stride, f.woff);
                        else
                            add_entry(r.dev[f.src_op],
                                      f.w,
                                      f.transpose != (r.op_tr[static_cast<std::size_t>(f.src_op)] != 0));
                    }
                    ghi.back() = static_cast<int>(hs.size());
                }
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
            check_gpu(cudaMemcpy(im.d_cf_src, hs.data(), nf * sizeof(double*), cudaMemcpyHostToDevice), "H2D fs");
            check_gpu(cudaMemcpy(im.d_cf_w, hw.data(), nf * sizeof(double), cudaMemcpyHostToDevice), "H2D fw");
            check_gpu(cudaMemcpy(im.d_cf_tr, htr.data(), nf * sizeof(int), cudaMemcpyHostToDevice), "H2D ft");
            im.d_cf_cnt = nullptr;
            im.d_cf_stride = nullptr;
            im.d_cf_wv = nullptr;
            if (any_cls) {
                char* cb = static_cast<char*>(pool_get(33, nf * (sizeof(int) + sizeof(long) + sizeof(double*)) + 64));
                im.d_cf_wv = reinterpret_cast<const double**>(cb);
                im.d_cf_stride = reinterpret_cast<long*>(cb + nf * sizeof(double*));
                im.d_cf_cnt = reinterpret_cast<int*>(cb + nf * (sizeof(double*) + sizeof(long)));
                check_gpu(cudaMemcpy(im.d_cf_wv, hwv.data(), nf * sizeof(double*), cudaMemcpyHostToDevice), "H2D fwv");
                check_gpu(cudaMemcpy(im.d_cf_stride, hstride.data(), nf * sizeof(long), cudaMemcpyHostToDevice),
                          "H2D fstride");
                check_gpu(cudaMemcpy(im.d_cf_cnt, hcnt.data(), nf * sizeof(int), cudaMemcpyHostToDevice), "H2D fcnt");
            }
            check_gpu(cudaMemcpy(im.d_fg_dst, gd.data(), ng * sizeof(double*), cudaMemcpyHostToDevice), "H2D gd");
            // The tallest group decides how much row parallelism the launch needs: sizing grid.y
            // by the group count would give a tall output as few threads as a short one. Short
            // groups only leave block slots idle, which is cheap.
            im.fg_max_rows = 1;
            for (int v : gr)
                im.fg_max_rows = std::max(im.fg_max_rows, v);
            upload_ints(im.d_fg_elems, ge);
            upload_ints(im.d_fg_rows, gr);
            upload_ints(im.d_fg_cols, gc);
            upload_ints(im.d_fg_clo, glo);
            upload_ints(im.d_fg_chi, ghi);
        }
        if (!plan.op_formed.empty()) {
            // Zero all ctor-formed slots once (covers zero-contribution outputs), then form them.
            std::vector<double*> zo;
            std::vector<int> zn;
            for (std::size_t i = 0; i < plan.ops.size(); ++i)
                if (r.is_formed(i) && (plan.form_resident || plan.op_formed[i] == 2)) {
                    zo.push_back(im.d_op + r.opoff[i]);
                    zn.push_back(static_cast<int>(plan.ops[i].size));
                }
            if (!zo.empty()) {
                double** dzo =
                    static_cast<double**>(pool_get(28, zo.size() * sizeof(double*) + zo.size() * sizeof(int)));
                int* dzn = reinterpret_cast<int*>(dzo + zo.size());
                check_gpu(cudaMemcpy(dzo, zo.data(), zo.size() * sizeof(double*), cudaMemcpyHostToDevice), "H2D zo");
                check_gpu(cudaMemcpy(dzn, zn.data(), zo.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D zn");
                int zmax = 1;
                for (int v : zn)
                    zmax = std::max(zmax, v);
                zero_kernel<<<dim3(static_cast<int>(zo.size()), std::min((zmax + 127) / 128, 64)), 128>>>(
                    dzo,
                    dzn,
                    static_cast<int>(zo.size()));
                check_gpu(cudaGetLastError(), "zero_kernel");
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
                                                                im.d_cf_cnt,
                                                                im.d_cf_stride,
                                                                im.d_cf_wv,
                                                                ng_ctor,
                                                                /*accumulate=*/0);
                check_gpu(cudaGetLastError(), "form_grouped ctor");
                // Keep the constructor's forming inside this phase. Dropping this sync does not
                // save the work — it lets it run past the phase boundary, where the next
                // collective (which synchronises the stream) waits for it and reports the time as
                // its own (the comp-S allreduce would absorb it).
                check_gpu(cudaDeviceSynchronize(), "sync form");
            }
        }
    }
}

void GpuExecutor::Impl::release_regions(const MatvecPlan& plan, const OperandRoutes& r) const {
    // Hand the cre/des region to the Davidson (see config.hpp cd_release; decided before the
    // resolution, which copied the operands read after this point). Rank-uniform: the policy is
    // config, and the region's size is the rank-uniform union layout -- so the grow-side
    // re-hydration collective stays aligned across ranks. The reason is reported: the plan's own
    // marker only shows its arming, and a release by size would otherwise happen silently.
    if (r.cd_release) {
        compop_cd_region_release();
        if (prof_level() >= 3 && compop_mpi().rank == 0)
            std::fprintf(stderr,
                         "    [cd] region released before the solve: %.2f GB (%s)\n",
                         r.cd_fate.bytes / 1e9,
                         r.cd_fate.forced ? "forced"
                         : r.cd_armed     ? "plan-armed"
                                          : "size >= VRAM/8");
    }
    else if (r.cd_fate.bytes && prof_level() >= 3 && compop_mpi().rank == 0) {
        std::fprintf(stderr, "    [cd] region kept through the solve: %.2f GB\n", r.cd_fate.bytes / 1e9);
    }
    gpu_bs_cd_release_take(); // an arming that could not fire must not leak into the next bond
    // A kept region is read in place by this executor (its term operands, and in rolling mode the
    // forming sources of every apply), so nothing may free it while the executor lives.
    g_cd_referenced = false;
    for (std::size_t i = 0; i < plan.ops.size() && !g_cd_referenced; ++i)
        g_cd_referenced = r.route[i] == 2 && !r.cd_copy[i] && r.s_src[i] == static_cast<std::size_t>(-1);
    // The A/B region (the frozen block's owned A/B, re-filled every bond) feeds the bond's forming
    // and the normal side's operands. When nothing read after this point lives there, its VRAM goes
    // to the Davidson.
    // a rolling forming with class entries reads their classes in every apply
    bool cls_rolling = false;
    for (std::size_t j = 0; j < plan.cform.size() && !cls_rolling; ++j)
        cls_rolling = plan.cform[j].src_op < 0;
    if (compop_cfg().ab_release != 0 && compop_ab_region_bytes() > 0) {
        bool used = cls_rolling;
        for (std::size_t i = 0; i < plan.ops.size() && !used; ++i)
            used = !r.is_formed(i) && r.read_after_forming(i) && operand_in_ab_region(plan.ops[i]);
        if (!used) {
            const std::size_t rb = compop_ab_region_bytes();
            compop_ab_region_release();
            if (prof_level() >= 3 && compop_mpi().rank == 0)
                std::fprintf(stderr, "    [ab] region released before the solve: %.2f GB\n", rb / 1e9);
        }
    }
    // The grow source (the stash of the block being grown) waits for the grow after the solve; when the
    // plan found nothing of its own in it and room on the host, it leaves the device for the Davidson
    // (the driver brings it back before the grow). The test is repeated over every operand read from
    // here on, so a plan/executor mismatch keeps the stash rather than losing an operand.
    if (compop_park_planned())
        if (GpuBondCtx* st = compop_park_stash_get(); st && !st->parked() && st->resident_bytes() > 0) {
            bool used = cls_rolling;
            for (std::size_t i = 0; i < plan.ops.size() && !used; ++i)
                used = !r.is_formed(i) && r.read_after_forming(i) && st->has_own(plan.ops[i]);
            if (!used) {
                const std::size_t sb = st->resident_bytes();
                st->park();
                if (prof_level() >= 3 && compop_mpi().rank == 0)
                    std::fprintf(stderr,
                                 "    [stash] grow source parked in host memory for the solve: %.2f GB\n",
                                 sb / 1e9);
            }
        }
}

void GpuExecutor::Impl::alloc_buffers(const MatvecPlan& plan, const ExecSchedule& sched) {
    Impl& im = *this;
    const std::size_t kc = static_cast<std::size_t>(im.kcap);
    im.d_psi = pool_doubles(1, static_cast<std::size_t>(im.total_psi) * kc);
    // U/V use the exact-fit allocator (shrink as well as grow): the reserve-aware budget reserves the
    // grow-only d_op slot, so as d_op grows over the sweeps the U/V budget shrinks and these buffers
    // must shrink too, else a retained U/V peak + the grown d_op overruns VRAM.
    im.d_U = static_cast<double*>(pool_get_shrink(2, static_cast<std::size_t>(im.total_U) * kc * sizeof(double)));
    im.d_V = static_cast<double*>(pool_get_shrink(3, static_cast<std::size_t>(im.total_V) * kc * sizeof(double)));
    im.d_sig = pool_doubles(4, static_cast<std::size_t>(im.total_sig) * kc);
    if (im.kcap > 1) { // the packed blocks in offset order, for the gather into and the scatter out of the wide layout
        im.n_blk = static_cast<int>(plan.psi.blk.size());
        std::vector<std::pair<int, int>> oc; // (offset, columns)
        oc.reserve(plan.psi.blk.size());
        for (const PsiLayout::Blk& b : plan.psi.blk)
            oc.push_back({b.off, b.cols});
        std::sort(oc.begin(), oc.end());
        im.h_blk_off.resize(static_cast<std::size_t>(im.n_blk) + 1);
        im.h_blk_cols.resize(static_cast<std::size_t>(im.n_blk));
        for (int b = 0; b < im.n_blk; ++b) {
            im.h_blk_off[static_cast<std::size_t>(b)] = oc[static_cast<std::size_t>(b)].first;
            im.h_blk_cols[static_cast<std::size_t>(b)] = oc[static_cast<std::size_t>(b)].second;
        }
        im.h_blk_off[static_cast<std::size_t>(im.n_blk)] = plan.psi.total;
        std::vector<int> both(im.h_blk_off);
        both.insert(both.end(), im.h_blk_cols.begin(), im.h_blk_cols.end());
        im.d_blk = pool_ints(12, both.size());
        upload_ints(im.d_blk, both);
    }

    // Pinned-host cache of the rolling window, chunk by chunk while the budget lasts: the formed
    // set is a function of the bond, so the applies after the first read it back instead of
    // re-forming it. A chunk that does not fit keeps re-forming, which costs what the uncached window costs —
    // so a small budget degrades gracefully instead of failing.
    im.cache_off.clear();
    im.cache_filled = false;
    if (!plan.form_resident) {
        std::size_t need = 0;
        im.cache_off.assign(sched.chunks.size(), -1);
        const std::size_t budget = form_cache_budget();
        for (std::size_t c = 0; c < sched.chunks.size(); ++c) {
            const std::size_t w = static_cast<std::size_t>(sched.chunks[c].win_doubles);
            if (!w || (need + w) * sizeof(double) > budget)
                continue;
            im.cache_off[c] = static_cast<long>(need);
            need += w;
        }
        if (need > im.cache_cap) { // grow-only, pinned so the copies are real DMA
            if (im.h_cache)
                gpu_free_host(im.h_cache);
            im.h_cache = nullptr;
            im.cache_cap = 0;
            if (gpu_malloc_host(&im.h_cache, need * sizeof(double), MemTag::FormCache) != cudaSuccess) {
                cudaGetLastError();
                im.h_cache = nullptr;
                im.cache_off.assign(sched.chunks.size(), -1); // no cache: re-form every apply
            }
            else {
                im.cache_cap = need;
            }
        }
        if (prof_level() >= 3 && compop_mpi().rank == 0) {
            std::size_t cached = 0, total_w = 0;
            for (std::size_t c = 0; c < sched.chunks.size(); ++c) {
                total_w += static_cast<std::size_t>(sched.chunks[c].win_doubles);
                if (im.cache_off[c] >= 0)
                    cached += static_cast<std::size_t>(sched.chunks[c].win_doubles);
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
}

void GpuExecutor::Impl::bind(const MatvecPlan& plan, const OperandRoutes& r, ExecSchedule sched) {
    Impl& im = *this;
    auto _red = std::make_unique<CProfScope>("mvctor/red-descriptors");
    // ζ-reduction descriptors, one group per σ block of a chunk (the schedule's reduction runs):
    // the entry arrays (v_off, ζ) in run order, per group [σ-offset | len | entry-lo | entry-hi].
    // Every σ element accumulates its contributions in plan order (the deterministic gather kernel).
    // The fused stages of one column reduce inside their tiles and read none of them.
    im.red_pairs = 0.0;
    if (!im.batched) {
        double pairs = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : pairs)
        for (long q = 0; q < static_cast<long>(plan.red.size()); ++q)
            pairs += static_cast<double>(plan.red[static_cast<std::size_t>(q)].block_len());
        im.red_pairs = pairs;
    }
    else {
        const std::size_t ne = sched.red_order.size(), ng = sched.red.size();
        std::vector<int> voff(ne), gs(ng), gl(ng), ge0(ng), ge1(ng);
        std::vector<double> zeta(ne);
        for (std::size_t q = 0; q < ne; ++q) {
            const MatvecPlan::Red& e = plan.red[static_cast<std::size_t>(sched.red_order[q])];
            voff[q] = static_cast<int>(e.from_u ? ~e.v_off : e.v_off); // <0 = U-backed (kernel decode)
            zeta[q] = e.zeta;
        }
        for (std::size_t g = 0; g < ng; ++g) {
            const ReduceRun& run = sched.red[g];
            gs[g] = static_cast<int>(run.s_off);
            gl[g] = run.len;
            ge0[g] = run.lo;
            ge1[g] = run.hi;
        }
        im.d_red_voff = pool_ints(5, voff.size());
        im.d_red_zeta = pool_doubles(6, zeta.size());
        // Chunk prefix over all groups (the kernel's work map; a chunk range slices it like the
        // other descriptors).
        std::vector<int> gcp(ng + 1, 0);
        long acc_ch = 0;
        for (std::size_t g = 0; g < ng; ++g) {
            gcp[g] = static_cast<int>(acc_ch);
            acc_ch += (gl[g] + kRedChunk - 1) / kRedChunk;
        }
        gcp[ng] = static_cast<int>(acc_ch);
        int* gi4 = pool_ints(7, 5 * ng + 1); // [σ-offsets | lens | entry-lo | entry-hi | chunk-prefix]
        im.d_rg_soff = gi4;
        im.d_rg_len = gi4 + ng;
        im.d_rg_elo = gi4 + 2 * ng;
        im.d_rg_ehi = gi4 + 3 * ng;
        im.d_rg_cpre = gi4 + 4 * ng;
        upload_ints(im.d_red_voff, voff);
        upload_doubles(im.d_red_zeta, zeta);
        // the windows of a plan over row ranges of its blocks
        im.d_rg_rect = nullptr;
        im.d_red_win = nullptr;
        bool windows = false;
        for (std::size_t g = 0; g < ng && !windows; ++g)
            windows = sched.red[g].cols > 0;
        if (windows) {
            std::vector<int> wd(4 * (ng + ne));
            for (std::size_t g = 0; g < ng; ++g) {
                const ReduceRun& run = sched.red[g];
                int* w = wd.data() + 4 * g;
                w[0] = run.cols;
                w[1] = run.r0;
                w[2] = run.c0;
                w[3] = run.rc;
            }
            for (std::size_t q = 0; q < ne; ++q) {
                const MatvecPlan::Red& e = plan.red[static_cast<std::size_t>(sched.red_order[q])];
                int* w = wd.data() + 4 * (ng + q);
                w[0] = e.r0;
                w[1] = e.c0;
                w[2] = e.rows;
                w[3] = e.cols;
            }
            int* d = pool_ints(13, wd.size());
            upload_ints(d, wd);
            im.d_rg_rect = d;
            im.d_red_win = d + 4 * ng;
        }
        upload_ints(im.d_rg_soff, gs);
        upload_ints(im.d_rg_len, gl);
        upload_ints(im.d_rg_elo, ge0);
        upload_ints(im.d_rg_ehi, ge1);
        upload_ints(im.d_rg_cpre, gcp);
        im.h_rg_cpre = gcp;
        for (std::size_t g = 0; g < ng; ++g)
            im.red_pairs += static_cast<double>(gl[g]) * (ge1[g] - ge0[g]);
    }
    // Pre-sum descriptors, the same gather form (matvec/schedule.hpp, build_pre_gather): the plan's when the
    // compile made them, else built here; uploaded as they are. No pre-sum has a window.
    if (!plan.pre.empty()) {
        static_assert(kPreChunk == kRedChunk, "the pre-sum work chunks are the gather kernel's");
        PreGather own;
        const PreGather& pg = plan.pre_gather ? *plan.pre_gather : (own = build_pre_gather(plan));
        for (std::size_t c = 0; c < sched.chunks.size() && c < pg.chunk.size(); ++c) {
            sched.chunks[c].pre_lo = pg.chunk[c][0];
            sched.chunks[c].pre_hi = pg.chunk[c][1];
        }
        sched.pre = pg.runs;
        im.red_pairs += pg.pairs;
        const std::vector<int>& gi = pg.gi;
        const EntryVec<int>& voff = pg.voff;
        const EntryVec<double>& zeta = pg.zeta;
        const std::size_t ng = pg.runs.size();
        auto pre_scope = std::make_unique<CProfScope>("mvctor/pre-upload");
        im.d_pre_voff = pool_ints(14, voff.size());
        im.d_pre_zeta = pool_doubles(15, zeta.size());
        int* d = pool_ints(29, gi.size());
        im.d_pg_soff = d;
        im.d_pg_len = d + ng;
        im.d_pg_elo = d + 2 * ng;
        im.d_pg_ehi = d + 3 * ng;
        im.d_pg_cpre = d + 4 * ng;
        im.d_pg_nt = d + 5 * ng + 1;
        gpu_lane_upload(im.d_pre_voff, voff.data(), voff.size() * sizeof(int));
        gpu_lane_upload(im.d_pre_zeta, zeta.data(), zeta.size() * sizeof(double));
        upload_ints(d, gi);
        im.h_pg_cpre.assign(gi.begin() + 4 * static_cast<long>(ng), gi.begin() + 5 * static_cast<long>(ng) + 1);
    }

    // A stage's device pointer arrays, in run order: Ψ / the stored operand / U at stage 1, the
    // stored operand / U or Ψ / V at stage 2, whatever order an entry's chain runs in (the issue
    // swaps the factors of an op_left run at stage 1 and of an op_right one at stage 2). Rolling
    // formed operands resolve to their chunk's window offsets; resident formed blocks own d_op
    // slots, so r.dev already points at them.
    // The host arrays in hA / hB / hC, copied to the device (the batched issue).
    // A chunk's operand addresses: a rolling formed block at its chunk window offset; uploaded,
    // ctx-resident and ctor-formed blocks (d_op slots) at r.dev.
    struct ChunkOps {
        const MatvecPlan& plan;
        const OperandRoutes& r;
        std::unordered_map<int, const double*> wmap;
        ChunkOps(const MatvecPlan& p, const OperandRoutes& rr, double* d_win, int c) : plan(p), r(rr) {
            const MatvecPlan::Chunk& pc = plan.chunks[static_cast<std::size_t>(c)];
            if (!plan.form_resident)
                for (int w = pc.w_lo; w < pc.w_hi; ++w)
                    wmap.emplace(plan.cwin_op[w], d_win + plan.cwin_off[w]);
        }
        const double* operator()(int id) const {
            if (!plan.form_resident && static_cast<std::size_t>(id) < plan.op_formed.size()
                && plan.op_formed[static_cast<std::size_t>(id)] == 1)
                return wmap.at(id);
            return r.dev[id];
        }
        // an operand from a row on (a plain slot, checked before the binding)
        const double* rows_from(int op, int row, int ld) const { return (*this)(op) + static_cast<long>(row) * ld; }
    };
    auto bind_stage = [&](bool stage2,
                          const std::vector<GemmRun>& runs,
                          const std::vector<int>& order,
                          const double*** dA,
                          const double*** dB,
                          double*** dC,
                          int slotBase,
                          std::vector<const double*>& hA,
                          std::vector<const double*>& hB,
                          std::vector<double*>& hC) {
        const int n = static_cast<int>(order.size());
        hA.assign(order.size(), nullptr);
        hB.assign(order.size(), nullptr);
        hC.assign(order.size(), nullptr);
        const int nck = static_cast<int>(sched.chunks.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (int c = 0; c < nck; ++c) {
            const ExecChunk& ck = sched.chunks[static_cast<std::size_t>(c)];
            const int rlo = stage2 ? ck.g2_lo : ck.g1_lo, rhi = stage2 ? ck.g2_hi : ck.g1_hi;
            if (rlo >= rhi)
                continue;
            const ChunkOps ops(plan, r, im.d_win, c);
            for (int q = runs[static_cast<std::size_t>(rlo)].lo; q < runs[static_cast<std::size_t>(rhi) - 1].hi; ++q) {
                const std::size_t i = static_cast<std::size_t>(order[static_cast<std::size_t>(q)]);
                if (!stage2) {
                    const MatvecPlan::G1& e = plan.g1[i];
                    hA[q] = im.d_psi + e.a_off;
                    hB[q] = ops.rows_from(e.b_op, e.b_row, e.b_ld);
                    hC[q] = im.d_U + e.u_off;
                }
                else {
                    const MatvecPlan::G2& e = plan.g2[i];
                    hA[q] = ops.rows_from(e.a_op, e.a_row, e.a_ld);
                    hB[q] = (e.b_psi ? im.d_psi : e.b_v ? im.d_V : im.d_U) + e.b_off;
                    hC[q] = im.d_V + e.v_off;
                }
            }
        }
        if (n) {
            *dA = static_cast<const double**>(pool_get(slotBase, n * sizeof(double*)));
            *dB = static_cast<const double**>(pool_get(slotBase + 1, n * sizeof(double*)));
            *dC = static_cast<double**>(pool_get(slotBase + 2, n * sizeof(double*)));
            check_gpu(cudaMemcpy(*dA, hA.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "H2D dA");
            check_gpu(cudaMemcpy(*dB, hB.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "H2D dB");
            check_gpu(cudaMemcpy(*dC, hC.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "H2D dC");
        }
    };
    // A row range of an operand reads its slot from that row on: a transposed slot holds a column
    // slice there, which no run's leading dimension describes.
    if (plan.sub_blocks) {
        bool bad = false;
        for (const MatvecPlan::G1& e : plan.g1)
            bad = bad || (e.b_row != 0 && r.op_tr[static_cast<std::size_t>(e.b_op)]);
        for (const MatvecPlan::G2& e : plan.g2)
            bad = bad || (e.a_row != 0 && r.op_tr[static_cast<std::size_t>(e.a_op)]);
        if (bad)
            throw std::logic_error("GpuExecutor: a row range of an operand stored transposed");
    }
    _red.reset();
    if (im.batched) {
        CProfScope _p("mvctor/pointers");
        std::vector<const double*> hA, hB;
        std::vector<double*> hC;
        bind_stage(false, sched.g1, sched.g1_order, &im.d_A1, &im.d_B1, &im.d_C1, 16, hA, hB, hC);
        bind_stage(true, sched.g2, sched.g2_order, &im.d_A2, &im.d_B2, &im.d_C2, 19, hA, hB, hC);
    }
    im.n_g1 = static_cast<int>(im.batched ? sched.g1_order.size() : plan.g1.size());
    im.n_g2 = static_cast<int>(im.batched ? sched.g2_order.size() : plan.g2.size());
    if (im.fused) {
        CProfScope _t("mvctor/tiles");
        // A run's entry as a row-major product: the stage's arrays hold X (Ψ or U) in A at stage 1 and
        // in B at stage 2, and a run whose operand side is not the stage's own swaps them (run_stage).
        const auto prod_of = [](const GemmRun& g, bool stage2, const double* a, const double* b) {
            const GemmArgs ga = gemm_args(g, 1);
            const bool swap = g.op_left != stage2;
            return tile::Prod{swap ? b : a,
                              swap ? a : b,
                              g.alpha,
                              ga.lda,
                              ga.ldb,
                              ga.opA == CUBLAS_OP_T ? 1 : 0,
                              ga.opB == CUBLAS_OP_T ? 1 : 0,
                              g.k};
        };
        // A stage's blocks in flat arrays: the products grouped by block (each block's in entry order,
        // from a counting pass and a fill), then the additions, cut into tiles, the heaviest first.
        const auto cut = [](std::vector<tile::Tile>& tiles,
                            std::vector<tile::Prod>& prods,
                            std::vector<tile::Prod>& by_block,   // products in block order (consumed)
                            const std::vector<int>& lo,          // per block + 1: its products
                            const std::vector<tile::Prod>& adds, // additions in block order
                            const std::vector<int>& alo,         // per block + 1: its additions
                            const std::vector<double*>& c,
                            const std::vector<std::array<int, 3>>& mnl, // m, n, ldc
                            const std::vector<int>& beta) {
            const std::size_t nb = lo.size() - 1;
            // runs of blocks that continue one another as one block
            std::vector<std::array<int, 3>> rmnl(mnl);
            std::vector<char> keep;
            tile::merge_runs(c, rmnl, beta, by_block, lo, alo, keep);
            // the products of each block with depth (one of no depth adds nothing), their steps: by_block
            // compacted in place, then appended to prods
            const int base = static_cast<int>(prods.size());
            std::vector<int> plo(nb + 1), steps(nb, 0);
            std::size_t w = 0;
            plo[0] = base;
            for (std::size_t b = 0; b < nb; ++b) {
                for (int x = lo[b]; x < lo[b + 1] && keep[b]; ++x) {
                    const tile::Prod& p = by_block[static_cast<std::size_t>(x)];
                    if (p.k > 0) {
                        steps[b] += (p.k + tile::kK - 1) / tile::kK;
                        by_block[w++] = p;
                    }
                }
                plo[b + 1] = base + static_cast<int>(w);
            }
            by_block.resize(w);
            if (prods.empty())
                prods = std::move(by_block);
            else
                prods.insert(prods.end(), by_block.begin(), by_block.end());
            const int abase = static_cast<int>(prods.size());
            prods.insert(prods.end(), adds.begin(), adds.end());
            // the launch order only (every tile sums its products in their order whichever runs first):
            // tile::tile_before, by blocks — a block's tiles share its work and output and come out of
            // for_each_tile in row-major order, so the blocks sorted by (work, output) give that order
            std::vector<std::pair<long, std::size_t>> order; // (work, block)
            for (std::size_t b = 0; b < nb; ++b) {
                if (!keep[b])
                    continue;
                long work = alo[b + 1] - alo[b];
                for (int x = plo[b]; x < plo[b + 1]; ++x)
                    work += prods[static_cast<std::size_t>(x)].k;
                order.push_back({work, b});
            }
            std::sort(order.begin(), order.end(), [&c](const auto& x, const auto& y) {
                return x.first != y.first ? x.first > y.first : c[x.second] < c[y.second];
            });
            for (const auto& [work, b] : order) {
                const auto [m, n, ldc] = rmnl[b];
                tile::for_each_tile(m, n, [&](int m0, int n0, int mt, int nt, int shape) {
                    tiles.push_back({c[b],
                                     work,
                                     ldc,
                                     m0,
                                     n0,
                                     mt,
                                     nt,
                                     beta[b],
                                     plo[b],
                                     plo[b + 1],
                                     abase + alo[b],
                                     abase + alo[b + 1],
                                     shape,
                                     steps[b]});
                });
            }
        };
        const OperandStorage st = storage_of(plan, r);
        // whether an operand is stored transposed (a run's transpose and leading dimension follow it)
        const auto stored_tr = [&st](int op) {
            return static_cast<std::size_t>(op) < st.transposed.size()
                   && st.transposed[static_cast<std::size_t>(op)] != 0;
        };
        const std::size_t nck = plan.chunks.size();
        // the family segments of chunk c: plan.fams[fam_lo[c], fam_lo[c + 1]) (in plan order)
        std::vector<int> fam_lo(nck + 1, 0);
        for (const MatvecPlan::FamSeg& f : plan.fams)
            ++fam_lo[static_cast<std::size_t>(f.chunk) + 1];
        for (std::size_t c = 0; c < nck; ++c)
            fam_lo[c + 1] += fam_lo[c];
        // per chunk c the programs of stage 1 (2c) and stage 2 (2c + 1), built in parallel
        std::vector<std::vector<tile::Tile>> ctiles(2 * nck);
        std::vector<std::vector<tile::Prod>> cprods(2 * nck);
        std::vector<double> task_s(2 * nck, 0.0); // each task's seconds (the profile's balance rows)
        std::vector<std::array<double, 2>> task_mark(2 * nck, {0.0, 0.0}); // the task's prep and products ends
        // one task per chunk and stage, the stage-2 ones (the heavier) first; a stage-2 task counts and fills its σ
        // blocks in parts, as tasks of their own
        const auto build = [&](std::size_t cs) {
            const double t_task = cprof_now();
            const MatvecPlan::Chunk& pc = plan.chunks[cs / 2];
            const ChunkOps ops(plan, r, im.d_win, static_cast<int>(cs / 2));
            std::vector<tile::Tile>& tiles = ctiles[cs];
            std::vector<tile::Prod>& prods = cprods[cs];
            if (cs % 2 == 0) {
                // stage 1: one block per U slot, its writers in colour order; the colour-0 writer overwrites the slot.
                // The entries outside the family segments form their blocks directly. A segment's blocks are those
                // of its template (member 0), cut once; every member writes the template's tiles and products with
                // its U slots m · du further and its own operands (a member whose operand is stored the other way
                // round runs its own entry's run). Two blocks of a template merge into one taller block only where
                // every member's products read the same operand, so the cut holds for all members.
                const int k0 = fam_lo[cs / 2], k1 = fam_lo[cs / 2 + 1];
                struct Set {
                    const MatvecPlan::FamSeg* f = nullptr; // nullptr: the entries outside the segments
                    std::vector<double*> c_of;
                    std::vector<std::array<int, 3>> mnl;
                    std::vector<int> beta, lo{0}, plo, steps, tent;
                    std::vector<char> keep;
                    std::vector<long> work;
                    std::vector<tile::Prod> prod;
                };
                const auto slot_before = [&plan](const std::pair<long, int>& x, const std::pair<long, int>& y) {
                    if (x.first != y.first)
                        return x.first < y.first;
                    const int cx = plan.g1[static_cast<std::size_t>(x.second)].color,
                              cy = plan.g1[static_cast<std::size_t>(y.second)].color;
                    return cx != cy ? cx < cy : x.second < y.second;
                };
                // a set's blocks from its entries (U offset order), cut: runs merged, products without depth
                // dropped, each kept block's product range, steps and work. tmpl: the entries are a template's, its
                // products' operands stand for their operand class across the members
                const auto make_set = [&](Set& o, std::vector<std::pair<long, int>>& slot, bool tmpl) {
                    if (!std::is_sorted(slot.begin(), slot.end(), slot_before))
                        std::sort(slot.begin(), slot.end(), slot_before);
                    std::unordered_map<std::uint64_t, std::uintptr_t> cls; // operand class → its stand-in
                    for (std::size_t x = 0; x < slot.size(); ++x) {
                        const auto [u, i] = slot[x];
                        const MatvecPlan::G1& e = plan.g1[static_cast<std::size_t>(i)];
                        const GemmRun g = entry_run(e, st);
                        if (x == 0 || u != slot[x - 1].first) {
                            o.c_of.push_back(im.d_U + u);
                            o.mnl.push_back({g.m, g.n, gemm_args(g, 1).ldc});
                            o.beta.push_back(g.color == 0 ? 0 : 1);
                            o.lo.push_back(o.lo.back());
                        }
                        tile::Prod x1 = prod_of(g, false, im.d_psi + e.a_off, ops.rows_from(e.b_op, e.b_row, e.b_ld));
                        if (tmpl) {
                            // the operand class: the members' operands of this template entry
                            const MatvecPlan::FamSeg& f = *o.f;
                            const int t = i - f.g1;
                            std::uint64_t h = 1469598103934665603ULL;
                            for (int m = 0; m < f.nm; ++m) {
                                h ^= static_cast<std::uint64_t>(
                                    plan.g1[static_cast<std::size_t>(f.g1 + static_cast<long>(m) * f.n1 + t)].b_op);
                                h *= 1099511628211ULL;
                            }
                            // a stand-in address per class, 2^40 bytes apart, so that no row step of the merge joins
                            // two classes (an operand on the left never continues another)
                            const auto [it, fresh] = cls.try_emplace(h, cls.size() + 1);
                            (e.op_left ? x1.a : x1.b) = reinterpret_cast<const double*>(it->second << 40);
                        }
                        o.prod.push_back(x1);
                        o.tent.push_back(i);
                        ++o.lo.back();
                    }
                    const std::size_t nb = o.c_of.size();
                    std::vector<std::array<int, 3>> rmnl(o.mnl);
                    tile::merge_runs(o.c_of, rmnl, o.beta, o.prod, o.lo, std::vector<int>(nb + 1, 0), o.keep);
                    o.mnl = std::move(rmnl);
                    o.plo.assign(nb + 1, 0);
                    o.steps.assign(nb, 0);
                    o.work.assign(nb, 0);
                    std::size_t w = 0;
                    for (std::size_t bk = 0; bk < nb; ++bk) {
                        for (int x = o.lo[bk]; x < o.lo[bk + 1] && o.keep[bk]; ++x) {
                            const tile::Prod& q = o.prod[static_cast<std::size_t>(x)];
                            if (q.k > 0) {
                                o.steps[bk] += (q.k + tile::kK - 1) / tile::kK;
                                o.work[bk] += q.k;
                                o.prod[w] = q;
                                o.tent[w] = o.tent[static_cast<std::size_t>(x)];
                                ++w;
                            }
                        }
                        o.plo[bk + 1] = static_cast<int>(w);
                    }
                    o.prod.resize(w);
                    o.tent.resize(w);
                };
                std::vector<Set> sets(static_cast<std::size_t>(1 + k1 - k0));
                {
                    std::vector<std::pair<long, int>> slot;
                    slot.reserve(static_cast<std::size_t>(pc.g1_hi - pc.g1_lo));
                    int k = k0;
                    for (int i = pc.g1_lo; i < pc.g1_hi;) {
                        if (k < k1 && i == plan.fams[static_cast<std::size_t>(k)].g1) { // a segment's entries
                            const MatvecPlan::FamSeg& f = plan.fams[static_cast<std::size_t>(k)];
                            i += f.nm * f.n1;
                            ++k;
                            continue;
                        }
                        slot.push_back({plan.g1[static_cast<std::size_t>(i)].u_off, i});
                        ++i;
                    }
                    make_set(sets[0], slot, false);
                }
#pragma omp taskloop grainsize(1) default(shared)
                for (int k = k0; k < k1; ++k) {
                    Set& o = sets[static_cast<std::size_t>(1 + k - k0)];
                    o.f = &plan.fams[static_cast<std::size_t>(k)];
                    std::vector<std::pair<long, int>> slot;
                    for (int t = 0; t < o.f->n1; ++t)
                        slot.push_back({plan.g1[static_cast<std::size_t>(o.f->g1 + t)].u_off, o.f->g1 + t});
                    make_set(o, slot, true);
                }
                task_mark[cs] = {cprof_now() - t_task, cprof_now() - t_task};
                // the launch order, by blocks: the heaviest first, then by output (a template block's members one
                // after the other); then every (block, member) its products and tiles at a place of its own
                struct Item {
                    long work;
                    const double* c;
                    int set, blk;
                };
                std::vector<Item> order;
                for (std::size_t si = 0; si < sets.size(); ++si)
                    for (std::size_t bk = 0; bk < sets[si].c_of.size(); ++bk)
                        if (sets[si].keep[bk])
                            order.push_back(
                                {sets[si].work[bk], sets[si].c_of[bk], static_cast<int>(si), static_cast<int>(bk)});
                std::sort(order.begin(), order.end(), [](const Item& x, const Item& y) {
                    return x.work != y.work ? x.work > y.work : x.c < y.c;
                });
                std::vector<long> tpos(order.size() + 1, 0), ppos(order.size() + 1, 0);
                for (std::size_t q = 0; q < order.size(); ++q) {
                    const Set& o = sets[static_cast<std::size_t>(order[q].set)];
                    const int nm = o.f ? o.f->nm : 1;
                    const auto [m, n, ldc] = o.mnl[static_cast<std::size_t>(order[q].blk)];
                    long nt = 0;
                    tile::for_each_tile(m, n, [&](int, int, int, int, int) { ++nt; });
                    tpos[q + 1] = tpos[q] + nt * nm;
                    ppos[q + 1] = ppos[q]
                                  + static_cast<long>(o.plo[static_cast<std::size_t>(order[q].blk) + 1]
                                                      - o.plo[static_cast<std::size_t>(order[q].blk)])
                                        * nm;
                }
                tiles.resize(static_cast<std::size_t>(tpos.back()));
                prods.resize(static_cast<std::size_t>(ppos.back()));
#pragma omp taskloop grainsize(64) default(shared)
                for (long q = 0; q < static_cast<long>(order.size()); ++q) {
                    const Item& it = order[static_cast<std::size_t>(q)];
                    const Set& o = sets[static_cast<std::size_t>(it.set)];
                    const std::size_t bk = static_cast<std::size_t>(it.blk);
                    const int nm = o.f ? o.f->nm : 1;
                    const int p0 = o.plo[bk], np = o.plo[bk + 1] - p0;
                    const auto [m, n, ldc] = o.mnl[bk];
                    long tw = tpos[static_cast<std::size_t>(q)], pw = ppos[static_cast<std::size_t>(q)];
                    for (int mb = 0; mb < nm; ++mb) {
                        const int lo = static_cast<int>(pw), hi = static_cast<int>(pw + np);
                        for (int x = 0; x < np; ++x) {
                            const std::size_t px = static_cast<std::size_t>(p0 + x);
                            tile::Prod y = o.prod[px];
                            if (o.f) { // the member's own operand (and its run where it is stored the other way round)
                                const MatvecPlan::G1& e0 = plan.g1[static_cast<std::size_t>(o.tent[px])];
                                const MatvecPlan::G1& e =
                                    plan.g1[static_cast<std::size_t>(o.tent[px] + static_cast<long>(mb) * o.f->n1)];
                                if (stored_tr(e.b_op) == stored_tr(e0.b_op))
                                    (e.op_left ? y.a : y.b) = ops.rows_from(e.b_op, e.b_row, e.b_ld);
                                else
                                    y = prod_of(entry_run(e, st),
                                                false,
                                                im.d_psi + e.a_off,
                                                ops.rows_from(e.b_op, e.b_row, e.b_ld));
                            }
                            prods[static_cast<std::size_t>(pw + x)] = y;
                        }
                        double* const c = o.c_of[bk] + (o.f ? static_cast<long>(mb) * o.f->du : 0L);
                        tile::for_each_tile(m, n, [&](int m0, int n0, int mt, int nt, int shape) {
                            tiles[static_cast<std::size_t>(tw++)] =
                                {c, o.work[bk], ldc, m0, n0, mt, nt, o.beta[bk], lo, hi, hi, hi, shape, o.steps[bk]};
                        });
                        pw += np;
                    }
                }
            }
            else {
                // stage 2 into σ: per V block the σ blocks the chunk reduces it into; the reductions of
                // U slots, and of V slots no stage-2 product writes (the pre-sums of terms with the
                // identity on both blocks), are additions of their σ block. A reduction reads a V slot
                // of its own unit: a family segment matches its template (member 0) once and its other
                // members by their position, the other entries through their V offsets.
                const int e0 = pc.g2_lo, e1 = pc.g2_hi;
                std::unordered_map<long, int> id; // σ block → block
                std::vector<double*> c_of;
                std::vector<std::array<int, 3>> mnl;
                const auto block_of = [&](long s_off, int rows, int cols) {
                    const auto [it, fresh] = id.try_emplace(s_off, static_cast<int>(c_of.size()));
                    if (fresh) {
                        c_of.push_back(im.d_sig + s_off);
                        mnl.push_back({rows, cols, cols});
                    }
                    return it->second;
                };
                // A segment's template: per template stage-2 entry i its target reductions
                // tj[tlo[i], tlo[i + 1]) (template indices, in plan order) and its run; per template
                // reduction its σ block and whether it is an addition.
                struct Seg {
                    const MatvecPlan::FamSeg* f;
                    std::vector<int> tlo, tj, blk;
                    std::vector<char> add;
                    std::vector<GemmRun> run;
                };
                std::vector<Seg> segs;
                for (int k = fam_lo[cs / 2]; k < fam_lo[cs / 2 + 1]; ++k) {
                    const MatvecPlan::FamSeg& f = plan.fams[static_cast<std::size_t>(k)];
                    Seg sg{&f, std::vector<int>(static_cast<std::size_t>(f.n2) + 1, 0), {}, {}, {}, {}};
                    std::vector<std::pair<long, int>> w; // (V offset, template entry)
                    for (int i = 0; i < f.n2; ++i)
                        w.push_back({plan.g2[static_cast<std::size_t>(f.g2 + i)].v_off, i});
                    std::sort(w.begin(), w.end());
                    // template reduction → the entries that write its V slot (several O^L blocks may add into
                    // one slot), [wlo, whi) in w
                    std::vector<std::array<int, 2>> wr(static_cast<std::size_t>(f.nr), {0, 0});
                    sg.blk.resize(static_cast<std::size_t>(f.nr));
                    sg.add.resize(static_cast<std::size_t>(f.nr));
                    for (int j = 0; j < f.nr; ++j) {
                        const MatvecPlan::Red& e = plan.red[static_cast<std::size_t>(f.red + j)];
                        sg.blk[static_cast<std::size_t>(j)] = block_of(e.s_off, e.rows, e.cols);
                        const auto lo = std::lower_bound(w.begin(), w.end(), std::make_pair(e.v_off, -1));
                        auto hi = lo;
                        while (!e.from_u && hi != w.end() && hi->first == e.v_off)
                            ++hi;
                        const bool tgt = hi != lo;
                        wr[static_cast<std::size_t>(j)] = {static_cast<int>(lo - w.begin()),
                                                           static_cast<int>(hi - w.begin())};
                        sg.add[static_cast<std::size_t>(j)] = tgt ? 0 : 1;
                        for (auto it = lo; it != hi; ++it)
                            ++sg.tlo[static_cast<std::size_t>(it->second) + 1];
                    }
                    for (int i = 0; i < f.n2; ++i)
                        sg.tlo[static_cast<std::size_t>(i) + 1] += sg.tlo[static_cast<std::size_t>(i)];
                    sg.tj.resize(static_cast<std::size_t>(sg.tlo.back()));
                    std::vector<int> pos(sg.tlo.begin(), sg.tlo.end() - 1);
                    for (int j = 0; j < f.nr; ++j)
                        for (int x = wr[static_cast<std::size_t>(j)][0]; x < wr[static_cast<std::size_t>(j)][1]; ++x)
                            sg.tj[static_cast<std::size_t>(
                                pos[static_cast<std::size_t>(w[static_cast<std::size_t>(x)].second)]++)] = j;
                    for (int i = 0; i < f.n2; ++i)
                        sg.run.push_back(entry_run(plan, plan.g2[static_cast<std::size_t>(f.g2 + i)], st));
                    segs.push_back(std::move(sg));
                }
                // per segment: its template's (entry, reduction) pairs grouped by σ block (entry order inside a
                // block), and its additions (template reductions that add)
                struct SegBlocks {
                    std::vector<int> blk, lo{0}; // the blocks it reaches, each its pairs [lo, lo + 1)
                    std::vector<std::array<int, 2>> ij;
                    std::vector<int> addj;
                };
                std::vector<SegBlocks> sbs(segs.size());
                for (std::size_t k = 0; k < segs.size(); ++k) {
                    const Seg& sg = segs[k];
                    SegBlocks& o = sbs[k];
                    std::vector<std::array<int, 3>> t3; // (block, entry, reduction) in entry order
                    for (int i = 0; i < sg.f->n2; ++i)
                        for (int t = sg.tlo[static_cast<std::size_t>(i)]; t < sg.tlo[static_cast<std::size_t>(i) + 1];
                             ++t) {
                            const int j = sg.tj[static_cast<std::size_t>(t)];
                            t3.push_back({sg.blk[static_cast<std::size_t>(j)], i, j});
                        }
                    std::stable_sort(t3.begin(), t3.end(), [](const auto& x, const auto& y) { return x[0] < y[0]; });
                    for (std::size_t x = 0; x < t3.size(); ++x) {
                        if (x == 0 || t3[x][0] != t3[x - 1][0]) {
                            o.blk.push_back(t3[x][0]);
                            o.lo.push_back(o.lo.back());
                        }
                        o.ij.push_back({t3[x][1], t3[x][2]});
                        ++o.lo.back();
                    }
                    for (int j = 0; j < sg.f->nr; ++j)
                        if (sg.add[static_cast<std::size_t>(j)])
                            o.addj.push_back(j);
                }
                // the units in entry order: a stage-2 entry outside the segments, or a whole segment (−1 − k)
                std::vector<int> unit;
                {
                    std::size_t k = 0;
                    for (int q = e0; q < e1;) {
                        if (k < segs.size() && q == segs[k].f->g2) {
                            unit.push_back(-1 - static_cast<int>(k));
                            q += segs[k].f->nm * segs[k].f->n2;
                            ++k;
                            continue;
                        }
                        unit.push_back(q++);
                    }
                    for (; k < segs.size(); ++k) // a segment without stage-2 entries
                        unit.push_back(-1 - static_cast<int>(k));
                }
                // the other entries: their V offsets, their targets sorted by V offset
                std::vector<long> written;
                for (const int u : unit)
                    if (u >= 0)
                        written.push_back(plan.g2[static_cast<std::size_t>(u)].v_off);
                if (!std::is_sorted(written.begin(), written.end()))
                    std::sort(written.begin(), written.end());
                struct Target {
                    long v_off;
                    int blk;
                    double zeta;
                    int order;
                };
                std::vector<Target> to;
                std::vector<std::pair<int, tile::Prod>> adds; // (block, addition) in plan order
                {
                    std::size_t k = 0;
                    for (int x = pc.red_lo; x < pc.red_hi;) {
                        if (k < segs.size() && x == segs[k].f->red) { // a segment's additions, member by member
                            const MatvecPlan::FamSeg& f = *segs[k].f;
                            for (int m = 0; m < f.nm; ++m)
                                for (const int j : sbs[k].addj) {
                                    const MatvecPlan::Red& e = plan.red[static_cast<std::size_t>(f.red + m * f.nr + j)];
                                    adds.push_back({segs[k].blk[static_cast<std::size_t>(j)],
                                                    {nullptr,
                                                     (e.from_u ? im.d_U : im.d_V) + e.v_off,
                                                     e.zeta,
                                                     0,
                                                     e.cols,
                                                     0,
                                                     0,
                                                     0}});
                                }
                            x += f.nm * f.nr;
                            ++k;
                            continue;
                        }
                        const MatvecPlan::Red& e = plan.red[static_cast<std::size_t>(x)];
                        const bool add = e.from_u || !std::binary_search(written.begin(), written.end(), e.v_off);
                        const int b = block_of(e.s_off, e.rows, e.cols);
                        if (add)
                            adds.push_back(
                                {b, {nullptr, (e.from_u ? im.d_U : im.d_V) + e.v_off, e.zeta, 0, e.cols, 0, 0, 0}});
                        else
                            to.push_back({e.v_off, b, e.zeta, static_cast<int>(to.size())});
                        ++x;
                    }
                }
                std::sort(to.begin(), to.end(), [](const Target& x, const Target& y) {
                    return x.v_off != y.v_off ? x.v_off < y.v_off : x.order < y.order;
                });
                // an entry outside the segments: its targets (block, weight) in plan order
                const auto targets = [&](int q, auto&& fn) {
                    const auto rg =
                        std::equal_range(to.begin(),
                                         to.end(),
                                         Target{plan.g2[static_cast<std::size_t>(q)].v_off, 0, 0.0, 0},
                                         [](const Target& x, const Target& y) { return x.v_off < y.v_off; });
                    for (auto t = rg.first; t != rg.second; ++t)
                        fn(t->blk, t->zeta);
                };
                // the products of every (entry, target), counted per σ block and part (contiguous unit ranges, as
                // tasks; a segment counts its template's pairs once per member), then filled in entry order: a part's
                // products of a block follow the previous part's
                const std::size_t nb = c_of.size();
                const long nu = static_cast<long>(unit.size());
                const int np = static_cast<int>(std::clamp<long>(static_cast<long>(e1 - e0) / 65536, 1, 16));
                const auto part_lo = [&](int p) { return static_cast<long>(nu * p / np); };
                std::vector<int> cnt(static_cast<std::size_t>(np) * nb, 0);
                task_mark[cs][0] = cprof_now() - t_task;
#pragma omp taskloop grainsize(1) default(shared)
                for (int p = 0; p < np; ++p) {
                    int* c = cnt.data() + static_cast<std::size_t>(p) * nb;
                    for (long x = part_lo(p); x < part_lo(p + 1); ++x) {
                        const int u = unit[static_cast<std::size_t>(x)];
                        if (u >= 0) {
                            targets(u, [c](int b, double) { ++c[b]; });
                            continue;
                        }
                        const SegBlocks& o = sbs[static_cast<std::size_t>(-1 - u)];
                        const int nm = segs[static_cast<std::size_t>(-1 - u)].f->nm;
                        for (std::size_t y = 0; y < o.blk.size(); ++y)
                            c[o.blk[y]] += nm * (o.lo[y + 1] - o.lo[y]);
                    }
                }
                std::vector<int> lo(nb + 1, 0), aw(nb + 1, 0);
                for (std::size_t b = 0; b < nb; ++b) {
                    lo[b + 1] = lo[b];
                    for (int p = 0; p < np; ++p) {
                        int& c = cnt[static_cast<std::size_t>(p) * nb + b];
                        const int n = c;
                        c = lo[b + 1]; // the part's first slot in the block
                        lo[b + 1] += n;
                    }
                }
                for (const auto& [b, x] : adds)
                    ++aw[static_cast<std::size_t>(b) + 1];
                for (std::size_t b = 1; b <= nb; ++b)
                    aw[b] += aw[b - 1];
                std::vector<int> afill(aw.begin(), aw.end() - 1);
                std::vector<tile::Prod> by_block(static_cast<std::size_t>(lo[nb])),
                    add_block(static_cast<std::size_t>(aw[nb]));
                // an entry's product with its run (a member runs its template's run unless its operand is stored the
                // other way round: the run's transpose and leading dimension follow the storage)
                const auto product = [&](const MatvecPlan::G2& e, const GemmRun* trun, int top) {
                    const GemmRun g = trun && stored_tr(e.a_op) == stored_tr(top) ? *trun : entry_run(plan, e, st);
                    return prod_of(g,
                                   true,
                                   ops.rows_from(e.a_op, e.a_row, e.a_ld),
                                   (e.b_psi ? im.d_psi
                                    : e.b_v ? im.d_V
                                            : im.d_U)
                                       + e.b_off);
                };
#pragma omp taskloop grainsize(1) default(shared)
                for (int p = 0; p < np; ++p) {
                    int* fill = cnt.data() + static_cast<std::size_t>(p) * nb;
                    for (long x = part_lo(p); x < part_lo(p + 1); ++x) {
                        const int u = unit[static_cast<std::size_t>(x)];
                        if (u >= 0) {
                            const MatvecPlan::G2& e = plan.g2[static_cast<std::size_t>(u)];
                            tile::Prod pr{};
                            bool made = false;
                            targets(u, [&](int b, double zeta) {
                                if (!made) {
                                    pr = product(e, nullptr, 0);
                                    made = true;
                                }
                                tile::Prod y = pr;
                                y.alpha *= zeta;
                                by_block[static_cast<std::size_t>(fill[b]++)] = y;
                            });
                            continue;
                        }
                        // a segment: per block, member by member, its template's pairs; the members in parallel, each
                        // at its place (the block's segment range holds the members one after the other)
                        const std::size_t k = static_cast<std::size_t>(-1 - u);
                        const Seg& sg = segs[k];
                        const SegBlocks& o = sbs[k];
                        const MatvecPlan::FamSeg& f = *sg.f;
                        std::vector<int> base(o.blk.size());
                        for (std::size_t y = 0; y < o.blk.size(); ++y) {
                            base[y] = fill[o.blk[y]];
                            fill[o.blk[y]] += f.nm * (o.lo[y + 1] - o.lo[y]);
                        }
#pragma omp taskloop grainsize(4) default(shared)
                        for (int m = 0; m < f.nm; ++m)
                            for (std::size_t y = 0; y < o.blk.size(); ++y) {
                                const int n = o.lo[y + 1] - o.lo[y];
                                int at = base[y] + m * n;
                                for (int t = o.lo[y]; t < o.lo[y + 1]; ++t) {
                                    const auto [i, j] = o.ij[static_cast<std::size_t>(t)];
                                    const MatvecPlan::G2& e = plan.g2[static_cast<std::size_t>(f.g2 + m * f.n2 + i)];
                                    tile::Prod pr = product(e,
                                                            &sg.run[static_cast<std::size_t>(i)],
                                                            plan.g2[static_cast<std::size_t>(f.g2 + i)].a_op);
                                    pr.alpha *= plan.red[static_cast<std::size_t>(f.red + m * f.nr + j)].zeta;
                                    by_block[static_cast<std::size_t>(at++)] = pr;
                                }
                            }
                    }
                }
                for (const auto& [b, x] : adds)
                    add_block[static_cast<std::size_t>(afill[static_cast<std::size_t>(b)]++)] = x;
                task_mark[cs][1] = cprof_now() - t_task;
                cut(tiles, prods, by_block, lo, add_block, aw, c_of, mnl, std::vector<int>(nb, 1));
            }
            task_s[cs] = cprof_now() - t_task;
        };
        // the tasks by their estimated cost, the heaviest first, so that the threads freed at the end help the last
        // one's parts: stage 1 its entries three times over (its cut emits the tiles of tall merged blocks), stage 2
        // its entries and reductions
        std::vector<std::pair<long, std::size_t>> order(2 * nck);
        for (std::size_t cs = 0; cs < 2 * nck; ++cs) {
            const MatvecPlan::Chunk& pc = plan.chunks[cs / 2];
            order[cs] = {cs % 2 == 0 ? 3L * (pc.g1_hi - pc.g1_lo)
                                     : static_cast<long>(pc.g2_hi - pc.g2_lo) + (pc.red_hi - pc.red_lo),
                         cs};
        }
        std::sort(order.begin(), order.end(), [](const auto& x, const auto& y) {
            return x.first != y.first ? x.first > y.first : x.second < y.second;
        });
#pragma omp parallel
#pragma omp single
        for (std::size_t x = 0; x < order.size(); ++x) {
            const std::size_t cs = order[x].second;
#pragma omp task firstprivate(cs) default(shared)
            build(cs);
        }
        if (!task_s.empty()) {
            const std::size_t x =
                static_cast<std::size_t>(std::max_element(task_s.begin(), task_s.end()) - task_s.begin());
            cprof_add("mvctor/tiles-task-max", task_s[x]);
            if (prof_level() >= 3 && compop_mpi().rank == 0)
                std::fprintf(stderr,
                             "    [debug] tiles: longest task stage %zu chunk %zu of %zu: prep %.3f · products %.3f · "
                             "cut %.3f s "
                             "· %zu tiles %zu products\n",
                             x % 2 + 1,
                             x / 2,
                             nck,
                             task_mark[x][0],
                             task_mark[x][1] - task_mark[x][0],
                             task_s[x] - task_mark[x][1],
                             ctiles[x].size(),
                             cprods[x].size());
        }
        double task_sum = 0.0;
        for (const double t : task_s)
            task_sum += t;
        cprof_add("mvctor/tiles-task-sum", task_sum);
        // the chunks' programs end to end on the device, each uploaded in place, its product indices moved by
        // the products before it
        std::vector<std::size_t> tlo(2 * nck + 1, 0), plo(2 * nck + 1, 0);
        for (std::size_t cs = 0; cs < 2 * nck; ++cs) {
            tlo[cs + 1] = tlo[cs] + ctiles[cs].size();
            plo[cs + 1] = plo[cs] + cprods[cs].size();
        }
        im.f1.assign(nck + 1, 0);
        im.f2.assign(nck, 0);
        for (std::size_t cs = 0; cs < 2 * nck; ++cs)
            (cs % 2 == 0 ? im.f1[cs / 2] : im.f2[cs / 2]) = static_cast<int>(tlo[cs]);
        im.f1[nck] = static_cast<int>(tlo[2 * nck]);
#pragma omp parallel for schedule(dynamic, 1)
        for (std::size_t cs = 0; cs < 2 * nck; ++cs) {
            const int pb = static_cast<int>(plo[cs]);
            for (tile::Tile& t : ctiles[cs]) {
                t.lo += pb;
                t.hi += pb;
                t.ilo += pb;
                t.ihi += pb;
            }
        }
        CProfScope _u("mvctor/tiles-upload");
        im.d_ft = static_cast<tile::Tile*>(pool_get(30, std::max<std::size_t>(tlo[2 * nck], 1) * sizeof(tile::Tile)));
        im.d_fp = static_cast<tile::Prod*>(pool_get(31, std::max<std::size_t>(plo[2 * nck], 1) * sizeof(tile::Prod)));
        for (std::size_t cs = 0; cs < 2 * nck; ++cs) {
            gpu_lane_upload(im.d_ft + tlo[cs], ctiles[cs].data(), ctiles[cs].size() * sizeof(tile::Tile));
            gpu_lane_upload(im.d_fp + plo[cs], cprods[cs].data(), cprods[cs].size() * sizeof(tile::Prod));
            ctiles[cs] = {};
            cprods[cs] = {};
        }
    }
    im.bound_a = 1;
    if (im.kcap > 1) { // the Ψ/U/V pointers of a > 1 columns (the operator pointers are shared)
        if (im.n_g1) {
            im.d_A1w = static_cast<const double**>(pool_get(8, im.n_g1 * sizeof(double*)));
            im.d_C1w = static_cast<double**>(pool_get(9, im.n_g1 * sizeof(double*)));
        }
        if (im.n_g2) {
            im.d_B2w = static_cast<const double**>(pool_get(10, im.n_g2 * sizeof(double*)));
            im.d_C2w = static_cast<double**>(pool_get(11, im.n_g2 * sizeof(double*)));
        }
    }
    // pipeline runs the schedule; the entry orders are bound: drop them
    sched.release_orders();
    im.run_schedule = std::move(sched);
}

void GpuExecutor::stream_slice(const double* dev, std::size_t lo, std::size_t hi) {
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
        check_gpu(gpu_malloc(&buf, bytes, MemTag::MatvecWork), "stream forming descriptors");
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
        check_gpu(cudaMemcpy(d_src, hs.data(), nf * sizeof(double*), cudaMemcpyHostToDevice), "H2D stream src");
        check_gpu(cudaMemcpy(d_w, hw.data(), nf * sizeof(double), cudaMemcpyHostToDevice), "H2D stream w");
        check_gpu(cudaMemcpy(d_tr, htr.data(), nf * sizeof(int), cudaMemcpyHostToDevice), "H2D stream tr");
        check_gpu(cudaMemcpy(d_dst, gd.data(), ng * sizeof(double*), cudaMemcpyHostToDevice), "H2D stream dst");
        std::vector<int> gi;
        gi.reserve(5ul * ng);
        for (const std::vector<int>* v : {&ge, &gr, &gc, &glo, &ghi})
            gi.insert(gi.end(), v->begin(), v->end());
        check_gpu(cudaMemcpy(d_gi, gi.data(), gi.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D stream groups");
        form_grouped_kernel<<<dim3(ng, std::min(max_rows, 128)), 128>>>(d_dst,
                                                                        d_gi,
                                                                        d_gi + ng,
                                                                        d_gi + 2ul * ng,
                                                                        d_gi + 3ul * ng,
                                                                        d_gi + 4ul * ng,
                                                                        d_src,
                                                                        d_w,
                                                                        d_tr,
                                                                        nullptr,
                                                                        nullptr,
                                                                        nullptr,
                                                                        ng,
                                                                        /*accumulate=*/1);
        check_gpu(cudaGetLastError(), "form_grouped stream");
        check_gpu(cudaDeviceSynchronize(), "sync stream form");
        gpu_free(buf);
    }
    check_gpu(cudaDeviceSynchronize(), "stream slice done");
}

GpuExecutor::~GpuExecutor() {
    impl_->drop_graphs();
    delete impl_;
}

// Cumulative FP64 GEMM work executed by GpuExecutor::apply: Σ 2·m·n·k over the plan's real
// GEMMs (identity copies excluded), accumulated per apply. The sweep summary divides the delta by
// the gemm seconds → achieved TFLOPS.
namespace {
double g_comp_flops = 0.0;
// GEMM entries, batched calls, reduction work chunks, reduction pairs.
double g_comp_counts[4] = {};
double g_comp_fam_flops[8] = {};
std::unordered_map<int, double> g_comp_key_flops;
} // namespace
double gpu_comp_gemm_flops() {
    return g_comp_flops;
}
double gpu_comp_upload_bytes() {
    return g_comp_upload;
}
void gpu_comp_counts(double out[4]) {
    for (int i = 0; i < 4; ++i)
        out[i] = g_comp_counts[i];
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
// Shared by apply_host (host pointers, PCIe in/out) and apply_device (device pointers, D2D in/out).
void GpuExecutor::bind_cols(int a) {
    Impl& im = *impl_;
    if (a == im.bound_a || a == 1)
        return;
    const auto widen = [](const double* const* one,
                          double** wide,
                          int n,
                          const double* base,
                          long len,
                          const double* base2,
                          long len2,
                          const double* base3,
                          long a) {
        if (n > 0)
            widen_ptr_kernel<<<std::min((n + 255) / 256, 4096), 256>>>(one, wide, n, base, len, base2, len2, base3, a);
    };
    widen(im.d_A1, const_cast<double**>(im.d_A1w), im.n_g1, im.d_psi, im.total_psi, nullptr, 0, nullptr, a);
    widen(im.d_C1, im.d_C1w, im.n_g1, im.d_U, im.total_U, nullptr, 0, nullptr, a);
    // stage 2 reads Ψ, U or a pre-sum slot of V
    widen(im.d_B2, const_cast<double**>(im.d_B2w), im.n_g2, im.d_psi, im.total_psi, im.d_U, im.total_U, im.d_V, a);
    widen(im.d_C2, im.d_C2w, im.n_g2, im.d_V, im.total_V, nullptr, 0, nullptr, a);
    check_gpu(cudaGetLastError(), "widen pointers");
    im.bound_a = a;
}

void GpuExecutor::pipeline(int a) {
    Impl& im = *impl_;
    g_comp_flops += im.plan_flops * a;
    g_comp_counts[0] += static_cast<double>(im.n_g1 + im.n_g2) * a;
    g_comp_counts[1] += static_cast<double>(im.run_schedule.g1.size() + im.run_schedule.g2.size());
    g_comp_counts[2] += im.h_rg_cpre.empty() ? 0.0 : static_cast<double>(im.h_rg_cpre.back()) * a;
    g_comp_counts[2] += im.h_pg_cpre.empty() ? 0.0 : static_cast<double>(im.h_pg_cpre.back()) * a;
    g_comp_counts[3] += im.red_pairs * a;
    for (int i = 0; i < 8; ++i)
        g_comp_fam_flops[i] += im.fam_flops[i] * a;
    for (const auto& kf : im.key_flops)
        g_comp_key_flops[kf.first] += kf.second * a;
    const double one = 1.0, zero = 0.0;
    const long wa = a;
    if (a > 1)
        bind_cols(a);
    const double** A1 = a > 1 ? im.d_A1w : im.d_A1;
    double** C1 = a > 1 ? im.d_C1w : im.d_C1;
    const double** B2 = a > 1 ? im.d_B2w : im.d_B2;
    double** C2 = a > 1 ? im.d_C2w : im.d_C2;

    const bool multi = g_gs.ensure();
    // CUDA graphs: an executor of one column captures each multi-run stage at its first apply and
    // launches the graphs from then on. With more columns the first apply of a column count issues
    // the stages directly and the second captures them, so the alternating counts of a block apply
    // (its remainder chunk) never capture at every apply.
    const bool graphs = multi && compop_cfg().matvec_graph != 0 && !im.graph_off;
    const bool first = !im.applied && im.kcap == 1;
    if (graphs && a != im.graph_a) {
        im.drop_graphs();
        im.graph_a = a;
        im.graph_applies = 0;
    }
    if (graphs)
        im.graphs.resize(2 * im.run_schedule.chunks.size(), nullptr);
    const bool use_graphs = graphs && (im.graph_applies > 0 || first);
    im.applied = true;
    // One GEMM stage's runs of a chunk, one batched GEMM each, issued on the schedule's lanes (the
    // concurrent streams; fork from / join back into the default stream, so the kernels around the
    // stage stay ordered). Same-color runs write disjoint C slots; colour 0 is every slot's first
    // writer and covers it, so it overwrites (beta 0) and no U/V zeroing is needed; a run marked
    // join starts a new color, whose GEMMs accumulate into the same slots, so the lanes join first. The
    // lane assignment never changes any C slot's accumulation order → bit-identical to the
    // sequential issue. A failed stream setup falls back to the default stream. A stage graph
    // holds the same calls on the same lanes, so its launches give the same bits.
    // graph: null = direct calls; else the stage's graph slot, captured when empty, then launched.
    // graph_s: the host seconds of the stage's capture and instantiation (profiling), which the
    // GEMM bucket leaves out.
    const bool gprof = bsprof_on();
    double graph_s = 0.0;
    auto run_stage = [&](const std::vector<GemmRun>& runs,
                         int lo,
                         int hi,
                         bool stage2,
                         const double** dA,
                         const double** dB,
                         double** dC,
                         cudaGraphExec_t* graph) {
        if (lo >= hi)
            return;
        // The stage's arrays hold X (Ψ or U) in dA at stage 1 and in dB at stage 2, the stored
        // operand in the other: a run whose operand side is not the stage's own swaps them.
        // X · op(O) has a times the rows, op(O) · X a times the columns.
        auto issue = [&](cublasHandle_t h, const GemmRun& g, const GemmArgs& ga) {
            const bool swap = g.op_left != stage2;
            const int gm = g.op_left ? 1 : a, gn = g.op_left ? a : 1;
            return cublasDgemmBatched(h,
                                      ga.opB,
                                      ga.opA,
                                      g.n * gn,
                                      g.m * gm,
                                      g.k,
                                      &g.alpha,
                                      (swap ? dA : dB) + g.lo,
                                      ga.ldb,
                                      (swap ? dB : dA) + g.lo,
                                      ga.lda,
                                      g.color == 0 ? &zero : &one,
                                      dC + g.lo,
                                      ga.ldc,
                                      g.hi - g.lo);
        };
        if (!multi || hi - lo == 1) {
            for (int gi = lo; gi < hi; ++gi) {
                const GemmRun& g = runs[static_cast<std::size_t>(gi)];
                check_blas(issue(blas_handle(), g, gemm_args(g, a)), "bs stage");
            }
            return;
        }
        // The runs forked from and joined back into `main` (the default stream, or the capture
        // stream of a graph).
        auto issue_on = [&](cudaStream_t main) {
            auto fork = [&] {
                check_gpu(cudaEventRecord(g_gs.fork_ev, main), "gemm fork");
                for (int s = 0; s < GemmStreams::N; ++s)
                    check_gpu(cudaStreamWaitEvent(g_gs.str[s], g_gs.fork_ev, 0), "gemm fork wait");
            };
            auto join = [&] {
                for (int s = 0; s < GemmStreams::N; ++s) {
                    check_gpu(cudaEventRecord(g_gs.ev[s], g_gs.str[s]), "gemm join ev");
                    check_gpu(cudaStreamWaitEvent(main, g_gs.ev[s], 0), "gemm join wait");
                }
            };
            fork();
            for (int gi = lo; gi < hi; ++gi) {
                const GemmRun& g = runs[static_cast<std::size_t>(gi)];
                if (g.join) { // ordered accumulation
                    join();
                    fork();
                }
                const GemmArgs ga = gemm_args(g, a);
                const cublasStatus_t st = issue(g_gs.hb[g.lane], g, ga);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    std::fprintf(stderr,
                                 "[cd-dev] rank %d BAD GROUP: m=%d n=%d k=%d lda=%d ldb=%d ldc=%d "
                                 "cnt=%d opA=%d opB=%d alpha=%.3g cols=%d\n",
                                 compop_mpi().rank,
                                 g.m,
                                 g.n,
                                 g.k,
                                 ga.lda,
                                 ga.ldb,
                                 ga.ldc,
                                 g.hi - g.lo,
                                 int(ga.opA),
                                 int(ga.opB),
                                 g.alpha,
                                 a);
                    check_blas(st, "bs stage (stream)");
                }
            }
            join();
        };
        if (graph && *graph) {
            check_gpu(cudaGraphLaunch(*graph, 0), "gemm stage graph");
            return;
        }
        const double tg0 = graph && gprof ? bsprof_now() : 0.0;
        if (graph && cudaStreamBeginCapture(g_gs.cap, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            issue_on(g_gs.cap);
            cudaGraph_t g = nullptr;
            cudaGraphExec_t x = nullptr;
            const bool ok =
                cudaStreamEndCapture(g_gs.cap, &g) == cudaSuccess && g && cudaGraphInstantiate(&x, g, 0) == cudaSuccess;
            if (g)
                cudaGraphDestroy(g);
            if (gprof)
                graph_s += bsprof_now() - tg0;
            if (ok) {
                *graph = x;
                check_gpu(cudaGraphLaunch(x, 0), "gemm stage graph");
                return;
            }
        }
        if (graph) { // the capture failed: direct calls from now on
            cudaGetLastError();
            im.graph_off = true;
        }
        issue_on(0);
    };

    // Per-phase timing (profiling on): a sync-then-clock so each region's wall-clock is its real
    // GPU execution, not just the async launch. The syncs serialize the (already non-overlapped)
    // pipeline — profiling-mode only; correctness/result unchanged.
    const bool prof = bsprof_on();
    const bool dump = !im.dump_path.empty();
    if (dump) {
        ++im.dump_meas.applies;
        im.dump_meas.cols += a;
    }
    // The label names the preceding async phase — an illegal-access fault surfacing at this sync
    // then identifies the faulting kernel (async errors are reported at the next sync point).
    auto mark = [&](const char* phase) -> double {
        if (prof)
            check_gpu(cudaStreamSynchronize(0), phase);
        return prof ? bsprof_now() : 0.0;
    };
    double tp = prof ? bsprof_now() : 0.0;
    const double t_apply0 = tp;

    // σ accumulates across chunks → zero it once, up front.
    check_gpu(cudaMemset(im.d_sig, 0, im.total_sig * wa * sizeof(double)), "memset sig");

    // Process terms chunk-by-chunk, reusing the bounded U/V buffers: per chunk, zero
    // U/V, run the chunk's identity copies + colored GEMMs (stage 1 → U, stage 2 → V), then
    // accumulate ζ·V into σ. Equivalent to an all-terms pass, but VRAM ~ one chunk, not nterm.
    for (std::size_t kc = 0; kc < im.run_schedule.chunks.size(); ++kc) {
        const ExecChunk& c = im.run_schedule.chunks[kc];
        double* const ub = im.d_U;
        double* const vb = im.d_V;
        // Rolling forming (resident mode: win_doubles == 0 and no forming runs → no-ops): zero
        // the chunk's window prefix (covers zero-contribution outputs), then re-form this chunk's
        // comp-op blocks (grouped kernel, register accumulation). Runs inside every apply.
        double* const wb = im.d_win;
        const int fg_lo = im.fg_base + c.cform_lo;
        const int nfo = c.cform_hi - c.cform_lo;
        // Cached window (see Impl::h_cache): once this chunk's window has been formed, later
        // applies copy it back instead of re-forming it. The copy rides the same lane and the same
        // events as the forming it replaces, so the stage ordering below is unchanged.
        const long coff = (im.cache_off.size() > kc) ? im.cache_off[kc] : -1;
        const bool from_cache = im.cache_filled && coff >= 0 && c.win_doubles > 0;
        if (from_cache) {
            check_gpu(cudaMemcpyAsync(wb,
                                      im.h_cache + coff,
                                      static_cast<std::size_t>(c.win_doubles) * sizeof(double),
                                      cudaMemcpyHostToDevice,
                                      cudaStream_t{0}),
                      "H2D cached window");
        }
        else {
            if (c.win_doubles)
                check_gpu(
                    cudaMemsetAsync(wb, 0, static_cast<std::size_t>(c.win_doubles) * sizeof(double), cudaStream_t{0}),
                    "memset win");
            if (nfo) {
                form_grouped_kernel<<<dim3(nfo, std::min(im.fg_max_rows, 128)), 128, 0, cudaStream_t{0}>>>(
                    im.d_fg_dst + fg_lo,
                    im.d_fg_elems + fg_lo,
                    im.d_fg_rows + fg_lo,
                    im.d_fg_cols + fg_lo,
                    im.d_fg_clo + fg_lo,
                    im.d_fg_chi + fg_lo,
                    im.d_cf_src,
                    im.d_cf_w,
                    im.d_cf_tr,
                    im.d_cf_cnt,
                    im.d_cf_stride,
                    im.d_cf_wv,
                    nfo,
                    /*accumulate=*/0);
            }
            if (coff >= 0 && c.win_doubles > 0) // first pass: keep it for the applies to come
                check_gpu(cudaMemcpyAsync(im.h_cache + coff,
                                          wb,
                                          static_cast<std::size_t>(c.win_doubles) * sizeof(double),
                                          cudaMemcpyDeviceToHost,
                                          cudaStream_t{0}),
                          "D2H window cache");
        }
        {
            double t = prof ? mark("prof sync (forming)") : 0.0;
            if (prof) {
                bsprof_add(BsPhase::Kern, t - tp);
                if (dump)
                    im.dump_meas.kern_s += t - tp;
                g_mv_kern[0] += t - tp;
                tp = t;
            }
        }
        // Stage 1: U = sgn · Ψ_block · op(O^R), or sgn · op(O^L) · Ψ_block for a chain in the other
        // order. (Identity-O^R terms have no stage-1 entries — their stage-2 GEMMs read the packed Ψ
        // directly.) Fused: one tile kernel over the chunk's U slots.
        const bool fused = im.fused && a == 1;
        if (fused)
            tile::launch(im.d_ft + im.f1[kc], im.f2[kc] - im.f1[kc], im.d_fp, cudaStream_t{0});
        else
            run_stage(im.run_schedule.g1,
                      c.g1_lo,
                      c.g1_hi,
                      false,
                      A1,
                      im.d_B1,
                      C1,
                      use_graphs ? &im.graphs[2 * kc] : nullptr);
        {
            double t = prof ? mark("prof sync (stage-1 gemm)") : 0.0;
            if (prof) {
                bsprof_add(BsPhase::Gemm, t - tp - graph_s);
                bsprof_add(BsPhase::Graph, graph_s);
                if (dump)
                    im.dump_meas.gemm1_s += t - tp - graph_s;
                graph_s = 0.0;
                tp = t;
            }
        }

        // Pre-sums: each slot of V = Σ ζ · (U | packed Ψ), in entry order (the gather kernel,
        // overwriting the slot).
        const int npg = c.pre_hi - c.pre_lo;
        if (npg) {
            const long nchunk = im.h_pg_cpre[c.pre_hi] - im.h_pg_cpre[c.pre_lo];
            const int blocks = static_cast<int>(std::min<long>(nchunk > 0 ? nchunk : 1, 131072));
            red_gather_kernel<<<blocks, 128, 0, cudaStream_t{0}>>>(im.d_psi,
                                                                   ub,
                                                                   vb,
                                                                   im.d_pg_soff + c.pre_lo,
                                                                   im.d_pg_len + c.pre_lo,
                                                                   im.d_pg_elo + c.pre_lo,
                                                                   im.d_pg_ehi + c.pre_lo,
                                                                   im.d_pg_cpre + c.pre_lo,
                                                                   im.d_pre_voff,
                                                                   im.d_pre_zeta,
                                                                   nullptr,
                                                                   nullptr,
                                                                   im.d_pg_nt + c.pre_lo,
                                                                   npg,
                                                                   nchunk,
                                                                   wa,
                                                                   /*assign=*/1);
            double t = prof ? mark("prof sync (pre-sum)") : 0.0;
            if (prof) {
                bsprof_add(BsPhase::Kern, t - tp);
                if (dump)
                    im.dump_meas.kern_s += t - tp;
                g_mv_kern[1] += t - tp;
                tp = t;
            }
        }

        // Stage 2: V = op(O^L) · (U | packed Ψ | pre-sum slot), or U · op(O^R) for a chain in the
        // other order. (Identity-O^L terms have no stage-2 entries — the reduction reads their U
        // slots directly.) Fused: one tile kernel straight into σ, the reduction included.
        if (fused)
            tile::launch(im.d_ft + im.f2[kc], im.f1[kc + 1] - im.f2[kc], im.d_fp, cudaStream_t{0});
        else
            run_stage(im.run_schedule.g2,
                      c.g2_lo,
                      c.g2_hi,
                      true,
                      im.d_A2,
                      B2,
                      C2,
                      use_graphs ? &im.graphs[2 * kc + 1] : nullptr);
        {
            double t = prof ? mark("prof sync (stage-2 gemm)") : 0.0;
            if (prof) {
                bsprof_add(BsPhase::Gemm, t - tp - graph_s);
                bsprof_add(BsPhase::Graph, graph_s);
                if (dump)
                    im.dump_meas.gemm2_s += t - tp - graph_s;
                graph_s = 0.0;
                tp = t;
            }
        }

        // ζ-reduction: σ += Σ ζ·(V | U), one gather group per σ block (deterministic — see the
        // kernel). The entry ranges (e_lo/e_hi) index the permuted arrays absolutely; only the
        // group descriptors are chunk-sliced.
        const int nrg = fused ? 0 : c.red_hi - c.red_lo;
        if (nrg) {
            // Adaptive element tiles: parallelism is nrg×tiles×128 threads — few-σ-block bonds
            // (edge/low-sector) need more tiles to fill the device. Determinism is unaffected
            // (each element is still owned by exactly one thread).
            const long nchunk = im.h_rg_cpre[c.red_hi] - im.h_rg_cpre[c.red_lo];
            const int blocks = static_cast<int>(std::min<long>(nchunk > 0 ? nchunk : 1, 131072));
            red_gather_kernel<<<blocks, 128, 0, cudaStream_t{0}>>>(
                vb,
                ub,
                im.d_sig,
                im.d_rg_soff + c.red_lo,
                im.d_rg_len + c.red_lo,
                im.d_rg_elo + c.red_lo,
                im.d_rg_ehi + c.red_lo,
                im.d_rg_cpre + c.red_lo,
                im.d_red_voff,
                im.d_red_zeta,
                im.d_rg_rect ? im.d_rg_rect + 4l * c.red_lo : nullptr,
                im.d_red_win,
                nullptr,
                nrg,
                nchunk,
                wa,
                /*assign=*/0);
        }
        {
            double t = prof ? mark("prof sync (zeta reduction)") : 0.0;
            if (prof) {
                bsprof_add(BsPhase::Kern, t - tp);
                if (dump)
                    im.dump_meas.kern_s += t - tp;
                g_mv_kern[1] += t - tp;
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
    if (graphs)
        ++im.graph_applies;
    if (prof)
        ++g_mv_cnt[0];
    if (prof && dump)
        im.dump_meas.apply_s += tp - t_apply0;
    // The window copies are queued on stream 0 ahead of the next apply's reads, so the ordering
    // holds without an extra fence. From here on the cached chunks are served from host memory.
    if (!im.cache_off.empty())
        im.cache_filled = true;
    check_gpu(cudaGetLastError(), "bs kernel launch");
}

int GpuExecutor::size() const {
    return impl_->total_psi;
}

void GpuExecutor::apply_host(const double* psi, double* sig) {
    Impl& im = *impl_;
    if (im.total_sig == 0)
        return;
    const bool prof = bsprof_on();
    double tp = prof ? bsprof_now() : 0.0;
    check_gpu(cudaMemcpy(im.d_psi, psi, im.total_psi * sizeof(double), cudaMemcpyHostToDevice), "H2D psi");
    if (prof) {
        check_gpu(cudaStreamSynchronize(0), "prof sync");
        const double t = bsprof_now();
        bsprof_add(BsPhase::H2D, t - tp);
    }
    pipeline();
    if (compop_cfg().nan_check)
        audit_apply();
    tp = prof ? bsprof_now() : 0.0;
    check_gpu(cudaMemcpy(sig, im.d_sig, im.total_sig * sizeof(double), cudaMemcpyDeviceToHost), "D2H sig");
    check_gpu(cudaStreamSynchronize(0), "apply drain");
    if (prof)
        bsprof_add(BsPhase::D2H, bsprof_now() - tp);
}

void GpuExecutor::apply_device(const double* d_psi, double* d_sig) {
    Impl& im = *impl_;
    if (im.total_sig == 0)
        return;
    check_gpu(cudaMemcpy(im.d_psi, d_psi, im.total_psi * sizeof(double), cudaMemcpyDeviceToDevice), "D2D psi");
    pipeline();
    if (compop_cfg().nan_check)
        audit_apply();
    check_gpu(cudaMemcpy(d_sig, im.d_sig, im.total_sig * sizeof(double), cudaMemcpyDeviceToDevice), "D2D sig");
}

int GpuExecutor::max_cols() const {
    return impl_->kcap;
}

void GpuExecutor::apply_block_device(const double* X, double* Y, const BlockLayout& l) {
    Impl& im = *impl_;
    if (l.a == 1) {
        apply_device(X, Y);
        return;
    }
    if (l.a <= 0 || im.total_sig == 0)
        return;
    if (l.a > im.kcap)
        throw std::logic_error("GpuExecutor: " + std::to_string(l.a) + " columns in one apply, at most "
                               + std::to_string(im.kcap));
    const int threads = 256;
    const long total = static_cast<long>(l.a) * im.total_psi;
    const int blocks = static_cast<int>(std::min<long>((total + threads - 1) / threads, 65535L));
    wide_copy_kernel<<<blocks, threads>>>(const_cast<double*>(X),
                                          im.d_psi,
                                          im.d_blk,
                                          im.d_blk + im.n_blk + 1,
                                          im.n_blk,
                                          l.a,
                                          static_cast<long>(l.slice),
                                          1);
    check_gpu(cudaGetLastError(), "gather wide");
    pipeline(l.a);
    if (compop_cfg().nan_check)
        audit_apply();
    wide_copy_kernel<<<blocks, threads>>>(Y,
                                          im.d_sig,
                                          im.d_blk,
                                          im.d_blk + im.n_blk + 1,
                                          im.n_blk,
                                          l.a,
                                          static_cast<long>(l.slice),
                                          0);
    check_gpu(cudaGetLastError(), "scatter wide");
}

void GpuExecutor::apply_block_host(const double* X, double* Y, const BlockLayout& l) {
    Impl& im = *impl_;
    if (l.a == 1) {
        apply_host(X, Y);
        return;
    }
    if (l.a <= 0 || im.total_sig == 0)
        return;
    if (l.a > im.kcap)
        throw std::logic_error("GpuExecutor: " + std::to_string(l.a) + " columns in one apply, at most "
                               + std::to_string(im.kcap));
    PsiLayout L; // the packed blocks as far as the gather and the scatter read them
    L.total = im.h_blk_off.back();
    L.blk.resize(im.h_blk_cols.size());
    for (std::size_t b = 0; b < L.blk.size(); ++b) {
        const int len = im.h_blk_off[b + 1] - im.h_blk_off[b];
        L.blk[b].off = im.h_blk_off[b];
        L.blk[b].cols = im.h_blk_cols[b];
        L.blk[b].rows = im.h_blk_cols[b] > 0 ? len / im.h_blk_cols[b] : 0;
    }
    const std::size_t na = static_cast<std::size_t>(l.a);
    std::vector<double> wide(na * static_cast<std::size_t>(std::max(im.total_psi, im.total_sig)));
    L.gather_wide(X, l, wide.data());
    check_gpu(cudaMemcpy(im.d_psi, wide.data(), na * im.total_psi * sizeof(double), cudaMemcpyHostToDevice),
              "H2D psi wide");
    pipeline(l.a);
    if (compop_cfg().nan_check)
        audit_apply();
    check_gpu(cudaMemcpy(wide.data(), im.d_sig, na * im.total_sig * sizeof(double), cudaMemcpyDeviceToHost),
              "D2H sig wide");
    L.scatter_wide(wide.data(), l, Y);
}

// Name the operands holding non-finite values (nan_check) and stop: a non-finite operand makes every
// σ of the bond wrong, so going on would only bury the first evidence.
void GpuExecutor::report_nonfinite_ops(const std::vector<int>& bad, const char* when) const {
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
            // name a source first: a formed operand inherits non-finite values from its inputs
            if (first < 0 || (im.aud_cls[static_cast<std::size_t>(first)] == 'f' && c != 'f'))
                first = static_cast<int>(i);
        }
    if (!n_bad)
        return;
    std::fprintf(stderr,
                 "[nan] rank %d %s: %ld of %zu operands non-finite · uploaded %ld · formed %ld · cre/des region %ld · "
                 "A/B region %ld · other resident %ld · by family a/A/B/S/P/Q/H/? %ld/%ld/%ld/%ld/%ld/%ld/%ld/%ld · "
                 "first source op %d (class %c, family %d, %ld doubles at %p)\n",
                 compop_mpi().rank,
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
void GpuExecutor::audit_apply() {
    Impl& im = *impl_;
    ++im.aud_bond_applies;
    check_gpu(cudaDeviceSynchronize(), "nan audit drain");
    if (!nonfinite_slots({im.d_sig}, {im.total_sig})[0])
        return;
    const bool psi_bad = nonfinite_slots({im.d_psi}, {im.total_psi})[0] != 0;
    const std::vector<int> bad_op = nonfinite_slots(im.aud_dev, im.aud_len);
    long n_op = 0;
    for (int b : bad_op)
        n_op += b;
    // the stage buffers hold the last chunk only
    const MatvecPlan::Chunk* lc = im.aud_chunks.empty() ? nullptr : &im.aud_chunks.back();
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
                 compop_mpi().rank,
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
                const MatvecPlan::G1& e = im.aud_g1[static_cast<std::size_t>(i)];
                if (pos >= e.u_off && pos < e.u_off + static_cast<long>(e.rows) * e.cols) {
                    std::fprintf(stderr,
                                 "[nan]   U@%ld <- G1 %dx%d k=%d a_off=%ld b_op=%d (%c fam %d, operand %s)\n",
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
            const MatvecPlan::G2& e = im.dbg_g2[static_cast<std::size_t>(i)];
            if (pos >= e.v_off && pos < e.v_off + static_cast<long>(e.rows) * e.cols) {
                std::fprintf(stderr,
                             "[nan]   V@%ld <- G2 %dx%d k=%d a_op=%d (%c fam %d, operand %s) b_off=%ld from %s\n",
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
        report_nonfinite_ops(bad_op, "at the failing apply");
    throw std::runtime_error("non-finite σ from the device matvec (see the [nan] lines)");
}

} // namespace compop
