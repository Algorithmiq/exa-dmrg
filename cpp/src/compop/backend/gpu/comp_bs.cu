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
#include "compop/backend/gpu/lane.cuh"
#include "compop/backend/gpu/util.hpp"
#include "compop/backend/gpu_runtime.hpp" // gpu_available()
#include "compop/backend/kernels.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/commledger.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"        // compop_mpi / compop_node_local_size — rank id and ranks per host
#include "compop/solver/davidson.hpp" // GpuDavidsonFallback: a voted bail-out of the device solve
#include "compop/store/residency.hpp"
#include "compop/util/bsprof.hpp"
#include "compop/util/config.hpp" // compop_cfg — gpu_managed override
#include "compop/util/cprof.hpp"  // prof_level(): the [vram] line prints from level 2
#include "compop/util/lawcount.hpp"
#include "compop/util/rssmark.hpp" // rss_mem_total_mb — the host-memory share the form cache may take

#include "compop/backend/gpu/port.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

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

// ζ-reduction, grouped per output σ block: σ[soff+e] += Σ_j ζ_j·V[voff_j+e]. One group = all of a
// chunk's reduction entries targeting the same σ block; each element is read-modified-written by
// exactly one thread and the ζ-sum runs in the fixed entry order (the CPU replay's per-element
// order) → the σ sum is deterministic run-to-run. A per-entry atomic add would make the order of the sum
// depend on the scheduler. σ accumulates across chunks through the sequential same-stream launches.
// voff entries < 0 are U-backed (~offset — an identity-O^L term reduces its stage-1 output
// directly, no stage-2 copy).
// σ block lengths span orders of magnitude (a dominant sector against an edge one), so blocks
// claim fixed-size chunks of the total work and binary-search the per-group chunk prefix for their
// group — a fixed grid per group would give the longest block the same threads as the shortest and
// leave the device idle on it. All threads of a block stay in one group (coalesced), and each
// element keeps exactly one owner, so the accumulation order is unchanged (deterministic).
// A chunk holds one element per thread: a thread's ζ-sum runs over every entry of its group
// (thousands on a large bond), so the kernel is bound by the latency of that chain, and more
// elements per thread would only lengthen it while the device has room for more blocks. The entry
// loop is unrolled to keep several loads in flight; the sum stays in entry order.
constexpr int kRedThreads = 128;
constexpr int kRedChunk = kRedThreads;
// With a columns every offset and length scales by a (the wide layout), in 64-bit arithmetic, and a
// work chunk covers a times the elements. With windows (one column per apply) a group of
// g_rect[4g] > 0 is a rectangle of its σ block (ReduceRun: the block's columns, the rectangle's first
// row and column and its width, or −1 for the whole block, where each entry adds only inside its
// window); win holds every entry's window (first row, first column, rows, columns).
__global__ void red_gather_kernel(const double* V,
                                  const double* U,
                                  double* sig,
                                  const long* g_soff,
                                  const long* g_len,
                                  const int* g_elo,
                                  const int* g_ehi,
                                  const long* g_cpre,
                                  const long* voff,
                                  const double* zeta,
                                  const int* g_rect,
                                  const int* win,
                                  int ng,
                                  long nchunk,
                                  long a) {
    const long cbase = g_cpre[0]; // the descriptors are a slice of the run's global arrays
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
        const long len = a * g_len[g];
        const int lo = g_elo[g], hi = g_ehi[g];
        const long e0 = (ch - (g_cpre[g] - cbase)) * kRedChunk * a;
        const long e1 = e0 + kRedChunk * a < len ? e0 + kRedChunk * a : len;
        double* s = sig + a * g_soff[g];
        const int* gr = g_rect ? g_rect + 4l * g : nullptr;
        if (gr && gr[0] > 0) {
            const int ld = gr[0], every = gr[3] < 0, w = every ? ld : gr[3];
            for (long e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
                const int r = gr[1] + static_cast<int>(e / w), c = gr[2] + static_cast<int>(e % w);
                double* p = s + static_cast<long>(r) * ld + c;
                double acc = *p;
                for (int j = lo; j < hi; ++j) {
                    const int* wj = win + 4l * j;
                    if (every && (r < wj[0] || r >= wj[0] + wj[2] || c < wj[1] || c >= wj[1] + wj[3]))
                        continue;
                    const long x = static_cast<long>(r - wj[0]) * wj[3] + (c - wj[1]);
                    const long o = voff[j];
                    acc += zeta[j] * (o >= 0 ? V[o + x] : U[~o + x]);
                }
                *p = acc;
            }
            continue;
        }
        for (long e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
            double acc = s[e];
#pragma unroll 4
            for (int j = lo; j < hi; ++j) {
                const long o = voff[j];
                acc += zeta[j] * (o >= 0 ? V[a * o + e] : U[a * ~o + e]);
            }
            s[e] = acc;
        }
    }
}

// The stage pointers of a columns from those of one: a pointer into [base, base + len) moves to
// base + a · (its offset); one outside it lies in the second buffer base2 and moves the same way
// there.
__global__ void widen_ptr_kernel(const double* const* one,
                                 double** wide,
                                 int n,
                                 const double* base,
                                 long len,
                                 const double* base2,
                                 long a) {
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n; q += gridDim.x * blockDim.x) {
        const double* p = one[q];
        const long off = p - base;
        if (base2 && (off < 0 || off >= len))
            wide[q] = const_cast<double*>(base2) + a * (p - base2);
        else
            wide[q] = const_cast<double*>(base) + a * off;
    }
}

// Between columns in a BlockLayout (a columns, slices of `slice`) and the wide layout of the packed
// blocks (blk_off: the n_blk block offsets and the packed length after them; blk_cols: their
// widths). to_wide: X → wide, else wide → X.
__global__ void wide_copy_kernel(double* X,
                                 double* wide,
                                 const long* blk_off,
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

// Segment copies: per segment s (source offset, destination offset, length at d[3s..3s+2]) dst =
// src, or dst += src with add; one block per segment, grid-strided.
__global__ void reach_seg_kernel(const double* __restrict__ src,
                                 double* __restrict__ dst,
                                 const long* __restrict__ d,
                                 int n,
                                 int add) {
    for (int s = blockIdx.x; s < n; s += gridDim.x) {
        const long so = d[3 * s], dO = d[3 * s + 1], len = d[3 * s + 2];
        for (long i = threadIdx.x; i < len; i += blockDim.x)
            dst[dO + i] = add ? dst[dO + i] + src[so + i] : src[so + i];
    }
}

// Between a columns of one window in packed order (column i at stage + i · stride, the window's
// element j at j) and the window in the wide layout (blk_off: the window's n_blk block offsets and
// the packed offset after them, base the window's first; blk_cols: their widths). to_wide: stage →
// wide, else wide → stage.
__global__ void win_wide_kernel(double* stage,
                                double* wide,
                                const long* blk_off,
                                const int* blk_cols,
                                int n_blk,
                                long base,
                                long a,
                                long stride,
                                int to_wide) {
    const long total = a * (blk_off[n_blk] - base);
    for (long w = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; w < total;
         w += static_cast<long>(gridDim.x) * blockDim.x) {
        int lo = 0, hi = n_blk - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (a * (blk_off[mid] - base) <= w)
                lo = mid;
            else
                hi = mid - 1;
        }
        const long cols = blk_cols[lo];
        const long local = w - a * (blk_off[lo] - base);
        const long r = local / (a * cols), rem = local - r * a * cols;
        const long i = rem / cols, c = rem - i * cols;
        const long x = i * stride + (blk_off[lo] - base) + r * cols + c;
        if (to_wide)
            wide[w] = stage[x];
        else
            stage[x] = wide[w];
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
// tr[j] ⇒ the output is rows×cols row-major and src[j] holds its transpose, of srows[o] rows per
// column (the block's rows: an output that is a window of rows of its block reads its sources from
// the window's first row, the caller's offset of src[j]).
__global__ void form_grouped_kernel(double* const* dst,
                                    const int* elems,
                                    const int* rows,
                                    const int* cols,
                                    const int* clo,
                                    const int* chi,
                                    const int* srows,
                                    const double* const* src,
                                    const double* w,
                                    const int* tr,
                                    int nout,
                                    int accumulate) {
    const int o = blockIdx.x;
    if (o >= nout)
        return;
    const int n = elems[o], rw = rows[o], cl = cols[o], lo = clo[o], hi = chi[o], sr = srows[o];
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
                    acc += w[j] * (tr[j] ? src[j][c * sr + r] : src[j][e]);
                d[e] = accumulate ? d[e] + acc : acc;
            }
        return;
    }
    for (int e = blockIdx.y * blockDim.x + threadIdx.x; e < n; e += gridDim.y * blockDim.x) {
        double acc = 0.0;
        const int r = cl > 0 ? e / cl : 0, c = cl > 0 ? e % cl : 0;
        for (int j = lo; j < hi; ++j)
            acc += w[j] * (tr[j] ? src[j][c * sr + r] : src[j][e]);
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
// Slots: 0 d_op, 1 Ψ, 2 U, 3 V, 4 σ, 5-7 and 13 and 15 reduction descriptors, 8-11 pointer arrays of
// the wide layout, 12 and 14 the block table of the wide layout, 16-18 and 19-21 the stage-1 and
// stage-2 pointer arrays, 22 the rolling window, 23-27 forming descriptors, 28 the zero list, 29 the
// staging of a windowed apply's columns. A windowed plan holds its input slots in slot 1 and its two
// σ window buffers in slot 4.
struct PoolSlot {
    void* p = nullptr;
    std::size_t cap = 0;
};
PoolSlot g_pool[36];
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
long* pool_longs(int slot, std::size_t n) {
    return static_cast<long*>(pool_get(slot, n * sizeof(long)));
}
void upload_ints(int* d, const std::vector<int>& v) {
    if (!v.empty())
        check_gpu(cudaMemcpy(d, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D int");
}
void upload_longs(long* d, const std::vector<long>& v) {
    if (!v.empty())
        check_gpu(cudaMemcpy(d, v.data(), v.size() * sizeof(long), cudaMemcpyHostToDevice), "H2D long");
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
    long total_psi = 0, total_sig = 0;
    long total_U = 0, total_V = 0;
    // The doubles of one column of the Ψ and the σ buffer: the vectors, or a windowed plan's input
    // slots and its two σ window buffers.
    long psi_len = 0, sig_len = 0;
    // A windowed plan (MatvecPlan::vw): the windows, the chunks of each, the staging of one
    // window's columns (several columns per apply) and the events of the windowed apply.
    VecWindows vw;
    std::vector<int> win_chunk;
    double* d_stage = nullptr;
    std::vector<cudaEvent_t> wev;
    // A plan in reach form: its segments, and what an apply exchanges with every rank. The gather
    // packs the segments of this rank's part that each rank reads (pack: part offset, send-buffer
    // offset, length) into the send buffer, rank after rank, and receives what it reads itself into
    // its compact input, a consecutive run per rank (g_roff, g_rn). The delivery sends the compact
    // output a consecutive run per rank (s_soff, s_sn) and adds what it receives into its part, rank
    // after rank (scat: part offset, receive-buffer offset, length; rank q's at [scat_lo[q],
    // scat_lo[q + 1])). whole_in / whole_out: the segments as (packed, compact, length) for whole
    // vectors.
    VecReach reach;
    std::vector<long> h_out_blk; // the blocks' packed offsets in order and the length after them
    struct ReachX {
        bool ready = false;
        bool nccl = false;
        long part_lo = 0, part_n = 0;
        std::vector<std::size_t> g_soff, g_sn, g_roff, g_rn, s_soff, s_sn, s_roff, s_rn;
        std::vector<int> scat_lo;
        long* d_pack = nullptr;
        long* d_scat = nullptr;
        long* d_whole_in = nullptr;
        long* d_whole_out = nullptr;
        int n_pack = 0, n_whole_in = 0, n_whole_out = 0;
        double* d_send = nullptr;
        double* d_recv = nullptr;
        // per apply: the doubles sent and received to and from the other ranks
        double g_sent = 0, g_recv = 0, s_sent = 0, s_recv = 0;
    } rx;
    // The events of the windowed apply, at least n of them.
    void ensure_events(std::size_t n) {
        while (wev.size() < n) {
            cudaEvent_t e = nullptr;
            check_gpu(cudaEventCreate(&e), "create window event");
            wev.push_back(e);
        }
    }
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
    long* d_blk_off = nullptr; // the packed blocks: offsets and the length after them
    int* d_blk_cols = nullptr; // their widths
    int n_blk = 0;
    std::vector<long> h_blk_off; // the same on the host (block applies from the host)
    std::vector<int> h_blk_cols;
    int n_g1 = 0, n_g2 = 0;

    double* d_op = nullptr;
    double* d_psi = nullptr;
    double* d_U = nullptr;
    double* d_V = nullptr;
    double* d_sig = nullptr;
    // ζ-reduction in gather form: per-entry (v_off, ζ) permuted into group order (v_off < 0 =
    // U-backed, ~offset); per group (= one σ block per chunk) the packed
    // [σ-offset | len | entry-lo | entry-hi] descriptors.
    long* d_red_voff = nullptr;
    double* d_red_zeta = nullptr;
    long* d_rg_soff = nullptr;
    long* d_rg_len = nullptr;
    long* d_rg_cpre = nullptr; // per-group chunk prefix (the reduction kernel's work map)
    // Per group its rectangle of the σ block (ReduceRun: cols, r0, c0, rc).
    int* d_rg_rect = nullptr;
    // Per entry its σ window (first row, first column, rows, cols).
    int* d_red_win = nullptr;
    std::vector<MatvecPlan::G2> dbg_g2; // nan_check audit: V-NaN back-mapping
    std::vector<long> h_rg_cpre;        // host copy — the launch needs the chunk count of its range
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
    double** d_fg_dst = nullptr;
    int fg_base = 0;           // the constructor forming groups come first
    int* d_fg_elems = nullptr; // segments of one packed pool slot: [elems|rows|cols|clo|chi|srows]
    int* d_fg_rows = nullptr;
    int fg_max_rows = 1; // tallest forming group — sizes the kernel's row parallelism
    int* d_fg_cols = nullptr;
    int* d_fg_clo = nullptr;
    int* d_fg_chi = nullptr;
    int* d_fg_srows = nullptr;
    // Streamed cre/des region (compop_cd_stream_run): what the ctor left to the slices. Term operands
    // land in their d_op slots by device copy and forming contributions accumulate into the formed
    // slots.
    struct StreamCopy {
        std::size_t off, n, dst; // cre-prefix [off, off+n) → d_op + dst
    };
    std::vector<StreamCopy> s_copy;
    std::vector<SliceForm> s_form; // in plan order: contiguous per output
    std::vector<int> s_form_key;   // per entry: its output's index among the plan's row forms, -1: none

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
        for (cudaEvent_t e : wev)
            cudaEventDestroy(e);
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
    ExecSchedule schedule(const MatvecPlan& plan, const OperandRoutes& r) const;
    void form(const MatvecPlan& plan, const OperandRoutes& r, const ExecSchedule& sched);
    void release_regions(const MatvecPlan& plan, const OperandRoutes& r) const;
    void alloc_buffers(const MatvecPlan& plan, const ExecSchedule& sched);
    void bind(const MatvecPlan& plan, const OperandRoutes& r, ExecSchedule sched);
};

// The constructor runs the phases in order: operand resolution, upload, the schedule, device
// forming, the region and park policy, the buffers, and the binding of the schedule to the
// device addresses. Every sync point of a phase stays inside it.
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
    ExecSchedule sched = im.schedule(plan, r);
    im.dump_path = gemm_dump_target();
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

void GpuExecutor::Impl::init(const MatvecPlan& plan) {
    Impl& im = *this;
    im.total_psi = plan.total_psi;
    im.total_U = plan.total_U;
    im.total_V = plan.total_V;
    im.total_sig = plan.total_sig;
    im.psi_len = plan.psi_buffer();
    im.sig_len = plan.sig_buffer();
    im.vw = plan.vw;
    im.win_chunk = plan.win_chunk;
    im.reach = plan.reach;
    if (im.reach.on) {
        im.kcap = 1;
        // the block boundaries in packed order, for the block of an output segment
        for (const PsiLayout::Blk& b : plan.psi.blk)
            if (b.size() > 0)
                im.h_out_blk.push_back(b.off);
        std::sort(im.h_out_blk.begin(), im.h_out_blk.end());
        im.h_out_blk.push_back(plan.psi.total);
    }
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
    for (std::size_t i = 0; i < plan.ops.size(); ++i) {
        const std::size_t sz = static_cast<std::size_t>(plan.ops[i].size);
        const OperandLoc loc = resolver.locate(plan.ops[i], r.is_formed(i));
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
        op_bytes + win_bytes + (static_cast<std::size_t>(im.psi_len) + im.sig_len) * sizeof(double) + floor_uv;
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
                     (static_cast<std::size_t>(im.psi_len) + im.sig_len) * sizeof(double) / 1048576.0,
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
        im.aud_g1 = plan.g1;
        im.dbg_g2 = plan.g2;
        im.aud_chunks = plan.chunks;
    }
}

ExecSchedule GpuExecutor::Impl::schedule(const MatvecPlan& plan, const OperandRoutes& r) const {
    OperandStorage storage;
    storage.transposed = r.op_tr;
    storage.streamed.assign(plan.ops.size(), 0);
    for (std::size_t i = 0; i < plan.ops.size(); ++i)
        storage.streamed[i] = r.streamed(static_cast<int>(i));
    return GemmScheduler(ScheduleStrategy::DeviceBatched, GemmStreams::N).schedule(plan, storage);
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
        std::vector<double*> gd;                    // per group: dst
        std::vector<int> ge, gr, gc, glo, ghi, gsr; // per group: elems/rows/cols/clo/chi/srows
        auto add_entry = [&](const double* s, double w, int tr) {
            hs.push_back(s);
            hw.push_back(w);
            htr.push_back(tr);
        };
        auto open_group = [&](double* dst, int rows, int cols, int srows) {
            gd.push_back(dst);
            ge.push_back(rows * cols);
            gr.push_back(rows);
            gc.push_back(cols);
            glo.push_back(static_cast<int>(hs.size()));
            ghi.push_back(0); // patched on close
            gsr.push_back(srows);
        };
        // A formed block whose slot holds a window of its rows (op_win, all columns) forms only
        // those rows: the window's rows from its first row r0 on, the sources read from row r0 (a
        // transposed source from column r0) of the block's rows.
        auto win_rows = [&](int op, int rows) {
            const MatvecPlan::OpWin* wn = plan.window(op);
            return wn ? std::make_pair(wn->r0, wn->rows) : std::make_pair(0, rows);
        };
        auto from_row = [](const double* src, int tr, int r0, int cols) {
            return src + (tr ? static_cast<long>(r0) : static_cast<long>(r0) * cols);
        };
        // Entries whose source streams in are added by the slices, onto the zeroed outputs.
        for (const MatvecPlan::Form& f : plan.form) {
            if ((plan.form_resident || plan.op_formed[f.out_op] == 2) && r.streamed(f.src_op)) {
                const auto [r0, rows] = win_rows(f.out_op, f.rows);
                im.s_form.push_back({im.d_op + r.opoff[f.out_op],
                                     rows,
                                     f.cols,
                                     f.transpose != (r.op_tr[static_cast<std::size_t>(f.src_op)] != 0) ? 1 : 0,
                                     r.s_src[static_cast<std::size_t>(f.src_op)],
                                     f.w,
                                     r0,
                                     f.rows});
                im.s_form_key.push_back(plan.op_row.empty() ? -1 : plan.op_row[static_cast<std::size_t>(f.out_op)]);
            }
        }
        // The storage orientation composes with the forming entry's own transpose.
        for (const FormRun& run : sched.form) {
            const auto [r0, rows] = win_rows(static_cast<int>(run.out), run.rows);
            open_group(im.d_op + r.opoff[static_cast<std::size_t>(run.out)], rows, run.cols, run.rows);
            for (int q = run.lo; q < run.hi; ++q) {
                const MatvecPlan::Form& f = plan.form[static_cast<std::size_t>(sched.form_order[q])];
                const int tr = f.transpose != (r.op_tr[static_cast<std::size_t>(f.src_op)] != 0) ? 1 : 0;
                add_entry(from_row(r.dev[f.src_op], tr, r0, run.cols), f.w, tr);
            }
            ghi.back() = static_cast<int>(hs.size());
        }
        const int ng_ctor = static_cast<int>(gd.size());
        im.fg_base = ng_ctor;
        if (!plan.form_resident) {
            for (const ExecChunk& ck : sched.chunks) {
                for (int k = ck.cform_lo; k < ck.cform_hi; ++k) {
                    const FormRun& run = sched.cform[static_cast<std::size_t>(k)];
                    open_group(im.d_win + run.out, run.rows, run.cols, run.rows);
                    for (int j = run.lo; j < run.hi; ++j) {
                        const MatvecPlan::CForm& f = plan.cform[static_cast<std::size_t>(j)];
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
            int* gi = static_cast<int*>(pool_get(27, 6ul * ng * sizeof(int)));
            im.d_fg_elems = gi;
            im.d_fg_rows = gi + ng;
            im.d_fg_cols = gi + 2ul * ng;
            im.d_fg_clo = gi + 3ul * ng;
            im.d_fg_chi = gi + 4ul * ng;
            im.d_fg_srows = gi + 5ul * ng;
            check_gpu(cudaMemcpy(im.d_cf_src, hs.data(), nf * sizeof(double*), cudaMemcpyHostToDevice), "H2D fs");
            check_gpu(cudaMemcpy(im.d_cf_w, hw.data(), nf * sizeof(double), cudaMemcpyHostToDevice), "H2D fw");
            check_gpu(cudaMemcpy(im.d_cf_tr, htr.data(), nf * sizeof(int), cudaMemcpyHostToDevice), "H2D ft");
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
            upload_ints(im.d_fg_srows, gsr);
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
                                                                im.d_fg_srows,
                                                                im.d_cf_src,
                                                                im.d_cf_w,
                                                                im.d_cf_tr,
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
    if (compop_cfg().ab_release != 0 && compop_ab_region_bytes() > 0) {
        bool used = false;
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
            bool used = false;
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
    im.d_psi = pool_doubles(1, static_cast<std::size_t>(im.psi_len) * kc);
    // U/V use the exact-fit allocator (shrink as well as grow): the reserve-aware budget reserves the
    // grow-only d_op slot, so as d_op grows over the sweeps the U/V budget shrinks and these buffers
    // must shrink too, else a retained U/V peak + the grown d_op overruns VRAM.
    im.d_U = static_cast<double*>(pool_get_shrink(2, static_cast<std::size_t>(im.total_U) * kc * sizeof(double)));
    im.d_V = static_cast<double*>(pool_get_shrink(3, static_cast<std::size_t>(im.total_V) * kc * sizeof(double)));
    im.d_sig = pool_doubles(4, static_cast<std::size_t>(im.sig_len) * kc);
    if (law_on()) { // the two-site vector this rank's executor holds against the whole vector
        law_max("psi/exec-in", "B", static_cast<double>(im.psi_len) * kc * sizeof(double));
        law_max("psi/exec-out", "B", static_cast<double>(im.sig_len) * kc * sizeof(double));
        law_max("psi/full", "B", static_cast<double>(im.total_psi) * sizeof(double));
    }
    im.d_stage =
        plan.windowed() && im.kcap > 1 ? pool_doubles(29, static_cast<std::size_t>(im.vw.sig_doubles) * kc) : nullptr;
    if (im.kcap > 1) { // the packed blocks, for the gather into and the scatter out of the wide layout
        im.n_blk = static_cast<int>(plan.psi.blk.size());
        im.h_blk_off.resize(static_cast<std::size_t>(im.n_blk) + 1);
        im.h_blk_cols.resize(static_cast<std::size_t>(im.n_blk));
        for (int b = 0; b < im.n_blk; ++b) {
            im.h_blk_off[static_cast<std::size_t>(b)] = plan.psi.blk[static_cast<std::size_t>(b)].off;
            im.h_blk_cols[static_cast<std::size_t>(b)] = plan.psi.blk[static_cast<std::size_t>(b)].cols;
        }
        im.h_blk_off[static_cast<std::size_t>(im.n_blk)] = plan.psi.total;
        im.d_blk_off = pool_longs(12, im.h_blk_off.size());
        upload_longs(im.d_blk_off, im.h_blk_off);
        im.d_blk_cols = pool_ints(14, im.h_blk_cols.size());
        upload_ints(im.d_blk_cols, im.h_blk_cols);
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
    // ζ-reduction descriptors, one group per σ block of a chunk (the schedule's reduction runs):
    // the entry arrays (v_off, ζ) in run order, per group [σ-offset | len | entry-lo | entry-hi].
    // Every σ element accumulates its contributions in plan order (the deterministic gather kernel).
    {
        const std::size_t ne = sched.red_order.size(), ng = sched.red.size();
        std::vector<long> voff(ne), gs(ng), gl(ng);
        std::vector<int> ge0(ng), ge1(ng);
        std::vector<double> zeta(ne);
        for (std::size_t q = 0; q < ne; ++q) {
            const MatvecPlan::Red& e = plan.red[static_cast<std::size_t>(sched.red_order[q])];
            voff[q] = e.from_u ? ~e.v_off : e.v_off; // <0 = U-backed (kernel decode)
            zeta[q] = e.zeta;
        }
        for (std::size_t g = 0; g < ng; ++g) {
            const ReduceRun& run = sched.red[g];
            gs[g] = run.s_off;
            gl[g] = run.len;
            ge0[g] = run.lo;
            ge1[g] = run.hi;
        }
        // a windowed plan reduces into its window's buffer: σ offsets from the window's start
        for (int k = 0; k < im.vw.count(); ++k)
            for (int c = im.win_chunk[static_cast<std::size_t>(k)]; c < im.win_chunk[static_cast<std::size_t>(k) + 1];
                 ++c) {
                const ExecChunk& ck = sched.chunks[static_cast<std::size_t>(c)];
                for (int g = ck.red_lo; g < ck.red_hi; ++g)
                    gs[static_cast<std::size_t>(g)] -= im.vw.win[static_cast<std::size_t>(k)].lo;
            }
        im.d_red_voff = pool_longs(5, voff.size());
        im.d_red_zeta = pool_doubles(6, zeta.size());
        // Chunk prefix over all groups (the kernel's work map; a chunk range slices it like the
        // other descriptors).
        std::vector<long> gcp(ng + 1, 0);
        long acc_ch = 0;
        for (std::size_t g = 0; g < ng; ++g) {
            gcp[g] = acc_ch;
            acc_ch += (gl[g] + kRedChunk - 1) / kRedChunk;
        }
        gcp[ng] = acc_ch;
        long* gl3 = pool_longs(7, 3 * ng + 1); // [σ-offsets | lens | chunk-prefix]
        im.d_rg_soff = gl3;
        im.d_rg_len = gl3 + ng;
        im.d_rg_cpre = gl3 + 2 * ng;
        int* gi2 = pool_ints(15, 2 * ng); // [entry-lo | entry-hi]
        im.d_rg_elo = gi2;
        im.d_rg_ehi = gi2 + ng;
        upload_longs(im.d_red_voff, voff);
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
        upload_longs(im.d_rg_soff, gs);
        upload_longs(im.d_rg_len, gl);
        upload_ints(im.d_rg_elo, ge0);
        upload_ints(im.d_rg_ehi, ge1);
        upload_longs(im.d_rg_cpre, gcp);
        im.h_rg_cpre = gcp;
        im.red_pairs = 0.0;
        for (std::size_t g = 0; g < ng; ++g)
            im.red_pairs += static_cast<double>(gl[g]) * (ge1[g] - ge0[g]);
    }

    // Ψ at packed offset x: the input buffer, or a windowed plan's slot of the window holding x.
    const auto psi_at = [&im](long x) -> double* {
        if (im.vw.empty())
            return im.d_psi + x;
        const VecWindows::Win& w = im.vw.win[static_cast<std::size_t>(im.vw.window_of(x))];
        return im.d_psi + w.pos + (x - w.lo);
    };
    // A stage's device pointer arrays, in run order: Ψ / the stored operand / U at stage 1, the
    // stored operand / U or Ψ / V at stage 2, whatever order an entry's chain runs in (the issue
    // swaps the factors of an op_left run at stage 1 and of an op_right one at stage 2). Rolling
    // formed operands resolve to their chunk's window offsets; resident formed blocks own d_op
    // slots, so r.dev already points at them.
    auto bind_stage = [&](bool stage2,
                          const std::vector<GemmRun>& runs,
                          const std::vector<int>& order,
                          const double*** dA,
                          const double*** dB,
                          double*** dC,
                          int slotBase) {
        const int n = static_cast<int>(order.size());
        std::vector<const double*> hA(order.size()), hB(order.size());
        std::vector<double*> hC(order.size());
        const int nck = static_cast<int>(sched.chunks.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (int c = 0; c < nck; ++c) {
            const ExecChunk& ck = sched.chunks[static_cast<std::size_t>(c)];
            const MatvecPlan::Chunk& pc = plan.chunks[static_cast<std::size_t>(c)];
            std::unordered_map<int, const double*> wmap;
            if (!plan.form_resident)
                for (int w = pc.w_lo; w < pc.w_hi; ++w)
                    wmap.emplace(plan.cwin_op[w], im.d_win + plan.cwin_off[w]);
            auto opres = [&](int id) -> const double* {
                if (!plan.form_resident && static_cast<std::size_t>(id) < plan.op_formed.size()
                    && plan.op_formed[static_cast<std::size_t>(id)] == 1)
                    return wmap.at(id); // rolling-window block → this chunk's window offset
                return r.dev[id];       // uploaded, ctx-resident or ctor-formed (d_op slot)
            };
            const int rlo = stage2 ? ck.g2_lo : ck.g1_lo, rhi = stage2 ? ck.g2_hi : ck.g1_hi;
            if (rlo >= rhi)
                continue;
            for (int q = runs[static_cast<std::size_t>(rlo)].lo; q < runs[static_cast<std::size_t>(rhi) - 1].hi; ++q) {
                const std::size_t i = static_cast<std::size_t>(order[static_cast<std::size_t>(q)]);
                // an operand from a row and a column on, in its slot (the block or a window of it, the
                // block transposed in a slot that stores it so)
                auto rows_from = [&](int op, int row, int col, int ld) {
                    return opres(op) + plan.op_at(op, row, col, ld, r.op_tr[static_cast<std::size_t>(op)] != 0);
                };
                if (!stage2) {
                    const MatvecPlan::G1& e = plan.g1[i];
                    hA[q] = psi_at(e.a_off);
                    hB[q] = rows_from(e.b_op, e.b_row, e.b_col, e.b_ld);
                    hC[q] = im.d_U + e.u_off;
                }
                else {
                    const MatvecPlan::G2& e = plan.g2[i];
                    hA[q] = rows_from(e.a_op, e.a_row, e.a_col, e.a_ld);
                    hB[q] = e.b_psi ? psi_at(e.b_off) : im.d_U + e.b_off;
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
    bind_stage(false, sched.g1, sched.g1_order, &im.d_A1, &im.d_B1, &im.d_C1, 16);
    bind_stage(true, sched.g2, sched.g2_order, &im.d_A2, &im.d_B2, &im.d_C2, 19);
    im.n_g1 = static_cast<int>(sched.g1_order.size());
    im.n_g2 = static_cast<int>(sched.g2_order.size());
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

std::vector<std::size_t> GpuExecutor::stream_reads(bool forming) const {
    const Impl& im = *impl_;
    std::vector<std::size_t> offs;
    if (forming)
        for (const SliceForm& f : im.s_form)
            offs.push_back(f.off);
    else
        for (const Impl::StreamCopy& c : im.s_copy)
            offs.push_back(c.off);
    std::sort(offs.begin(), offs.end());
    offs.erase(std::unique(offs.begin(), offs.end()), offs.end());
    return offs;
}

void GpuExecutor::stream_slice(const CdSlice& slice) {
    Impl& im = *impl_;
    for (const Impl::StreamCopy& c : im.s_copy)
        if (const double* src = slice.find(c.off))
            check_gpu(cudaMemcpy(im.d_op + c.dst, src, c.n * sizeof(double), cudaMemcpyDeviceToDevice),
                      "stream copy D2D");
    // Grouped contributions, one group per formed block (its entries are contiguous): they add to
    // what the constructor and the earlier slices formed.
    gpu_slice_forming(im.s_form, slice);
    check_gpu(cudaDeviceSynchronize(), "stream slice done");
}

std::vector<StreamFormed> GpuExecutor::take_stream_forming() {
    Impl& im = *impl_;
    std::vector<StreamFormed> out;
    for (std::size_t i = 0; i < im.s_form.size(); ++i) {
        const SliceForm& f = im.s_form[i];
        if (out.empty() || out.back().dst != f.dst)
            out.push_back({im.s_form_key[i], f.dst, f.r0, f.rows, f.cols});
    }
    im.s_form.clear();
    im.s_form_key.clear();
    return out;
}

void gpu_slice_forming(const std::vector<SliceForm>& forms, const CdSlice& slice) {
    std::vector<const double*> hs;
    std::vector<double> hw;
    std::vector<int> htr, ge, gr, gc, glo, ghi, gsr;
    std::vector<double*> gd;
    int max_rows = 1;
    for (const SliceForm& f : forms) {
        const double* src = slice.find(f.off);
        if (!src)
            continue;
        if (gd.empty() || gd.back() != f.dst) {
            gd.push_back(f.dst);
            ge.push_back(f.rows * f.cols);
            gr.push_back(f.rows);
            gc.push_back(f.cols);
            glo.push_back(static_cast<int>(hs.size()));
            ghi.push_back(0);
            gsr.push_back(f.srows);
            max_rows = std::max(max_rows, f.rows);
        }
        // a window of rows of its block reads its sources from its first row on
        hs.push_back(src + (f.tr ? static_cast<long>(f.r0) : static_cast<long>(f.r0) * f.cols));
        hw.push_back(f.w);
        htr.push_back(f.tr);
        ghi.back() = static_cast<int>(hs.size());
    }
    if (!gd.empty()) {
        const int nf = static_cast<int>(hs.size()), ng = static_cast<int>(gd.size());
        const std::size_t bytes =
            nf * (sizeof(double*) + sizeof(double) + sizeof(int)) + ng * sizeof(double*) + 6ul * ng * sizeof(int) + 64;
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
        auto* d_gi = reinterpret_cast<int*>(take(6ul * ng * sizeof(int)));
        check_gpu(cudaMemcpy(d_src, hs.data(), nf * sizeof(double*), cudaMemcpyHostToDevice), "H2D stream src");
        check_gpu(cudaMemcpy(d_w, hw.data(), nf * sizeof(double), cudaMemcpyHostToDevice), "H2D stream w");
        check_gpu(cudaMemcpy(d_tr, htr.data(), nf * sizeof(int), cudaMemcpyHostToDevice), "H2D stream tr");
        check_gpu(cudaMemcpy(d_dst, gd.data(), ng * sizeof(double*), cudaMemcpyHostToDevice), "H2D stream dst");
        std::vector<int> gi;
        gi.reserve(6ul * ng);
        for (const std::vector<int>* v : {&ge, &gr, &gc, &glo, &ghi, &gsr})
            gi.insert(gi.end(), v->begin(), v->end());
        check_gpu(cudaMemcpy(d_gi, gi.data(), gi.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D stream groups");
        form_grouped_kernel<<<dim3(ng, std::min(max_rows, 128)), 128>>>(d_dst,
                                                                        d_gi,
                                                                        d_gi + ng,
                                                                        d_gi + 2ul * ng,
                                                                        d_gi + 3ul * ng,
                                                                        d_gi + 4ul * ng,
                                                                        d_gi + 5ul * ng,
                                                                        d_src,
                                                                        d_w,
                                                                        d_tr,
                                                                        ng,
                                                                        /*accumulate=*/1);
        check_gpu(cudaGetLastError(), "form_grouped stream");
        check_gpu(cudaDeviceSynchronize(), "sync stream form");
        gpu_free(buf);
    }
}

void gpu_add_row_pieces(const std::vector<RowPiece>& pieces) {
    std::vector<const double*> hs;
    std::vector<double*> gd;
    std::vector<int> gi;
    int max_rows = 1;
    for (const RowPiece& p : pieces)
        if (p.rows > 0 && p.cols > 0) {
            hs.push_back(p.src);
            gd.push_back(p.dst);
            max_rows = std::max(max_rows, p.rows);
        }
    const int ng = static_cast<int>(gd.size());
    if (!ng)
        return;
    // one group per piece: its one contribution, weight 1, added onto dst
    std::vector<int> ge, gr, gc, glo, ghi, gsr;
    for (const RowPiece& p : pieces)
        if (p.rows > 0 && p.cols > 0) {
            ge.push_back(p.rows * p.cols);
            gr.push_back(p.rows);
            gc.push_back(p.cols);
            glo.push_back(static_cast<int>(glo.size()));
            ghi.push_back(static_cast<int>(glo.size()));
            gsr.push_back(p.rows);
        }
    const std::vector<double> hw(static_cast<std::size_t>(ng), 1.0);
    const std::vector<int> htr(static_cast<std::size_t>(ng), 0);
    const std::size_t bytes =
        ng * (sizeof(double*) + sizeof(double) + sizeof(int)) + ng * sizeof(double*) + 6ul * ng * sizeof(int) + 64;
    char* buf = nullptr;
    check_gpu(gpu_malloc(&buf, bytes, MemTag::MatvecWork), "row piece descriptors");
    char* q = buf;
    auto take = [&q](std::size_t n) {
        char* r = q;
        q += (n + 7) & ~std::size_t{7};
        return r;
    };
    auto* d_src = reinterpret_cast<const double**>(take(ng * sizeof(double*)));
    auto* d_w = reinterpret_cast<double*>(take(ng * sizeof(double)));
    auto* d_tr = reinterpret_cast<int*>(take(ng * sizeof(int)));
    auto* d_dst = reinterpret_cast<double**>(take(ng * sizeof(double*)));
    auto* d_gi = reinterpret_cast<int*>(take(6ul * ng * sizeof(int)));
    check_gpu(cudaMemcpy(d_src, hs.data(), ng * sizeof(double*), cudaMemcpyHostToDevice), "H2D piece src");
    check_gpu(cudaMemcpy(d_w, hw.data(), ng * sizeof(double), cudaMemcpyHostToDevice), "H2D piece w");
    check_gpu(cudaMemcpy(d_tr, htr.data(), ng * sizeof(int), cudaMemcpyHostToDevice), "H2D piece tr");
    check_gpu(cudaMemcpy(d_dst, gd.data(), ng * sizeof(double*), cudaMemcpyHostToDevice), "H2D piece dst");
    for (const std::vector<int>* v : {&ge, &gr, &gc, &glo, &ghi, &gsr})
        gi.insert(gi.end(), v->begin(), v->end());
    check_gpu(cudaMemcpy(d_gi, gi.data(), gi.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D piece groups");
    form_grouped_kernel<<<dim3(ng, std::min(max_rows, 128)), 128>>>(d_dst,
                                                                    d_gi,
                                                                    d_gi + ng,
                                                                    d_gi + 2ul * ng,
                                                                    d_gi + 3ul * ng,
                                                                    d_gi + 4ul * ng,
                                                                    d_gi + 5ul * ng,
                                                                    d_src,
                                                                    d_w,
                                                                    d_tr,
                                                                    ng,
                                                                    /*accumulate=*/1);
    check_gpu(cudaGetLastError(), "form_grouped pieces");
    check_gpu(cudaDeviceSynchronize(), "sync row pieces");
    gpu_free(buf);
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
    const auto widen =
        [](const double* const* one, double** wide, int n, const double* base, long len, const double* base2, long a) {
            if (n > 0)
                widen_ptr_kernel<<<std::min((n + 255) / 256, 4096), 256>>>(one, wide, n, base, len, base2, a);
        };
    widen(im.d_A1, const_cast<double**>(im.d_A1w), im.n_g1, im.d_psi, im.psi_len, nullptr, a);
    widen(im.d_C1, im.d_C1w, im.n_g1, im.d_U, im.total_U, nullptr, a);
    widen(im.d_B2, const_cast<double**>(im.d_B2w), im.n_g2, im.d_psi, im.psi_len, im.d_U, a);
    widen(im.d_C2, im.d_C2w, im.n_g2, im.d_V, im.total_V, nullptr, a);
    check_gpu(cudaGetLastError(), "widen pointers");
    im.bound_a = a;
}

// One apply's pass over the plan: its columns, the stage pointer arrays of that many columns, the
// GEMM lanes and graphs, and the profiling clock.
struct GpuExecutor::Pass {
    int a = 1;
    const double** A1 = nullptr;
    double** C1 = nullptr;
    const double** B2 = nullptr;
    double** C2 = nullptr;
    bool multi = false, graphs = false, use_graphs = false, prof = false, dump = false;
    double graph_s = 0.0, tp = 0.0, t_apply0 = 0.0;
};

void GpuExecutor::pass_begin(int a, Pass& ps) {
    Impl& im = *impl_;
    g_comp_flops += im.plan_flops * a;
    g_comp_counts[0] += static_cast<double>(im.n_g1 + im.n_g2) * a;
    g_comp_counts[1] += static_cast<double>(im.run_schedule.g1.size() + im.run_schedule.g2.size());
    g_comp_counts[2] += im.h_rg_cpre.empty() ? 0.0 : static_cast<double>(im.h_rg_cpre.back()) * a;
    g_comp_counts[3] += im.red_pairs * a;
    for (int i = 0; i < 8; ++i)
        g_comp_fam_flops[i] += im.fam_flops[i] * a;
    for (const auto& kf : im.key_flops)
        g_comp_key_flops[kf.first] += kf.second * a;
    if (a > 1)
        bind_cols(a);
    ps.a = a;
    ps.A1 = a > 1 ? im.d_A1w : im.d_A1;
    ps.C1 = a > 1 ? im.d_C1w : im.d_C1;
    ps.B2 = a > 1 ? im.d_B2w : im.d_B2;
    ps.C2 = a > 1 ? im.d_C2w : im.d_C2;

    const bool multi = g_gs.ensure();
    ps.multi = multi;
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
    ps.graphs = graphs;
    ps.use_graphs = graphs && (im.graph_applies > 0 || first);
    im.applied = true;
    ps.prof = bsprof_on();
    ps.dump = !im.dump_path.empty();
    if (ps.dump) {
        ++im.dump_meas.applies;
        im.dump_meas.cols += a;
    }
    ps.tp = ps.prof ? bsprof_now() : 0.0;
    ps.t_apply0 = ps.tp;
}

void GpuExecutor::run_chunks(int c_lo, int c_hi, double* sig, Pass& ps) {
    Impl& im = *impl_;
    const double one = 1.0, zero = 0.0;
    const int a = ps.a;
    const long wa = a;
    const double** A1 = ps.A1;
    double** C1 = ps.C1;
    const double** B2 = ps.B2;
    double** C2 = ps.C2;
    const bool multi = ps.multi;
    const bool use_graphs = ps.use_graphs;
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
    const bool gprof = ps.prof;
    double& graph_s = ps.graph_s;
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
    const bool prof = ps.prof;
    const bool dump = ps.dump;
    // The label names the preceding async phase — an illegal-access fault surfacing at this sync
    // then identifies the faulting kernel (async errors are reported at the next sync point).
    auto mark = [&](const char* phase) -> double {
        if (prof)
            check_gpu(cudaStreamSynchronize(0), phase);
        return prof ? bsprof_now() : 0.0;
    };
    double& tp = ps.tp;

    // Process terms chunk-by-chunk, reusing the bounded U/V buffers: per chunk, zero
    // U/V, run the chunk's identity copies + colored GEMMs (stage 1 → U, stage 2 → V), then
    // accumulate ζ·V into σ. Equivalent to an all-terms pass, but VRAM ~ one chunk, not nterm.
    for (std::size_t kc = static_cast<std::size_t>(c_lo); kc < static_cast<std::size_t>(c_hi); ++kc) {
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
                    im.d_fg_srows + fg_lo,
                    im.d_cf_src,
                    im.d_cf_w,
                    im.d_cf_tr,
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
        // directly.)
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

        // Stage 2: V = op(O^L) · (U | packed Ψ), or U · op(O^R) for a chain in the other order.
        // (Identity-O^L terms have no stage-2 entries — the reduction reads their U slots directly.)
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
        const int nrg = c.red_hi - c.red_lo;
        if (nrg) {
            // Adaptive element tiles: parallelism is nrg×tiles×128 threads — few-σ-block bonds
            // (edge/low-sector) need more tiles to fill the device. Determinism is unaffected
            // (each element is still owned by exactly one thread).
            const long nchunk = im.h_rg_cpre[c.red_hi] - im.h_rg_cpre[c.red_lo];
            const int blocks = static_cast<int>(std::min<long>(nchunk > 0 ? nchunk : 1, 131072));
            red_gather_kernel<<<blocks, kRedThreads, 0, cudaStream_t{0}>>>(
                vb,
                ub,
                sig,
                im.d_rg_soff + c.red_lo,
                im.d_rg_len + c.red_lo,
                im.d_rg_elo + c.red_lo,
                im.d_rg_ehi + c.red_lo,
                im.d_rg_cpre + c.red_lo,
                im.d_red_voff,
                im.d_red_zeta,
                im.d_rg_rect ? im.d_rg_rect + 4l * c.red_lo : nullptr,
                im.d_red_win,
                nrg,
                nchunk,
                wa);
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
}

void GpuExecutor::pass_end(Pass& ps) {
    Impl& im = *impl_;
    if (ps.graphs)
        ++im.graph_applies;
    if (ps.prof)
        ++g_mv_cnt[0];
    if (ps.prof && ps.dump)
        im.dump_meas.apply_s += ps.tp - ps.t_apply0;
    // The window copies are queued on stream 0 ahead of the next apply's reads, so the ordering
    // holds without an extra fence. From here on the cached chunks are served from host memory.
    if (!im.cache_off.empty())
        im.cache_filled = true;
    check_gpu(cudaGetLastError(), "bs kernel launch");
}

void GpuExecutor::pipeline(int a) {
    Impl& im = *impl_;
    Pass ps;
    pass_begin(a, ps);
    // σ accumulates across chunks → zero it once, up front.
    check_gpu(cudaMemset(im.d_sig, 0, im.total_sig * static_cast<long>(a) * sizeof(double)), "memset sig");
    run_chunks(0, static_cast<int>(im.run_schedule.chunks.size()), im.d_sig, ps);
    pass_end(ps);
}

// The window-by-window apply of a windowed plan on whole vectors, one column, without collectives:
// before window k the input windows it reads first are copied into their slots, after it its σ
// window is copied out (host or device pointers).
void GpuExecutor::apply_windows(const double* psi, double* sig, bool host) {
    Impl& im = *impl_;
    if (im.reach.on) {
        apply_reach_whole(psi, sig, host);
        return;
    }
    const VecWindows& w = im.vw;
    const cudaMemcpyKind in = host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
    const cudaMemcpyKind out = host ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice;
    Pass ps;
    pass_begin(1, ps);
    for (int k = 0; k < w.count(); ++k) {
        for (const VecWindows::Win& j : w.win)
            if (j.first == k)
                check_gpu(cudaMemcpy(im.d_psi + j.pos,
                                     psi + j.lo,
                                     static_cast<std::size_t>(j.hi - j.lo) * sizeof(double),
                                     in),
                          "copy input window");
        const VecWindows::Win& x = w.win[static_cast<std::size_t>(k)];
        double* sg = im.d_sig + x.spos;
        check_gpu(cudaMemset(sg, 0, static_cast<std::size_t>(x.hi - x.lo) * sizeof(double)), "memset sig window");
        run_chunks(im.win_chunk[static_cast<std::size_t>(k)], im.win_chunk[static_cast<std::size_t>(k) + 1], sg, ps);
        if (compop_cfg().nan_check)
            audit_apply(sg, x.hi - x.lo);
        check_gpu(cudaMemcpy(sig + x.lo, sg, static_cast<std::size_t>(x.hi - x.lo) * sizeof(double), out),
                  "copy sigma window");
    }
    pass_end(ps);
}

namespace {

// The device all-to-all of the reach exchanges: NCCL point to point while every rank shares one
// host, else staged through the host over MPI (NCCL's point-to-point between hosts is not used).
void reach_exchange(const double* d_send,
                    const std::vector<std::size_t>& so,
                    const std::vector<std::size_t>& sn,
                    double* d_recv,
                    const std::vector<std::size_t>& ro,
                    const std::vector<std::size_t>& rn,
                    const Comm& comm,
                    bool one_host) {
    if (one_host)
        gpu_alltoallv_region(d_send, so, sn, d_recv, ro, rn, comm);
    else
        gpu_alltoallv_region_mpi(d_send, so, sn, d_recv, ro, rn, comm);
}

// The longest piece one block of reach_seg_kernel copies.
constexpr long kSegChunk = 1L << 16;

int seg_blocks(int n) {
    return std::max(1, std::min(n, 65535));
}

} // namespace

// The exchange lists of a plan in reach form. Every rank's part of the vectors is the flat range
// [r · part, (r + 1) · part) of the packed order (the one window's parts). This rank cuts its input
// and output segments at the parts: the pieces in rank r's part are consecutive in its compact
// buffers, so it receives its input from r and sends its output to r as one run each; the lists of
// pieces go to r, which packs the input pieces of its part for this rank and adds the output pieces
// into its part.
void GpuExecutor::reach_setup(const Comm& comm) {
    Impl& im = *impl_;
    Impl::ReachX& x = im.rx;
    const VecReach& v = im.reach;
    const int np = comm.size, me = comm.rank;
    const std::size_t nr = static_cast<std::size_t>(np);
    const long part = im.vw.win[0].part, total = im.total_psi;
    const auto lo_of = [&](int r) { return std::min<long>(static_cast<long>(r) * part, total); };
    x.part_lo = lo_of(me);
    x.part_n = lo_of(me + 1) - x.part_lo;
    // the pieces of the segments per part: (packed offset, length) pairs; the first compact offset
    // and the doubles per part
    const auto clip = [&](const std::vector<long>& off,
                          const std::vector<long>& len,
                          const std::vector<long>& pos,
                          std::vector<std::vector<double>>& pieces,
                          std::vector<std::size_t>& first,
                          std::vector<std::size_t>& count) {
        pieces.assign(nr, {});
        first.assign(nr, 0);
        count.assign(nr, 0);
        int r = 0;
        for (std::size_t q = 0; q < off.size(); ++q) {
            long a = off[q], c = pos[q];
            const long e = off[q] + len[q];
            while (a < e) {
                while (lo_of(r + 1) <= a)
                    ++r;
                const long b = std::min(e, lo_of(r + 1));
                const std::size_t ri = static_cast<std::size_t>(r);
                if (count[ri] == 0)
                    first[ri] = static_cast<std::size_t>(c);
                pieces[ri].push_back(static_cast<double>(a));
                pieces[ri].push_back(static_cast<double>(b - a));
                count[ri] += static_cast<std::size_t>(b - a);
                c += b - a;
                a = b;
            }
        }
    };
    std::vector<std::vector<double>> in_p, out_p;
    clip(v.in_off, v.in_len, v.in_pos, in_p, x.g_roff, x.g_rn);
    clip(v.out_off, v.out_len, v.out_pos, out_p, x.s_soff, x.s_sn);
    // the lists: counts first, then the pieces (input pieces, then output pieces, per rank)
    std::vector<double> cnt_s(2 * nr), cnt_r(2 * nr);
    std::vector<std::size_t> two_off(nr), two(nr, 2);
    for (std::size_t r = 0; r < nr; ++r) {
        cnt_s[2 * r] = static_cast<double>(in_p[r].size());
        cnt_s[2 * r + 1] = static_cast<double>(out_p[r].size());
        two_off[r] = 2 * r;
    }
    compop_alltoallv_doubles(cnt_s.data(), two_off, two, cnt_r.data(), two_off, two, comm);
    std::vector<std::size_t> so(nr), sn(nr), ro(nr), rn(nr);
    std::size_t ns = 0, nrv = 0;
    for (std::size_t r = 0; r < nr; ++r) {
        so[r] = ns;
        sn[r] = in_p[r].size() + out_p[r].size();
        ns += sn[r];
        ro[r] = nrv;
        rn[r] = static_cast<std::size_t>(cnt_r[2 * r] + cnt_r[2 * r + 1]);
        nrv += rn[r];
    }
    std::vector<double> ls(std::max<std::size_t>(ns, 1)), lr(std::max<std::size_t>(nrv, 1));
    for (std::size_t r = 0; r < nr; ++r) {
        std::copy(in_p[r].begin(), in_p[r].end(), ls.begin() + static_cast<std::ptrdiff_t>(so[r]));
        std::copy(out_p[r].begin(), out_p[r].end(), ls.begin() + static_cast<std::ptrdiff_t>(so[r] + in_p[r].size()));
    }
    compop_alltoallv_doubles_large(ls.data(), so, sn, lr.data(), ro, rn, comm);
    // what this rank packs for every rank, and adds from every rank
    std::vector<long> pack, scat;
    x.g_soff.assign(nr, 0);
    x.g_sn.assign(nr, 0);
    x.s_roff.assign(nr, 0);
    x.s_rn.assign(nr, 0);
    x.scat_lo.assign(nr + 1, 0);
    long at_s = 0, at_r = 0;
    for (std::size_t r = 0; r < nr; ++r) {
        const std::size_t ni = static_cast<std::size_t>(cnt_r[2 * r]), no = static_cast<std::size_t>(cnt_r[2 * r + 1]);
        const double* li = lr.data() + ro[r];
        x.g_soff[r] = static_cast<std::size_t>(at_s);
        for (std::size_t k = 0; k < ni; k += 2) {
            const long a = static_cast<long>(li[k]), l = static_cast<long>(li[k + 1]);
            for (long o = 0; o < l; o += kSegChunk)
                pack.insert(pack.end(), {a - x.part_lo + o, at_s + o, std::min(kSegChunk, l - o)});
            at_s += l;
        }
        x.g_sn[r] = static_cast<std::size_t>(at_s) - x.g_soff[r];
        x.s_roff[r] = static_cast<std::size_t>(at_r);
        x.scat_lo[r] = static_cast<int>(scat.size() / 3);
        for (std::size_t k = ni; k < ni + no; k += 2) {
            const long a = static_cast<long>(li[k]), l = static_cast<long>(li[k + 1]);
            for (long o = 0; o < l; o += kSegChunk)
                scat.insert(scat.end(), {at_r + o, a - x.part_lo + o, std::min(kSegChunk, l - o)});
            at_r += l;
        }
        x.s_rn[r] = static_cast<std::size_t>(at_r) - x.s_roff[r];
    }
    x.scat_lo[nr] = static_cast<int>(scat.size() / 3);
    x.n_pack = static_cast<int>(pack.size() / 3);
    // The exchanges pass counts and offsets to MPI as 32-bit numbers, and the buffers are allocated
    // here: both decided together, so that no rank stops alone inside the collectives.
    double big = static_cast<double>(std::max({at_s, at_r, v.in_n, v.out_n}));
    compop_allreduce_max_doubles(&big, 1, comm);
    if (big > static_cast<double>(INT_MAX))
        throw std::runtime_error("GpuExecutor: an exchange of the reach form passes " + std::to_string(INT_MAX)
                                 + " doubles on some rank; run on more ranks or without mv_reach");
    int alloc_ok = 1;
    try {
        x.d_send = pool_doubles(30, static_cast<std::size_t>(std::max(at_s, 1L)));
        x.d_recv = pool_doubles(31, static_cast<std::size_t>(std::max(at_r, 1L)));
        x.d_pack = pool_longs(32, std::max<std::size_t>(pack.size(), 1));
        x.d_scat = pool_longs(33, std::max<std::size_t>(scat.size(), 1));
    }
    catch (const std::exception&) {
        alloc_ok = 0;
    }
    compop_allreduce_min(alloc_ok, comm);
    if (!alloc_ok)
        throw GpuDavidsonFallback("GpuExecutor: the exchange buffers of the reach form do not fit on some rank");
    upload_longs(x.d_pack, pack);
    upload_longs(x.d_scat, scat);
    int one = compop_node_local_size(comm) == np ? 1 : 0;
    compop_allreduce_min(one, comm);
    x.nccl = one != 0;
    x.g_sent = x.g_recv = x.s_sent = x.s_recv = 0;
    for (std::size_t r = 0; r < nr; ++r) {
        if (static_cast<int>(r) == me)
            continue;
        x.g_sent += static_cast<double>(x.g_sn[r]);
        x.g_recv += static_cast<double>(x.g_rn[r]);
        x.s_sent += static_cast<double>(x.s_sn[r]);
        x.s_recv += static_cast<double>(x.s_rn[r]);
    }
    x.ready = true;
    if (compop_cfg().mv_reach_report != 0)
        std::fprintf(stderr,
                     "[reach-x] r=%d psi=%ld part=%ld in=%ld out=%ld gather_sent=%.0f gather_recv=%.0f "
                     "sigma_sent=%.0f sigma_recv=%.0f %s\n",
                     me,
                     total,
                     x.part_n,
                     v.in_n,
                     v.out_n,
                     x.g_sent,
                     x.g_recv,
                     x.s_sent,
                     x.s_recv,
                     x.nccl ? "nccl" : "mpi");
}

// The apply on the parts: the pieces of this rank's part that every rank reads go out in one
// all-to-all and its own input lands in its compact buffer; the plan runs; its compact output goes
// to the parts' owners in a second all-to-all, and each owner adds what it receives into its part,
// rank after rank (the same order on every apply). Returns the seconds of the two exchanges.
double GpuExecutor::apply_reach(const double* X, double* Y, std::size_t /*ld*/, const Comm& comm) {
    Impl& im = *impl_;
    Impl::ReachX& x = im.rx;
    if (!x.ready)
        reach_setup(comm);
    double wait = 0.0;
    if (x.n_pack) {
        reach_seg_kernel<<<seg_blocks(x.n_pack), 256>>>(X, x.d_send, x.d_pack, x.n_pack, 0);
        check_gpu(cudaGetLastError(), "reach pack");
    }
    {
        CProfScope _g("mv/reach-gather");
        CommLabel _l("mv/reach-gather");
        const double t0 = cprof_now();
        reach_exchange(x.d_send, x.g_soff, x.g_sn, im.d_psi, x.g_roff, x.g_rn, comm, x.nccl);
        wait += cprof_now() - t0;
    }
    Pass ps;
    pass_begin(1, ps);
    if (im.reach.out_n)
        check_gpu(cudaMemsetAsync(im.d_sig, 0, static_cast<std::size_t>(im.reach.out_n) * sizeof(double), 0),
                  "memset sig");
    run_chunks(im.win_chunk[0], im.win_chunk[1], im.d_sig, ps);
    if (compop_cfg().nan_check)
        audit_apply(im.d_sig, im.reach.out_n);
    pass_end(ps);
    {
        CProfScope _s("mv/sigma-deliver");
        CommLabel _l("mv/sigma-deliver");
        const double t0 = cprof_now();
        reach_deliver(Y, comm);
        wait += cprof_now() - t0;
    }
    return wait;
}

// The compact output to the owners of the parts, each adding what it receives into Y rank after rank.
void GpuExecutor::reach_deliver(double* Y, const Comm& comm) {
    Impl& im = *impl_;
    Impl::ReachX& x = im.rx;
    reach_exchange(im.d_sig, x.s_soff, x.s_sn, x.d_recv, x.s_roff, x.s_rn, comm, x.nccl);
    check_gpu(cudaMemsetAsync(Y, 0, static_cast<std::size_t>(im.vw.rows) * sizeof(double), 0), "memset parts");
    for (std::size_t r = 0; r + 1 < x.scat_lo.size(); ++r) {
        const int n = x.scat_lo[r + 1] - x.scat_lo[r];
        if (n)
            reach_seg_kernel<<<seg_blocks(n), 256>>>(x.d_recv, Y, x.d_scat + 3L * x.scat_lo[r], n, 1);
    }
    check_gpu(cudaGetLastError(), "reach add");
}

// The partial share of this rank, evaluated block by block over the blocks of its output segments
// and laid out like its compact output, then delivered like σ.
bool GpuExecutor::deliver_parts(const std::function<void(long, long, double*)>& range, double* Y, const Comm& comm) {
    Impl& im = *impl_;
    if (!im.reach.on)
        return false;
    if (!im.rx.ready)
        reach_setup(comm);
    const VecReach& v = im.reach;
    std::vector<double> c(static_cast<std::size_t>(std::max(v.out_n, 1L))), blk;
    long b_lo = -1, b_hi = -1;
    std::size_t bi = 0;
    // a segment may run over several whole blocks: block by block
    for (std::size_t i = 0; i < v.out_off.size(); ++i)
        for (long a = v.out_off[i], e = a + v.out_len[i], at = v.out_pos[i]; a < e;) {
            if (a < b_lo || a >= b_hi) {
                while (bi + 1 < im.h_out_blk.size() && im.h_out_blk[bi + 1] <= a)
                    ++bi;
                b_lo = im.h_out_blk[bi];
                b_hi = im.h_out_blk[bi + 1];
                blk.resize(static_cast<std::size_t>(b_hi - b_lo));
                range(b_lo, b_hi, blk.data());
            }
            const long b = std::min(e, b_hi);
            std::copy(blk.begin() + (a - b_lo), blk.begin() + (b - b_lo), c.begin() + at);
            at += b - a;
            a = b;
        }
    if (v.out_n)
        check_gpu(
            cudaMemcpy(im.d_sig, c.data(), static_cast<std::size_t>(v.out_n) * sizeof(double), cudaMemcpyHostToDevice),
            "H2D partial share");
    CommLabel _l("mv/diag-deliver");
    reach_deliver(Y, comm);
    return true;
}

// A plan in reach form on whole vectors, without collectives: its segments of psi into the compact
// input, the plan, the compact output into its segments of sig (zero elsewhere).
void GpuExecutor::apply_reach_whole(const double* psi, double* sig, bool host) {
    Impl& im = *impl_;
    Impl::ReachX& x = im.rx;
    const VecReach& v = im.reach;
    const auto triples = [](const std::vector<long>& a, const std::vector<long>& b, const std::vector<long>& l) {
        std::vector<long> t;
        t.reserve(3 * a.size());
        for (std::size_t i = 0; i < a.size(); ++i)
            for (long o = 0; o < l[i]; o += kSegChunk)
                t.insert(t.end(), {a[i] + o, b[i] + o, std::min(kSegChunk, l[i] - o)});
        return t;
    };
    const int n_in = static_cast<int>(v.in_off.size()), n_out = static_cast<int>(v.out_off.size());
    if (host) {
        std::vector<double> c(static_cast<std::size_t>(std::max(v.in_n, 1L)));
        for (int i = 0; i < n_in; ++i)
            std::copy(psi + v.in_off[i], psi + v.in_off[i] + v.in_len[i], c.begin() + v.in_pos[i]);
        if (v.in_n)
            check_gpu(cudaMemcpy(im.d_psi,
                                 c.data(),
                                 static_cast<std::size_t>(v.in_n) * sizeof(double),
                                 cudaMemcpyHostToDevice),
                      "H2D reach input");
    }
    else {
        if (!x.d_whole_in) {
            const std::vector<long> ti = triples(v.in_off, v.in_pos, v.in_len);
            const std::vector<long> to = triples(v.out_pos, v.out_off, v.out_len);
            x.n_whole_in = static_cast<int>(ti.size() / 3);
            x.n_whole_out = static_cast<int>(to.size() / 3);
            x.d_whole_in = pool_longs(34, std::max<std::size_t>(ti.size(), 1));
            x.d_whole_out = pool_longs(35, std::max<std::size_t>(to.size(), 1));
            upload_longs(x.d_whole_in, ti);
            upload_longs(x.d_whole_out, to);
        }
        if (x.n_whole_in)
            reach_seg_kernel<<<seg_blocks(x.n_whole_in), 256>>>(psi, im.d_psi, x.d_whole_in, x.n_whole_in, 0);
        check_gpu(cudaGetLastError(), "reach input");
    }
    Pass ps;
    pass_begin(1, ps);
    if (v.out_n)
        check_gpu(cudaMemsetAsync(im.d_sig, 0, static_cast<std::size_t>(v.out_n) * sizeof(double), 0), "memset sig");
    run_chunks(im.win_chunk[0], im.win_chunk[1], im.d_sig, ps);
    if (compop_cfg().nan_check)
        audit_apply(im.d_sig, v.out_n);
    pass_end(ps);
    if (host) {
        std::vector<double> c(static_cast<std::size_t>(std::max(v.out_n, 1L)));
        if (v.out_n)
            check_gpu(cudaMemcpy(c.data(),
                                 im.d_sig,
                                 static_cast<std::size_t>(v.out_n) * sizeof(double),
                                 cudaMemcpyDeviceToHost),
                      "D2H reach output");
        std::fill(sig, sig + im.total_sig, 0.0);
        for (int i = 0; i < n_out; ++i)
            std::copy(c.begin() + v.out_pos[i], c.begin() + v.out_pos[i] + v.out_len[i], sig + v.out_off[i]);
        return;
    }
    check_gpu(cudaMemsetAsync(sig, 0, static_cast<std::size_t>(im.total_sig) * sizeof(double), 0), "memset whole sig");
    if (x.n_whole_out)
        reach_seg_kernel<<<seg_blocks(x.n_whole_out), 256>>>(im.d_sig, sig, x.d_whole_out, x.n_whole_out, 0);
    check_gpu(cudaGetLastError(), "reach output");
}

const VecWindows* GpuExecutor::vec_windows() const {
    return impl_->vw.empty() ? nullptr : &impl_->vw;
}

// The windowed apply above one rank. Per step k: the input windows step k + 1 reads first are
// all-gathered on the collective lane (their slots belong to windows read for the last time before
// step k, so the lane waits for compute k − 1 only), window k runs on the default stream once its
// own input has landed, and its σ window is reduce-scattered into the parts of Y on the lane after
// it. The lane runs G(k + 1) and RS(k − 1) beside compute k; G(k) follows RS(k − 2) on the lane, so
// the wait for G(k) also frees the σ buffer that window k reuses. Without NCCL the collectives
// block at the same points. Several columns go through the staging buffer: gathered columns into
// the wide layout of their slot, the wide σ window into columns.
double GpuExecutor::apply_parts_device(const double* X, double* Y, int a, std::size_t ld, const Comm& comm) {
    Impl& im = *impl_;
    const VecWindows& w = im.vw;
    if (w.empty())
        throw std::logic_error("GpuExecutor: a parts apply on a plan without windows");
    if (im.reach.on) {
        if (a != 1)
            throw std::logic_error("GpuExecutor: a plan in reach form applies one column at a time");
        return apply_reach(X, Y, ld, comm);
    }
    if (a < 1 || a > im.kcap)
        throw std::logic_error("GpuExecutor: " + std::to_string(a) + " columns in one parts apply, at most "
                               + std::to_string(im.kcap));
    const int m = w.count();
    const cudaStream_t lane = detail::win_lane(comm);
    // the collectives beside the GEMMs on the windowed communicator (one window overlaps nothing)
    const bool own = m > 1;
    const bool timed = cprof_on();
    const long wa = a;
    // the events: entry, per step in / comp / rs, and with timing the brackets of the lane's
    // gathers and reduce-scatters and of the default stream's waits
    const std::size_t E_IN = 1, E_CO = E_IN + m, E_RS = E_CO + m, E_T = E_RS + m;
    const std::size_t T_G0 = E_T, T_G1 = T_G0 + m, T_R0 = T_G1 + m, T_R1 = T_R0 + m, T_W0 = T_R1 + m, T_W1 = T_W0 + m,
                      T_E0 = T_W1 + m, T_E1 = T_E0 + 1, T_N = T_E1 + 1;
    im.ensure_events(lane ? (timed ? T_N : E_T) : 0);
    cudaEvent_t* ev = im.wev.data();
    const int threads = 256;
    const auto blocks_of = [threads](long n) {
        return static_cast<int>(std::min<long>((n + threads - 1) / threads, 65535L));
    };
    // the gathers of the windows step k reads first, on stream s
    std::vector<double> g_bytes(static_cast<std::size_t>(m), 0.0), host_g(static_cast<std::size_t>(m), 0.0),
        host_r(static_cast<std::size_t>(m), 0.0);
    const auto gather = [&](int k, cudaStream_t s) {
        for (int j = 0; j < m; ++j) {
            const VecWindows::Win& y = w.win[static_cast<std::size_t>(j)];
            if (y.first != k)
                continue;
            g_bytes[static_cast<std::size_t>(k)] += static_cast<double>(y.part) * wa * sizeof(double);
            const double t0 = !lane && timed ? cprof_now() : 0.0;
            std::optional<CommLabel> label; // a blocking collective books itself
            if (!lane)
                label.emplace("mv/krylov-gather");
            if (a == 1) {
                detail::win_allgather(X + y.off,
                                      ld,
                                      im.d_psi + y.pos,
                                      0,
                                      static_cast<std::size_t>(y.part),
                                      1,
                                      comm,
                                      s,
                                      own);
            }
            else {
                const long slot = w.slot(j);
                detail::win_allgather(X + y.off,
                                      ld,
                                      im.d_stage,
                                      static_cast<std::size_t>(slot),
                                      static_cast<std::size_t>(y.part),
                                      a,
                                      comm,
                                      s,
                                      own);
                if (y.b_hi > y.b_lo)
                    win_wide_kernel<<<blocks_of(wa * (y.hi - y.lo)), threads, 0, s>>>(im.d_stage,
                                                                                      im.d_psi + wa * y.pos,
                                                                                      im.d_blk_off + y.b_lo,
                                                                                      im.d_blk_cols + y.b_lo,
                                                                                      y.b_hi - y.b_lo,
                                                                                      y.lo,
                                                                                      wa,
                                                                                      slot,
                                                                                      1);
                check_gpu(cudaGetLastError(), "window to wide");
            }
            if (!lane && timed)
                host_g[static_cast<std::size_t>(k)] += cprof_now() - t0;
        }
    };
    // the reduce-scatter of window k's σ buffer sg into the parts of Y, on stream s
    const auto reduce = [&](int k, const double* sg, cudaStream_t s) {
        const VecWindows::Win& y = w.win[static_cast<std::size_t>(k)];
        const long slot = w.slot(k);
        const double t0 = !lane && timed ? cprof_now() : 0.0;
        std::optional<CommLabel> label;
        if (!lane)
            label.emplace("mv/sigma-reduce");
        if (a == 1) {
            detail::win_reduce_scatter(sg, 0, Y + y.off, ld, static_cast<std::size_t>(y.part), 1, comm, s, own);
        }
        else {
            check_gpu(cudaMemsetAsync(im.d_stage, 0, static_cast<std::size_t>(wa * slot) * sizeof(double), s),
                      "zero stage");
            if (y.b_hi > y.b_lo)
                win_wide_kernel<<<blocks_of(wa * (y.hi - y.lo)), threads, 0, s>>>(im.d_stage,
                                                                                  const_cast<double*>(sg),
                                                                                  im.d_blk_off + y.b_lo,
                                                                                  im.d_blk_cols + y.b_lo,
                                                                                  y.b_hi - y.b_lo,
                                                                                  y.lo,
                                                                                  wa,
                                                                                  slot,
                                                                                  0);
            check_gpu(cudaGetLastError(), "wide to window");
            detail::win_reduce_scatter(im.d_stage,
                                       static_cast<std::size_t>(slot),
                                       Y + y.off,
                                       ld,
                                       static_cast<std::size_t>(y.part),
                                       a,
                                       comm,
                                       s,
                                       own);
        }
        if (!lane && timed)
            host_r[static_cast<std::size_t>(k)] += cprof_now() - t0;
    };
    Pass ps;
    pass_begin(a, ps);
    // the σ window of window k
    const auto sig_of = [&](int k) { return im.d_sig + wa * w.win[static_cast<std::size_t>(k)].spos; };
    // The decoupled pipeline: every input gathered at the start, a reduce-scatter behind each
    // window's compute, one wait for them at the end. The lean one: the gathers of step k + 1
    // beside compute k, compute k after its input (and with it the reduction two steps back).
    const bool lean = w.lean;
    if (lane) {
        check_gpu(cudaEventRecord(ev[0], 0), "window entry");
        check_gpu(cudaStreamWaitEvent(lane, ev[0], 0), "lane after entry");
        for (int k = 0; k < (lean ? 1 : m); ++k) {
            const std::size_t K = static_cast<std::size_t>(k);
            if (timed)
                check_gpu(cudaEventRecord(ev[T_G0 + K], lane), "time gather");
            gather(k, lane);
            if (timed)
                check_gpu(cudaEventRecord(ev[T_G1 + K], lane), "time gather");
            check_gpu(cudaEventRecord(ev[E_IN + K], lane), "window input");
        }
    }
    else {
        gather(0, nullptr);
    }
    for (int k = 0; k < m; ++k) {
        const std::size_t K = static_cast<std::size_t>(k);
        if (lane && lean && k + 1 < m) { // the next step's input, beside this step's compute
            if (timed)
                check_gpu(cudaEventRecord(ev[T_G0 + K + 1], lane), "time gather");
            gather(k + 1, lane);
            if (timed)
                check_gpu(cudaEventRecord(ev[T_G1 + K + 1], lane), "time gather");
            check_gpu(cudaEventRecord(ev[E_IN + K + 1], lane), "window input");
        }
        if (lane) {
            if (timed)
                check_gpu(cudaEventRecord(ev[T_W0 + K], 0), "time wait");
            check_gpu(cudaStreamWaitEvent(0, ev[E_IN + K], 0), "wait window input");
            if (timed)
                check_gpu(cudaEventRecord(ev[T_W1 + K], 0), "time wait");
        }
        double* sg = sig_of(k);
        check_gpu(cudaMemsetAsync(sg, 0, static_cast<std::size_t>(wa * w.slot(k)) * sizeof(double), 0),
                  "memset sig window");
        run_chunks(im.win_chunk[K], im.win_chunk[K + 1], sg, ps);
        if (compop_cfg().nan_check)
            audit_apply(sg, wa * w.slot(k));
        if (lane) {
            check_gpu(cudaEventRecord(ev[E_CO + K], 0), "window computed");
            check_gpu(cudaStreamWaitEvent(lane, ev[E_CO + K], 0), "lane after compute");
            if (timed)
                check_gpu(cudaEventRecord(ev[T_R0 + K], lane), "time reduce");
            reduce(k, sg, lane);
            if (timed)
                check_gpu(cudaEventRecord(ev[T_R1 + K], lane), "time reduce");
            check_gpu(cudaEventRecord(ev[E_RS + K], lane), "window reduced");
        }
        else {
            reduce(k, sg, nullptr);
            if (k + 1 < m)
                gather(k + 1, nullptr);
        }
    }
    if (lane) {
        if (timed)
            check_gpu(cudaEventRecord(ev[T_E0], 0), "time tail");
        check_gpu(cudaStreamWaitEvent(0, ev[E_RS + static_cast<std::size_t>(m) - 1], 0), "wait last reduce");
        if (timed)
            check_gpu(cudaEventRecord(ev[T_E1], 0), "time tail");
    }
    pass_end(ps);
    if (!timed)
        return 0.0;
    // The ledger: per step the gathers' bytes, the seconds the default stream waited for them and
    // their span on the lane; per window the reduce-scatter's. A wait of the default stream is
    // charged to the lane work it overlapped (lean: the reduce-scatter two steps back precedes the
    // gather on the lane; the final wait: the reduce-scatters still running).
    std::vector<double> blk_g(static_cast<std::size_t>(m), 0.0), blk_r(static_cast<std::size_t>(m), 0.0),
        win_g(static_cast<std::size_t>(m), 0.0), win_r(static_cast<std::size_t>(m), 0.0);
    if (lane) {
        check_gpu(cudaEventSynchronize(ev[T_E1]), "window timing");
        const auto at = [&](std::size_t e) {
            float ms = 0.0f;
            check_gpu(cudaEventElapsedTime(&ms, ev[0], ev[e]), "window timing");
            return ms * 1e-3;
        };
        const auto overlap = [](double a0, double a1, double b0, double b1) {
            return std::max(0.0, std::min(a1, b1) - std::max(a0, b0));
        };
        for (int k = 0; k < m; ++k) {
            const std::size_t K = static_cast<std::size_t>(k);
            win_g[K] = at(T_G1 + K) - at(T_G0 + K);
            win_r[K] = at(T_R1 + K) - at(T_R0 + K);
        }
        for (int k = 0; k < m; ++k) {
            const std::size_t K = static_cast<std::size_t>(k);
            const double w0 = at(T_W0 + K), w1 = at(T_W1 + K);
            double rs = 0.0;
            if (lean && k >= 2)
                rs = overlap(w0, w1, at(T_R0 + K - 2), at(T_R1 + K - 2));
            const double rest = std::max(0.0, (w1 - w0) - rs);
            if (!lean || g_bytes[K] > 0.0 || k < 2)
                blk_g[K] += rest;
            else
                rs += rest; // no gather at this step: the lane was finishing RS(k − 2)
            if (lean && k >= 2)
                blk_r[K - 2] += rs;
        }
        const double e0 = at(T_E0), e1 = at(T_E1);
        double tail = e1 - e0;
        for (int k = 0; k < m && tail > 0.0; ++k) {
            const std::size_t K = static_cast<std::size_t>(k);
            const double o = std::min(tail, overlap(e0, e1, at(T_R0 + K), at(T_R1 + K)));
            blk_r[K] += o;
            tail -= o;
        }
        blk_r[static_cast<std::size_t>(m) - 1] += std::max(0.0, tail);
    }
    else {
        blk_g = host_g;
        blk_r = host_r;
        win_g = host_g;
        win_r = host_r;
    }
    double wait_g = 0.0, wait_r = 0.0;
    for (int k = 0; k < m; ++k) {
        const std::size_t K = static_cast<std::size_t>(k);
        if (lane && g_bytes[K] > 0.0)
            comm_record_at("mv/krylov-gather",
                           static_cast<std::size_t>(g_bytes[K]),
                           blk_g[K],
                           win_g[K],
                           0.0,
                           comm_wire_bytes("allgather", g_bytes[K], comm.size));
        if (lane) {
            const std::size_t rb =
                static_cast<std::size_t>(w.win[K].part) * static_cast<std::size_t>(a) * sizeof(double);
            comm_record_at("mv/sigma-reduce",
                           rb,
                           blk_r[K],
                           win_r[K],
                           0.0,
                           comm_wire_bytes("reduce_scatter", static_cast<double>(rb), comm.size));
        }
        wait_g += blk_g[K];
        wait_r += blk_r[K];
    }
    cprof_add("mv/krylov-gather", wait_g);
    cprof_add("mv/sigma-reduce", wait_r);
    return wait_g + wait_r;
}

long GpuExecutor::size() const {
    return impl_->total_psi;
}

void GpuExecutor::apply_host(const double* psi, double* sig) {
    Impl& im = *impl_;
    if (im.total_sig == 0)
        return;
    if (!im.vw.empty()) {
        apply_windows(psi, sig, true);
        return;
    }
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
    if (!im.vw.empty()) {
        apply_windows(d_psi, d_sig, false);
        return;
    }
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
    if (!im.vw.empty()) { // whole vectors of a windowed plan: one column at a time
        LinearOperator::apply_block_device(X, Y, l);
        return;
    }
    if (l.a > im.kcap)
        throw std::logic_error("GpuExecutor: " + std::to_string(l.a) + " columns in one apply, at most "
                               + std::to_string(im.kcap));
    const int threads = 256;
    const long total = static_cast<long>(l.a) * im.total_psi;
    const int blocks = static_cast<int>(std::min<long>((total + threads - 1) / threads, 65535L));
    wide_copy_kernel<<<blocks, threads>>>(const_cast<double*>(X),
                                          im.d_psi,
                                          im.d_blk_off,
                                          im.d_blk_cols,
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
                                          im.d_blk_off,
                                          im.d_blk_cols,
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
    if (!im.vw.empty()) { // whole vectors of a windowed plan: one column at a time
        LinearOperator::apply_block_host(X, Y, l);
        return;
    }
    if (l.a > im.kcap)
        throw std::logic_error("GpuExecutor: " + std::to_string(l.a) + " columns in one apply, at most "
                               + std::to_string(im.kcap));
    PsiLayout L; // the packed blocks as far as the gather and the scatter read them
    L.total = im.h_blk_off.back();
    L.blk.resize(im.h_blk_cols.size());
    for (std::size_t b = 0; b < L.blk.size(); ++b) {
        const long len = im.h_blk_off[b + 1] - im.h_blk_off[b];
        L.blk[b].off = im.h_blk_off[b];
        L.blk[b].cols = im.h_blk_cols[b];
        L.blk[b].rows = im.h_blk_cols[b] > 0 ? static_cast<int>(len / im.h_blk_cols[b]) : 0;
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
void GpuExecutor::audit_apply(const double* sig, long sig_n) {
    Impl& im = *impl_;
    ++im.aud_bond_applies;
    check_gpu(cudaDeviceSynchronize(), "nan audit drain");
    if (!nonfinite_slots({sig ? sig : im.d_sig}, {sig ? sig_n : im.sig_len})[0])
        return;
    // a windowed plan's input slots hold windows not gathered yet
    const bool psi_bad = !sig && nonfinite_slots({im.d_psi}, {im.psi_len})[0] != 0;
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
