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

#include "compop/backend/kernels.hpp"

#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/transfer.hpp"

#include "compop/backend/gpu/internal.cuh"
#include "compop/backend/gpu/util.hpp"

#include "compop/backend/gpu/port.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace compop {

using namespace detail;

namespace {
double* g_stack_scratch = nullptr;
std::size_t g_stack_cap = 0;
} // namespace

std::size_t detail::stack_scratch_doubles() {
    return g_stack_cap;
}

namespace {
// Batched block gather into a uniform stack (the stack-GEMM S former): segment g copies the
// (R x C) row-major block at src[g] to dst + doff[g], transposed when tr[g] is set, and writes
// zeros when src[g] is null (a block the operator does not carry). Tiled through shared memory;
// work unit = one 32x32 tile, located by binary search in the per-segment tile prefix.
__global__ void stack_gather_kernel(const double* const* src,
                                    double* dst,
                                    const long* doff,
                                    const int* rows,
                                    const int* cols,
                                    const int* tr,
                                    int nseg,
                                    const int* tile0,
                                    long ntile) {
    __shared__ double tile[32][33];
    for (long t = blockIdx.x; t < ntile; t += gridDim.x) {
        int lo = 0, hi = nseg - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (tile0[mid] <= t)
                lo = mid;
            else
                hi = mid - 1;
        }
        const int g = lo;
        const double* sp = src[g];
        double* dp = dst + doff[g];
        const int R = rows[g], C = cols[g];
        const int tiles_c = (C + 31) / 32;
        const long lt = t - tile0[g];
        const int tr_ = static_cast<int>(lt / tiles_c), tc = static_cast<int>(lt % tiles_c);
        if (!tr[g]) { // straight copy (or zero fill), coalesced on both sides
            for (int i = threadIdx.y; i < 32; i += blockDim.y) {
                const int r = tr_ * 32 + i, c = tc * 32 + threadIdx.x;
                if (r < R && c < C)
                    dp[static_cast<long>(r) * C + c] = sp ? sp[static_cast<long>(r) * C + c] : 0.0;
            }
            continue;
        }
        for (int i = threadIdx.y; i < 32; i += blockDim.y) {
            const int r = tr_ * 32 + i, c = tc * 32 + threadIdx.x;
            tile[i][threadIdx.x] = (r < R && c < C && sp) ? sp[static_cast<long>(r) * C + c] : 0.0;
        }
        __syncthreads();
        for (int i = threadIdx.y; i < 32; i += blockDim.y) {
            const int c = tc * 32 + i, r = tr_ * 32 + threadIdx.x;
            if (r < R && c < C)
                dp[static_cast<long>(c) * R + r] = tile[threadIdx.x][i];
        }
        __syncthreads();
    }
}
} // namespace

// ---- weighted Frobenius traces against a resident region (contract in kernels.hpp) ----------
namespace {
__global__ void block_dots_kernel(const double* reg,
                                  const double* const* ops,
                                  const long* spec,
                                  const double* w,
                                  const char* tr,
                                  const int* beg,
                                  double* out) {
    __shared__ double sh[256];
    const int slot = blockIdx.x;
    double tot = 0.0;
    for (int i = beg[slot]; i < beg[slot + 1]; ++i) {
        const long off = spec[3 * i], rows = spec[3 * i + 1], cols = spec[3 * i + 2];
        const double* W = reg + off;
        const double* A = ops[i];
        double acc = 0.0;
        if (!A) { // identity side: the block's diagonal
            for (long d = threadIdx.x; d < rows; d += blockDim.x)
                acc += W[d * cols + d];
        }
        else if (!tr[i]) {
            const long n = rows * cols;
            for (long e = threadIdx.x; e < n; e += blockDim.x)
                acc += A[e] * W[e];
        }
        else { // the device copy holds the operator transposed
            const long n = rows * cols;
            for (long e = threadIdx.x; e < n; e += blockDim.x) {
                const long a = e / cols;
                acc += A[(e - a * cols) * rows + a] * W[e];
            }
        }
        sh[threadIdx.x] = acc;
        __syncthreads();
        for (int s = static_cast<int>(blockDim.x) / 2; s > 0; s >>= 1) {
            if (static_cast<int>(threadIdx.x) < s)
                sh[threadIdx.x] += sh[threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0)
            tot += w[i] * sh[0];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        out[slot] = tot;
}
} // namespace

void gpu_block_dots(const double* d_region,
                    const std::vector<const double*>& ops,
                    const std::vector<std::array<long, 3>>& spec,
                    const std::vector<double>& weight,
                    const std::vector<char>& trans,
                    const std::vector<int>& beg,
                    std::vector<double>& out) {
    const int nslot = static_cast<int>(beg.size()) - 1;
    if (nslot <= 0)
        return;
    out.assign(static_cast<std::size_t>(nslot), 0.0);
    if (spec.empty())
        return;
    const std::size_t nd = spec.size();
    auto up = [](int slot, const void* src, std::size_t bytes) {
        void* d = res_get(slot, bytes);
        check_gpu(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice), "H2D block-dot descriptors");
        return d;
    };
    const double** d_ops = static_cast<const double**>(up(13, ops.data(), nd * sizeof(const double*)));
    const long* d_spec = static_cast<const long*>(up(14, spec.data(), nd * 3 * sizeof(long)));
    const double* d_w = static_cast<const double*>(up(15, weight.data(), nd * sizeof(double)));
    const char* d_tr = static_cast<const char*>(up(16, trans.data(), nd * sizeof(char)));
    const int* d_beg = static_cast<const int*>(up(17, beg.data(), beg.size() * sizeof(int)));
    double* d_out = static_cast<double*>(res_get(18, static_cast<std::size_t>(nslot) * sizeof(double)));
    block_dots_kernel<<<nslot, 256>>>(d_region, d_ops, d_spec, d_w, d_tr, d_beg, d_out);
    check_gpu(cudaGetLastError(), "block-dot kernel launch");
    check_gpu(cudaMemcpy(out.data(), d_out, static_cast<std::size_t>(nslot) * sizeof(double), cudaMemcpyDeviceToHost),
              "D2H block dots");
}

namespace {
// One thread block per segment (grid-strided): flag[s] = 1 when segment s of base holds a nonzero.
__global__ void segments_nonzero_kernel(const double* base, const long* seg, int n, int* flag) {
    for (int s = blockIdx.x; s < n; s += gridDim.x) {
        const double* p = base + seg[2 * s];
        const long len = seg[2 * s + 1];
        int nz = 0;
        for (long e = threadIdx.x; e < len && !nz; e += blockDim.x)
            nz = p[e] != 0.0;
        nz = __syncthreads_or(nz);
        if (threadIdx.x == 0)
            flag[s] = nz;
    }
}
} // namespace

void gpu_segments_nonzero(const double* d_base, const std::vector<std::array<long, 2>>& segs, std::vector<char>& nz) {
    const int n = static_cast<int>(segs.size());
    nz.assign(segs.size(), 0);
    if (n == 0)
        return;
    long* d_seg = static_cast<long*>(res_get(13, segs.size() * 2 * sizeof(long)));
    int* d_flag = static_cast<int*>(res_get(18, segs.size() * sizeof(int)));
    check_gpu(cudaMemcpy(d_seg, segs.data(), segs.size() * 2 * sizeof(long), cudaMemcpyHostToDevice),
              "H2D nonzero segments");
    segments_nonzero_kernel<<<std::min(n, 65535), 256>>>(d_base, d_seg, n, d_flag);
    check_gpu(cudaGetLastError(), "nonzero segments kernel launch");
    std::vector<int> flag(segs.size());
    check_gpu(cudaMemcpy(flag.data(), d_flag, segs.size() * sizeof(int), cudaMemcpyDeviceToHost),
              "D2H nonzero segments");
    for (std::size_t i = 0; i < segs.size(); ++i)
        nz[i] = static_cast<char>(flag[i] != 0);
}

// Contract in kernels.hpp (grow-only, no zeroing — every byte is written before it is read).

void gpu_stack_scratch_release() {
    if (g_stack_scratch)
        check_gpu(gpu_free(g_stack_scratch), "free stack scratch");
    g_stack_scratch = nullptr;
    g_stack_cap = 0;
}
double* gpu_stack_scratch(std::size_t n) {
    if (n > g_stack_cap) {
        if (g_stack_scratch)
            check_gpu(gpu_free(g_stack_scratch), "free stack scratch");
        g_stack_scratch = nullptr;
        g_stack_cap = 0;
        check_gpu(gpu_malloc(&g_stack_scratch, (n ? n : 1) * sizeof(double), MemTag::StackScratch),
                  "alloc stack scratch");
        g_stack_cap = n;
    }
    return g_stack_scratch;
}

// Contract in kernels.hpp: the batched gather (see stack_gather_kernel).
void gpu_stack_gather(const std::vector<const double*>& src,
                      double* dst,
                      const std::vector<std::array<long, 4>>& segs) {
    if (segs.empty() || !gpu_available())
        return;
    const int n = static_cast<int>(segs.size());
    std::vector<long> doff(n);
    std::vector<int> geo(static_cast<std::size_t>(3) * n), t0(n);
    long ntile = 0;
    for (int i = 0; i < n; ++i) {
        doff[i] = segs[i][0];
        geo[i] = static_cast<int>(segs[i][1]);
        geo[n + i] = static_cast<int>(segs[i][2]);
        geo[2 * n + i] = static_cast<int>(segs[i][3]);
        t0[i] = static_cast<int>(ntile);
        ntile += static_cast<long>((segs[i][1] + 31) / 32) * ((segs[i][2] + 31) / 32);
    }
    const double** d_src = static_cast<const double**>(res_get(10, src.size() * sizeof(double*)));
    long* d_off = static_cast<long*>(res_get(11, doff.size() * sizeof(long)));
    int* d_geo = static_cast<int*>(res_get(12, geo.size() * sizeof(int)));
    int* d_t0 = static_cast<int*>(res_get(14, t0.size() * sizeof(int)));
    check_gpu(cudaMemcpy(d_src, src.data(), src.size() * sizeof(double*), cudaMemcpyHostToDevice), "gather src h2d");
    check_gpu(cudaMemcpy(d_off, doff.data(), doff.size() * sizeof(long), cudaMemcpyHostToDevice), "gather off h2d");
    check_gpu(cudaMemcpy(d_geo, geo.data(), geo.size() * sizeof(int), cudaMemcpyHostToDevice), "gather geo h2d");
    check_gpu(cudaMemcpy(d_t0, t0.data(), t0.size() * sizeof(int), cudaMemcpyHostToDevice), "gather t0 h2d");
    const int blocks = static_cast<int>(std::min<long>(ntile, 65535));
    stack_gather_kernel<<<blocks, dim3(32, 8)>>>(d_src, dst, d_off, d_geo, d_geo + n, d_geo + 2 * n, n, d_t0, ntile);
    check_gpu(cudaGetLastError(), "stack gather");
}

// Piece scatter (see kernels.hpp): element (i, k) of block b — located by binary search over
// the blocks' row offsets — is added once into its slab slot.
__global__ void stack_scatter_kernel(const long* rowoff,
                                     const int* elems,
                                     const long* dstoff,
                                     const double* alpha,
                                     int nblk,
                                     const double* t,
                                     long ld_t,
                                     int nkeys,
                                     long total,
                                     double* out,
                                     long col_stride,
                                     const int* tcols) {
    for (long idx = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; idx < total * nkeys;
         idx += static_cast<long>(gridDim.x) * blockDim.x) {
        const int k = static_cast<int>(idx / total);
        const long r = idx - static_cast<long>(k) * total;
        int lo = 0, hi = nblk - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (rowoff[mid] <= r)
                lo = mid;
            else
                hi = mid - 1;
        }
        const long i = r - rowoff[lo];
        if (i >= elems[lo])
            continue; // a gap between blocks
        long o = i;
        if (tcols && tcols[lo] > 0) {
            const long c = tcols[lo];
            o = (i % c) * (elems[lo] / c) + i / c;
        }
        out[dstoff[lo] + static_cast<long>(k) * col_stride + o] += alpha[lo] * t[r + static_cast<long>(k) * ld_t];
    }
}
// stack_scatter_kernel for one block at offset 0, its fields as arguments.
__global__ void stack_scatter1_kernel(int elems,
                                      long dstoff,
                                      double alpha,
                                      const double* t,
                                      long ld_t,
                                      int nkeys,
                                      double* out,
                                      long col_stride,
                                      int tcols) {
    for (long idx = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; idx < static_cast<long>(elems) * nkeys;
         idx += static_cast<long>(gridDim.x) * blockDim.x) {
        const int k = static_cast<int>(idx / elems);
        const long i = idx - static_cast<long>(k) * elems;
        long o = i;
        if (tcols > 0) {
            const long c = tcols;
            o = (i % c) * (elems / c) + i / c;
        }
        out[dstoff + static_cast<long>(k) * col_stride + o] += alpha * t[i + static_cast<long>(k) * ld_t];
    }
}
__global__ void diag_add_kernel(double* out, const long* dstoff, const long* voff, const int* n, const double* vals) {
    const int s = blockIdx.x;
    const long ns = n[s];
    double* d = out + dstoff[s];
    const double* v = vals + voff[s];
    for (long r = threadIdx.x; r < ns; r += blockDim.x)
        d[r * (ns + 1)] += v[r];
}
void gpu_diag_add(double* out,
                  const std::vector<long>& dstoff,
                  const std::vector<int>& n,
                  const std::vector<double>& vals) {
    const int ns = static_cast<int>(dstoff.size());
    if (ns == 0 || vals.empty() || !gpu_available())
        return;
    std::vector<long> lv(2 * static_cast<std::size_t>(ns));
    long o = 0;
    for (int s = 0; s < ns; ++s) {
        lv[static_cast<std::size_t>(s)] = dstoff[static_cast<std::size_t>(s)];
        lv[static_cast<std::size_t>(ns + s)] = o;
        o += n[static_cast<std::size_t>(s)];
    }
    long* d_l = static_cast<long*>(res_get(19, lv.size() * sizeof(long)));
    int* d_n = static_cast<int*>(res_get(20, n.size() * sizeof(int)));
    double* d_v = static_cast<double*>(res_get(21, vals.size() * sizeof(double)));
    check_gpu(cudaMemcpy(d_l, lv.data(), lv.size() * sizeof(long), cudaMemcpyHostToDevice), "diag add l h2d");
    check_gpu(cudaMemcpy(d_n, n.data(), n.size() * sizeof(int), cudaMemcpyHostToDevice), "diag add n h2d");
    check_gpu(cudaMemcpy(d_v, vals.data(), vals.size() * sizeof(double), cudaMemcpyHostToDevice), "diag add v h2d");
    diag_add_kernel<<<ns, 128>>>(out, d_l, d_l + ns, d_n, d_v);
    check_gpu(cudaGetLastError(), "diag add");
}
void gpu_stack_scatter(const std::vector<long>& rowoff,
                       const std::vector<int>& elems,
                       const std::vector<long>& dstoff,
                       const std::vector<double>& alpha,
                       const double* t,
                       long ld_t,
                       int nkeys,
                       double* out,
                       long col_stride,
                       const std::vector<int>* tcols) {
    const int n = static_cast<int>(rowoff.size());
    if (n == 0 || nkeys == 0 || !gpu_available())
        return;
    const long total = rowoff.back() + elems.back();
    if (total == 0)
        return;
    if (n == 1 && rowoff[0] == 0) { // one block: no tables to upload
        const long work = total * nkeys;
        const int blocks = static_cast<int>(std::min<long>((work + 255) / 256, 65535));
        stack_scatter1_kernel<<<blocks, 256>>>(elems[0],
                                               dstoff[0],
                                               alpha[0],
                                               t,
                                               ld_t,
                                               nkeys,
                                               out,
                                               col_stride,
                                               tcols ? (*tcols)[0] : 0);
        check_gpu(cudaGetLastError(), "stack scatter");
        return;
    }
    long* d_ro = static_cast<long*>(res_get(15, rowoff.size() * sizeof(long)));
    int* d_el = static_cast<int*>(res_get(16, elems.size() * sizeof(int)));
    long* d_do = static_cast<long*>(res_get(17, dstoff.size() * sizeof(long)));
    double* d_al = static_cast<double*>(res_get(18, alpha.size() * sizeof(double)));
    check_gpu(cudaMemcpy(d_ro, rowoff.data(), rowoff.size() * sizeof(long), cudaMemcpyHostToDevice), "scatter ro h2d");
    check_gpu(cudaMemcpy(d_el, elems.data(), elems.size() * sizeof(int), cudaMemcpyHostToDevice), "scatter el h2d");
    check_gpu(cudaMemcpy(d_do, dstoff.data(), dstoff.size() * sizeof(long), cudaMemcpyHostToDevice), "scatter do h2d");
    check_gpu(cudaMemcpy(d_al, alpha.data(), alpha.size() * sizeof(double), cudaMemcpyHostToDevice), "scatter al h2d");
    const long work = total * nkeys;
    const int blocks = static_cast<int>(std::min<long>((work + 255) / 256, 65535));
    int* d_tc = nullptr;
    if (tcols) {
        d_tc = static_cast<int*>(res_get(14, tcols->size() * sizeof(int)));
        check_gpu(cudaMemcpy(d_tc, tcols->data(), tcols->size() * sizeof(int), cudaMemcpyHostToDevice),
                  "scatter tc h2d");
    }
    stack_scatter_kernel<<<blocks, 256>>>(d_ro, d_el, d_do, d_al, n, t, ld_t, nkeys, total, out, col_stride, d_tc);
    check_gpu(cudaGetLastError(), "stack scatter");
}

// ---- GpuDenseBatch (contract in kernels.hpp) ----
GpuDenseBatch::~GpuDenseBatch() {
    if (dev_)
        gpu_free(dev_);
}

int GpuDenseBatch::host(const double* p, std::size_t n) {
    const auto it = host_id_.find(p);
    if (it != host_id_.end() && ops_[static_cast<std::size_t>(it->second)].n == n)
        return it->second;
    ops_.push_back({p, n, -1});
    const int id = static_cast<int>(ops_.size()) - 1;
    host_id_[p] = id;
    return id;
}
int GpuDenseBatch::out(std::size_t n) {
    ops_.push_back({nullptr, n, -1});
    return static_cast<int>(ops_.size()) - 1;
}
void GpuDenseBatch::gemm(int A,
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
                         double alpha) {
    tasks_.push_back({A, B, C, tA, tB, lda, ldb, ldc, m, n, k, c_off, alpha});
    flops_ += 2.0 * m * n * k;
}
namespace {
// One piece of a staged copy: n doubles between a caller's buffer and the pinned staging.
struct StagePiece {
    double* host;
    // The offset in the staging chunk.
    std::size_t at;
    std::size_t n;
};
// The pieces of the spans {offset in the layout, length, host pointer} that fall in the layout range
// [c0, c1), cut to at most kSlice doubles each so that a large span copies on many threads.
std::vector<StagePiece> stage_pieces(const std::vector<std::tuple<std::size_t, std::size_t, double*>>& spans,
                                     std::size_t c0,
                                     std::size_t c1) {
    constexpr std::size_t kSlice = std::size_t{1} << 18;
    std::vector<StagePiece> v;
    for (const auto& [off, n, host] : spans) {
        const std::size_t lo = std::max(off, c0), hi = std::min(off + n, c1);
        for (std::size_t a = lo; a < hi; a += kSlice)
            v.push_back({host ? host + (a - off) : nullptr, a - c0, std::min(kSlice, hi - a)});
    }
    return v;
}
} // namespace

void GpuDenseBatch::run() {
    if (!gpu_available())
        throw std::runtime_error("GpuDenseBatch: no CUDA device available");
    total_ = 0;
    for (Op& o : ops_) {
        o.off = static_cast<long>(total_);
        total_ += o.n;
    }
    if (dev_)
        check_gpu(gpu_free(dev_), "free dense batch");
    dev_ = nullptr;
    check_gpu(gpu_malloc(&dev_, (total_ ? total_ : 1) * sizeof(double), MemTag::Dense), "alloc dense batch");
    if (total_) {
        // The staging grows to the largest host operand at most; the image goes through it in
        // chunks of its size.
        std::size_t largest = 0;
        for (const Op& o : ops_)
            if (o.host)
                largest = std::max(largest, o.n);
        detail::hr_ensure(largest);
        if (!detail::g_hr_pin)
            for (const Op& o : ops_) {
                if (!o.n)
                    continue;
                if (o.host)
                    gpu_region_upload(dev_ + o.off, o.host, o.n);
                else
                    check_gpu(cudaMemset(dev_ + o.off, 0, o.n * sizeof(double)), "zero dense out");
            }
        else {
            // The whole layout in one staged image: the host operands copied in, the outputs zero.
            std::vector<std::tuple<std::size_t, std::size_t, double*>> spans;
            for (const Op& o : ops_)
                if (o.n)
                    spans.emplace_back(static_cast<std::size_t>(o.off), o.n, const_cast<double*>(o.host));
            for (std::size_t c0 = 0; c0 < total_; c0 += detail::g_hr_cap) {
                const std::size_t c1 = std::min(total_, c0 + detail::g_hr_cap);
                const std::vector<StagePiece> pc = stage_pieces(spans, c0, c1);
#pragma omp parallel for schedule(dynamic, 16)
                for (long i = 0; i < static_cast<long>(pc.size()); ++i) {
                    const StagePiece& q = pc[static_cast<std::size_t>(i)];
                    if (q.host)
                        std::memcpy(detail::g_hr_pin + q.at, q.host, q.n * sizeof(double));
                    else
                        std::memset(detail::g_hr_pin + q.at, 0, q.n * sizeof(double));
                }
                check_gpu(cudaMemcpy(dev_ + c0, detail::g_hr_pin, (c1 - c0) * sizeof(double), cudaMemcpyHostToDevice),
                          "dense batch upload");
            }
        }
    }
    // Row-major C = op(A)·op(B) is column-major Cᵀ = op(B)ᵀ·op(A)ᵀ. The memory of a row-major
    // block is its column-major transpose, so op(B)ᵀ is the stored B itself when B enters plain
    // (op N) and its transpose when B enters transposed (op T) — same for A — with the operand
    // order swapped and each leading dimension the stored row length (the executor's mapping).
    const double one = 1.0;
    for (const Task& t : tasks_) {
        check_blas(cublasDgemm(blas_handle(),
                               t.tB ? CUBLAS_OP_T : CUBLAS_OP_N,
                               t.tA ? CUBLAS_OP_T : CUBLAS_OP_N,
                               t.n,
                               t.m,
                               t.k,
                               &t.alpha,
                               dev_ + ops_[t.B].off,
                               t.ldb,
                               dev_ + ops_[t.A].off,
                               t.lda,
                               &one,
                               dev_ + ops_[t.C].off + t.c_off,
                               t.ldc),
                   "dense batch gemm");
    }
    check_gpu(cudaStreamSynchronize(0), "dense batch sync");
}
void GpuDenseBatch::download(int id, double* dst, std::size_t n) const {
    if (!n)
        return;
    gpu_region_download(dst, dev_ + ops_[static_cast<std::size_t>(id)].off, n);
}
void GpuDenseBatch::download(const std::vector<std::pair<int, double*>>& dst) const {
    if (dst.empty() || !total_)
        return;
    // The staging grows to the largest requested output at most.
    std::size_t largest = 0;
    for (const auto& [id, p] : dst)
        largest = std::max(largest, ops_[static_cast<std::size_t>(id)].n);
    detail::hr_ensure(largest);
    if (!detail::g_hr_pin) {
        for (const auto& [id, p] : dst)
            download(id, p, ops_[static_cast<std::size_t>(id)].n);
        return;
    }
    std::vector<std::tuple<std::size_t, std::size_t, double*>> spans;
    for (const auto& [id, p] : dst) {
        const Op& o = ops_[static_cast<std::size_t>(id)];
        if (o.n)
            spans.emplace_back(static_cast<std::size_t>(o.off), o.n, p);
    }
    std::sort(spans.begin(), spans.end());
    // Chunks from the first requested element not yet down, in layout order (a chunk may carry
    // operands between the requested outputs; they are not copied out).
    std::size_t c0 = 0;
    for (const auto& sp : spans) {
        const std::size_t off = std::get<0>(sp), end = off + std::get<1>(sp);
        if (end <= c0)
            continue;
        c0 = std::max(c0, off);
        while (c0 < end) {
            const std::size_t c1 = std::min(total_, c0 + detail::g_hr_cap);
            check_gpu(cudaMemcpy(detail::g_hr_pin, dev_ + c0, (c1 - c0) * sizeof(double), cudaMemcpyDeviceToHost),
                      "dense batch download");
            const std::vector<StagePiece> pc = stage_pieces(spans, c0, c1);
#pragma omp parallel for schedule(dynamic, 16)
            for (long i = 0; i < static_cast<long>(pc.size()); ++i)
                std::memcpy(pc[static_cast<std::size_t>(i)].host,
                            detail::g_hr_pin + pc[static_cast<std::size_t>(i)].at,
                            pc[static_cast<std::size_t>(i)].n * sizeof(double));
            c0 = c1;
        }
    }
}

// Contract in kernels.hpp: the events are pooled and reused once their span is read.
namespace {
struct Span {
    cudaEvent_t t0 = nullptr, t1 = nullptr;
};
std::vector<Span> g_spans;
std::size_t g_spans_used = 0;
} // namespace

int gpu_span_open() {
    if (g_spans_used == g_spans.size()) {
        Span sp;
        check_gpu(cudaEventCreate(&sp.t0), "span event");
        check_gpu(cudaEventCreate(&sp.t1), "span event");
        g_spans.push_back(sp);
    }
    const int id = static_cast<int>(g_spans_used++);
    check_gpu(cudaEventRecord(g_spans[static_cast<std::size_t>(id)].t0, 0), "span open");
    return id;
}

void gpu_span_close(int span) {
    check_gpu(cudaEventRecord(g_spans[static_cast<std::size_t>(span)].t1, 0), "span close");
}

double gpu_span_seconds() {
    double s = 0.0;
    for (std::size_t i = 0; i < g_spans_used; ++i) {
        check_gpu(cudaEventSynchronize(g_spans[i].t1), "span wait");
        float ms = 0.0f;
        check_gpu(cudaEventElapsedTime(&ms, g_spans[i].t0, g_spans[i].t1), "span time");
        s += ms * 1e-3;
    }
    g_spans_used = 0;
    return s;
}

// Contract in kernels.hpp: one accumulating column-major DGEMM (beta = 1 — the slab region is
// pre-zeroed and every run adds into it in a fixed order; cuBLAS DGEMM is run-to-run
// deterministic for fixed shapes).
void gpu_stack_gemm(int elems,
                    int nkeys,
                    int nc,
                    double alpha,
                    const double* stack,
                    long ld_stack,
                    const double* v,
                    double* out,
                    long ld_out,
                    double beta,
                    int ld_v) {
    check_blas(cublasDgemm(blas_handle(),
                           CUBLAS_OP_N,
                           CUBLAS_OP_N,
                           elems,
                           nkeys,
                           nc,
                           &alpha,
                           stack,
                           static_cast<int>(ld_stack),
                           v,
                           ld_v > 0 ? ld_v : nc,
                           &beta,
                           out,
                           static_cast<int>(ld_out)),
               "stack gemm");
}

} // namespace compop
