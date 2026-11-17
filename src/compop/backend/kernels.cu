#include "compop/backend/kernels.hpp"

#include "compop/backend/cuda_runtime.hpp"
#include "compop/backend/transfer.hpp"

#include "compop/backend/cuda_util.cuh"
#include "compop/backend/gpu_internal.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <unordered_map>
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
        check_cuda(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice), "H2D block-dot descriptors");
        return d;
    };
    const double** d_ops = static_cast<const double**>(up(13, ops.data(), nd * sizeof(const double*)));
    const long* d_spec = static_cast<const long*>(up(14, spec.data(), nd * 3 * sizeof(long)));
    const double* d_w = static_cast<const double*>(up(15, weight.data(), nd * sizeof(double)));
    const char* d_tr = static_cast<const char*>(up(16, trans.data(), nd * sizeof(char)));
    const int* d_beg = static_cast<const int*>(up(17, beg.data(), beg.size() * sizeof(int)));
    double* d_out = static_cast<double*>(res_get(18, static_cast<std::size_t>(nslot) * sizeof(double)));
    block_dots_kernel<<<nslot, 256>>>(d_region, d_ops, d_spec, d_w, d_tr, d_beg, d_out);
    check_cuda(cudaGetLastError(), "block-dot kernel launch");
    check_cuda(cudaMemcpy(out.data(), d_out, static_cast<std::size_t>(nslot) * sizeof(double), cudaMemcpyDeviceToHost),
               "D2H block dots");
}

// Contract in kernels.hpp (grow-only, no zeroing — every byte is written before it is read).

void gpu_stack_scratch_release() {
    if (g_stack_scratch)
        check_cuda(cudaFree(g_stack_scratch), "free stack scratch");
    g_stack_scratch = nullptr;
    g_stack_cap = 0;
}
double* gpu_stack_scratch(std::size_t n) {
    if (n > g_stack_cap) {
        if (g_stack_scratch)
            check_cuda(cudaFree(g_stack_scratch), "free stack scratch");
        g_stack_scratch = nullptr;
        g_stack_cap = 0;
        check_cuda(cudaMalloc(&g_stack_scratch, (n ? n : 1) * sizeof(double)), "alloc stack scratch");
        g_stack_cap = n;
    }
    return g_stack_scratch;
}

namespace {
// Output segment o: out[o][e] += T[toff[o] + e] for e < len[o] (one writer per element).
__global__ void stack_add_kernel(double* const* out, const long* toff, const int* len, const double* T, int n) {
    for (int o = blockIdx.y; o < n; o += gridDim.y) {
        double* d = out[o];
        const double* t = T + toff[o];
        const int L = len[o];
        for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < L; e += gridDim.x * blockDim.x)
            d[e] += t[e];
    }
}

// The result columns of a pass onto their output blocks: one launch for all of them.
void stack_add(const std::vector<double*>& out,
               const std::vector<long>& toff,
               const std::vector<int>& len,
               const double* T) {
    if (out.empty())
        return;
    const std::size_t n = out.size();
    double** d_out = static_cast<double**>(res_get(15, n * sizeof(double*)));
    long* d_toff = static_cast<long*>(res_get(16, n * sizeof(long)));
    int* d_len = static_cast<int*>(res_get(17, n * sizeof(int)));
    check_cuda(cudaMemcpy(d_out, out.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "stack add out h2d");
    check_cuda(cudaMemcpy(d_toff, toff.data(), n * sizeof(long), cudaMemcpyHostToDevice), "stack add off h2d");
    check_cuda(cudaMemcpy(d_len, len.data(), n * sizeof(int), cudaMemcpyHostToDevice), "stack add len h2d");
    const int lmax = *std::max_element(len.begin(), len.end());
    const dim3 grid(static_cast<unsigned>(std::min((lmax + 255) / 256, 64)),
                    static_cast<unsigned>(std::min<std::size_t>(n, 65535)));
    stack_add_kernel<<<grid, 256>>>(d_out, d_toff, d_len, T, static_cast<int>(n));
    check_cuda(cudaGetLastError(), "stack add");
}

// The source segment of op(src) in a stack column: its memory is rows × cols, or cols × rows when
// it enters transposed (the gather transposes it then).
std::array<long, 4> stack_seg(const GpuStackForm& f, int c, long dst) {
    const bool t = f.tr[static_cast<std::size_t>(c)] != 0;
    return {dst, t ? f.cols : f.rows, t ? f.rows : f.cols, t ? 1 : 0};
}
} // namespace

// Contract in kernels.hpp. Column-major view of one form: the stack is L × ns (one gathered
// source per column), the weights an ns × ng block (row-major W is its column-major transpose),
// the result L × ng — one output block per column. Consecutive forms that fit the budget together
// run as one pass (one gather, one weight upload, one GEMM per form, one add); a form larger than
// the budget alone runs in pieces of sources and outputs.
void gpu_stack_form(const std::vector<GpuStackForm>& forms, std::size_t budget_doubles) {
    if (forms.empty() || !cuda_available())
        return;
    const std::size_t budget = std::max<std::size_t>(budget_doubles, 1);
    auto need = [](const GpuStackForm& f) {
        const std::size_t L = static_cast<std::size_t>(f.rows) * f.cols;
        return L * (f.src.size() + f.out.size()) + f.src.size() * f.out.size();
    };
    auto empty = [](const GpuStackForm& f) { return f.rows == 0 || f.cols == 0 || f.src.empty() || f.out.empty(); };
    std::vector<const double*> sp;
    std::vector<std::array<long, 4>> segs;
    std::vector<double> wh;
    std::vector<double*> ao;
    std::vector<long> at;
    std::vector<int> al;
    std::size_t i = 0;
    while (i < forms.size()) {
        if (empty(forms[i])) {
            ++i;
            continue;
        }
        if (need(forms[i]) > budget) {
            // one form in pieces: sc sources × gc outputs
            const GpuStackForm& f = forms[i++];
            const long L = static_cast<long>(f.rows) * f.cols;
            const int ns = static_cast<int>(f.src.size()), ng = static_cast<int>(f.out.size());
            const std::size_t half = std::max<std::size_t>(budget / 2, 1);
            const int sc = static_cast<int>(std::clamp<std::size_t>(half / static_cast<std::size_t>(L), 1, ns));
            const int gc = static_cast<int>(std::clamp<std::size_t>(half / static_cast<std::size_t>(L), 1, ng));
            double* stack =
                gpu_stack_scratch(static_cast<std::size_t>(L) * (sc + gc) + static_cast<std::size_t>(sc) * gc);
            double* T = stack + static_cast<std::size_t>(L) * sc;
            double* w = T + static_cast<std::size_t>(L) * gc;
            for (int g0 = 0; g0 < ng; g0 += gc) {
                const int g1 = std::min(ng, g0 + gc);
                for (int s0 = 0; s0 < ns; s0 += sc) {
                    const int s1 = std::min(ns, s0 + sc);
                    sp.assign(f.src.begin() + s0, f.src.begin() + s1);
                    segs.clear();
                    for (int c = s0; c < s1; ++c)
                        segs.push_back(stack_seg(f, c, static_cast<long>(c - s0) * L));
                    gpu_stack_gather(sp, stack, segs);
                    wh.resize(static_cast<std::size_t>(s1 - s0) * (g1 - g0));
                    for (int g = g0; g < g1; ++g)
                        for (int c = s0; c < s1; ++c)
                            wh[static_cast<std::size_t>(g - g0) * (s1 - s0) + (c - s0)] =
                                f.W[static_cast<std::size_t>(g) * ns + c];
                    check_cuda(cudaMemcpy(w, wh.data(), wh.size() * sizeof(double), cudaMemcpyHostToDevice),
                               "stack form weights h2d");
                    gpu_stack_gemm(static_cast<int>(L), g1 - g0, s1 - s0, 1.0, stack, L, w, T, L, s0 == 0 ? 0.0 : 1.0);
                }
                ao.assign(f.out.begin() + g0, f.out.begin() + g1);
                at.resize(ao.size());
                al.assign(ao.size(), static_cast<int>(L));
                for (int g = g0; g < g1; ++g)
                    at[static_cast<std::size_t>(g - g0)] = static_cast<long>(g - g0) * L;
                stack_add(ao, at, al, T);
            }
            continue;
        }
        // a pass: the forms [i, j) side by side — stack region, result region, weight region
        std::size_t j = i, nst = 0, nt = 0, nw = 0;
        while (j < forms.size()) {
            const GpuStackForm& f = forms[j];
            if (empty(f)) {
                ++j;
                continue;
            }
            if (j > i && nst + nt + nw + need(f) > budget)
                break;
            const std::size_t L = static_cast<std::size_t>(f.rows) * f.cols;
            nst += L * f.src.size();
            nt += L * f.out.size();
            nw += f.src.size() * f.out.size();
            ++j;
        }
        double* stack = gpu_stack_scratch(nst + nt + nw);
        double* T = stack + nst;
        double* w = T + nt;
        sp.clear();
        segs.clear();
        wh.clear();
        ao.clear();
        at.clear();
        al.clear();
        std::size_t so = 0, to = 0;
        for (std::size_t k = i; k < j; ++k) {
            const GpuStackForm& f = forms[k];
            if (empty(f))
                continue;
            const long L = static_cast<long>(f.rows) * f.cols;
            for (int c = 0; c < static_cast<int>(f.src.size()); ++c) {
                sp.push_back(f.src[static_cast<std::size_t>(c)]);
                segs.push_back(stack_seg(f, c, static_cast<long>(so) + c * L));
            }
            wh.insert(wh.end(), f.W, f.W + f.src.size() * f.out.size());
            for (std::size_t g = 0; g < f.out.size(); ++g) {
                ao.push_back(f.out[g]);
                at.push_back(static_cast<long>(to) + static_cast<long>(g) * L);
                al.push_back(static_cast<int>(L));
            }
            so += static_cast<std::size_t>(L) * f.src.size();
            to += static_cast<std::size_t>(L) * f.out.size();
        }
        gpu_stack_gather(sp, stack, segs);
        check_cuda(cudaMemcpy(w, wh.data(), wh.size() * sizeof(double), cudaMemcpyHostToDevice),
                   "stack form weights h2d");
        so = to = 0;
        std::size_t wo = 0;
        for (std::size_t k = i; k < j; ++k) {
            const GpuStackForm& f = forms[k];
            if (empty(f))
                continue;
            const long L = static_cast<long>(f.rows) * f.cols;
            const int ns = static_cast<int>(f.src.size()), ng = static_cast<int>(f.out.size());
            gpu_stack_gemm(static_cast<int>(L), ng, ns, 1.0, stack + so, L, w + wo, T + to, L, 0.0);
            so += static_cast<std::size_t>(L) * ns;
            to += static_cast<std::size_t>(L) * ng;
            wo += f.src.size() * f.out.size();
        }
        stack_add(ao, at, al, T);
        i = j;
    }
}

// Contract in kernels.hpp: the batched gather (see stack_gather_kernel).
void gpu_stack_gather(const std::vector<const double*>& src,
                      double* dst,
                      const std::vector<std::array<long, 4>>& segs) {
    if (segs.empty() || !cuda_available())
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
    check_cuda(cudaMemcpy(d_src, src.data(), src.size() * sizeof(double*), cudaMemcpyHostToDevice), "gather src h2d");
    check_cuda(cudaMemcpy(d_off, doff.data(), doff.size() * sizeof(long), cudaMemcpyHostToDevice), "gather off h2d");
    check_cuda(cudaMemcpy(d_geo, geo.data(), geo.size() * sizeof(int), cudaMemcpyHostToDevice), "gather geo h2d");
    check_cuda(cudaMemcpy(d_t0, t0.data(), t0.size() * sizeof(int), cudaMemcpyHostToDevice), "gather t0 h2d");
    const int blocks = static_cast<int>(std::min<long>(ntile, 65535));
    stack_gather_kernel<<<blocks, dim3(32, 8)>>>(d_src, dst, d_off, d_geo, d_geo + n, d_geo + 2 * n, n, d_t0, ntile);
    check_cuda(cudaGetLastError(), "stack gather");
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
                                     long col_stride) {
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
            continue; // padding between blocks never happens, guard anyway
        out[dstoff[lo] + static_cast<long>(k) * col_stride + i] += alpha[lo] * t[r + static_cast<long>(k) * ld_t];
    }
}
void gpu_stack_scatter(const std::vector<long>& rowoff,
                       const std::vector<int>& elems,
                       const std::vector<long>& dstoff,
                       const std::vector<double>& alpha,
                       const double* t,
                       long ld_t,
                       int nkeys,
                       double* out,
                       long col_stride) {
    const int n = static_cast<int>(rowoff.size());
    if (n == 0 || nkeys == 0 || !cuda_available())
        return;
    const long total = rowoff.back() + elems.back();
    if (total == 0)
        return;
    long* d_ro = static_cast<long*>(res_get(15, rowoff.size() * sizeof(long)));
    int* d_el = static_cast<int*>(res_get(16, elems.size() * sizeof(int)));
    long* d_do = static_cast<long*>(res_get(17, dstoff.size() * sizeof(long)));
    double* d_al = static_cast<double*>(res_get(18, alpha.size() * sizeof(double)));
    check_cuda(cudaMemcpy(d_ro, rowoff.data(), rowoff.size() * sizeof(long), cudaMemcpyHostToDevice), "scatter ro h2d");
    check_cuda(cudaMemcpy(d_el, elems.data(), elems.size() * sizeof(int), cudaMemcpyHostToDevice), "scatter el h2d");
    check_cuda(cudaMemcpy(d_do, dstoff.data(), dstoff.size() * sizeof(long), cudaMemcpyHostToDevice), "scatter do h2d");
    check_cuda(cudaMemcpy(d_al, alpha.data(), alpha.size() * sizeof(double), cudaMemcpyHostToDevice), "scatter al h2d");
    const long work = total * nkeys;
    const int blocks = static_cast<int>(std::min<long>((work + 255) / 256, 65535));
    stack_scatter_kernel<<<blocks, 256>>>(d_ro, d_el, d_do, d_al, n, t, ld_t, nkeys, total, out, col_stride);
    check_cuda(cudaGetLastError(), "stack scatter");
}

// ---- GpuDenseBatch (contract in kernels.hpp) ----
GpuDenseBatch::~GpuDenseBatch() {
    if (dev_)
        cudaFree(dev_);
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
void GpuDenseBatch::run() {
    if (!cuda_available())
        throw std::runtime_error("GpuDenseBatch: no CUDA device available");
    total_ = 0;
    for (Op& o : ops_) {
        o.off = static_cast<long>(total_);
        total_ += o.n;
    }
    if (dev_)
        check_cuda(cudaFree(dev_), "free dense batch");
    dev_ = nullptr;
    check_cuda(cudaMalloc(&dev_, (total_ ? total_ : 1) * sizeof(double)), "alloc dense batch");
    for (const Op& o : ops_) {
        if (!o.n)
            continue;
        if (o.host)
            gpu_region_upload(dev_ + o.off, o.host, o.n);
        else
            check_cuda(cudaMemset(dev_ + o.off, 0, o.n * sizeof(double)), "zero dense out");
    }
    // Row-major C = op(A)·op(B) is column-major Cᵀ = op(B)ᵀ·op(A)ᵀ. The memory of a row-major
    // block IS its column-major transpose, so op(B)ᵀ is the stored B itself when B enters plain
    // (op N) and its transpose when B enters transposed (op T) — same for A — with the operand
    // order swapped and each leading dimension the stored row length (the executor's mapping).
    const double one = 1.0;
    for (const Task& t : tasks_) {
        check_cublas(cublasDgemm(cublas_handle(),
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
    check_cuda(cudaStreamSynchronize(0), "dense batch sync");
}
void GpuDenseBatch::download(int id, double* dst, std::size_t n) const {
    if (!n)
        return;
    gpu_region_download(dst, dev_ + ops_[static_cast<std::size_t>(id)].off, n);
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
                    double beta) {
    check_cublas(cublasDgemm(cublas_handle(),
                             CUBLAS_OP_N,
                             CUBLAS_OP_N,
                             elems,
                             nkeys,
                             nc,
                             &alpha,
                             stack,
                             static_cast<int>(ld_stack),
                             v,
                             nc,
                             &beta,
                             out,
                             static_cast<int>(ld_out)),
                 "stack gemm");
}

} // namespace compop
