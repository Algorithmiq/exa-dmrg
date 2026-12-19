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

#include "compop/algebra/resident_exec.hpp"

#include "compop/backend/gpu/internal.cuh"
#include "compop/backend/gpu/util.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/cprof.hpp"

#include "compop/backend/gpu/port.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <omp.h>

namespace compop {

using namespace detail;

namespace {
// Download the result blocks from the device pool into their host vectors. The blocks are
// contiguous in offs order, so the download runs in chunks through the pinned bounce: one D2H per
// chunk and a parallel split into the block vectors. A block larger than the bounce copies
// directly; without a pinned bounce every block does.
// skip (optional): blocks flagged there stay on the device (empty host vector) — and they break
// the bounce spans, so their bytes never cross PCIe (the routed grow S/H are the large blocks).
void download_blocks(std::vector<std::vector<double>>& out,
                     const std::vector<int>& sizes,
                     const double* d_src,
                     const std::vector<std::size_t>& offs,
                     const std::vector<char>* skip = nullptr) {
    const long n = static_cast<long>(sizes.size());
    out.assign(sizes.size(), {});
    const auto skipped = [&](long j) { return skip && (*skip)[static_cast<std::size_t>(j)] != 0; };
    std::size_t total = 0;
    for (long j = 0; j < n; ++j)
        if (!skipped(j))
            total += static_cast<std::size_t>(sizes[j]);
    if (!total)
        return;
    hr_ensure(total);
    if (!g_hr_pin) { // pageable fallback: per-block copies, parallel (errors collected — no
                     // throw across an omp for), checked after.
        cudaError_t err = cudaSuccess;
#pragma omp parallel for schedule(dynamic, 64) if (n > 128)
        for (long j = 0; j < n; ++j) {
            if (!sizes[j] || skipped(j))
                continue;
            out[j].resize(sizes[j]);
            const cudaError_t e = cudaMemcpy(out[j].data(),
                                             d_src + offs[j],
                                             static_cast<std::size_t>(sizes[j]) * sizeof(double),
                                             cudaMemcpyDeviceToHost);
            if (e != cudaSuccess)
#pragma omp critical
                err = e;
        }
        check_gpu(err, "D2H block (download_blocks)");
        return;
    }
    long j = 0;
    while (j < n) {
        if (!sizes[j] || skipped(j)) {
            ++j;
            continue;
        }
        if (static_cast<std::size_t>(sizes[j]) > g_hr_cap) { // oversized single block: direct
            out[j].resize(sizes[j]);
            check_gpu(cudaMemcpy(out[j].data(),
                                 d_src + offs[j],
                                 static_cast<std::size_t>(sizes[j]) * sizeof(double),
                                 cudaMemcpyDeviceToHost),
                      "D2H block (oversized)");
            ++j;
            continue;
        }
        const long j0 = j;
        const std::size_t base = offs[j0];
        std::size_t end = base;
        while (j < n && !skipped(j) && offs[j] + static_cast<std::size_t>(sizes[j]) - base <= g_hr_cap) {
            end = offs[j] + static_cast<std::size_t>(sizes[j]);
            ++j;
        }
        check_gpu(cudaMemcpy(g_hr_pin, d_src + base, (end - base) * sizeof(double), cudaMemcpyDeviceToHost),
                  "D2H block chunk");
#pragma omp parallel for schedule(dynamic, 64) if (j - j0 > 128)
        for (long k = j0; k < j; ++k) {
            if (!sizes[k])
                continue;
            const double* s = g_hr_pin + (offs[k] - base);
            out[k].assign(s, s + sizes[k]);
        }
    }
}
} // namespace

// Strided keep (resident wastack outputs), grouped per destination: entries sharing dst_off
// (partial pieces of one wastack pair; a repeated A/B-stash block) accumulate sequentially per
// element in their keep-list order — deterministic, one destination read-modify-write per group
// (a per-entry atomicAdd would make the add order scheduler-dependent). Groups sharing a dst
// share the meta by construction (same pair ⇒ same geometry); distinct groups cover element-disjoint
// strided regions (row/column-chunk splits never overlap). height==1 == the contiguous
// whole-block accumulate. gmeta layout (segments of one array, ng each):
// [dst_off | height | src_pitch | dst_pitch]; per group the entry range [g_elo, g_ehi).
// Strided accumulate of the batch outputs into a caller-owned device region: for each destination
// group, out[r·DP + c] += Σ_j src_j[r·SP + c] over the group's entries. Work unit = one row segment
// of kKeepSeg columns, located through the per-group chunk prefix — so the grid follows the work
// (group heights and widths differ by orders of magnitude), threads of a block walk consecutive
// columns (coalesced), and the row/column split costs one integer division per block instead of a
// 64-bit division and modulo per element (which the device emulates in software).
constexpr int kKeepSeg = 1024;
__global__ void keep_strided_gather_kernel(const double* const* src,
                                           double* dst,
                                           const long* gmeta,
                                           const int* g_w,
                                           const int* g_elo,
                                           const int* g_ehi,
                                           const int* g_cpre,
                                           int ng,
                                           long nchunk) {
    for (long ch = blockIdx.x; ch < nchunk; ch += gridDim.x) {
        int blo = 0, bhi = ng - 1;
        while (blo < bhi) {
            const int mid = (blo + bhi + 1) / 2;
            if (g_cpre[mid] <= ch)
                blo = mid;
            else
                bhi = mid - 1;
        }
        const int g = blo;
        const int W = g_w[g], lo = g_elo[g], hi = g_ehi[g];
        const long SP = gmeta[2 * ng + g], DP = gmeta[3 * ng + g];
        const int nseg = (W + kKeepSeg - 1) / kKeepSeg;
        const long lc = ch - g_cpre[g];
        const long r = lc / nseg;
        const int c0 = static_cast<int>(lc % nseg) * kKeepSeg;
        const int c1 = c0 + kKeepSeg < W ? c0 + kKeepSeg : W;
        double* d = dst + gmeta[g] + r * DP;
        for (int c = c0 + threadIdx.x; c < c1; c += blockDim.x) {
            double acc = d[c];
            for (int j = lo; j < hi; ++j)
                acc += src[j][r * SP + c];
            d[c] = acc;
        }
    }
}

namespace {
// Weighted reduction, grouped per output block: out[g_dst[g]] gathers all its entries' w·src
// (element-wise, or transposed for the complementary P = Σ w·A^T forming) sequentially in their
// list order — deterministic, one output read-modify-write per element (a per-entry atomicAdd
// would make the add order, and with it the grow/forming result, scheduler-dependent). s_ptr[j]
// is the source block's device pointer (op pool — possibly a per-bond ctx block — or a GEMM
// result in res); per-term coefficients live in w so the GEMMs stay alpha=1.
// All entries of a group share the output dims: len = the block's elements; tr[j] ⇒ the source
// holds the transpose (cols×rows) of the rows×cols output.
// Both reduction kernels below map blocks to work, not to output groups: the groups' lengths
// differ by orders of magnitude (a sector-pair block of a large bond against a tiny edge block),
// so a fixed grid per group leaves the device idle on the long ones. Each block claims one fixed
// -size chunk of the total work and binary-searches a prefix table for the group it belongs to —
// every thread in a block then works on the same group, keeping the accesses coalesced.

// Transposed single-source gather, shared-memory tiled: out[r·C + c] += w · src[c·R + r].
// The generic kernel reads a transposed source with a per-thread stride of R doubles, so
// consecutive threads touch different cache lines — one 128-byte line fetched per 8 useful bytes.
// Staging 32×32 tiles makes both the read and the write coalesced (+1 padding avoids bank
// conflicts). Work unit = one tile; g_tile0 is the per-group tile prefix.
__global__ void red_transpose_tiled_kernel(const double* const* s_ptr,
                                           double* out,
                                           const long* g_dst,
                                           const int* g_R,
                                           const int* g_C,
                                           const double* g_w,
                                           const int* g_tile0,
                                           int ng,
                                           long ntile_total) {
    __shared__ double tile[32][33];
    for (long t = blockIdx.x; t < ntile_total; t += gridDim.x) {
        int lo = 0, hi = ng - 1; // last group with g_tile0[g] <= t
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (g_tile0[mid] <= t)
                lo = mid;
            else
                hi = mid - 1;
        }
        const int g = lo;
        const int R = g_R[g], C = g_C[g];
        const int tiles_c = (C + 31) / 32;
        const long lt = t - g_tile0[g];
        const int tr_ = static_cast<int>(lt / tiles_c), tc = static_cast<int>(lt % tiles_c);
        const double* src = s_ptr[g];
        const double w = g_w[g];
        double* dst = out + g_dst[g];
        for (int i = threadIdx.y; i < 32; i += blockDim.y) { // read coalesced along r
            const int c = tc * 32 + i, r = tr_ * 32 + threadIdx.x;
            tile[i][threadIdx.x] = (c < C && r < R) ? src[static_cast<long>(c) * R + r] : 0.0;
        }
        __syncthreads();
        for (int i = threadIdx.y; i < 32; i += blockDim.y) { // write coalesced along c
            const int r = tr_ * 32 + i, c = tc * 32 + threadIdx.x;
            if (r < R && c < C)
                dst[static_cast<long>(r) * C + c] += w * tile[threadIdx.x][i];
        }
        __syncthreads();
    }
}

// Generic weighted gather: out[e] += Σ_j w[j]·(src_j | src_jᵀ)[e] over a group's entries.
// Work unit = kRedChunk consecutive output elements of one group (g_cpre = per-group chunk
// prefix), so a long group gets many blocks instead of one.
constexpr int kRedChunk = 1024;
__global__ void resident_red_gather_kernel(const double* const* s_ptr,
                                           double* out,
                                           const long* g_dst,
                                           const int* g_len,
                                           const int* g_elo,
                                           const int* g_ehi,
                                           const int* g_cpre,
                                           const double* w,
                                           const int* tr,
                                           const int* rows,
                                           const int* cols,
                                           int ng,
                                           long nchunk) {
    for (long ch = blockIdx.x; ch < nchunk; ch += gridDim.x) {
        int blo = 0, bhi = ng - 1;
        while (blo < bhi) {
            const int mid = (blo + bhi + 1) / 2;
            if (g_cpre[mid] <= ch)
                blo = mid;
            else
                bhi = mid - 1;
        }
        const int g = blo;
        const int len = g_len[g], lo = g_elo[g], hi = g_ehi[g];
        if (hi <= lo)
            continue; // group consumed by the tiled kernel
        const long e0 = (ch - g_cpre[g]) * kRedChunk;
        const int e1 = static_cast<int>(e0 + kRedChunk < len ? e0 + kRedChunk : len);
        double* d = out + g_dst[g];
        for (int e = static_cast<int>(e0) + threadIdx.x; e < e1; e += blockDim.x) {
            double acc = d[e];
            for (int j = lo; j < hi; ++j) {
                const double* s = s_ptr[j];
                if (!tr[j])
                    acc += w[j] * s[e];
                else
                    acc += w[j] * s[(e % cols[j]) * rows[j] + e / cols[j]];
            }
            d[e] = acc;
        }
    }
}
} // namespace

namespace {
// Row slices into a buffer (gpu_pack_slices): slice s adds w · rows [r0, r1) of op(block) at d, the memory at p
// holding op(block) itself (rows × cols, row-major) or its transpose (cols × rows). A prefix table maps a work unit
// to its slice: kRedChunk elements of a plain slice, one 32 × 32 tile of a transposed one.
struct DevSlice {
    const double* p;
    double* d;
    double w;
    long rows, cols;
    int r0, r1;
};

__device__ int slice_of(const long* pre, int n, long u) {
    int lo = 0, hi = n - 1; // the last slice with pre[s] <= u
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (pre[mid] <= u)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

__global__ void pack_plain_kernel(const DevSlice* sl, const long* pre, int n, long nunit) {
    for (long u = blockIdx.x; u < nunit; u += gridDim.x) {
        const int s = slice_of(pre, n, u);
        const DevSlice x = sl[s];
        const long len = static_cast<long>(x.r1 - x.r0) * x.cols;
        const long e0 = (u - pre[s]) * kRedChunk;
        const long e1 = e0 + kRedChunk < len ? e0 + kRedChunk : len;
        const double* src = x.p + static_cast<long>(x.r0) * x.cols;
        for (long e = e0 + threadIdx.x; e < e1; e += blockDim.x)
            x.d[e] += x.w * src[e];
    }
}

__global__ void pack_transposed_kernel(const DevSlice* sl, const long* pre, int n, long ntile) {
    __shared__ double tile[32][33];
    for (long t = blockIdx.x; t < ntile; t += gridDim.x) {
        const int s = slice_of(pre, n, t);
        const DevSlice x = sl[s];
        const int R = x.r1 - x.r0, C = static_cast<int>(x.cols);
        const int tiles_c = (C + 31) / 32;
        const long lt = t - pre[s];
        const int tr_ = static_cast<int>(lt / tiles_c), tc = static_cast<int>(lt % tiles_c);
        for (int i = threadIdx.y; i < 32; i += blockDim.y) { // read coalesced along r: element (r, c) = p[c · rows + r]
            const int c = tc * 32 + i, r = tr_ * 32 + threadIdx.x;
            tile[i][threadIdx.x] = (c < C && r < R) ? x.p[static_cast<long>(c) * x.rows + x.r0 + r] : 0.0;
        }
        __syncthreads();
        for (int i = threadIdx.y; i < 32; i += blockDim.y) { // write coalesced along c
            const int r = tr_ * 32 + i, c = tc * 32 + threadIdx.x;
            if (r < R && c < C)
                x.d[static_cast<long>(r) * C + c] += x.w * tile[threadIdx.x][i];
        }
        __syncthreads();
    }
}
} // namespace

void gpu_pack_slices(const std::vector<OperandHandle>& srcs,
                     const std::vector<PackSlice>& slices,
                     double* dst,
                     const GpuBondCtx* ctx) {
    if (slices.empty())
        return;
    if (!gpu_available())
        throw std::runtime_error("gpu_pack_slices: no CUDA device available");
    if (ctx)
        ctx->ensure_uploaded();
    // the sources' device copies (the lookups only read the resident sets), the rest uploaded in one copy
    const OperandResolver resolver(ctx, /*streamed=*/false);
    const long ns = static_cast<long>(srcs.size());
    std::vector<const double*> sp(static_cast<std::size_t>(ns), nullptr);
    std::vector<char> stored_tr(static_cast<std::size_t>(ns), 0), upload(static_cast<std::size_t>(ns), 0);
    {
        CProfScope _l("pack/locate");
        std::exception_ptr err;
#pragma omp parallel for schedule(static) if (ns > 4096)
        for (long i = 0; i < ns; ++i) {
            try {
                const OperandLoc loc = resolver.locate(srcs[static_cast<std::size_t>(i)]);
                stored_tr[static_cast<std::size_t>(i)] = loc.transposed ? 1 : 0;
                if (loc.site != OperandSite::Upload)
                    sp[static_cast<std::size_t>(i)] = loc.dev;
                else
                    upload[static_cast<std::size_t>(i)] = 1;
            }
            catch (...) {
#pragma omp critical(pack_locate_err)
                if (!err)
                    err = std::current_exception();
            }
        }
        if (err)
            std::rethrow_exception(err);
    }
    std::vector<std::size_t> upoff(static_cast<std::size_t>(ns), 0);
    std::size_t uptot = 0;
    for (long i = 0; i < ns; ++i)
        if (upload[static_cast<std::size_t>(i)]) {
            upoff[static_cast<std::size_t>(i)] = uptot;
            uptot += static_cast<std::size_t>(srcs[static_cast<std::size_t>(i)].size);
        }
    if (uptot) {
        double* d_up = static_cast<double*>(res_get(0, uptot * sizeof(double)));
        static std::vector<double> hop; // reused across calls (serial use, like the executor's staging)
        hop.resize(uptot);
#pragma omp parallel for schedule(dynamic, 64) if (ns > 128)
        for (long i = 0; i < ns; ++i)
            if (upload[static_cast<std::size_t>(i)]) {
                const OperandHandle& h = srcs[static_cast<std::size_t>(i)];
                std::copy(h.host, h.host + h.size, hop.begin() + static_cast<long>(upoff[static_cast<std::size_t>(i)]));
            }
        check_gpu(cudaMemcpy(d_up, hop.data(), uptot * sizeof(double), cudaMemcpyHostToDevice), "H2D pack sources");
        for (long i = 0; i < ns; ++i)
            if (upload[static_cast<std::size_t>(i)])
                sp[static_cast<std::size_t>(i)] = d_up + upoff[static_cast<std::size_t>(i)];
    }
    CProfScope _k("pack/launch");
    // plain slices (the memory holds op(block): the slice's rows follow one another) in chunks, the others in tiles
    std::vector<DevSlice> plain, trans;
    std::vector<long> ppre{0}, tpre{0};
    for (const PackSlice& x : slices) {
        const DevSlice d{sp[static_cast<std::size_t>(x.src)], dst + x.at, x.w, x.rows, x.cols, x.r0, x.r1};
        if (x.tr == (stored_tr[static_cast<std::size_t>(x.src)] != 0)) {
            plain.push_back(d);
            ppre.push_back(ppre.back() + (static_cast<long>(x.r1 - x.r0) * x.cols + kRedChunk - 1) / kRedChunk);
        }
        else {
            trans.push_back(d);
            tpre.push_back(tpre.back() + static_cast<long>((x.r1 - x.r0 + 31) / 32) * ((x.cols + 31) / 32));
        }
    }
    const std::size_t np = plain.size(), nt = trans.size();
    const std::size_t o_pre = (np + nt) * sizeof(DevSlice);
    const std::size_t bytes = o_pre + (np + nt + 2) * sizeof(long);
    static std::vector<char> stage; // serial use
    stage.resize(bytes);
    std::memcpy(stage.data(), plain.data(), np * sizeof(DevSlice));
    std::memcpy(stage.data() + np * sizeof(DevSlice), trans.data(), nt * sizeof(DevSlice));
    std::memcpy(stage.data() + o_pre, ppre.data(), (np + 1) * sizeof(long));
    std::memcpy(stage.data() + o_pre + (np + 1) * sizeof(long), tpre.data(), (nt + 1) * sizeof(long));
    char* d_stage = static_cast<char*>(res_get(6, bytes));
    check_gpu(cudaMemcpy(d_stage, stage.data(), bytes, cudaMemcpyHostToDevice), "H2D pack slices");
    const DevSlice* d_plain = reinterpret_cast<const DevSlice*>(d_stage);
    const DevSlice* d_trans = d_plain + np;
    const long* d_ppre = reinterpret_cast<const long*>(d_stage + o_pre);
    const long* d_tpre = d_ppre + np + 1;
    if (np && ppre.back() > 0) {
        pack_plain_kernel<<<static_cast<unsigned>(std::min<long>(ppre.back(), 131072)), 256>>>(d_plain,
                                                                                               d_ppre,
                                                                                               static_cast<int>(np),
                                                                                               ppre.back());
        check_gpu(cudaGetLastError(), "pack_plain_kernel");
    }
    if (nt && tpre.back() > 0) {
        pack_transposed_kernel<<<static_cast<unsigned>(std::min<long>(tpre.back(), 131072)), dim3(32, 8)>>>(
            d_trans,
            d_tpre,
            static_cast<int>(nt),
            tpre.back());
        check_gpu(cudaGetLastError(), "pack_transposed_kernel");
    }
}

namespace {
// V[v + e] = Ws[rows[r + e % n] · nsel + e / n] over the entries; a work unit = kRedChunk elements of one entry
// (cpre: per entry its first unit).
__global__ void gather_weights_kernel(double* V,
                                      const double* Ws,
                                      long nsel,
                                      const int* rows,
                                      const long* ent, // per entry: v, n, r
                                      const long* cpre,
                                      int nent,
                                      long nunit) {
    for (long u = blockIdx.x; u < nunit; u += gridDim.x) {
        int lo = 0, hi = nent - 1; // the last entry with cpre[e] <= u
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (cpre[mid] <= u)
                lo = mid;
            else
                hi = mid - 1;
        }
        const long v = ent[3L * lo], n = ent[3L * lo + 1], r = ent[3L * lo + 2];
        const long len = n * nsel;
        const long e0 = (u - cpre[lo]) * kRedChunk;
        const long e1 = e0 + kRedChunk < len ? e0 + kRedChunk : len;
        for (long e = e0 + threadIdx.x; e < e1; e += blockDim.x)
            V[v + e] = Ws[static_cast<long>(rows[r + e % n]) * nsel + e / n];
    }
}
} // namespace

void gpu_gather_weights(double* V,
                        const double* Ws,
                        long nsel,
                        const std::vector<int>& rows,
                        const std::vector<std::array<long, 3>>& ents) {
    if (ents.empty() || nsel == 0)
        return;
    if (!gpu_available())
        throw std::runtime_error("gpu_gather_weights: no CUDA device available");
    const std::size_t ne = ents.size();
    std::vector<long> cpre(ne + 1, 0);
    for (std::size_t e = 0; e < ne; ++e)
        cpre[e + 1] = cpre[e] + (ents[e][1] * nsel + kRedChunk - 1) / kRedChunk;
    // one staging upload: the entries, their unit prefix, the rows
    const std::size_t o_pre = ne * 3 * sizeof(long), o_rows = o_pre + (ne + 1) * sizeof(long);
    const std::size_t bytes = o_rows + rows.size() * sizeof(int);
    static std::vector<char> stage; // serial use
    stage.resize(bytes);
    std::memcpy(stage.data(), ents.data(), ne * 3 * sizeof(long));
    std::memcpy(stage.data() + o_pre, cpre.data(), (ne + 1) * sizeof(long));
    std::memcpy(stage.data() + o_rows, rows.data(), rows.size() * sizeof(int));
    char* d = static_cast<char*>(res_get(7, bytes));
    check_gpu(cudaMemcpy(d, stage.data(), bytes, cudaMemcpyHostToDevice), "H2D weight rows");
    if (cpre[ne] > 0) {
        gather_weights_kernel<<<static_cast<unsigned>(std::min<long>(cpre[ne], 131072)), 256>>>(
            V,
            Ws,
            nsel,
            reinterpret_cast<const int*>(d + o_rows),
            reinterpret_cast<const long*>(d),
            reinterpret_cast<const long*>(d + o_pre),
            static_cast<int>(ne),
            cpre[ne]);
        check_gpu(cudaGetLastError(), "gather_weights_kernel");
    }
}

void gpu_resident_batched_gemm(const std::vector<OperandHandle>& ops,
                               const std::vector<int>& res_size,
                               const std::vector<ResidentGemm>& gemms,
                               std::vector<std::vector<double>>& out,
                               const std::vector<int>& out_size,
                               const std::vector<ResidentRed>& reds,
                               const GpuBondCtx* ctx,
                               const std::vector<ResidentRed>& pre_reds,
                               double* keep_dev,
                               const std::vector<std::array<long, 5>>& keep,
                               bool keep_only,
                               const std::vector<std::pair<int, double*>>* route,
                               bool keep_device_only) {
    if (!gpu_available())
        throw std::runtime_error("gpu_resident_batched_gemm: no CUDA device available");
    ++g_res_calls;
    for (const ResidentGemm& g : gemms)
        g_res_flops += 2.0 * g.m * g.n * g.k; // TFLOPS counter

    // Host-prep accounting: wall of this call minus the device brackets it adds = the CPU descriptor work
    // (op-pool dedup, staging concat, GEMM sort, pointer-array build). Accumulated into g_res_t[4] by a
    // scope guard so both return paths (reds-empty early return and the final one) are covered.
    const double _tw0 = g_res_prof ? gemm_now() : 0.0;
    double _dev0 = 0.0;
    if (g_res_prof)
        for (int i = 0; i < 4; ++i)
            _dev0 += g_res_t[i];
    struct HostPrepGuard {
        const double t0, dev0;
        ~HostPrepGuard() {
            if (!g_res_prof)
                return;
            double dev = 0.0;
            for (int i = 0; i < 4; ++i)
                dev += g_res_t[i];
            g_res_t[4] += (gemm_now() - t0) - (dev - dev0);
        }
    } _hpg{_tw0, _dev0};

    // Force the ctx's lazy bulk H2D now (outside the op_dptr host bracket) so its concat/transfer are
    // timed as staging/transfer, not lumped into the op_dptr loop's host time.
    if (ctx)
        ctx->ensure_uploaded();

    // op_tr[i]: the resolved slot stores block i transposed (a des key riding on its cre slot —
    // see GpuBondCtx::register_resident). The reduction reads such a source with its transpose flag
    // XORed; cre/des never reach this executor as GEMM operands (only C.slice and formed blocks do),
    // so no leading dimension needs adjusting here.
    std::vector<char> op_tr(ops.size(), 0);
    // op_dptr[i] = device ptr of operator block i. Blocks already in a resident set (the cre/des
    // region, the ctx chain, the A/B region) are referenced (not re-uploaded); the rest are uploaded
    // once to the op pool (bulk H2D). A key of a streamed cre/des layout is not resident here.
    const double _hp_od = g_res_prof ? gemm_now() : 0.0;
    std::vector<const double*> op_dptr(ops.size(), nullptr);
    std::vector<std::size_t> upoff(ops.size(), 0); // d_op offset of the uploaded (non-ctx) blocks
    std::size_t uptot = 0;
    const OperandResolver resolver(ctx, /*streamed=*/false);
    // the lookups only read the resident sets: in parallel, the upload offsets after them
    std::vector<char> upload(ops.size(), 0);
    {
        const long nops = static_cast<long>(ops.size());
        std::exception_ptr err;
#pragma omp parallel for schedule(static) if (nops > 4096)
        for (long i = 0; i < nops; ++i) {
            try {
                const OperandLoc loc = resolver.locate(ops[static_cast<std::size_t>(i)]);
                if (loc.transposed)
                    op_tr[static_cast<std::size_t>(i)] = 1; // slot holds the block's transpose (des on its cre slot)
                if (loc.site != OperandSite::Upload)
                    op_dptr[static_cast<std::size_t>(i)] = loc.dev;
                else
                    upload[static_cast<std::size_t>(i)] = 1;
            }
            catch (...) {
#pragma omp critical(resident_locate_err)
                if (!err)
                    err = std::current_exception();
            }
        }
        if (err)
            std::rethrow_exception(err);
    }
    for (std::size_t i = 0; i < ops.size(); ++i)
        if (upload[i]) {
            upoff[i] = uptot;
            uptot += static_cast<std::size_t>(ops[i].size);
        }
    std::vector<std::size_t> resoff(res_size.size());
    std::size_t restot = 0;
    for (std::size_t j = 0; j < res_size.size(); ++j) {
        resoff[j] = restot;
        restot += res_size[j];
    }
    if (g_res_prof)
        g_hp[0] += gemm_now() - _hp_od;

    double* d_op = static_cast<double*>(res_get(0, uptot * sizeof(double)));
    double* d_res = static_cast<double*>(res_get(1, restot * sizeof(double)));
    // Upload the non-ctx blocks once — concatenated into a host staging buffer + one bulk H2D (not
    // per-block). The device copy is single-per-block (VRAM-minimal); ctx blocks aren't re-uploaded.
    if (uptot) {
        const double _hp_st = g_res_prof ? gemm_now() : 0.0;
        static std::vector<double> hop; // reused across calls (grow-only); bounded by the chunk op pool
        hop.resize(uptot);
        // The hop[upoff[i]..] ranges are disjoint, so the blocks are copied in parallel. A small
        // block count copies serially.
        const long nop = static_cast<long>(ops.size());
#pragma omp parallel for schedule(dynamic, 64) if (nop > 128)
        for (long i = 0; i < nop; ++i)
            if (!op_dptr[i])
                std::copy(ops[i].host, ops[i].host + ops[i].size, hop.begin() + upoff[i]);
        if (g_res_prof)
            g_hp[1] += gemm_now() - _hp_st;
        const double th = g_res_prof ? gemm_now() : 0.0;
        check_gpu(cudaMemcpy(d_op, hop.data(), uptot * sizeof(double), cudaMemcpyHostToDevice), "H2D op");
        if (g_res_prof)
            g_res_t[0] += gemm_now() - th; // h2d
    }
    for (std::size_t i = 0; i < ops.size(); ++i)
        if (!op_dptr[i])
            op_dptr[i] = d_op + upoff[i];
    if (restot) {
        const double tk = g_res_prof ? gemm_now() : 0.0;
        check_gpu(cudaMemset(d_res, 0, restot * sizeof(double)), "memset res");
        if (g_res_prof) {
            const double dt = gemm_now() - tk;
            g_res_t[2] += dt; // kern (memset)
            g_kern_split[0] += dt;
        }
    }

    // Weighted-reduction launcher, grouped per output block (resident_red_gather_kernel):
    // out[base + off[k]] += Σ w·(src | srcᵀ) over the entries with out_idx == k, in their rs
    // order. A stable counting sort by out_idx (dense ids — no hash) builds the permutation, so
    // every output element accumulates in a fixed order (deterministic run-to-run). Used for
    // both the pre-GEMM forming (base = d_res, off = resoff, nout = #res) and the final
    // post-GEMM reduction (base = d_out, off = outoff, nout = #out); the two uses are sequenced.
    auto run_reduction = [&](double* base,
                             const std::vector<std::size_t>& off,
                             const std::vector<ResidentRed>& rs,
                             int hp_bucket,
                             int nout) {
        const int nr = static_cast<int>(rs.size());
        if (!nr)
            return;
        const double _tk = g_res_prof ? gemm_now() : 0.0;
        std::vector<int> cnt(static_cast<std::size_t>(nout) + 1, 0);
        for (const ResidentRed& rd : rs)
            ++cnt[rd.out_idx + 1];
        for (int k = 0; k < nout; ++k)
            cnt[k + 1] += cnt[k];
        std::vector<int> perm(nr);
        {
            std::vector<int> cur(cnt.begin(), cnt.end() - 1);
            for (int r = 0; r < nr; ++r)
                perm[cur[rs[r].out_idx]++] = r;
        }
        // Group descriptors (touched outputs only; entries of a group share the output dims).
        std::vector<long> gdst;
        std::vector<int> glen, gelo, gehi;
        for (int k = 0; k < nout; ++k) {
            if (cnt[k] == cnt[k + 1])
                continue;
            const ResidentRed& r0 = rs[perm[cnt[k]]];
            gdst.push_back(static_cast<long>(off[k]));
            glen.push_back(r0.rows > 0 && r0.cols > 0
                               ? r0.rows * r0.cols
                               : (r0.src_pool == 0 ? static_cast<int>(ops[r0.res_src].size) : res_size[r0.res_src]));
            gelo.push_back(cnt[k]);
            gehi.push_back(cnt[k + 1]);
        }
        // Permuted per-entry arrays in one staging buffer, uploaded with a single H2D.
        // Layout (8-byte fields first, int block padded to 8): sptr | gdst | w | gi[3ng] | tri[3nr].
        const int ng = static_cast<int>(gdst.size());
        const std::size_t o_sptr = 0;
        const std::size_t o_gdst = o_sptr + static_cast<std::size_t>(nr) * sizeof(double*);
        const std::size_t o_w = o_gdst + static_cast<std::size_t>(ng) * sizeof(long);
        const std::size_t o_gi = o_w + static_cast<std::size_t>(nr) * sizeof(double);
        const std::size_t o_cpre = o_gi + ((3ul * ng * sizeof(int) + 7) & ~7ul);
        const std::size_t o_tri = o_cpre + (((ng + 1ul) * sizeof(int) + 7) & ~7ul);
        const std::size_t stot = o_tri + ((3ul * nr * sizeof(int) + 7) & ~7ul);
        static std::vector<char> stage; // reused across calls (executor is serial per process)
        if (stage.size() < stot)
            stage.resize(stot);
        const double** hsptr = reinterpret_cast<const double**>(stage.data() + o_sptr);
        double* hw = reinterpret_cast<double*>(stage.data() + o_w);
        int* htri = reinterpret_cast<int*>(stage.data() + o_tri); // [tr | rows | cols]
#pragma omp parallel for schedule(static) if (nr > 4096)
        for (int p = 0; p < nr; ++p) {
            const ResidentRed& rd = rs[perm[p]];
            // A row-slice offset into a transposed slot would name a column slice — the A/B stub
            // path that uses src_off never resolves to one, so this cannot happen; fail loud if it
            // ever does instead of computing a wrong operator.
            if (rd.src_pool == 0 && rd.src_off != 0 && op_tr[rd.res_src])
                std::abort();
            hsptr[p] = (rd.src_pool == 0 ? op_dptr[rd.res_src] : d_res + resoff[rd.res_src]) + rd.src_off;
            hw[p] = rd.weight;
            const bool src_tr = rd.src_pool == 0 && op_tr[rd.res_src] != 0;
            htri[p] = (rd.transpose != src_tr) ? 1 : 0; // storage transpose composes with the red's
            htri[nr + p] = rd.rows;
            htri[2ul * nr + p] = rd.cols;
        }
        std::memcpy(stage.data() + o_gdst, gdst.data(), ng * sizeof(long));
        int* hgi = reinterpret_cast<int*>(stage.data() + o_gi);
        std::memcpy(hgi, glen.data(), ng * sizeof(int));
        std::memcpy(hgi + ng, gelo.data(), ng * sizeof(int));
        std::memcpy(hgi + 2ul * ng, gehi.data(), ng * sizeof(int));
        int* hcpre = reinterpret_cast<int*>(stage.data() + o_cpre);
        if (g_res_prof)
            g_hp[hp_bucket] += gemm_now() - _tk;
        // One descriptor upload (transfer, not kern) + the gather kernel. No device-wide sync
        // unless profiling needs the bracket: the default stream orders the kernel against the
        // following cuBLAS GEMMs / D2H copies, and the next call's synchronous H2D into the
        // reused slot serializes behind this kernel too.
        const double _tu = g_res_prof ? gemm_now() : 0.0;
        char* dbuf = static_cast<char*>(res_get(6, stot));
        check_gpu(cudaMemcpy(dbuf, stage.data(), stot, cudaMemcpyHostToDevice), "H2D red-desc");
        const double** dsptr = reinterpret_cast<const double**>(dbuf + o_sptr);
        long* dgdst = reinterpret_cast<long*>(dbuf + o_gdst);
        double* dw = reinterpret_cast<double*>(dbuf + o_w);
        int* dgi = reinterpret_cast<int*>(dbuf + o_gi);
        int* dtri = reinterpret_cast<int*>(dbuf + o_tri);
        const double _tk2 = g_res_prof ? gemm_now() : 0.0;
        if (g_res_prof)
            g_res_t[0] += _tk2 - _tu; // h2d (descriptor staging)
        // Route the groups that are a single transposed source (the dominant shape of the
        // complementary-P forming: one Aᵀ block per stacked row) to the tiled-transpose kernel;
        // its strided read is what makes the generic path bandwidth-starved. Everything else —
        // plain copies and true multi-source reductions — keeps the generic kernel. Both write
        // disjoint destinations (one group = one output block), so the two launches commute and
        // the accumulation order per element is unchanged (deterministic).
        std::vector<long> tdst;
        std::vector<int> tR, tC, ttile0;
        std::vector<const double*> tsrc;
        std::vector<double> tw;
        long ntile = 0;
        for (int g = 0; g < ng; ++g) {
            const int lo = gelo[g];
            if (gehi[g] - lo != 1 || !htri[lo])
                continue; // not a lone transposed source
            const int C = htri[2ul * nr + lo], R = htri[nr + lo];
            if (C <= 0 || R <= 0 || static_cast<long>(R) * C != glen[g])
                continue;
            // Below a couple of tiles per side the staging costs more than the strided read it
            // avoids (a 32×32 tile mostly masked off), so small blocks stay on the generic path.
            if (R < 64 || C < 64)
                continue;
            ttile0.push_back(static_cast<int>(ntile));
            ntile += static_cast<long>((R + 31) / 32) * ((C + 31) / 32);
            tdst.push_back(gdst[g]);
            tR.push_back(R);
            tC.push_back(C);
            tsrc.push_back(hsptr[lo]);
            tw.push_back(hw[lo]);
            gehi[g] = lo; // consumed: leave an empty range for the generic kernel
        }
        if (!tdst.empty()) {
            // The generic kernel reads gehi from the device buffer — refresh that slice (the
            // consumed groups now have an empty entry range).
            std::memcpy(hgi + 2ul * ng, gehi.data(), ng * sizeof(int));
            check_gpu(
                cudaMemcpy(dbuf + o_gi + 2ul * ng * sizeof(int), gehi.data(), ng * sizeof(int), cudaMemcpyHostToDevice),
                "H2D rgehi2");
            const int tng = static_cast<int>(tdst.size());
            const std::size_t tsz = tng * (sizeof(double*) + sizeof(long) + sizeof(double) + 3 * sizeof(int)) + 64;
            char* tbuf = static_cast<char*>(res_get(13, tsz));
            std::size_t o = 0;
            auto up = [&](const void* src, std::size_t bytes) {
                char* p2 = tbuf + o;
                check_gpu(cudaMemcpy(p2, src, bytes, cudaMemcpyHostToDevice), "H2D tdesc");
                o += (bytes + 7) & ~7ul;
                return p2;
            };
            const double** dts = reinterpret_cast<const double**>(up(tsrc.data(), tng * sizeof(double*)));
            long* dtd = reinterpret_cast<long*>(up(tdst.data(), tng * sizeof(long)));
            double* dtw = reinterpret_cast<double*>(up(tw.data(), tng * sizeof(double)));
            int* dtR = reinterpret_cast<int*>(up(tR.data(), tng * sizeof(int)));
            int* dtC = reinterpret_cast<int*>(up(tC.data(), tng * sizeof(int)));
            int* dt0 = reinterpret_cast<int*>(up(ttile0.data(), tng * sizeof(int)));
            const int blocks = static_cast<int>(std::min<long>(ntile, 65535));
            red_transpose_tiled_kernel<<<blocks, dim3(32, 8)>>>(dts, base, dtd, dtR, dtC, dtw, dt0, tng, ntile);
            check_gpu(cudaGetLastError(), "red_transpose_tiled_kernel");
        }
        // Chunk prefix of the groups the generic kernel still owns (a consumed group contributes
        // no chunks), uploaded with the descriptors.
        long nchunk = 0;
        for (int g = 0; g < ng; ++g) {
            hcpre[g] = static_cast<int>(nchunk);
            if (gehi[g] > gelo[g])
                nchunk += (glen[g] + kRedChunk - 1) / kRedChunk;
        }
        hcpre[ng] = static_cast<int>(nchunk);
        check_gpu(cudaMemcpy(dbuf + o_cpre, hcpre, (ng + 1) * sizeof(int), cudaMemcpyHostToDevice), "H2D rcpre");
        if (nchunk) {
            const int blocks = static_cast<int>(std::min<long>(nchunk, 131072));
            resident_red_gather_kernel<<<blocks, 128>>>(dsptr,
                                                        base,
                                                        dgdst,
                                                        dgi,
                                                        dgi + ng,
                                                        dgi + 2ul * ng,
                                                        reinterpret_cast<const int*>(dbuf + o_cpre),
                                                        dw,
                                                        dtri,
                                                        dtri + nr,
                                                        dtri + 2ul * nr,
                                                        ng,
                                                        nchunk);
            check_gpu(cudaGetLastError(), "resident_red_gather_kernel");
        }
        if (g_res_prof) {
            check_gpu(cudaStreamSynchronize(0), "sync red");
            const double dt = gemm_now() - _tk2;
            g_res_t[2] += dt; // kern (the gather kernels alone)
            g_kern_split[hp_bucket == 4 ? 1 : 2] += dt;
        }
    };

    // Form-on-GPU fusion: run the pre-GEMM forming reductions into the res pool (src = op blocks), synced
    // before the GEMMs so the formed res blocks are ready as GEMM inputs (a_pool/b_pool=1). No-op if empty.
    run_reduction(d_res, resoff, pre_reds, /*hp_bucket=*/4, static_cast<int>(res_size.size()));

    // Order GEMMs by (color, shape) so equal (color, transA, transB, m, n, k, beta) runs are
    // contiguous and colors ascend (cross-color beta=1 accumulation is then ordered/safe). The key packs
    // into two words (dims below 2^20, beta 0 or 1), sorted with the GEMM's index; else by the tuple.
    const int N = static_cast<int>(gemms.size());
    struct SortKey {
        std::uint64_t color, shape;
        int i;
        bool same(const SortKey& o) const { return color == o.color && shape == o.shape; }
        bool operator<(const SortKey& o) const {
            return color != o.color ? color < o.color : shape != o.shape ? shape < o.shape : i < o.i;
        }
    };
    const auto packs = [](const ResidentGemm& g) {
        return g.m < (1 << 20) && g.n < (1 << 20) && g.k < (1 << 20) && g.color >= 0
               && (g.beta == 0.0 || g.beta == 1.0);
    };
    bool packed = true;
    for (const ResidentGemm& g : gemms)
        packed = packed && packs(g);
    std::vector<SortKey> sk(static_cast<std::size_t>(N));
#pragma omp parallel for schedule(static) if (N > 65536)
    for (int i = 0; i < N; ++i) {
        const ResidentGemm& g = gemms[static_cast<std::size_t>(i)];
        sk[static_cast<std::size_t>(i)] = {static_cast<std::uint64_t>(g.color),
                                           (g.transA ? 1ull : 0ull) << 62 | (g.transB ? 1ull : 0ull) << 61
                                               | static_cast<std::uint64_t>(g.m) << 40
                                               | static_cast<std::uint64_t>(g.n) << 20 | static_cast<std::uint64_t>(g.k)
                                               | (g.beta != 0.0 ? 1ull : 0ull) << 60,
                                           i};
    }
    auto key = [&](int i) {
        const ResidentGemm& g = gemms[i];
        return std::make_tuple(g.color, g.transA, g.transB, g.m, g.n, g.k, g.beta);
    };
    std::vector<int> ord(N);
    const double _hp_so = g_res_prof ? gemm_now() : 0.0;
    if (packed) {
        // in parallel: parts sorted on their own, then merged pairwise (the keys are distinct: the same order)
        int nt = 1;
#pragma omp parallel
#pragma omp single
        nt = omp_get_num_threads();
        const long parts = std::min<long>(nt, N / 32768);
        if (parts < 2)
            std::sort(sk.begin(), sk.end());
        else {
            std::vector<long> b(static_cast<std::size_t>(parts) + 1);
            for (long i = 0; i <= parts; ++i)
                b[static_cast<std::size_t>(i)] = static_cast<long>(N) * i / parts;
#pragma omp parallel for schedule(static)
            for (long i = 0; i < parts; ++i)
                std::sort(sk.begin() + b[static_cast<std::size_t>(i)], sk.begin() + b[static_cast<std::size_t>(i) + 1]);
            for (long w = 1; w < parts; w *= 2) {
#pragma omp parallel for schedule(dynamic, 1)
                for (long i = 0; i < parts; i += 2 * w)
                    if (i + w < parts)
                        std::inplace_merge(sk.begin() + b[static_cast<std::size_t>(i)],
                                           sk.begin() + b[static_cast<std::size_t>(i + w)],
                                           sk.begin() + b[static_cast<std::size_t>(std::min(i + 2 * w, parts))]);
            }
        }
        for (int i = 0; i < N; ++i)
            ord[static_cast<std::size_t>(i)] = sk[static_cast<std::size_t>(i)].i;
    }
    else {
        for (int i = 0; i < N; ++i)
            ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return key(a) < key(b); });
    }
    // whether the GEMMs at sorted positions a and b share their run
    const auto same_run = [&](int a, int b) {
        return packed ? sk[static_cast<std::size_t>(a)].same(sk[static_cast<std::size_t>(b)])
                      : key(ord[a]) == key(ord[b]);
    };
    if (g_res_prof)
        g_hp[2] += gemm_now() - _hp_so;

    // Device pointer arrays (into the resident pools — many GEMMs may point at the same block: no copy).
    const double _hp_pb = g_res_prof ? gemm_now() : 0.0;
    // Reused across calls (grow is called sequentially, one live GpuExecutor at a time — the same
    // single-threaded reuse model as the `hop` staging buffer above). Avoids re-allocating + value-
    // initializing these per call; every slot is overwritten below.
    static std::vector<const double*> hAp, hBp;
    static std::vector<double*> hCp;
    hAp.resize(N);
    hBp.resize(N);
    hCp.resize(N);
    auto pool_ptr = [&](int pool, int idx) -> const double* { return pool == 0 ? op_dptr[idx] : d_res + resoff[idx]; };
#pragma omp parallel for schedule(static) if (N > 65536)
    for (int pos = 0; pos < N; ++pos) {
        const ResidentGemm& g = gemms[ord[pos]];
        hAp[pos] = pool_ptr(g.a_pool, g.a_idx);
        hBp[pos] = pool_ptr(g.b_pool, g.b_idx);
        hCp[pos] = d_res + resoff[g.c_idx];
    }
    if (g_res_prof)
        g_hp[3] += gemm_now() - _hp_pb;
    const double** dAp = static_cast<const double**>(res_get(2, N * sizeof(double*)));
    const double** dBp = static_cast<const double**>(res_get(3, N * sizeof(double*)));
    double** dCp = static_cast<double**>(res_get(4, N * sizeof(double*)));
    if (N) {
        const double tp = g_res_prof ? gemm_now() : 0.0;
        check_gpu(cudaMemcpy(dAp, hAp.data(), N * sizeof(double*), cudaMemcpyHostToDevice), "H2D Aptr");
        check_gpu(cudaMemcpy(dBp, hBp.data(), N * sizeof(double*), cudaMemcpyHostToDevice), "H2D Bptr");
        check_gpu(cudaMemcpy(dCp, hCp.data(), N * sizeof(double*), cudaMemcpyHostToDevice), "H2D Cptr");
        if (g_res_prof)
            g_res_t[0] += gemm_now() - tp; // h2d (pointer arrays)
    }

    // One cublasDgemmBatched per (color, shape) run. cuBLAS column-major: row-major C(m,n)=op(A)·op(B)
    // is C^T(n,m)=op(B)·op(A) (operands swapped); packed ld = column count (A: transA?m:k, B: transB?k:n).
    const double one = 1.0;
    const double tg = g_res_prof ? gemm_now() : 0.0;
    for (int r0 = 0; r0 < N;) {
        int r1 = r0 + 1;
        while (r1 < N && same_run(r1, r0))
            ++r1;
        const ResidentGemm& g = gemms[ord[r0]];
        const int Ac = g.transA ? g.m : g.k, Bc = g.transB ? g.k : g.n;
        const cublasOperation_t opA = g.transA ? CUBLAS_OP_T : CUBLAS_OP_N;
        const cublasOperation_t opB = g.transB ? CUBLAS_OP_T : CUBLAS_OP_N;
        const double beta = g.beta;
        check_blas(cublasDgemmBatched(blas_handle(),
                                      opB,
                                      opA,
                                      g.n,
                                      g.m,
                                      g.k,
                                      &one,
                                      dBp + r0,
                                      Bc,
                                      dAp + r0,
                                      Ac,
                                      &beta,
                                      dCp + r0,
                                      g.n,
                                      r1 - r0),
                   "cublasDgemmBatched");
        r0 = r1;
    }
    // Stream-scoped, not device-wide: every executor phase (cuBLAS, the gather/reduce kernels, the
    // staging copies) runs on the default stream, while the region collectives run on their own
    // non-blocking stream. A device-wide sync here would drain an in-flight collective and book its
    // wire time as executor time — the overlap would still happen, but it would be unmeasurable.
    check_gpu(cudaStreamSynchronize(0), "executor gemm drain");
    if (g_res_prof)
        g_res_t[1] += gemm_now() - tg; // gemm (cuBLAS batched)

    if (reds.empty()) { // no reduction: download the res pool directly
        const double td = g_res_prof ? gemm_now() : 0.0;
        download_blocks(out, res_size, d_res, resoff); // direct per-block D2H (no host split, no hres buffer)
        if (g_res_prof)
            g_res_t[3] += gemm_now() - td; // d2h (includes the split into the block vectors)
        return;
    }

    // keep_only direct-to-region fast path: when every keep entry is a whole-block (height-1)
    // copy of a distinct out block to a distinct region offset, run the reduction straight at
    // the region offsets (the region is pre-zeroed by the caller) and skip the d_out staging
    // pool, which would hold a second copy of the whole region. Bit-identical: 1:1 blocks, the
    // same read-modify-write on zeroes.
    // Pitched/multi-piece keeps (the wastack's strided partial sums) keep the staging path.
    if (keep_dev && keep_only && !keep.empty() && keep.size() == out_size.size()) {
        bool direct = true;
        std::vector<std::size_t> koff(out_size.size(), ~std::size_t(0));
        std::unordered_set<long> kdst;
        for (const auto& k : keep) {
            if (k[2] > 1 || k[0] < 0 || static_cast<std::size_t>(k[0]) >= out_size.size()
                || koff[static_cast<std::size_t>(k[0])] != ~std::size_t(0) || !kdst.insert(k[1]).second) {
                direct = false;
                break;
            }
            koff[static_cast<std::size_t>(k[0])] = static_cast<std::size_t>(k[1]);
        }
        if (direct) {
            run_reduction(keep_dev, koff, reds, /*hp_bucket=*/5, static_cast<int>(out_size.size()));
            return;
        }
    }

    // Weighted reduction res → out (out[r.out_idx] += r.weight·res[r.res_src]); per-term coefficients
    // live here (the GEMMs ran alpha=1 on the shared resident operands — VRAM-minimal).
    std::vector<std::size_t> outoff(out_size.size());
    std::size_t outtot = 0;
    for (std::size_t j = 0; j < out_size.size(); ++j) {
        outoff[j] = outtot;
        outtot += out_size[j];
    }
    double* d_out = static_cast<double*>(res_get(5, outtot * sizeof(double)));
    if (outtot)
        check_gpu(cudaMemset(d_out, 0, outtot * sizeof(double)), "memset out");
    run_reduction(d_out, outoff, reds, /*hp_bucket=*/5, static_cast<int>(out_size.size()));

    // Stash keep: accumulate selected output blocks (device) into the caller's persistent stash — no host
    // round-trip. keep[i] = {out_idx, keep_dev offset, height, src_pitch, dst_pitch}. Entries are grouped
    // by destination offset (first-occurrence order, entry order kept): pieces sharing a dst (a wastack
    // pair's partial pieces; a repeated stash block) sum sequentially in the gather kernel — deterministic
    // across chunks too (sequential launches).
    if (keep_dev && !keep.empty()) {
        const double _tk = g_res_prof ? gemm_now() : 0.0;
        const int nk = static_cast<int>(keep.size());
        std::unordered_map<long, int> gof;  // dst_off → group index
        std::vector<std::vector<int>> gent; // per group: keep indices, in order
        for (int i = 0; i < nk; ++i) {
            const auto [it, ins] = gof.emplace(keep[i][1], static_cast<int>(gent.size()));
            if (ins)
                gent.emplace_back();
            gent[it->second].push_back(i);
        }
        const int ng = static_cast<int>(gent.size());
        std::vector<const double*> ks(nk);
        std::vector<long> gmeta(static_cast<std::size_t>(ng) * 4); // [dst_off|height|spitch|dpitch]
        std::vector<int> gw(static_cast<std::size_t>(ng) * 3);     // [width | elo | ehi]
        int pos = 0;
        for (int g = 0; g < ng; ++g) {
            const int i0 = gent[g].front(); // entries of a group share the dst geometry
            const long H = keep[i0][2] > 1 ? keep[i0][2] : 1;
            gmeta[g] = keep[i0][1];
            gmeta[ng + g] = H;
            gmeta[2 * ng + g] = keep[i0][3];
            gmeta[3 * ng + g] = keep[i0][4];
            gw[g] = out_size[keep[i0][0]] / static_cast<int>(H); // row width
            gw[ng + g] = pos;
            for (int i : gent[g])
                ks[pos++] = d_out + outoff[keep[i][0]];
            gw[2 * ng + g] = pos;
        }
        std::vector<int> kcpre(static_cast<std::size_t>(ng) + 1, 0);
        long nchunk = 0;
        for (int g = 0; g < ng; ++g) {
            kcpre[g] = static_cast<int>(nchunk);
            nchunk += gmeta[ng + g] * ((gw[g] + kKeepSeg - 1) / kKeepSeg);
        }
        kcpre[ng] = static_cast<int>(nchunk);
        const double** dks = static_cast<const double**>(res_get(6, nk * sizeof(double*)));
        long* dkm = static_cast<long*>(res_get(7, gmeta.size() * sizeof(long)));
        int* dkw = static_cast<int*>(res_get(8, gw.size() * sizeof(int)));
        int* dkc = static_cast<int*>(res_get(13, kcpre.size() * sizeof(int)));
        check_gpu(cudaMemcpy(dks, ks.data(), nk * sizeof(double*), cudaMemcpyHostToDevice), "H2D keep sptr");
        check_gpu(cudaMemcpy(dkm, gmeta.data(), gmeta.size() * sizeof(long), cudaMemcpyHostToDevice), "H2D keep meta");
        check_gpu(cudaMemcpy(dkw, gw.data(), gw.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D keep w");
        check_gpu(cudaMemcpy(dkc, kcpre.data(), kcpre.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D keep cpre");
        if (nchunk) {
            const int blocks = static_cast<int>(std::min<long>(nchunk, 131072));
            keep_strided_gather_kernel<<<blocks, 128>>>(dks,
                                                        keep_dev,
                                                        dkm,
                                                        dkw,
                                                        dkw + ng,
                                                        dkw + 2ul * ng,
                                                        dkc,
                                                        ng,
                                                        nchunk);
            check_gpu(cudaGetLastError(), "keep_strided_gather_kernel");
        }
        // Ordering against the following work is the stream's job; sync only to time the bracket.
        if (g_res_prof) {
            check_gpu(cudaStreamSynchronize(0), "sync keep");
            const double dt = gemm_now() - _tk;
            g_res_t[2] += dt; // kern (device-resident stash accumulate)
            g_kern_split[3] += dt;
        }
    }

    if (keep_only)
        return; // resident-output mode: the keep pass placed everything on device
    // Routed outputs: device-side accumulate into the caller's region (one axpy per block, in
    // list order — deterministic) and leave them out of the download.
    std::vector<char> skip;
    if (route && !route->empty()) {
        skip.assign(out_size.size(), 0);
        const double one = 1.0;
        for (const auto& r : *route) {
            const std::size_t i = static_cast<std::size_t>(r.first);
            if (!out_size[i])
                continue;
            check_blas(cublasDaxpy(blas_handle(), out_size[i], &one, d_out + outoff[i], 1, r.second, 1), "route axpy");
            skip[i] = 1;
        }
    }
    if (keep_device_only && keep_dev && !keep.empty()) {
        if (skip.empty())
            skip.assign(out_size.size(), 0);
        for (const auto& k : keep)
            skip[static_cast<std::size_t>(k[0])] = 1;
    }
    const double td = g_res_prof ? gemm_now() : 0.0;
    download_blocks(out, out_size, d_out, outoff, skip.empty() ? nullptr : &skip);
    if (g_res_prof)
        g_res_t[3] += gemm_now() - td; // d2h (includes the split into the block vectors)
}

} // namespace compop
