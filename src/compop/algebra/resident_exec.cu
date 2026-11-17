#include "compop/algebra/resident_exec.hpp"

#include "compop/backend/cuda_runtime.hpp"
#include "compop/backend/cuda_util.cuh"
#include "compop/backend/gpu_internal.cuh"
#include "compop/store/residency.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace compop {

using namespace detail;

namespace {
// Download the executor result blocks from the device pool into their own host vectors. The
// blocks are contiguous in offs order, so the download runs as pinned-bounce CHUNKS: one D2H per
// chunk (pinned DMA, ~2-3× the pageable per-block rate) + a parallel host split into the block
// vectors. A block larger than the pin cap copies directly (pageable, rare); no pinned buffer at
// all → the parallel per-block pageable path.
// skip (optional): blocks flagged there stay on the device (empty host vector) — and they BREAK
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
        check_cuda(err, "D2H block (download_blocks)");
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
            check_cuda(cudaMemcpy(out[j].data(),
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
        check_cuda(cudaMemcpy(g_hr_pin, d_src + base, (end - base) * sizeof(double), cudaMemcpyDeviceToHost),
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

// Strided keep (resident wastack outputs), GROUPED per destination: entries sharing dst_off
// (partial pieces of one wastack pair; a repeated A/B-stash block) accumulate SEQUENTIALLY per
// element in their keep-list order — deterministic, one destination read-modify-write per group
// (was a per-entry atomicAdd with scheduler-dependent add order). Groups sharing a dst share the
// meta by construction (same pair ⇒ same geometry); distinct groups cover element-disjoint
// strided regions (row/column-chunk splits never overlap). height==1 == the contiguous
// whole-block accumulate. gmeta layout (segments of one array, ng each):
// [dst_off | height | src_pitch | dst_pitch]; per group the entry range [g_elo, g_ehi).
// Strided accumulate of the batch outputs into a caller-owned device region: for each destination
// group, out[r·DP + c] += Σ_j src_j[r·SP + c] over the group's entries. Work unit = one row segment
// of kKeepSeg columns, located through the per-group chunk prefix — so the grid follows the work
// (group heights and widths differ by orders of magnitude), threads of a block walk consecutive
// columns (coalesced), and the row/column split costs ONE integer division per block instead of a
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
// Weighted reduction, GROUPED per output block: out[g_dst[g]] gathers all its entries' w·src
// (element-wise, OR transposed for the complementary P = Σ w·A^T forming) SEQUENTIALLY in their
// list order — deterministic, one output read-modify-write per element (was a per-entry
// atomicAdd whose scheduler-dependent add order was the grow/forming run-to-run nondeterminism
// source). s_ptr[j] is the source block's DEVICE pointer (op pool — possibly a per-bond ctx
// block — or a GEMM result in res); per-term coefficients live in w so the GEMMs stay alpha=1.
// All entries of a group share the output dims: len = the block's elements; tr[j] ⇒ the source
// holds the transpose (cols×rows) of the rows×cols output.
// Both reduction kernels below map BLOCKS TO WORK, not to output groups: the groups' lengths
// differ by orders of magnitude (a sector-pair block of a large bond against a tiny edge block),
// so a fixed grid per group leaves the device idle on the long ones. Each block claims one fixed
// -size chunk of the total work and binary-searches a prefix table for the group it belongs to —
// every thread in a block then works on the SAME group, keeping the accesses coalesced.

// Transposed single-source gather, SHARED-MEMORY TILED: out[r·C + c] += w · src[c·R + r].
// The generic kernel reads a transposed source with a per-thread stride of R doubles, so
// consecutive threads touch different cache lines — one 128-byte line fetched per 8 useful bytes.
// Staging 32×32 tiles makes BOTH the read and the write coalesced (+1 padding avoids bank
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

void gpu_resident_batched_gemm(const std::vector<const double*>& op_data,
                               const std::vector<int>& op_size,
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
                               const std::vector<std::pair<int, double*>>* route) {
    if (!cuda_available())
        throw std::runtime_error("gpu_resident_batched_gemm: no CUDA device available");
    ++g_res_calls;
    for (const ResidentGemm& g : gemms)
        g_res_flops += 2.0 * g.m * g.n * g.k; // TFLOPS counter

    // Host-prep accounting: wall of THIS call minus the device brackets it adds = the CPU descriptor work
    // (op-pool dedup, staging concat, GEMM sort, pointer-array build). Accumulated into g_res_t[4] by a
    // scope guard so BOTH return paths (reds-empty early return and the final one) are covered.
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

    // Force the ctx's lazy bulk H2D NOW (outside the op_dptr host bracket) so its concat/transfer are
    // timed as staging/transfer, not lumped into the op_dptr loop's host time.
    if (ctx)
        ctx->ensure_uploaded();

    // op_tr[i]: the resolved slot stores block i TRANSPOSED (a des key riding on its cre slot —
    // see GpuBondCtx::register_resident). The reduction reads such a source with its transpose flag
    // XORed; cre/des never reach this executor as GEMM operands (only C.slice and formed blocks do),
    // so no leading dimension needs adjusting here.
    std::vector<char> op_tr(op_data.size(), 0);
    // op_dptr[i] = device ptr of operator block i. Blocks already in the per-bond ctx are
    // REFERENCED (not re-uploaded); the rest are uploaded ONCE to the op pool (bulk H2D).
    const double _hp_od = g_res_prof ? gemm_now() : 0.0;
    std::vector<const double*> op_dptr(op_data.size(), nullptr);
    std::vector<std::size_t> upoff(op_data.size(), 0); // d_op offset of the uploaded (non-ctx) blocks
    std::size_t uptot = 0;
    for (std::size_t i = 0; i < op_data.size(); ++i) {
        // The chain's own tail IS the cre/des region, so ask for the storage orientation here too —
        // resolving through the chain must not lose it (the explicit cd lookup below is only the
        // no-ctx case).
        bool tr = false;
        const double* c = ctx ? ctx->device(op_data[i], &tr) : nullptr;
        if (!c)
            c = compop_cd_lookup(op_data[i], &tr); // distributed cre/des device region
        if (!c)
            c = compop_ab_lookup(op_data[i], &tr); // frozen-side A/B device region
        if (tr)
            op_tr[i] = 1; // slot holds the block's transpose (des on its cre slot)
        if (c)
            op_dptr[i] = c;
        else {
            upoff[i] = uptot;
            uptot += op_size[i];
        }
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
    // Upload the non-ctx blocks ONCE — concatenated into a host staging buffer + ONE bulk H2D (NOT
    // per-block). The DEVICE copy is single-per-block (VRAM-minimal); ctx blocks aren't re-uploaded.
    if (uptot) {
        const double _hp_st = g_res_prof ? gemm_now() : 0.0;
        static std::vector<double> hop; // reused across calls (grow-only); bounded by the chunk op pool
        hop.resize(uptot);
        // Parallel per-block concat: the hop[upoff[i]..] ranges are disjoint, so this is embarrassingly
        // parallel. This is the grow's dominant host-prep at scale (serial RAM→RAM before the bulk H2D);
        // threading turns it from single-memcpy-bound into aggregate-bandwidth-bound. Skip the fork for
        // small block counts (N2/tests) where the OpenMP overhead would dominate the tiny copy.
        const long nop = static_cast<long>(op_data.size());
#pragma omp parallel for schedule(dynamic, 64) if (nop > 128)
        for (long i = 0; i < nop; ++i)
            if (!op_dptr[i])
                std::copy(op_data[i], op_data[i] + op_size[i], hop.begin() + upoff[i]);
        if (g_res_prof)
            g_hp[1] += gemm_now() - _hp_st;
        const double th = g_res_prof ? gemm_now() : 0.0;
        check_cuda(cudaMemcpy(d_op, hop.data(), uptot * sizeof(double), cudaMemcpyHostToDevice), "H2D op");
        if (g_res_prof)
            g_res_t[0] += gemm_now() - th; // h2d
    }
    for (std::size_t i = 0; i < op_data.size(); ++i)
        if (!op_dptr[i])
            op_dptr[i] = d_op + upoff[i];
    if (restot) {
        const double tk = g_res_prof ? gemm_now() : 0.0;
        check_cuda(cudaMemset(d_res, 0, restot * sizeof(double)), "memset res");
        if (g_res_prof) {
            const double dt = gemm_now() - tk;
            g_res_t[2] += dt; // kern (memset)
            g_kern_split[0] += dt;
        }
    }

    // Weighted-reduction launcher, GROUPED per output block (resident_red_gather_kernel):
    // out[base + off[k]] += Σ w·(src | srcᵀ) over the entries with out_idx == k, in their rs
    // order. A STABLE COUNTING SORT by out_idx (dense ids — no hash) builds the permutation, so
    // every output element accumulates in a fixed order (deterministic run-to-run). Used for
    // BOTH the pre-GEMM forming (base = d_res, off = resoff, nout = #res) and the final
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
                               : (r0.src_pool == 0 ? op_size[r0.res_src] : res_size[r0.res_src]));
            gelo.push_back(cnt[k]);
            gehi.push_back(cnt[k + 1]);
        }
        // Permuted per-entry arrays, written STRAIGHT into ONE staging buffer (single H2D):
        // separate per-array uploads cost ~10 µs of launch latency EACH, and a caller that
        // chunks its work into many small executor calls (the on-demand P/Q forming at large M)
        // pays that fixed cost per call — the transfer must be one batched copy.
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
            hsptr[p] = rd.src_pool == 0 ? op_dptr[rd.res_src] + rd.src_off : d_res + resoff[rd.res_src];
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
        // ONE descriptor upload (transfer, not kern) + the gather kernel. No device-wide sync
        // unless profiling needs the bracket: the default stream orders the kernel against the
        // following cuBLAS GEMMs / D2H copies, and the next call's synchronous H2D into the
        // reused slot serializes behind this kernel too.
        const double _tu = g_res_prof ? gemm_now() : 0.0;
        char* dbuf = static_cast<char*>(res_get(6, stot));
        check_cuda(cudaMemcpy(dbuf, stage.data(), stot, cudaMemcpyHostToDevice), "H2D red-desc");
        const double** dsptr = reinterpret_cast<const double**>(dbuf + o_sptr);
        long* dgdst = reinterpret_cast<long*>(dbuf + o_gdst);
        double* dw = reinterpret_cast<double*>(dbuf + o_w);
        int* dgi = reinterpret_cast<int*>(dbuf + o_gi);
        int* dtri = reinterpret_cast<int*>(dbuf + o_tri);
        const double _tk2 = g_res_prof ? gemm_now() : 0.0;
        if (g_res_prof)
            g_res_t[0] += _tk2 - _tu; // h2d (descriptor staging)
        // Route the groups that are a SINGLE transposed source (the dominant shape of the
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
            check_cuda(
                cudaMemcpy(dbuf + o_gi + 2ul * ng * sizeof(int), gehi.data(), ng * sizeof(int), cudaMemcpyHostToDevice),
                "H2D rgehi2");
            const int tng = static_cast<int>(tdst.size());
            const std::size_t tsz = tng * (sizeof(double*) + sizeof(long) + sizeof(double) + 3 * sizeof(int)) + 64;
            char* tbuf = static_cast<char*>(res_get(13, tsz));
            std::size_t o = 0;
            auto up = [&](const void* src, std::size_t bytes) {
                char* p2 = tbuf + o;
                check_cuda(cudaMemcpy(p2, src, bytes, cudaMemcpyHostToDevice), "H2D tdesc");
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
            check_cuda(cudaGetLastError(), "red_transpose_tiled_kernel");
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
        check_cuda(cudaMemcpy(dbuf + o_cpre, hcpre, (ng + 1) * sizeof(int), cudaMemcpyHostToDevice), "H2D rcpre");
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
            check_cuda(cudaGetLastError(), "resident_red_gather_kernel");
        }
        if (g_res_prof) {
            check_cuda(cudaStreamSynchronize(0), "sync red");
            const double dt = gemm_now() - _tk2;
            g_res_t[2] += dt; // kern (the gather kernels alone)
            g_kern_split[hp_bucket == 4 ? 1 : 2] += dt;
        }
    };

    // FORM-on-GPU fusion: run the pre-GEMM forming reductions into the res pool (src = op blocks), synced
    // before the GEMMs so the formed res blocks are ready as GEMM inputs (a_pool/b_pool=1). No-op if empty.
    run_reduction(d_res, resoff, pre_reds, /*hp_bucket=*/4, static_cast<int>(res_size.size()));

    // Order GEMMs by (color, shape) so equal (color, transA, transB, m, n, k, beta) runs are
    // contiguous AND colors ascend (cross-color beta=1 accumulation is then ordered/safe).
    const int N = static_cast<int>(gemms.size());
    auto key = [&](int i) {
        const ResidentGemm& g = gemms[i];
        return std::make_tuple(g.color, g.transA, g.transB, g.m, g.n, g.k, g.beta);
    };
    std::vector<int> ord(N);
    for (int i = 0; i < N; ++i)
        ord[i] = i;
    const double _hp_so = g_res_prof ? gemm_now() : 0.0;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return key(a) < key(b); });
    if (g_res_prof)
        g_hp[2] += gemm_now() - _hp_so;

    // Device pointer arrays (into the resident pools — many GEMMs may point at the same block: NO copy).
    const double _hp_pb = g_res_prof ? gemm_now() : 0.0;
    // Reused across calls (grow is called sequentially, one live GpuCompBs at a time — the same
    // single-threaded reuse model as the `hop` staging buffer above). Avoids re-allocating + value-
    // initializing these per call; every slot is overwritten below.
    static std::vector<const double*> hAp, hBp;
    static std::vector<double*> hCp;
    hAp.resize(N);
    hBp.resize(N);
    hCp.resize(N);
    auto pool_ptr = [&](int pool, int idx) -> const double* { return pool == 0 ? op_dptr[idx] : d_res + resoff[idx]; };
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
        check_cuda(cudaMemcpy(dAp, hAp.data(), N * sizeof(double*), cudaMemcpyHostToDevice), "H2D Aptr");
        check_cuda(cudaMemcpy(dBp, hBp.data(), N * sizeof(double*), cudaMemcpyHostToDevice), "H2D Bptr");
        check_cuda(cudaMemcpy(dCp, hCp.data(), N * sizeof(double*), cudaMemcpyHostToDevice), "H2D Cptr");
        if (g_res_prof)
            g_res_t[0] += gemm_now() - tp; // h2d (pointer arrays)
    }

    // One cublasDgemmBatched per (color, shape) run. cuBLAS column-major: row-major C(m,n)=op(A)·op(B)
    // is C^T(n,m)=op(B)·op(A) (operands swapped); packed ld = column count (A: transA?m:k, B: transB?k:n).
    const double one = 1.0;
    const double tg = g_res_prof ? gemm_now() : 0.0;
    for (int r0 = 0; r0 < N;) {
        int r1 = r0 + 1;
        while (r1 < N && key(ord[r1]) == key(ord[r0]))
            ++r1;
        const ResidentGemm& g = gemms[ord[r0]];
        const int Ac = g.transA ? g.m : g.k, Bc = g.transB ? g.k : g.n;
        const cublasOperation_t opA = g.transA ? CUBLAS_OP_T : CUBLAS_OP_N;
        const cublasOperation_t opB = g.transB ? CUBLAS_OP_T : CUBLAS_OP_N;
        const double beta = g.beta;
        check_cublas(cublasDgemmBatched(cublas_handle(),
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
    check_cuda(cudaStreamSynchronize(0), "executor gemm drain");
    if (g_res_prof)
        g_res_t[1] += gemm_now() - tg; // gemm (cuBLAS batched)

    if (reds.empty()) { // no reduction: download the res pool directly
        const double td = g_res_prof ? gemm_now() : 0.0;
        download_blocks(out, res_size, d_res, resoff); // direct per-block D2H (no host split, no hres buffer)
        if (g_res_prof)
            g_res_t[3] += gemm_now() - td; // d2h (out-split fused in — [HPSPLIT] out-split→0)
        return;
    }

    // keep_only DIRECT-TO-REGION fast path: when every keep entry is a whole-block (height-1)
    // copy of a distinct out block to a distinct region offset, run the reduction straight at
    // the region offsets (the region is pre-zeroed by the caller) and skip the d_out staging
    // pool entirely — the staging would DUPLICATE the whole region in VRAM (the comp-S ML²
    // region at a high-bond-dimension CN bond is tens of GB; region + staging was the n16
    // BD=6000 sweep-2 OOM). Bit-identical: 1:1 blocks, the same read-modify-write on zeroes.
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
        check_cuda(cudaMemset(d_out, 0, outtot * sizeof(double)), "memset out");
    run_reduction(d_out, outoff, reds, /*hp_bucket=*/5, static_cast<int>(out_size.size()));

    // Stash keep: ACCUMULATE selected output blocks (device) into the caller's persistent stash — no host
    // round-trip. keep[i] = {out_idx, keep_dev offset, height, src_pitch, dst_pitch}. Entries are GROUPED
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
        check_cuda(cudaMemcpy(dks, ks.data(), nk * sizeof(double*), cudaMemcpyHostToDevice), "H2D keep sptr");
        check_cuda(cudaMemcpy(dkm, gmeta.data(), gmeta.size() * sizeof(long), cudaMemcpyHostToDevice), "H2D keep meta");
        check_cuda(cudaMemcpy(dkw, gw.data(), gw.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D keep w");
        check_cuda(cudaMemcpy(dkc, kcpre.data(), kcpre.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D keep cpre");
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
            check_cuda(cudaGetLastError(), "keep_strided_gather_kernel");
        }
        // Ordering against the following work is the stream's job; sync only to time the bracket.
        if (g_res_prof) {
            check_cuda(cudaStreamSynchronize(0), "sync keep");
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
            check_cublas(cublasDaxpy(cublas_handle(), out_size[i], &one, d_out + outoff[i], 1, r.second, 1),
                         "route axpy");
            skip[i] = 1;
        }
    }
    const double td = g_res_prof ? gemm_now() : 0.0;
    download_blocks(out, out_size, d_out, outoff, skip.empty() ? nullptr : &skip);
    if (g_res_prof)
        g_res_t[3] += gemm_now() - td; // d2h (out-split fused in — [HPSPLIT] out-split→0)
}

} // namespace compop
