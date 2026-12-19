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

#include "compop/backend/transfer.hpp"

#include "compop/backend/gpu/internal.cuh"
#include "compop/backend/gpu/util.hpp"

#include "compop/backend/gpu/port.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

namespace compop {
namespace detail {

// Persistent staging for gpu_allreduce_host_region (process lifetime, like the executor pools):
// one device chunk buffer + one pinned host bounce. A per-call cudaMalloc/cudaFree synchronizes
// the device on every merge and a pageable cudaMemcpy is slower than pinned DMA;
// cached buffers + pinned DMA + OpenMP-parallel host<->pin copies avoid both. 64 Mi doubles
// (512 MiB) per side: large enough to amortize latency, small enough to hold for the process
// lifetime without denting the U/V VRAM budget.
constexpr std::size_t kHrChunk = std::size_t{64} << 20; // doubles
double* g_hr_dev = nullptr;                             // device chunk
double* g_hr_pin = nullptr;                             // pinned host bounce (nullptr → pageable fallback)
std::size_t g_hr_cap = 0;                               // doubles allocated (min(n, kHrChunk) grow-only)
void hr_ensure(std::size_t doubles) {
    const std::size_t want = std::min(doubles, kHrChunk);
    if (want <= g_hr_cap)
        return;
    if (g_hr_dev)
        check_gpu(gpu_free(g_hr_dev), "free host-region dev staging");
    if (g_hr_pin) {
        gpu_free_host(g_hr_pin);
        g_hr_pin = nullptr;
    }
    check_gpu(gpu_malloc(&g_hr_dev, want * sizeof(double), MemTag::Staging), "alloc host-region dev staging");
    if (gpu_malloc_host(&g_hr_pin, want * sizeof(double), MemTag::Staging) != cudaSuccess) {
        cudaGetLastError(); // pinned unavailable → copy straight from the caller's pageable buffer
        g_hr_pin = nullptr;
    }
    g_hr_cap = want;
}
// Threaded memcpy: a single-thread memcpy tops out well below the pinned-DMA rate, so it would
// gate the bounce. Slices of 8 MiB keep the parallel overhead negligible.
void hr_copy(double* dst, const double* src, std::size_t doubles) {
    const std::size_t slice = std::size_t{1} << 20; // doubles (8 MiB)
    const long nslice = static_cast<long>((doubles + slice - 1) / slice);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < nslice; ++i) {
        const std::size_t off = static_cast<std::size_t>(i) * slice;
        std::memcpy(dst + off, src + off, std::min(slice, doubles - off) * sizeof(double));
    }
}

} // namespace detail

using namespace detail;

// Contract in transfer.hpp: strided D2D gather (owned-output compaction of the P/Q forming).
void gpu_region_copy(double* dst, const double* src, const std::vector<std::array<long, 3>>& segs) {
    for (const std::array<long, 3>& s : segs)
        if (s[2] > 0)
            check_gpu(cudaMemcpy(dst + s[0],
                                 src + s[1],
                                 static_cast<std::size_t>(s[2]) * sizeof(double),
                                 cudaMemcpyDeviceToDevice),
                      "region compact D2D");
}

namespace {
// Batched segment copy: work unit = kCopyChunk consecutive doubles of one segment, located by
// binary search in the per-segment chunk prefix. desc = [dst_off | src_off | len] × nseg.
constexpr long kCopyChunk = 4096;
__global__ void region_copy_kernel(double* dst,
                                   const double* src,
                                   const long* desc,
                                   const long* cpre,
                                   int nseg,
                                   long nchunk) {
    for (long ch = blockIdx.x; ch < nchunk; ch += gridDim.x) {
        int lo = 0, hi = nseg - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (cpre[mid] <= ch)
                lo = mid;
            else
                hi = mid - 1;
        }
        const long e0 = (ch - cpre[lo]) * kCopyChunk;
        const long len = desc[2L * nseg + lo];
        const long e1 = e0 + kCopyChunk < len ? e0 + kCopyChunk : len;
        double* d = dst + desc[lo];
        const double* q = src + desc[static_cast<long>(nseg) + lo];
        for (long e = e0 + threadIdx.x; e < e1; e += blockDim.x)
            d[e] = q[e];
    }
}
} // namespace

// Contract in transfer.hpp.
void gpu_region_copy_batched(double* dst, const double* src, const std::vector<std::array<long, 3>>& segs) {
    std::vector<long> h;
    std::vector<long> cpre;
    const int n = static_cast<int>(segs.size());
    h.resize(3ul * n);
    cpre.resize(static_cast<std::size_t>(n) + 1);
    long nchunk = 0;
    for (int i = 0; i < n; ++i) {
        h[i] = segs[i][0];
        h[n + i] = segs[i][1];
        h[2ul * n + i] = segs[i][2];
        cpre[i] = nchunk;
        nchunk += (std::max(segs[i][2], 0L) + kCopyChunk - 1) / kCopyChunk;
    }
    cpre[n] = nchunk;
    if (nchunk == 0)
        return;
    long* d = static_cast<long*>(res_get(9, (h.size() + cpre.size()) * sizeof(long)));
    check_gpu(cudaMemcpy(d, h.data(), h.size() * sizeof(long), cudaMemcpyHostToDevice), "copy desc h2d");
    check_gpu(cudaMemcpy(d + h.size(), cpre.data(), cpre.size() * sizeof(long), cudaMemcpyHostToDevice),
              "copy prefix h2d");
    const int blocks = static_cast<int>(std::min<long>(nchunk, 65535));
    region_copy_kernel<<<blocks, 256>>>(dst, src, d, d + h.size(), n, nchunk);
    check_gpu(cudaGetLastError(), "region copy batched");
}

// Contract in transfer.hpp. The H2D mirror of gpu_region_download, sharing the cached pinned
// bounce: parallel copy-in per chunk + one DMA -- a pageable cudaMemcpy of the same stream is
// slower and blocks the calling thread.
void gpu_region_upload(double* dev, const double* host, std::size_t n) {
    if (n == 0)
        return;
    hr_ensure(n);
    if (!g_hr_pin) {
        check_gpu(cudaMemcpy(dev, host, n * sizeof(double), cudaMemcpyHostToDevice), "region upload (pageable)");
        return;
    }
    for (std::size_t o = 0; o < n; o += kHrChunk) {
        const std::size_t c = std::min(kHrChunk, n - o);
        hr_copy(g_hr_pin, host + o, c);
        check_gpu(cudaMemcpy(dev + o, g_hr_pin, c * sizeof(double), cudaMemcpyHostToDevice),
                  "region upload (pinned chunk)");
    }
}

// Plain H2D into a device region at an offset — the hydration's owner-slot fill.
void gpu_region_h2d(double* base, std::size_t off, const double* host, std::size_t n) {
    if (!n)
        return;
    check_gpu(cudaMemcpy(base + off, host, n * sizeof(double), cudaMemcpyHostToDevice), "H2D cd slot");
}

// Contract in transfer.hpp: cached zeroed device scratch (the per-bond matvec-S region — a fresh
// cudaMalloc/cudaFree pair per bond waits for the device each time; the cache needs one cudaMemset).
// Slab scratch slots for the region pipelines, one per slab that may be alive at once.
namespace {
double* g_region_scratch[kMaxInflight] = {};
std::size_t g_region_scratch_cap[kMaxInflight] = {};
} // namespace
int gpu_region_max_inflight() {
    return kMaxInflight;
}

// ---- Owned-key download lane ----------------------------------------------------------------
// The comp-S pipeline moves each slab's owned keys to the host after the slab's completion. Done
// synchronously between one completion's end and the next one's issue, that download is
// rank-dependent work on the critical path of every slab (each rank owns a different share of a
// slab), so the next collective is issued late by exactly the slowest rank's download. Here it is
// queued on its own lane into pinned staging and the host only rebuilds after the whole pipeline —
// per bond every rank owns the same share, so the deferred work carries no skew.
namespace {
cudaStream_t g_dl_stream = nullptr;
cudaEvent_t g_dl_done[kMaxInflight] = {};
cudaEvent_t g_dl_order = nullptr; // orders a download after everything queued on stream 0
double* g_stage = nullptr;        // pinned staging for the owned keys of one completion
std::size_t g_stage_cap = 0;      // doubles
void ensure_dl_stream() {
    if (g_dl_stream)
        return;
    check_gpu(cudaStreamCreateWithFlags(&g_dl_stream, cudaStreamNonBlocking), "create download lane");
    for (auto& e : g_dl_done)
        check_gpu(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "create download event");
    check_gpu(cudaEventCreateWithFlags(&g_dl_order, cudaEventDisableTiming), "create download order event");
}
} // namespace
double* gpu_pinned_stage(std::size_t doubles) {
    if (doubles <= g_stage_cap)
        return g_stage;
    if (g_stage)
        check_gpu(gpu_free_host(g_stage), "free pinned stage");
    g_stage = nullptr;
    g_stage_cap = 0;
    check_gpu(gpu_malloc_host(&g_stage, (doubles ? doubles : 1) * sizeof(double), MemTag::Staging),
              "alloc pinned stage");
    g_stage_cap = doubles;
    return g_stage;
}
std::size_t gpu_pinned_stage_bytes() {
    return g_stage_cap * sizeof(double);
}
namespace {
constexpr std::size_t kImageChunk = std::size_t{32} << 20; // doubles per pinned chunk of the spill image
std::vector<double*> g_image;
} // namespace
const std::vector<double*>* gpu_spill_chunks(std::size_t doubles) {
    const std::size_t need = (doubles + kImageChunk - 1) / kImageChunk;
    while (g_image.size() < need) {
        void* p = nullptr;
        if (gpu_malloc_host(&p, kImageChunk * sizeof(double), MemTag::Staging) != cudaSuccess) {
            cudaGetLastError(); // pinning failed: the caller falls back to pageable memory
            return nullptr;
        }
        g_image.push_back(static_cast<double*>(p));
    }
    return &g_image;
}
std::size_t gpu_spill_chunk_doubles() {
    return kImageChunk;
}
std::size_t gpu_spill_image_doubles() {
    return g_image.size() * kImageChunk;
}
void gpu_image_download(const std::vector<double*>& chunks,
                        std::size_t chunk,
                        bool pinned,
                        const double* dev,
                        std::size_t n) {
    for (std::size_t k = 0; k * chunk < n; ++k) {
        const std::size_t m = std::min(chunk, n - k * chunk);
        if (pinned)
            check_gpu(cudaMemcpy(chunks[k], dev + k * chunk, m * sizeof(double), cudaMemcpyDeviceToHost),
                      "D2H spill image");
        else
            gpu_region_download(chunks[k], dev + k * chunk, m);
    }
}
namespace {
cudaEvent_t g_img_done = nullptr; // the last image download
int g_img_device = 0;
} // namespace
void gpu_image_download_async(const std::vector<double*>& chunks, std::size_t chunk, const double* dev, std::size_t n) {
    ensure_dl_stream();
    if (!g_img_done)
        check_gpu(cudaEventCreateWithFlags(&g_img_done, cudaEventDisableTiming), "create image event");
    check_gpu(cudaGetDevice(&g_img_device), "image device");
    check_gpu(cudaEventRecord(g_dl_order, 0), "record stream-0 order");
    check_gpu(cudaStreamWaitEvent(g_dl_stream, g_dl_order, 0), "order image after stream 0");
    for (std::size_t k = 0; k * chunk < n; ++k) {
        const std::size_t m = std::min(chunk, n - k * chunk);
        check_gpu(cudaMemcpyAsync(chunks[k], dev + k * chunk, m * sizeof(double), cudaMemcpyDeviceToHost, g_dl_stream),
                  "async D2H spill image");
    }
    check_gpu(cudaEventRecord(g_img_done, g_dl_stream), "record image done");
}
void gpu_image_wait() {
    if (!g_img_done)
        return;
    int cur = 0;
    if (cudaGetDevice(&cur) == cudaSuccess && cur != g_img_device)
        check_gpu(cudaSetDevice(g_img_device), "image device");
    check_gpu(cudaEventSynchronize(g_img_done), "wait spill image");
}
void gpu_region_download_async(double* host_pinned, const double* dev, std::size_t n, int slot) {
    if (n == 0)
        return;
    ensure_dl_stream();
    // The lane is non-blocking, so it has no implicit ordering against the legacy stream — and a
    // slab completed by the blocking transports arrives through a pageable host-to-device copy on
    // that stream, which returns to the host before its DMA has landed. Fence the download behind
    // whatever stream 0 still holds, or it reads the slab mid-transfer.
    check_gpu(cudaEventRecord(g_dl_order, 0), "record stream-0 order");
    check_gpu(cudaStreamWaitEvent(g_dl_stream, g_dl_order, 0), "order download after stream 0");
    check_gpu(cudaMemcpyAsync(host_pinned, dev, n * sizeof(double), cudaMemcpyDeviceToHost, g_dl_stream),
              "async D2H owned keys");
    check_gpu(cudaEventRecord(g_dl_done[slot], g_dl_stream), "record download done");
}
void gpu_region_slot_reuse_fence(int slot) {
    if (!g_dl_stream)
        return; // nothing was ever queued from this slot
    // Stream 0 (the slab zeroing and the next forming) waits for the download that still reads
    // the slot; a fence on an event that was never recorded is a no-op.
    check_gpu(cudaStreamWaitEvent(0, g_dl_done[slot], 0), "fence slot reuse on download");
}
void gpu_region_download_drain() {
    if (g_dl_stream)
        check_gpu(cudaStreamSynchronize(g_dl_stream), "drain download lane");
}

// ---- Staged upload lane ------------------------------------------------------------------------
// Two pinned buffers on their own stream: the host fills one while the other's copy to the device
// is in flight, so a stream of many small host blocks reaches the device in large copies and the
// host never waits for a copy it does not need to reuse.
namespace {
constexpr std::size_t kUpStage = std::size_t{8} << 20; // doubles per buffer (64 MB)
double* g_up_buf[2] = {nullptr, nullptr};
cudaStream_t g_up_stream = nullptr;
cudaEvent_t g_up_done[2] = {};
cudaEvent_t g_up_order = nullptr;
void ensure_up() {
    if (g_up_stream)
        return;
    check_gpu(cudaStreamCreateWithFlags(&g_up_stream, cudaStreamNonBlocking), "create upload lane");
    for (int i = 0; i < 2; ++i) {
        check_gpu(gpu_malloc_host(&g_up_buf[i], kUpStage * sizeof(double), MemTag::Staging), "alloc upload stage");
        check_gpu(cudaEventCreateWithFlags(&g_up_done[i], cudaEventDisableTiming), "create upload event");
        check_gpu(cudaEventRecord(g_up_done[i], g_up_stream), "arm upload event");
    }
    check_gpu(cudaEventCreateWithFlags(&g_up_order, cudaEventDisableTiming), "create upload order event");
}
} // namespace
std::size_t gpu_upload_stage_doubles() {
    return kUpStage;
}
void gpu_upload_stage_begin() {
    ensure_up();
    // The destination region is set up on stream 0 (allocation, zeroing): the lane runs after it.
    check_gpu(cudaEventRecord(g_up_order, 0), "record upload order");
    check_gpu(cudaStreamWaitEvent(g_up_stream, g_up_order, 0), "order uploads after stream 0");
}
double* gpu_upload_stage(int i) {
    ensure_up();
    check_gpu(cudaEventSynchronize(g_up_done[i]), "wait upload stage");
    return g_up_buf[i];
}
void gpu_upload_stage_issue(int i, double* dev, std::size_t n) {
    if (n == 0)
        return;
    check_gpu(cudaMemcpyAsync(dev, g_up_buf[i], n * sizeof(double), cudaMemcpyHostToDevice, g_up_stream),
              "staged upload");
    check_gpu(cudaEventRecord(g_up_done[i], g_up_stream), "record staged upload");
}
void gpu_upload_stage_drain() {
    if (g_up_stream)
        check_gpu(cudaStreamSynchronize(g_up_stream), "drain upload lane");
}

namespace {
// The host side of a lane chunk: slices of 1 MiB, so every thread of the rank takes part in a
// 64 MB chunk.
void lane_copy(double* dst, const double* src, std::size_t doubles) {
    const std::size_t slice = std::size_t{1} << 17; // doubles
    const long nslice = static_cast<long>((doubles + slice - 1) / slice);
#pragma omp parallel for schedule(static) if (nslice > 1)
    for (long i = 0; i < nslice; ++i) {
        const std::size_t off = static_cast<std::size_t>(i) * slice;
        std::memcpy(dst + off, src + off, std::min(slice, doubles - off) * sizeof(double));
    }
}
} // namespace

// Contract in transfer.hpp: chunk k goes through lane buffer k % 2, so its copy overlaps the host
// copy of chunk k - 1.
void gpu_lane_download(double* host, const double* dev, std::size_t n) {
    if (n == 0)
        return;
    gpu_upload_stage_begin(); // after what stream 0 still writes into `dev`
    const auto issue = [&](std::size_t k) {
        const std::size_t off = k * kUpStage;
        const int i = static_cast<int>(k & 1);
        check_gpu(cudaEventSynchronize(g_up_done[i]), "wait lane buffer");
        check_gpu(cudaMemcpyAsync(g_up_buf[i],
                                  dev + off,
                                  std::min(kUpStage, n - off) * sizeof(double),
                                  cudaMemcpyDeviceToHost,
                                  g_up_stream),
                  "lane download");
        check_gpu(cudaEventRecord(g_up_done[i], g_up_stream), "record lane download");
    };
    const std::size_t nk = (n + kUpStage - 1) / kUpStage;
    issue(0);
    for (std::size_t k = 0; k < nk; ++k) {
        if (k + 1 < nk)
            issue(k + 1);
        const int i = static_cast<int>(k & 1);
        check_gpu(cudaEventSynchronize(g_up_done[i]), "wait lane download");
        const std::size_t off = k * kUpStage;
        lane_copy(host + off, g_up_buf[i], std::min(kUpStage, n - off));
    }
}

void gpu_lane_upload(void* dev, const void* host, std::size_t bytes) {
    if (bytes == 0)
        return;
    gpu_upload_stage_begin();
    const std::size_t cap = kUpStage * sizeof(double), nk = (bytes + cap - 1) / cap;
    for (std::size_t k = 0; k < nk; ++k) {
        const int i = static_cast<int>(k & 1);
        const std::size_t off = k * cap, n = std::min(cap, bytes - off);
        check_gpu(cudaEventSynchronize(g_up_done[i]), "wait lane buffer");
        // whole doubles through the parallel copy, a tail of fewer than eight bytes apart
        lane_copy(g_up_buf[i],
                  reinterpret_cast<const double*>(static_cast<const char*>(host) + off),
                  n / sizeof(double));
        if (n % sizeof(double))
            std::memcpy(reinterpret_cast<char*>(g_up_buf[i]) + n / sizeof(double) * sizeof(double),
                        static_cast<const char*>(host) + off + n / sizeof(double) * sizeof(double),
                        n % sizeof(double));
        check_gpu(cudaMemcpyAsync(static_cast<char*>(dev) + off, g_up_buf[i], n, cudaMemcpyHostToDevice, g_up_stream),
                  "lane upload");
        check_gpu(cudaEventRecord(g_up_done[i], g_up_stream), "record lane upload");
    }
    gpu_upload_stage_drain();
}

namespace {
double g_region_scratch_alloc_s = 0.0;
std::size_t g_region_scratch_hwm = 0; // largest slot request so far (doubles)
} // namespace
double gpu_region_scratch_alloc_seconds() {
    return g_region_scratch_alloc_s;
}
double* gpu_region_scratch_slot(std::size_t n, int slot) {
    double*& buf = g_region_scratch[slot];
    std::size_t& cap = g_region_scratch_cap[slot];
    if (n > cap) {
        const auto t0 = std::chrono::steady_clock::now();
        if (buf)
            check_gpu(gpu_free(buf), "free region scratch");
        buf = nullptr; // the cache is gone — keep the state consistent if the alloc throws
        cap = 0;
        // A new slot takes the largest slab this process has needed so far at once: cudaFree and
        // cudaMalloc wait for the whole device, and a slot grown step by step would re-allocate
        // inside the formings, where the asynchronous collectives and the cre/des hydration run.
        g_region_scratch_hwm = std::max(g_region_scratch_hwm, n);
        const std::size_t alloc_n = g_region_scratch_hwm;
        const std::size_t bytes = (alloc_n ? alloc_n : 1) * sizeof(double);
        const cudaError_t e = gpu_malloc(&buf, bytes, MemTag::RegionScratch);
        if (e != cudaSuccess) { // report the request against what the device had (as the res pool does)
            std::size_t fr = 0, tt = 0;
            cudaMemGetInfo(&fr, &tt);
            char msg[160];
            std::snprintf(msg,
                          sizeof msg,
                          "alloc region scratch (req=%.2fGB free=%.2fGB/%.2fGB)",
                          bytes / 1073741824.0,
                          fr / 1073741824.0,
                          tt / 1073741824.0);
            check_gpu(e, msg);
        }
        cap = alloc_n;
        g_region_scratch_alloc_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    if (n)
        check_gpu(cudaMemset(buf, 0, n * sizeof(double)), "zero region scratch");
    return buf;
}
double* gpu_region_scratch(std::size_t n) {
    return gpu_region_scratch_slot(n, 0);
}
std::size_t gpu_region_scratch_bytes() { // every slab slot + the stack-GEMM scratch
    std::size_t n = stack_scratch_doubles();
    for (int sl = 0; sl < kMaxInflight; ++sl)
        n += g_region_scratch_cap[sl];
    return n * sizeof(double);
}
std::size_t gpu_region_scratch_hwm_bytes() {
    return g_region_scratch_hwm * sizeof(double);
}
// Contract in transfer.hpp: drop the cached scratch when it exceeds keep_bytes (the CN-bond P/Q
// forming regions must not stay resident through the sweep).
void gpu_region_scratch_trim(std::size_t keep_bytes) {
    for (int sl = 0; sl < kMaxInflight; ++sl) {
        if (!g_region_scratch[sl] || g_region_scratch_cap[sl] * sizeof(double) <= keep_bytes)
            continue;
        check_gpu(gpu_free(g_region_scratch[sl]), "free region scratch (trim)");
        g_region_scratch[sl] = nullptr;
        g_region_scratch_cap[sl] = 0;
    }
}
std::size_t gpu_hr_staging_bytes() {
    return g_hr_cap * sizeof(double);
}

void gpu_region_zero(double* d, std::size_t n) {
    if (n)
        check_gpu(cudaMemset(d, 0, n * sizeof(double)), "zero region");
}

// The slots of gpu_tagged_scratch, by (tag, slot).
namespace {
struct TaggedSlot {
    double* p = nullptr;
    std::size_t cap = 0;
};
std::map<std::pair<int, int>, TaggedSlot> g_tagged;
} // namespace
double* gpu_tagged_scratch(MemTag tag, int slot, std::size_t n, bool zero) {
    TaggedSlot& s = g_tagged[{static_cast<int>(tag), slot}];
    if (n == 0 && !s.p)
        return nullptr;
    if (n > s.cap) {
        if (s.p)
            check_gpu(gpu_free(s.p), "free tagged scratch");
        s.p = nullptr;
        s.cap = 0;
        const std::size_t bytes = n * sizeof(double);
        const cudaError_t e = gpu_malloc(&s.p, bytes, tag);
        if (e != cudaSuccess) {
            std::size_t fr = 0, tt = 0;
            cudaMemGetInfo(&fr, &tt);
            char msg[192];
            std::snprintf(msg,
                          sizeof msg,
                          "alloc %s scratch (req=%.2fGB free=%.2fGB/%.2fGB)",
                          mem_tag_name(tag),
                          bytes / 1073741824.0,
                          fr / 1073741824.0,
                          tt / 1073741824.0);
            check_gpu(e, msg);
        }
        s.cap = n;
    }
    if (zero && n)
        check_gpu(cudaMemset(s.p, 0, n * sizeof(double)), "zero tagged scratch");
    return s.p;
}
void gpu_tagged_scratch_release(MemTag tag) {
    for (auto& [key, s] : g_tagged)
        if (key.first == static_cast<int>(tag) && s.p) {
            check_gpu(gpu_free(s.p), "free tagged scratch (release)");
            s.p = nullptr;
            s.cap = 0;
        }
}

// Contract in transfer.hpp: D2H of a device region (matvec-S device-region reduce download).
// Bounced through the cached pinned buffer when available: a pageable cudaMemcpy is internally
// staged and slower than pinned DMA + threaded copy-out — this download is the

// bulk of the region path's unpack bracket.
void gpu_region_download(double* host, const double* dev, std::size_t n) {
    if (n == 0)
        return;
    hr_ensure(n);
    if (!g_hr_pin) {
        check_gpu(cudaMemcpy(host, dev, n * sizeof(double), cudaMemcpyDeviceToHost), "D2H region download");
        return;
    }
    for (std::size_t off = 0; off < n; off += g_hr_cap) {
        const std::size_t m = std::min(g_hr_cap, n - off);
        check_gpu(cudaMemcpy(g_hr_pin, dev + off, m * sizeof(double), cudaMemcpyDeviceToHost), "D2H region download");
        hr_copy(host + off, g_hr_pin, m);
    }
}

namespace {
// Block i of the spec (offset, length, columns, then its start in `out`): its diagonal into out.
__global__ void diags_kernel(const double* base, const long* spec, int n, double* out) {
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const double* src = base + spec[4 * i];
        const long len = spec[4 * i + 1], cols = spec[4 * i + 2];
        double* dst = out + spec[4 * i + 3];
        for (long d = threadIdx.x; d < len; d += blockDim.x)
            dst[d] = src[d * (cols + 1)];
    }
}
} // namespace

void gpu_download_diags(const double* d_base, const std::vector<std::array<long, 3>>& spec, double* host) {
    if (spec.empty())
        return;
    std::vector<long> sp(spec.size() * 4);
    long total = 0;
    for (std::size_t i = 0; i < spec.size(); ++i) {
        sp[4 * i] = spec[i][0];
        sp[4 * i + 1] = spec[i][1];
        sp[4 * i + 2] = spec[i][2];
        sp[4 * i + 3] = total;
        total += spec[i][1];
    }
    if (total == 0)
        return;
    long* d_spec = static_cast<long*>(res_get(13, sp.size() * sizeof(long)));
    double* d_out = static_cast<double*>(res_get(18, static_cast<std::size_t>(total) * sizeof(double)));
    check_gpu(cudaMemcpy(d_spec, sp.data(), sp.size() * sizeof(long), cudaMemcpyHostToDevice), "H2D diag spec");
    const int n = static_cast<int>(spec.size());
    diags_kernel<<<std::min(n, 65535), 128>>>(d_base, d_spec, n, d_out);
    check_gpu(cudaGetLastError(), "diag gather launch");
    check_gpu(cudaMemcpy(host, d_out, static_cast<std::size_t>(total) * sizeof(double), cudaMemcpyDeviceToHost),
              "D2H diags");
}

namespace {
// d[e + ne·m] = base[m·stride + src[e0 + e]] for the rows [e0, e0 + ne) and every member m.
__global__ void
class_diag_gather_kernel(const double* base, long stride, long nm, const long* src, long e0, long ne, double* d) {
    const long n = ne * nm;
    for (long t = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; t < n;
         t += static_cast<long>(gridDim.x) * blockDim.x) {
        const long e = t % ne, m = t / ne;
        d[t] = base[m * stride + src[e0 + e]];
    }
}
} // namespace

void gpu_class_diag_gemm(const double* base,
                         long stride,
                         int nm,
                         const std::vector<long>& src,
                         const double* w,
                         int nk,
                         double* host) {
    const long E = static_cast<long>(src.size());
    if (E == 0 || nk == 0)
        return;
    if (nm == 0) {
        std::fill(host, host + E * nk, 0.0);
        return;
    }
    // rows per chunk: the gathered members, the weights and the result within 32M doubles
    const long room = (32L << 20) - static_cast<long>(nm) * nk;
    const long rows = std::max(1L, std::min(E, room / (static_cast<long>(nm) + nk)));
    long* d_src = static_cast<long*>(res_get(13, static_cast<std::size_t>(E) * sizeof(long)));
    double* d_buf = static_cast<double*>(
        res_get(9, (static_cast<std::size_t>(nm) * nk + static_cast<std::size_t>(rows) * (nm + nk)) * sizeof(double)));
    double* d_w = d_buf;
    double* d_d = d_w + static_cast<std::size_t>(nm) * nk;
    double* d_c = d_d + static_cast<std::size_t>(rows) * nm;
    check_gpu(cudaMemcpy(d_src, src.data(), static_cast<std::size_t>(E) * sizeof(long), cudaMemcpyHostToDevice),
              "H2D class diag offsets");
    check_gpu(cudaMemcpy(d_w, w, static_cast<std::size_t>(nm) * nk * sizeof(double), cudaMemcpyHostToDevice),
              "H2D class diag weights");
    const double one = 1.0, zero = 0.0;
    for (long e0 = 0; e0 < E; e0 += rows) {
        const long ne = std::min(rows, E - e0);
        const long n = ne * nm;
        const int grid = static_cast<int>(std::min<long>((n + 255) / 256, 65535));
        class_diag_gather_kernel<<<grid, 256>>>(base, stride, nm, d_src, e0, ne, d_d);
        check_gpu(cudaGetLastError(), "class diag gather launch");
        check_blas(cublasDgemm(blas_handle(),
                               CUBLAS_OP_N,
                               CUBLAS_OP_N,
                               static_cast<int>(ne),
                               nk,
                               nm,
                               &one,
                               d_d,
                               static_cast<int>(ne),
                               d_w,
                               nm,
                               &zero,
                               d_c,
                               static_cast<int>(ne)),
                   "cublasDgemm (class diag)");
        check_gpu(cudaMemcpy2D(host + e0,
                               static_cast<std::size_t>(E) * sizeof(double),
                               d_c,
                               static_cast<std::size_t>(ne) * sizeof(double),
                               static_cast<std::size_t>(ne) * sizeof(double),
                               static_cast<std::size_t>(nk),
                               cudaMemcpyDeviceToHost),
                  "D2H class diag");
    }
}

// One strided D2H: element i of the diagonal sits at dev_block[i*(cols+1)].
void gpu_download_diag(const double* dev_block, int len, int cols, double* host_diag) {
    if (len <= 0)
        return;
    check_gpu(cudaMemcpy2D(host_diag,
                           sizeof(double),
                           dev_block,
                           (static_cast<std::size_t>(cols) + 1) * sizeof(double),
                           sizeof(double),
                           len,
                           cudaMemcpyDeviceToHost),
              "D2H diag");
}

} // namespace compop
