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

#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "compop/backend/memory.hpp"

// Host-device and device-device transfers of regions: copies, the pinned download and upload
// lanes, and the cached slab scratch.

namespace compop {

// Depth bound of the region pipelines (slab scratch slots and collective tickets alike).
int gpu_region_max_inflight();

// Owned-key download lane (see transfer.cu): pinned staging (grow-only), an asynchronous D2H
// from a slab slot tagged with that slot, a stream-0 fence before the slot is written again, and
// a drain before the host reads the staging.
double* gpu_pinned_stage(std::size_t doubles);
std::size_t gpu_pinned_stage_bytes();
// The pinned chunks (gpu_spill_chunk_doubles() each) of the A/B spill image, at least `doubles` in all: a pool
// that only grows, so a run pins its largest image once; nullptr without a device or when pinning fails.
const std::vector<double*>* gpu_spill_chunks(std::size_t doubles);
std::size_t gpu_spill_chunk_doubles();
// The doubles the pinned chunks of the spill image hold so far.
std::size_t gpu_spill_image_doubles();
// n doubles from the device into host chunks of `chunk` doubles each: one copy per chunk when they are
// pinned, else through the bounce.
void gpu_image_download(const std::vector<double*>& chunks,
                        std::size_t chunk,
                        bool pinned,
                        const double* dev,
                        std::size_t n);
// The same into pinned chunks, queued on the download lane behind the work queued so far; gpu_image_wait waits for
// it (from any thread).
void gpu_image_download_async(const std::vector<double*>& chunks, std::size_t chunk, const double* dev, std::size_t n);
void gpu_image_wait();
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
// A large device-to-host copy through the upload lane's two pinned buffers, the host side copied
// by all threads: no device staging and no pinned memory beyond the lane's. Returns once the copy
// has landed.
void gpu_lane_download(double* host, const double* dev, std::size_t n);
// The other way: a large host-to-device copy of `bytes` through the same two pinned buffers, the host
// side copied by all threads while the previous buffer goes up. Returns once the copy has landed.
void gpu_lane_upload(void* dev, const void* host, std::size_t bytes);

// Device-to-device gather: for each {dst_off, src_off, len} copy len doubles src+src_off →
// dst+dst_off. Compacts this rank's owned P/Q output blocks out of the full reduced forming
// region into a smaller resident region (owned-only residency → VRAM/np in the matvec).
void gpu_region_copy(double* dst, const double* src, const std::vector<std::array<long, 3>>& segs);
// The same copies in one kernel launch, for many short segments (the 2D P/Q forming's stacks,
// pieces and placements).
void gpu_region_copy_batched(double* dst, const double* src, const std::vector<std::array<long, 3>>& segs);

// Plain D2H copy of a device region (n doubles) into a host buffer — the matvec-S device-region
// reduce downloads the reduced full S back to host DotOps. No-op / caller-zeroed without CUDA.
void gpu_region_download(double* host, const double* dev, std::size_t n);

// The H2D mirror of gpu_region_download: host -> cached pinned bounce (parallel copy-in) -> one
// DMA per chunk into a resident region; pageable direct when pinning is unavailable.
void gpu_region_upload(double* dev, const double* host, std::size_t n);

// Cached, zeroed device scratch region of n doubles (process lifetime, grow-only — like the
// executor pools). The matvec-S region reduce needs a fresh zeroed region every bond; a per-call
// cudaMalloc/cudaFree pair waits for the device each time — the cached buffer reduces
// that to one cudaMemset. Contents are invalidated by the next call. Throws without CUDA.
double* gpu_region_scratch(std::size_t n);

// Same cache, two independent slots (the compS slab pipeline's ping-pong: slab k+1 forms into
// one while slab k reduces out of the other). Slot 0 is gpu_region_scratch's buffer.
double* gpu_region_scratch_slot(std::size_t n, int slot);

// Host seconds spent (re)allocating the region scratch slots so far (cudaFree + cudaMalloc, which
// wait for the device to drain).
double gpu_region_scratch_alloc_seconds();

// Release the cached region scratch when it grew past keep_bytes (0 = always release). The cache
// avoids a per-bond cudaMalloc for the comp-S regions — but the P/Q forming regions at a CN bond
// can be much larger than the rest of the bond's device memory, and retaining that starves the
// matvec/Davidson of VRAM. Callers trim right after the monster use; a later
// small region simply re-allocates.
void gpu_region_scratch_trim(std::size_t keep_bytes);

// Zero n device doubles at d (in the default stream's order).
void gpu_region_zero(double* d, std::size_t n);

// A cached device scratch of n doubles booked under `tag`, one per (tag, slot), grow-only like the
// region scratch slots; zeroed when `zero`. Contents are invalidated by the next call on the slot.
// nullptr for n = 0 on a slot that holds nothing yet.
double* gpu_tagged_scratch(MemTag tag, int slot, std::size_t n, bool zero);
// Free every scratch slot of `tag`.
void gpu_tagged_scratch_release(MemTag tag);

// VRAM accounting (0 without CUDA): the process-lifetime forming scratch (gpu_region_scratch) and
// the host-collective staging buffer. Both live outside the executor pool, so the [vram] pool-peak
// misses them — the per-bond [vram2] breakdown reports them to attribute the non-pool footprint.
std::size_t gpu_region_scratch_bytes();
// The size a region scratch slot takes when it is allocated: the largest request so far (bytes).
std::size_t gpu_region_scratch_hwm_bytes();
std::size_t gpu_hr_staging_bytes();

// Strided D2H of a square device block's diagonal (len doubles) — the Q diag for the shells.
void gpu_download_diag(const double* dev_block, int len, int cols, double* host_diag);
// The diagonals of many device blocks in one gather and one D2H: block i starts at d_base +
// spec[i][0], its diagonal has spec[i][1] elements and its rows have spec[i][2] columns; the
// diagonals land one after the other in `host`.
void gpu_download_diags(const double* d_base, const std::vector<std::array<long, 3>>& spec, double* host);

// The diagonals of weighted member sums of a stacked class, C = D · W: D[e, m] is element e of the
// members' diagonals (member m at base + m · stride, element e at src[e]), W (nm × nk, column-major)
// the weights of the nk columns. C (E × nk, column-major, E = src.size()) lands in `host`.
void gpu_class_diag_gemm(const double* base,
                         long stride,
                         int nm,
                         const std::vector<long>& src,
                         const double* w,
                         int nk,
                         double* host);

// Plain H2D into a device region at an offset (doubles) — the hydration's owner-slot fill.
void gpu_region_h2d(double* base, std::size_t off, const double* host, std::size_t n);

} // namespace compop
