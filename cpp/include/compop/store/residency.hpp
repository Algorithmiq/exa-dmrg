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

#include "compop/backend/memory.hpp"
#include "compop/store/operand.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

// Device residency of stored operators: the per-bond context, the run's cre/des and A/B regions,
// and the park policy of the grow source.

namespace compop {

// Per-bond device-resident operator context: the bond's stored operator blocks
// uploaded once to a resident device buffer, then shared by the matvec and the grow (one upload/bond
// instead of each re-uploading). add() registers the distinct blocks (deduplicated by operand id; a
// block resident in the parent chain or a region is not uploaded again) and records where each lands,
// and the bulk upload happens at the first read;
// gpu_resident_batched_gemm(..., ctx) references a ctx block instead of re-uploading it (blocks not in
// the ctx — e.g. derived/transformed ones — still upload to the op pool).
// reset() starts a new bond (the device buffer is pooled/reused). Non-copyable. No-op without CUDA.
class GpuBondCtx {
public:
    GpuBondCtx();
    ~GpuBondCtx();
    GpuBondCtx(const GpuBondCtx&) = delete;
    GpuBondCtx& operator=(const GpuBondCtx&) = delete;
    // Empties the registry for a new bond; the device buffer is kept.
    void reset();
    // Register blocks for upload under their ids (a block without an id throws).
    void add(const std::vector<OperandHandle>& blocks);
    void ensure_uploaded() const; // force the lazy bulk H2D now (so it is timed as transfer, not host-prep)
    // The device address of a block resident here, in the parent chain or a region (else nullptr),
    // and whether that slot holds it transposed (the adjoint view, register_resident).
    const double* device(const OperandHandle& h, bool* transposed = nullptr) const;
    bool has(const OperandHandle& h) const; // resident here or in the parent chain (no finalize/upload)
    double* resident_base() const;          // raw device buffer (alloc_resident target; keep_dev for the executor)
    std::size_t resident_bytes() const;     // allocated device stash size (VRAM accounting; 0 without CUDA)

    // Device-resident stash mode (no host concat/H2D): instead of uploading host blocks, the ctx
    // owns a device buffer that a producer fills in place (the grow's executor accumulates its projected
    // A,B outputs into it). alloc_resident sizes+zeros the buffer and clears the registry; stash_buffer()
    // hands it to the producer; register_resident maps a block id → its offset (doubles) so device()
    // resolves it. The P,Q forming and the next grow read the A,B there.
    void alloc_resident(std::size_t doubles);
    double* stash_buffer();
    // adjoint: the slot also serves the adjoint view of its operator, transposed. The hydrated
    // cre/des region holds cre only and resolves each des key to its cre slot (des = creᵀ, the
    // grow's own invariant), which removes half of that per-bond ~4·K·M² region — the largest
    // device allocation that does not shrink with the rank count. Consumers resolve stored operators
    // through one point per executor and XOR their per-operand transpose flag there.
    void register_resident(const OperandId& id, std::size_t offset_doubles, bool adjoint = false);

    // Cross-bond chaining: chain a parent ctx = the predecessor block's resident stash. add()
    // then skips blocks already resident in the parent (no re-upload) and device() falls back to it, so the
    // grow's projection references the predecessor's device-resident A,B instead of re-staging+re-uploading
    // them. empty() reports whether this ctx registered any resident block (⇒ a valid source for the next bond).
    void set_parent(const GpuBondCtx* p);
    // Install/clear this ctx as the run's last-resort resolution context (the distributed cre/des
    // region — see compop_cd_ctx_set). Static: affects every chain's fallback.
    static void set_cd(GpuBondCtx* ctx);
    static const double* cd_lookup(const OperandHandle& h, bool* transposed = nullptr); // see compop_cd_lookup
    // The frozen-side A/B region: see compop_ab_ctx_set. Same static-fallback mechanics as set_cd.
    static void set_ab(GpuBondCtx* ctx);
    static const double* ab_lookup(const OperandHandle& h, bool* transposed = nullptr); // see compop_ab_lookup
    bool empty() const;
    void release_buffer(); // free the device stash entirely (VRAM back to the pool for the matvec's U/V)
    // Park the device buffer in host memory (its device memory freed, its registry kept) and bring it
    // back (the host copy is freed then): a resident set nothing reads for a while — the grow source
    // while the Davidson runs — leaves the device meanwhile. Reading a parked context throws; has()
    // still answers.
    void park();
    void unpark();
    bool parked() const;
    bool has_own(const OperandHandle& h) const; // resident in this context (no parent chain)
    // The memory-ledger tag of the device buffer (BondCtx unless set); set before it is allocated.
    void set_mem_tag(MemTag tag);

private:
    struct Impl;
    Impl* impl_;
};

struct CdStreamState; // the streamed cre/des layout (store/renorm_block.cpp)
struct SPanelSink;    // the comp-S keys a bond holds as panels (algebra/dotblocks.hpp)

// The device residency of one run: the regions every context chain falls through to (the cre/des
// region and the frozen side's A/B window), the streamed cre/des layout, the pending region
// hydration and the grow source the solve may park. Each run holds its own (RunContext::res), so
// nothing of a run's residency outlives it; outside a run a process-wide one serves.
struct Residency {
    // the cre/des region (compop_cd_ctx_set)
    GpuBondCtx* cd = nullptr;
    // the frozen side's A/B window (compop_ab_ctx_set)
    GpuBondCtx* ab = nullptr;
    // the grow source the solve may park (compop_park_stash_set)
    GpuBondCtx* park_stash = nullptr;
    // the plan's decision to park it (compop_park_plan)
    bool park_planned = false;
    // a region reduction of compop_hydrate_cd_device is in flight (compop_hydrate_cd_wait)
    bool cd_pending = false;
    // the streamed cre/des layout
    std::unique_ptr<CdStreamState> cds;
    // the comp-S keys the bond being built holds as the panels of its row boxes (null: none)
    SPanelSink* s_panels = nullptr;
    Residency();
    ~Residency();
    Residency(const Residency&) = delete;
    Residency& operator=(const Residency&) = delete;
};
// The residency of the run in progress (the process-wide one outside a run).
Residency& compop_residency();

// Distributed cre/des device region: the per-bond last-resort resolution context — every
// GpuBondCtx chain falls through to it, so the region needs no per-call-site wiring. Set once by
// the sweep driver (nullptr clears). The region itself is an ordinary GpuBondCtx filled via
// alloc_resident + gpu_region_h2d + a region all-reduce and keyed by the cre block ids
// (register_resident); a des key resolves as the transpose of its cre slot.
void compop_cd_ctx_set(GpuBondCtx* ctx); // implemented as GpuBondCtx::set_cd

// Direct lookup in the run's cd region (nullptr on miss / when unset) — the fallback for
// resolution sites that run without a per-bond ctx object.
const double* compop_cd_lookup(const OperandHandle& h, bool* transposed = nullptr);

// Streamed region (renorm_block.cpp, compop_cd_prepare): the layout is kept but not resident. A key of the
// layout reports its offset and length in the cre prefix and whether it reads its slot transposed.
bool compop_cd_stream_active();
bool compop_cd_stream_served(); // the stream ran for this bond: the grow's need region is installed
bool compop_cd_stream_slot(const OperandHandle& h, std::size_t* off, std::size_t* n, bool* transposed);
// The block of h's slot (0 or 1, the order of compop_cd_prepare's blocks) and the sectors of its stored cre block's
// rows and columns.
bool compop_cd_stream_slot_sectors(const OperandHandle& h, int* blk, int* bra, int* ket);
// The rows of each sector of block blk of the kept layout (empty without one).
std::vector<int> compop_cd_stream_sec_rows(int blk);

// What a kept layout will occupy while it streams: one slice, the grow's need region and what
// compop_cd_stream_set_extra adds (0 otherwise).
std::size_t compop_cd_stream_reserve_bytes();
// The device bytes the bond's matvec holds beside the stream while it streams (the fine forming's rows and its
// exchange buffers); the bond's next plan sets it again.
void compop_cd_stream_set_extra(std::size_t bytes);

// One slice of the streamed region on the device: per cre slot it holds, in ascending cre-prefix
// offset, the slot's device address.
struct CdSlice {
    std::vector<std::pair<std::size_t, const double*>> slots;
    // The device address of the slot at cre-prefix offset off, nullptr when the slice lacks it.
    const double* find(std::size_t off) const;
};

// Fill the region slice by slice (≤ budget doubles each, cut at slot ends) and hand every slice to
// visit. `reads` are the cre-prefix offsets of the slots the caller reads whole, `form_reads` those its
// forming reads (a formed block of the matvec by cells reads only the rows of its cells); the grow's
// need region is filled on the way. With cd_gather each rank receives only the cre operators it or the
// grow reads: the ones many ranks read by an all-gather (with cd_windows under the matvec by cells,
// only the rows and columns of the column's cells, by an all-gather in the column), the others whole
// from their owners; otherwise every slice is the whole cre prefix [lo, hi), completed by an
// all-reduce. Collective: every rank runs it with the same budget.
void compop_cd_stream_run(std::size_t budget,
                          const std::vector<std::size_t>& reads,
                          const std::vector<std::size_t>& form_reads,
                          const std::function<void(const CdSlice&)>& visit);

// Second fallback region of the run, same contract as the cre/des pair above: the frozen
// solve block's owned A/B, streamed disk->device per bond (the host store keeps its stubs).
// Every GpuBondCtx chain falls through to it, so consumers need no per-call-site wiring.
void compop_ab_ctx_set(GpuBondCtx* ctx);
const double* compop_ab_lookup(const OperandHandle& h, bool* transposed = nullptr);

// The installed cre/des region as an object: the matvec's deferred release (the Davidson-phase
// VRAM handback, COMPOP_CD_RELEASE) and the grow's re-hydration need its owner, emptiness
// and size. All rank-uniform by construction (the region layout is).
GpuBondCtx* compop_cd_ctx_get();
bool compop_cd_region_empty();
std::size_t compop_cd_region_bytes();
void compop_cd_region_release();

// The installed A/B region's size and its release (the matvec hands it to the Davidson when none
// of the bond's operands lives there).
std::size_t compop_ab_region_bytes();
void compop_ab_region_release();

// The grow source the next grow will read (the device stash of the block being grown), installed by
// the driver for the bond's solve: the matvec parks it when none of its operands lives there, and the
// driver brings it back before the grow. nullptr = none.
void compop_park_stash_set(GpuBondCtx* ctx);
GpuBondCtx* compop_park_stash_get();

// The plan's decision to park the installed stash for this bond's solve (the executor parks it only
// when planned, so the U/V budget and the device agree). A parked copy lives in ordinary host memory
// for the solve (backend/device.hpp compop_park_fits).
void compop_park_plan(bool park);
bool compop_park_planned();

} // namespace compop
