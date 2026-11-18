#pragma once

#include "compop/backend/memory.hpp"
#include "compop/store/operand.hpp"

#include <cstddef>
#include <functional>
#include <vector>

// Device residency of stored operators: the per-bond context, the process-wide cre/des and A/B
// regions, and the park policy of the grow source.

namespace compop {

// Where the keys of host buffers that die or leave their operator are purged from the registries.
enum class PurgeSite : signed char {
    StubForeign,     // bs_to_stub: a foreign operator drops its values
    HostHydrate,     // a host cre/des window replaces its stubs
    SpillAb,         // the A/B spill moves the payloads out of the block
    LoadAb,          // the A/B spill read-back replaces the stubs
    FreeL,           // out of core: an L block leaves memory
    FreeR,           // out of core: an R block leaves memory
    SweepOverwrite,  // the sweep's grow overwrites the previous sweep's block
    WarmupOverwrite, // the warm-up overwrites a trial block
};
constexpr int kPurgeSites = 8;
const char* purge_site_name(PurgeSite s);

// Per-bond device-resident operator context (paper Fig. 1c): the bond's stored qop blocks
// uploaded ONCE to a resident device buffer, then SHARED by the matvec and the grow (one upload/bond
// instead of each re-uploading). add() bulk-copies the distinct blocks (deduped by host data ptr) and
// records host-ptr → device-ptr; gpu_resident_batched_gemm(..., ctx) references a ctx block instead of
// re-uploading it (blocks not in the ctx — e.g. derived/transformed ones — still upload to the op pool).
// reset() starts a new bond (the device buffer is pooled/reused). Non-copyable. No-op without CUDA.
class GpuBondCtx {
public:
    GpuBondCtx();
    ~GpuBondCtx();
    GpuBondCtx(const GpuBondCtx&) = delete;
    GpuBondCtx& operator=(const GpuBondCtx&) = delete;
    void reset();
    // Register blocks for upload, keyed by their host buffer and their id.
    void add(const std::vector<OperandHandle>& blocks);
    void add(const std::vector<const double*>& blocks, const std::vector<int>& sizes); // anonymous blocks
    void ensure_uploaded() const; // force the lazy bulk H2D now (so it is timed as transfer, not host-prep)
    // The device address of a block resident here, in the parent chain or a region (else nullptr),
    // and whether that slot holds it TRANSPOSED (register_resident).
    const double* device(const OperandHandle& h, bool* transposed = nullptr) const;
    bool has(const OperandHandle& h) const; // resident here or in the parent chain (no finalize/upload)
    double* resident_base() const;          // raw device buffer (alloc_resident target; keep_dev for the executor)
    std::size_t resident_bytes() const;     // allocated device stash size (VRAM accounting; 0 without CUDA)

    // Device-RESIDENT stash mode (no host concat/H2D): instead of uploading host blocks, the ctx
    // owns a device buffer that a producer fills IN PLACE (e.g. the grow's fap executor D2D-accumulates the
    // just-formed A,B outputs into it). alloc_resident sizes+zeros the buffer; stash_buffer() hands it to the
    // producer; register_resident maps a host block ptr → its offset (doubles) so device() resolves it. This
    // keeps the formed A,B on the GPU for the complementary P,Q forming instead of the GPU→host→GPU round-trip.
    void alloc_resident(std::size_t doubles);
    double* stash_buffer();
    // transposed: the device copy holds the TRANSPOSE of the named host block. The hydrated
    // cre/des region registers each des key on its cre slot (des = creᵀ, the grow's own
    // invariant), which removes half of that per-bond ~4·K·M² region — the largest device
    // allocation that does NOT shrink with the rank count. Consumers resolve stored operators
    // through one point per executor and XOR their per-operand transpose flag there.
    void register_resident(const double* host,
                           const OperandId& id,
                           std::size_t offset_doubles,
                           bool transposed = false);
    void register_resident(const double* host, std::size_t offset_doubles, bool transposed = false); // anonymous

    // Cross-bond chaining: chain a PARENT ctx = the predecessor block's resident stash. add()
    // then skips blocks already resident in the parent (no re-upload) and device() falls back to it, so the
    // grow's projection REFERENCES the predecessor's device-resident A,B instead of re-staging+re-uploading
    // them. empty() reports whether this ctx registered any resident block (⇒ a valid source for the next bond).
    void set_parent(const GpuBondCtx* p);
    // Install/clear this ctx as the process-wide last-resort resolution context (the distributed
    // cre/des region — see compop_cd_ctx_set). Static: affects every chain's fallback.
    static void set_cd(GpuBondCtx* ctx);
    static const double* cd_lookup(const OperandHandle& h, bool* transposed = nullptr); // see compop_cd_lookup
    // The frozen-side A/B region â see compop_ab_ctx_set. Same static-fallback mechanics as set_cd.
    static void set_ab(GpuBondCtx* ctx);
    static const double* ab_lookup(const OperandHandle& h, bool* transposed = nullptr); // see compop_ab_lookup
    // Scrub dying host keys from EVERY live ctx registry (see compop_gpu_purge_host_keys).
    static void purge_host_keys(const std::vector<const double*>& keys, PurgeSite site);
    bool empty() const;
    void release_buffer(); // free the device stash entirely (VRAM back to the pool for the matvec's U/V)
    // Park the device buffer in host memory (its device memory freed, its registry kept) and bring it
    // back (the host copy is freed then): a resident set nothing reads for a while — the grow source
    // while the Davidson runs — leaves the device meanwhile. Reading a parked context throws; has()
    // still answers.
    void park();
    void unpark();
    bool parked() const;
    bool has_own(const OperandHandle& h) const; // resident in THIS context (no parent chain)
    // The memory-ledger tag of the device buffer (BondCtx unless set); set before it is allocated.
    void set_mem_tag(MemTag tag);

private:
    struct Impl;
    Impl* impl_;
};

// Distributed cre/des device region: the per-bond LAST-RESORT resolution context — every
// GpuBondCtx chain falls through to it, so the region needs no per-call-site wiring. Set once by
// the sweep driver (nullptr clears). The region itself is an ordinary GpuBondCtx filled via
// alloc_resident + gpu_region_h2d + a region all-reduce and keyed by the STUB block pointers
// (register_resident); a des key resolves as the transpose of its cre slot.
void compop_cd_ctx_set(GpuBondCtx* ctx); // implemented as GpuBondCtx::set_cd (friend access)

// Direct lookup in the process-wide cd region (nullptr on miss / when unset) — the fallback for
// resolution sites that run WITHOUT a per-bond ctx object.
const double* compop_cd_lookup(const OperandHandle& h, bool* transposed = nullptr);

// Streamed region (renorm_block.cpp, compop_cd_prepare): the layout is kept but not resident. A key of the
// layout reports its offset and length in the cre prefix and whether it reads its slot transposed.
bool compop_cd_stream_active();
bool compop_cd_stream_served(); // the stream ran for this bond: the grow's need region is installed
bool compop_cd_stream_slot(const OperandHandle& h, std::size_t* off, std::size_t* n, bool* transposed);

// What a kept layout will occupy while it streams: one slice and the grow's need region (0 otherwise).
std::size_t compop_cd_stream_reserve_bytes();

// Fill the region slice by slice (≤ budget doubles each, cut at slot ends) and hand every slice to
// visit(dev, lo, hi): dev holds the cre prefix [lo, hi). Fills the grow's need region on the way.
// Collective: every rank runs it with the same budget.
void compop_cd_stream_run(std::size_t budget,
                          const std::function<void(const double*, std::size_t, std::size_t)>& visit);

// Second process-wide fallback region, same contract as the cre/des pair above: the frozen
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

// Scrub dying host keys from EVERY live ctx registry (resolution maps and pending uploads). All
// registries key device residency by host block pointers, so any producer of dying block data —
// block frees, stubbing, hydration value swaps — must purge, or a recycled heap address can
// false-hit a stale entry and silently resolve to another operator's values. Each registry also
// holds the ids of its blocks: a purged key's id moves to the registry's ghost set, tagged with
// the site.
void compop_gpu_purge_host_keys(const std::vector<const double*>& keys, PurgeSite site);

// COMPOP_RESID_CHECK: lookups resolve by pointer and by id and compare the two (1: a mismatch aborts,
// 2: it is counted); each rank reports the counts at exit. flat: one lookup outside the contexts
// (the streamed cre/des layout), its slot by pointer and by id (-1: none) and whether the pointer's
// slot is a named one.
bool compop_resid_check_on();
void compop_resid_check_flat(const OperandHandle& h, long ptr_slot, long id_slot, bool ptr_named);
// One stacked comp-S GEMM: whether its columns, in device-address order, are out of id order.
void compop_resid_check_order(bool reordered);

} // namespace compop
