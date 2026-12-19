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

#include "compop/matvec/budget.hpp"

#include <algorithm>
#include <cstdio>

#include "compop/backend/device.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/memory/capacity.hpp"
#include "compop/memory/query.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

MatvecMemory matvec_memory(bool tight) {
    MatvecMemory m;
    m.clean_free = mem_device_baseline();
    m.free_now = tight ? mem_device_free() : 0;
    m.external = gpu_bs_external_resident_bytes();
    m.ab_region = compop_ab_region_bytes();
    if (GpuBondCtx* st = compop_park_stash_get();
        st && compop_cfg().stash_park != 0 && st->resident_bytes() > 0 && mem_park_fits(st->resident_bytes()))
        m.stash = st->resident_bytes();
    m.cd = cd_region_fate();
    m.cd_streamed = compop_cd_stream_active();
    m.dop_slot = gpu_bs_dop_slot_doubles();
    return m;
}

std::size_t adaptive_uv_budget_doubles(std::size_t reserve_doubles, std::size_t clean_free_bytes) {
    const std::size_t freeB = clean_free_bytes;
    if (freeB == 0)
        return 0; // no device → the caller keeps the fixed floor
    // Headroom on top of the caller's reserve: library workspaces, descriptor buffers and
    // allocator fragmentation. The caller's reserve names the resident buffers explicitly (d_op
    // slot, Davidson subspace, Ψ/σ, the out-of-pool ledger), so this is a fragmentation cushion,
    // not a stand-in for unknown consumers — a fraction of the card with a floor for small cards.
    const std::size_t cushion = std::max<std::size_t>(freeB / 16, std::size_t{2} << 30);
    const std::size_t reserve_b = reserve_doubles * sizeof(double) + cushion;
    if (reserve_b >= freeB)
        return 0; // d_op + Ψ/σ ~ fills the card → floor U/V; the executor picks plain or managed
    return (freeB - reserve_b) / 2 / sizeof(double);
}

PlanBudget plan_budget(const OperandCensus& c,
                       const MatvecMemory& m,
                       long total_psi,
                       long total_sig,
                       const PlanRequest& r) {
    PlanBudget b;
    std::size_t up_doubles = c.up_doubles, ref_doubles = c.ref_doubles;
    std::size_t ext = m.external;
    const std::size_t cols = static_cast<std::size_t>(r.cols < 1 ? 1 : r.cols);
    const std::size_t psi_sig = (static_cast<std::size_t>(total_psi) + static_cast<std::size_t>(total_sig)) * cols;
    // Davidson reserve: the device Davidson holds V/W (2 × maxdim × n) next to d_op + U/V.
    // Without it the adaptive budget hands all remaining VRAM to U/V and the device Davidson
    // falls back to the host at exactly the most expensive bonds.
    // Reserved for a working subspace, not the full cap: the full cap at plan time puts a
    // 2·maxdim·psi hole into the residency arithmetic and flips the formed set to rolling at
    // exactly the expensive bonds. The runtime Davidson clamps its subspace to the real free VRAM
    // (and releases the cre/des region first when even the minimum does not fit), so the plan only
    // needs room for the subspace it will actually get.
    const int dav_rsv_dim =
        compop_cfg().dav_reserve_dim > 0
            ? std::min(r.dav_maxdim,
                       std::max(compop_cfg().dav_reserve_dim, r.roots > 1 ? dav_min_subspace(r.roots) : 0))
        : compop_cfg().dav_reserve_dim < 0 ? std::min(r.dav_maxdim, dav_min_subspace(r.roots))
                                           : r.dav_maxdim;
    // Exactly what the device space's fit rule demands for dav_rsv_dim (one shared formula:
    // sliced V/W + work vectors + the full pair the matvec needs + the library margin).
    const std::size_t dav_reserve =
        r.device_davidson
            ? dav_working_bytes(dav_rsv_dim, static_cast<int>(total_psi), r.ranks, r.roots, static_cast<int>(cols))
                  / sizeof(double)
            : 0;
    // Rolling window budget (doubles).
    long fb = 128L << 20;
    if (compop_cfg().form_chunk_doubles > 0)
        fb = compop_cfg().form_chunk_doubles;
    // The A/B region's fate, as the executor will decide it (same rule): released before the
    // solve when nothing of this plan lives there — then it leaves the resident ledger now, so the
    // budget below hands its VRAM to U/V and the formed set.
    if (!c.ab_used && compop_cfg().ab_release != 0 && m.ab_region)
        ext = ext > m.ab_region ? ext - m.ab_region : 0;
    // The grow source the executor parks for the solve when nothing of this plan lives in it, the host can hold
    // it and its room is needed: beside it the formed set would not stay resident, or U/V would get less than the
    // largest chunk (or the solve runs tight). Then it leaves the ledger the same way; the decision is recorded
    // for the executor. Parked without need it only costs its trip to the host and back.
    constexpr long kMaxChunkDoubles = 1L << 30;
    if (m.stash > 0 && !c.stash_used) {
        const std::size_t cf = m.clean_free;
        const std::size_t op_doubles = up_doubles + c.formed_doubles;
        const std::size_t fixed_b = (op_doubles + dav_reserve + psi_sig + 2ul * (16u << 20)) * sizeof(double) + ext;
        const bool resident = !c.forms || cf == 0 || fixed_b + cf / 8 <= cf;
        const bool fixed_uv = r.chunk_budget > 0 || compop_cfg().gpu_chunk_doubles > 0;
        const std::size_t reserve = std::max(op_doubles, m.dop_slot) + dav_reserve + psi_sig + ext / sizeof(double);
        const bool full_uv =
            fixed_uv || adaptive_uv_budget_doubles(reserve, cf) >= static_cast<std::size_t>(kMaxChunkDoubles);
        if (r.tight || !resident || !full_uv) {
            ext = ext > m.stash ? ext - m.stash : 0;
            b.park_stash = true;
        }
    }
    // The cre/des region's fate, as the executor will decide it (same rule): released by policy
    // (forced, or a large slice of the card) — then its hits are d_op copies and the driver's
    // ledger already excludes the region — or kept, its hits referenced in place. A streamed
    // region gives its term operands d_op copies, like a released one.
    const std::size_t cd_rb = m.cd.bytes;
    const bool cd_policy_release = m.cd.by_policy() || m.cd_streamed;
    if (cd_policy_release)
        up_doubles += c.cd_doubles;
    else
        ref_doubles += c.cd_doubles;
    // Resident-vs-rolling decision.
    bool form_res = true;
    if (c.forms) {
        const std::size_t cf = m.clean_free;
        const std::size_t fixed_b =
            (up_doubles + c.formed_doubles + dav_reserve + psi_sig + 2ul * (16u << 20)) * sizeof(double) + ext;
        form_res = cf == 0 || fixed_b + cf / 8 <= cf; // 12.5% margin; no device info → resident
        const bool fit_res = form_res;
        // The solve window's cre/des region is releasable (the executor copies its few region
        // operands into d_op and the grow re-hydrates its side): when residency fails by no more
        // than the region's size, arm the release and plan resident — rolling mode re-forms the
        // whole comp set every Davidson iteration, which costs far more than one extra
        // half-hydration per bond.
        if (!form_res && cd_rb && !cd_policy_release && r.may_arm_cd) {
            // released, the region's hits become d_op copies
            const std::size_t rb = cd_rb, copies = c.cd_doubles * sizeof(double);
            if (fixed_b + copies + (cf + rb) / 8 <= cf + rb) {
                b.arm_cd = true;
                form_res = true;
                up_doubles += c.cd_doubles;
                ref_doubles -= c.cd_doubles;
                // The region will be gone before U/V allocate, so it leaves the ledger the
                // budget below reads — otherwise the freed VRAM stays idle for this bond.
                ext = ext > rb ? ext - rb : 0;
            }
        }
        if (compop_cfg().form_resident >= 0)
            form_res = compop_cfg().form_resident != 0;
        if (r.tight)
            form_res = false;
        // Reported after every step that can change it — the fit, the cre/des arming and the
        // config override — so the line names the residency the bond actually runs with.
        PlanBudget::Report& rp = b.report;
        rp.form_line = true;
        rp.armed = b.arm_cd;
        rp.forced = compop_cfg().form_resident >= 0 && form_res != fit_res;
        rp.fixed_b = fixed_b;
        rp.up = up_doubles;
        rp.formed = c.formed_doubles;
        rp.dav = dav_reserve;
        rp.psi_sig = psi_sig;
        rp.cf = cf;
        rp.ref = ref_doubles;
    }
    // U/V chunk budget.
    long budget = 16L << 20;
    if (r.chunk_budget > 0) {
        budget = r.chunk_budget; // (1) explicit caller override (set_chunk_budget)
    }
    else if (compop_cfg().gpu_chunk_doubles > 0) {
        budget = compop_cfg().gpu_chunk_doubles; // (2) config (env) override
    }
    else {
        // (3) adaptive default. Reserve what the executor will put on the device — the uploaded
        // stored blocks + (resident formed set | rolling window) — so U/V fills the rest of
        // the card without crowding d_op.
        const std::size_t op_doubles = up_doubles + (form_res ? c.formed_doubles : static_cast<std::size_t>(fb));
        // Reserve the larger of this bond's d_op and the grow-only d_op pool slot (the running
        // max over bonds/sweeps): the retained pool slot holds the biggest d_op seen so far, so
        // the U/V budget must leave room for that, not just this bond — else a small-d_op bond
        // hands out big U/V that, together with the retained slot, overruns VRAM.
        const std::size_t op_reserve = std::max(op_doubles, m.dop_slot);
        // Plus the resident buffers outside the pool (the ledger): they hold their VRAM through
        // the solve, so the U/V budget must be carved from what is left after them.
        const std::size_t reserve = op_reserve + dav_reserve + psi_sig + ext / sizeof(double);
        const std::size_t adaptive = adaptive_uv_budget_doubles(reserve, m.clean_free);
        if (adaptive > 16UL << 20)
            budget = static_cast<long>(adaptive); // only ever raise above the floor
    }
    // Tight plan (an executor that did not fit): size U/V from the VRAM actually free now, after
    // the failed attempt's buffers were released, instead of from the clean-free bookkeeping.
    if (r.tight) {
        const std::size_t op_doubles = up_doubles + static_cast<std::size_t>(fb);
        const std::size_t need = (op_doubles + dav_reserve + psi_sig) * sizeof(double) + (std::size_t{2} << 30);
        const std::size_t freeB = m.free_now;
        const long fit = freeB > need ? static_cast<long>((freeB - need) / 2 / sizeof(double)) : 0;
        budget = std::max(16L << 20, std::min(budget, fit));
        b.report.tight_line = true;
        b.report.tight_budget = budget;
        b.report.free_b = freeB;
    }
    // Int-safety clamp (applies to all three budget sources): the executor's reduction descriptors
    // hold 32-bit U/V offsets, so one chunk's buffer must stay below 2^31 doubles — cap at 1<<30
    // doubles (8.6 GB/buffer), more than any bond needs.
    b.report.clamped = budget > kMaxChunkDoubles;
    if (b.report.clamped)
        budget = kMaxChunkDoubles;
    b.report.total_psi = total_psi;
    b.uv_budget = budget;
    b.form_resident = form_res;
    b.window_budget = fb;
    b.up_doubles = up_doubles;
    b.dav_reserve = dav_reserve;
    b.external = ext;
    // what leaves the ledger, and a region released by policy (outside the ledger already)
    b.released = (m.external > ext ? m.external - ext : 0) + (m.cd.by_policy() && !m.cd_streamed ? m.cd.bytes : 0);
    // The partial formed residency of rolling mode: whatever the card has left after the ledger,
    // the uploaded blocks, the actual U/V buffers (known once chunked), Ψ/σ, the rolling window and
    // the Davidson reserve — under the same 12.5% margin as the resident/rolling decision. The
    // tight plan reads the VRAM free then, which already excludes the ledger.
    // Config::form_persist_doubles overrides; 0 disables.
    const bool tight = r.tight;
    const std::size_t clean = m.clean_free;
    b.persist = [up_doubles, dav_reserve, ext, clean, tight, cols](const MatvecPlan& p) -> long {
        long persist = 0;
        const std::size_t cf = (tight ? mem_device_free() : clean) / sizeof(double);
        if (cf) {
            const std::size_t usable = cf - cf / 8;
            const std::size_t need = up_doubles + dav_reserve
                                     + (static_cast<std::size_t>(p.total_psi) + p.total_sig
                                        + static_cast<std::size_t>(p.total_U) + p.total_V)
                                           * cols
                                     + static_cast<std::size_t>(p.window_doubles) + (tight ? 0 : ext / sizeof(double));
            if (usable > need)
                persist = static_cast<long>(usable - need);
        }
        if (compop_cfg().form_persist_doubles >= 0)
            persist = compop_cfg().form_persist_doubles;
        return persist;
    };
    return b;
}

PlanBudget host_plan_budget(long chunk_budget) {
    PlanBudget b;
    long budget = 16L << 20;
    if (chunk_budget > 0)
        budget = chunk_budget;
    else if (compop_cfg().gpu_chunk_doubles > 0)
        budget = compop_cfg().gpu_chunk_doubles;
    else // a 32nd of the rank's host share per U/V buffer: chunks large enough to keep every thread busy
        budget = std::max(budget, static_cast<long>(mem_capacity().host / 32 / sizeof(double)));
    b.uv_budget = std::min(budget, 1L << 30);
    b.form_resident = true;
    return b;
}

void prepare_matvec_residency(const RunContext& run, const PlanBudget& b) {
    gpu_bs_set_external_resident_bytes(b.external);
    compop_park_plan(b.park_stash);
    // a parked grow source waits in host memory from the solve until the grow, which frees the host
    // copy once the device holds it again
    if (b.park_stash)
        if (MemForecast* f = run.mem.bond_forecast())
            f->move_to_host(MemTag::Stash, MemPhase::Davidson, MemPhase::Measure, "parked stash", MemPhase::Grow);
    if (b.arm_cd)
        gpu_bs_cd_release_arm();
    const PlanBudget::Report& rp = b.report;
    const int rank = run.comm.rank;
    if (rp.form_line && prof_level() >= 3 && rank == 0)
        std::fprintf(stderr,
                     "    [plan] form_res=%d%s%s · fixed %.1f GB (up %.1f · formed %.1f · dav %.1f "
                     "· psi %.1f) vs cf %.1f GB · %.1f GB referenced in resident sets\n",
                     b.form_resident ? 1 : 0,
                     rp.armed ? " (cd-release armed)" : "",
                     rp.forced ? " (forced)" : "",
                     rp.fixed_b / 1e9,
                     rp.up * 8 / 1e9,
                     rp.formed * 8 / 1e9,
                     rp.dav * 8 / 1e9,
                     rp.psi_sig * 8 / 1e9,
                     rp.cf / 1e9,
                     rp.ref * 8 / 1e9);
    if (rp.tight_line && (rank == 0 || prof_level() >= 2))
        std::fprintf(stderr,
                     "    [plan] rank %d tight: rolling forming, U/V %.2f GB per buffer (free %.1f GB)\n",
                     rank,
                     rp.tight_budget * 8 / 1e9,
                     rp.free_b / 1e9);
    if (prof_level() >= 3 && rank == 0)
        std::fprintf(stderr,
                     "    [plan] U/V budget %.2f GB per buffer%s · psi %.2f GB\n",
                     b.uv_budget * 8 / 1e9,
                     rp.clamped ? " (offset-clamped)" : "",
                     static_cast<std::size_t>(rp.total_psi) * 8 / 1e9);
}

} // namespace compop
