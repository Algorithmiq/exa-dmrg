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

#include <cstddef>
#include <functional>

#include "compop/matvec/plan.hpp"
#include "compop/store/operand.hpp"

// The device-memory budget of a matvec plan: a function of the plan's operand census, the
// device memory and the config, and the residency changes it assumes, applied before the compile.

namespace compop {

struct RunContext;

// What a plan's operands occupy on the device, per distinct block of this rank's terms.
struct OperandCensus {
    std::size_t up_doubles = 0;     // uploaded into d_op
    std::size_t formed_doubles = 0; // formed comp-op blocks at their full size
    std::size_t ref_doubles = 0;    // read in place from a resident set
    std::size_t cd_doubles = 0;     // cre/des-region hits, one per region slot
    bool forms = false;             // the plan forms comp-op blocks
    bool ab_used = false;           // an operand or a forming source lives in the A/B region
    bool stash_used = false;        // an operand or a forming source lives in the parkable stash
};

// The device memory a budget is decided against.
struct MatvecMemory {
    std::size_t clean_free = 0; // the matvec's baseline free VRAM (bytes; 0: no device)
    std::size_t free_now = 0;   // the VRAM free now (bytes; read for the tight plan only)
    std::size_t external = 0;   // the resident buffers outside the executor pool (ledger, bytes)
    std::size_t ab_region = 0;  // the A/B region (bytes)
    std::size_t stash = 0;      // the grow source that may be parked for the solve (bytes; 0: none)
    CdRegionFate cd;            // the cre/des region
    bool cd_streamed = false;   // the cre/des region streams
    std::size_t dop_slot = 0;   // the executor's d_op pool slot (doubles)
};
// This rank's device memory as the budget reads it: the baseline free VRAM, the VRAM free now (tight
// only), the resident ledger, the A/B region, the grow source when Config::stash_park allows parking
// and the host can hold it, the cre/des region's fate and whether it streams, the d_op pool slot.
MatvecMemory matvec_memory(bool tight);

// One plan build's request.
struct PlanRequest {
    bool tight = false;           // an executor did not fit: rolling forming, U/V from the VRAM free now
    bool device_davidson = false; // reserve the device Davidson's subspace
    int dav_maxdim = 8;
    int roots = 1;         // the roots the Davidson solves for
    int cols = 1;          // the columns one apply takes (Ψ and σ held that many times)
    long chunk_budget = 0; // the caller's U/V budget (doubles); <= 0: none
    int ranks = 1;
    bool may_arm_cd = true; // the cre/des region may be armed for release (the ranks agreed the grow re-hydrates)
    // A windowed plan (VecWindows; parts > 0): a rank's rows of the windows, and the doubles of one
    // column of the executor's input buffer and of its σ window buffers, which take the place of
    // the whole-length Ψ and σ and of the Davidson's whole-length pair.
    long parts = 0, win_psi = 0, win_sig = 0;
};

// The U/V and forming budget of one plan and the residency changes it assumes.
struct PlanBudget {
    long uv_budget = 0; // per reused U/V buffer (doubles)
    bool form_resident = true;
    bool form_windows = false;   // the formed blocks hold only the rows their entries read (device plans)
    long window_budget = 0;      // the rolling window cap (doubles)
    std::size_t up_doubles = 0;  // distinct uploaded operand doubles
    std::size_t dav_reserve = 0; // the device Davidson's reserve (doubles)
    bool park_stash = false;     // the grow source is parked for the solve
    bool arm_cd = false;         // the cre/des region is released before the U/V allocation
    std::size_t external = 0;    // the ledger once the A/B region, the stash and the region leave it
    std::size_t released = 0;    // device bytes the executor releases before the solve (bytes)
    // The rolling plan's partial residency budget, from the chunked plan (doubles); for a tight
    // request it reads the VRAM free when it is called.
    std::function<long(const MatvecPlan&)> persist;
    // The [plan] lines.
    struct Report {
        bool form_line = false, armed = false, forced = false;
        std::size_t fixed_b = 0, up = 0, formed = 0, dav = 0, psi_sig = 0, cf = 0, ref = 0;
        bool tight_line = false;
        long tight_budget = 0;
        std::size_t free_b = 0;
        bool clamped = false;
        long total_psi = 0;
    } report;
};

// The budget, without side effects (config reads aside, and `persist` as described there):
//  - form_resident: keep the formed comp-op set resident in d_op (one forming pass per bond) when
//    it fits next to everything else; roll it through a bounded window (re-formed per chunk in
//    every apply) only when it does not. Config::form_resident forces either mode.
//  - window_budget: the rolling window cap; Config::form_chunk_doubles overrides.
//  - uv_budget: the per-chunk cap of the reused U/V buffers. Priority: the caller's chunk budget,
//    Config::gpu_chunk_doubles, the adaptive default (d_op, Ψ/σ, the Davidson subspace and the
//    ledger reserved out of the baseline free VRAM, the rest split between U and V), a 16M floor.
// A region nothing of the plan reads leaves the ledger; the cre/des region is armed for release
// when residency fails by no more than its size.
PlanBudget plan_budget(const OperandCensus& c,
                       const MatvecMemory& m,
                       long total_psi,
                       long total_sig,
                       const PlanRequest& r);

// The budget of a plan the host executes: every formed operand formed once (resident) and U/V
// chunked by the caller's budget, else Config::gpu_chunk_doubles, else a 32nd of the rank's host
// share per buffer (at least the 16M floor, at most 1G doubles). It reads no
// device memory and assumes no residency change.
PlanBudget host_plan_budget(long chunk_budget);

// Applies the residency changes the budget assumed (the ledger, the park plan, the cre/des
// arming) and prints its report. Runs before the compile; the executor reads all three.
void prepare_matvec_residency(const RunContext& run, const PlanBudget& b);

// The adaptive U/V budget (doubles per buffer): the reserve and a fragmentation cushion out of the
// baseline free VRAM, the rest split between the two buffers. 0: no device or no room.
std::size_t adaptive_uv_budget_doubles(std::size_t reserve_doubles, std::size_t clean_free_bytes);

} // namespace compop
