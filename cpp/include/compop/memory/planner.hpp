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
#include <vector>

#include "compop/backend/memory.hpp"
#include "compop/memory/budget.hpp"
#include "compop/util/config.hpp"

// The memory planner: pure decisions from a bond's sizes, the memory it may use and the
// configuration. Each decision takes the first mode of a fixed preference order that fits —
// resident ≻ resident after releasing the cre/des region ≻ rolling for the formed comp-op set,
// keep ≻ park for the grow source, plain ≻ managed for d_op, device ≻ host for the A/B window and
// the P/Q outputs — and a configuration knob that forces a mode always wins.
//
// A run plans a bond through the two agreements (plan_agreed at the bond's start, plan_solve before
// the solve) and the budget functions. plan_bond states every decision of a bond in one call; the
// run does not call it, the tests compare the matvec's own budget (matvec/budget.hpp) with it.

namespace compop {

// The device memory a decision is made against (Config::plan_policy): V0 the baseline each
// component measures at its first call, V1 the run's capacity.
enum class PlannerPolicy { V0, V1 };

// The configuration the decisions read: the Config fields of the same names.
struct PlannerKnobs {
    int form_resident = -1;
    long form_chunk_doubles = 0;
    long gpu_chunk_doubles = 0;
    int gpu_managed = -1;
    int cd_release = -1;
    int cd_stream = -1;
    int ab_release = 1;
    int stash_park = 1;
    long ab_stash_doubles = -1;
    int formpq_resident = -1;
    long wastack_chunk_doubles = 0;
    long comps_slab_doubles = 0;
    long grow_res_chunk_doubles = 0;
    static PlannerKnobs of(const Config& c);
};

// One bond's sizes and the memory it is decided against. Doubles unless named bytes.
struct BondInputs {
    // the matvec's operands per distinct block of this rank's terms
    std::size_t up_doubles = 0;     // uploaded into d_op
    std::size_t formed_doubles = 0; // formed comp-op blocks
    std::size_t ref_doubles = 0;    // read in place from a resident set
    std::size_t cd_doubles = 0;     // read from the cre/des region, one per region slot
    bool forms = false;             // the plan forms comp-op blocks
    bool ab_used = false;           // the plan reads the A/B region
    bool stash_used = false;        // the plan reads the grow source's stash
    long psi = 0, sig = 0;          // Ψ and σ
    std::size_t dav_reserve = 0;    // the device Davidson's working subspace
    std::size_t op_doubles = 0;     // the compiled plan's d_op (the managed decision)
    std::size_t window_doubles = 0; // the compiled plan's rolling window
    // the device and the host
    std::size_t clean_free = 0; // the baseline free device memory (bytes; 0: no device)
    std::size_t free_now = 0;   // the device memory free now (bytes; the tight plan, the P/Q fit)
    std::size_t total = 0;      // the device memory (bytes)
    std::size_t external = 0;   // resident buffers outside the matvec pool (bytes)
    std::size_t ab_region = 0;  // the A/B region (bytes)
    std::size_t stash = 0;      // the grow source's stash (bytes)
    std::size_t park_room = 0;  // pinned host memory a parked stash may take (bytes)
    std::size_t cd_region = 0;  // the whole cre/des region of the solve window (bytes)
    bool cd_streamed = false;   // the region of this bond streams
    std::size_t dop_slot = 0;   // the matvec's retained d_op slot
    // the P and the Q forming: every output, this rank's outputs, the largest forming slab
    std::size_t p_total = 0, p_owned = 0, p_max_slab = 0;
    std::size_t q_total = 0, q_owned = 0, q_max_slab = 0;
    std::size_t ab_window = 0;   // the bond's A/B window
    std::size_t ab_grown = 0;    // the grown block's A/B outputs (the stash it leaves)
    bool ab_window_mode = false; // the A/B window may be a device region
    // the request
    bool tight = false;    // an executor did not fit: rolling forming, U/V from the memory free now
    long chunk_budget = 0; // the caller's U/V budget (≤ 0: none)
    int ranks = 1;
    bool ab_offload = false; // the A/B host offload is on
};

// Every decision of one bond on one rank: the modes of the formed set, the regions, the stash and
// d_op, whether the P/Q outputs and the A/B window stay on the device, and the budgets.
BondBudget plan_bond(const BondInputs& in, const PlannerKnobs& k, PlannerPolicy policy = PlannerPolicy::V0);

// A bond's agreement: what every rank contributes so that all ranks plan the bond from the same
// figures, the largest of each over the ranks (a capacity enters negated, a fit as the bytes it
// lacks). One collective per bond above one rank.
struct BondAgreement {
    enum : int {
        NegBaseline, // −(the baseline free device memory)
        DopSlot,     // the retained d_op slot (doubles)
        PLack,       // bytes the P outputs lack to stay on the device (≤ 0: they fit; -1e300: none)
        QLack,       // the same for the Q outputs next to the P outputs
        AbLack,      // bytes the A/B window lacks to be a device region (-1e300: no window)
        Phase0,      // the predicted device bytes of each bond phase from here
        Count = Phase0 + static_cast<int>(MemPhase::Count)
    };
    double v[Count];
    BondAgreement();
};
// The largest figures over the ranks (one collective above one rank).
BondAgreement agree_bond(const BondAgreement& local);
// The bond's plan from the agreed figures: the slab budgets, whether the P and the Q outputs stay
// on the device and whether the A/B window is a device region. A knob that forces a mode wins.
BondBudget plan_agreed(const BondAgreement& a, const PlannerKnobs& k, PlannerPolicy policy = PlannerPolicy::V0);
// A bond's second agreement, once every rank has compiled its matvec plan: the figures of the
// solve and the grow, the largest of each over the ranks (a free amount enters negated). One
// collective per solving bond above one rank.
struct SolveAgreement {
    enum : int {
        Rolling,        // the plan forms through a rolling window
        CdGone,         // the executor releases the cre/des region before the solve
        Rows,           // the Davidson's vector length (0: no plan)
        Parts,          // a rank's rows of a windowed matvec's windows (0: none)
        NegFree,        // −(device bytes free for the Davidson once the executor is built)
        NegFreeRelease, // −(the same with this rank's cre/des region released)
        NegColumn,      // −(the executor's bytes per column of an apply; several roots only)
        Count
    };
    double v[Count];
    SolveAgreement();
};
// The largest figures over the ranks (one collective above one rank); the column figure enters only
// for k > 1 roots.
SolveAgreement agree_solve(const SolveAgreement& local, int k = 1);
// The solve's plan from the agreed figures: the cre/des region goes to the Davidson when the free
// memory holds less than `min_subspace_bytes` (the minimum subspace's working set) and a rank may
// release it; the grow re-hydrates whenever a rank's region may be gone (a streamed region made
// whole adds itself, the solver knowing the stream).
SolvePlan plan_solve(const SolveAgreement& a, std::size_t min_subspace_bytes, const PlannerKnobs& k);
// The same for k > 1 roots over np ranks, and the columns one apply takes (SolvePlan::kcap): the
// most columns up to k with which the minimum subspace of k roots fits, each column fewer freeing
// the executor's bytes per column; then the same with the cre/des region released; else one column
// (the Davidson falls back to the host).
SolvePlan plan_solve(const SolveAgreement& a, int k, int np, const PlannerKnobs& kn);

// The columns one apply of the host executor takes for k > 1 roots: the most up to k with which
// the host Davidson's subspace of up to `maxdim` columns over Ψ of n doubles and the executor's
// bytes per column (Ψ, σ, U and V) fit `free_bytes` of host memory, each column fewer freeing
// those bytes; else one column. k = 1 or an unknown room (SIZE_MAX): k.
int plan_host_kcap(int k, int maxdim, long n, int np, std::size_t column_bytes, std::size_t free_bytes);

// The bytes a family's resident P/Q outputs need on the device under policy V0: the need (one rank:
// every output; more: the owned share, the largest slab and the slab budget) with a quarter and
// 512 MiB to spare.
std::size_t plan_pq_need_bytes(std::size_t total, std::size_t owned, std::size_t max_slab, int ranks, long slab_budget);

// The row box of a bond (Config::mv_box_plan): of the candidate boxes in their order of preference, the
// first whose bond peak (device bytes, the largest over the ranks) fits the baseline free device memory
// with a quarter and 512 MiB to spare; the last when none fits. Returns its index (0 without candidates).
std::size_t plan_box(const std::vector<double>& peak, std::size_t clean_free);

// The single decisions plan_bond is made of.
// The forming window and the forming, comp-S and grow budgets (doubles), capped by the baseline.
long plan_window_budget(const PlannerKnobs& k);
long plan_forming_budget(const PlannerKnobs& k);
long plan_pq_slab_budget(const PlannerKnobs& k, std::size_t clean_free);
long plan_comps_slab_budget(const PlannerKnobs& k, std::size_t clean_free);
long plan_grow_res_budget(const PlannerKnobs& k);
// The U/V budget the adaptive rule leaves (doubles): the reserve and a cushion out of the baseline.
std::size_t plan_adaptive_uv(std::size_t reserve_doubles, std::size_t clean_free);
// d_op in managed memory: plain does not fit next to the window, Ψ/σ and the U/V floor.
bool plan_managed_op(std::size_t op_doubles,
                     std::size_t window_doubles,
                     long psi,
                     long sig,
                     std::size_t clean_free,
                     const PlannerKnobs& k);
// One family's P/Q outputs stay on the device: the need (one rank: every output; more: the owned
// share, the largest slab and the slab budget) fits `free_bytes` with a quarter and 512 MiB to spare.
bool plan_pq_resident(std::size_t total,
                      std::size_t owned,
                      std::size_t max_slab,
                      int ranks,
                      std::size_t free_bytes,
                      std::size_t clean_free,
                      const PlannerKnobs& k);
// The A/B stash cap of a grow (doubles) and whether its A/B fit.
std::size_t plan_stash_budget(const BondInputs& in, const PlannerKnobs& k);

} // namespace compop
