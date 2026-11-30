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
#include "compop/memory/budget.hpp"
#include "compop/memory/capacity.hpp"
#include "compop/memory/forecast.hpp"

// The memory side of a run: its capacities, measured once at its start, the bond phases the ledger
// books its peaks under, and the forecast and the plans of the bond in progress. A facade over the
// ledger (backend/memory.hpp), the capacities (memory/capacity.hpp) and the memory report
// (memory/report.hpp). It keeps the plans the ranks agreed on (memory/planner.hpp) for the
// components to read.

namespace compop {

class RunMemory {
public:
    // The run's capacities; they also become the process's (mem_capacity).
    void set_capacity(const Capacity& c);
    const Capacity& capacity() const { return cap_; }
    // The phase the ledger books the following allocations' peaks under, and a bond's end (the
    // next bond starts in `next`).
    void phase(MemPhase p) const { mem_ledger_phase(p); }
    void end_bond(MemPhase next = MemPhase::Hydrate) const { mem_ledger_end_bond(next); }
    // The forecast the following bonds fill, which the memory report records (null: none).
    void set_forecast(const MemForecast* f);
    const MemForecast* forecast() const { return forecast_; }
    // The forecast of the bond in progress that components add the sets they allocate to, before
    // allocating them (null: none is kept).
    void set_bond_forecast(MemForecast* f) { bond_ = f; }
    MemForecast* bond_forecast() const { return bond_; }
    // The plan of the bond in progress, agreed by every rank (null: none, the components decide
    // by themselves).
    void set_bond_plan(const BondBudget* p) { plan_ = p; }
    const BondBudget* bond_plan() const { return plan_; }
    // The solve's plan of the bond in progress, from the ranks' second agreement once their matvec
    // plans are compiled (null: none, the solver and the grow vote by themselves).
    void set_solve_plan(const SolvePlan& p) {
        solve_ = p;
        solve_on_ = true;
    }
    void clear_solve_plan() { solve_on_ = false; }
    const SolvePlan* solve_plan() const { return solve_on_ ? &solve_ : nullptr; }
    // The device memory the decisions are made against (Config::plan_policy): V1 the run's
    // capacity, V0 the baseline measured at the first call; and the bytes the bond keeps resident
    // through the solve next to the matvec: V1 the forecast's sets alive in the Davidson (false
    // without a forecast), V0 the ledger.
    std::size_t baseline() const;
    bool solve_reserve(std::size_t* bytes) const;
    // The P/Q forming and the comp-S and S/H completion slab budgets (doubles): the bond plan's,
    // else from the run's capacity — the same on every rank, as the slabs' collectives need.
    long pq_slab_budget() const;
    long comps_slab_budget() const;
    // The bond in progress, which names the decisions checked against the plans.
    void set_bond_label(int sweep, bool fwd, int b) {
        at_sweep_ = sweep;
        at_fwd_ = fwd;
        at_bond_ = b;
    }
    // A decision a component took against the plan's: a difference is reported and counted.
    void shadow(const char* what, double runtime, double planned) const;
    long shadow_checks() const { return checks_; }
    long shadow_differs() const { return differs_; }
    // The process's resident host memory when the run started (bytes).
    void set_host_base(std::size_t b) { host_base_ = b; }
    std::size_t host_base() const { return host_base_; }

private:
    Capacity cap_;
    const MemForecast* forecast_ = nullptr;
    MemForecast* bond_ = nullptr;
    std::size_t host_base_ = 0;
    const BondBudget* plan_ = nullptr;
    SolvePlan solve_;
    bool solve_on_ = false;
    mutable long checks_ = 0, differs_ = 0;
    int at_sweep_ = -1, at_bond_ = -1;
    bool at_fwd_ = true;
};

} // namespace compop
