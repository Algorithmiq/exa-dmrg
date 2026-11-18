#pragma once

#include "compop/backend/memory.hpp"
#include "compop/memory/capacity.hpp"
#include "compop/memory/budget.hpp"
#include "compop/memory/forecast.hpp"

// The memory side of a run: its capacities, measured once at its start, the bond phases the ledger
// books its peaks under, and the forecast of the bond in progress. A facade over the ledger
// (backend/memory.hpp), the capacities (memory/capacity.hpp) and the memory report
// (memory/report.hpp); the planner (memory/planner.hpp) is not consulted.

namespace compop {

class RunMemory {
public:
    // The run's capacities; they also become the process's (mem_capacity).
    void set_capacity(const Capacity& c);
    const Capacity& capacity() const { return cap_; }
    // The phase the ledger books the following allocations' peaks under, and a bond's end.
    void phase(MemPhase p) const { mem_ledger_phase(p); }
    void end_bond() const { mem_ledger_end_bond(); }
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
    // The P/Q forming and the comp-S and S/H completion slab budgets (doubles): the bond plan's,
    // else from the run's capacity — the same on every rank, as the slabs' collectives need.
    long pq_slab_budget() const;
    long comps_slab_budget() const;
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
    mutable long checks_ = 0, differs_ = 0;
};

} // namespace compop
