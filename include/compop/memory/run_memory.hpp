#pragma once

#include "compop/backend/memory.hpp"
#include "compop/memory/capacity.hpp"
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

private:
    Capacity cap_;
    const MemForecast* forecast_ = nullptr;
};

} // namespace compop
