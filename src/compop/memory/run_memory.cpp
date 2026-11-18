#include "compop/memory/run_memory.hpp"

#include "compop/memory/planner.hpp"
#include "compop/memory/report.hpp"
#include "compop/util/config.hpp"

#include <cstdio>

namespace compop {

void RunMemory::set_capacity(const Capacity& c) {
    cap_ = c;
    mem_capacity_set(c);
}

long RunMemory::pq_slab_budget() const {
    return plan_ ? plan_->pq_slab_budget : plan_pq_slab_budget(PlannerKnobs::of(compop_cfg()), cap_.device_free);
}

long RunMemory::comps_slab_budget() const {
    return plan_ ? plan_->comps_slab_budget : plan_comps_slab_budget(PlannerKnobs::of(compop_cfg()), cap_.device_free);
}

void RunMemory::shadow(const char* what, double runtime, double planned) const {
    ++checks_;
    if (runtime == planned)
        return;
    ++differs_;
    std::fprintf(stderr, "[plan-shadow] %s: decided %.6g, planned %.6g\n", what, runtime, planned);
}

void RunMemory::set_forecast(const MemForecast* f) {
    forecast_ = f;
    mem_report_set_forecast(f);
}

} // namespace compop
