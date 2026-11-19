#include "compop/memory/run_memory.hpp"

#include "compop/memory/planner.hpp"
#include "compop/memory/query.hpp"
#include "compop/memory/report.hpp"
#include "compop/util/config.hpp"

#include <algorithm>
#include <cstdio>

namespace compop {

void RunMemory::set_capacity(const Capacity& c) {
    cap_ = c;
    mem_capacity_set(c);
}

std::size_t RunMemory::baseline() const {
    return compop_cfg().plan_policy != 0 ? cap_.device_free : mem_device_baseline();
}

bool RunMemory::solve_reserve(std::size_t* bytes) const {
    if (compop_cfg().plan_policy == 0 || !bond_)
        return false;
    // every device set alive in the Davidson but the matvec's own and the Davidson's
    std::size_t b = bond_->phase_bytes(MemPhase::Davidson);
    for (MemTag t : {MemTag::OpPool, MemTag::MatvecWork, MemTag::FormWindow, MemTag::Davidson})
        b -= std::min(b, bond_->phase_tag_bytes(MemPhase::Davidson, t));
    *bytes = b;
    return true;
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
    std::fprintf(stderr,
                 "[plan-shadow] sweep %d %s b=%d %s: decided %.6g, planned %.6g\n",
                 at_sweep_,
                 at_fwd_ ? "fwd" : "bwd",
                 at_bond_,
                 what,
                 runtime,
                 planned);
}

void RunMemory::set_forecast(const MemForecast* f) {
    forecast_ = f;
    mem_report_set_forecast(f);
}

} // namespace compop
