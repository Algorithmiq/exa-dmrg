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

#include "compop/memory/run_memory.hpp"

#include "compop/memory/planner.hpp"
#include "compop/memory/query.hpp"
#include "compop/memory/report.hpp"
#include "compop/util/config.hpp"

#include <algorithm>
#include <cstdio>
#include <mutex>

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
    // a device plan compiled on a thread of its own checks beside the driver thread
    static std::mutex mu;
    const std::lock_guard<std::mutex> lk(mu);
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
