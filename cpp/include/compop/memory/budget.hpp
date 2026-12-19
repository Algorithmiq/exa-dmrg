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

// What the memory planner decides for one bond: the modes the components run in and the budgets
// they size their buffers by.

namespace compop {

// The rung of the formed comp-op set's preference order the fit reached: resident, resident after
// releasing the cre/des region, or rolling through a window.
enum class FormMode { Resident, ArmCdResident, Rolling };

struct BondBudget {
    // The matvec.
    FormMode form = FormMode::Resident;
    bool form_resident = true;  // the formed set stays in d_op for the whole solve
    bool arm_cd = false;        // the cre/des region is released before the U/V allocation
    bool park_stash = false;    // the grow source waits in pinned host memory through the solve
    bool managed_op = false;    // d_op in managed memory instead of plain device memory
    long uv_budget = 0;         // per reused U/V buffer (doubles)
    long window_budget = 0;     // the rolling forming window (doubles)
    std::size_t up_doubles = 0; // operand doubles uploaded into d_op
    std::size_t external = 0;   // the resident buffers outside the matvec pool once the released ones left (bytes)
    // The cre/des and A/B regions.
    bool cd_release = false;      // released before the solve by the configuration or its size
    bool cd_stream = false;       // streamed slice by slice instead of held whole
    bool ab_release = false;      // released before the solve: the matvec reads nothing from it
    bool ab_window_device = true; // the A/B window is a device region, else hydrated on the host
    // The P/Q forming and the grow.
    bool p_resident = true;       // the formed P stay on the device
    bool q_resident = true;       // the formed Q stay on the device
    bool comps_resident = false;  // the comp-S outputs formed before the matvec stay on the device
    long pq_slab_budget = 0;      // P/Q forming slab (doubles)
    long comps_slab_budget = 0;   // comp-S and grow S/H completion slab (doubles)
    long grow_res_budget = 0;     // grow executor result pool per chunk (doubles)
    std::size_t stash_budget = 0; // the grown A/B stash cap (doubles)
    bool stash = true;            // the grown A/B stay resident for the next bond
    // The figures of the formed set's fit.
    struct Fit {
        std::size_t fixed = 0;    // bytes the resident formed set needs next to everything else
        std::size_t baseline = 0; // the free device memory it is measured against (bytes)
        bool forced = false;      // a configuration knob overrode the fit
    } fit;
};

// What the bond's second agreement decides, once every rank has compiled its matvec plan: the
// cre/des region's fate through the solve and the grow, and the device memory the Davidson's
// subspace may take.
struct SolvePlan {
    bool cd_whole = false;    // a streamed cre/des region is hydrated whole (a plan forms rolling)
    bool release_cd = false;  // the Davidson takes the cre/des region where nothing reads it
    bool rehydrate = false;   // the grow hydrates its source's cre/des region again
    long rows = 0;            // the Davidson's vector length
    std::size_t dav_free = 0; // device bytes for the Davidson once the executor is built (bytes)
    int kcap = 1;             // the columns one apply takes (several roots)
};

} // namespace compop
