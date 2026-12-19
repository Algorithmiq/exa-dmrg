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
#include "compop/memory/forecast.hpp"

// Which device and host sets of a GPU bond are alive in which phase: the release calls of the
// bond, as a table. A phase's peak is the sum of the sets alive in it. Sets whose life depends on a
// mode say so: released ones leave at the release, a parked stash moves to pinned host memory.

namespace compop {

constexpr unsigned phase_bit(MemPhase p) {
    return 1u << static_cast<int>(p);
}
// The phases from `first` through `last`, in bond order.
constexpr unsigned phase_span(MemPhase first, MemPhase last) {
    unsigned m = 0;
    for (int p = static_cast<int>(first); p <= static_cast<int>(last); ++p)
        m |= 1u << p;
    return m;
}

struct LiveSet {
    const char* name;
    MemTag tag;
    MemSpace space;
    unsigned phases;     // alive in these phases
    const char* depends; // the mode that shortens or moves it ("" = none)
};

inline constexpr LiveSet kBondLiveSets[] = {
    // the matvec pool: built at the matvec setup, freed when the grow starts
    {"matvec pool", MemTag::OpPool, MemSpace::Device, phase_span(MemPhase::Matvec, MemPhase::Measure), ""},
    {"forming window",
     MemTag::FormWindow,
     MemSpace::Device,
     phase_span(MemPhase::Matvec, MemPhase::Measure),
     "rolling"},
    {"matvec buffers", MemTag::MatvecWork, MemSpace::Device, phase_span(MemPhase::Matvec, MemPhase::Measure), ""},
    // the executor pool: freed at the top of the bond, grows through forming, comp-S and grow
    {"executor pool", MemTag::ExecPool, MemSpace::Device, phase_span(MemPhase::FormPQ, MemPhase::Predict), ""},
    // the slab scratch: trimmed to 4 GiB before the hydration, to 0 before the matvec setup
    {"slab scratch",
     MemTag::RegionScratch,
     MemSpace::Device,
     phase_span(MemPhase::Hydrate, MemPhase::Matvec) | phase_span(MemPhase::Grow, MemPhase::Predict),
     ""},
    {"stack scratch", MemTag::StackScratch, MemSpace::Device, phase_span(MemPhase::CompS, MemPhase::Matvec), ""},
    // the regions of the solve window
    {"cre/des region",
     MemTag::CdRegion,
     MemSpace::Device,
     phase_span(MemPhase::Hydrate, MemPhase::Predict),
     "cd release"},
    {"A/B window", MemTag::AbRegion, MemSpace::Device, phase_span(MemPhase::Hydrate, MemPhase::Predict), "ab release"},
    {"formed P/Q", MemTag::FormedPQ, MemSpace::Device, phase_span(MemPhase::FormPQ, MemPhase::Davidson), ""},
    {"formed comp-S",
     MemTag::FormedPQ,
     MemSpace::Device,
     phase_span(MemPhase::CompS, MemPhase::Davidson),
     "comps resident"},
    // uploaded where the P/Q values form: after the comp-S forming when the matvec plan compiles
    // beside the forming, unless the spin-adapted comp-S forming reads them first
    {"P/Q sources", MemTag::BondCtx, MemSpace::Device, phase_span(MemPhase::FormPQ, MemPhase::Davidson), "plan async"},
    // the A/B stash: the incoming one until the grow, the outgoing one from it
    {"incoming stash", MemTag::Stash, MemSpace::Device, phase_span(MemPhase::Hydrate, MemPhase::Grow), "park"},
    {"parked stash", MemTag::Stash, MemSpace::Pinned, phase_span(MemPhase::Matvec, MemPhase::Grow), "park"},
    {"outgoing stash", MemTag::Stash, MemSpace::Device, phase_span(MemPhase::Grow, MemPhase::Predict), ""},
    // the solve, the decimation, the measurement and the grow
    {"form cache", MemTag::FormCache, MemSpace::Pinned, phase_span(MemPhase::Matvec, MemPhase::Davidson), "rolling"},
    {"Davidson", MemTag::Davidson, MemSpace::Device, phase_bit(MemPhase::Davidson), ""},
    {"dense batches",
     MemTag::Dense,
     MemSpace::Device,
     phase_bit(MemPhase::Decimate) | phase_bit(MemPhase::Predict),
     ""},
    {"comp-S context", MemTag::BondCtx, MemSpace::Device, phase_bit(MemPhase::CompS), ""},
    {"RDM context", MemTag::BondCtx, MemSpace::Device, phase_bit(MemPhase::Measure), ""},
    {"grow context", MemTag::BondCtx, MemSpace::Device, phase_bit(MemPhase::Grow), ""},
};

constexpr bool live_in(const LiveSet& s, MemPhase p) {
    return (s.phases & phase_bit(p)) != 0;
}

} // namespace compop
