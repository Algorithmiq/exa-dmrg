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

// The memory model: forecast sets per space and phase, and the bond phase of the host sampler's
// phase paths.

#include <string>

#include <catch2/catch_test_macros.hpp>

#include "compop/memory/forecast.hpp"
#include "compop/memory/report.hpp"

using namespace compop;

namespace {
MemPhase phase_of(const std::string& path) {
    MemPhase p = MemPhase::Count;
    if (!mem_phase_of_rss_path(path, &p))
        return MemPhase::Count;
    return p;
}
} // namespace

TEST_CASE("the forecast sums its sets per space and phase") {
    MemForecast f;
    f.add(MemTag::CdRegion, 100, MemPhase::Hydrate, MemPhase::Predict);
    f.add(MemTag::Davidson, 40, MemPhase::Davidson, MemPhase::Davidson);
    f.add_named(MemSpace::Host, "blocks", 1000, MemPhase::Hydrate, MemPhase::Grow);
    f.add_named(MemSpace::Disk, "blocks", 5000, MemPhase::Predict, MemPhase::Predict);
    f.add_host("measure", 7);
    f.add_named(MemSpace::Host, "empty", 0, MemPhase::Hydrate, MemPhase::Grow); // dropped
    CHECK(f.phase_bytes(MemPhase::Davidson) == 140);
    CHECK(f.phase_bytes(MemPhase::Grow) == 100);
    CHECK(f.phase_tag_bytes(MemPhase::Davidson, MemTag::Davidson) == 40);
    CHECK(f.phase_space_bytes(MemPhase::Grow, MemSpace::Host) == 1000);
    CHECK(f.phase_space_bytes(MemPhase::Measure, MemSpace::Host) == 1007);
    CHECK(f.phase_space_bytes(MemPhase::Predict, MemSpace::Host) == 0);
    CHECK(f.phase_space_bytes(MemPhase::Predict, MemSpace::Disk) == 5000);
    CHECK(f.named_sets().size() == 3);
    CHECK(std::string(mem_space_name(MemSpace::Disk)) == "disk");
    // a parked set leaves the device for the solve
    f.add(MemTag::Stash, 30, MemPhase::Hydrate, MemPhase::Grow, MemFigure::Exact);
    f.move_to_host(MemTag::Stash, MemPhase::Davidson, MemPhase::Measure, "parked");
    CHECK(f.phase_tag_bytes(MemPhase::Matvec, MemTag::Stash) == 30);
    CHECK(f.phase_tag_bytes(MemPhase::Davidson, MemTag::Stash) == 0);
    CHECK(f.phase_tag_bytes(MemPhase::Grow, MemTag::Stash) == 30);
    CHECK(f.alive(MemPhase::Grow, MemTag::Stash));
    CHECK(!f.alive(MemPhase::Decimate, MemTag::Stash));
    CHECK(f.phase_tag_figure(MemPhase::Grow, MemTag::Stash) == MemFigure::Exact);
    CHECK(f.phase_space_bytes(MemPhase::Decimate, MemSpace::Host) == 30 + 1000);
    CHECK(f.phase_space_bytes(MemPhase::Grow, MemSpace::Host) == 1000);
    // a host copy freed once the device holds it again lives into the phase that brings it back
    f.add(MemTag::Stash, 50, MemPhase::Hydrate, MemPhase::Grow, MemFigure::Exact);
    f.move_to_host(MemTag::Stash, MemPhase::Davidson, MemPhase::Measure, "parked", MemPhase::Grow);
    CHECK(f.phase_tag_bytes(MemPhase::Grow, MemTag::Stash) == 80);
    CHECK(f.phase_space_bytes(MemPhase::Grow, MemSpace::Host) == 50 + 1000);
    f.clear();
    CHECK(f.sets().empty());
    CHECK(f.named_sets().empty());
    CHECK(!f.host_complete());
}

TEST_CASE("the phase paths of the host sampler map to their bond phase") {
    CHECK(phase_of("hydrate") == MemPhase::Hydrate);
    CHECK(phase_of("hydrate>ooc/ab-load") == MemPhase::Hydrate);
    CHECK(phase_of("plan") == MemPhase::Hydrate);
    CHECK(phase_of("plan>bond/hydrate_cd>cd/reduce") == MemPhase::Hydrate);
    CHECK(phase_of("plan>build/formPQ") == MemPhase::FormPQ);
    CHECK(phase_of("plan>build/formPQ>formPQ/form>bsmerge/pack") == MemPhase::FormPQ);
    CHECK(phase_of("plan>build/compS-form-gpu>compSg/form") == MemPhase::CompS);
    CHECK(phase_of("plan>build/sys") == MemPhase::CompS);
    CHECK(phase_of("plan>mvplan") == MemPhase::Matvec);
    CHECK(phase_of("davidson>mv/sigma-reduce") == MemPhase::Davidson);
    CHECK(phase_of("decimate>dec/eigh") == MemPhase::Decimate);
    CHECK(phase_of("measure/bond>measure/rdm-device") == MemPhase::Measure);
    CHECK(phase_of("grow>fap_exec") == MemPhase::Grow);
    CHECK(phase_of("predict") == MemPhase::Predict);
    CHECK(phase_of("grow>gpu_proj>recipe") == MemPhase::Grow);
    CHECK(phase_of("su2/uncouple+measure") == MemPhase::Measure);
    CHECK(phase_of("(idle)") == MemPhase::Count);
    CHECK(phase_of("run/teardown") == MemPhase::Count);
    CHECK(phase_of("measure/finish") == MemPhase::Count);
    CHECK(phase_of("ooc/ab-writer") == MemPhase::Count);
}
