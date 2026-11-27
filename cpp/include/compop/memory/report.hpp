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

#include "compop/memory/capacity.hpp"
#include "compop/memory/forecast.hpp"

#include <cstddef>
#include <string>

// The memory report: with COMPOP_MEM_REPORT=<path> every bond of a sweep writes one JSON object per
// line for each phase, space and tag it predicted or measured,
//   {"run", "sweep", "dir", "bond", "phase", "space", "tag", "predicted", "measured", "kind"}
// in bytes (null where a side has no figure; "kind" with a predicted figure only: exact, bound or
// cap for a tag, none for a tag with no set alive in the phase, total for a phase's sum). The predicted side is the
// bond's forecast, the measured side the ledger's phase peaks of the bond (spaces device, pinned, managed) and the
// sampled resident host memory of its phases (space host, tag rss, predicted by the forecast's host and pinned sets).
// The forecast's named host and disk sets have a predicted figure only. Every half sweep adds this rank's scratch files
// by kind (bond -1, phase "sweep", space disk), and every run its capacities (sweep -1, bond -1, phase "run", tags
// capacity, free and overhead). Rank 0 writes <path>, rank r <path>.<r>. Writing only; nothing decides on it.

namespace compop {

// Whether this process writes a report.
bool mem_report_on();
// A run starts on `rank`: the report opens at the first run of the process that names a file.
void mem_report_run_begin(int rank);
// The run ends: the pending bond is written and the forecast forgotten.
void mem_report_run_end();
// The forecast the following bonds fill (null: none).
void mem_report_set_forecast(const MemForecast* f);
// Bond b of `sweep` starts: the previous bond's record is written first.
void mem_report_bond(int sweep, bool fwd, int b);
// Write the pending bond now, before its phase peaks are cleared.
void mem_report_flush();
// The scratch files of this rank by kind after a half sweep, in bytes: blocks, A/B spill,
// isometries, warm starts, other.
constexpr int kScratchKinds = 5;
void mem_report_disk(int sweep, bool fwd, const std::size_t (&bytes)[kScratchKinds]);
// The run's capacities.
void mem_report_capacity(const Capacity& c);
// The run's roots (a record only for more than one).
void mem_report_roots(int k);

// The bond phase a host-memory phase path of the sampler (util/rssmark.hpp, "plan>build/formPQ")
// belongs to; false for a path outside the bond phases (the run's teardown, a pass's finish).
bool mem_phase_of_rss_path(const std::string& path, MemPhase* phase);

} // namespace compop
