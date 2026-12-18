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

// The memory forecast of whole sweeps: every bond's device and host peak from the block shapes the
// sweeps left, on the worst rank, and the first memory mode of the preference order it fits in.
// Private to cpp/src/compop.
#pragma once

#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include "compop/core/quantum_number.hpp"
#include "compop/memory/capacity.hpp"
#include "compop/memory/shape.hpp"

namespace compop {

struct Config;
struct RunContext;

// The modes a bond may run in, in the order the planner prefers them: everything resident; the
// cre/des region released before the solve; the formed comp-op set rolling through a window; the
// grow source parked in pinned host memory for the solve; the A/B window in host memory.
enum class BondMode : int { Resident, CdRelease, Rolling, Park, AbHost, Count };
// The mode's name in the [mem-plan] lines.
const char* bond_mode_name(BondMode m);

// What a sweep forecast reads: the run's context, its shape, the capacities and the chain's block
// shapes.
struct SweepForecastIn {
    // The run: its configuration, symmetry and owner maps.
    const RunContext* run = nullptr;
    int K = 0;
    SZ target;
    int nroots = 1; // the roots of the run
    int np = 1;
    bool ooc = false, ab_offload = false, cd_device = false;
    Capacity cap;              // this rank's capacities, reduced over the ranks
    std::size_t host_base = 0; // the process's resident host memory at the run's start
    // The chain's blocks: L[i] the block {0..i}, R[i] the block {i..K-1} (empty: unknown).
    std::vector<BlockShape> L, R;
};

// One bond of a sweep on its worst rank.
struct BondFit {
    int b = 0;
    bool fwd = true;
    std::size_t resident = 0; // the device peak with everything resident (bytes)
    std::size_t device = 0;   // the device peak in the mode it fits in, else the lightest (bytes)
    std::size_t host = 0;     // the host peak (bytes)
    int phase = 0;            // the phase of the device peak (MemPhase)
    BondMode mode = BondMode::Resident;
    bool fits = true; // device and host fit in `mode`
};

// The device memory a bond may plan with: the free device memory at the run's start less the
// margin, max(10 %, 2 GiB); and the host memory less 10 %.
std::size_t plan_device_room(const Capacity& cap);
std::size_t plan_host_room(const Capacity& cap);

// The bonds of one sweep in direction fwd.
std::vector<BondFit> forecast_sweep(const SweepForecastIn& in, bool fwd);

// "[mem-plan]" lines: a header with the room, one line per bond (with `all`; else only the bonds
// that fit in no mode), and a summary.
std::string forecast_table(const std::vector<BondFit>& rows, const SweepForecastIn& in, bool all);

// One "[mem-plan] warning" line per bond that fits in no mode, with its device and host peaks and
// the rooms; a room of 0, which the forecast reads as no limit, is left out.
std::string misfit_warnings(const std::vector<BondFit>& rows, const SweepForecastIn& in);

// Writes the [mem-plan] lines of a forecast to `out` on root: the table only with `all` (profiling
// level 2), the misfit warnings and their count at every level. With strict = 1 a bond that fits in
// no mode then stops the run, on every rank and at every level. Returns the bonds that fit in no
// mode.
int report_forecast(const std::vector<BondFit>& rows,
                    const SweepForecastIn& in,
                    int strict,
                    bool root,
                    bool all,
                    std::FILE* out);

// Forecasts the next sweep, in direction fwd, and reports it with report_forecast on stderr under
// Config::plan_strict. Rank-uniform: every rank computes every rank's figures. Returns the bonds
// that fit in no mode.
int plan_forecast(const SweepForecastIn& in, bool fwd, bool root, bool all);

} // namespace compop
