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

// The context of one run: what every component of the run computes with, chosen once at the run's
// start. The header names its members only, so any layer can take a context by reference and
// include the headers of the members it reads.

namespace compop {

struct Config;
struct SymmetryRules;
struct Device;
struct Comm;
struct DeviceColl;
class Distribution;
class RunMemory;
class Profiler;
struct Residency;

// Built for each run_dmrg call (make_run_context, cpp/src/compop/sweep/run_setup.hpp). Every member is
// the same on every rank except where it names this rank's own share: the device index, the
// profiler's timers and peaks.
struct RunContext {
    const Config& cfg;        // rank 0's configuration
    const SymmetryRules& sym; // the labels of the run
    const Device& dev;        // host or device, the same kind on every rank
    const Comm& comm;         // the communicator of the run
    const DeviceColl& coll;   // the transport of the device collectives
    const Distribution& dist; // the owner maps and the completions
    RunMemory& mem;           // capacities, ledger phases and the bond's forecast
    Profiler& prof;           // verbosity, timers and the figures of the summaries
    Residency& res;           // the run's device residency (regions, streamed layout, parked source)
};

// The run in progress, nullptr outside a run. compop_cfg(), compop_mpi() and compop_residency()
// forward to it, and the probes the lower layers call without a context record into its profiler.
const RunContext* current_run();
// The storage behind the configuration of the run in progress (nullptr outside a run):
// compop_cfg_set writes it as well.
Config* current_run_config();

// Makes `ctx` the run in progress for its lifetime, then the previous one again. `cfg` is the
// storage ctx.cfg refers to.
class RunScope {
public:
    RunScope(const RunContext& ctx, Config& cfg);
    ~RunScope();
    RunScope(const RunScope&) = delete;
    RunScope& operator=(const RunScope&) = delete;

private:
    const RunContext* prev_;
    Config* prev_cfg_;
};

} // namespace compop
