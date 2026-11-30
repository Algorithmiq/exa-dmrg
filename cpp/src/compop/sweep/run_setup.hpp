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

// The process side of a run: its context and the objects the context refers to. Private to
// cpp/src/compop.
#pragma once

#include <memory>
#include <optional>

#include "compop/backend/device.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/store/residency.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/noise.hpp"
#include "compop/util/config.hpp"
#include "compop/util/profiler.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

// What make_run_context sets up for one run_dmrg call: the options with rank 0's broadcast fields,
// the noise schedule, the device, the device collectives, the memory and the profiler, the
// context over them and the scope that makes it the run in progress; the run's communicator is
// active from the start of the setup. The run's symmetry and owner maps are in the context. Not
// movable: the context refers to the members.
struct RunEnv {
    RunEnv() = default;
    RunEnv(const RunEnv&) = delete;
    RunEnv& operator=(const RunEnv&) = delete;

    std::optional<CommScope> comm_scope; // the run's communicator while the run is set up
    RunOptions opts;
    std::optional<NoiseSchedule> noise;
    Device dev;
    DeviceColl coll;
    RunMemory mem;
    Profiler prof;
    Residency res;
    // The distribution: one of the two.
    std::optional<Dist1D> dist1d;
    std::optional<Dist2D> dist2d;
    std::unique_ptr<RunContext> ctx;
    std::optional<RunScope> scope;
};

// The process setup of a run on the integrals fd for n_sweeps sweeps, in this order: the
// communicator, the check of the environment, the broadcast of rank 0's options and noise
// schedule, the configuration, the symmetry mode, the distribution and its owner maps, this rank's
// device and the check that every rank has one, the threads, the allocator policy, the host-memory
// sampler, the verbosity, the device vote, the device collectives (with the 2D grid's axes) and
// the capacities. Collective.
std::unique_ptr<RunEnv> make_run_context(const FCIDUMP& fd, int n_sweeps, const RunOptions& opts_in);

// Makes the run's verbosity the process's: the host buckets (cprof_on), the matvec's (bsprof_on) and
// the grow's device timers, and the level the per-bond markers print at (prof_level).
void publish_profiling(const Profiler& prof);

} // namespace compop
