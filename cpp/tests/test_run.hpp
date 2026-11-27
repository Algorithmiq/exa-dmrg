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

// The run context of the tests that call the engine's components directly, outside run_dmrg: the
// process's configuration and communicator, the owner maps over that communicator, the device when
// the process has one, and a run memory whose capacity is the device baseline (no bond plans).

#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/memory/capacity.hpp"
#include "compop/memory/query.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/config.hpp"
#include "compop/util/profiler.hpp"
#include "compop/util/run_context.hpp"

namespace dmrg_test {

struct TestRun {
    explicit TestRun(compop::SymMode m)
        : dist(compop::symmetry_rules(m), compop::compop_mpi()),
          ctx{compop::compop_cfg(), compop::symmetry_rules(m), dev, compop::compop_mpi(), coll, dist, mem, prof, res} {
        dev.gpu = compop::gpu_available();
        compop::Capacity c;
        c.device_free = compop::mem_device_baseline();
        mem.set_capacity(c);
    }
    TestRun(const TestRun&) = delete;
    TestRun& operator=(const TestRun&) = delete;

    compop::Device dev;
    compop::DeviceColl coll;
    compop::RunMemory mem;
    compop::Profiler prof;
    compop::Residency res;
    compop::Dist1D dist;
    compop::RunContext ctx;
};

// The run of mode m for the test process, one per mode (never destroyed: it outlives the device
// and the communicator teardown at exit).
inline TestRun& test_run_state(compop::SymMode m) {
    static TestRun* runs[3] = {nullptr, nullptr, nullptr};
    TestRun*& r = runs[static_cast<int>(m)];
    if (!r)
        r = new TestRun(m);
    return *r;
}

// The context of that run.
inline const compop::RunContext& test_run(compop::SymMode m = compop::SymMode::U1) {
    return test_run_state(m).ctx;
}

} // namespace dmrg_test
