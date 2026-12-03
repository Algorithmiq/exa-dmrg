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

// Sweep driver: the one-site compop DMRG sweep assembles grow_renorm + the
// factorized matvec + density-matrix decimation into a finite sweep. At a bond
// dimension that is lossless for the system it must reproduce FCI (H4/STO-3G).
//
// The gates run the whole program under environment variants (COMPOP_GPU, the forming, reduce
// and split settings) and above one rank, so every check is the verdict of all the ranks.

#include <cmath>
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/sweep/driver.hpp"
#include "test_support.hpp"

using namespace compop;

namespace {
// true when `ok` holds on every rank
bool on_all_ranks(bool ok) {
    int all = ok ? 1 : 0;
    compop_allreduce_min(all);
    return all != 0;
}

// The compop_sweep_gpu* gates set COMPOP_GPU to prove the device path. Without a device the engine
// takes its CPU fallback and the energies still match, so the cases skip instead of passing.
// Presence only, as RunOptions::from_env reads it, so the condition is the one the engine acts on.
bool device_asked_but_absent() {
    return std::getenv("COMPOP_GPU") && !gpu_available();
}
} // namespace

TEST_CASE("a sweep at a lossless bond dimension reaches FCI") {
    if (device_asked_but_absent())
        EXA_DMRG_SKIP("COMPOP_GPU set, no CUDA device");
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    // M = 64 is lossless (>= 16 for the 2-orbital blocks)
    const double e = run_dmrg(fd, fd.nelec, fd.ms2, 64, 2).energy;
    CAPTURE(e, e - exa_dmrg_test::fci_h4_sto3g);
    CHECK(on_all_ranks(std::fabs(e - exa_dmrg_test::fci_h4_sto3g) < 1e-9));
}

TEST_CASE("truncated sweeps stay variational") {
    if (device_asked_but_absent())
        EXA_DMRG_SKIP("COMPOP_GPU set, no CUDA device");
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    const int M = GENERATE(4, 8, 12);
    const double e = run_dmrg(fd, fd.nelec, fd.ms2, M, 4).energy;
    CAPTURE(M, e, e - exa_dmrg_test::fci_h4_sto3g);
    CHECK(on_all_ranks(e >= exa_dmrg_test::fci_h4_sto3g - 1e-9));
}
