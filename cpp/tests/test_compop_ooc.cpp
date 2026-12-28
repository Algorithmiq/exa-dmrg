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

// Out-of-core sweep: a full block-sparse DMRG with COMPOP_OOC=1 (renormalized blocks paged to disk,
// only an O(1)-bond sliding window resident) gives exactly the energy of the in-memory path. CPU,
// one thread, so the two agree to the bit: this catches a stale or wrongly evicted block that a
// threaded or GPU run, whose under-converged energy wobbles by about 1e-5, would mask. Under MPI
// every rank pages its own replica into its own scratch directory, and every check is the verdict
// of all the ranks.

#include <omp.h>

#include <cstdlib>
#include <filesystem>
#include <string>

#include <catch2/catch_test_macros.hpp>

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

void check_ooc_equals_in_memory(const char* fixture) {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file(fixture));
    omp_set_num_threads(1); // deterministic reductions
    unsetenv("COMPOP_GPU"); // CPU matvec, deterministic
    const int M = 20, sweeps = 3;

    unsetenv("COMPOP_OOC");
    const double e_mem = run_dmrg(fd, fd.nelec, fd.ms2, M, sweeps).energy;

    const std::string scratch = std::filesystem::temp_directory_path().string();
    setenv("COMPOP_SCRATCH", scratch.c_str(), 1);
    setenv("COMPOP_OOC", "1", 1);
    const double e_ooc = run_dmrg(fd, fd.nelec, fd.ms2, M, sweeps).energy;
    unsetenv("COMPOP_OOC");

    CAPTURE(e_mem, e_ooc);
    CHECK(on_all_ranks(e_ooc == e_mem)); // a deterministic run and a bit-exact serialization
}

} // namespace

TEST_CASE("the out-of-core energy of H4 equals the in-memory one") {
    check_ooc_equals_in_memory("h4_sto3g.fcidump");
}

TEST_CASE("the out-of-core energy of N2 equals the in-memory one") {
    check_ooc_equals_in_memory("n2_sto3g.fcidump");
}
