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

// Gate (out-of-core compop): a full block-sparse DMRG with COMPOP_OOC=1 — renormalized
// blocks paged to disk, only an O(1-bond) sliding window resident — yields the EXACT same energy as
// the in-memory path. Run deterministically (single-thread, CPU matvec) so the two must agree
// bit-for-bit: this catches any staleness / wrong-eviction bug in the sliding-window paging that a
// non-deterministic GPU/threaded run (where the under-converged energy wobbles ~1e-5) would mask.
//
// Usage: test_compop_ooc <fcidump>

#include <omp.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "compop/core/fcidump.hpp"
#include "compop/sweep/driver.hpp"

using namespace compop;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    omp_set_num_threads(1); // deterministic reductions (no thread-order FP variation)
    unsetenv("COMPOP_GPU"); // CPU matvec — deterministic
    const int M = 20, sweeps = 3;

    unsetenv("COMPOP_OOC");
    const double e_mem = run_dmrg(fd, fd.nelec, fd.ms2, M, sweeps).energy;

    const std::string scratch = std::filesystem::temp_directory_path().string();
    setenv("COMPOP_SCRATCH", scratch.c_str(), 1);
    setenv("COMPOP_OOC", "1", 1);
    const double e_ooc = run_dmrg(fd, fd.nelec, fd.ms2, M, sweeps).energy;

    const double d = std::fabs(e_mem - e_ooc);
    const bool ok = (d == 0.0); // deterministic run + bit-identical block serialization → exact
    std::printf("[ooc] E_inmem=%.12f  E_ooc=%.12f  |dE|=%.2e  %s\n", e_mem, e_ooc, d, ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
