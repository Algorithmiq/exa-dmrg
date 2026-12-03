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

// Spin-unrestricted path: a restricted problem fed through it as a degenerate UHF (alpha == beta,
// and the mixed alpha-beta block the same block) gives the restricted energy to the bit. The
// spin-aware accessor returns the one block whatever the spins, so every contraction sees the
// same value, and a wiring fault of the UHF storage, accessor or spin threading shows. The real
// spin pairing, where the blocks differ, is checked against pyscf FCI in
// examples/compop/uhf_check.py. CPU, one thread, so the two runs agree exactly.

#include <omp.h>

#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include "compop/core/fcidump.hpp"
#include "compop/sweep/driver.hpp"
#include "test_support.hpp"

using namespace compop;

TEST_CASE("a degenerate UHF gives the restricted energy to the bit") {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("n2_sto3g.fcidump"));
    omp_set_num_threads(1); // deterministic reductions
    unsetenv("COMPOP_GPU"); // CPU matvec, deterministic
    unsetenv("COMPOP_OOC");
    const int M = 20, sweeps = 3;

    const double e_r = run_dmrg(fd, fd.nelec, fd.ms2, M, sweeps).energy;

    FCIDUMP fu = fd;
    fu.uhf = true;
    fu.h1b = fd.h1e;
    fu.h2bb = fd.h2e;
    fu.h2ab = fd.h2e;
    const double e_u = run_dmrg(fu, fu.nelec, fu.ms2, M, sweeps).energy;

    CHECK(e_u == e_r);
}
