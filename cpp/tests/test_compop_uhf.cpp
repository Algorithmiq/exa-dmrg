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

// Gate (UHF, spin-unrestricted): feeding a restricted problem through the UHF path as a DEGENERATE
// UHF (alpha == beta, and the mixed alpha-beta block == the same block) must reproduce the restricted
// energy BIT-FOR-BIT. The spin-aware accessor returns the one block regardless of the (s1,s2) spins,
// so every threaded contraction gets the identical value — this catches any wiring bug in the UHF
// storage / accessor / spin-threading that leaves the restricted-equivalent path disturbed. (The real
// spin-pairing, where the blocks differ, is verified against pyscf FCI in examples/compop/uhf_check.py:
// O2 triplet -> FCI to ~1e-12.) Deterministic (single-thread, CPU) so the two must agree exactly.
//
// Usage: test_compop_uhf <fcidump>

#include <omp.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "compop/core/fcidump.hpp"
#include "compop/sweep/driver.hpp"

using namespace compop;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    omp_set_num_threads(1); // deterministic reductions
    unsetenv("COMPOP_GPU"); // CPU matvec — deterministic
    unsetenv("COMPOP_OOC");
    // Every term expanded on its own: grouping the terms of a cost key shares the operators the
    // restricted problem holds once and the UHF problem per spin, so their sums would run in
    // different orders.
    setenv("COMPOP_MATVEC_GROUP", "0", 1);
    const int M = 20, sweeps = 3;

    const double e_r = run_dmrg(fd, fd.nelec, fd.ms2, M, sweeps).energy;

    // Degenerate UHF: alpha = beta = the restricted block, and the alpha-beta block = the same block.
    FCIDUMP fu = fd;
    fu.uhf = true;
    fu.h1b = fd.h1e;
    fu.h2bb = fd.h2e;
    fu.h2ab = fd.h2e;
    const double e_u = run_dmrg(fu, fu.nelec, fu.ms2, M, sweeps).energy;

    const double d = std::fabs(e_r - e_u);
    const bool ok = (d == 0.0); // identical blocks + deterministic run → bit-exact
    std::printf("[uhf] E_restricted=%.12f  E_uhf(alpha=beta)=%.12f  |dE|=%.2e  %s\n", e_r, e_u, d, ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
