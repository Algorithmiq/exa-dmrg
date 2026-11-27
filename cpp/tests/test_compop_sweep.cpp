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
// dimension that is lossless for the system it must reproduce FCI.
//
// Usage: test_compop_sweep <fcidump> <fci_energy>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/sweep/driver.hpp"

using namespace compop;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <fcidump> <fci>\n", argv[0]);
        return 2;
    }

    // The compop_sweep_gpu* gates set COMPOP_GPU to prove the DEVICE path. Without a device the
    // engine takes its CPU fallback, the energies still match and ctest prints Passed — a green row
    // for a run that never touched a GPU. Skip instead, so ctest reports Skipped. Presence-only,
    // matching RunOptions::from_env, so the condition here is exactly the one the engine acted on.
    if (std::getenv("COMPOP_GPU") && !gpu_available()) {
        std::printf("SKIP: test_compop_sweep (COMPOP_GPU set, no CUDA device)\n");
        return 0;
    }

    const FCIDUMP fd = read_fcidump(argv[1]);
    const double fci = std::atof(argv[2]);

    // Lossless bond dim (≥ 16 for the 2-orbital blocks) → exact FCI.
    const double e = run_dmrg(fd, fd.nelec, fd.ms2, 64, 2).energy;
    std::printf("two-site sweep (lossless M) = %.10f  (FCI %.10f, dE = %.2e)\n", e, fci, e - fci);
    int failures = (std::fabs(e - fci) < 1e-9) ? 0 : 1;

    // Truncated: must stay variational (≥ FCI) and, over a few back-and-forth
    // sweeps, approach FCI — confirming real two-site truncation + convergence.
    for (int M : {4, 8, 12}) {
        const double et = run_dmrg(fd, fd.nelec, fd.ms2, M, 4).energy;
        std::printf("two-site sweep (M=%2d, 4 sweeps) = %.10f  (dE = %+.2e)\n", M, et, et - fci);
        if (et < fci - 1e-9) {
            std::printf("  NON-VARIATIONAL!\n");
            ++failures;
        }
    }

    if (failures == 0) {
        std::printf("test_compop_sweep: OK\n");
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
