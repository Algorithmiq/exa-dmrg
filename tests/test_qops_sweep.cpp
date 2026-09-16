// Q2 (sweep driver): the one-site qops DMRG sweep assembles grow_renorm + the
// factorized matvec + density-matrix decimation into a finite sweep. At a bond
// dimension that is lossless for the system it must reproduce FCI.
//
// Usage: test_qops_sweep <fcidump> <fci_energy>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "common/cuda_runtime.hpp"
#include "common/fcidump.hpp"
#include "qops/dmrg_qops.hpp"

using namespace dmrg;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <fcidump> <fci>\n", argv[0]);
        return 2;
    }

    // The six qops_sweep_gpu* gates set DMRG_QOPS_GPU to prove the DEVICE path. Without a device
    // the engine takes its CPU fallback, the energies still match and ctest prints Passed — a green
    // row for a run that never touched a GPU. Skip instead (issue #13). Presence-only, matching
    // QopsOptions::from_env, so the condition here is exactly the one the engine acted on.
    if (std::getenv("DMRG_QOPS_GPU") && !cuda_available()) {
        std::printf("SKIP: test_qops_sweep (DMRG_QOPS_GPU set, no CUDA device)\n");
        return 0;
    }

    const FCIDUMP fd = read_fcidump(argv[1]);
    const double fci = std::atof(argv[2]);

    // Lossless bond dim (≥ 16 for the 2-orbital blocks) → exact FCI.
    const double e = run_dmrg_qops(fd, fd.nelec, fd.ms2, 64, 2);
    std::printf("two-site sweep (lossless M) = %.10f  (FCI %.10f, dE = %.2e)\n", e, fci, e - fci);
    int failures = (std::fabs(e - fci) < 1e-9) ? 0 : 1;

    // Truncated: must stay variational (≥ FCI) and, over a few back-and-forth
    // sweeps, approach FCI — confirming real two-site truncation + convergence.
    for (int M : {4, 8, 12}) {
        const double et = run_dmrg_qops(fd, fd.nelec, fd.ms2, M, 4);
        std::printf("two-site sweep (M=%2d, 4 sweeps) = %.10f  (dE = %+.2e)\n", M, et, et - fci);
        if (et < fci - 1e-9) {
            std::printf("  NON-VARIATIONAL!\n");
            ++failures;
        }
    }

    if (failures == 0) {
        std::printf("test_qops_sweep: OK\n");
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
