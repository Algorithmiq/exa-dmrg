// Gate (UHF, spin-unrestricted): feeding a restricted problem through the UHF path as a DEGENERATE
// UHF (alpha == beta, and the mixed alpha-beta block == the same block) must reproduce the restricted
// energy BIT-FOR-BIT. The spin-aware accessor returns the one block regardless of the (s1,s2) spins,
// so every threaded contraction gets the identical value — this catches any wiring bug in the UHF
// storage / accessor / spin-threading that leaves the restricted-equivalent path disturbed. (The real
// spin-pairing, where the blocks differ, is verified against pyscf FCI in examples/qops/uhf_check.py:
// O2 triplet -> FCI to ~1e-12.) Deterministic (single-thread, CPU) so the two must agree exactly.
//
// Usage: test_qops_uhf <fcidump>

#include <omp.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "common/fcidump.hpp"
#include "qops/dmrg_qops.hpp"

using namespace dmrg;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    omp_set_num_threads(1);     // deterministic reductions
    unsetenv("DMRG_QOPS_GPU");  // CPU matvec — deterministic
    unsetenv("DMRG_QOPS_OOC");
    const int M = 20, sweeps = 3;

    const double e_r = run_dmrg_qops(fd, fd.nelec, fd.ms2, M, sweeps);

    // Degenerate UHF: alpha = beta = the restricted block, and the alpha-beta block = the same block.
    FCIDUMP fu = fd;
    fu.uhf = true;
    fu.h1b = fd.h1e;
    fu.h2bb = fd.h2e;
    fu.h2ab = fd.h2e;
    const double e_u = run_dmrg_qops(fu, fu.nelec, fu.ms2, M, sweeps);

    const double d = std::fabs(e_r - e_u);
    const bool ok = (d == 0.0);  // identical blocks + deterministic run → bit-exact
    std::printf("[uhf] E_restricted=%.12f  E_uhf(alpha=beta)=%.12f  |dE|=%.2e  %s\n", e_r, e_u, d,
                ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
