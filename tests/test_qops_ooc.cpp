// Gate (out-of-core qops, stage 3): a full block-sparse DMRG with DMRG_QOPS_OOC=1 — renormalized
// blocks paged to disk, only an O(1-bond) sliding window resident — yields the EXACT same energy as
// the in-memory path. Run deterministically (single-thread, CPU matvec) so the two must agree
// bit-for-bit: this catches any staleness / wrong-eviction bug in the sliding-window paging that a
// non-deterministic GPU/threaded run (where the under-converged energy wobbles ~1e-5) would mask.
//
// Usage: test_qops_ooc <fcidump>

#include <omp.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "common/fcidump.hpp"
#include "qops/dmrg_qops.hpp"

using namespace dmrg;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    omp_set_num_threads(1);          // deterministic reductions (no thread-order FP variation)
    setenv("DMRG_QOPS_BS", "1", 1);  // block-sparse path (out-of-core requires it)
    unsetenv("DMRG_QOPS_GPU");       // CPU matvec — deterministic
    const int M = 20, sweeps = 3;

    unsetenv("DMRG_QOPS_OOC");
    const double e_mem = run_dmrg_qops(fd, fd.nelec, fd.ms2, M, sweeps);

    const std::string scratch = std::filesystem::temp_directory_path().string();
    setenv("DMRG_QOPS_SCRATCH", scratch.c_str(), 1);
    setenv("DMRG_QOPS_OOC", "1", 1);
    const double e_ooc = run_dmrg_qops(fd, fd.nelec, fd.ms2, M, sweeps);

    const double d = std::fabs(e_mem - e_ooc);
    const bool ok = (d == 0.0);  // deterministic run + bit-identical block serialization → exact
    std::printf("[ooc] E_inmem=%.12f  E_ooc=%.12f  |dE|=%.2e  %s\n", e_mem, e_ooc, d,
                ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
