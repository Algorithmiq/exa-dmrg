#include <cstdio>
#include <cstdlib>

#include "common/fcidump.hpp"
#include "mpo/dmrg.hpp"
#include "test_util.hpp"

// Runs two-site DMRG and checks the ground-state energy against a PySCF FCI
// reference (L0). With a bond dimension large enough to be exact for these
// tiny systems, DMRG must reproduce FCI.
//
// args: <fcidump> <E_FCI> [<fcidump> <E_FCI> ...]
int main(int argc, char** argv) {
    if (argc < 3 || (argc % 2) != 1) {
        std::printf("usage: test_dmrg <fcidump> <E_FCI> ...\n");
        return 2;
    }

    for (int k = 1; k + 1 < argc; k += 2) {
        const dmrg::FCIDUMP fd = dmrg::read_fcidump(argv[k]);
        dmrg::DMRGParams p;
        p.max_bond_dim = 200;
        p.n_sweeps = 40;
        p.energy_tol = 1e-11;
        const dmrg::DMRGResult r = dmrg::run_dmrg(fd, fd.nelec, fd.ms2, p);
        const double ref = std::atof(argv[k + 1]);
        std::printf("%-24s E=%.12f  ref=%.12f  diff=%.2e  chi=%d  sweeps=%zu\n",
                    argv[k],
                    r.energy,
                    ref,
                    r.energy - ref,
                    r.max_bond,
                    r.sweep_energies.size());
        CHECK_CLOSE(r.energy, ref, 1e-7);
    }

    return dmrg_test::summary();
}
