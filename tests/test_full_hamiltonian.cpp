#include <cstdio>
#include <cstdlib>

#include "common/fcidump.hpp"
#include "common/full_hamiltonian.hpp"
#include "common/linalg.hpp"
#include "test_util.hpp"

// Builds the full many-body Hamiltonian from an FCIDUMP in the (nelec, ms2)
// sector and checks its ground-state energy against a PySCF FCI reference.
// This validates the integral conventions and fermion signs independently of
// the MPO and the DMRG sweep.
//
// args: <fcidump> <E_FCI> [<fcidump> <E_FCI> ...]
int main(int argc, char** argv) {
    if (argc < 3 || (argc % 2) != 1) {
        std::printf("usage: test_full_hamiltonian <fcidump> <E_FCI> ...\n");
        return 2;
    }

    for (int k = 1; k + 1 < argc; k += 2) {
        const dmrg::FCIDUMP fd = dmrg::read_fcidump(argv[k]);
        const dmrg::DenseMatrix H =
            dmrg::full_hamiltonian_in_sector(fd, fd.nelec, fd.ms2);
        const double e = dmrg::smallest_eigenvalue(H) + fd.ecore;
        const double ref = std::atof(argv[k + 1]);
        std::printf("%-24s E=%.12f  ref=%.12f  diff=%.2e\n", argv[k], e, ref,
                    e - ref);
        CHECK_CLOSE(e, ref, 1e-9);
    }

    return dmrg_test::summary();
}
