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

#include <cstdio>
#include <cstdlib>

#include "compop/core/fcidump.hpp"
#include "compop/core/full_hamiltonian.hpp"
#include "compop/core/linalg.hpp"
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
        const compop::FCIDUMP fd = compop::read_fcidump(argv[k]);
        const compop::DenseMatrix H = compop::full_hamiltonian_in_sector(fd, fd.nelec, fd.ms2);
        const double e = compop::smallest_eigenvalue(H) + fd.ecore;
        const double ref = std::atof(argv[k + 1]);
        std::printf("%-24s E=%.12f  ref=%.12f  diff=%.2e\n", argv[k], e, ref, e - ref);
        CHECK_CLOSE(e, ref, 1e-9);
    }

    return dmrg_test::summary();
}
