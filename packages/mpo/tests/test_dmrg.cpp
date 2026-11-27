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

#include "mpo/core/fcidump.hpp"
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
        const mpo::FCIDUMP fd = mpo::read_fcidump(argv[k]);
        mpo::DMRGParams p;
        p.max_bond_dim = 200;
        p.n_sweeps = 40;
        p.energy_tol = 1e-11;
        const mpo::DMRGResult r = mpo::run_dmrg(fd, fd.nelec, fd.ms2, p);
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
