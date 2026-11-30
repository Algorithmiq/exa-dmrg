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
#include <vector>

#include "mpo/core/fcidump.hpp"
#include "mpo/core/full_hamiltonian.hpp"
#include "mpo/dmrg.hpp"
#include "mpo/dmrg_bs.hpp"
#include "test_util.hpp"

using namespace mpo;

// Diagonal Hamiltonian matrix element <det|H_elec|det> from the dense full
// Hamiltonian, for a determinant given by per-site occupations (site 0 is the
// most significant base-4 digit, matching build_full_hamiltonian).
double full_diag(const FCIDUMP& fd, const std::vector<int>& occ) {
    const DenseMatrix H = build_full_hamiltonian(fd);
    long idx = 0;
    for (int o : occ)
        idx = idx * 4 + o;
    return H(static_cast<int>(idx), static_cast<int>(idx));
}

int main(int argc, char** argv) {
    // H4/STO-3G: block-sparse <det|H|det> must equal the dense diagonal element.
    const char* path = argc > 1 ? argv[1] : "tests/data/h4_sto3g.fcidump";
    const FCIDUMP fd = read_fcidump(path);

    const std::vector<std::vector<int>> dets = {
        {3, 3, 0, 0}, // |updn updn 0 0>
        {1, 2, 1, 2}, // |up dn up dn>
        {3, 0, 3, 0},
        {1, 1, 2, 2},
    };
    for (const auto& occ : dets) {
        const double bs = bs_determinant_energy(fd, occ);
        const double ref = full_diag(fd, occ);
        std::printf("det [%d%d%d%d]  block-sparse=%.10f  dense=%.10f  diff=%.2e\n",
                    occ[0],
                    occ[1],
                    occ[2],
                    occ[3],
                    bs,
                    ref,
                    bs - ref);
        CHECK_CLOSE(bs, ref, 1e-10);
    }

    // Full block-sparse sweep must reproduce FCI and agree with the dense engine.
    {
        mpo::DMRGParams p;
        p.max_bond_dim = 200;
        p.n_sweeps = 40;
        const mpo::DMRGResult bs = mpo::run_dmrg_bs(fd, fd.nelec, fd.ms2, p);
        const mpo::DMRGResult de = mpo::run_dmrg(fd, fd.nelec, fd.ms2, p);
        std::printf("H4 sweep: block-sparse=%.10f  dense=%.10f  diff=%.2e\n",
                    bs.energy,
                    de.energy,
                    bs.energy - de.energy);
        CHECK_CLOSE(bs.energy, -2.166387448635, 1e-7); // vs FCI
        CHECK_CLOSE(bs.energy, de.energy, 1e-8);       // vs dense engine
    }
    return dmrg_test::summary();
}
