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

#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "mpo/core/fcidump.hpp"
#include "mpo/core/full_hamiltonian.hpp"
#include "mpo/dmrg.hpp"
#include "mpo/dmrg_bs.hpp"
#include "test_support.hpp"

using namespace mpo;
using Catch::Matchers::WithinAbs;

namespace {
const FCIDUMP& h4() {
    static const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    return fd;
}

// <det|H_elec|det> from the dense full Hamiltonian, for per-site occupations (site 0 is the most
// significant base-4 digit, as in build_full_hamiltonian).
double full_diag(const FCIDUMP& fd, const std::vector<int>& occ) {
    const DenseMatrix H = build_full_hamiltonian(fd);
    long idx = 0;
    for (int o : occ)
        idx = idx * 4 + o;
    return H(static_cast<int>(idx), static_cast<int>(idx));
}
} // namespace

TEST_CASE("the block-sparse determinant energy equals the dense diagonal element") {
    const std::vector<int> occ = GENERATE(std::vector<int>{3, 3, 0, 0},
                                          std::vector<int>{1, 2, 1, 2},
                                          std::vector<int>{3, 0, 3, 0},
                                          std::vector<int>{1, 1, 2, 2});
    CAPTURE(occ);
    const FCIDUMP& fd = h4();
    CHECK_THAT(bs_determinant_energy(fd, occ), WithinAbs(full_diag(fd, occ), 1e-10));
}

TEST_CASE("the block-sparse sweep reproduces FCI and the dense engine") {
    const FCIDUMP& fd = h4();
    DMRGParams p;
    p.max_bond_dim = 200;
    p.n_sweeps = 40;
    const DMRGResult bs = run_dmrg_bs(fd, fd.nelec, fd.ms2, p);
    const DMRGResult de = run_dmrg(fd, fd.nelec, fd.ms2, p);
    CHECK_THAT(bs.energy, WithinAbs(exa_dmrg_test::fci_h4_sto3g, 1e-7));
    CHECK_THAT(bs.energy, WithinAbs(de.energy, 1e-8));
}
