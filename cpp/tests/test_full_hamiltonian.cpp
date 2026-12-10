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

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "compop/core/fcidump.hpp"
#include "compop/core/full_hamiltonian.hpp"
#include "compop/core/linalg.hpp"
#include "test_support.hpp"

using Catch::Matchers::WithinAbs;

// The full many-body Hamiltonian in the (nelec, ms2) sector has the FCI ground-state energy: the
// integral conventions and the fermion signs, without the MPO or the sweep.
TEST_CASE("the lowest eigenvalue of the full Hamiltonian is the FCI energy") {
    const auto [name, fci] = GENERATE(table<const char*, double>({
        {"h2_sto3g.fcidump", exa_dmrg_test::fci_h2_sto3g},
        {"h4_sto3g.fcidump", exa_dmrg_test::fci_h4_sto3g},
    }));
    CAPTURE(name);
    const compop::FCIDUMP fd = compop::read_fcidump(exa_dmrg_test::data_file(name));
    const compop::DenseMatrix H = compop::full_hamiltonian_in_sector(fd, fd.nelec, fd.ms2);
    CHECK_THAT(compop::smallest_eigenvalue(H) + fd.ecore, WithinAbs(fci, 1e-9));
}
