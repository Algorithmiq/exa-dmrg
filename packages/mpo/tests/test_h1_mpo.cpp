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

#include <algorithm>
#include <cmath>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "mpo/core/fcidump.hpp"
#include "mpo/core/full_hamiltonian.hpp"
#include "mpo/mpo.hpp"
#include "test_support.hpp"

using namespace mpo;
using Catch::Matchers::WithinAbs;

namespace {
double max_abs_diff(const DenseMatrix& a, const DenseMatrix& b) {
    double m = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        m = std::max(m, std::fabs(a.data()[n] - b.data()[n]));
    return m;
}
} // namespace

TEST_CASE("the one-electron fork MPO equals the full one-electron Hamiltonian") {
    const char* name = GENERATE("h2_sto3g.fcidump", "h4_sto3g.fcidump");
    CAPTURE(name);
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file(name));
    // the full Hamiltonian with the two-electron part zeroed
    FCIDUMP fd1 = fd;
    std::fill(fd1.h2e.begin(), fd1.h2e.end(), 0.0);
    const MPO m = build_qc_h1_mpo(fd);
    CHECK_THAT(max_abs_diff(mpo_to_dense(m), build_full_hamiltonian(fd1)), WithinAbs(0.0, 1e-12));
}

TEST_CASE("the one-electron fork MPO has bond dimension 4K+2") {
    const char* name = GENERATE("h2_sto3g.fcidump", "h4_sto3g.fcidump");
    CAPTURE(name);
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file(name));
    const MPO m = build_qc_h1_mpo(fd);
    CHECK(mpo_max_bond(m) == 4 * fd.norb + 2);
}
