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

// build_qc_mpo compresses on the fly.
TEST_CASE("the QC MPO is lossless with an O(K^2) bond dimension") {
    const char* name = GENERATE("h2_sto3g.fcidump", "h4_sto3g.fcidump");
    CAPTURE(name);
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file(name));
    const MPO m = build_qc_mpo(fd);
    CAPTURE(fd.norb, mpo_max_bond(m));
    CHECK_THAT(max_abs_diff(mpo_to_dense(m), build_full_hamiltonian(fd)), WithinAbs(0.0, 1e-9));
    CHECK(mpo_max_bond(m) <= 16 * fd.norb * fd.norb); // not K^4
}

TEST_CASE("recompressing the QC MPO is lossless and does not grow the bond dimension") {
    const char* name = GENERATE("h2_sto3g.fcidump", "h4_sto3g.fcidump");
    CAPTURE(name);
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file(name));
    const MPO m = build_qc_mpo(fd);
    const MPO c = compress_mpo(m);
    CHECK(mpo_max_bond(c) <= mpo_max_bond(m));
    CHECK_THAT(max_abs_diff(mpo_to_dense(c), build_full_hamiltonian(fd)), WithinAbs(0.0, 1e-9));
}
