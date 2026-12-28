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
#include "mpo/core/site.hpp"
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

TEST_CASE("a product operator MPO densifies to the Kronecker product") {
    const SiteOperators so = make_site_operators();
    const DenseMatrix I = so.identity.to_dense();
    const DenseMatrix nup = so.n_up.to_dense();
    const MPO m = product_operator_mpo({nup, I});
    CHECK_THAT(max_abs_diff(mpo_to_dense(m), kron(nup, I)), WithinAbs(0.0, 1e-12));
}

TEST_CASE("the product of MPOs composes the operators") {
    const SiteOperators so = make_site_operators();
    const DenseMatrix I = so.identity.to_dense();
    const DenseMatrix cu = so.cre_up.to_dense();
    const DenseMatrix du = so.des_up.to_dense();
    // a^dag_up a_up on site 0
    const MPO prod = mpo_multiply(product_operator_mpo({cu, I}), product_operator_mpo({du, I}));
    CHECK_THAT(max_abs_diff(mpo_to_dense(prod), kron(matmul(cu, du), I)), WithinAbs(0.0, 1e-12));
}

TEST_CASE("the sum of an MPO with itself is the MPO scaled by two") {
    const SiteOperators so = make_site_operators();
    const DenseMatrix I = so.identity.to_dense();
    const DenseMatrix nup = so.n_up.to_dense();
    const MPO sum = mpo_add(product_operator_mpo({nup, I}), product_operator_mpo({nup, I}));
    MPO twice = product_operator_mpo({nup, I});
    mpo_scale(twice, 2.0);
    CHECK_THAT(max_abs_diff(mpo_to_dense(sum), mpo_to_dense(twice)), WithinAbs(0.0, 1e-12));
}

TEST_CASE("the QC Hamiltonian MPO contracts to the full Hamiltonian") {
    const char* name = GENERATE("h2_sto3g.fcidump", "h4_sto3g.fcidump");
    CAPTURE(name);
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file(name));
    const DenseMatrix mh = mpo_to_dense(build_qc_mpo(fd));
    const DenseMatrix fh = build_full_hamiltonian(fd);
    CHECK_THAT(max_abs_diff(mh, fh), WithinAbs(0.0, 1e-10));
}
