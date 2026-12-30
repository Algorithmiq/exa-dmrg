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

// Single-site states and second-quantized operators: the fermion algebra on one site.

#include <algorithm>
#include <cmath>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "compop/core/site.hpp"

using namespace compop;
using Catch::Matchers::WithinAbs;

namespace {

DenseMatrix dadd(const DenseMatrix& a, const DenseMatrix& b) {
    DenseMatrix c(a.rows(), a.cols(), 0.0);
    for (std::size_t n = 0; n < c.data().size(); ++n)
        c.data()[n] = a.data()[n] + b.data()[n];
    return c;
}

// Anticommutator {A, B} = AB + BA.
DenseMatrix anticomm(const DenseMatrix& a, const DenseMatrix& b) {
    return dadd(matmul(a, b), matmul(b, a));
}

double max_abs(const DenseMatrix& a) {
    double m = 0.0;
    for (double x : a.data())
        m = std::max(m, std::fabs(x));
    return m;
}

double max_abs_diff(const DenseMatrix& a, const DenseMatrix& b) {
    double d = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
    return d;
}

// The dense forms of the site operators.
struct Dense {
    SiteOperators op = make_site_operators();
    DenseMatrix I = op.identity.to_dense();
    DenseMatrix cu = op.cre_up.to_dense();
    DenseMatrix cd = op.cre_dn.to_dense();
    DenseMatrix au = op.des_up.to_dense();
    DenseMatrix ad = op.des_dn.to_dense();
};

} // namespace

TEST_CASE("the site basis has four one-state sectors") {
    const SiteOperators op = make_site_operators();
    CHECK(op.basis.size() == 4);
    CHECK(op.basis.total_dim() == 4);
    CHECK(op.basis.find(SZ(2, 0)) == 3);
}

TEST_CASE("the site operators change the quantum numbers by one particle and one spin") {
    const SiteOperators op = make_site_operators();
    CHECK(op.cre_up.delta_q() == SZ(1, 1));
    CHECK(op.cre_dn.delta_q() == SZ(1, -1));
    CHECK(op.des_up.delta_q() == SZ(-1, -1));
    CHECK(op.des_dn.delta_q() == SZ(-1, 1));
}

TEST_CASE("annihilation is the adjoint of creation") {
    const Dense d;
    CHECK_THAT(max_abs_diff(d.au, transpose(d.cu)), WithinAbs(0.0, 1e-12));
    CHECK_THAT(max_abs_diff(d.ad, transpose(d.cd)), WithinAbs(0.0, 1e-12));
}

TEST_CASE("the site operators obey the canonical anticommutation relations") {
    const Dense d;
    CHECK_THAT(max_abs_diff(anticomm(d.au, d.cu), d.I), WithinAbs(0.0, 1e-12)); // {a_up, a^d_up}=1
    CHECK_THAT(max_abs_diff(anticomm(d.ad, d.cd), d.I), WithinAbs(0.0, 1e-12)); // {a_dn, a^d_dn}=1
    CHECK_THAT(max_abs(anticomm(d.au, d.cd)), WithinAbs(0.0, 1e-12));           // {a_up, a^d_dn}=0
    CHECK_THAT(max_abs(anticomm(d.au, d.ad)), WithinAbs(0.0, 1e-12));           // {a_up, a_dn}=0
    CHECK_THAT(max_abs(anticomm(d.cu, d.cd)), WithinAbs(0.0, 1e-12));           // {a^d_up,a^d_dn}=0
    CHECK_THAT(max_abs(matmul(d.au, d.au)), WithinAbs(0.0, 1e-12));             // a_up^2 = 0
    CHECK_THAT(max_abs(matmul(d.cu, d.cu)), WithinAbs(0.0, 1e-12));             // (a^d_up)^2 = 0
}

TEST_CASE("the number operators are creation times annihilation") {
    const Dense d;
    CHECK_THAT(max_abs_diff(d.op.n_up.to_dense(), matmul(d.cu, d.au)), WithinAbs(0.0, 1e-12));
    CHECK_THAT(max_abs_diff(d.op.n_dn.to_dense(), matmul(d.cd, d.ad)), WithinAbs(0.0, 1e-12));
}

TEST_CASE("the parity is diagonal and anticommutes with the odd operators") {
    const Dense d;
    const DenseMatrix P = d.op.parity.to_dense();
    CHECK_THAT(P(0, 0), WithinAbs(1.0, 1e-12));
    CHECK_THAT(P(1, 1), WithinAbs(-1.0, 1e-12));
    CHECK_THAT(P(2, 2), WithinAbs(-1.0, 1e-12));
    CHECK_THAT(P(3, 3), WithinAbs(1.0, 1e-12));
    CHECK_THAT(max_abs(anticomm(P, d.cu)), WithinAbs(0.0, 1e-12)); // {P, a^d_up} = 0
    CHECK_THAT(max_abs(anticomm(P, d.ad)), WithinAbs(0.0, 1e-12)); // {P, a_dn}   = 0
}
