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

// The dense symmetric eigensolver (LAPACK wrapper).

#include <cmath>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "compop/core/linalg.hpp"

using namespace compop;
using Catch::Matchers::WithinAbs;

namespace {

// [[2,1],[1,2]]: eigenvalues 1 and 3, eigenvector (1,-1)/sqrt(2) for 1.
DenseMatrix two_by_two() {
    DenseMatrix B(2, 2, 0.0);
    B(0, 0) = 2.0;
    B(0, 1) = 1.0;
    B(1, 0) = 1.0;
    B(1, 1) = 2.0;
    return B;
}

} // namespace

TEST_CASE("the eigenvalues of a diagonal matrix are its sorted diagonal") {
    DenseMatrix A(3, 3, 0.0);
    A(0, 0) = 2.0;
    A(1, 1) = 1.0;
    A(2, 2) = 3.0;
    std::vector<double> ev;
    eigh(A, ev);
    REQUIRE(static_cast<int>(ev.size()) == 3);
    CHECK_THAT(ev[0], WithinAbs(1.0, 1e-12));
    CHECK_THAT(ev[1], WithinAbs(2.0, 1e-12));
    CHECK_THAT(ev[2], WithinAbs(3.0, 1e-12));
}

TEST_CASE("eigh gives the eigenvalues and eigenvectors of a symmetric matrix") {
    const DenseMatrix B = two_by_two();
    std::vector<double> eb;
    DenseMatrix V;
    eigh(B, eb, &V);
    REQUIRE(eb.size() == 2);
    REQUIRE(V.rows() == 2);
    REQUIRE(V.cols() >= 1);
    CHECK_THAT(eb[0], WithinAbs(1.0, 1e-12));
    CHECK_THAT(eb[1], WithinAbs(3.0, 1e-12));
    CHECK_THAT(std::fabs(V(0, 0)), WithinAbs(0.70710678118655, 1e-9));
    CHECK_THAT(std::fabs(V(1, 0)), WithinAbs(0.70710678118655, 1e-9));
    CHECK_THAT(V(0, 0) + V(1, 0), WithinAbs(0.0, 1e-9)); // opposite signs
}

TEST_CASE("smallest_eigenvalue is the lowest eigenvalue") {
    CHECK_THAT(smallest_eigenvalue(two_by_two()), WithinAbs(1.0, 1e-12));
}
