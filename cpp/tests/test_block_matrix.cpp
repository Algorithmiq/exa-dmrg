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

// The block-sparse tensor layer: DenseMatrix, Basis and BlockMatrix.

#include <algorithm>
#include <cmath>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "compop/core/block_matrix.hpp"

using namespace compop;
using Catch::Matchers::WithinAbs;

namespace {

// Fill a block deterministically so the dense comparison is meaningful.
void fill(DenseMatrix& m, double base) {
    for (int i = 0; i < m.rows(); ++i)
        for (int j = 0; j < m.cols(); ++j)
            m(i, j) = base + 10.0 * i + j;
}

double max_abs_diff(const DenseMatrix& a, const DenseMatrix& b) {
    double d = 0.0;
    for (int i = 0; i < a.rows(); ++i)
        for (int j = 0; j < a.cols(); ++j)
            d = std::max(d, std::fabs(a(i, j) - b(i, j)));
    return d;
}

// K --B--> M --A--> L, each operator carrying delta_q = (1,1).
struct Chain {
    Basis K, M, L;
    BlockMatrix Bop, Aop;

    Chain() {
        K.add(SZ(0, 0), 1);
        K.add(SZ(1, 1), 2);
        M.add(SZ(1, 1), 2);
        M.add(SZ(2, 2), 1);
        L.add(SZ(2, 2), 1);
        L.add(SZ(3, 3), 2);

        Bop = BlockMatrix(M, K, SZ(1, 1));
        fill(Bop.block_for(SZ(1, 1), SZ(0, 0)), 1.0);
        fill(Bop.block_for(SZ(2, 2), SZ(1, 1)), 2.0);

        Aop = BlockMatrix(L, M, SZ(1, 1));
        fill(Aop.block_for(SZ(2, 2), SZ(1, 1)), 3.0);
        fill(Aop.block_for(SZ(3, 3), SZ(2, 2)), 4.0);
    }
};

} // namespace

TEST_CASE("the dense product and transpose are the textbook ones") {
    DenseMatrix A(2, 3), B(3, 2);
    A(0, 0) = 1;
    A(0, 1) = 2;
    A(0, 2) = 3;
    A(1, 0) = 4;
    A(1, 1) = 5;
    A(1, 2) = 6;
    B(0, 0) = 1;
    B(0, 1) = 0;
    B(1, 0) = 0;
    B(1, 1) = 1;
    B(2, 0) = 1;
    B(2, 1) = 1;
    const DenseMatrix C = matmul(A, B);
    REQUIRE(C.rows() == 2);
    REQUIRE(C.cols() == 2);
    CHECK_THAT(C(0, 0), WithinAbs(4.0, 1e-12));
    CHECK_THAT(C(0, 1), WithinAbs(5.0, 1e-12));
    CHECK_THAT(C(1, 0), WithinAbs(10.0, 1e-12));
    CHECK_THAT(C(1, 1), WithinAbs(11.0, 1e-12));
    const DenseMatrix T = transpose(A);
    REQUIRE(T.rows() == 3);
    REQUIRE(T.cols() == 2);
    CHECK_THAT(T(2, 1), WithinAbs(6.0, 1e-12));
}

TEST_CASE("a basis merges a repeated sector and indexes its sectors") {
    Basis bk;
    bk.add(SZ(0, 0), 1);
    bk.add(SZ(1, 1), 2);
    bk.add(SZ(1, 1), 1); // merges into the existing sector
    CHECK(bk.size() == 2);
    CHECK(bk.dim(1) == 3);
    CHECK(bk.total_dim() == 4);
    CHECK(bk.find(SZ(1, 1)) == 1);
    CHECK(bk.find(SZ(9, 9)) == -1);
    CHECK(bk.offset(0) == 0);
    CHECK(bk.offset(1) == 1);
}

TEST_CASE("the block-sparse product equals the dense one") {
    const Chain c;
    const BlockMatrix Cop = multiply(c.Aop, c.Bop);
    CHECK(Cop.delta_q() == SZ(2, 2));
    CHECK(Cop.bra().total_dim() == c.L.total_dim());
    CHECK(Cop.ket().total_dim() == c.K.total_dim());

    const DenseMatrix cd = Cop.to_dense();
    const DenseMatrix ref = matmul(c.Aop.to_dense(), c.Bop.to_dense());
    REQUIRE(cd.rows() == ref.rows());
    REQUIRE(cd.cols() == ref.cols());
    CHECK_THAT(max_abs_diff(cd, ref), WithinAbs(0.0, 1e-12));
}

TEST_CASE("a block matrix added to itself equals it scaled by two") {
    const Chain c;
    const BlockMatrix sum = add(c.Aop, c.Aop);
    BlockMatrix scaled = c.Aop;
    scaled.scale(2.0);
    CHECK_THAT(max_abs_diff(sum.to_dense(), scaled.to_dense()), WithinAbs(0.0, 1e-12));
}
