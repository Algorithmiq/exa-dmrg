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
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "mpo/mps.hpp"

using namespace mpo;
using Catch::Matchers::WithinAbs;

TEST_CASE("a product state has unit norm and the sector of its occupations") {
    // |updn, updn, 0, 0>: N=4, 2Sz=0.
    const MPS a = make_product_mps({3, 3, 0, 0});
    CHECK(a.size() == 4);
    CHECK(a.target() == SZ(4, 0));
    CHECK_THAT(norm(a), WithinAbs(1.0, 1e-12));
    CHECK_THAT(overlap(a, a), WithinAbs(1.0, 1e-12));
}

TEST_CASE("different determinants of the same sector are orthogonal") {
    const MPS a = make_product_mps({3, 3, 0, 0});
    // |up, dn, up, dn>: also N=4, 2Sz=0.
    const MPS b = make_product_mps({1, 2, 1, 2});
    CHECK(b.target() == SZ(4, 0));
    CHECK_THAT(norm(b), WithinAbs(1.0, 1e-12));
    CHECK_THAT(overlap(a, b), WithinAbs(0.0, 1e-12));
    CHECK_THAT(overlap(b, a), WithinAbs(0.0, 1e-12));
}

TEST_CASE("states of different sectors are orthogonal") {
    const MPS a = make_product_mps({3, 3, 0, 0});
    // |up, up, 0, 0>: N=2, 2Sz=2.
    const MPS c = make_product_mps({1, 1, 0, 0});
    CHECK(c.target() == SZ(2, 2));
    CHECK_THAT(norm(c), WithinAbs(1.0, 1e-12));
    CHECK_THAT(overlap(a, c), WithinAbs(0.0, 1e-12));
}

TEST_CASE("scaling a site tensor scales the norm and the overlaps") {
    const MPS a = make_product_mps({3, 3, 0, 0});
    MPS a2 = a;
    a2.tensors[0].blocks[{0, 3}](0, 0) = 2.0; // was 1.0
    CHECK_THAT(overlap(a2, a2), WithinAbs(4.0, 1e-12));
    CHECK_THAT(overlap(a, a2), WithinAbs(2.0, 1e-12));
    CHECK_THAT(norm(a2), WithinAbs(2.0, 1e-12));
}
