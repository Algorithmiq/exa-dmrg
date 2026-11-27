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

#include "mpo/mps.hpp"
#include "test_util.hpp"

using namespace mpo;

int main() {
    // |updn, updn, 0, 0> : N=4, 2Sz=0.
    MPS a = make_product_mps({3, 3, 0, 0});
    CHECK(a.size() == 4);
    CHECK(a.target() == SZ(4, 0));
    CHECK_CLOSE(norm(a), 1.0, 1e-12);
    CHECK_CLOSE(overlap(a, a), 1.0, 1e-12);

    // |up, dn, up, dn> : also N=4, 2Sz=0 (same total sector) but a different
    // determinant -> orthogonal.
    MPS b = make_product_mps({1, 2, 1, 2});
    CHECK(b.target() == SZ(4, 0));
    CHECK_CLOSE(norm(b), 1.0, 1e-12);
    CHECK_CLOSE(overlap(a, b), 0.0, 1e-12);
    CHECK_CLOSE(overlap(b, a), 0.0, 1e-12);

    // |up, up, 0, 0> : N=2, 2Sz=2 -> different total sector, overlap 0.
    MPS c = make_product_mps({1, 1, 0, 0});
    CHECK(c.target() == SZ(2, 2));
    CHECK_CLOSE(norm(c), 1.0, 1e-12);
    CHECK_CLOSE(overlap(a, c), 0.0, 1e-12);

    // Scaling one site tensor scales the state: norm and overlaps track linearly.
    MPS a2 = a;
    a2.tensors[0].blocks[{0, 3}](0, 0) = 2.0; // was 1.0
    CHECK_CLOSE(overlap(a2, a2), 4.0, 1e-12);
    CHECK_CLOSE(overlap(a, a2), 2.0, 1e-12);
    CHECK_CLOSE(norm(a2), 2.0, 1e-12);

    return dmrg_test::summary();
}
