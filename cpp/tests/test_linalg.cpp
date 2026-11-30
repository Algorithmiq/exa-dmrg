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

#include <cmath>
#include <vector>

#include "compop/core/linalg.hpp"
#include "test_util.hpp"

using namespace compop;

int main() {
    // Diagonal matrix -> eigenvalues are the (sorted) diagonal.
    DenseMatrix A(3, 3, 0.0);
    A(0, 0) = 2.0;
    A(1, 1) = 1.0;
    A(2, 2) = 3.0;
    std::vector<double> ev;
    eigh(A, ev);
    CHECK(static_cast<int>(ev.size()) == 3);
    CHECK_CLOSE(ev[0], 1.0, 1e-12);
    CHECK_CLOSE(ev[1], 2.0, 1e-12);
    CHECK_CLOSE(ev[2], 3.0, 1e-12);

    // [[2,1],[1,2]] has eigenvalues 1 and 3, eigenvector (1,-1)/sqrt(2) for 1.
    DenseMatrix B(2, 2, 0.0);
    B(0, 0) = 2.0;
    B(0, 1) = 1.0;
    B(1, 0) = 1.0;
    B(1, 1) = 2.0;
    std::vector<double> eb;
    DenseMatrix V;
    eigh(B, eb, &V);
    CHECK_CLOSE(eb[0], 1.0, 1e-12);
    CHECK_CLOSE(eb[1], 3.0, 1e-12);
    CHECK_CLOSE(std::fabs(V(0, 0)), 0.70710678118655, 1e-9);
    CHECK_CLOSE(std::fabs(V(1, 0)), 0.70710678118655, 1e-9);
    CHECK_CLOSE(V(0, 0) + V(1, 0), 0.0, 1e-9); // opposite signs

    CHECK_CLOSE(smallest_eigenvalue(B), 1.0, 1e-12);

    return dmrg_test::summary();
}
