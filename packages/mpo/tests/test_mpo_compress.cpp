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
#include <cstdio>

#include "mpo/core/fcidump.hpp"
#include "mpo/core/full_hamiltonian.hpp"
#include "mpo/mpo.hpp"
#include "test_util.hpp"

using namespace mpo;

namespace {
double max_abs_diff(const DenseMatrix& a, const DenseMatrix& b) {
    double m = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        m = std::max(m, std::fabs(a.data()[n] - b.data()[n]));
    return m;
}
} // namespace

int main(int argc, char** argv) {
    for (int k = 1; k < argc; ++k) {
        const FCIDUMP fd = read_fcidump(argv[k]);
        const DenseMatrix fullH = build_full_hamiltonian(fd);

        // build_qc_mpo compresses on the fly, so it is already compact (O(K^2),
        // not K^4) and must still equal the full Hamiltonian (lossless).
        const MPO m = build_qc_mpo(fd);
        const double d = max_abs_diff(mpo_to_dense(m), fullH);
        std::printf("%-24s bond %d (K=%d)   max|MPO - fullH| = %.2e\n", argv[k], mpo_max_bond(m), fd.norb, d);
        CHECK_CLOSE(d, 0.0, 1e-9);
        CHECK(mpo_max_bond(m) <= 16 * fd.norb * fd.norb); // O(K^2), not K^4

        // Re-compressing is lossless and does not grow the bond dimension.
        const MPO c = compress_mpo(m);
        CHECK(mpo_max_bond(c) <= mpo_max_bond(m));
        CHECK_CLOSE(max_abs_diff(mpo_to_dense(c), fullH), 0.0, 1e-9);
    }
    return dmrg_test::summary();
}
