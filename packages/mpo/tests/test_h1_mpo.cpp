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

        // Reference: full many-body Hamiltonian with the two-electron part zeroed.
        FCIDUMP fd1 = fd;
        std::fill(fd1.h2e.begin(), fd1.h2e.end(), 0.0);

        const MPO m = build_qc_h1_mpo(fd);
        const double diff = max_abs_diff(mpo_to_dense(m), build_full_hamiltonian(fd1));
        std::printf("%-24s bond=%d (4K+2=%d)  max|h1-MPO - fullH1| = %.2e\n",
                    argv[k],
                    mpo_max_bond(m),
                    4 * fd.norb + 2,
                    diff);
        CHECK_CLOSE(diff, 0.0, 1e-12);
        CHECK(mpo_max_bond(m) == 4 * fd.norb + 2);
    }
    return dmrg_test::summary();
}
