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

#include <array>
#include <cstdio>

#include "mpo/core/fcidump.hpp"
#include "mpo/core/site.hpp"
#include "mpo/mpo.hpp"
#include "test_util.hpp"

using namespace mpo;

// Verifies that the compressed QC-MPO carries consistent quantum numbers on its
// bonds: sizes match, bonds agree across tensors, the boundaries are vacuum, and
// every nonzero operator block respects q_out - q_in = q_right - q_left.
int main(int argc, char** argv) {
    const std::array<SZ, 4> pq = {SZ(0, 0), SZ(1, 1), SZ(1, -1), SZ(2, 0)};

    for (int k = 1; k < argc; ++k) {
        const FCIDUMP fd = read_fcidump(argv[k]);
        const MPO H = build_qc_mpo(fd);
        const int K = H.size();

        CHECK(H.tensors.front().left_q.size() == 1);
        CHECK(H.tensors.front().left_q[0] == SZ(0, 0));
        CHECK(H.tensors.back().right_q.size() == 1);
        CHECK(H.tensors.back().right_q[0] == SZ(0, 0));

        for (int s = 0; s < K; ++s) {
            const MPOTensor& t = H.tensors[s];
            CHECK(static_cast<int>(t.left_q.size()) == t.dl);
            CHECK(static_cast<int>(t.right_q.size()) == t.dr);

            // Bond agreement between neighbouring tensors.
            if (s + 1 < K) {
                CHECK(t.right_q.size() == H.tensors[s + 1].left_q.size());
                for (std::size_t b = 0; b < t.right_q.size(); ++b)
                    CHECK(t.right_q[b] == H.tensors[s + 1].left_q[b]);
            }

            // Quantum-number conservation of each nonzero op block.
            for (const auto& [key, op] : t.ops) {
                const SZ want = t.right_q[key.second] - t.left_q[key.first];
                for (int so = 0; so < 4; ++so)
                    for (int si = 0; si < 4; ++si)
                        if (op(so, si) != 0.0)
                            CHECK(pq[so] - pq[si] == want);
            }
        }
        std::printf("%-24s QN-consistent MPO, bond=%d\n", argv[k], mpo_max_bond(H));
    }
    return dmrg_test::summary();
}
