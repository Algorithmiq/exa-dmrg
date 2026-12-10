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
#include <cstddef>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "mpo/core/fcidump.hpp"
#include "mpo/core/site.hpp"
#include "mpo/mpo.hpp"
#include "test_support.hpp"

using namespace mpo;

// The quantum numbers on the bonds of the compressed QC MPO.

TEST_CASE("the boundary bonds of the QC MPO are vacuum") {
    const char* name = GENERATE("h2_sto3g.fcidump", "h4_sto3g.fcidump");
    CAPTURE(name);
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file(name));
    const MPO H = build_qc_mpo(fd);
    REQUIRE(H.tensors.front().left_q.size() == 1);
    CHECK(H.tensors.front().left_q[0] == SZ(0, 0));
    REQUIRE(H.tensors.back().right_q.size() == 1);
    CHECK(H.tensors.back().right_q[0] == SZ(0, 0));
}

TEST_CASE("the bond quantum numbers match the bond dimensions and agree between neighbours") {
    const char* name = GENERATE("h2_sto3g.fcidump", "h4_sto3g.fcidump");
    CAPTURE(name);
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file(name));
    const MPO H = build_qc_mpo(fd);
    const int K = H.size();
    for (int s = 0; s < K; ++s) {
        CAPTURE(s);
        const MPOTensor& t = H.tensors[s];
        CHECK(static_cast<int>(t.left_q.size()) == t.dl);
        CHECK(static_cast<int>(t.right_q.size()) == t.dr);
        if (s + 1 < K) {
            CHECK(t.right_q.size() == H.tensors[s + 1].left_q.size());
            for (std::size_t b = 0; b < t.right_q.size(); ++b) {
                CAPTURE(b);
                CHECK(t.right_q[b] == H.tensors[s + 1].left_q[b]);
            }
        }
    }
}

TEST_CASE("every nonzero block of the QC MPO conserves the quantum numbers") {
    const char* name = GENERATE("h2_sto3g.fcidump", "h4_sto3g.fcidump");
    CAPTURE(name);
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file(name));
    const std::array<SZ, 4> pq = {SZ(0, 0), SZ(1, 1), SZ(1, -1), SZ(2, 0)};
    const MPO H = build_qc_mpo(fd);
    for (int s = 0; s < H.size(); ++s) {
        CAPTURE(s);
        const MPOTensor& t = H.tensors[s];
        // q_out - q_in = q_right - q_left
        for (const auto& [key, op] : t.ops) {
            REQUIRE(static_cast<std::size_t>(key.first) < t.left_q.size());
            REQUIRE(static_cast<std::size_t>(key.second) < t.right_q.size());
            const SZ want = t.right_q[key.second] - t.left_q[key.first];
            for (int so = 0; so < 4; ++so)
                for (int si = 0; si < 4; ++si)
                    if (op(so, si) != 0.0) {
                        CAPTURE(key.first, key.second, so, si);
                        CHECK(pq[so] - pq[si] == want);
                    }
        }
    }
}
