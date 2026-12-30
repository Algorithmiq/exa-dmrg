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

#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "mpo/bipartite.hpp"

using namespace mpo;

namespace {
// Figure 1 of Ren et al. (arXiv:2006.02056), 0-based: edges U0-V0, U0-V1, U0-V2, U1-V1, U2-V1,
// U3-V2, U3-V3. The maximum matching has 3 edges, so the minimum vertex cover has 3 vertices.
std::vector<std::vector<int>> ren_figure_1() {
    std::vector<std::vector<int>> adj(4);
    adj[0] = {0, 1, 2};
    adj[1] = {1};
    adj[2] = {1};
    adj[3] = {2, 3};
    return adj;
}
} // namespace

TEST_CASE("the minimum vertex cover of the graph of Ren et al. has three vertices") {
    const MinVertexCover c = min_vertex_cover(4, 4, ren_figure_1());
    CAPTURE(c.coverU.size(), c.coverV.size());
    CHECK(c.coverU.size() + c.coverV.size() == 3);
}

TEST_CASE("the minimum vertex cover covers every edge") {
    const std::vector<std::vector<int>> adj = ren_figure_1();
    const MinVertexCover c = min_vertex_cover(4, 4, adj);
    std::vector<char> inU(4, 0), inV(4, 0);
    for (int u : c.coverU)
        inU[u] = 1;
    for (int v : c.coverV)
        inV[v] = 1;
    for (int u = 0; u < 4; ++u)
        for (int v : adj[u]) {
            CAPTURE(u, v);
            CHECK((inU[u] || inV[v]));
        }
}
