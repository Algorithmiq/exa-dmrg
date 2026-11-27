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

#pragma once

#include <vector>

namespace mpo {

// Result of a minimum vertex cover on a bipartite graph: the chosen left
// (coverU) and right (coverV) vertex indices. |coverU| + |coverV| equals the
// maximum matching size (Koenig's theorem) -- the optimal MPO bond at a cut.
struct MinVertexCover {
    std::vector<int> coverU;
    std::vector<int> coverV;
};

// Minimum vertex cover of the bipartite graph with `nu` left vertices, `nv`
// right vertices, and adjacency adj[u] = right vertices adjacent to u.
MinVertexCover min_vertex_cover(int nu, int nv, const std::vector<std::vector<int>>& adj);

} // namespace mpo
