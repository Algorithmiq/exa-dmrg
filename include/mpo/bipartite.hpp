#pragma once

#include <vector>

namespace dmrg {

// Result of a minimum vertex cover on a bipartite graph: the chosen left
// (coverU) and right (coverV) vertex indices. |coverU| + |coverV| equals the
// maximum matching size (Koenig's theorem) -- the optimal MPO bond at a cut.
struct MinVertexCover {
    std::vector<int> coverU;
    std::vector<int> coverV;
};

// Minimum vertex cover of the bipartite graph with `nu` left vertices, `nv`
// right vertices, and adjacency adj[u] = right vertices adjacent to u.
MinVertexCover min_vertex_cover(int nu, int nv,
                                const std::vector<std::vector<int>>& adj);

}  // namespace dmrg
