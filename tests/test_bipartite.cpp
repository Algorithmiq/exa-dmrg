#include <cstdio>
#include <vector>

#include "mpo/bipartite.hpp"
#include "test_util.hpp"

using namespace dmrg;

int main() {
    // Figure 1 of Ren et al. (arXiv:2006.02056): U={U1..U4}, V={V1..V4},
    // edges U1-V1, U1-V2, U1-V3, U2-V2, U3-V2, U4-V3, U4-V4. The maximum
    // matching has 3 edges, so the minimum vertex cover has 3 vertices.
    // (0-based: U0..U3, V0..V3.)
    std::vector<std::vector<int>> adj(4);
    adj[0] = {0, 1, 2}; // U1 - V1,V2,V3
    adj[1] = {1};       // U2 - V2
    adj[2] = {1};       // U3 - V2
    adj[3] = {2, 3};    // U4 - V3,V4

    const MinVertexCover c = min_vertex_cover(4, 4, adj);
    const int size = static_cast<int>(c.coverU.size() + c.coverV.size());
    std::printf("cover size = %d (coverU=%zu, coverV=%zu)\n", size, c.coverU.size(), c.coverV.size());
    CHECK(size == 3);

    // The cover must actually cover every edge.
    std::vector<char> inU(4, 0), inV(4, 0);
    for (int u : c.coverU)
        inU[u] = 1;
    for (int v : c.coverV)
        inV[v] = 1;
    for (int u = 0; u < 4; ++u)
        for (int v : adj[u])
            CHECK(inU[u] || inV[v]);

    return dmrg_test::summary();
}
