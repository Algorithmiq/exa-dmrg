#include "mpo/bipartite.hpp"

#include <algorithm>
#include <functional>
#include <vector>

namespace dmrg {

// Maximum bipartite matching by Kuhn's augmenting-path algorithm.
// adj[u] = list of right-vertex indices adjacent to left vertex u.
// Fills matchU (size nu) and matchV (size nv) with partners or -1.
static void max_matching(int nu,
                         int nv,
                         const std::vector<std::vector<int>>& adj,
                         std::vector<int>& matchU,
                         std::vector<int>& matchV) {
    matchU.assign(nu, -1);
    matchV.assign(nv, -1);
    std::vector<char> seen(nv);
    // Recursive augment via an explicit lambda.
    std::function<bool(int)> try_aug = [&](int u) {
        for (int v : adj[u]) {
            if (seen[v])
                continue;
            seen[v] = 1;
            if (matchV[v] < 0 || try_aug(matchV[v])) {
                matchU[u] = v;
                matchV[v] = u;
                return true;
            }
        }
        return false;
    };
    for (int u = 0; u < nu; ++u) {
        std::fill(seen.begin(), seen.end(), 0);
        try_aug(u);
    }
}

MinVertexCover min_vertex_cover(int nu, int nv, const std::vector<std::vector<int>>& adj) {
    std::vector<int> matchU, matchV;
    max_matching(nu, nv, adj, matchU, matchV);

    // Koenig's theorem: let Z be all vertices reachable from unmatched U-vertices
    // via alternating paths (unmatched edges U->V, matched edges V->U). The
    // minimum vertex cover is (U \ Z) union (V intersect Z).
    std::vector<char> zU(nu, 0), zV(nv, 0);
    std::vector<int> stack;
    for (int u = 0; u < nu; ++u)
        if (matchU[u] < 0) {
            zU[u] = 1;
            stack.push_back(u);
        }
    while (!stack.empty()) {
        const int u = stack.back();
        stack.pop_back();
        for (int v : adj[u]) {
            if (zV[v])
                continue;
            // Follow only non-matching edges out of u (matching edge of u is
            // matchU[u]; all other adjacent v are reached by a non-matching edge).
            if (matchU[u] == v)
                continue;
            zV[v] = 1;
            const int u2 = matchV[v]; // matched partner of v (matching edge)
            if (u2 >= 0 && !zU[u2]) {
                zU[u2] = 1;
                stack.push_back(u2);
            }
        }
    }

    MinVertexCover c;
    for (int u = 0; u < nu; ++u)
        if (!zU[u])
            c.coverU.push_back(u);
    for (int v = 0; v < nv; ++v)
        if (zV[v])
            c.coverV.push_back(v);
    return c;
}

} // namespace dmrg
