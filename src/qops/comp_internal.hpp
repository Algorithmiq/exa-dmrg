// Internals shared by the CompBatched translation units (comp.cpp / comp_plan.cpp).
// Not installed — private to src/qops.
#pragma once

#include <vector>

#include "common/quantum_number.hpp"
#include "qops/qops.hpp" // SecRange, kSiteQN/kSiteN (blocksparse.hpp)

namespace dmrg {

// Iterate the CANONICAL target-sector block structure of a DotBlockVec: for every dot pair
// cc = c1*4+c2 (in c1-major order) all (l-sector li, r-sector rj) pairs with
// Ls[li].q + Rs[rj].q == target − q(c1) − q(c2), in (li, rj)-lexicographic order.
// This single order defines the packed Ψ/σ layout, the apply_bs/diagonal_bs output structure
// and pack/unpack — every consumer MUST iterate identically so vectors in the same target
// sector align block-by-block (Davidson dot/axpy align by index). fn(cc, li, rj).
template <class Fn>
inline void for_each_canonical_block(const SZ& target,
                                     const std::vector<SecRange>& Ls,
                                     const std::vector<SecRange>& Rs,
                                     Fn&& fn) {
    for (int c1 = 0; c1 < 4; ++c1)
        for (int c2 = 0; c2 < 4; ++c2) {
            const int cc = c1 * 4 + c2;
            const SZ tcc = target - kSiteQN[c1] - kSiteQN[c2];
            for (int li = 0; li < static_cast<int>(Ls.size()); ++li)
                for (int rj = 0; rj < static_cast<int>(Rs.size()); ++rj) {
                    if (Ls[li].q + Rs[rj].q != tcc)
                        continue;
                    fn(cc, li, rj);
                }
        }
}

} // namespace dmrg
