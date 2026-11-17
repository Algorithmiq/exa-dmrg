// Internals shared by the CompBatched translation units (comp.cpp / comp_plan.cpp).
// Not installed — private to src/compop.
#pragma once

#include <vector>

#include "compop/core/coupled.hpp" // dot_pair / dot_pair_couples — the dot-extended block structure
#include "compop/core/quantum_number.hpp"
#include "compop/store/renorm_block.hpp" // SecRange, kSiteQN/kSiteN (blocksparse.hpp)

namespace compop {

// Iterate the CANONICAL target-sector block structure of a DotBlockVec: for every dot pair
// cc = dot_pair(c1, c2) (in c1-major order) all (l-sector li, r-sector rj) pairs that couple to
// the target sector, in (li, rj)-lexicographic order.
// This single order defines the packed Ψ/σ layout, the apply_bs/diagonal_bs output structure
// and pack/unpack — every consumer MUST iterate identically so vectors in the same target
// sector align block-by-block (Davidson dot/axpy align by index). fn(cc, li, rj).
template <class Fn>
inline void for_each_canonical_block(const SZ& target,
                                     const std::vector<SecRange>& Ls,
                                     const std::vector<SecRange>& Rs,
                                     Fn&& fn) {
    const int nd = n_dot_states();
    for (int c1 = 0; c1 < nd; ++c1)
        for (int c2 = 0; c2 < nd; ++c2) {
            const int cc = dot_pair(c1, c2);
            for (int li = 0; li < static_cast<int>(Ls.size()); ++li)
                for (int rj = 0; rj < static_cast<int>(Rs.size()); ++rj) {
                    if (!dot_pair_couples(Ls[li].q, c1, c2, Rs[rj].q, target))
                        continue;
                    fn(cc, li, rj);
                }
        }
}

} // namespace compop
