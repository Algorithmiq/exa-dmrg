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

// Internals shared by the U(1) matvec translation units (comp.cpp, expand_u1.cpp, psi_layout.cpp).
// Not installed — private to cpp/src/compop.
#pragma once

#include <vector>

#include "compop/core/coupled.hpp" // dot_pair_couples — the dot-extended block structure
#include "compop/core/quantum_number.hpp"
#include "compop/store/renorm_block.hpp" // SecRange, kSiteQN/kSiteN (blocksparse.hpp)

namespace compop {

// Iterate the canonical target-sector block structure of a DotBlockVec: for every dot pair
// cc = dot_pair(c1, c2) (in c1-major order) all (l-sector li, r-sector rj) pairs that couple to
// the target sector, in (li, rj)-lexicographic order.
// This single order defines the packed Ψ/σ layout, the apply_bs/diagonal output structure
// and pack/unpack — every consumer must iterate identically so vectors in the same target
// sector align block-by-block. fn(cc, li, rj).
template <class Fn>
inline void for_each_canonical_block(const SymmetryRules& rules,
                                     const SZ& target,
                                     const std::vector<SecRange>& Ls,
                                     const std::vector<SecRange>& Rs,
                                     Fn&& fn) {
    const int nd = rules.n_dot_states;
    for (int c1 = 0; c1 < nd; ++c1)
        for (int c2 = 0; c2 < nd; ++c2) {
            const int cc = rules.dot_pair(c1, c2);
            for (int li = 0; li < static_cast<int>(Ls.size()); ++li)
                for (int rj = 0; rj < static_cast<int>(Rs.size()); ++rj) {
                    if (!dot_pair_couples(rules, Ls[li].q, c1, c2, Rs[rj].q, target))
                        continue;
                    fn(cc, li, rj);
                }
        }
}

} // namespace compop
