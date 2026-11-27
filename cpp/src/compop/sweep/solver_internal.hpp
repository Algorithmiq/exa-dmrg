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

// Engine internals of the sweep: the warm-up's seed (seed.cpp) and the block complements. Private
// to cpp/src/compop.
#pragma once

#include <vector>

#include "compop/core/matrix.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/core/symmetry.hpp"

namespace compop {

// The warm-up's kept basis: the M lowest (E − μN) eigenvectors of a block Hamiltonian, chosen
// round-robin over the particle numbers around n_target so the seed spans the whole N range.
// H is block-diagonal in `qn` (one label per row); the result's columns are sector-pure and
// sector-contiguous.
// two_s_cap (SU(2) mode, −1 = none): multiplets with 2S above it are not candidates — the spins the
// rest of the chain cannot balance to the target.
DenseMatrix lowest_h_eigvecs(const SymmetryRules& rules,
                             const DenseMatrix& H,
                             int M,
                             const std::vector<SZ>& qn,
                             int n_target,
                             int two_s_cap = -1);

// All orbitals outside {lo..hi}: complementary operators are kept for the full complement of a
// block. lo = hi = -1 yields every orbital (the vacuum block's complement).
inline std::vector<int> complement_orbs(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi)
            v.push_back(o);
    return v;
}

} // namespace compop
