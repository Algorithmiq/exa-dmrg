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

#include <utility>
#include <vector>

#include "compop/core/blocksparse.hpp" // SecRange
#include "compop/core/quantum_number.hpp"

// The structure of a renormalized block and of a bond, without operator values: what the memory
// estimates need to size every set a bond allocates, and what a bond's decimation and prediction
// read of its bases. Every rank holds the same shapes, and the owner maps are pure, so any rank can
// size any rank's share. BondShape is the one description of a bond's structure; the bond step
// fills it and other components that need one take it too.

namespace compop {

struct BlockShape {
    char side = 'L';            // 'L': the system chain {0..k}; 'R': the environment chain {k..K-1}
    std::vector<int> orbs;      // the block's orbitals, ascending
    std::vector<SecRange> secs; // the sectors of its basis
    // The share of the symmetry-allowed sector pairs its creation operators hold (1 = all of them);
    // the estimates count every allowed pair, so below 1 they are upper bounds.
    double fill = 1.0;

    int dim() const {
        int d = 0;
        for (const SecRange& s : secs)
            d += s.len;
        return d;
    }
    bool empty() const { return secs.empty(); }
};

// The boundary block of an edge bond: no orbitals, the vacuum sector of dimension 1.
inline BlockShape vacuum_shape(char side) {
    BlockShape s;
    s.side = side;
    s.secs.push_back(SecRange{SZ(0, 0), 0, 1});
    return s;
}

struct BondShape {
    int b = 0;              // the bond: dot sites b and b+1
    int K = 0;              // orbitals of the chain
    BlockShape L, R;        // the blocks {0..b-1} and {b+2..K-1} (vacuum at the chain ends)
    bool sys_normal = true; // the normal operators sit on L (the shorter side), the complementary on R
    int grow_dir = 0;       // the grow after the solve: +1 grows L by site b, -1 grows R by site b+1, 0 none
    SZ target;              // the target sector of the two-site state
    int np = 1;             // ranks
};

// The NC/CN rule of bond b on a chain of K orbitals: the normal pairs go on the shorter
// dot-extended half, sys = {0..b} against env = {b+1..K-1}, sys on a tie.
inline bool sys_normal_at(int b, int K) {
    return (b + 1) <= (K - 1 - b);
}

// A bond's shape from its blocks; sys_normal follows the engine's rule (sys_normal_at).
inline BondShape bond_shape(int b, int K, BlockShape L, BlockShape R, SZ target, int np, int grow_dir) {
    BondShape s;
    s.b = b;
    s.K = K;
    s.L = std::move(L);
    s.R = std::move(R);
    s.sys_normal = sys_normal_at(b, K);
    s.grow_dir = grow_dir;
    s.target = target;
    s.np = np;
    return s;
}

} // namespace compop
