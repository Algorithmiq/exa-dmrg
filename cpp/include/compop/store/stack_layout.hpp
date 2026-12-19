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

// The stacked device layout of the two-index operators (A, B) of one block. Operators of one class
// (family, s, t) share their symmetry, so each is laid out over the class's allowed sector pairs
// (bra-major, row-major blocks, absent pairs left as zero slots) and the operators of a class follow
// each other at a fixed stride. One sector pair of a class is then a strided stack [members × rows·cols]
// with leading dimension `stride`, which GEMMs read in place.

#include <array>
#include <cstddef>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {

struct StackPair {
    int bra, ket, rows, cols;
    std::size_t off; // doubles from the start of a member
};

struct StackClass {
    OpKind kind;
    int s, t;
    std::size_t base = 0;                    // doubles: the first member
    std::size_t stride = 0;                  // doubles between consecutive members
    std::vector<std::array<int, 2>> members; // (i, j), ascending
    std::vector<StackPair> pairs;            // the allowed sector pairs, bra-major
    std::vector<long> pair_off;              // (bra·nsec + ket) → offset within a member, −1 not allowed
};

struct StackLayout {
    std::vector<StackClass> classes; // ascending (kind, s, t)
    int nsec = 0;
    std::size_t total = 0; // doubles, zero slots included

    // The class (kind, s, t), or null when the layout has none.
    const StackClass* find_class(OpKind kind, int s, int t) const;
    // The offset of operator (kind, key)'s member slot and its class, or −1 when the layout does not hold it.
    long member_offset(OpKind kind, const std::array<int, 4>& key, const StackClass** cls = nullptr) const;
    // The offset of block (bra, ket) of operator (kind, key), or −1 when the layout does not hold it.
    long offset(OpKind kind, const std::array<int, 4>& key, int bra, int ket) const;
};

// The layout of the operators `keys` (kind, (i, j, s, t)) over the sectors `secs`; duplicates count once.
StackLayout stack_layout(const SymmetryRules& rules,
                         const std::vector<SecRange>& secs,
                         const std::vector<std::pair<OpKind, std::array<int, 4>>>& keys);

} // namespace compop
