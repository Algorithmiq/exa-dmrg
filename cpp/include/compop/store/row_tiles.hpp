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

#include <array>
#include <cstddef>
#include <map>
#include <utility>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/matrix.hpp"

// Stored operators held by rows: an operator key cut into row tiles, each tile on one rank, and the
// rows a rank holds. Under U(1) every S, cre, A and B key has at most one block per bra sector, so a
// range of the basis rows is a range of the operator's rows.

namespace compop {

// The rows [lo, hi) of a sector, relative to its start, that one rank holds.
struct RowPart {
    int holder = -1, lo = 0, hi = 0;
};

// Tile t of an operator is the rows [row[t], row[t + 1]) of its bra basis (basis positions), held by
// rank holder[t]. A rank holds at most one tile that meets a sector.
struct RowTiles {
    std::vector<int> row;    // tiles + 1 bounds, ascending
    std::vector<int> holder; // per tile
    int tiles() const { return static_cast<int>(holder.size()); }
    bool empty() const { return holder.empty(); }
    // The rows [first, second) of sector sec that rank holds, relative to the sector's start; an empty
    // range when it holds none.
    std::pair<int, int> rows_of(int rank, const SecRange& sec) const;
    // The tiles that meet sector sec, in row order: they cover its rows once.
    std::vector<RowPart> parts(const SecRange& sec) const;
    // The doubles rank holds of an operator with these blocks (bra, ket, rows, cols over secs).
    std::size_t doubles_of(int rank,
                           const std::vector<std::array<int, 4>>& blocks,
                           const std::vector<SecRange>& secs) const;
    // The offset of tile t's first row in the flat layout of these blocks (laid row after row, bra-major);
    // t = tiles() gives the layout's length.
    long flat_at(int t, const std::vector<std::array<int, 4>>& blocks, const std::vector<SecRange>& secs) const;
};

// The tiles of a key over `holders` (ascending ranks): its blocks (bra, ket, rows, cols over secs,
// bra-major, at most one per bra sector) laid row after row, cut into one chunk per holder of about
// equal doubles, each cut moved to the nearest row end; chunk j to holders[j]. One holder: one tile.
RowTiles row_tiles(const std::vector<std::array<int, 4>>& blocks,
                   const std::vector<SecRange>& secs,
                   const std::vector<int>& holders);

// The rows of an operator one rank holds: per window its block's sector pair, the window's first row
// inside the block and its values (rows × the block's columns, row after row).
struct HeldRows {
    struct Win {
        int bra = 0, ket = 0, r0 = 0;
        DenseMatrix m;
    };
    std::vector<Win> win;
    std::size_t doubles() const;
    // The window of the block (bra, ket), nullptr when none is held.
    const Win* find(int bra, int ket) const;
};

// The doubles of the windows of every key.
template <class Key>
std::size_t held_doubles(const std::map<Key, HeldRows>& held) {
    std::size_t n = 0;
    for (const auto& kv : held)
        n += kv.second.doubles();
    return n;
}

// The windows of op (whole blocks over secs) that rank holds under tiles, copied.
HeldRows held_rows(const BlockSparseOp& op, const std::vector<SecRange>& secs, const RowTiles& tiles, int rank);
// The windows of tile t from its values in the flat layout of the blocks (tile t's part of it, from its first row).
HeldRows held_from_flat(const RowTiles& tiles,
                        int t,
                        const std::vector<std::array<int, 4>>& blocks,
                        const std::vector<SecRange>& secs,
                        const double* flat);

} // namespace compop
