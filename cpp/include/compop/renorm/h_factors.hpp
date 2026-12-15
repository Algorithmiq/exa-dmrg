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
#include <vector>

#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/memory/shape.hpp"

// The factors of the grown block's Hamiltonian summed before projecting (Config::h_sum) and their
// pieces over the ranks: the layout the device grow forms and completes, and the memory forecast
// replays from the block shapes.

namespace compop {

struct BlockC;

// The contiguous cut of items with the given work into `parts` runs: run r holds the items
// [cut[r], cut[r + 1]). The largest run's work is the least any contiguous cut reaches, to roundoff.
// While there are at least as many items as runs every run holds one; past that the trailing runs
// are empty.
std::vector<int> contiguous_cut(const std::vector<double>& work, int parts);

// The factors of H, one per pair of dot states (a, b), unit a · n_dot + b: H_Y = Σ_ab C_aᵀ F_ab C_b,
// with F_ab the sum of the block operators the recipe couples to |a⟩⟨b|. The blocks of F_ab are the
// sector pairs (x, x') with x feeding a kept sector y through a and x' feeding the same y through b.
// On a grid of P_r × P_c ranks the block's sectors are cut into P_c contiguous column runs by the
// projection work of the blocks whose rows they hold, and every column run into P_r contiguous
// pieces the same way: the piece of rank grid.at(r, c) is run r of column c. Piece q holds the blocks
// with rows in its run, back to back in (row sector, unit, column sector) order; the pieces follow
// each other in rank order. On a grid of one column the pieces are runs over all ranks.
struct HFactorLayout {
    struct Block {
        int unit = 0, bra = 0, ket = 0, rows = 0, cols = 0;
        long off = 0; // within its piece, in doubles
    };
    std::vector<Block> blocks;           // piece after piece
    std::vector<int> first;              // np + 1: piece r is blocks [first[r], first[r + 1])
    std::vector<std::array<int, 2>> run; // np: the sectors [run[r][0], run[r][1]) of piece r
    std::vector<int> col_cut;            // P_c + 1: column c holds the sectors [col_cut[c], col_cut[c + 1])
    std::vector<long> len;               // np: the doubles of each piece
    std::vector<double> work;            // np: the projection flops of each piece
    // The column whose run holds sector x.
    int col_of(int x) const;
};

// feed[a][y]: the block sectors that feed kept sector y through dot state a; xlen and ylen: the
// lengths of the block's and the kept sectors.
HFactorLayout h_factor_layout(int n_dot,
                              const std::vector<int>& xlen,
                              const std::vector<int>& ylen,
                              const std::vector<std::vector<std::vector<int>>>& feed,
                              const Grid& grid);
// From the blocks of the isometry.
HFactorLayout h_factor_layout(const BlockC& C, const Grid& grid);
// From the shapes of the block X and its grown block Y: every sector pair the rules fuse.
HFactorLayout h_factor_layout(const SymmetryRules& rules, const BlockShape& X, const BlockShape& Y, const Grid& grid);

// The slabs piece `piece` is completed in: runs [first, last) of its blocks (indices into
// lay.blocks) of at most `budget` doubles, a larger block alone.
std::vector<std::array<int, 2>> h_factor_slabs(const HFactorLayout& lay, int piece, long budget);

} // namespace compop
