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
#include <vector>

#include "compop/core/symmetry.hpp"
#include "compop/memory/shape.hpp"
#include "compop/util/run_context.hpp"

// Sizes of the stored renormalized blocks from their shapes (memory/shape.hpp), as the store lays
// them out: the cre/des region of a solve window, the owned A/B share, a block in host memory and
// the scratch files. Every symmetry-allowed sector pair counts: an operator family of a
// renormalized block need not hold all of them, so the family sizes are upper bounds, exact for
// cre/des where the shape's fill is 1. Both kinds of labels, by the rules passed: in SU2 mode the
// blocks are reduced matrices over multiplets, the allowed pairs follow the triangle rule and the
// keys the rules' key channels.

namespace compop {

// Doubles of the sector pairs (bra, ket) of `secs` that `sym` allows, and their count.
std::size_t allowed_doubles(const SymmetryRules& rules, const std::vector<SecRange>& secs, const OpSymSet& sym);
std::size_t allowed_blocks(const SymmetryRules& rules, const std::vector<SecRange>& secs, const OpSymSet& sym);
// The same summed over the diagonal of every allowed block (a stub keeps min(rows, cols)).
std::size_t allowed_diag_doubles(const SymmetryRules& rules, const std::vector<SecRange>& secs, const OpSymSet& sym);
// The shapes (rows, cols) of those sector pairs, bra by bra.
std::vector<std::array<int, 2>> allowed_shapes(const SymmetryRules& rules,
                                               const std::vector<SecRange>& secs,
                                               const OpSymSet& sym);

// The whole cre/des region of the solve window (L, R; null = the vacuum): the cre blocks of every
// orbital and spin of both blocks (compop_cd_region_doubles).
std::size_t estimate_cd_region_doubles(const SymmetryRules& rules, const BlockShape* L, const BlockShape* R);

// The A/B pairs of X that `rank` of `np` owns under the run's owner maps: A for μ_i < μ_j, B for
// μ_i ≤ μ_j over the block's spin-orbitals μ = 2·orbital + spin; every pair at one rank. The A/B
// window of a bond and the A/B stash of a grown block hold at most this share.
std::size_t estimate_ab_owned_doubles(const RunContext& run, const BlockShape& X, int rank, int np);

// A block in host memory, doubles per family: full values for the operators `rank` holds (the cre/des
// it owns, or all of them where they are not distributed, the owned S and A/B pairs, H), the
// diagonals of the stubs it keeps for the others.
struct BlockDoubles {
    std::size_t cd = 0, A = 0, B = 0, S = 0, H = 0;
    std::size_t total() const { return cd + A + B + S + H; }
};
BlockDoubles estimate_block_doubles(const RunContext& run,
                                    const BlockShape& X,
                                    const std::vector<int>& externals,
                                    int rank,
                                    int np);

// With the cre rows divided (cd_rows): the doubles the owners of X's cre hold whole while the comp-S forms
// (compop_cd_rows_own, cre and des of the keys `rank` owns); 0 otherwise.
std::size_t estimate_cd_rows_own_doubles(const RunContext& run, const BlockShape& X, int rank, int np);

// Scratch file bytes: a block file (write_renorm_block; without P/Q, which the sweep forms on
// demand), the A/B spill file of a block (BlockPager::save_ab of the owned pairs, with the value
// size of Config::ab_spill_fp32), an isometry (write_blockc) from the block X it grows to the kept
// block Y on X's side, and a two-site wavefunction (write_dotblockvec) of the bond between L and R
// in sector `target` (an empty L or R: the vacuum).
std::size_t estimate_block_file_bytes(const RunContext& run,
                                      const BlockShape& X,
                                      const std::vector<int>& externals,
                                      int rank,
                                      int np);
std::size_t estimate_ab_spill_bytes(const RunContext& run, const BlockShape& X, int rank, int np);
std::size_t estimate_isometry_file_bytes(const SymmetryRules& rules, const BlockShape& X, const BlockShape& Y);
std::size_t estimate_dotvec_file_bytes(const SymmetryRules& rules, const BlockShape& L, const BlockShape& R, SZ target);

// Doubles of the two-site wavefunction of the bond between L and R in sector `target`: every pair of
// coupled entries (L sector, dot) and (dot, R sector) whose labels combine to the target (in SU2
// mode an entry per spin the triangle rule allows, a pair where its spins couple to the target's).
// An empty L or R is the vacuum of a chain end.
std::size_t estimate_psi_doubles(const SymmetryRules& rules, const BlockShape& L, const BlockShape& R, SZ target);

} // namespace compop
