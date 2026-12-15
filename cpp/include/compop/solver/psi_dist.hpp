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

#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "compop/core/quantum_number.hpp"
#include "compop/core/state_block.hpp"

// The two-site vector distributed over the ranks. The Davidson holds row slices of the packed
// layout; after the solve every rank holds the whole q-groups it owns (a part, StateBlock::part),
// which is what the decimation and the prediction read. These functions move a state between the
// two forms, gather a part into the whole vector where a consumer needs it, and exchange blocks.

namespace compop {

class Distribution;
struct PsiLayout;
struct SecRange;
struct SymmetryRules;

// This rank's row slices of the k roots of s, root after root (k · nl doubles, the slice of root i
// at i · nl): the rows [rank · nl, (rank + 1) · nl) of the packed layout L, zero where no rank holds
// a block and in the padding. s is a part (every rank sends its blocks' elements to the ranks whose
// slices hold them, one all-to-all) or a whole state (each rank takes its rows, no collective; the
// same on every rank). Blocks of s outside L are ignored. Collective for a part.
std::vector<double> psi_rows_of(const PsiLayout& L, const StateBlock& s, std::size_t nl, const Distribution& dist);

// The part of each rank from the row slices of k roots (rows as psi_rows_of returns them): rank r
// receives the layout blocks b with owner[b] == r, in canonical order (one all-to-all). out keeps its
// weights; its roots are replaced. Collective.
void psi_parts_of(const PsiLayout& L,
                  const double* rows,
                  int k,
                  std::size_t nl,
                  const std::vector<int>& owner,
                  const Distribution& dist,
                  StateBlock& out);

// Adds the guess jitter (noise_jitter's stream: one splitmix64 value per element of the canonical
// block vector, indexed by its position there) to this rank's slice of one root, so the slices of
// all ranks carry the jitter of the whole vector.
void psi_rows_jitter(const PsiLayout& L,
                     double* rows,
                     std::size_t nl,
                     int rank,
                     double lam,
                     double norm,
                     int bond,
                     int seed,
                     int root);

// The squared norm of each root of a part over all ranks (collective), or of a whole state.
std::vector<double> psi_norms2(const StateBlock& s, const Distribution& dist);

// The doubles a gather of the part s takes on every rank (its roots' elements over all ranks).
// Collective for a part.
std::size_t psi_gather_doubles(const StateBlock& s, const Distribution& dist);

// Makes a part whole on every rank (each dot pair's blocks in (r0, c0) order, the canonical
// order); a whole state is left as it is. `what` names the consumer for the refusal: when the
// gathered state passes `max_doubles` (0: no limit; the vote is rank-uniform) every rank throws.
// Collective for a part.
void psi_gather(StateBlock& s, const Distribution& dist, const char* what, std::size_t max_doubles = 0);

// The blocks of a dot-pair block vector sent to other ranks and summed where they land. Every
// rank passes, per destination rank, the blocks it sends there (key (cc, r0, c0) and values); each
// rank receives the blocks sent to it and adds the ones of one key in the order of the sending
// ranks. The result's blocks are in (r0, c0) order per dot pair. Collective.
DotBlockVec psi_send_blocks(const std::vector<std::vector<std::pair<int, const BlockVec::Blk*>>>& to,
                            const Distribution& dist);

// Balanced owners of groups of the given sizes (doubles): the largest first, each to the least
// loaded rank, ties by group index. The same on every rank.
std::vector<int> psi_balanced_owners(const std::vector<double>& cost, int np);

// The dot state a piece of a q-group is cut by: the one the decimated density contracts, c2 of the
// dot pair cc for the sys density (env: false), c1 for the env one. The tasks of a density piece and
// the units of the prediction of the same half read one piece each.
int psi_piece_dot(const SymmetryRules& rules, int cc, bool env);
// The owners of the pieces (q-group label, dot state) of the U(1) layout of target over Ls / Rs,
// balanced by size over np ranks. The same on every rank.
std::map<std::pair<SZ, int>, int> psi_piece_owners(const SymmetryRules& rules,
                                                   const SZ& target,
                                                   const std::vector<SecRange>& Ls,
                                                   const std::vector<SecRange>& Rs,
                                                   bool env,
                                                   int np);

// Every rank sends to[p] to rank p; the result holds what each rank sent here, the senders in rank
// order, from[p] the offset of rank p's doubles (from[np] the total). Collective.
std::vector<double> psi_exchange(const std::vector<std::vector<double>>& to,
                                 const Distribution& dist,
                                 std::vector<std::size_t>& from);

} // namespace compop
