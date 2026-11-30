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
#include <vector>

#include "compop/core/symmetry.hpp"
#include "compop/memory/shape.hpp"
#include "compop/util/run_context.hpp"

// Device sizes of the GPU grow from block shapes (memory/shape.hpp), as the grow lays them out under
// the given symmetry rules.

namespace compop {

// The multi-rank S/H completion region of a grown block Y over `externals`: one key per external
// orbital and one-index channel (the sector pairs one annihilated electron allows), then H (the
// diagonal sector pairs); and the slab lengths it is completed in under a budget of `budget` doubles
// (whole keys per slab, H alone).
std::size_t estimate_sh_region_doubles(const SymmetryRules& rules,
                                       const BlockShape& Y,
                                       const std::vector<int>& externals);
std::vector<long> estimate_sh_slabs(const SymmetryRules& rules,
                                    const BlockShape& Y,
                                    const std::vector<int>& externals,
                                    long budget);

// The grow's executor result pool of one chunk when X grows to Y: a chunk closes once its
// sub-plans reach `budget` doubles, a sub-plan once its factors do, so a chunk holds less than two
// budgets and one factor (the factor, its dot projection and the kept-basis product).
std::size_t estimate_grow_res_doubles(const SymmetryRules& rules,
                                      const BlockShape& X,
                                      const BlockShape& Y,
                                      long budget);

// The A/B stash a grow leaves resident: at most the grown block's A/B pairs that `rank` of `np`
// owns.
std::size_t estimate_stash_doubles(const RunContext& run, const BlockShape& Y, int rank, int np);

} // namespace compop
