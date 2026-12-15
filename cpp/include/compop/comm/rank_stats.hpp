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

// The spread of named per-rank figures over the ranks: minimum, mean and maximum of each name.
#pragma once

#include <string>
#include <vector>

#include "compop/comm/mpi.hpp"

namespace compop {

struct RankValue {
    std::string name;
    double v = 0.0;
};

struct RankStat {
    std::string name;
    double min = 0.0, mean = 0.0, max = 0.0;
    int max_rank = 0; // the lowest rank that holds the maximum
};

// The minimum, mean and maximum over the ranks of `comm` of every named value, on every rank,
// sorted by name. The names are the union over the ranks: a rank without a value under a name
// counts 0 there, and a name a rank passes twice counts the sum of both. A name holds no newline.
// Collective: a vote on a hash of the names; only when the ranks differ, a gather of every rank's
// names to rank 0 and a broadcast of their union; then three reductions of one double per name
// and one for the rank of the maximum.
std::vector<RankStat> rank_stats(std::vector<RankValue> mine, const Comm& comm = compop_mpi());

} // namespace compop
