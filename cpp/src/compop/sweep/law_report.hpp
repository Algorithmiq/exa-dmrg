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

// The scaling-law report of a sweep summary (Config::law_report). Private to cpp/src/compop.
#pragma once

#include <vector>

#include "compop/comm/rank_stats.hpp"
#include "compop/sweep/sweep_prof.hpp"

namespace compop {

// Every per-rank figure of the interval between the snapshots a and b, reduced to its minimum,
// mean and maximum over the ranks and printed by rank 0, one line each, between a begin and an end
// line:
//   [law] begin np=<ranks> rows=<r> cols=<c> cells=<0|1> sweep="<label>"
//   [law] <item> <unit> <min> <mean> <max> r<the lowest rank holding the maximum>
//   [law] end
// The items: every line of the collective ledger as comm/<line> in B (payload), wire (modelled link
// bytes, comm_wire_bytes), calls and s (blocked); the memory ledger's interval peak of every tag
// and kind as mem/<kind>/<tag>, and of the kind's total; the host's resident peak (mem/host/rss);
// the block stores' peaks (mem/store/...); the GEMM work of the matvec, the P/Q forming, the comp-S
// forming and the grow, by family where the run counts it (flop/...), and the comp-S forming's
// source elements by class (work/compS-form/...); the applies (count/applies); and every counter of
// util/lawcount.hpp. Lines whose value is 0 on every rank are left out, except the counts.
// Collective: every rank calls it once per summary, before the collective ledger is cleared. It
// clears the law counters and the memory ledger's interval peaks.
void law_report(const RunContext& ctx, const char* label, const ProfSnap& a, const ProfSnap& b);

// This rank's figures and the reduced ones of the last report, named "<item> <unit>" (tests).
const std::vector<RankValue>& law_last_mine();
const std::vector<RankStat>& law_last_stats();

} // namespace compop
