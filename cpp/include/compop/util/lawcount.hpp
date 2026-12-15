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

// Per-rank counters of the scaling-law report (Config::law_report): the figures no other account
// keeps per rank (the two-site vector a rank holds, its isometries, the dot-extension factors, the
// decimation's sectors, the bond visits). Each is a named item with a unit, summed (law_add) or
// raised to its largest value (law_max) between two reports; the sweep summary reduces them over
// the ranks (sweep/law_report.hpp) and clears them. A call looks its item up by name, so callers
// count once per bond or executor, never per kernel. Nothing is counted while law_report is off.
#pragma once

#include <string>
#include <vector>

namespace compop {

// Whether the active configuration asks for the report.
bool law_on();
// Add v to the item (a sum over the interval), or raise it to v (a maximum over the interval).
void law_add(const char* item, const char* unit, double v);
void law_max(const char* item, const char* unit, double v);

struct LawCount {
    std::string item, unit;
    double v = 0.0;
};
// This rank's counters since the last clear, in the order of their first use.
std::vector<LawCount> law_counts();
void law_counts_clear();

} // namespace compop
