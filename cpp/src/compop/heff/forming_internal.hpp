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

// Internals shared by the matvec's device forming units (comp_s / comp_h). Not installed — private to
// cpp/src/compop.
#pragma once

#include <array>
#include <map>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp" // SContrib

namespace compop {
namespace detail {

// Device-resident weighted reduction of a recipe into one factor list per output key (comp_s.cpp,
// which documents keep_dev / region_off / keep_only). pad_facs: above one rank, a factor for every
// (key, dot) of the recipe even where this rank has no block for it, so the factor lists match across
// ranks. ctx: the bond context the sources resolve against (nullptr: none).
std::map<std::array<int, 4>, DotOp> reduce_facs_gpu(const RunContext& run,
                                                    const std::vector<SContrib>& recipe,
                                                    const std::vector<DenseMatrix>& dots,
                                                    const std::vector<SecRange>& secs,
                                                    int M,
                                                    bool pad_facs = false,
                                                    double* keep_dev = nullptr,
                                                    const std::map<std::array<int, 7>, long>* region_off = nullptr,
                                                    bool keep_only = false,
                                                    const GpuBondCtx* ctx = nullptr);

// A run of slots [s0, s1) of a key's region layout that this rank downloads: koff doubles after the
// key's first slot, len doubles long, at `stage` in the call's owned staging.
struct SOwnRun {
    int s0, s1;
    long koff, len, stage;
};
using SOwnRuns = std::map<const std::array<int, 2>*, std::vector<SOwnRun>>;

// The comp-S forming of one call by the grid's columns (comp_s_columns.cpp). `recipe` holds every
// contribution of the call (the zero dots pruned, the weights as built), `layout` the call's
// rank-uniform region (keys pointed to by `runs`), `split` its S split (nullptr: every key whole on
// its S-key owner). This rank's runs (own_total doubles, laid out by `runs`) land on the device, and
// their first own_host doubles in the host `stage`; a pinned stage is filled on the download lane, which
// the caller drains before reading it. Returns the device copy of the runs, valid until the column
// region's scratch (MemTag::ColRegion) is released.
const double* comp_s_columns(const RunContext& run,
                             const RenormBlock& X,
                             const std::vector<SContrib>& recipe,
                             const SLayout& layout,
                             const std::vector<SecRange>& secs,
                             const SSplit* split,
                             const SOwnRuns& runs,
                             long own_total,
                             long own_host,
                             double* stage,
                             bool stage_pinned,
                             const GpuBondCtx* ctx);

} // namespace detail
} // namespace compop
