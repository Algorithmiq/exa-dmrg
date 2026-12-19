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

// The S and H operators of the device grow as group programs. Their contributions are grouped by the
// source's class (the members of a stacked A/B class, read in place, or a set of other sources packed
// into one stack), the ranks and the flags. Every dot operator is a sum of dot elements E_ab, so per
// group and element the factor of output n is Σ_m W(m, n) · source m, with W(m, n) the summed weights
// times D_m(a, b): one GEMM over the members for all outputs. One program per group then projects the
// factors of all its outputs, as the family programs do, and adds them into the outputs.

#include <array>
#include <map>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/algebra/resident_exec.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/store/residency.hpp"
#include "compop/store/stack_layout.hpp"

namespace compop {

struct ShGroup {
    FamProgram prog;
    std::vector<int> outs;                   // the program's members: positions in the output list, ascending
    std::vector<std::array<int, 2>> written; // the output blocks (bra, ket) it adds to, ascending
    double flops = 0.0;                      // all members
};

// The output slot of an S/H key: the offset of each sector pair (bra, ket) of the kept sectors.
using ShSlot = std::map<std::array<int, 2>, long>;

// A class group of S cross terms (SGroup) read from its stacked class of X: the group's member rows
// this rank sums, their members in the class and their sources.
struct ShClassGroup {
    const SGroup* g = nullptr;
    const StackClass* cls = nullptr;
    const double* base = nullptr; // the class's member 0 on the device
    std::vector<int> row, member;
    std::vector<const BlockSparseOp*> src;
};

// The groups of the outputs keys[outs[n]] with contributions contribs[n], plus those of the class
// groups cgroups, and slots slot[n] (the same for the keys of one family and spin channel). secs: the
// old block's sectors; cdev[b][j]: the device copy of block j of C.slice[b]. Every source block must
// be on the device (stacked or through ctx).
std::vector<ShGroup> plan_grow_sh(const RunContext& run,
                                  const std::vector<std::array<int, 5>>& keys,
                                  const std::vector<int>& outs,
                                  const std::vector<const std::vector<const SContrib*>*>& contribs,
                                  const std::vector<ShClassGroup>& cgroups,
                                  const std::vector<const ShSlot*>& slot,
                                  const std::vector<DenseMatrix>& dots,
                                  const std::vector<SecRange>& secs,
                                  const BlockC& C,
                                  const GpuBondCtx& ctx,
                                  const std::vector<std::vector<const double*>>& cdev);

// Adds the groups' projections of the outputs [lo, hi) of the output list into their slots out[n], on the
// default stream, with scratch within scratch_cap doubles per launch.
void run_grow_sh(const std::vector<ShGroup>& groups,
                 int lo,
                 int hi,
                 const std::vector<double*>& out,
                 std::size_t scratch_cap);

} // namespace compop
