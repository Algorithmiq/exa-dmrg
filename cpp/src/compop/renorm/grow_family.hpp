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

// The A/B operators of the device grow that run as family programs: an output of one contribution
// whose source is an A/B operator of a stacked layout on the device. The members of a family share the
// contribution's dot, ranks, flags and weight and the classes of their source and output, so the
// source blocks, the products and the output blocks sit at the same offsets in every member's slot,
// and one program projects them all.

#include <array>
#include <map>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/algebra/resident_exec.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/store/residency.hpp"
#include "compop/store/stack_layout.hpp"

namespace compop {

struct GrowFamily {
    FamProgram prog;
    OpKind out_kind = OpKind::A;
    std::vector<int> members;       // key indices, ascending
    std::vector<const double*> src; // per member: its source slot
    // The output blocks of the program: sector pair, dims and offset in an output slot.
    struct Out {
        int bra, ket, rows, cols;
        long off;
    };
    std::vector<Out> outs;
    std::vector<std::vector<int>> member_outs; // per member: the outputs it has, by (bra, ket)
    double flops = 0.0;                        // per member
};

// The families among the keys with a single contribution `single[k]` (null: not a candidate) whose
// source sits in a stacked layout reachable from ctx. secs: the old block's sectors; the outputs are
// laid out over C.keptSecs; cdev[b][j]: the device copy of block j of C.slice[b]. Families of one
// member are left to the per-key path.
std::vector<GrowFamily> plan_grow_families(const RunContext& run,
                                           const std::vector<std::array<int, 5>>& keys,
                                           const std::vector<const SContrib*>& single,
                                           const std::vector<DenseMatrix>& dots,
                                           const std::vector<SecRange>& secs,
                                           const BlockC& C,
                                           const GpuBondCtx& ctx,
                                           const std::vector<std::vector<const double*>>& cdev);

// Runs the families into their members' slots of `lay` in the zero-initialized stash at `base` (scratch
// within scratch_cap doubles per launch) and, with unpack, puts each member's output blocks, by (bra, ket),
// into result[key], downloaded in pieces of bounded host memory.
void run_grow_families(const std::vector<GrowFamily>& fams,
                       const std::vector<std::array<int, 5>>& keys,
                       const StackLayout& lay,
                       double* base,
                       std::size_t scratch_cap,
                       std::map<std::array<int, 5>, BlockSparseOp>& result,
                       bool unpack = true);

} // namespace compop
