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

#include "compop/core/blocksparse.hpp"
#include "compop/core/matrix.hpp"
#include "compop/renorm/grow_box.hpp"
#include "compop/store/operand.hpp"
#include "compop/util/run_context.hpp"

// The projection of the grow's factors by the box of the rank's group (Config::grow_box).

namespace compop {

struct BlockC;
class GpuBondCtx;

// One contribution of a factor: a stored block, its weight, and whether it enters transposed.
struct GrowFacSrc {
    OperandHandle src;
    double w;
    bool tr;
};

// A factor of an output key: the sum of its contributions on one (dot, bra sector, ket sector) of the
// source block, rows × cols; in SU(2) mode one rank triple and partner class.
struct GrowFac {
    int did, ob, ok, rows, cols;
    int two_k_src, two_k_dot, two_k_out;
    bool hc_pair;
    std::size_t est;
    std::vector<GrowFacSrc> contribs;
};

// Projects the factors of this rank's keys (facs[k]: those of key k; empty for keys it does not
// project here) through the box of its group: the owner forms them from their contributions (resolved
// through src), sends the rows of each panel to the ranks of that panel, every rank projects the
// windows it receives with its pieces of C (iso_pieces) into partial outputs, which go back to their
// owner and are summed there, the ranks of a window's panels in ascending order. Returns per key one
// stub operator whose blocks are its projected output blocks in (bra, ket) order, each registered in
// actx at its values. dots: the call's dot matrices; fam: the recipe family of each key;
// res_budget: the executor's result-pool budget in doubles; fam_flops (optional): receives the
// projection's GEMM flops on this rank by family. Collective over the run's communicator.
std::vector<BlockSparseOp> project_by_box(const RunContext& run,
                                          const GrowBox& box,
                                          const std::vector<std::vector<GrowFac>>& facs,
                                          const std::vector<int>& fam,
                                          const std::vector<DenseMatrix>& dots,
                                          const BlockC& C,
                                          const GpuBondCtx& src,
                                          std::size_t res_budget,
                                          GpuBondCtx& actx,
                                          double* fam_flops);

} // namespace compop
