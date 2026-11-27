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

// Renormalization projection R = C^T O C of a grown dot-operator on the host (trunc_dot_bs, used by
// the host executor of the grow recipes).
#include "compop/algebra/dotblocks.hpp"

#include "compop/decimate/renorm_bs.hpp" // BlockC

namespace compop {

// Block-sparse truncation of a grown dot-operator (U(1), see DotOp): R = Σ_{a,b} C_aᵀ · O_{ab} · C_b,
// formed entirely via bs_matmul — no dense Ca slice, no dense O(a,b) block, no dense M×M
// intermediate. O.blk[a*4+b] and the C dot-slices index the same old-block sector list (X.secs ==
// BlockC.blockSecs); the result indexes the kept-basis sectors.
BlockSparseOp trunc_dot_bs(const DotOp& O, const BlockC& C) {
    BlockSparseOp R;
    for (int a = 0; a < DotOp::kDots; ++a) {
        const BlockSparseOp CaT = bs_transpose(C.slice[a]); // (kept × block)
        for (int b = 0; b < DotOp::kDots; ++b) {
            if (!O.has(a, b))
                continue;
            const BlockSparseOp T = bs_matmul(O.blk[DotOp::slot(a, b)], C.slice[b]); // (block × kept)
            bs_axpy(R, bs_matmul(CaT, T), 1.0);                                      // (kept × kept)
        }
    }
    return R;
}

} // namespace compop
