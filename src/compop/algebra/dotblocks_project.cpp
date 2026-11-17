// Renormalization projection R = C^T O C of a grown dot-operator on the host (trunc_dot_bs, used by
// the CPU grow and by the fused build+project path of dotblocks_build.cpp).
#include "compop/algebra/dotblocks.hpp"
#include "compop/core/coupled.hpp" // dot_pair / n_dot_states — the centre-site index space

#include "compop/decimate/renorm_bs.hpp" // BlockC

namespace compop {

// Block-sparse truncation of a grown dot-operator: R = Σ_{a,b} C_aᵀ · O_{ab} · C_b, formed entirely
// via bs_matmul — NO dense Ca slice, NO dense O(a,b) block, NO dense M×M intermediate. O.blk[a*4+b]
// and the C dot-slices index the SAME old-block sector list (X.secs == BlockC.blockSecs); the result
// indexes the kept-basis sectors. Used by the projection pass AND by the fused-grow build path.
BlockSparseOp trunc_dot_bs(const DotOp& O, const BlockC& C) {
    BlockSparseOp R;
    for (int a = 0; a < n_dot_states(); ++a) {
        const BlockSparseOp CaT = bs_transpose(C.slice[a]); // (kept × block)
        for (int b = 0; b < n_dot_states(); ++b) {
            if (!O.has(a, b))
                continue;
            const BlockSparseOp T = bs_matmul(O.blk[dot_pair(a, b)], C.slice[b]); // (block × kept)
            bs_axpy(R, bs_matmul(CaT, T), 1.0);                                   // (kept × kept)
        }
    }
    return R;
}

} // namespace compop
