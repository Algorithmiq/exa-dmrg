#pragma once

#include <vector>

// The canonical packed layout of the wavefunction for the matvec plan and its executors.

namespace compop {

struct DotBlockVec;
struct SecRange;
struct SZ;
struct SU2Heff;

// The packed layout of Ψ (σ shares it): the wavefunction blocks in packed order, each with its dot
// pair, its row and column entries, its (r0, c0) key in the block vector, its shape and its packed
// offset. The plan's GEMM offsets, pack and unpack all read it.
struct PsiLayout {
    struct Blk {
        int cc;     // dot pair
        int li, rj; // row / column entry: the block sector (U(1)) or the coupled entry (SU(2))
        int r0, c0; // the block's start row / column, its key in the block vector
        int rows, cols;
        int off; // packed offset
    };
    std::vector<Blk> blk;
    int total = 0;

    // The packed vector of v: blocks of v outside the layout are ignored, missing ones read as zero.
    std::vector<double> pack(const DotBlockVec& v) const;
    // The block vector of a packed vector, its blocks in layout order.
    DotBlockVec unpack(const std::vector<double>& packed) const;
};

// The U(1) layout: per dot pair (c1-major) the (l-sector, r-sector) pairs that couple to the
// target, in (li, rj) order. Throws when the packed vector passes the 32-bit offsets.
PsiLayout psi_layout_u1(const SZ& target, const std::vector<SecRange>& Ls, const std::vector<SecRange>& Rs);
// The SU(2) layout: the blocks of canonical_psi_su2 in its order.
PsiLayout psi_layout_su2(const SU2Heff& h);

} // namespace compop
