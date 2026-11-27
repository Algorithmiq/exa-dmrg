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

// The canonical packed layout of the wavefunction for the matvec plan and its executors.

namespace compop {

struct BlockLayout;
struct DotBlockVec;
struct SecRange;
struct SZ;
struct CompH;

// The packed layout of Ψ (σ shares it): the wavefunction blocks in packed order, each with its dot
// pair, its row and column entries, its (r0, c0) key in the block vector, its shape and its packed
// offset. The plan's GEMM offsets, pack and unpack all read it.
struct PsiLayout {
    // One wavefunction block.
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

    // The wide layout of a columns, in which an executor applies several roots at once: block b
    // holds rows × (a · cols) doubles at a · off, the a columns of each block row side by side,
    // i.e. (rows, a, cols). A stage-1 GEMM over a block then runs with M = rows · a and the
    // leading dimensions of one column, a stage-2 GEMM with N = cols · a and the leading
    // dimension cols · a. wide_pos is the position of element (r, c) of block b in column i.
    std::size_t wide_pos(int b, int a, int i, int r, int c) const;
    // cols: a packed vectors back to back, column i at cols + i · total; wide: a · total doubles.
    void pack_cols(const double* cols, int a, double* wide) const;
    // The inverse of pack_cols.
    void unpack_cols(const double* wide, int a, double* cols) const;
    // The same from and into columns stored in a BlockLayout (l.a columns): the entries of Y outside
    // the packed length stay as they are.
    void gather_wide(const double* X, const BlockLayout& l, double* wide) const;
    void scatter_wide(const double* wide, const BlockLayout& l, double* Y) const;
};

// The U(1) layout: per dot pair (c1-major) the (l-sector, r-sector) pairs that couple to the
// target, in (li, rj) order. Throws when the packed vector passes the 32-bit offsets.
PsiLayout psi_layout_u1(const SZ& target, const std::vector<SecRange>& Ls, const std::vector<SecRange>& Rs);
// The SU(2) layout: the blocks of canonical_psi_su2 in its order. Throws when the packed vector passes
// the 32-bit offsets.
PsiLayout psi_layout_su2(const CompH& h);

} // namespace compop
