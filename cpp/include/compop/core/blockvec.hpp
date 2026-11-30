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

#include <array>
#include <vector>

#include "compop/core/blocksparse.hpp" // SecRange
#include "compop/core/matrix.hpp"
#include "compop/core/quantum_number.hpp"

namespace compop {

// Block-sparse two-index vector — the DMRG two-site wavefunction Ψ over a row (sys) basis and a
// column (env) basis, each partitioned into QN sectors. Only the (row-sector, col-sector) blocks
// whose QN sum equals the target sector are stored as dense sub-blocks; everything else is
// structurally zero, and the full dense 4M_L×4M_R Ψ is never materialized.
//
// Only ~S of the S² sector pairs are populated (in the U(1) modes each sys sector couples to the
// target with exactly one env sector), so the footprint is ~M²/S instead of dense M². BlockVecs built over
// the same (rowSecs, colSecs, target) share an identical, ordered block list, so dot/axpy/scal
// iterate them in lockstep.
struct BlockVec {
    // One stored block.
    struct Blk {
        int r0, c0;    // start row / col of this block in the dense (nrow×ncol) layout
        DenseMatrix m; // dense sub-block, rowSec.len × colSec.len
    };
    std::vector<Blk> blocks;

    // Extract the QN-allowed blocks of a dense matrix: block (i,j) is kept iff
    // rowSecs[i].q + colSecs[j].q == target. (D's forbidden entries are expected to be zero.)
    static BlockVec from_dense(const DenseMatrix& D,
                               const std::vector<SecRange>& rowSecs,
                               const std::vector<SecRange>& colSecs,
                               SZ target);
    // Scatter back to a dense (nrow×ncol) matrix (forbidden entries stay 0).
    DenseMatrix to_dense(int nrow, int ncol) const;

    // Total stored elements (for footprint comparison vs dense nrow·ncol).
    long stored() const;
};

double dot(const BlockVec& a, const BlockVec& b);        // Σ_ij a_ij·b_ij over stored blocks
void axpy(BlockVec& y, double alpha, const BlockVec& x); // y += alpha·x  (matching structure)
void scal(BlockVec& v, double alpha);                    // v *= alpha
double norm(const BlockVec& v);                          // sqrt(dot(v,v))

// The dot-pair slots of a dot-resolved wavefunction or operator: four dot states on each side in U1
// mode (SymmetryRules::dot_pair), of which SU2 mode uses the first nine.
inline constexpr int kDotSlots = 16;

// Dot-resolved block-sparse wavefunction: the centre-dot blocks B[rules.dot_pair(c1,c2)], each a BlockVec
// over the L-block / R-block QN sectors (the M_L / M_R block bases, not the dot-extended 4M
// bases). This is the representation the matvec operates on: the operator O^L/O^R GEMMs are
// already per (l-sector, r-sector) block over exactly these sectors. Equivalent to the dense
// Ψ over the dot-extended bases (row l*n_dot+c1, col c2*M_R+r with n_dot = n_dot_states(), 4 in the U(1)
// modes), block-sparse — only QN-allowed (l-sec, r-sec) blocks
// are stored, per dot pair. The Davidson layer carries this as the wavefunction end-to-end.
struct DotBlockVec {
    // blk[rules.dot_pair(c1, c2)]; the last slots stay empty in SU2 mode.
    std::array<BlockVec, kDotSlots> blk;
    // Whether no dot pair holds a block.
    bool empty() const {
        for (const BlockVec& b : blk)
            if (!b.blocks.empty())
                return false;
        return true;
    }

    // From a dense (dot-extended sys)×(dot-extended env) Ψ, given the L-block and R-block sector
    // ranges (over M_L / M_R) and the target QN: dot pair (c1,c2) keeps the (l-sec, r-sec) blocks
    // that couple to the target. (For the matvec Ψ is built directly; this conversion is for
    // init/validation.) The blocks are selected by adding the labels, the rule of the U(1) modes.
    static DotBlockVec from_dense(const SymmetryRules& rules,
                                  const DenseMatrix& Psi,
                                  const std::vector<SecRange>& Lsecs,
                                  const std::vector<SecRange>& Rsecs,
                                  SZ target);
    // The dense sysDim × envDim Ψ over the dot-extended bases, zero outside the stored blocks.
    DenseMatrix to_dense(const SymmetryRules& rules, int sysDim, int envDim) const;
    // Stored elements over all dot pairs.
    long stored() const;
};

// The BlockVec operations over the dot pairs in use. The two operands must have the same block lists. dot adds
// the sums of the dot pairs in pair order.
double dot(const DotBlockVec& a, const DotBlockVec& b);
void axpy(DotBlockVec& y, double alpha, const DotBlockVec& x);
void scal(DotBlockVec& v, double alpha);
double norm(const DotBlockVec& v);

// Reorganize `v` onto `ref`'s exact block structure: for each ref block, take v's matching
// (r0,c0) block or a zero block; drop v's extras. Used to canonicalize a prediction guess (a
// subset of the canonical structure) so the index-aligned dot/axpy in Davidson stay valid.
DotBlockVec match_structure(const DotBlockVec& v, const DotBlockVec& ref);
// The same, taking the matching blocks over from v instead of copying them.
DotBlockVec match_structure(DotBlockVec&& v, const DotBlockVec& ref);

// Reduced density matrices built directly from a DotBlockVec — no dense Ψ is formed. Both are
// block-diagonal in the dot-extended QN; returned dense (the decimation diagonalizes per sector).
//   density_sys = Ψ Ψᵀ  (4M_L × 4M_L), summing over the env index (c2, r)
//   density_env = Ψᵀ Ψ  (4M_R × 4M_R), summing over the sys index (l, c1)
// Bit-exact to matmul(Ψ, Ψᵀ) / matmul(Ψᵀ, Ψ) for Ψ = psi.to_dense(4*ML, 4*MR).
// Test oracles only: production decimation builds ρ per sector (decimate_sys/env_bs).
DenseMatrix density_sys(const SymmetryRules& rules, const DotBlockVec& psi, int ML, int MR);
DenseMatrix density_env(const SymmetryRules& rules, const DotBlockVec& psi, int ML, int MR);

} // namespace compop
