#pragma once

#include <cstddef>
#include <vector>

#include "compop/core/matrix.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/core/symmetry.hpp"

// Block-sparse operator storage for the compop engine. The renormalized basis is SECTOR-ORDERED
// (kept states sorted by (N,2Sz) quantum number), so each symmetry sector is a CONTIGUOUS index
// range and a block-sparse operator is just the list of its structurally-nonzero
// (bra-sector, ket-sector) dense sub-blocks. This is the storage the GPU executor batches its
// GEMMs over, and the ~M²/S memory footprint (vs dense M²) that makes large systems reachable.

namespace compop {

// One contiguous (N,2Sz) sector of a sector-ordered basis: q at basis indices [start, start+len).
struct SecRange {
    SZ q;
    int start = 0;
    int len = 0;
};

// Contiguous sector ranges of a sector-ordered basis (each distinct qn a single run).
// For sector_vecs output this is exact; the function groups maximal equal-qn runs.
std::vector<SecRange> sector_ranges(const std::vector<SZ>& qn);

// The four centre-site (dot) states |0>, |↑>, |↓>, |↑↓>: quantum number and particle count of
// each. Shared by every layer that resolves a dot index (wavefunction, decimation, term builds).
// These are the U(1) states; the mode-aware accessors are dot_qn()/n_dot_states()
// (common/symmetry.hpp), which agree with this table in U1 mode.
inline const SZ kSiteQN[4] = {SZ{0, 0}, SZ{1, 1}, SZ{1, -1}, SZ{2, 0}};
inline constexpr int kSiteN[4] = {0, 1, 1, 2};

// A block-sparse operator over a (bra basis, ket basis): only the structurally-nonzero
// (bra-sector, ket-sector) dense sub-blocks are stored. bra[i]/ket[i] index into the
// respective SecRange lists; blk[i] is the (braS[bra[i]].len × ketS[ket[i]].len) block.
struct BlockSparseOp {
    std::vector<int> bra, ket;
    std::vector<DenseMatrix> blk;
    // Compact-shell mode: a comp-op SHELL (comp_shell — its values are formed ON the GPU)
    // stores each block as its DIAGONAL only (a min(rows,cols) × 1 DenseMatrix) instead of a
    // full-size zero fill; vrows/vcols carry the block's TRUE dims. Non-empty vrows ⇒ every blk[i]
    // is compact. Consumers read dims via brows/bcols (== blk dims for normal ops); the GPU plan
    // sizes the formed d_op slot from the virtual dims and never uploads/reads the host data as a
    // matrix (formed blocks skip the upload; the diagonal is read by diagonal_bs only). Written
    // exclusively by bs_axpy_shell.
    std::vector<int> vrows, vcols;

    int nblocks() const { return static_cast<int>(blk.size()); }
    bool shell() const { return !vrows.empty(); }
    int brows(int i) const { return vrows.empty() ? blk[i].rows() : vrows[i]; }
    int bcols(int i) const { return vcols.empty() ? blk[i].cols() : vcols[i]; }
    std::size_t elems() const { // stored doubles (memory footprint)
        std::size_t n = 0;
        for (const auto& b : blk)
            n += b.data().size();
        return n;
    }
    std::size_t velems() const { // VIRTUAL doubles (GEMM / d_op footprint; == elems() unless shell)
        if (vrows.empty())
            return elems();
        std::size_t n = 0;
        for (int i = 0; i < nblocks(); ++i)
            n += static_cast<std::size_t>(vrows[i]) * vcols[i];
        return n;
    }
    DenseMatrix to_dense(const std::vector<SecRange>& braS,
                         int braDim,
                         const std::vector<SecRange>& ketS,
                         int ketDim) const;
};

// Build a block-sparse operator from a dense one by QUANTUM-NUMBER SELECTION (block-sparse
// DMRG: sparsity is structural, from symmetry — NO magnitude threshold). A
// (bra-sector, ket-sector) block is kept iff the operator's symmetry allows that transition
// (sym_allows, common/symmetry.hpp); every such block is kept in full, all others are
// structural zeros and dropped. An operator may carry several symmetries (e.g. the U(1) Q, whose
// Coulomb and exchange parts shift S_z differently). braS/ketS are the sector ranges of O's
// row/column basis. See op_sym() in renorm_block.hpp for an operator family's symmetry.
BlockSparseOp to_blocksparse(const DenseMatrix& O,
                             const std::vector<SecRange>& braS,
                             const std::vector<SecRange>& ketS,
                             const OpSymSet& allowed);

// --- Block-sparse arithmetic over a single (bra==ket) sector basis -----------------------
// Structural (no tolerance): used to build renormalized operators without ever forming the
// dense M×M matrix. The BlockSparseOps' bra/ket index a shared SecRange list, so a matching
// inner sector has the same length on both sides.

// dst += scale · src  (matching (bra,ket) blocks summed; new ones appended).
void bs_axpy(BlockSparseOp& dst, const BlockSparseOp& src, double scale);

// Create the block STRUCTURE (absent (bra,ket) appended zero-filled, in src order; tr swaps
// bra/ket like bs_transpose) that a bs_axpy of (tr?srcᵀ:src) would leave, WITHOUT any element
// arithmetic. Used by the MPI S build to keep the block set rank-uniform for the flat merge
// while skipping the O(M²) work of a zero-weight (non-owned) contribution.
void bs_axpy_structure(BlockSparseOp& dst, const BlockSparseOp& src, bool tr);

// SHELL: build the block STRUCTURE that repeated bs_axpy(dst, src_k, ·) would, but only accumulate the
// M-DIAGONAL (dst(i,i) += scale·src(i,i) on the bra==ket sector blocks); the off-diagonal is left zero.
// The caller fills the off-diagonal another way (the GPU forming reconstructs the full Σ coeff·src
// in d_op), so the O(K³·M²) host reduction drops to O(K³·M) — while the host copy still carries the correct
// diagonal for the block-sparse Davidson preconditioner (diagonal_bs reads only the operator diagonals).
void bs_axpy_shell(BlockSparseOp& dst, const BlockSparseOp& src, double scale);

// C = A · B   (C(i,j) = Σ_k A(i,k) · B(k,j)).
BlockSparseOp bs_matmul(const BlockSparseOp& A, const BlockSparseOp& B);

// Multiply by a SECTOR-DIAGONAL operator D (one diagonal block per sector, e.g. the JW parity PX or
// identity IX built by bs_diag) as a row/column scaling instead of a GEMM. bs_diag_mul_right(O, D) =
// O·D scales each column j of O by D's diagonal entry for O's ket sector; bs_diag_mul_left(D, O) =
// D·O scales each row i by D's diagonal for O's bra sector. Both are BIT-IDENTICAL to bs_matmul with
// D (the off-diagonal D entries are exact zeros that add nothing to the GEMM sum) but O(nnz) instead
// of a per-block GEMM. The complementary-operator construction multiplies renormalized ops by the
// diagonal parity PX O(K²–K³) times — all of which are really this scaling, not a GEMM. D MUST be
// sector-diagonal (each block square with bra==ket); off-diagonal D blocks are ignored.
BlockSparseOp bs_diag_mul_right(const BlockSparseOp& O, const BlockSparseOp& D);
BlockSparseOp bs_diag_mul_left(const BlockSparseOp& D, const BlockSparseOp& O);

// C = Aᵀ   ((bra,ket) → (ket,bra), each block transposed).
BlockSparseOp bs_transpose(const BlockSparseOp& A);

// The ADJOINT tensor of a stored rank-k operator over the sector list `secs`: each block
// transposed and scaled by c_adj(S_bra, S_ket, k) of the seam — exactly bs_transpose in U1 mode
// (c_adj ≡ 1), the des-from-cre / partner-from-canonical relation in SU2 mode.
BlockSparseOp bs_adjoint(const BlockSparseOp& A, int two_k, const std::vector<SecRange>& secs);

// Shrink a FULL operator in place to a compact stub: each block becomes its diagonal column
// (min(rows,cols) × 1 — the only host data any consumer reads from a shell: diagonal_bs), the
// true dims move to vrows/vcols. The stub blocks keep UNIQUE allocations, so the device-resident
// registry (GpuBondCtx::register_resident, keyed by host pointers) works on stubs. No-op for
// shells and empty ops. The A/B host-offload (renorm_block.hpp RenormBlock::ab_stub) is the writer.
void bs_to_stub(BlockSparseOp& op);
// Structural stub of `op` (block keys, true dims, block diagonals — no full payload) WITHOUT
// consuming `op`: for a caller that hands the payload ON instead of dropping it (the A/B spill
// moves it to the pager), so the stub and the full operator never coexist as two copies. Scrubbing
// the GPU registry is the caller's business here — the payload does not die at this point.
BlockSparseOp bs_stub_of(const BlockSparseOp& op);

// Diagonal operator diag(d) (d length = basis dim) as block-sparse over `secs`.
BlockSparseOp bs_diag(const std::vector<double>& d, const std::vector<SecRange>& secs);

} // namespace compop
