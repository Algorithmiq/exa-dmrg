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

#include "compop/core/matrix.hpp"
#include "compop/core/operand_id.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/core/symmetry.hpp"

// Block-sparse operator storage for the compop engine. The renormalized basis is sector-ordered
// (kept states sorted by (N,2Sz) quantum number), so each symmetry sector is a contiguous index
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
// These are the U(1) states; the mode-aware accessors are SymmetryRules::dot_qn and
// SymmetryRules::n_dot_states (compop/core/symmetry.hpp), which agree with this table in U1 mode.
inline const SZ kSiteQN[4] = {SZ{0, 0}, SZ{1, 1}, SZ{1, -1}, SZ{2, 0}};
inline constexpr int kSiteN[4] = {0, 1, 1, 2};

// The identity of an operator held by a BlockSparseOp. A copy names no operator (it may be
// changed independently of the original) until it is stamped, or set explicitly where the copy is
// the same operator; a move keeps the identity.
class OpIdTag {
public:
    OpIdTag() = default;
    OpIdTag(const OpIdTag&) noexcept {}
    OpIdTag(OpIdTag&& o) noexcept : id_(o.id_) { o.id_ = OpId{}; }
    OpIdTag& operator=(const OpIdTag&) noexcept {
        id_ = OpId{};
        return *this;
    }
    OpIdTag& operator=(OpIdTag&& o) noexcept {
        if (this != &o) {
            id_ = o.id_;
            o.id_ = OpId{};
        }
        return *this;
    }
    // The identity, anonymous while none is set.
    const OpId& get() const { return id_; }
    // Names the operator.
    void set(const OpId& id) { id_ = id; }
    // Whether an identity is set.
    bool named() const { return id_.named(); }

private:
    OpId id_;
};

// What the host holds of an operator: every block in full, each block's diagonal only (a stub or a
// shell), or nothing.
enum class HostForm : unsigned char { Full, Diag, Absent };
// Why the host holds less than the full operator: another rank owns it, its payload went to the
// A/B spill, or the executor forms its values on the device.
enum class StubWhy : unsigned char { None, Foreign, Offloaded, Formed };

// A block-sparse operator over a (bra basis, ket basis): only the structurally-nonzero
// (bra-sector, ket-sector) dense sub-blocks are stored. bra[i]/ket[i] index into the
// respective SecRange lists; blk[i] is the (braS[bra[i]].len × ketS[ket[i]].len) block.
struct BlockSparseOp {
    std::vector<int> bra, ket;
    std::vector<DenseMatrix> blk;
    // Compact-shell mode: a comp-op shell (comp_shell — its values are formed on the GPU)
    // stores each block as its diagonal only (a min(rows,cols) × 1 DenseMatrix) instead of a
    // full-size zero fill; vrows/vcols carry the block's true dims. Non-empty vrows ⇒ every blk[i]
    // is compact. Consumers read dims via brows/bcols (== blk dims for normal ops); the GPU plan
    // sizes the formed d_op slot from the virtual dims and never uploads/reads the host data as a
    // matrix (formed blocks skip the upload; the diagonal is read by the matvec diagonal only). Written by
    // the matvec's recipe reducers and by bs_to_stub / bs_stub_of.
    std::vector<int> vrows, vcols;
    OpIdTag id;                  // the operator this is (anonymous unless stamped)
    StubWhy why = StubWhy::None; // set with the stub or shell form

    // Number of stored blocks.
    int nblocks() const { return static_cast<int>(blk.size()); }
    // Whether the blocks hold their diagonal only.
    bool shell() const { return !vrows.empty(); }
    // Diag for a shell, else Full.
    HostForm host_form() const { return shell() ? HostForm::Diag : HostForm::Full; }
    // True row and column count of block i.
    int brows(int i) const { return vrows.empty() ? blk[i].rows() : vrows[i]; }
    int bcols(int i) const { return vcols.empty() ? blk[i].cols() : vcols[i]; }
    std::size_t elems() const { // stored doubles (memory footprint)
        std::size_t n = 0;
        for (const auto& b : blk)
            n += b.data().size();
        return n;
    }
    std::size_t velems() const { // virtual doubles (GEMM / d_op footprint; == elems() unless shell)
        if (vrows.empty())
            return elems();
        std::size_t n = 0;
        for (int i = 0; i < nblocks(); ++i)
            n += static_cast<std::size_t>(vrows[i]) * vcols[i];
        return n;
    }
    // The dense braDim × ketDim matrix: every block copied to its sector ranges, zero elsewhere. Not for a
    // shell, whose blocks hold the diagonal only.
    DenseMatrix to_dense(const std::vector<SecRange>& braS,
                         int braDim,
                         const std::vector<SecRange>& ketS,
                         int ketDim) const;
};

// The id of block x of op (anonymous when op is).
inline OperandId operand_id(const BlockSparseOp& op, int x) {
    if (!op.id.named())
        return OperandId{};
    return make_operand_id(op.id.get(), op.bra[static_cast<std::size_t>(x)], op.ket[static_cast<std::size_t>(x)]);
}

// Build a block-sparse operator from a dense one by quantum-number selection (block-sparse
// DMRG: sparsity is structural, from symmetry — no magnitude threshold). A
// (bra-sector, ket-sector) block is kept iff the operator's symmetry allows that transition
// (SymmetryRules::allows, compop/core/symmetry.hpp); every such block is kept in full, all others are
// structural zeros and dropped. An operator may carry several symmetries (e.g. the U(1) Q, whose
// Coulomb and exchange parts shift S_z differently). braS/ketS are the sector ranges of O's
// row/column basis. See op_sym() in renorm_block.hpp for an operator family's symmetry.
BlockSparseOp to_blocksparse(const SymmetryRules& rules,
                             const DenseMatrix& O,
                             const std::vector<SecRange>& braS,
                             const std::vector<SecRange>& ketS,
                             const OpSymSet& allowed);

// --- Block-sparse arithmetic over a single (bra==ket) sector basis -----------------------
// Structural (no tolerance): used to build renormalized operators without ever forming the
// dense M×M matrix. The BlockSparseOps' bra/ket index a shared SecRange list, so a matching
// inner sector has the same length on both sides.

// dst += scale · src  (matching (bra,ket) blocks summed; new ones appended).
void bs_axpy(BlockSparseOp& dst, const BlockSparseOp& src, double scale);

// Create the block structure (absent (bra,ket) appended zero-filled, in src order; tr swaps
// bra/ket like bs_transpose) that a bs_axpy of (tr?srcᵀ:src) would leave, without any element
// arithmetic. Used by the multi-rank factor builds to keep the block set rank-uniform for the flat
// merge while skipping the O(M²) work of a zero-weight (non-owned) contribution.
void bs_axpy_structure(BlockSparseOp& dst, const BlockSparseOp& src, bool tr);

// C = A · B   (C(i,j) = Σ_k A(i,k) · B(k,j)).
BlockSparseOp bs_matmul(const BlockSparseOp& A, const BlockSparseOp& B);

// Multiply by a sector-diagonal operator D (one diagonal block per sector, e.g. the JW parity PX or
// identity IX built by bs_diag) as a row/column scaling instead of a GEMM. bs_diag_mul_right(O, D) =
// O·D scales each column j of O by D's diagonal entry for O's ket sector; bs_diag_mul_left(D, O) =
// D·O scales each row i by D's diagonal for O's bra sector. Both are bit-identical to bs_matmul with
// D (the off-diagonal D entries are exact zeros that add nothing to the GEMM sum) but O(nnz) instead
// of a per-block GEMM. The complementary-operator construction multiplies renormalized ops by the
// diagonal parity PX O(K²–K³) times — all of which are really this scaling, not a GEMM. D must be
// sector-diagonal (each block square with bra==ket); off-diagonal D blocks are ignored.
BlockSparseOp bs_diag_mul_right(const BlockSparseOp& O, const BlockSparseOp& D);
BlockSparseOp bs_diag_mul_left(const BlockSparseOp& D, const BlockSparseOp& O);

// C = Aᵀ   ((bra,ket) → (ket,bra), each block transposed).
BlockSparseOp bs_transpose(const BlockSparseOp& A);

// The adjoint tensor of a stored rank-k operator over the sector list `secs`: each block
// transposed and scaled by rules.c_adj(S_bra, S_ket, k) — exactly bs_transpose in U1 mode
// (c_adj ≡ 1), the des-from-cre / partner-from-canonical relation in SU2 mode.
BlockSparseOp bs_adjoint(const SymmetryRules& rules,
                         const BlockSparseOp& A,
                         int two_k,
                         const std::vector<SecRange>& secs);

// Shrink a full operator in place to a compact stub: each block becomes its diagonal column
// (min(rows,cols) × 1 — the only host data any consumer reads from a shell: the matvec diagonal), the
// true dims move to vrows/vcols. No-op for shells and empty ops. The stub keeps the operator's
// identity, so the device-resident registries (keyed by operand id) resolve it; why records the
// reason.
void bs_to_stub(BlockSparseOp& op, StubWhy why);
// Structural stub of `op` (block keys, true dims, block diagonals — no full payload) without
// consuming `op`: for a caller that hands the payload on instead of dropping it (the A/B spill
// moves it to the pager), so the stub and the full operator never coexist as two copies. Scrubbing
// the GPU registry is the caller's business here — the payload does not die at this point. The
// stub is the same operator: it carries op's identity.
BlockSparseOp bs_stub_of(const BlockSparseOp& op, StubWhy why);
// Orders the blocks of op by (bra, ket), the order of the stacked layouts and of their stubs.
void bs_sort_blocks(BlockSparseOp& op);

// Diagonal operator diag(d) (d length = basis dim) as block-sparse over `secs`.
BlockSparseOp bs_diag(const std::vector<double>& d, const std::vector<SecRange>& secs);

} // namespace compop
