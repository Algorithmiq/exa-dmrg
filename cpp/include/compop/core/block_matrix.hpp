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

#include <map>
#include <utility>

#include "compop/core/basis.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/quantum_number.hpp"

namespace compop {

// A block-sparse operator mapping a "ket" basis to a "bra" basis. The operator
// carries a definite quantum-number change delta_q: a nonzero block connects a
// ket sector of quantum number q to the bra sector of quantum number q +
// delta_q. Blocks are dense (bra_dim x ket_dim) matrices keyed by the pair of
// sector indices (bra sector, ket sector).
class BlockMatrix {
public:
    using Key = std::pair<int, int>; // (bra sector index, ket sector index)

    BlockMatrix() = default;
    // An operator without blocks between the two bases, with the shift delta_q.
    BlockMatrix(Basis bra, Basis ket, SZ delta_q) : bra_(std::move(bra)), ket_(std::move(ket)), delta_q_(delta_q) {}

    // The two bases, the shift and the stored blocks.
    const Basis& bra() const { return bra_; }
    const Basis& ket() const { return ket_; }
    SZ delta_q() const { return delta_q_; }
    const std::map<Key, DenseMatrix>& blocks() const { return blocks_; }

    // Access (creating a zero block if absent) the block for the given sector
    // indices. The quantum-number rule bra.q(i) == ket.q(j) + delta_q must hold.
    DenseMatrix& block(int bra_i, int ket_j);
    // Same, addressed by quantum numbers (sectors must exist in the bases).
    DenseMatrix& block_for(SZ bra_q, SZ ket_q);
    // Returns the block for the indices, or nullptr if absent.
    const DenseMatrix* find_block(int bra_i, int ket_j) const;

    // Full (bra.total_dim x ket.total_dim) dense matrix; for testing / FCI.
    DenseMatrix to_dense() const;

    // Multiplies every block by s.
    void scale(double s);

private:
    Basis bra_;
    Basis ket_;
    SZ delta_q_{};
    std::map<Key, DenseMatrix> blocks_;
};

// Operator composition: C = A * B, mapping B.ket -> A.bra. Requires A.ket and
// B.bra to be the same basis (same sectors, same order). delta_q adds.
BlockMatrix multiply(const BlockMatrix& A, const BlockMatrix& B);

// Sum of two operators with identical bra, ket and delta_q.
BlockMatrix add(const BlockMatrix& A, const BlockMatrix& B);

} // namespace compop
