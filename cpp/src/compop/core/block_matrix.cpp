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

#include "compop/core/block_matrix.hpp"

#include <cassert>

namespace compop {

DenseMatrix& BlockMatrix::block(int bra_i, int ket_j) {
    assert(bra_i >= 0 && bra_i < bra_.size());
    assert(ket_j >= 0 && ket_j < ket_.size());
    // Quantum-number conservation: bra sector == ket sector + delta_q.
    assert(bra_.q(bra_i) == ket_.q(ket_j) + delta_q_);

    const Key key{bra_i, ket_j};
    auto it = blocks_.find(key);
    if (it == blocks_.end())
        it = blocks_.emplace(key, DenseMatrix(bra_.dim(bra_i), ket_.dim(ket_j), 0.0)).first;
    return it->second;
}

DenseMatrix& BlockMatrix::block_for(SZ bra_q, SZ ket_q) {
    const int i = bra_.find(bra_q);
    const int j = ket_.find(ket_q);
    assert(i >= 0 && j >= 0);
    return block(i, j);
}

const DenseMatrix* BlockMatrix::find_block(int bra_i, int ket_j) const {
    auto it = blocks_.find(Key{bra_i, ket_j});
    return it == blocks_.end() ? nullptr : &it->second;
}

DenseMatrix BlockMatrix::to_dense() const {
    DenseMatrix M(bra_.total_dim(), ket_.total_dim(), 0.0);
    for (const auto& [key, blk] : blocks_) {
        const int oi = bra_.offset(key.first);
        const int oj = ket_.offset(key.second);
        for (int r = 0; r < blk.rows(); ++r)
            for (int c = 0; c < blk.cols(); ++c)
                M(oi + r, oj + c) = blk(r, c);
    }
    return M;
}

void BlockMatrix::scale(double s) {
    for (auto& [key, blk] : blocks_)
        for (double& x : blk.data())
            x *= s;
}

BlockMatrix multiply(const BlockMatrix& A, const BlockMatrix& B) {
    // C maps B.ket -> A.bra; the contracted index is A.ket == B.bra.
    BlockMatrix C(A.bra(), B.ket(), A.delta_q() + B.delta_q());
    for (const auto& [ka, blkA] : A.blocks()) {
        const int i = ka.first;  // A bra sector
        const int s = ka.second; // contracted sector (A ket)
        for (const auto& [kb, blkB] : B.blocks()) {
            if (kb.first != s)
                continue;            // match contracted sector (B bra)
            const int j = kb.second; // B ket sector
            DenseMatrix& c = C.block(i, j);
            gemm(1.0, blkA, blkB, 1.0, c);
        }
    }
    return C;
}

BlockMatrix add(const BlockMatrix& A, const BlockMatrix& B) {
    assert(A.delta_q() == B.delta_q());
    BlockMatrix C = A;
    for (const auto& [key, blkB] : B.blocks()) {
        DenseMatrix& c = C.block(key.first, key.second);
        assert(c.rows() == blkB.rows() && c.cols() == blkB.cols());
        for (std::size_t n = 0; n < c.data().size(); ++n)
            c.data()[n] += blkB.data()[n];
    }
    return C;
}

} // namespace compop
