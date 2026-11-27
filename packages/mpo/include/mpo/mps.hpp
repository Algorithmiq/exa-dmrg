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

#include <cmath>
#include <map>
#include <utility>
#include <vector>

#include "mpo/core/basis.hpp"
#include "mpo/core/matrix.hpp"
#include "mpo/core/quantum_number.hpp"

namespace mpo {

// Rank-3 MPS site tensor with legs (left bond, physical, right bond). Quantum
// numbers flow left -> right: q_left + q_phys = q_right. Blocks are keyed by
// (left sector index, physical sector index); the right sector is fixed by
// fusion. Each block is a dense (left_dim x right_dim) matrix.
struct MPSTensor {
    Basis left;
    Basis phys;
    Basis right;
    std::map<std::pair<int, int>, DenseMatrix> blocks;

    const DenseMatrix* block(int li, int pi) const {
        auto it = blocks.find({li, pi});
        return it == blocks.end() ? nullptr : &it->second;
    }
};

struct MPS {
    std::vector<MPSTensor> tensors;

    int size() const { return static_cast<int>(tensors.size()); }
    // Total quantum number = the single sector of the right-most bond.
    SZ target() const { return tensors.back().right.q(0); }
};

// Product-state (single-determinant) MPS. occ[i] in {0,1,2,3} selects the site
// state |0>, |up>, |dn>, |updn> on orbital i.
MPS make_product_mps(const std::vector<int>& occ);

// <bra|ket>. For MPS of definite total quantum number this is a scalar; returns
// 0 when the two states live in different total-quantum-number sectors.
double overlap(const MPS& bra, const MPS& ket);

inline double norm(const MPS& m) {
    return std::sqrt(overlap(m, m));
}

} // namespace mpo
