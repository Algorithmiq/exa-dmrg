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

#include <algorithm>

#include <memory>
#include <utility>
#include <vector>

// The term list of a bond Hamiltonian, one type for both symmetries.

namespace compop {

class DenseMatrix;
struct BlockSparseOp;

// The rows of an operator a term applies, by row sector: per sector s the rows [lo[s], hi[s]) (none
// when they are equal).
struct KeepRows {
    std::vector<int> lo, hi;
    // The kept rows of sector s: the whole sector of len rows when keep is null.
    static std::pair<int, int> of(const KeepRows* keep, int s, int len) {
        if (!keep)
            return {0, len};
        return {keep->lo[static_cast<std::size_t>(s)], keep->hi[static_cast<std::size_t>(s)]};
    }
    // The rows both keep (null: every row).
    static std::pair<int, int> both(const KeepRows* a, const KeepRows* b, int s, int len) {
        const auto [a0, a1] = of(a, s, len);
        const auto [b0, b1] = of(b, s, len);
        return {std::max(a0, b0), std::max(std::max(a0, b0), std::min(a1, b1))};
    }
};

// What the spin-adapted recoupling of a term reads; all zero in U(1). Ranks are doubled.
struct SymPayload {
    signed char kL = 0, kC1 = 0, kSys = 0; // the L operator, the c1 dot, their coupled sys rank
    signed char kC2 = 0, kR = 0, kEnv = 0; // the c2 dot, the R operator, their coupled env rank
    bool trL = false, trR = false;         // the factor is the adjoint tensor of the stored operator
    // The factor is a literal-transpose partner inside its side (an H factor with hc_pair): its
    // data is already transposed, only its recoupling takes the swapped labels.
    bool swapL = false, swapR = false;
};

// One term µ of the bond Hamiltonian H = Σ_µ coeff · Ô^L ⊗ D1 ⊗ D2 ⊗ Ô^R
// over L | c1 | c2 | R. The block operands are operators whose block x is the operand
// operand_handle(*L, x) (store/operand.hpp); the dots are the centre-site operators (4 × 4 in U(1),
// the 3 × 3 reduced matrices in SU(2)). The internal Jordan-Wigner strings of each side are in its
// operators; sys_jw is the sys|env coupling parity (-1)^{N_sys}, taken on the input side of the
// chain, on the output side for the hc partner.
struct HTerm {
    const BlockSparseOp* L = nullptr; // on the L block (nullptr: identity)
    const DenseMatrix* D1 = nullptr;  // on c1 (nullptr: identity)
    const DenseMatrix* D2 = nullptr;  // on c2 (nullptr: identity)
    const BlockSparseOp* R = nullptr; // on the R block (nullptr: identity)
    double coeff = 1.0;
    bool hc = false;     // the hermitian-conjugate (literal-transpose) partner of a base term
    bool sys_jw = false; // apply the sys|env coupling parity
    SymPayload sym;
    int owner = 0; // the rank that applies the term (Distribution)
    // The COMPOP_COST_DUMP key (-1: none): 8 · the canonical pair index of the key the owner is
    // computed from (compop_pair_index over the owner map's sites; for an S term the diagonal pair of
    // its site) + the class: 0 two-index term, 1 S coupling, 2 internal two-index coupling, 3 internal
    // S coupling, 4 one-side or round-robin term (the running index in place of the pair index).
    int cost_key = -1;
    // The rows of one operator this term applies (the matvec by cells): keep_side 0 = L, 1 = R, -1 =
    // all; of the operator's blocks of bra sector s only the rows [keep->lo[s], keep->hi[s]). The term
    // is linear in the operator, so the ranks of a grid row, each applying its own rows, add up to the
    // whole term.
    signed char keep_side = -1;
    std::shared_ptr<const KeepRows> keep;
    // The columns of one operator this term applies (the matvec by row boxes): cols_side 0 = L, 1 = R,
    // -1 = all; of the operator's blocks of ket sector s only the columns [cols->lo[s], cols->hi[s]).
    // On a side whose operator is the identity, keep and cols both restrict that side's index.
    signed char cols_side = -1;
    std::shared_ptr<const KeepRows> cols;
};

using TermList = std::vector<HTerm>;

} // namespace compop
