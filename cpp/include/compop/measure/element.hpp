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

// The exact element evaluator of the measurements.
//
// Every 1-/2-RDM element is an expectation of 2 or 4 elementary operators ⟨Ψ| a^(†)_{o₁σ₁} …
// |Ψ⟩. At the bond assigned to the element (its second-smallest orbital, clamped to K−2 — so
// any orbital carrying more than 2 operators sits on a centre dot, where products are exact
// 4×4 matrix algebra), the operator string factorizes over (L | c1 | c2 | R) with
//   · at most one elementary operator on L  → the stored per-orbital cre/des of the L block,
//   · at most two on R, normal-ordered      → one stored A/B family operator (or a transpose)
//     of the R block — never a product of two renormalized operators, so no truncation error
//     beyond the state's own,
//   · anything on the dots                  → exact site-matrix products.
// Fermionic bookkeeping: the stored block operators carry their Jordan-Wigner strings inside
// the block (renorm_block.hpp); the cross-factor strings are tracked explicitly — every elementary
// operator inserts a parity marker P on each factor left of its own, and normal-ordering the
// per-factor sequences (P moved left past odd locals) yields the exact sign and a residual
// P^k per factor, applied as a bra-sector parity at contraction time.
#pragma once

#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/matrix.hpp"
#include "compop/store/renorm_block.hpp" // RenormBlock

namespace compop {

struct DotBlockVec;

// One elementary second-quantized operator: global orbital, spin (0 = α, 1 = β), dagger flag.
struct ElemOp {
    int orb;
    int spin;
    bool dag;
};

// Exact ⟨Ψ_b| ops[0]·ops[1]·… |Ψ_b⟩ at bond b (Ψ_b = the bond's two-site state; Lb/Rb the
// stored L/R blocks, vacuum blocks at the chain edges). The operator list must satisfy the
// factorization limits above (≤1 elementary op on L, ≤2 normal-ordered on R); dot operators
// are unrestricted. Returns 0 for structurally-forbidden patterns (missing sectors/blocks).
double rdm_eval(const std::vector<ElemOp>& ops,
                const DotBlockVec& psi,
                const RenormBlock& Lb,
                const RenormBlock& Rb,
                int b,
                int K);

// The shared contraction ⟨Ψ| (P^kL·O_L) ⊗ D1 ⊗ D2 ⊗ (P^kR·O_R) |Ψ⟩ over the block-sparse
// two-site state (O_L/O_R nullable = identity; P^k = bra-sector parity, the residual of the
// cross-factor Jordan-Wigner bookkeeping).
double bond_sandwich(const DotBlockVec& psi,
                     const std::vector<SecRange>& Ls,
                     const std::vector<SecRange>& Rs,
                     const BlockSparseOp* OL,
                     int kL,
                     const DenseMatrix& D1,
                     const DenseMatrix& D2,
                     const BlockSparseOp* OR2,
                     int kR);

// The bond an operator list is evaluated at: min(second-smallest orbital, K−2). Repeated
// orbitals land on the dots there; the L/R limits above hold for every 2- and 4-operator
// element (see element.cpp).
int rdm_bond(const std::vector<ElemOp>& ops, int K);

} // namespace compop
