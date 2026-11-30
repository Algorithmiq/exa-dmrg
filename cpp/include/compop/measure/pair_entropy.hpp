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

#include "compop/core/blocksparse.hpp"
#include "compop/measure/observable.hpp"

namespace compop {

// Spatial two-orbital RDMs and their entropies, the input of the mutual information.
// The 16×16 two-orbital RDM needs up-to-4-operator single-orbital correlators on both orbitals
// (⟨n_pα n_pβ · n_qα n_qβ⟩ is a 4-body element — beyond the 2-RDM). The pass therefore anchors
// orbital q on the c2 dot of bond q−1 (exact 4×4 transition matrices) and keeps, for every
// already-passed orbital p, its 16 renormalized transition operators E_xy(p) in the current
// L basis — grown bond by bond through the same Cs isometries the state transport uses
// (O_Y = Σ_ab m(a,b)·C_aᵀ·[P^|m|]·C_b, exactly the engine's own renormalization rule, so the
// aux operators are what stored families would have been). Fermionic cross-factor parities are
// tracked exactly as in rdm_eval. Must be driven in forward bond order.
// Measures bond.psi. Not distributed under MPI: every rank evaluates every pair from the replicated
// state and isometries, and finish() has no collective.
class PairEntropy final : public Observable {
public:
    // K: the orbital count.
    explicit PairEntropy(int K);
    Needs needs() const override {
        Needs n;
        n.isometry = true;
        n.output_bytes = s2_.size() * sizeof(double);
        return n;
    }
    // Evaluate every pair (p, b+1) at bond b (p < b via the aux transitions, p = b on the c1
    // dot), then absorb orbital b into the aux set through the bond's isometry (the identity on
    // the dot at b = 0; none at the last bond).
    void enumerate(const BondContext& bond) override;
    void finish() override {}
    // Pair entropies S2[p·K+q] (symmetric, diagonal 0) — mutual information assembly is the
    // session's job (it owns the S1 values).
    std::vector<double>& result() { return s2_; }

private:
    int K_;
    std::vector<double> s2_;                         // pairwise two-orbital entropies
    std::vector<std::array<BlockSparseOp, 16>> aux_; // aux_[p][x*4+y] = E_xy(p) in the L basis
    std::vector<bool> have_;                         // aux_[p] valid
};

} // namespace compop
