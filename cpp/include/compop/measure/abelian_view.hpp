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

// The Abelian view of a spin-adapted bond, through which the U(1) observables measure an SU(2)
// state: both blocks uncoupled to (N, 2M) labels and the M = S component of the bond's state
// (state/uncouple_su2.hpp). The view hands the observables the U(1) labels (BondContext::labels).
#pragma once

#include <vector>

#include "compop/core/blockvec.hpp"
#include "compop/core/coupled.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/core/state_block.hpp"
#include "compop/measure/observable.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {

// A spin-adapted bond in U(1) form: both blocks uncoupled to (N, 2M) sectors, with cre/des and A/B
// only, and the M = S component of every root over them. Owns its data.
struct AbelianBond {
    RenormBlock L, R;
    StateBlock psi; // every root, uncoupled
};

// The view of a bond with blocks Lb/Rb (SU(2) labels) and the roots psi over the coupled bases
// cbL/cbR.
AbelianBond abelian_view(const StateBlock& psi,
                         const CoupledBasis& cbL,
                         const CoupledBasis& cbR,
                         const RenormBlock& Lb,
                         const RenormBlock& Rb,
                         SZ target);

// Hands bond b's view to the visitor of `run` with the U(1) labels; cs: the bond's isometry,
// uncoupled (null: none).
void visit_abelian(const RunContext& run,
                   const BondVisitor& visit,
                   const AbelianBond& bond,
                   int b,
                   const BlockC* cs = nullptr);

// Completes observables that measured Abelian views, in order. Collective.
void finish_abelian(const std::vector<Observable*>& obs);

} // namespace compop
