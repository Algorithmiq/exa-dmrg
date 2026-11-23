// The Abelian view of a spin-adapted bond, through which the U(1) observables measure an SU(2)
// state: both blocks uncoupled to (N, 2M) labels and the M = S component of the bond's state
// (state/uncouple_su2.hpp). The view is the only place the measurements switch the symmetry mode.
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

// The view of a bond with blocks Lb/Rb and the roots psi over the coupled bases cbL/cbR, in the
// SU(2) mode.
AbelianBond abelian_view(const StateBlock& psi,
                         const CoupledBasis& cbL,
                         const CoupledBasis& cbR,
                         const RenormBlock& Lb,
                         const RenormBlock& Rb,
                         SZ target);

// Hands bond b's view to the visitor of `run` in the U(1) mode; cs: the bond's isometry, uncoupled
// (null: none).
void visit_abelian(const RunContext& run,
                   const BondVisitor& visit,
                   const AbelianBond& bond,
                   int b,
                   const BlockC* cs = nullptr);

// Completes observables that measured Abelian views, in order, in the U(1) mode. Collective.
void finish_abelian(const std::vector<Observable*>& obs);

} // namespace compop
