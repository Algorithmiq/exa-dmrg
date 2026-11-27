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

#include "compop/measure/abelian_view.hpp"

#include "compop/core/symmetry.hpp"
#include "compop/state/uncouple_su2.hpp"

namespace compop {

AbelianBond abelian_view(const StateBlock& psi,
                         const CoupledBasis& cbL,
                         const CoupledBasis& cbR,
                         const RenormBlock& Lb,
                         const RenormBlock& Rb,
                         SZ target) {
    AbelianBond v;
    v.L = uncouple_block(Lb);
    v.R = uncouple_block(Rb);
    for (const DotBlockVec& r : psi.roots)
        v.psi.roots.push_back(uncouple_psi(r, cbL, cbR, Lb.secs, Rb.secs, v.L, v.R, target));
    v.psi.weights = psi.weights;
    return v;
}

void visit_abelian(const RunContext& run, const BondVisitor& visit, const AbelianBond& bond, int b, const BlockC* cs) {
    visit.bond(
        BondContext{run, symmetry_rules(SymMode::U1), bond.psi.root(0), bond.L, bond.R, b, cs, nullptr, &bond.psi, 0});
}

void finish_abelian(const std::vector<Observable*>& obs) {
    for (Observable* o : obs)
        o->finish();
}

} // namespace compop
