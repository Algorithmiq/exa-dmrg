#include "compop/measure/abelian_view.hpp"

#include "compop/core/symmetry.hpp"
#include "compop/state/uncouple_su2.hpp"

namespace compop {

AbelianBond abelian_view(const DotBlockVec& psi,
                         const CoupledBasis& cbL,
                         const CoupledBasis& cbR,
                         const RenormBlock& Lb,
                         const RenormBlock& Rb,
                         SZ target) {
    AbelianBond v;
    v.L = uncouple_block(Lb);
    v.R = uncouple_block(Rb);
    v.psi = uncouple_psi(psi, cbL, cbR, Lb.secs, Rb.secs, v.L, v.R, target);
    return v;
}

void visit_abelian(const RunContext& run, const BondVisitor& visit, const AbelianBond& bond, int b, const BlockC* cs) {
    const SymModeScope u1(SymMode::U1);
    visit.bond(BondContext{run, bond.psi, bond.L, bond.R, b, cs});
}

void finish_abelian(const std::vector<Observable*>& obs) {
    const SymModeScope u1(SymMode::U1);
    for (Observable* o : obs)
        o->finish();
}

} // namespace compop
