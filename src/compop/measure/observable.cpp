#include "compop/measure/observable.hpp"

#include <stdexcept>
#include <string>

#include "compop/core/state_block.hpp"

namespace compop {

int BondContext::nroots() const {
    return roots ? roots->nroots() : 1;
}

BondContext BondContext::root_view(int i) const {
    if (i < 0 || i >= nroots())
        throw std::out_of_range("BondContext: no root " + std::to_string(i) + " at bond " + std::to_string(b));
    return BondContext{run, labels, roots ? roots->root(i) : psi, L, R, b, cs, sys_stash, roots, i};
}

Needs BondVisitor::needs() const {
    Needs n;
    for (const Observable* o : obs_) {
        const Needs m = o->needs();
        n.env_pairs = n.env_pairs || m.env_pairs;
        n.isometry = n.isometry || m.isometry;
        n.output_bytes += m.output_bytes;
    }
    return n;
}

void BondVisitor::bond(const BondContext& c) const {
    for (Observable* o : obs_)
        o->enumerate(c);
}

} // namespace compop
