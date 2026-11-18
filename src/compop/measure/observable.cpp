#include "compop/measure/observable.hpp"

namespace compop {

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
