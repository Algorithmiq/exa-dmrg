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
