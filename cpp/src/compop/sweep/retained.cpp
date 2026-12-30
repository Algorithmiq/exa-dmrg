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

#include "compop/sweep/retained.hpp"

namespace compop {

namespace {
// The order as a key: the identity is the empty order.
std::vector<int> order_key(const std::vector<int>& o) {
    for (std::size_t k = 0; k < o.size(); ++k)
        if (o[k] != static_cast<int>(k))
            return o;
    return {};
}
} // namespace

bool RetainedKey::operator==(const RetainedKey& o) const {
    const auto labels = [](SymMode s) { return s == SymMode::SU2 ? SymMode::SU2 : SymMode::U1; };
    return norb == o.norb && n_elec == o.n_elec && two_sz == o.two_sz && labels(sym) == labels(o.sym) && uhf == o.uhf
           && order_key(order) == order_key(o.order);
}

void RetainedState::drop() {
    ooc.reset(); // finishes the queued I/O
    *this = RetainedState();
}

bool session_is_su2(const RetainedState& st) {
    return st.sym == SymMode::SU2;
}

} // namespace compop
