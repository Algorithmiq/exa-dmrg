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

bool session_is_su2(const RetainedState& st) {
    return st.sym == SymMode::SU2;
}

} // namespace compop
