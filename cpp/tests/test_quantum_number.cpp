#include <unordered_map>

#include "compop/core/quantum_number.hpp"
#include "test_util.hpp"

using compop::SZ;

int main() {
    const SZ up(1, 1);    // one spin-up electron
    const SZ down(1, -1); // one spin-down electron

    // Fusion (additive).
    CHECK((up + down) == SZ(2, 0));
    CHECK((up - down) == SZ(0, 2));
    CHECK(-up == SZ(-1, -1));
    CHECK((up + down) - down == up);

    // Parity.
    CHECK(up.is_odd());
    CHECK(down.is_odd());
    CHECK(!(up + down).is_odd());
    CHECK(!SZ(0, 0).is_odd());

    // Total order.
    CHECK(SZ(0, 0) < SZ(1, 0));
    CHECK(SZ(1, -1) < SZ(1, 1));
    CHECK(!(SZ(1, 1) < SZ(1, 1)));

    // Exchange sign: only odd-odd flips.
    CHECK(compop::exchange_sign(true, true) == -1);
    CHECK(compop::exchange_sign(true, false) == 1);
    CHECK(compop::exchange_sign(false, false) == 1);

    // Usable as an unordered_map key.
    std::unordered_map<SZ, int> m;
    m[up] = 5;
    m[down] = 7;
    CHECK(m[SZ(1, 1)] == 5);
    CHECK(m[SZ(1, -1)] == 7);
    CHECK(static_cast<int>(m.size()) == 2);

    return dmrg_test::summary();
}
