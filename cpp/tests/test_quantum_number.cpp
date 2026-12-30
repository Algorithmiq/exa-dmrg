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

#include <unordered_map>

#include <catch2/catch_test_macros.hpp>

#include "compop/core/quantum_number.hpp"

using compop::SZ;

namespace {
const SZ up(1, 1);    // one spin-up electron
const SZ down(1, -1); // one spin-down electron
} // namespace

TEST_CASE("quantum numbers fuse additively") {
    CHECK((up + down) == SZ(2, 0));
    CHECK((up - down) == SZ(0, 2));
    CHECK(-up == SZ(-1, -1));
    CHECK((up + down) - down == up);
}

TEST_CASE("the fermion parity is the parity of the particle number") {
    CHECK(up.is_odd());
    CHECK(down.is_odd());
    CHECK_FALSE((up + down).is_odd());
    CHECK_FALSE(SZ(0, 0).is_odd());
}

TEST_CASE("quantum numbers are totally ordered") {
    CHECK(SZ(0, 0) < SZ(1, 0));
    CHECK(SZ(1, -1) < SZ(1, 1));
    CHECK_FALSE(SZ(1, 1) < SZ(1, 1));
}

TEST_CASE("only two odd operators flip the sign of an exchange") {
    CHECK(compop::exchange_sign(true, true) == -1);
    CHECK(compop::exchange_sign(true, false) == 1);
    CHECK(compop::exchange_sign(false, false) == 1);
}

TEST_CASE("a quantum number is a key of an unordered_map") {
    std::unordered_map<SZ, int> m;
    m[up] = 5;
    m[down] = 7;
    CHECK(m[SZ(1, 1)] == 5);
    CHECK(m[SZ(1, -1)] == 7);
    CHECK(m.size() == 2);
}
