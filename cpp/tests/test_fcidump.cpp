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

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "compop/core/fcidump.hpp"
#include "test_support.hpp"

using Catch::Matchers::WithinAbs;

namespace {
// A hand-written FCIDUMP of two orbitals.
const compop::FCIDUMP& tiny() {
    static const compop::FCIDUMP fd = compop::read_fcidump(exa_dmrg_test::data_file("tiny.fcidump"));
    return fd;
}
} // namespace

TEST_CASE("the reader reads the header and the constant") {
    const compop::FCIDUMP& fd = tiny();
    CHECK(fd.norb == 2);
    CHECK(fd.nelec == 2);
    CHECK(fd.ms2 == 0);
    CHECK_FALSE(fd.uhf);
    CHECK(fd.orbsym.size() == 2);
    CHECK_THAT(fd.ecore, WithinAbs(0.7137, 1e-12));
}

TEST_CASE("the one-electron integrals are symmetric, zero where unspecified") {
    const compop::FCIDUMP& fd = tiny();
    CHECK_THAT(fd.h1(0, 0), WithinAbs(-1.2526, 1e-12));
    CHECK_THAT(fd.h1(1, 1), WithinAbs(-0.4756, 1e-12));
    CHECK_THAT(fd.h1(0, 1), WithinAbs(0.0, 1e-12));
    CHECK_THAT(fd.h1(1, 0), WithinAbs(0.0, 1e-12));
}

TEST_CASE("the two-electron integrals fill their symmetry partners") {
    const compop::FCIDUMP& fd = tiny();
    // (pq|rs), chemist notation
    CHECK_THAT(fd.h2(0, 0, 0, 0), WithinAbs(0.6741, 1e-12));
    CHECK_THAT(fd.h2(1, 1, 1, 1), WithinAbs(0.6635, 1e-12));
    // (1 1 2 2) and its (rs|pq) partner
    CHECK_THAT(fd.h2(0, 0, 1, 1), WithinAbs(0.6636, 1e-12));
    CHECK_THAT(fd.h2(1, 1, 0, 0), WithinAbs(0.6636, 1e-12));
    // (2 1 2 1) and four of its eight partners
    CHECK_THAT(fd.h2(1, 0, 1, 0), WithinAbs(0.1813, 1e-12));
    CHECK_THAT(fd.h2(0, 1, 1, 0), WithinAbs(0.1813, 1e-12));
    CHECK_THAT(fd.h2(1, 0, 0, 1), WithinAbs(0.1813, 1e-12));
    CHECK_THAT(fd.h2(0, 1, 0, 1), WithinAbs(0.1813, 1e-12));
    // never specified
    CHECK_THAT(fd.h2(0, 1, 1, 1), WithinAbs(0.0, 1e-12));
}
