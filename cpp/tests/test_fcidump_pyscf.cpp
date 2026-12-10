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

// A file written by PySCF (H2/STO-3G): leading spaces, scientific notation and redundant
// records of symmetry partners.
TEST_CASE("the reader reads an FCIDUMP written by PySCF") {
    const compop::FCIDUMP fd = compop::read_fcidump(exa_dmrg_test::data_file("h2_sto3g.fcidump"));

    CHECK(fd.norb == 2);
    CHECK(fd.nelec == 2);
    CHECK(fd.ms2 == 0);
    CHECK_THAT(fd.ecore, WithinAbs(0.7151043390810812, 1e-12));

    CHECK_THAT(fd.h1(0, 0), WithinAbs(-1.253309786645977, 1e-12));
    CHECK_THAT(fd.h1(1, 1), WithinAbs(-0.4750688487721779, 1e-12));

    CHECK_THAT(fd.h2(0, 0, 0, 0), WithinAbs(0.6747559268144483, 1e-12));
    CHECK_THAT(fd.h2(1, 1, 1, 1), WithinAbs(0.6976515044904622, 1e-12));
    CHECK_THAT(fd.h2(0, 0, 1, 1), WithinAbs(0.6637114013508135, 1e-12));
    CHECK_THAT(fd.h2(1, 1, 0, 0), WithinAbs(0.6637114013508135, 1e-12));
    // (2 1 2 1) and a partner
    CHECK_THAT(fd.h2(1, 0, 1, 0), WithinAbs(0.181210462015197, 1e-12));
    CHECK_THAT(fd.h2(0, 1, 0, 1), WithinAbs(0.181210462015197, 1e-12));
}
