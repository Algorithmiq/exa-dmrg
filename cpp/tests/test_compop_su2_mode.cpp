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

// The SU(2) mode of a run: it is refused for unrestricted integrals, it runs the spin-adapted
// sweep for restricted ones, and the paths that are not spin-adapted refuse it (never a silent
// U(1) run).

#include <stdexcept>
#include <string>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/sweep/driver.hpp"
#include "test_support.hpp"

using namespace compop;
using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;

namespace {

FCIDUMP h4() {
    return read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
}

// The message of the runtime error a run of one sweep at M = 16 raises, empty when it runs through.
std::string error_of(const FCIDUMP& fd, const RunOptions& o) {
    try {
        run_dmrg(fd, fd.nelec, fd.ms2, /*max_bond=*/16, /*n_sweeps=*/1, o);
    }
    catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

} // namespace

TEST_CASE("SU(2) mode runs the spin-adapted sweep on restricted integrals") {
    // its energy is gated elsewhere
    RunOptions o;
    o.sym = SymMode::SU2;
    CHECK(error_of(h4(), o).empty());
}

TEST_CASE("the paths that are not spin-adapted refuse SU(2) mode") {
    RunOptions o;
    o.sym = SymMode::SU2;
    o.noise = {1e-4};
    CHECK_THAT(error_of(h4(), o), ContainsSubstring("not available in SU(2) mode yet"));
}

TEST_CASE("an out-of-core SU(2) run equals the in-core one") {
    const FCIDUMP fd = h4();
    RunOptions o;
    o.sym = SymMode::SU2;
    o.n_threads = 1;
    const double e_ram = run_dmrg(fd, fd.nelec, fd.ms2, 16, 1, o).energy;
    o.ooc = true;
    const double e_ooc = run_dmrg(fd, fd.nelec, fd.ms2, 16, 1, o).energy;
    CHECK_THAT(e_ooc, WithinAbs(e_ram, 1e-9));
}

TEST_CASE("unrestricted integrals refuse SU(2) mode") {
    // before anything runs
    FCIDUMP fd = h4();
    fd.uhf = true;
    RunOptions o;
    o.sym = SymMode::SU2;
    CHECK_THAT(error_of(fd, o), ContainsSubstring("restricted integrals"));
}

TEST_CASE("the mode names round-trip and any other name is refused") {
    CHECK(std::string(sym_mode_name(SymMode::U1)) == "u1");
    CHECK(std::string(sym_mode_name(SymMode::SU2)) == "su2");
    CHECK(sym_mode_from_name("su2") == SymMode::SU2);
    CHECK(sym_mode_from_name("u1") == SymMode::U1);
    std::string msg;
    try {
        (void)sym_mode_from_name("sz");
    }
    catch (const std::runtime_error& e) {
        msg = e.what();
    }
    CHECK_THAT(msg, ContainsSubstring("expected \"u1\" or \"su2\""));
}

TEST_CASE("the unrestricted mode cannot be set by hand") {
    // the integrals decide it
    FCIDUMP fd = h4();
    fd.uhf = true;
    RunOptions o;
    o.sym = SymMode::UHF_U1;
    CHECK_THAT(error_of(fd, o), ContainsSubstring("the integrals decide that"));
}
