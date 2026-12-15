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

#include <cstdio>
#include <stdexcept>
#include <string>

#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/sweep/driver.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {

std::string run(const FCIDUMP& fd, SymMode sym) {
    RunOptions o;
    o.sym = sym;
    try {
        run_dmrg(fd, fd.nelec, fd.ms2, /*max_bond=*/16, /*n_sweeps=*/1, o);
    }
    catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s h4.fcidump\n", argv[0]);
        return 1;
    }
    FCIDUMP fd = read_fcidump(argv[1]);

    // Restricted integrals, "su2": the spin-adapted sweep runs (its energy is gated elsewhere).
    const std::string msg = run(fd, SymMode::SU2);
    std::printf("  su2 on restricted H4: %s\n", msg.empty() ? "(ran through)" : msg.c_str());
    CHECK(msg.empty());
    // The noise schedule is spin-adapted: a noisy run ends noise-free on the noiseless energy.
    {
        RunOptions g;
        g.sym = SymMode::SU2;
        g.n_threads = 1;
        const double e_plain = run_dmrg(fd, fd.nelec, fd.ms2, 16, 8, g).energy;
        g.noise = {1e-3, 1e-3, 1e-4, 1e-4};
        const double e_noise = run_dmrg(fd, fd.nelec, fd.ms2, 16, 8, g).energy;
        std::printf("  su2 with noise: %.10f (without %.10f)\n", e_noise, e_plain);
        CHECK_CLOSE(e_noise, e_plain, 1e-8);
    }
    // Out-of-core paging is spin-adapted: the paged run equals the in-core one.
    {
        RunOptions g;
        g.sym = SymMode::SU2;
        g.n_threads = 1;
        const double e_ram = run_dmrg(fd, fd.nelec, fd.ms2, 16, 1, g).energy;
        g.ooc = true;
        const double e_ooc = run_dmrg(fd, fd.nelec, fd.ms2, 16, 1, g).energy;
        std::printf("  su2 out of core: %.10f (in core %.10f)\n", e_ooc, e_ram);
        CHECK_CLOSE(e_ooc, e_ram, 1e-9);
    }

    // Unrestricted integrals refuse the mode before anything runs.
    fd.uhf = true;
    const std::string umsg = run(fd, SymMode::SU2);
    CHECK(umsg.find("restricted integrals") != std::string::npos);

    // The mode names round-trip, and anything else is refused by name.
    CHECK(std::string(sym_mode_name(SymMode::U1)) == "u1");
    CHECK(std::string(sym_mode_name(SymMode::SU2)) == "su2");
    CHECK(sym_mode_from_name("su2") == SymMode::SU2);
    CHECK(sym_mode_from_name("u1") == SymMode::U1);
    {
        bool threw = false;
        try {
            (void)sym_mode_from_name("sz");
        }
        catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("expected \"u1\" or \"su2\"") != std::string::npos;
        }
        CHECK(threw);
    }
    // Setting the unrestricted mode by hand is refused: the integrals decide it.
    {
        RunOptions o;
        o.sym = SymMode::UHF_U1;
        bool threw = false;
        try {
            run_dmrg(fd, fd.nelec, fd.ms2, 16, 1, o);
        }
        catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("the integrals decide that") != std::string::npos;
        }
        CHECK(threw);
    }

    return dmrg_test::summary();
}
