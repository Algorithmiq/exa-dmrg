// The SU(2) mode switch: it is refused for unrestricted integrals, it runs the spin-adapted
// sweep for restricted ones, the paths that are not spin-adapted yet refuse it (never a silent
// U(1) run), and the process-wide mode is restored after every exit, including a throw.

#include <cstdio>
#include <stdexcept>
#include <string>

#include "common/fcidump.hpp"
#include "common/symmetry.hpp"
#include "qops/dmrg_qops.hpp"
#include "test_util.hpp"

using namespace dmrg;

namespace {

std::string run(const FCIDUMP& fd, SymMode sym) {
    QopsOptions o;
    o.sym = sym;
    try {
        run_dmrg_qops(fd, fd.nelec, fd.ms2, /*max_bond=*/16, /*n_sweeps=*/1, o);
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
    CHECK(sym_mode() == SymMode::U1);

    // Restricted integrals, "su2": the spin-adapted sweep runs (its energy is gated elsewhere) and
    // the process-wide mode is back to U(1) afterwards.
    const std::string msg = run(fd, SymMode::SU2);
    std::printf("  su2 on restricted H4: %s\n", msg.empty() ? "(ran through)" : msg.c_str());
    CHECK(msg.empty());
    CHECK(sym_mode() == SymMode::U1);
    // The paths that are not spin-adapted yet refuse the mode instead of running U(1).
    {
        QopsOptions g;
        g.sym = SymMode::SU2;
        g.noise = {1e-4};
        bool threw = false;
        try {
            run_dmrg_qops(fd, fd.nelec, fd.ms2, 16, 1, g);
        }
        catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("not available in SU(2) mode yet") != std::string::npos;
        }
        CHECK(threw);
        CHECK(sym_mode() == SymMode::U1); // restored after the throw
    }
    // Out-of-core paging is spin-adapted: the paged run equals the in-core one.
    {
        QopsOptions g;
        g.sym = SymMode::SU2;
        g.n_threads = 1;
        const double e_ram = run_dmrg_qops(fd, fd.nelec, fd.ms2, 16, 1, g);
        g.ooc = true;
        const double e_ooc = run_dmrg_qops(fd, fd.nelec, fd.ms2, 16, 1, g);
        std::printf("  su2 out of core: %.10f (in core %.10f)\n", e_ooc, e_ram);
        CHECK_CLOSE(e_ooc, e_ram, 1e-9);
        CHECK(sym_mode() == SymMode::U1);
    }

    // Unrestricted integrals refuse the mode before anything runs.
    fd.uhf = true;
    const std::string umsg = run(fd, SymMode::SU2);
    CHECK(umsg.find("restricted integrals") != std::string::npos);
    CHECK(sym_mode() == SymMode::U1);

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
        QopsOptions o;
        o.sym = SymMode::UHF_U1;
        bool threw = false;
        try {
            run_dmrg_qops(fd, fd.nelec, fd.ms2, 16, 1, o);
        }
        catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("the integrals decide that") != std::string::npos;
        }
        CHECK(threw);
    }

    // The scope holder itself.
    {
        SymModeScope s(SymMode::SU2);
        CHECK(sym_mode() == SymMode::SU2);
    }
    CHECK(sym_mode() == SymMode::U1);
    return dmrg_test::summary();
}
