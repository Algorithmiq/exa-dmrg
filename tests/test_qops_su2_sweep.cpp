// Phase-2 exit gate: a full SU(2) two-site sweep reproduces the exact energies. H4/STO-3G: the
// lossless sweep equals FCI for the singlet and matches the U(1) engine's lossless run for the
// singlet and the triplet; truncated sweeps are variational and improve with the multiplet count.
// Li CAS(5,3): the lossless SU(2) sweep equals the U(1) engine's lossless sweep on the same
// integrals for the doublet ground state.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "common/cuda_runtime.hpp" // cuda_available
#include "common/fcidump.hpp"
#include "common/symmetry.hpp"
#include "qops/config.hpp"
#include "qops/dmrg_qops.hpp"
#include "qops/sweep_su2.hpp"
#include "test_util.hpp"

using namespace dmrg;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s h4.fcidump E_fci [li.fcidump]\n", argv[0]);
        return 1;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0); // keep the partial log if a run aborts
    const FCIDUMP h4 = read_fcidump(argv[1]);
    const double efci = std::atof(argv[2]);

    // H4 singlet, lossless (16 multiplets ≥ every block)
    const SU2SweepResult s0 = run_dmrg_su2(h4, 4, 0, 64, 2);
    std::printf("  H4 S=0 lossless SU(2): %.10f  (FCI %.10f, dw %.1e)\n", s0.energy, efci, s0.discarded);
    CHECK_CLOSE(s0.energy, efci, 1e-9);
    CHECK(s0.discarded < 1e-12);

    // H4 triplet: SU(2) 2S=2 vs the U(1) engine with 2Sz=2, both lossless
    QopsOptions o;
    o.n_threads = 1;
    const double u1_t = run_dmrg_qops(h4, 4, 2, 64, 2, o);
    const SU2SweepResult s1 = run_dmrg_su2(h4, 4, 2, 64, 2);
    std::printf("  H4 S=1 lossless: SU(2) %.10f  U(1) %.10f\n", s1.energy, u1_t);
    CHECK_CLOSE(s1.energy, u1_t, 1e-9);

    // The production path (Davidson, truncated warm-up, F3 prediction) through run_dmrg_qops in
    // SU(2) mode equals the dense reference sweep at lossless M; the transported guesses are exact.
    {
        QopsOptions su2 = o;
        su2.sym = SymMode::SU2;
        const double e = run_dmrg_qops(h4, 4, 0, 64, 2, su2);
        std::printf("  H4 S=0 production SU(2) sweep: %.10f\n", e);
        CHECK_CLOSE(e, efci, 1e-9);
        SU2SweepOptions po;
        po.max_bond = 64;
        po.n_sweeps = 2;
        po.check_prediction = true;
        const SU2SweepResult pr = run_dmrg_su2(h4, 4, 0, po);
        std::printf("  H4 S=0 lossless: prediction error %.2e\n", pr.prediction_error);
        CHECK_CLOSE(pr.energy, efci, 1e-9);
        CHECK(pr.prediction_error < 1e-9);
    }
    // P'/Q' stored and recursively renormalized (mode A) — the default forms them on demand from
    // A^k/B^k (mode B); both are the same operators, so the sweeps agree.
    {
        QopsConfig c = qops_cfg();
        c.pq_stored = 1;
        qops_cfg_set(c);
        const double ea = run_dmrg_qops(h4, 4, 0, 64, 2, [&] {
            QopsOptions g = o;
            g.sym = SymMode::SU2;
            return g;
        }());
        c.pq_stored = 0;
        qops_cfg_set(c);
        std::printf("  H4 S=0 with stored P/Q (mode A): %.10f\n", ea);
        CHECK_CLOSE(ea, efci, 1e-9);
    }
    // The device bond solve (the spin-adapted plan run by the Abelian executor) through the whole
    // production sweep: same energies as the host solve, truncated as well as lossless. Skipped
    // without a device.
    if (cuda_available()) {
        QopsOptions su2 = o;
        su2.sym = SymMode::SU2;
        for (const int M : {8, 64}) {
            const double ecpu = run_dmrg_qops(h4, 4, 0, M, 2, su2);
            QopsOptions gp = su2;
            gp.gpu = true;
            const double egpu = run_dmrg_qops(h4, 4, 0, M, 2, gp);
            std::printf("  H4 S=0 M=%2d: host %.10f  device %.10f\n", M, ecpu, egpu);
            CHECK_CLOSE(egpu, ecpu, 1e-9);
        }
    }
    else
        std::printf("  (no device: the device bond solve is not exercised)\n");
    if (argc > 3) {
        // Li CAS(5,3): five orbitals, so the interior blocks are truncated and reused; the lossless
        // SU(2) sweep equals the U(1) engine's; truncated sweeps are variational and monotone in
        // the multiplet count, and M = 10 (the two-orbital blocks' multiplet count) is lossless.
        const FCIDUMP li = read_fcidump(argv[3]);
        const double u1 = run_dmrg_qops(li, li.nelec, li.ms2, 256, 2, o);
        const SU2SweepResult s = run_dmrg_su2(li, li.nelec, li.ms2, 256, 2);
        std::printf("  Li CAS(5,3) 2S=%d lossless: SU(2) %.10f  U(1) %.10f\n", li.ms2, s.energy, u1);
        CHECK_CLOSE(s.energy, u1, 1e-9);
        SU2SweepOptions po;
        po.max_bond = 256;
        po.n_sweeps = 2;
        po.check_prediction = true;
        const SU2SweepResult pr = run_dmrg_su2(li, li.nelec, li.ms2, po);
        std::printf("  Li lossless production sweep: %.10f  prediction error %.2e\n", pr.energy, pr.prediction_error);
        CHECK_CLOSE(pr.energy, u1, 1e-9);
        CHECK(pr.prediction_error < 1e-9);
        // truncated production sweeps with a truncated warm-up: variational and monotone
        double prev2 = 1e9;
        for (const int M : {2, 4, 10}) {
            QopsOptions su2 = o;
            su2.sym = SymMode::SU2;
            su2.warmup_bond = M;
            const double e = run_dmrg_qops(li, li.nelec, li.ms2, M, 4, su2);
            std::printf("  Li M=%2d production: %.10f (+%.2e)\n", M, e, e - u1);
            CHECK(e >= u1 - 1e-10);
            CHECK(e <= prev2 + 1e-10);
            prev2 = e;
        }
        CHECK_CLOSE(prev2, u1, 1e-8);
        // The sweep minimum can sit on a bond whose cut the truncation leaves exact (a weakly
        // correlated state), so the truncation's effect is read off the WORST bond of the last
        // sweep: above the exact energy at M = 2, exact again at the lossless M = 10.
        double prev = 1e9, prev_worst = 1e9;
        for (const int M : {2, 3, 5, 10}) {
            const SU2SweepResult r = run_dmrg_su2(li, li.nelec, li.ms2, M, 4);
            const double worst_bond = *std::max_element(r.bond_energies.begin(), r.bond_energies.end());
            std::printf("  Li M=%2d multiplets: min %.10f (+%.2e)  worst bond +%.2e  dw %.2e\n",
                        M,
                        r.energy,
                        r.energy - u1,
                        worst_bond - u1,
                        r.discarded);
            CHECK(r.energy >= u1 - 1e-10);
            CHECK(r.energy <= prev + 1e-10);
            CHECK(worst_bond <= prev_worst + 1e-10);
            if (M == 2)
                CHECK(worst_bond > u1 + 1e-6); // the truncation is real and variational
            prev = r.energy;
            prev_worst = worst_bond;
        }
        CHECK_CLOSE(prev, u1, 1e-9);
        CHECK_CLOSE(prev_worst, u1, 1e-9);
    }
    if (argc > 4) {
        // N2/STO-3G, truncated: the SU(2) production sweep at M multiplets against the U(1) engine
        // at a large state count. Variational, monotone in M, and converging to the U(1) energy.
        const FCIDUMP n2 = read_fcidump(argv[4]);
        const double u1 = run_dmrg_qops(n2, n2.nelec, n2.ms2, 200, 4, o);
        std::printf("  N2 U(1) M=200 states: %.10f\n", u1);
        double prev = 1e9;
        for (const int M : {10, 20, 40}) {
            QopsOptions su2 = o;
            su2.sym = SymMode::SU2;
            su2.warmup_bond = M;
            const double e = run_dmrg_qops(n2, n2.nelec, n2.ms2, M, 4, su2);
            std::printf("  N2 SU(2) M=%2d multiplets: %.10f (+%.2e vs U(1)/200)  dw %.1e\n",
                        M,
                        e,
                        e - u1,
                        qops_last_dw());
            CHECK(e >= u1 - 1e-6);
            CHECK(e <= prev + 1e-10);
            prev = e;
        }
        CHECK(prev - u1 < 1e-3);
    }
    CHECK(sym_mode() == SymMode::U1);
    return dmrg_test::summary();
}
