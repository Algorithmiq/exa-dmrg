// Bond-dimension projection gate (QopsSession::project): the session resumes sweeping from the
// retained MPS with a NEW max_bond — no warm-up, first sweep re-decimates (the projection),
// later sweeps re-optimize. H4/STO-3G: M=64 is lossless (FCI), M=4 genuinely truncates.
// Gates: (a) down-projection stays variational (above FCI) with a positive discarded weight and
// lands near a direct M=4 run; (b) projecting back UP recovers FCI (two-site sweeps re-grow the
// bond dimension); (c) measurements work on the projected state (the resume starts on whichever
// chain end the previous run finished — both directions are exercised via odd/even sweep
// counts); (d) project without a retained MPS throws. In-RAM and OOC retention paths.
// The energy-resolving part runs on N2 (H4's edge bonds span the full Hilbert space, so its
// per-sweep min energy is FCI at ANY max_bond): projecting 64 → 8 must raise the energy and
// land near a direct M=8 run.
// Usage: test_qops_project <h4 fcidump> <n2 fcidump>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "common/fcidump.hpp"
#include "qops/dmrg_qops.hpp"
#include "qops/session.hpp"

using namespace dmrg;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <h4 fcidump> <n2 fcidump>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    int failures = 0;

    QopsOptions o;
    const double e_fci = run_dmrg_qops(fd, fd.nelec, 0, 64, 3, o); // lossless reference
    // Direct truncated reference for the down-projection to land near.
    QopsSession ref(fd, fd.nelec, 0, QopsOptions{});
    const double e_m4 = ref.compute(4, 4);
    ref.cleanup();

    for (const bool ooc : {false, true}) {
        QopsOptions so;
        so.ooc = ooc;
        QopsSession sess(fd, fd.nelec, 0, so);

        // project before compute must throw.
        bool threw = false;
        try {
            sess.project(4, 2);
        }
        catch (const std::exception&) {
            threw = true;
        }
        if (!threw) {
            std::printf("  project without MPS did not throw\n");
            ++failures;
        }

        // Lossless run (3 sweeps → ends FORWARD → the projection resumes BACKWARD).
        const double e0 = sess.compute(64, 3);
        if (std::fabs(e0 - e_fci) > 1e-9) {
            std::printf("  compute off FCI\n");
            ++failures;
        }

        // DOWN: 64 → 4. Variational (above FCI), positive dw, near the direct M=4 run.
        const double e_dn = sess.project(4, 3);
        std::printf("project down (ooc=%d): E = %.10f  (direct M=4 %.10f, FCI %.10f)  "
                    "dw = %.3e\n",
                    ooc ? 1 : 0,
                    e_dn,
                    e_m4,
                    e_fci,
                    sess.discarded_weight());
        if (e_dn < e_fci - 1e-9) {
            std::printf("  below FCI after projection\n");
            ++failures;
        }
        if (!(sess.discarded_weight() > 1e-12)) {
            std::printf("  projection reported no discarded weight\n");
            ++failures;
        }
        if (std::fabs(e_dn - e_m4) > 5e-3) {
            std::printf("  down-projection far from the direct M=4 energy\n");
            ++failures;
        }
        // Measurement on the projected state (exercises the keep/transport bookkeeping of the
        // resumed run's actual final sweep).
        const double s2_dn = sess.measure_s2();
        if (!(std::fabs(s2_dn) < 0.2)) { // truncated singlet: small but not exact
            std::printf("  projected-state <S^2> unreasonable (%.3e)\n", s2_dn);
            ++failures;
        }

        // UP: 4 → 64 (an even sweep count so BOTH resume directions are exercised across the
        // two projections). Two-site sweeps re-grow the bond dimension (×4 per sweep) — H4
        // needs 16, so the first sweep already reaches it; must recover FCI.
        const double e_up = sess.project(64, 4);
        std::printf("project up   (ooc=%d): E = %.10f  (FCI %.10f)  dw = %.3e\n",
                    ooc ? 1 : 0,
                    e_up,
                    e_fci,
                    sess.discarded_weight());
        if (std::fabs(e_up - e_fci) > 1e-8) {
            std::printf("  up-projection did not recover FCI\n");
            ++failures;
        }
        const double s2_up = sess.measure_s2();
        if (!(std::fabs(s2_up) < 1e-7)) {
            std::printf("  recovered-state <S^2> != 0 (%.3e)\n", s2_up);
            ++failures;
        }
        if (!sess.has_mps()) {
            std::printf("  no retained MPS after project\n");
            ++failures;
        }
        sess.cleanup();
    }

    // ---- N2: the projection must actually MOVE the energy (H4 cannot show this) ------------
    {
        const FCIDUMP fd2 = read_fcidump(argv[2]);
        QopsSession dir8(fd2, fd2.nelec, 0, QopsOptions{});
        const double e8_direct = dir8.compute(8, 4);
        dir8.cleanup();
        QopsSession sess(fd2, fd2.nelec, 0, QopsOptions{});
        const double e64 = sess.compute(64, 4);
        const double e8 = sess.project(8, 4);
        std::printf("N2 64->8: E = %.10f  (direct M=8 %.10f, M=64 %.10f)  dw = %.3e\n",
                    e8,
                    e8_direct,
                    e64,
                    sess.discarded_weight());
        if (!(e8 > e64 + 1e-6)) {
            std::printf("  down-projection did not raise the energy\n");
            ++failures;
        }
        // The projected state starts from the converged M=64 basis, the direct run from the
        // warm-up — projection may be BETTER at equal sweeps, but must never be notably worse.
        if (!(e8 <= e8_direct + 1e-3)) {
            std::printf("  projected M=8 worse than the direct M=8 run\n");
            ++failures;
        }
        if (!(sess.discarded_weight() > 1e-10)) {
            std::printf("  N2 projection reported no discarded weight\n");
            ++failures;
        }
    }

    if (failures == 0) {
        std::printf("test_qops_project: OK\n");
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
