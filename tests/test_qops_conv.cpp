// Energy-convergence criterion gate (QopsOptions::e_conv): H4/STO-3G at lossless bond dimension
// converges to machine precision within a few sweeps, so a run with e_conv set must stop early
// (qops_last_sweeps() < n_sweeps, qops_last_converged()) at the reference energy; an unreachable
// criterion must exhaust n_sweeps un-converged (the warning path). The early stop interacts with
// the session keep-hook (the retained state sits at whichever bond the actual last sweep ended
// on) — gated via the session's post-run measurement.
// Usage: test_qops_conv <h4 fcidump> <n2 fcidump>
#include <cmath>
#include <cstdio>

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

    // Reference: fixed sweep count, criterion off.
    QopsOptions o;
    const double e_ref = run_dmrg_qops(fd, fd.nelec, 0, 64, 6, o);
    if (qops_last_converged() || qops_last_sweeps() != 6) {
        std::printf("  criterion-off run reports convergence state\n");
        ++failures;
    }

    // Early stop: lossless H4 reaches |dE| < 1e-9 long before 20 sweeps.
    o.e_conv = 1e-9;
    const double e1 = run_dmrg_qops(fd, fd.nelec, 0, 64, 20, o);
    std::printf("e_conv=1e-9: E = %.10f  (ref %.10f)  sweeps = %d/20  converged = %d\n",
                e1,
                e_ref,
                qops_last_sweeps(),
                qops_last_converged() ? 1 : 0);
    if (!qops_last_converged()) {
        std::printf("  did not converge\n");
        ++failures;
    }
    if (!(qops_last_sweeps() < 20)) {
        std::printf("  no early stop\n");
        ++failures;
    }
    if (!(qops_last_sweeps() >= 2)) {
        std::printf("  stopped before a dE existed\n");
        ++failures;
    }
    if (std::fabs(e1 - e_ref) > 1e-8) {
        std::printf("  energy off the reference\n");
        ++failures;
    }

    // Single sweep + criterion: no energy difference exists — must report un-converged (the
    // "not verifiable" warning branch).
    o.e_conv = 1e-9;
    run_dmrg_qops(fd, fd.nelec, 0, 64, 1, o);
    if (qops_last_converged() || qops_last_sweeps() != 1) {
        std::printf("  single-sweep run reported convergence\n");
        ++failures;
    }

    // Unreachable criterion on a GENUINELY truncated system (H4 is too small — its edge bonds
    // span the full Hilbert space, so the per-sweep min energy is exact and dE is identically
    // zero): N2/STO-3G at M=8 keeps moving by far more than 1e-16 per sweep — the run must
    // exhaust n_sweeps and report un-converged (prints the warning).
    const FCIDUMP fd2 = read_fcidump(argv[2]);
    QopsOptions o2;
    o2.e_conv = 1e-16;
    run_dmrg_qops(fd2, fd2.nelec, 0, 8, 2, o2);
    if (qops_last_converged() || qops_last_sweeps() != 2) {
        std::printf("  unreachable criterion did not exhaust n_sweeps\n");
        ++failures;
    }

    // Session: early stop + retained MPS at the ACTUAL last sweep's end (either chain end —
    // measure_s2 exercises the matching transport direction).
    QopsOptions so;
    QopsSession sess(fd, fd.nelec, 0, so);
    const double es = sess.compute(64, 20, /*warmup_bond=*/0, /*e_conv=*/1e-9);
    std::printf("session: E = %.10f  sweeps_done = %d  converged = %d  <S^2> = %.3e\n",
                es,
                sess.sweeps_done(),
                sess.converged() ? 1 : 0,
                sess.measure_s2());
    if (!sess.converged() || !(sess.sweeps_done() < 20)) {
        std::printf("  session early stop failed\n");
        ++failures;
    }
    if (std::fabs(es - e_ref) > 1e-8) {
        std::printf("  session energy off\n");
        ++failures;
    }
    if (!(std::fabs(sess.measure_s2()) < 1e-7)) {
        std::printf("  session <S^2> off (%.3e)\n", sess.measure_s2());
        ++failures;
    }

    if (failures == 0) {
        std::printf("test_qops_conv: OK\n");
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
