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

// Energy-convergence criterion gate (RunOptions::e_conv): H4/STO-3G at lossless bond dimension
// converges to machine precision within a few sweeps, so a run with e_conv set must stop early
// (RunResult::sweeps < n_sweeps, RunResult::converged) at the reference energy; an unreachable
// criterion must exhaust n_sweeps un-converged (the warning path). The early stop interacts with
// the session keep-hook (the retained state sits at whichever bond the actual last sweep ended
// on) — gated via the session's post-run measurement. Each direction is compared against its own
// predecessor and BOTH must have settled, so a run shorter than four sweeps cannot converge, and
// e_conv_min_sweeps holds the criterion off for a given number of sweeps on top of that.
// Usage: test_compop_conv <h4 fcidump> <n2 fcidump>
#include <cmath>
#include <cstdio>

#include "compop/api/session.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/sweep/driver.hpp"

using namespace compop;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <h4 fcidump> <n2 fcidump>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    int failures = 0;

    // Reference: fixed sweep count, criterion off.
    RunOptions o;
    const RunResult r_ref = run_dmrg(fd, fd.nelec, 0, 64, 6, o);
    const double e_ref = r_ref.energy;
    if (r_ref.converged || r_ref.sweeps != 6) {
        std::printf("  criterion-off run reports convergence state\n");
        ++failures;
    }

    // Early stop: lossless H4 reaches |dE| < 1e-9 long before 20 sweeps.
    o.e_conv = 1e-9;
    const RunResult r1 = run_dmrg(fd, fd.nelec, 0, 64, 20, o);
    const double e1 = r1.energy;
    std::printf("e_conv=1e-9: E = %.10f  (ref %.10f)  sweeps = %d/20  converged = %d\n",
                e1,
                e_ref,
                r1.sweeps,
                r1.converged ? 1 : 0);
    if (!r1.converged) {
        std::printf("  did not converge\n");
        ++failures;
    }
    if (!(r1.sweeps < 20)) {
        std::printf("  no early stop\n");
        ++failures;
    }
    if (!(r1.sweeps >= 4)) { // both directions, each against its own predecessor
        std::printf("  stopped before both directions had been compared\n");
        ++failures;
    }
    if (std::fabs(e1 - e_ref) > 1e-8) {
        std::printf("  energy off the reference\n");
        ++failures;
    }

    // Too few sweeps for a same-direction pair: no energy difference exists — must report
    // un-converged (the "not verifiable" warning branch).
    o.e_conv = 1e-9;
    const RunResult r_one = run_dmrg(fd, fd.nelec, 0, 64, 1, o);
    if (r_one.converged || r_one.sweeps != 1) {
        std::printf("  single-sweep run reported convergence\n");
        ++failures;
    }
    // Two sweeps are the two DIRECTIONS, not a pair: still no comparison to make.
    const RunResult r_two = run_dmrg(fd, fd.nelec, 0, 64, 2, o);
    if (r_two.converged || r_two.sweeps != 2) {
        std::printf("  two-sweep run reported convergence\n");
        ++failures;
    }
    // Three sweeps give ONE direction a predecessor; the other still has none, and half a
    // verdict is not a verdict.
    const RunResult r_three = run_dmrg(fd, fd.nelec, 0, 64, 3, o);
    if (r_three.converged || r_three.sweeps != 3) {
        std::printf("  three-sweep run converged on one direction alone\n");
        ++failures;
    }

    // Unreachable criterion on a GENUINELY truncated system (H4 is too small — its edge bonds
    // span the full Hilbert space, so the per-sweep min energy is exact and dE is identically
    // zero): N2/STO-3G at M=8 keeps moving by far more than 1e-16 per sweep — the run must
    // exhaust n_sweeps and report un-converged (prints the warning).
    const FCIDUMP fd2 = read_fcidump(argv[2]);
    RunOptions o2;
    o2.e_conv = 1e-16;
    const RunResult r_far = run_dmrg(fd2, fd2.nelec, 0, 8, 2, o2);
    if (r_far.converged || r_far.sweeps != 2) {
        std::printf("  unreachable criterion did not exhaust n_sweeps\n");
        ++failures;
    }

    // Sweep floor (e_conv_min_sweeps): the criterion must not fire before the run has done that
    // many sweeps, even here where dE is identically zero from the second sweep on. The stop then
    // lands exactly ON the floor — H4 has no dE left to lose.
    RunOptions o3;
    o3.e_conv = 1e-9;
    o3.e_conv_min_sweeps = 8;
    const RunResult r_floor = run_dmrg(fd, fd.nelec, 0, 64, 20, o3);
    const double e_floor = r_floor.energy;
    std::printf("floor=8: E = %.10f  sweeps = %d/20  converged = %d\n",
                e_floor,
                r_floor.sweeps,
                r_floor.converged ? 1 : 0);
    if (!r_floor.converged || r_floor.sweeps != 8) {
        std::printf("  sweep floor not honoured\n");
        ++failures;
    }
    if (std::fabs(e_floor - e_ref) > 1e-8) {
        std::printf("  floored-run energy off the reference\n");
        ++failures;
    }
    // A floor the run cannot reach suppresses the early stop entirely.
    o3.e_conv_min_sweeps = 12;
    const RunResult r_high = run_dmrg(fd, fd.nelec, 0, 64, 6, o3);
    if (r_high.converged || r_high.sweeps != 6) {
        std::printf("  floor above n_sweeps still stopped early\n");
        ++failures;
    }

    // Session: early stop + retained MPS at the ACTUAL last sweep's end (either chain end —
    // measure_s2 exercises the matching transport direction).
    RunOptions so;
    Session sess(fd, fd.nelec, 0, so);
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

    // Session floor: the kwarg reaches the driver through compute() and project() alike.
    const double es_floor = sess.compute(64,
                                         20,
                                         /*warmup_bond=*/0,
                                         /*e_conv=*/1e-9,
                                         {},
                                         /*e_conv_min_sweeps=*/8);
    if (!sess.converged() || sess.sweeps_done() != 8 || std::fabs(es_floor - e_ref) > 1e-8) {
        std::printf("  session sweep floor failed (sweeps %d)\n", sess.sweeps_done());
        ++failures;
    }
    sess.project(64, 20, /*e_conv=*/1e-9, {}, /*e_conv_min_sweeps=*/6);
    if (!sess.converged() || sess.sweeps_done() != 6) {
        std::printf("  project sweep floor failed (sweeps %d)\n", sess.sweeps_done());
        ++failures;
    }

    if (failures == 0) {
        std::printf("test_compop_conv: OK\n");
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
