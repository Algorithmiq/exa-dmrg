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

// The energy-convergence criterion (RunOptions::e_conv): H4/STO-3G at a lossless bond dimension
// converges to machine precision within a few sweeps, so a run with e_conv set stops early
// (RunResult::sweeps < n_sweeps, RunResult::converged) at the reference energy; an unreachable
// criterion exhausts n_sweeps unconverged (the warning path). The early stop meets the session's
// keep hook (the retained state sits at the bond where the last sweep ended), which the session's
// measurement after the run checks. Each direction is compared with its own predecessor and both
// must have settled, so a run of fewer than four sweeps cannot converge, and e_conv_min_sweeps holds
// the criterion off for a number of sweeps on top of that.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "compop/api/session.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/sweep/driver.hpp"
#include "test_support.hpp"

using namespace compop;
using Catch::Matchers::WithinAbs;

namespace {

FCIDUMP h4() {
    return read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
}

// the energy of a fixed sweep count, criterion off
double reference_energy(const FCIDUMP& fd) {
    return run_dmrg(fd, fd.nelec, 0, 64, 6, RunOptions{}).energy;
}

} // namespace

TEST_CASE("without a criterion the run does all its sweeps unconverged") {
    const FCIDUMP fd = h4();
    const RunResult r = run_dmrg(fd, fd.nelec, 0, 64, 6, RunOptions{});
    CHECK_FALSE(r.converged);
    CHECK(r.sweeps == 6);
}

TEST_CASE("a reachable criterion stops early at the reference energy") {
    const FCIDUMP fd = h4();
    const double e_ref = reference_energy(fd);
    RunOptions o;
    o.e_conv = 1e-9; // lossless H4 reaches |dE| < 1e-9 long before 20 sweeps
    const RunResult r = run_dmrg(fd, fd.nelec, 0, 64, 20, o);
    CAPTURE(r.sweeps);
    CHECK(r.converged);
    CHECK(r.sweeps < 20);
    CHECK(r.sweeps >= 4); // both directions, each against its own predecessor
    CHECK_THAT(r.energy, WithinAbs(e_ref, 1e-8));
}

TEST_CASE("fewer than four sweeps cannot converge") {
    // one sweep has no pair, two are the two directions, three give one direction a predecessor
    // and half a verdict is no verdict
    const int n_sweeps = GENERATE(1, 2, 3);
    CAPTURE(n_sweeps);
    const FCIDUMP fd = h4();
    RunOptions o;
    o.e_conv = 1e-9;
    const RunResult r = run_dmrg(fd, fd.nelec, 0, 64, n_sweeps, o);
    CHECK_FALSE(r.converged);
    CHECK(r.sweeps == n_sweeps);
}

TEST_CASE("an unreachable criterion exhausts the sweeps") {
    // N2/STO-3G at M=8 is truncated and moves by far more than 1e-16 a sweep; H4 can't show this,
    // its edge bonds span the full Hilbert space and its dE is identically zero
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("n2_sto3g.fcidump"));
    RunOptions o;
    o.e_conv = 1e-16;
    const RunResult r = run_dmrg(fd, fd.nelec, 0, 8, 2, o);
    CHECK_FALSE(r.converged);
    CHECK(r.sweeps == 2);
}

TEST_CASE("the sweep floor holds the criterion off") {
    // dE is zero from the second sweep on, so the stop lands on the floor
    const FCIDUMP fd = h4();
    const double e_ref = reference_energy(fd);
    RunOptions o;
    o.e_conv = 1e-9;
    o.e_conv_min_sweeps = 8;
    const RunResult r = run_dmrg(fd, fd.nelec, 0, 64, 20, o);
    CHECK(r.converged);
    CHECK(r.sweeps == 8);
    CHECK_THAT(r.energy, WithinAbs(e_ref, 1e-8));
}

TEST_CASE("a floor above the sweep count suppresses the early stop") {
    const FCIDUMP fd = h4();
    RunOptions o;
    o.e_conv = 1e-9;
    o.e_conv_min_sweeps = 12;
    const RunResult r = run_dmrg(fd, fd.nelec, 0, 64, 6, o);
    CHECK_FALSE(r.converged);
    CHECK(r.sweeps == 6);
}

TEST_CASE("the session stops early and honours the sweep floor") {
    const FCIDUMP fd = h4();
    const double e_ref = reference_energy(fd);
    Session sess(fd, fd.nelec, 0, RunOptions{});

    // the retained MPS is at the end of the last sweep, either chain end: measure_s2 takes the
    // matching transport direction
    const double es = sess.compute(64, 20, /*warmup_bond=*/0, /*e_conv=*/1e-9);
    CAPTURE(sess.sweeps_done());
    CHECK(sess.converged());
    CHECK(sess.sweeps_done() < 20);
    CHECK_THAT(es, WithinAbs(e_ref, 1e-8));
    CHECK_THAT(sess.measure_s2(), WithinAbs(0.0, 1e-7));

    // the floor reaches the driver through compute() and project() alike
    const double es_floor = sess.compute(64,
                                         20,
                                         /*warmup_bond=*/0,
                                         /*e_conv=*/1e-9,
                                         {},
                                         /*e_conv_min_sweeps=*/8);
    CHECK(sess.converged());
    CHECK(sess.sweeps_done() == 8);
    CHECK_THAT(es_floor, WithinAbs(e_ref, 1e-8));

    sess.project(64, 20, /*e_conv=*/1e-9, {}, /*e_conv_min_sweeps=*/6);
    CHECK(sess.converged());
    CHECK(sess.sweeps_done() == 6);
}
