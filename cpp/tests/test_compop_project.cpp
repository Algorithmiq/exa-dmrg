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

// Bond-dimension projection (Session::project): the session resumes sweeping from the retained MPS
// with a new max_bond, without a warm-up; the first sweep re-decimates (the projection) and the
// later ones re-optimize. On H4/STO-3G, M=64 is lossless (FCI) and M=4 truncates: projecting down
// stays variational (above FCI) with a positive discarded weight and lands near a direct M=4 run,
// projecting back up recovers FCI (two-site sweeps grow the bond dimension again), measurements
// work on the projected state (the resume starts at the chain end where the previous run finished,
// and the odd and even sweep counts take both directions), and project without a retained MPS
// throws. In-memory and out-of-core retention. H4's edge bonds span the full Hilbert space, so its
// per-sweep minimum energy is FCI at any max_bond: the energy-resolving part runs on N2, where
// projecting 64 to 8 raises the energy and lands near a direct M=8 run.

#include <cmath>
#include <exception>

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

RunOptions retention(bool ooc) {
    RunOptions so;
    so.ooc = ooc;
    return so;
}

} // namespace

TEST_CASE("projecting H4 down truncates variationally and projecting back up recovers FCI") {
    // the in-memory and the out-of-core retention
    const bool ooc = GENERATE(false, true);
    CAPTURE(ooc);
    const FCIDUMP fd = h4();
    const double e_fci = run_dmrg(fd, fd.nelec, 0, 64, 3, RunOptions{}).energy; // lossless
    // the direct truncated run for the down-projection to land near
    Session ref(fd, fd.nelec, 0, RunOptions{});
    const double e_m4 = ref.compute(4, 4);
    ref.cleanup();

    Session sess(fd, fd.nelec, 0, retention(ooc));
    CHECK_THROWS_AS(sess.project(4, 2), std::exception); // no retained MPS yet

    // 3 sweeps end forward, so the projection resumes backward
    const double e0 = sess.compute(64, 3);
    CHECK_THAT(e0, WithinAbs(e_fci, 1e-9));

    // down, 64 to 4: above FCI, a positive discarded weight, near the direct M=4 run
    const double e_dn = sess.project(4, 3);
    CAPTURE(e_dn, e_m4, e_fci);
    CHECK_FALSE(e_dn < e_fci - 1e-9);
    CHECK(sess.discarded_weight() > 1e-12);
    CHECK_THAT(e_dn, WithinAbs(e_m4, 5e-3));
    // the measurement follows the keep and transport bookkeeping of the resumed run's final sweep
    const double s2_dn = sess.measure_s2();
    CAPTURE(s2_dn);
    CHECK(std::fabs(s2_dn) < 0.2); // a truncated singlet: small, not exact

    // up, 4 to 64, an even sweep count so that the two projections take both resume directions.
    // Two-site sweeps grow the bond dimension fourfold a sweep, and H4 needs 16, so the first sweep
    // reaches it.
    const double e_up = sess.project(64, 4);
    CAPTURE(e_up);
    CHECK_THAT(e_up, WithinAbs(e_fci, 1e-8));
    const double s2_up = sess.measure_s2();
    CAPTURE(s2_up);
    CHECK(std::fabs(s2_up) < 1e-7);
    CHECK(sess.has_mps());
    sess.cleanup();
}

TEST_CASE("projecting N2 down raises the energy near a direct run") {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("n2_sto3g.fcidump"));
    Session dir8(fd, fd.nelec, 0, RunOptions{});
    const double e8_direct = dir8.compute(8, 4);
    dir8.cleanup();
    Session sess(fd, fd.nelec, 0, RunOptions{});
    const double e64 = sess.compute(64, 4);
    const double e8 = sess.project(8, 4);
    CAPTURE(e8, e8_direct, e64, sess.discarded_weight());
    CHECK(e8 > e64 + 1e-6);
    // the projection starts from the converged M=64 basis and the direct run from the warm-up: it
    // may come out lower at equal sweeps, never notably higher
    CHECK(e8 <= e8_direct + 1e-3);
    CHECK(sess.discarded_weight() > 1e-10);
}
