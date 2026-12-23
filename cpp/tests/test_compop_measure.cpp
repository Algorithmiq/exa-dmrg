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

// Measurement-pass gate (compop/measure.hpp via the session driver): H4/STO-3G at lossless bond
// dimension. The converged state in a sector is an exact Ŝ² eigenstate (Ĥ commutes with Ŝ²; the
// lowest state per sector is non-degenerate here), so the measured value must hit S(S+1) to
// convergence accuracy: the (N=4, 2Sz=0) ground state is the singlet (⟨S²⟩ = 0) and the
// (4, 2Sz=2) lowest state is the triplet (⟨S²⟩ = 2). The single-orbital entropies are gated on
// their invariants (one value per orbital, 0 ≤ S₁ ≤ ln 4, a correlated state has nonzero total).
// The discarded weight is gated at both ends: lossless → 0, truncated (M=4) → positive. Both the
// in-RAM and the OOC (pager) retention paths are exercised, plus cleanup/recompute semantics.
// N2/STO-3G gates the measurement sweep of truncated states: it discards
// nothing, and a spin-adapted state with S > 0 measures ⟨S²⟩ = S(S+1).
#include <algorithm>
#include <cmath>
#include <exception>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>

#include "compop/api/session.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/measure/observable.hpp"
#include "compop/measure/spin_entropy.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/retained.hpp"
#include "test_support.hpp"

using namespace compop;

namespace {

// The measurement sweep of a truncated state, run as Session::measurement_sweep runs it.
struct FrozenPass {
    // ⟨S²⟩
    double s2 = 0.0;
    // The largest discarded weight of its halves.
    double dw = 0.0;
    // The most states (multiplets in SU(2)) an isometry of the chain keeps.
    int kept = 0;
};

FrozenPass frozen_pass(const FCIDUMP& fd, int n_elec, int two_s, SymMode sym, int M, int n_sweeps) {
    RunOptions o;
    o.sym = sym;
    o.warmup_bond = M;
    RetainedState st;
    run_dmrg(fd, n_elec, two_s, M, n_sweeps, o, &st);
    SpinEntropy meas(fd.norb);
    BondVisitor visit;
    visit.add(meas);
    o.e_conv = 0.0;
    const RunResult r = run_dmrg(fd, n_elec, two_s, M, st.psi_fwd ? 2 : 1, o, &st, &visit);
    meas.finish();
    FrozenPass f;
    f.s2 = meas.result().s2;
    for (double d : r.sweep_discarded)
        f.dw = std::max(f.dw, d);
    for (const std::vector<BlockC>* side : {&st.CsysBc, &st.CenvBc})
        for (const BlockC& c : *side)
            f.kept = std::max(f.kept, c.keptDim);
    return f;
}

FCIDUMP h4() {
    return read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
}

} // namespace

// In-RAM retention and the on-disk (pager) retention.
TEST_CASE("a lossless singlet measures S^2 = 0 and sound entropies until cleanup drops it") {
    const bool ooc = GENERATE(false, true);
    CAPTURE(ooc);
    const FCIDUMP fd = h4();
    // the energy of the core C++ runner, which the session must reproduce exactly
    const double e0 = run_dmrg(fd, fd.nelec, 0, 64, 3, RunOptions{}).energy;

    RunOptions so;
    so.ooc = ooc;
    Session sess(fd, fd.nelec, 0, so);
    const double es = sess.compute(64, 3);
    const double s2s = sess.measure_s2(); // post-run pass over the retained MPS
    const double dw = sess.discarded_weight();
    CAPTURE(es, e0, s2s, dw);
    CHECK(std::fabs(es - e0) <= 1e-9);
    CHECK(std::fabs(s2s) < 1e-8);
    // at lossless bond dimension every decimation keeps the full trace
    CHECK((dw >= 0.0 && dw < 1e-12));

    // spatial entropies: one per orbital, in [0, ln 4], nonzero total for a correlated state
    const std::vector<double> s1 = sess.orbital_entropy();
    REQUIRE(static_cast<int>(s1.size()) == fd.norb);
    double tot = 0.0;
    for (double v : s1) {
        CAPTURE(v);
        CHECK((v >= 0.0 && v <= std::log(4.0) + 1e-12));
        tot += v;
    }
    CAPTURE(tot);
    CHECK(tot > 1e-6);
    // spin-orbital entropies: 2 per spatial orbital, each in [0, ln 2], and the spatial entropy
    // obeys subadditivity S1(i) <= S1(i,alpha) + S1(i,beta)
    const std::vector<double> s1s = sess.spin_orbital_entropy();
    REQUIRE(static_cast<int>(s1s.size()) == 2 * fd.norb);
    for (int i = 0; i < fd.norb; ++i) {
        const double sa = s1s[static_cast<std::size_t>(i) * 2];
        const double sb = s1s[static_cast<std::size_t>(i) * 2 + 1];
        CAPTURE(i, sa, sb, s1[static_cast<std::size_t>(i)]);
        CHECK((sa >= 0.0 && sa <= std::log(2.0) + 1e-12 && sb >= 0.0 && sb <= std::log(2.0) + 1e-12));
        CHECK(s1[static_cast<std::size_t>(i)] <= sa + sb + 1e-10);
    }

    // cleanup drops the MPS; measuring afterwards throws; a fresh compute works again
    sess.cleanup();
    CHECK_THROWS_AS(sess.measure_s2(), std::exception);
    CHECK_FALSE(sess.has_mps());
    const double es2 = sess.compute(16, 2);
    CAPTURE(es2);
    CHECK(es2 > es - 1.0);
    CHECK(sess.has_mps());
}

TEST_CASE("the lowest triplet measures S^2 = 2") {
    const FCIDUMP fd = h4();
    Session sess(fd, fd.nelec, 2, RunOptions{});
    const double e1 = sess.compute(64, 3);
    const double s2t = sess.measure_s2();
    CAPTURE(e1, s2t);
    CHECK(std::fabs(s2t - 2.0) < 1e-8);
}

TEST_CASE("a truncated run reports a positive discarded weight") {
    const FCIDUMP fd = h4();
    Session sess(fd, fd.nelec, 0, RunOptions{});
    sess.compute(4, 2);
    const double dw = sess.discarded_weight();
    CAPTURE(dw);
    CHECK(dw > 1e-12);
}

// An S > 0 multiplet of one side pairs with several spins of the other, so the sweep keeps more than
// M multiplets there; the singlet and the U(1) state have rank <= M across every cut. An odd sweep
// count ends forward, and the measurement then runs a backward half first.
TEST_CASE("the measurement sweep of a truncated N2 state truncates nothing") {
    struct Case {
        const char* name;
        int n_elec, two_s;
        SymMode sym;
        int M, sweeps;
    };
    static const Case cases[] = {Case{"SU(2) 2S=1", 13, 1, SymMode::SU2, 6, 4},
                                 Case{"SU(2) 2S=1 in two halves", 13, 1, SymMode::SU2, 6, 5},
                                 Case{"SU(2) 2S=3", 13, 3, SymMode::SU2, 4, 4},
                                 Case{"SU(2) 2S=0", 14, 0, SymMode::SU2, 4, 4},
                                 Case{"U(1) 2Sz=1", 13, 1, SymMode::U1, 12, 5}};
    const Case& c = cases[GENERATE(range(0, 5))];
    CAPTURE(c.name, c.M);
    const FCIDUMP n2 = read_fcidump(exa_dmrg_test::data_file("n2_sto3g.fcidump"));
    const FrozenPass f = frozen_pass(n2, c.n_elec, c.two_s, c.sym, c.M, c.sweeps);
    const double ss = 0.25 * c.two_s * (c.two_s + 2);
    CAPTURE(f.s2, ss, f.dw, f.kept);
    if (c.sym == SymMode::SU2)
        CHECK(std::fabs(f.s2 - ss) <= 1e-10);
    CHECK((f.dw >= 0.0 && f.dw <= 1e-12));
    const bool beyond = c.sym == SymMode::SU2 && c.two_s > 0; // more than M on one side
    CHECK(beyond == (f.kept > c.M));
}
