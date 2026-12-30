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

// MPS restart (Session::restart): the session rebuilds its renormalized operator blocks against a
// new Hamiltonian and reuses the isometry chain of the retained MPS as the warm-up seed. This is the
// CASSCF macroiteration path: after an orbital rotation the blocks must be rebuilt (they were
// renormalized against the old integrals) but the correlation structure barely moves, so the
// previous chain beats a cold block-Hamiltonian warm-up. Unlike project(), which keeps the blocks
// and re-decimates, restart() keeps only the isometries.
//
// The oracle: the exact ground-state energy is invariant under an orthogonal rotation of the
// orbitals. On H4/STO-3G, where M=64 is lossless, a cold run on the rotated Hamiltonian, a trial run
// on it and the unrotated FCI are the same number, and an error in the trial start, the rebuild or
// the rotation breaks that equality. The truncated N2 cases check what the invariance cannot:
//
//  (a) H4, lossless: cold(rotated) == trial(rotated) == FCI(unrotated).
//  (b) N2, truncated: one trial sweep on the same Hamiltonian recovers the converged energy. The
//      trial chain is the converged state's chain, so bond 0 solves against the blocks the
//      converged run last saw; a rebuild against a wrong or shifted basis can't land there.
//  (c) N2, truncated: a restart is not worse than the state it resumes from, within 1e-6. It need
//      not be identical: the trial may start in a different, better basin.
//  (d) N2, truncated: trial and cold agree on the rotated Hamiltonian. A better start changes how
//      fast a converged run gets there, not where it lands.
//  (e) the guard rails throw: no retained MPS, a wrong orbital count, n_sweeps < 1.
//
// Both retention paths (in memory and out of core) on H4.
//
// The N2 cases run at M=96 and 12 sweeps: below that the two-site sweep traps in a non-global fixed
// point, and cold and trial measure the trapping, not the restart (1.7e-02 apart at M=24, 1.3e-04 at
// M=48, 2e-11 at M=96). The convergence is checked, not assumed, so such a failure reports "did not
// converge" instead of a misleading energy gap.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <vector>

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

// Orthogonal orbital rotation: a chain of Givens rotations on adjacent orbitals. Built from
// cos/sin rather than a matrix exponential so U is orthogonal to machine precision by
// construction — the FCI-invariance oracle in (a) only holds for an exactly orthogonal U, so an
// approximate expm would leak into the comparison and be indistinguishable from a restart bug.
std::vector<double> givens_chain(int n, double theta) {
    std::vector<double> u(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i)
        u[static_cast<std::size_t>(i) * n + i] = 1.0;
    const double c = std::cos(theta), s = std::sin(theta);
    for (int p = 0; p + 1 < n; ++p)
        for (int k = 0; k < n; ++k) {
            double& a = u[static_cast<std::size_t>(k) * n + p];
            double& b = u[static_cast<std::size_t>(k) * n + p + 1];
            const double a0 = a, b0 = b;
            a = c * a0 - s * b0;
            b = s * a0 + c * b0;
        }
    return u;
}

// h'_ij = Σ_pq U_pi h_pq U_qj  and  (ij|kl)' = Σ_pqrs U_pi U_qj U_rk U_sl (pq|rs), the latter as
// four successive single-index contractions (O(K^5) each) rather than one O(K^8) sum.
FCIDUMP rotate_fcidump(const FCIDUMP& fd, const std::vector<double>& u) {
    const int n = fd.norb;
    const auto U = [&](int p, int i) { return u[static_cast<std::size_t>(p) * n + i]; };
    const auto idx = [n](int p, int q, int r, int s) {
        return ((static_cast<std::size_t>(p) * n + q) * n + r) * n + s;
    };
    FCIDUMP out = fd;

    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double v = 0.0;
            for (int p = 0; p < n; ++p)
                for (int q = 0; q < n; ++q)
                    v += U(p, i) * fd.h1e[static_cast<std::size_t>(p) * n + q] * U(q, j);
            out.h1e[static_cast<std::size_t>(i) * n + j] = v;
        }

    std::vector<double> a = fd.h2e, b(a.size(), 0.0);
    for (int axis = 0; axis < 4; ++axis) { // contract index `axis` of (pq|rs) with U
        std::fill(b.begin(), b.end(), 0.0);
        for (int p = 0; p < n; ++p)
            for (int q = 0; q < n; ++q)
                for (int r = 0; r < n; ++r)
                    for (int s = 0; s < n; ++s) {
                        const double x = a[idx(p, q, r, s)];
                        if (x == 0.0)
                            continue;
                        for (int i = 0; i < n; ++i) {
                            switch (axis) {
                                case 0:
                                    b[idx(i, q, r, s)] += U(p, i) * x;
                                    break;
                                case 1:
                                    b[idx(p, i, r, s)] += U(q, i) * x;
                                    break;
                                case 2:
                                    b[idx(p, q, i, s)] += U(r, i) * x;
                                    break;
                                default:
                                    b[idx(p, q, r, i)] += U(s, i) * x;
                                    break;
                            }
                        }
                    }
        a.swap(b);
    }
    out.h2e = a;
    return out;
}

constexpr int M = 96, NSWEEP = 12;
constexpr double E_CONV = 1e-9;

FCIDUMP h4() {
    return read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
}

FCIDUMP n2() {
    return read_fcidump(exa_dmrg_test::data_file("n2_sto3g.fcidump"));
}

// A cold run of the truncated cell, checked to converge: below the bond dimension where the cell
// converges, two runs differ by their trapping, not by the trial start.
double converged_cold(Session& s) {
    const double e = s.compute(M, NSWEEP, /*warmup_bond=*/0, E_CONV);
    INFO("N2 M=" << M << " did not converge in " << NSWEEP << " sweeps: raise M or the sweep count");
    CHECK(s.converged());
    return e;
}

} // namespace

TEST_CASE("an orbital rotation leaves the exact H4 energy unchanged") {
    // M=64 is lossless for H4/STO-3G: every run is the exact ground state
    const FCIDUMP fd = h4();
    const FCIDUMP rotated = rotate_fcidump(fd, givens_chain(fd.norb, 0.37));
    const double e_fci = run_dmrg(fd, fd.nelec, 0, 64, 3, RunOptions{}).energy;
    const double e_fci_rot = run_dmrg(rotated, rotated.nelec, 0, 64, 3, RunOptions{}).energy;
    CHECK_THAT(e_fci_rot, WithinAbs(e_fci, 1e-9));
}

TEST_CASE("a trial restart onto the rotated H4 Hamiltonian lands on FCI") {
    const bool ooc = GENERATE(false, true);
    CAPTURE(ooc);
    const FCIDUMP fd = h4();
    const FCIDUMP rotated = rotate_fcidump(fd, givens_chain(fd.norb, 0.37));
    const double e_fci = run_dmrg(fd, fd.nelec, 0, 64, 3, RunOptions{}).energy;
    RunOptions so;
    so.ooc = ooc;
    Session sess(fd, fd.nelec, 0, so);
    CHECK_THROWS_AS(sess.restart(fd, 64, 2), std::exception); // nothing to start from
    sess.compute(64, 3);
    const double e_trial = sess.restart(rotated, 64, 3);
    CHECK_THAT(e_trial, WithinAbs(e_fci, 1e-9));
    sess.cleanup();
}

TEST_CASE("one trial sweep recovers the converged N2 energy", "[heavy]") {
    const FCIDUMP fd = n2();
    Session sess(fd, fd.nelec, 0, RunOptions{});
    const double e_cold = converged_cold(sess);
    const double e_one = sess.restart(fd, M, 1);
    CAPTURE(e_cold, e_one);
    CHECK(e_one - e_cold <= 1e-6); // else the rebuilt blocks are not the same state
    sess.cleanup();
}

TEST_CASE("a restart is not worse than the state it resumes from", "[heavy]") {
    const FCIDUMP fd = n2();
    Session sess(fd, fd.nelec, 0, RunOptions{});
    const double e_cold = converged_cold(sess);
    const double e_re = sess.restart(fd, M, NSWEEP, E_CONV);
    CAPTURE(e_cold, e_re);
    // On this truncated cell a restart can settle up to about 1e-6 above the converged cold state,
    // depending on the build's summation order; a restart that is worse misses by 1e-2 to 1e-1.
    CHECK(e_re - e_cold <= 1e-6);

    // the guard rails that need a live state
    const FCIDUMP other = h4();
    CHECK_THROWS_AS(sess.restart(other, M, 2), std::exception); // a wrong orbital count
    CHECK_THROWS_AS(sess.restart(fd, M, 0), std::exception);
    sess.cleanup();
}

TEST_CASE("a trial start converges where a cold start does on the rotated N2", "[heavy]") {
    // Both runs get the same sweep budget. The trial one may come out slightly lower (a better
    // basin), so the check is one-sided: a trial run above cold means the trial start lost
    // information.
    const FCIDUMP fd = n2();
    const FCIDUMP rotated = rotate_fcidump(fd, givens_chain(fd.norb, 0.05));
    Session cold(rotated, rotated.nelec, 0, RunOptions{});
    const double e_cold = converged_cold(cold);
    cold.cleanup();

    Session sess(fd, fd.nelec, 0, RunOptions{});
    sess.compute(M, NSWEEP, /*warmup_bond=*/0, E_CONV);
    const double e_trial = sess.restart(rotated, M, NSWEEP, E_CONV);
    CAPTURE(e_cold, e_trial);
    CHECK(e_trial - e_cold <= 1e-7);
    sess.cleanup();
}
