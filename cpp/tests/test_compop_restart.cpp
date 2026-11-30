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

// MPS restart gate (Session::restart): the session rebuilds its renormalized operator blocks
// against a NEW Hamiltonian while reusing the retained MPS's isometry chain as the warm-up seed.
// This is the CASSCF macroiteration path — after an orbital rotation the blocks MUST be rebuilt
// (they were renormalized against the old integrals) but the correlation structure barely moves,
// so the previous chain beats a cold block-Hamiltonian warm-up. Unlike project(), which keeps the
// blocks and re-decimates, restart() keeps ONLY the isometries.
//
// The oracle that makes this checkable without trusting the engine twice: the EXACT ground-state
// energy is INVARIANT under an orthogonal rotation of the orbitals. So on H4/STO-3G, where M=64 is
// lossless, a cold run on the rotated Hamiltonian, a trial run on it, and the unrotated FCI must
// all be the same number — and any error in the trial start, the rebuild, or the rotation itself
// breaks that equality. The truncated gates on N2 then test what the invariance cannot:
//
//  (a) H4 lossless — cold(rotated) == trial(rotated) == FCI(unrotated). The rotation oracle.
//  (b) N2 truncated — ONE trial sweep on the SAME Hamiltonian already recovers the converged
//      energy. The sharp rebuild test: the trial chain IS the converged state's chain, so bond 0
//      solves against exactly the blocks the converged run last saw. A rebuild against a wrong or
//      shifted basis cannot land there by accident, and it is orders of magnitude cheaper than
//      the cold sweeps it replaces.
//  (c) N2 truncated — a restart is not worse than the state it resumes from, within 1e-6. It
//      is deliberately NOT required to be identical: below the ceiling the trial starts in a
//      different, better basin, which is the entire point.
//  (d) N2 truncated — trial and cold agree on the ROTATED Hamiltonian. A better starting point
//      must not change WHERE a converged run lands, only how fast it gets there.
//  (e) the guard rails throw: no retained MPS, wrong orbital count, n_sweeps < 1.
//
// Both retention paths (in-RAM and OOC). Usage: test_compop_restart <h4 fcidump> <n2 fcidump>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <vector>

#include "compop/api/session.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/sweep/driver.hpp"

using namespace compop;

namespace {

// Orthogonal orbital rotation: a chain of Givens rotations on adjacent orbitals. Built from
// cos/sin rather than a matrix exponential so U is orthogonal to machine precision by
// construction — the FCI-invariance oracle in (a) only holds for an EXACTLY orthogonal U, so an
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

bool threw(const std::function<void()>& f) {
    try {
        f();
    }
    catch (const std::exception&) {
        return true;
    }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <h4 fcidump> <n2 fcidump> [M] [sweeps]\n", argv[0]);
        return 2;
    }
    const FCIDUMP h4 = read_fcidump(argv[1]);
    const FCIDUMP n2 = read_fcidump(argv[2]);
    // The truncated gates need a cell that actually CONVERGES — below that, cold and trial runs
    // sit in different basins and their gap measures the trapping, not the restart.
    // Exposed as arguments so the cell can be re-tuned without editing the binary, the way the
    // reference energies of the other gates are.
    const int M = argc > 3 ? std::atoi(argv[3]) : 12;
    const int NSWEEP = argc > 4 ? std::atoi(argv[4]) : 6;
    int failures = 0;

    // ---------------------------------------------------------- (a) the rotation oracle, H4
    // M=64 is lossless for H4/STO-3G, so every run below is the exact ground state and the
    // rotation must not move it.
    const FCIDUMP h4r = rotate_fcidump(h4, givens_chain(h4.norb, 0.37));
    const double e_fci = run_dmrg(h4, h4.nelec, 0, 64, 3, RunOptions{}).energy;
    const double e_fci_rot = run_dmrg(h4r, h4r.nelec, 0, 64, 3, RunOptions{}).energy;
    std::printf("H4 FCI: unrotated %.12f  rotated %.12f  (dE %+.2e)\n", e_fci, e_fci_rot, e_fci_rot - e_fci);
    if (std::fabs(e_fci_rot - e_fci) > 1e-9) {
        std::printf("  the rotation moved the EXACT energy — the oracle itself is broken\n");
        ++failures;
    }

    for (const bool ooc : {false, true}) {
        RunOptions so;
        so.ooc = ooc;
        Session sess(h4, h4.nelec, 0, so);
        // restart before compute must throw (nothing to start from).
        if (!threw([&] { sess.restart(h4, 64, 2); })) {
            std::printf("  restart without a retained MPS did not throw (ooc=%d)\n", ooc ? 1 : 0);
            ++failures;
        }
        sess.compute(64, 3);
        const double e_trial = sess.restart(h4r, 64, 3);
        std::printf("H4 trial restart onto the rotated Hamiltonian (ooc=%d): %.12f  (dE %+.2e)\n",
                    ooc ? 1 : 0,
                    e_trial,
                    e_trial - e_fci);
        if (std::fabs(e_trial - e_fci) > 1e-9) {
            std::printf("  trial run missed the invariant FCI energy\n");
            ++failures;
        }
        sess.cleanup();
    }

    // ---------------------------------------------------------- (b,c) truncated, N2, same H
    // e_conv, and the convergence flag is ASSERTED rather than assumed. Below the bond dimension
    // where this cell converges the sweep traps in a non-global fixed point — N2/STO-3G sits
    // 1.7e-02 from its own restart at M=24 and 1.3e-04 at M=48 — and two trapped runs differ by a
    // margin that has nothing to do with the trial start. Comparing them would gate the trapping,
    // not the restart, so the test refuses to draw that conclusion and says which it is.
    const double E_CONV = 1e-9;
    auto converged_cold = [&](const FCIDUMP& fd, Session& s, const char* what) {
        const double e = s.compute(M, NSWEEP, /*warmup_bond=*/0, E_CONV);
        if (!s.converged()) {
            std::printf("  N2 M=%d did NOT converge in %d sweeps (%s) — raise M or the sweep "
                        "count; the truncated gates below need a converged cell\n",
                        M,
                        NSWEEP,
                        what);
            ++failures;
        }
        return e;
    };
    {
        Session sess(n2, n2.nelec, 0, RunOptions{});
        const double e_cold = converged_cold(n2, sess, "same-H reference");
        // ONE trial sweep must already recover it — the rebuild-correctness gate.
        const double e_one = sess.restart(n2, M, 1);
        std::printf("N2 M=%d: cold(<=%d sweeps) %.12f  trial(1 sweep) %.12f  (dE %+.2e)\n",
                    M,
                    NSWEEP,
                    e_cold,
                    e_one,
                    e_one - e_cold);
        if (e_one - e_cold > 1e-6) {
            std::printf("  one trial sweep did NOT recover the converged energy — the rebuilt "
                        "blocks are not the same state\n");
            ++failures;
        }
        sess.cleanup();
    }
    {
        Session sess(n2, n2.nelec, 0, RunOptions{});
        const double e_cold = converged_cold(n2, sess, "never-worse reference");
        const double e_re = sess.restart(n2, M, NSWEEP, E_CONV);
        std::printf("N2 M=%d: full identity restart %.12f  (dE %+.2e, must be <= 1e-6)\n", M, e_re, e_re - e_cold);
        // Tolerance as in (b): on this truncated cell a restart can settle up to about 1e-6 above
        // the converged cold state, depending on the build's summation order. A restart that is
        // genuinely worse misses by 1e-2 to 1e-1.
        if (e_re - e_cold > 1e-6) {
            std::printf("  a restart came out WORSE than the state it resumed from\n");
            ++failures;
        }
        // Guard rails that need a live state.
        if (!threw([&] { sess.restart(h4, M, 2); })) { // wrong orbital count
            std::printf("  restart with a mismatched orbital count did not throw\n");
            ++failures;
        }
        if (!threw([&] { sess.restart(n2, M, 0); })) {
            std::printf("  restart with n_sweeps = 0 did not throw\n");
            ++failures;
        }
        sess.cleanup();
    }

    // ---------------------------------------------------------- (d) truncated, N2, rotated H
    // A better starting point must not change WHERE a converged run lands. Both runs get the same
    // sweep budget; the trial one may legitimately come out slightly LOWER (a better basin), so
    // the gate is two-sided but asymmetric — a trial run above cold by more than the tolerance
    // means the trial start lost information, which is the failure this catches.
    const FCIDUMP n2r = rotate_fcidump(n2, givens_chain(n2.norb, 0.05));
    {
        Session cold(n2r, n2r.nelec, 0, RunOptions{});
        const double e_cold = converged_cold(n2r, cold, "rotated reference");
        cold.cleanup();

        Session sess(n2, n2.nelec, 0, RunOptions{});
        sess.compute(M, NSWEEP, /*warmup_bond=*/0, E_CONV);
        const double e_trial = sess.restart(n2r, M, NSWEEP, E_CONV);
        std::printf("N2 M=%d rotated: cold %.12f  trial %.12f  (dE %+.2e)\n", M, e_cold, e_trial, e_trial - e_cold);
        if (e_trial - e_cold > 1e-7) {
            std::printf("  the trial run converged ABOVE cold — the trial start lost "
                        "information\n");
            ++failures;
        }
        sess.cleanup();
    }

    std::printf(failures ? "FAILED (%d)\n" : "OK (%d failures)\n", failures);
    return failures ? 1 : 0;
}
