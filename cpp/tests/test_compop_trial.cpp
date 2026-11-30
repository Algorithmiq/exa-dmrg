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

// Trial-MPS gate (Session::export_isometries / trial_mps): an isometry chain from outside the
// engine becomes the warm-up's. This is the landing site for a CI/CISD starting guess
// (Li 2021 §2.2) — exa_dmrg.state.ci converts a CI wavefunction into a chain with dense sites, which
// state::from_dense turns into the engine's block-sparse state::Mps — so the engine side is gated
// on its own, without pyscf in the loop.
//
// The oracle is restart(). Both routes hand the driver the same trial start: restart() passes the
// retained BlockC straight through, trial_mps() takes the exported state::Mps and rebuilds the
// BlockC from its blocks, which copies them in order. So the two runs must agree to the LAST BIT —
// not to a tolerance. A tolerance here would hide exactly the failures that matter (a permuted
// sector list, a mislabelled kept state), because they move the energy by far less than a
// convergence threshold while corrupting the basis.
//
//  (a) a never-computed session trial with another session's exported chain reproduces that
//      session's restart() energy bit-for-bit. Covers export, the validation, the rebuild, and
//      the fact that a trial start needs no prior state — which is the whole point, and the one
//      thing restart() cannot do.
//  (b) the same through the OOC retention path (they have to reach the pager, not just RAM).
//  (c) the validation REJECTS: a missing site, a bond that is not sector-ordered, a relabelled
//      bond the blocks no longer fit, a non-orthonormal isometry, a value outside the blocks,
//      non-finite values, n_sweeps < 1 — and a rejection leaves a previously accepted trial MPS
//      intact.
//  (d) the negative control for sector purity. Two kept states of DIFFERENT sectors are mixed by
//      an orthogonal rotation of the dense sites: every label unchanged, the dense isometry still
//      exactly orthonormal. The dense-sites constructor refuses it at the default tol, and with
//      the check disarmed (tol large) the engine runs and returns a DIFFERENT energy. That second
//      half is what makes the first one load-bearing.
//  (e) >1 rank: non-finite values are named as such, and the cross-rank checksum still catches a
//      chain that differs between ranks.
//  (f) >1 rank: a fault on rank 1 only (trial_mps, project, restart) raises on every rank.
//
// Usage: test_compop_trial <n2 fcidump> [M] [sweeps]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "compop/api/session.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/state/mps.hpp"
#include "compop/sweep/driver.hpp"

using namespace compop;

namespace {

bool threw(const std::function<void()>& f, std::string& what) {
    try {
        f();
    }
    catch (const std::exception& e) {
        what = e.what();
        return true;
    }
    what = "(no exception)";
    return false;
}

// The chain with dense sites (state::from_dense's input), for the cases that need an entry outside
// the blocks.
state::DenseMps dense_of(const state::Mps& m) {
    state::DenseMps d;
    d.gauge = m.gauge;
    d.norb = m.norb;
    d.target = m.target;
    d.order = m.order;
    for (const std::vector<SecRange>& t : m.bonds) {
        std::vector<SZ> qn;
        for (const SecRange& q : t)
            qn.insert(qn.end(), static_cast<std::size_t>(q.len), q.q);
        d.bonds.push_back(std::move(qn));
    }
    for (int k = 0; k < m.norb; ++k)
        d.sites.push_back(m.sites[static_cast<std::size_t>(k)].empty() ? state::DenseTensor() : state::to_dense(m, k));
    return d;
}

double& at(state::DenseTensor& t, int l, int n, int r) {
    return t.data[(static_cast<std::size_t>(l) * t.shape[1] + n) * t.shape[2] + r];
}

// Rotate two kept states (the left index of a right-gauge site) into each other by `theta`.
// Orthogonal, so the dense isometry stays exactly orthonormal; only sector purity is destroyed.
void mix_kept(state::DenseTensor& t, int m1, int m2, double theta) {
    const double c = std::cos(theta), sn = std::sin(theta);
    for (int n = 0; n < t.shape[1]; ++n)
        for (int r = 0; r < t.shape[2]; ++r) {
            const double a = at(t, m1, n, r), b = at(t, m2, n, r);
            at(t, m1, n, r) = c * a - sn * b;
            at(t, m2, n, r) = sn * a + c * b;
        }
}

// Kept state 0 of site k: every block's first column into that sector's first state, scaled.
void scale_kept0(state::Mps& m, int k, double f) {
    for (state::SiteBlock& b : m.sites[static_cast<std::size_t>(k)])
        if (b.kept == 0)
            for (int r = 0; r < b.m.rows(); ++r)
                b.m(r, 0) *= f;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <n2 fcidump> [M] [sweeps]\n", argv[0]);
        return 2;
    }
    const FCIDUMP n2 = read_fcidump(argv[1]);
    const int M = argc > 2 ? std::atoi(argv[2]) : 12;
    // ODD, so the retained run ends on a FORWARD half. That matters for the bit-identity: a
    // backward-ending run leaves its converged Psi at bond 0, which restart() then hands to the
    // first bond as a guess while a fresh trial start has none — same energy, different arithmetic.
    const int NSWEEP = argc > 3 ? std::atoi(argv[3]) : 3;
    int failures = 0;

    // ------------------------------------------------- (a) fresh-session trial == restart, exactly
    Session ref(n2, n2.nelec, 0, RunOptions{});
    const double e_cold = ref.compute(M, NSWEEP, /*warmup_bond=*/4);
    const state::Mps iso = ref.export_isometries();
    const int nsites = iso.last_site() - iso.first_site() + 1;
    std::printf("N2 M=%d: cold(%d sweeps) %.12f, exported %d sites\n", M, NSWEEP, e_cold, nsites);
    if (nsites != n2.norb - 2 || iso.has_centre() || iso.gauge != state::Gauge::Right) {
        std::printf("  the exported chain covers %d sites, expected %d (1..K-2) in the right gauge\n",
                    nsites,
                    n2.norb - 2);
        ++failures;
    }
    const double e_restart = ref.restart(n2, M, 1);

    for (const bool ooc : {false, true}) {
        RunOptions so;
        so.ooc = ooc;
        Session fresh(n2, n2.nelec, 0, so); // never computed — nothing to restart FROM
        const double e_trial = fresh.trial_mps(iso, M, 1);
        std::printf("  trial-started fresh session (ooc=%d): %.12f  vs restart %.12f  (dE %+.2e)\n",
                    ooc ? 1 : 0,
                    e_trial,
                    e_restart,
                    e_trial - e_restart);
        if (e_trial != e_restart) { // bit-identical: same isometries, same driver path, same arithmetic
            std::printf("  trial_mps and restart disagree — the exchange round trip is not exact\n");
            ++failures;
        }
        fresh.cleanup();
    }
    // The dense sites carry the same chain: through the dense-sites constructor, the same energy.
    {
        Session fresh(n2, n2.nelec, 0, RunOptions{});
        const double e_dense = fresh.trial_mps(state::from_dense(dense_of(iso)), M, 1);
        std::printf("  through the dense sites: %.12f (dE %+.2e)\n", e_dense, e_dense - e_restart);
        if (e_dense != e_restart) {
            std::printf("  the dense-sites round trip is not exact\n");
            ++failures;
        }
    }

    // ------------------------------------------------------------------ (c) the validation gates
    {
        Session sess(n2, n2.nelec, 0, RunOptions{});
        const double e_ok = sess.trial_mps(iso, M, 1);
        std::string msg;
        auto rejects = [&](const char* what, const std::function<void()>& f) {
            if (threw(f, msg)) {
                std::printf("  rejected %-28s : %s\n", what, msg.c_str());
            }
            else {
                std::printf("  ACCEPTED %-28s — validation gap\n", what);
                ++failures;
            }
        };

        {
            state::Mps shortc = iso;
            shortc.sites[static_cast<std::size_t>(shortc.last_site())].clear();
            rejects("a missing site", [&] { sess.trial_mps(shortc, M, 1); });
        }
        rejects("n_sweeps = 0", [&] { sess.trial_mps(iso, M, 0); });

        // Not sector-ordered: two states of a bond swap places across a sector boundary so the
        // earlier sector REAPPEARS (a a b -> a b a), on both sites that share the bond. The same
        // basis, permuted; sector_ranges() would make it two sectors with one label.
        {
            state::DenseMps bad = dense_of(iso);
            bool built = false;
            for (int k = 2; k <= n2.norb - 2 && !built; ++k) {
                std::vector<SZ>& q = bad.bonds[static_cast<std::size_t>(k)];
                for (int m = 1; m + 1 < static_cast<int>(q.size()) && !built; ++m)
                    if (q[static_cast<std::size_t>(m)] == q[static_cast<std::size_t>(m - 1)]
                        && q[static_cast<std::size_t>(m)] != q[static_cast<std::size_t>(m + 1)]) {
                        std::swap(q[static_cast<std::size_t>(m)], q[static_cast<std::size_t>(m + 1)]);
                        state::DenseTensor& kept = bad.sites[static_cast<std::size_t>(k)];      // l = bond k
                        state::DenseTensor& outer = bad.sites[static_cast<std::size_t>(k - 1)]; // r = bond k
                        for (int n = 0; n < kept.shape[1]; ++n) {
                            for (int r = 0; r < kept.shape[2]; ++r)
                                std::swap(at(kept, m, n, r), at(kept, m + 1, n, r));
                            for (int l = 0; l < outer.shape[0]; ++l)
                                std::swap(at(outer, l, n, m), at(outer, l, n, m + 1));
                        }
                        built = true;
                    }
            }
            if (!built)
                std::printf("  (no bond had the a-a-b run needed for the ordering case)\n");
            else
                rejects("an interleaved bond", [&] { sess.trial_mps(state::from_dense(bad), M, 1); });
        }
        // A relabelled bond: the dimensions still line up, the labels no longer do.
        {
            state::Mps bad = iso;
            bad.bonds[2][0].q = SZ{bad.bonds[2][0].q.n + 1, bad.bonds[2][0].q.two_sz};
            rejects("a relabelled bond", [&] { sess.trial_mps(bad, M, 1); });
        }
        // Not an isometry.
        {
            state::Mps bad = iso;
            scale_kept0(bad, 1, 1.5);
            rejects("a non-orthonormal isometry", [&] { sess.trial_mps(bad, M, 1); });
        }
        // fabs(NaN) > tol is false, so purity and the Gram wave a non-finite entry through. Poison a
        // slot they DO police (outside the blocks): a finite value there is rejected on its merits,
        // a non-finite one must be rejected AS non-finite.
        {
            const state::DenseMps base = dense_of(iso);
            const state::DenseTensor& t = base.sites[1];
            int pl = -1, pn = -1, pr = -1;
            for (int l = 0; l < t.shape[0] && pl < 0; ++l)
                for (int n = 0; n < t.shape[1] && pl < 0; ++n)
                    for (int r = 0; r < t.shape[2]; ++r) {
                        const SZ ql = base.bonds[1][static_cast<std::size_t>(l)];
                        const SZ qr = base.bonds[2][static_cast<std::size_t>(r)];
                        if (ql != qr + kSiteQN[n]) {
                            pl = l;
                            pn = n;
                            pr = r;
                            break;
                        }
                    }
            if (pl < 0) {
                std::printf("  (site 1 has no entry outside its blocks)\n");
                ++failures;
            }
            else {
                state::DenseMps big = base;
                at(big.sites[1], pl, pn, pr) = 1.0;
                rejects("a value outside the blocks", [&] { sess.trial_mps(state::from_dense(big), M, 1); });
                for (const double v : {std::nan(""),
                                       std::numeric_limits<double>::infinity(),
                                       -std::numeric_limits<double>::infinity()}) {
                    state::DenseMps bad = base;
                    at(bad.sites[1], pl, pn, pr) = v;
                    rejects("a non-finite value there", [&] { sess.trial_mps(state::from_dense(bad), M, 1); });
                    if (msg.find("not finite") == std::string::npos) {
                        std::printf("  ...but not AS non-finite — something else caught it\n");
                        ++failures;
                    }
                    state::Mps blk = iso;
                    blk.sites[1][0].m(0, 0) = v;
                    rejects("a non-finite block value", [&] { sess.trial_mps(blk, M, 1); });
                    if (msg.find("not finite") == std::string::npos) {
                        std::printf("  ...but not AS non-finite — something else caught it\n");
                        ++failures;
                    }
                }
            }
        }
        // Every rejection above must have left the trial MPS alone: validation runs BEFORE the
        // session is touched, so a bad one costs nothing.
        if (!sess.has_mps()) {
            std::printf("  a rejected trial destroyed the retained MPS\n");
            ++failures;
        }
        else if (sess.trial_mps(iso, M, 1) != e_ok) {
            std::printf("  re-running the trial after the rejections did not reproduce the "
                        "first energy\n");
            ++failures;
        }
        sess.cleanup();
    }

    // ------------------------------------------------- (d) sector purity, and why it is required
    {
        state::DenseMps mixed = dense_of(iso);
        // Middle of the chain, not the first site. Site 1 is a dead end for a forward
        // half-sweep: bond b reads the environment isometry at b+2, so indices 2..K-1 only, and
        // the warm-up's Rblk[1] is never an R block either (bond 0's R side is Rblk[2]). A
        // perturbation there is invisible for a reason that has nothing to do with the trial start,
        // and would make this control silently vacuous.
        const int site = n2.norb / 2;
        int m1 = -1, m2 = -1;
        {
            const std::vector<SZ>& q = mixed.bonds[static_cast<std::size_t>(site)]; // its kept basis
            for (std::size_t a = 0; a < q.size() && m1 < 0; ++a)
                for (std::size_t b = a + 1; b < q.size(); ++b)
                    if (!(q[a] == q[b])) {
                        m1 = static_cast<int>(a);
                        m2 = static_cast<int>(b);
                        break;
                    }
        }
        if (m1 < 0) {
            std::printf("  (mid-chain site %d has one sector — purity case skipped)\n", site);
        }
        else {
            mix_kept(mixed.sites[static_cast<std::size_t>(site)], m1, m2, 0.3);
            std::string msg;
            if (threw(
                    [&] {
                        Session s(n2, n2.nelec, 0, RunOptions{});
                        s.trial_mps(state::from_dense(mixed), M, 1);
                    },
                    msg)) {
                std::printf("  rejected sector-mixed isometries (site %d, states %d/%d): %s\n",
                            site,
                            m1,
                            m2,
                            msg.c_str());
            }
            else {
                std::printf("  accepted sector-mixed isometries — the purity check is not working\n");
                ++failures;
            }
            // The other half of the control: with the check disarmed the very same sites are
            // accepted (the weight outside the blocks dropped) and the engine returns a different
            // energy. If this ran to the SAME energy the purity check would be decoration.
            Session s(n2, n2.nelec, 0, RunOptions{});
            const double e_mixed = s.trial_mps(state::from_dense(mixed, 1e3), M, 1, /*e_conv=*/0.0, /*tol=*/1e3);
            std::printf("  with the purity check disarmed: %.12f  (dE %+.2e vs %.12f)\n",
                        e_mixed,
                        e_mixed - e_restart,
                        e_restart);
            if (e_mixed == e_restart) {
                std::printf("  a mislabelled set gave the right energy — the control proves "
                            "nothing; pick a stronger perturbation\n");
                ++failures;
            }
            s.cleanup();
        }
    }

    // ------------------------------------------------------- (e) the checksum's blind spot, >1 rank
    if (compop_mpi().size > 1) {
        const int rk = compop_mpi().rank;
        std::string msg;
        // Same non-finite isometries on every rank. `sum == root` is false everywhere at once (NaN
        // equal to nothing, itself included), so the checksum reports the one thing this is not:
        // a disagreement between ranks. The finiteness check has to name it first.
        {
            state::Mps bad = iso;
            bad.sites[1][0].m(0, 0) = std::nan("");
            Session s(n2, n2.nelec, 0, RunOptions{});
            if (!threw([&] { s.trial_mps(bad, M, 1); }, msg)) {
                std::printf("r%d: accepted NaN isometries at %d ranks\n", rk, compop_mpi().size);
                ++failures;
            }
            else if (msg.find("not finite") == std::string::npos) {
                std::printf("r%d: NaN isometries were rejected as \"%s\" — misreported\n", rk, msg.c_str());
                ++failures;
            }
            else {
                std::printf("r%d: rejected NaN isometries as non-finite\n", rk);
            }
        }
        // And the checksum still does its own job. One negated column on rank 0: locally valid
        // everywhere (orthonormal, pure, correctly labelled), so only the cross-rank compare
        // can see it.
        {
            state::Mps bad = iso;
            if (rk == 0)
                scale_kept0(bad, 1, -1.0);
            Session s(n2, n2.nelec, 0, RunOptions{});
            if (!threw([&] { s.trial_mps(bad, M, 1); }, msg)) {
                std::printf("r%d: accepted isometries that differ between ranks\n", rk);
                ++failures;
            }
            else if (msg.find("different isometries") == std::string::npos) {
                std::printf("r%d: a per-rank disagreement was rejected as \"%s\"\n", rk, msg.c_str());
                ++failures;
            }
            else {
                std::printf("r%d: rejected a per-rank disagreement\n", rk);
            }
        }
    }

    // ------------------------------------------------ (f) a fault on one rank raises on every rank
    if (compop_mpi().size > 1) {
        const int rk = compop_mpi().rank;
        const bool faulty = rk == 1;
        state::Mps nan_iso = iso;
        if (faulty)
            nan_iso.sites[1][0].m(0, 0) = std::nan("");
        Session s(n2, n2.nelec, 0, RunOptions{});
        struct Call {
            const char* name;
            const char* fault; // the faulty rank's message
            std::function<void()> run;
        };
        const Call calls[] = {
            {"trial_mps", "not finite", [&] { s.trial_mps(nan_iso, M, 1); }},
            {"project", "n_sweeps >= 1", [&] { ref.project(M, faulty ? 0 : 1); }},
            {"restart", "n_sweeps >= 1", [&] { ref.restart(n2, M, faulty ? 0 : 1); }},
        };
        for (const Call& c : calls) {
            std::string msg;
            const std::string want = faulty ? c.fault : "another rank";
            if (!threw(c.run, msg) || msg.find(want) == std::string::npos) {
                std::printf("r%d: %s, fault on rank 1: \"%s\", expected \"%s\"\n",
                            rk,
                            c.name,
                            msg.c_str(),
                            want.c_str());
                ++failures;
            }
            else {
                std::printf("r%d: %s, fault on rank 1: raised \"%s\"\n", rk, c.name, msg.c_str());
            }
        }
    }

    ref.cleanup();
    std::printf(failures ? "FAILED (%d)\n" : "OK (%d failures)\n", failures);
    return failures ? 1 : 0;
}
