// Trial-MPS gate (QopsSession::export_isometries / trial_mps): externally built right-canonical
// isometries become the warm-up's. This is the landing site for a CI/CISD starting guess
// (Li 2021 §2.2) — section 4's ci_to_mps.py converts a CI wavefunction into the exchange form
// export_isometries() emits, so the engine side is gated on its own, without pyscf in the loop.
//
// The oracle is restart(). Both routes hand the driver the same trial start: restart() passes the
// retained BlockC straight through, trial_mps() takes it out as dense matrices + quantum
// numbers and rebuilds it. tests/test_qops_blockc.cpp already proves that block -> dense -> block
// is BIT-IDENTICAL for engine-produced isometries, so the two runs must agree to the LAST BIT —
// not to a tolerance. A tolerance here would hide exactly the failures that matter (a permuted
// sector list, a mislabelled kept state), because they move the energy by far less than a
// convergence threshold while corrupting the basis.
//
//  (a) a never-computed session trial with another session's exported isometries reproduces that
//      session's restart() energy bit-for-bit. Covers export, the validation, the rebuild, and
//      the fact that a trial start needs no prior state — which is the whole point, and the one
//      thing restart() cannot do.
//  (b) the same through the OOC retention path (they have to reach the pager, not just RAM).
//  (c) the validation REJECTS: wrong length, a kept basis that is not sector-ordered, a block
//      basis disagreeing with the site below it, a non-orthonormal C, n_sweeps < 1 — and a
//      rejection leaves a previously accepted trial MPS intact.
//  (d) the negative control for sector purity. Two kept states of DIFFERENT sectors are mixed by
//      an orthogonal rotation: the isometries stay exactly normalized, exactly orthonormal, exactly
//      sector-ordered, every label unchanged, and for a small angle even every column's DOMINANT
//      ROW unchanged — which is what blockc_from_dense infers the labels from. So the only check
//      that can see it is sector purity. The test asserts BOTH halves: it throws at the default
//      tol, and with the check disarmed (tol large) the engine happily runs and returns a
//      DIFFERENT energy. That second half is what makes the first one load-bearing.
//  (f) >1 rank: a fault on rank 1 only (trial_mps, project, restart) raises on every rank (#44).
//
// Usage: test_qops_trial <n2 fcidump> [M] [sweeps]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/fcidump.hpp"
#include "qops/dmrg_qops.hpp"
#include "qops/mpi.hpp"
#include "qops/session.hpp"

using namespace dmrg;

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

// Rotate two columns of one site's C into each other by `theta`. Orthogonal, so C^T C = 1 is
// preserved EXACTLY; only sector purity is destroyed.
void mix_columns(MpsSite& s, int m1, int m2, double theta) {
    const double c = std::cos(theta), sn = std::sin(theta);
    for (int r = 0; r < s.c.rows(); ++r) {
        const double a = s.c(r, m1), b = s.c(r, m2);
        s.c(r, m1) = c * a - sn * b;
        s.c(r, m2) = sn * a + c * b;
    }
}

// Swap two columns AND their labels — a relabelling-free permutation of the kept basis, so
// purity and orthonormality both survive and only the sector ORDERING changes.
void swap_columns(MpsSite& s, int m1, int m2) {
    for (int r = 0; r < s.c.rows(); ++r) {
        const double t = s.c(r, m1);
        s.c(r, m1) = s.c(r, m2);
        s.c(r, m2) = t;
    }
    std::swap(s.kept_qn[static_cast<std::size_t>(m1)], s.kept_qn[static_cast<std::size_t>(m2)]);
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
    QopsSession ref(n2, n2.nelec, 0, QopsOptions{});
    const double e_cold = ref.compute(M, NSWEEP, /*warmup_bond=*/4);
    const std::vector<MpsSite> iso = ref.export_isometries();
    std::printf("N2 M=%d: cold(%d sweeps) %.12f, exported %d sites\n", M, NSWEEP, e_cold, static_cast<int>(iso.size()));
    if (static_cast<int>(iso.size()) != n2.norb - 2) {
        std::printf("  exported isometries cover %d sites, expected %d (1..K-2)\n",
                    static_cast<int>(iso.size()),
                    n2.norb - 2);
        ++failures;
    }
    const double e_restart = ref.restart(n2, M, 1);

    for (const bool ooc : {false, true}) {
        QopsOptions so;
        so.ooc = ooc;
        QopsSession fresh(n2, n2.nelec, 0, so); // never computed — nothing to restart FROM
        const double e_trial = fresh.trial_mps(iso, M, 1);
        std::printf("  trial-started fresh session (ooc=%d): %.12f  vs restart %.12f  (dE %+.2e)\n",
                    ooc ? 1 : 0,
                    e_trial,
                    e_restart,
                    e_trial - e_restart);
        if (e_trial != e_restart) { // bit-identical: same isometries, same driver path, same arithmetic
            std::printf("  trial_mps and restart disagree — the exchange round trip is not "
                        "exact\n");
            ++failures;
        }
        fresh.cleanup();
    }

    // ------------------------------------------------------------------ (c) the validation gates
    {
        QopsSession sess(n2, n2.nelec, 0, QopsOptions{});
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

        std::vector<MpsSite> shortc(iso.begin(), iso.end() - 1);
        rejects("a missing site", [&] { sess.trial_mps(shortc, M, 1); });
        rejects("n_sweeps = 0", [&] { sess.trial_mps(iso, M, 0); });

        // Not sector-ordered: swap a column with its neighbour across a sector boundary so the
        // earlier sector REAPPEARS. sector_ranges() groups maximal equal-QN runs, so this would
        // otherwise become two sectors with the same quantum number.
        {
            std::vector<MpsSite> bad = iso;
            bool built = false;
            for (MpsSite& s : bad) {
                const int kd = static_cast<int>(s.kept_qn.size());
                for (int m = 1; m + 1 < kd && !built; ++m)
                    if (s.kept_qn[static_cast<std::size_t>(m)] == s.kept_qn[static_cast<std::size_t>(m - 1)]
                        && !(s.kept_qn[static_cast<std::size_t>(m)] == s.kept_qn[static_cast<std::size_t>(m + 1)])) {
                        swap_columns(s, m, m + 1); // a a b -> a b a
                        built = true;
                    }
                if (built)
                    break;
            }
            if (!built) {
                std::printf("  (no site had the a-a-b run needed for the ordering case)\n");
            }
            else {
                rejects("an interleaved kept basis", [&] { sess.trial_mps(bad, M, 1); });
            }
        }
        // A block basis that is not the kept basis of the site below it. Same DIMENSION, so the
        // driver's own check cannot see it.
        {
            std::vector<MpsSite> bad = iso;
            bad[1].kept_qn[0] = SZ{bad[1].kept_qn[0].n + 1, bad[1].kept_qn[0].two_sz};
            rejects("sites that do not join", [&] { sess.trial_mps(bad, M, 1); });
        }
        // Not an isometry.
        {
            std::vector<MpsSite> bad = iso;
            for (int r = 0; r < bad[0].c.rows(); ++r)
                bad[0].c(r, 0) *= 1.5;
            rejects("a non-orthonormal C", [&] { sess.trial_mps(bad, M, 1); });
        }
        // fabs(NaN) > tol is false, so purity and the Gram wave a non-finite entry through.
        // Poison a slot they DO police (near-zero, off-sector): a finite value there is rejected
        // on its merits, a non-finite one must be rejected AS non-finite.
        {
            int prow = -1, pcol = -1;
            for (int r = 0; r < iso[1].c.rows() && prow < 0; ++r)
                for (int m = 0; m < iso[1].c.cols(); ++m)
                    if (std::fabs(iso[1].c(r, m)) < 1e-12) {
                        prow = r;
                        pcol = m;
                        break;
                    }
            if (prow < 0) {
                std::printf("  (site 1 is dense — the non-finite case needs a zero slot)\n");
                ++failures;
            }
            else {
                std::vector<MpsSite> big = iso;
                big[1].c(prow, pcol) = 1.0;
                rejects("a finite value in a zero slot", [&] { sess.trial_mps(big, M, 1); });
                for (const double v : {std::nan(""),
                                       std::numeric_limits<double>::infinity(),
                                       -std::numeric_limits<double>::infinity()}) {
                    std::vector<MpsSite> bad = iso;
                    bad[1].c(prow, pcol) = v;
                    rejects("a non-finite value there", [&] { sess.trial_mps(bad, M, 1); });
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
        std::vector<MpsSite> mixed = iso;
        // Middle of the chain, not the first site. Site 1 is a dead end for a forward
        // half-sweep: bond b reads the environment isometry at b+2, so indices 2..K-1 only, and
        // the warm-up's Rblk[1] is never an R block either (bond 0's R side is Rblk[2]). A
        // perturbation there is invisible for a reason that has nothing to do with the trial start,
        // and would make this control silently vacuous.
        const int site = static_cast<int>(mixed.size()) / 2;
        int m1 = -1, m2 = -1;
        {
            const std::vector<SZ>& q = mixed[static_cast<std::size_t>(site)].kept_qn;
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
            MpsSite& ms = mixed[static_cast<std::size_t>(site)];
            const auto dominant = [&ms](int m) {
                int best = 0;
                double bw = -1.0;
                for (int r = 0; r < ms.c.rows(); ++r)
                    if (std::fabs(ms.c(r, m)) > bw) {
                        bw = std::fabs(ms.c(r, m));
                        best = r;
                    }
                return best;
            };
            const int d1 = dominant(m1), d2 = dominant(m2);
            mix_columns(ms, m1, m2, 0.3);
            // The claim this control rests on, MEASURED rather than asserted in prose: the labels
            // blockc_from_dense would infer are unchanged, so the QN inference cannot see the
            // damage and only the explicit purity check can.
            if (dominant(m1) != d1 || dominant(m2) != d2) {
                std::printf("  the mixing moved a dominant row (%d->%d, %d->%d) — the inference "
                            "would have caught it; lower the angle\n",
                            d1,
                            dominant(m1),
                            d2,
                            dominant(m2));
                ++failures;
            }
            std::string msg;
            if (threw(
                    [&] {
                        QopsSession s(n2, n2.nelec, 0, QopsOptions{});
                        s.trial_mps(mixed, M, 1);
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
            // The other half of the control: with the check disarmed the very same isometries are
            // accepted and the engine returns a different energy. If this ran to the SAME energy
            // the purity check would be decoration; it does not, so it is a correctness gate.
            QopsSession s(n2, n2.nelec, 0, QopsOptions{});
            const double e_mixed = s.trial_mps(mixed, M, 1, /*e_conv=*/0.0, /*tol=*/1e3);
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
    if (qops_mpi().size > 1) {
        const int rk = qops_mpi().rank;
        std::string msg;
        // Same non-finite isometries on every rank. `sum == root` is false everywhere at once (NaN
        // equal to nothing, itself included), so the checksum reports the one thing this is not:
        // a disagreement between ranks. The finiteness check has to name it first.
        {
            std::vector<MpsSite> bad = iso;
            bad[1].c(0, 0) = std::nan("");
            QopsSession s(n2, n2.nelec, 0, QopsOptions{});
            if (!threw([&] { s.trial_mps(bad, M, 1); }, msg)) {
                std::printf("r%d: accepted NaN isometries at %d ranks\n", rk, qops_mpi().size);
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
            std::vector<MpsSite> bad = iso;
            if (rk == 0)
                for (int r = 0; r < bad[1].c.rows(); ++r)
                    bad[1].c(r, 0) = -bad[1].c(r, 0);
            QopsSession s(n2, n2.nelec, 0, QopsOptions{});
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

    // ------------------------------------------ (f) a fault on one rank raises on every rank (#44)
    if (qops_mpi().size > 1) {
        const int rk = qops_mpi().rank;
        const bool faulty = rk == 1;
        std::vector<MpsSite> nan_chain = chain;
        if (faulty)
            nan_chain[1].c(0, 0) = std::nan("");
        QopsSession s(n2, n2.nelec, 0, QopsOptions{});
        struct Call {
            const char* name;
            const char* fault; // the faulty rank's message
            std::function<void()> run;
        };
        const Call calls[] = {
            {"trial_mps", "not finite", [&] { s.trial_mps(nan_chain, M, 1); }},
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
