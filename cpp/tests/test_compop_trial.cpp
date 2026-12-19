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

// Trial MPS (Session::export_isometries / trial_mps): an isometry chain from outside the engine
// becomes the warm-up's. This is the landing site for a CI/CISD starting guess (Li 2021 §2.2):
// exa_dmrg.state.ci converts a CI wavefunction into a chain with dense sites, which
// state::from_dense turns into the engine's block-sparse state::Mps, so the engine side is checked
// on its own, without pyscf in the loop.
//
// The oracle is restart(). Both routes hand the driver the same trial start: restart() passes the
// retained BlockC straight through, trial_mps() takes the exported state::Mps and rebuilds the
// BlockC from its blocks, which copies them in order. So the two runs agree to the last bit, not
// to a tolerance. A tolerance would hide the failures that matter (a permuted sector list, a
// mislabelled kept state), which move the energy by far less than a convergence threshold while
// corrupting the basis.
//
//  (a) a never-computed session trial-started with another session's exported chain gives that
//      session's restart() energy to the bit: the export, the validation, the rebuild, and a trial
//      start that needs no prior state, which restart() cannot do.
//  (b) the same through the out-of-core retention path.
//  (c) the validation rejects a missing site, a bond that is not sector-ordered, a relabelled bond
//      the blocks no longer fit, a non-orthonormal isometry, a value outside the blocks, non-finite
//      values and n_sweeps < 1, and a rejection leaves a previously accepted trial MPS intact.
//  (d) the negative control for sector purity: two kept states of different sectors mixed by an
//      orthogonal rotation of the dense sites, every label unchanged and the dense isometry still
//      exactly orthonormal. The dense-sites constructor refuses it at the default tol, and with the
//      check disarmed (a large tol) the engine returns a different energy, which makes the refusal
//      load-bearing.
//  (e) above one rank: non-finite values are named as such, and the cross-rank checksum still
//      catches a chain that differs between ranks.
//  (f) above one rank: a fault on rank 1 only (trial_mps, project, restart) raises on every rank.
//
// N2/STO-3G at M=24 and 3 sweeps. Every check is the verdict of all the ranks, so that they run the
// same assertions; the cases tagged [mpi] skip on one rank.

#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "compop/api/session.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/state/mps.hpp"
#include "compop/sweep/driver.hpp"
#include "test_support.hpp"

using namespace compop;

namespace {

constexpr int M = 24;
// Odd, so that the retained run ends on a forward half. A backward-ending run leaves its converged
// Psi at bond 0, which restart() hands to the first bond as a guess while a fresh trial start has
// none: the same energy, different arithmetic, and no bit identity.
constexpr int NSWEEP = 3;

// true when `ok` holds on every rank
bool on_all_ranks(bool ok) {
    int all = ok ? 1 : 0;
    compop_allreduce_min(all);
    return all != 0;
}

// The message of the exception f throws, none when it throws none.
std::optional<std::string> error_of(const std::function<void()>& f) {
    try {
        f();
    }
    catch (const std::exception& e) {
        return std::string(e.what());
    }
    return std::nullopt;
}

FCIDUMP n2() {
    return read_fcidump(exa_dmrg_test::data_file("n2_sto3g.fcidump"));
}

// A cold run, its exported isometries, and the energy of one restart sweep from them, which a
// trial start from the same isometries reproduces to the bit.
struct Reference {
    std::unique_ptr<Session> session;
    double e_cold = 0.0;
    state::Mps iso;
    double e_restart = 0.0;
};

Reference reference(const FCIDUMP& fd) {
    Reference r;
    r.session = std::make_unique<Session>(fd, fd.nelec, 0, RunOptions{});
    r.e_cold = r.session->compute(M, NSWEEP, /*warmup_bond=*/4);
    r.iso = r.session->export_isometries();
    r.e_restart = r.session->restart(fd, M, 1);
    return r;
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

TEST_CASE("the exported chain covers sites 1 to K-2 in the right gauge") {
    const FCIDUMP fd = n2();
    const Reference ref = reference(fd);
    const int nsites = ref.iso.last_site() - ref.iso.first_site() + 1;
    CAPTURE(nsites, fd.norb);
    CHECK(on_all_ranks(nsites == fd.norb - 2));
    CHECK(on_all_ranks(!ref.iso.has_centre()));
    CHECK(on_all_ranks(ref.iso.gauge == state::Gauge::Right));
    ref.session->cleanup();
}

TEST_CASE("a fresh session trial-started with the exported chain gives the restart energy to the bit") {
    const bool ooc = GENERATE(false, true);
    CAPTURE(ooc);
    const FCIDUMP fd = n2();
    const Reference ref = reference(fd);
    RunOptions so;
    so.ooc = ooc;
    Session fresh(fd, fd.nelec, 0, so); // never computed: nothing to restart from
    const double e_trial = fresh.trial_mps(ref.iso, M, 1);
    CAPTURE(e_trial, ref.e_restart);
    // the same isometries, the same driver path, the same arithmetic
    CHECK(on_all_ranks(e_trial == ref.e_restart));
    fresh.cleanup();
    ref.session->cleanup();
}

TEST_CASE("the dense sites carry the same chain to the bit") {
    const FCIDUMP fd = n2();
    const Reference ref = reference(fd);
    Session fresh(fd, fd.nelec, 0, RunOptions{});
    const double e_dense = fresh.trial_mps(state::from_dense(dense_of(ref.iso)), M, 1);
    CAPTURE(e_dense, ref.e_restart);
    CHECK(on_all_ranks(e_dense == ref.e_restart));
    ref.session->cleanup();
}

TEST_CASE("the validation rejects a malformed chain and keeps the accepted one") {
    const FCIDUMP fd = n2();
    const Reference ref = reference(fd);
    const state::Mps& iso = ref.iso;
    Session sess(fd, fd.nelec, 0, RunOptions{});
    const double e_ok = sess.trial_mps(iso, M, 1);
    // the message of the rejection, empty when f was accepted
    auto rejects = [&](const char* what, const std::function<void()>& f) {
        const std::optional<std::string> msg = error_of(f);
        INFO(what << ": " << msg.value_or("accepted"));
        CHECK(on_all_ranks(msg.has_value()));
        return msg.value_or("");
    };

    {
        state::Mps shortc = iso;
        shortc.sites[static_cast<std::size_t>(shortc.last_site())].clear();
        rejects("a missing site", [&] { sess.trial_mps(shortc, M, 1); });
    }
    rejects("n_sweeps = 0", [&] { sess.trial_mps(iso, M, 0); });

    // Not sector-ordered: two states of a bond swap places across a sector boundary so that the
    // earlier sector reappears (a a b -> a b a), on both sites that share the bond. The same basis,
    // permuted; sector_ranges() would make it two sectors with one label.
    {
        state::DenseMps bad = dense_of(iso);
        bool built = false;
        for (int k = 2; k <= fd.norb - 2 && !built; ++k) {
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
        if (!on_all_ranks(built))
            WARN("no bond has the a-a-b run that the ordering case needs");
        else
            rejects("an interleaved bond", [&] { sess.trial_mps(state::from_dense(bad), M, 1); });
    }
    // a relabelled bond: the dimensions still line up, the labels no longer do
    {
        state::Mps bad = iso;
        bad.bonds[2][0].q = SZ{bad.bonds[2][0].q.n + 1, bad.bonds[2][0].q.two_sz};
        rejects("a relabelled bond", [&] { sess.trial_mps(bad, M, 1); });
    }
    {
        state::Mps bad = iso;
        scale_kept0(bad, 1, 1.5);
        rejects("a non-orthonormal isometry", [&] { sess.trial_mps(bad, M, 1); });
    }
    // fabs(NaN) > tol is false, so the purity and the Gram checks let a non-finite entry through.
    // Poison a slot that they do police (outside the blocks): a finite value there is rejected on
    // its merits, a non-finite one must be rejected as non-finite.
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
        const bool outside = on_all_ranks(pl >= 0);
        {
            INFO("site 1 has no entry outside its blocks");
            CHECK(outside);
        }
        if (outside) {
            state::DenseMps big = base;
            at(big.sites[1], pl, pn, pr) = 1.0;
            rejects("a value outside the blocks", [&] { sess.trial_mps(state::from_dense(big), M, 1); });
            for (const double v :
                 {std::nan(""), std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}) {
                CAPTURE(v);
                state::DenseMps bad = base;
                at(bad.sites[1], pl, pn, pr) = v;
                const std::string dense_msg =
                    rejects("a non-finite value there", [&] { sess.trial_mps(state::from_dense(bad), M, 1); });
                CAPTURE(dense_msg);
                CHECK(on_all_ranks(dense_msg.find("not finite") != std::string::npos));
                state::Mps blk = iso;
                blk.sites[1][0].m(0, 0) = v;
                const std::string block_msg = rejects("a non-finite block value", [&] { sess.trial_mps(blk, M, 1); });
                CAPTURE(block_msg);
                CHECK(on_all_ranks(block_msg.find("not finite") != std::string::npos));
            }
        }
    }
    // Validation runs before the session is touched, so every rejection above has left the trial
    // MPS alone.
    const bool kept = on_all_ranks(sess.has_mps());
    CHECK(kept);
    if (kept)
        CHECK(on_all_ranks(sess.trial_mps(iso, M, 1) == e_ok));
    sess.cleanup();
    ref.session->cleanup();
}

TEST_CASE("a sector-mixed chain is refused and with the check disarmed changes the energy") {
    const FCIDUMP fd = n2();
    const Reference ref = reference(fd);
    state::DenseMps mixed = dense_of(ref.iso);
    // The middle of the chain, not the first site. Site 1 is a dead end for a forward half-sweep:
    // bond b reads the environment isometry at b+2, so indices 2..K-1 only, and the warm-up's
    // Rblk[1] is never an R block either (bond 0's R side is Rblk[2]). A perturbation there would be
    // invisible for a reason unrelated to the trial start, and the control silently vacuous.
    const int site = fd.norb / 2;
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
    if (!on_all_ranks(m1 >= 0)) {
        WARN("the mid-chain site " << site << " has one sector: no purity case");
    }
    else {
        CAPTURE(site, m1, m2);
        mix_kept(mixed.sites[static_cast<std::size_t>(site)], m1, m2, 0.3);
        const std::optional<std::string> msg = error_of([&] {
            Session s(fd, fd.nelec, 0, RunOptions{});
            s.trial_mps(state::from_dense(mixed), M, 1);
        });
        {
            INFO("the purity check accepted sector-mixed isometries");
            CHECK(on_all_ranks(msg.has_value()));
        }
        // With the check disarmed the same sites are accepted (the weight outside the blocks
        // dropped) and the engine returns a different energy; the same energy would make the purity
        // check decoration.
        Session s(fd, fd.nelec, 0, RunOptions{});
        const double e_mixed = s.trial_mps(state::from_dense(mixed, 1e3), M, 1, /*e_conv=*/0.0, /*tol=*/1e3);
        CAPTURE(e_mixed, ref.e_restart);
        CHECK(on_all_ranks(e_mixed != ref.e_restart));
        s.cleanup();
    }
    ref.session->cleanup();
}

TEST_CASE("non-finite isometries are named as such on several ranks", "[mpi]") {
    // The same non-finite isometries on every rank: `sum == root` is false everywhere at once (NaN
    // equals nothing, itself included), so the checksum would report a disagreement between ranks,
    // which this is not. The finiteness check has to name it first.
    if (compop_mpi().size == 1)
        EXA_DMRG_SKIP("needs more than one rank");
    const FCIDUMP fd = n2();
    const Reference ref = reference(fd);
    state::Mps bad = ref.iso;
    bad.sites[1][0].m(0, 0) = std::nan("");
    Session s(fd, fd.nelec, 0, RunOptions{});
    const std::optional<std::string> msg = error_of([&] { s.trial_mps(bad, M, 1); });
    CAPTURE(compop_mpi().rank, msg.value_or("accepted"));
    CHECK(on_all_ranks(msg.has_value()));
    CHECK(on_all_ranks(msg.value_or("").find("not finite") != std::string::npos));
    ref.session->cleanup();
}

TEST_CASE("the checksum catches isometries that differ between ranks", "[mpi]") {
    // one negated column on rank 0: valid on every rank (orthonormal, pure, correctly labelled), so
    // only the cross-rank comparison can see it
    if (compop_mpi().size == 1)
        EXA_DMRG_SKIP("needs more than one rank");
    const FCIDUMP fd = n2();
    const Reference ref = reference(fd);
    state::Mps bad = ref.iso;
    if (compop_mpi().rank == 0)
        scale_kept0(bad, 1, -1.0);
    Session s(fd, fd.nelec, 0, RunOptions{});
    const std::optional<std::string> msg = error_of([&] { s.trial_mps(bad, M, 1); });
    CAPTURE(compop_mpi().rank, msg.value_or("accepted"));
    CHECK(on_all_ranks(msg.has_value()));
    CHECK(on_all_ranks(msg.value_or("").find("different isometries") != std::string::npos));
    ref.session->cleanup();
}

TEST_CASE("a fault on one rank raises on every rank", "[mpi]") {
    if (compop_mpi().size == 1)
        EXA_DMRG_SKIP("needs more than one rank");
    const FCIDUMP fd = n2();
    Reference ref = reference(fd);
    const int rk = compop_mpi().rank;
    const bool faulty = rk == 1;
    state::Mps nan_iso = ref.iso;
    if (faulty)
        nan_iso.sites[1][0].m(0, 0) = std::nan("");
    Session s(fd, fd.nelec, 0, RunOptions{});
    Session& retained = *ref.session;
    struct Call {
        const char* name;
        const char* fault; // the faulty rank's message
        std::function<void()> run;
    };
    const Call calls[] = {
        {"trial_mps", "not finite", [&] { s.trial_mps(nan_iso, M, 1); }},
        {"project", "n_sweeps >= 1", [&] { retained.project(M, faulty ? 0 : 1); }},
        {"restart", "n_sweeps >= 1", [&] { retained.restart(fd, M, faulty ? 0 : 1); }},
    };
    for (const Call& c : calls) {
        const std::optional<std::string> msg = error_of(c.run);
        const std::string want = faulty ? c.fault : "another rank";
        CAPTURE(rk, c.name, msg.value_or("accepted"), want);
        CHECK(on_all_ranks(msg.has_value() && msg->find(want) != std::string::npos));
    }
    retained.cleanup();
}
