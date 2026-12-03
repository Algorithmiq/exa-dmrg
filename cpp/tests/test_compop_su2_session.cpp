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

// The session in SU(2) mode: compute() retains the spin-adapted chain, the on-demand observables,
// RDMs and the two-orbital mutual information come from it (through the uncoupled measurement
// sweep), project() re-optimizes at a different multiplet count, restart() reuses the chain on
// rotated integrals. export_state() and the overlap read the state through its uncoupled
// 2Sz = 2S member: it is the U(1) ground state (|<su2|u1>| >= 1 - 1e-10, <a|a> = 1), in both
// gauges and out of core. export_isometries() gives the SU(2) chain and trial_mps() starts a new
// spin-adapted session from it. The serializer's mode byte is gated too.

#include <cmath>
#include <filesystem>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "compop/api/session.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/state/mps.hpp"
#include "compop/store/async_ooc.hpp"
#include "compop/store/block_pager.hpp"
#include "compop/store/serialize.hpp"
#include "test_support.hpp"

using namespace compop;
using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::MessageMatches;
using Catch::Matchers::WithinAbs;

namespace {

const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
constexpr double efci = exa_dmrg_test::fci_h4_sto3g;

FCIDUMP h4() {
    return read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
}

RunOptions su2_opts() {
    RunOptions o;
    o.n_threads = 1;
    o.sym = SymMode::SU2;
    return o;
}

// The lossless U(1) ground state.
struct U1Reference {
    explicit U1Reference(const FCIDUMP& fd) : session(fd, fd.nelec, 0, options()) {
        CHECK_THAT(session.compute(64, 2), WithinAbs(efci, 1e-9));
    }
    static RunOptions options() {
        RunOptions o;
        o.n_threads = 1;
        return o;
    }
    Session session;
};

// The state of s through its uncoupled member against the U(1) ground state; returns the gauge of the
// exported state.
state::Gauge check_against_u1(Session& s, Session& u1, const FCIDUMP& fd, const char* when) {
    INFO(when);
    const state::Mps x = s.export_state();
    state::validate(x);
    const double self = s.overlap(s.chain(), s.chain(), 0);
    const double ov = s.overlap(s.chain(), u1.chain(), 0);
    const double ox = s.overlap(state::to_chain(std::make_shared<const state::Mps>(x)), u1.chain(), 0);
    CAPTURE(state::gauge_name(x.gauge), x.target.n, x.target.two_sz, self, ov);
    CHECK((x.sym == SymMode::U1 && x.target == SZ(fd.nelec, 0)));
    CHECK_THAT(self, WithinAbs(1.0, 1e-10));
    CHECK(std::fabs(ov) >= 1.0 - 1e-10);
    CHECK_THAT(ox, WithinAbs(ov, 1e-14));
    return x.gauge;
}

// An orthogonal rotation of the active orbitals leaves the exact energy invariant.
FCIDUMP rotate(const FCIDUMP& fd, double theta) {
    const int K = fd.norb;
    std::vector<double> U(static_cast<std::size_t>(K) * K, 0.0);
    for (int p = 0; p < K; ++p)
        U[static_cast<std::size_t>(p) * K + p] = 1.0;
    const double c = std::cos(theta), s = std::sin(theta);
    U[0] = c;
    U[1] = -s;
    U[static_cast<std::size_t>(K)] = s;
    U[static_cast<std::size_t>(K) + 1] = c;
    FCIDUMP out = fd;
    std::vector<double> h1(static_cast<std::size_t>(K) * K, 0.0);
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q) {
            double v = 0.0;
            for (int a = 0; a < K; ++a)
                for (int b = 0; b < K; ++b)
                    v += U[static_cast<std::size_t>(a) * K + p] * U[static_cast<std::size_t>(b) * K + q] * fd.h1(a, b);
            h1[static_cast<std::size_t>(p) * K + q] = v;
        }
    std::vector<double> g(static_cast<std::size_t>(K) * K * K * K, 0.0);
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            for (int r = 0; r < K; ++r)
                for (int t = 0; t < K; ++t) {
                    double v = 0.0;
                    for (int a = 0; a < K; ++a)
                        for (int b = 0; b < K; ++b)
                            for (int cc = 0; cc < K; ++cc)
                                for (int d = 0; d < K; ++d)
                                    v += U[static_cast<std::size_t>(a) * K + p] * U[static_cast<std::size_t>(b) * K + q]
                                         * U[static_cast<std::size_t>(cc) * K + r]
                                         * U[static_cast<std::size_t>(d) * K + t] * fd.h2(a, b, cc, d);
                    g[(((static_cast<std::size_t>(p) * K + q) * K + r) * K) + t] = v;
                }
    out.h1e = h1;
    out.h2e = g;
    return out;
}

// The largest deviation of the des[0][0] of back from that of b, both dense; des is regenerated through
// the adjoint tensor, not a plain transpose.
double des_dev(const RenormBlock& b, const RenormBlock& back) {
    const DenseMatrix d0 = b.des[0][0].to_dense(b.secs, b.dim(), b.secs, b.dim());
    const DenseMatrix d1 = back.des[0][0].to_dense(back.secs, back.dim(), back.secs, back.dim());
    double w = 0.0;
    for (std::size_t i = 0; i < d0.data().size(); ++i)
        w = std::fmax(w, std::fabs(d0.data()[i] - d1.data()[i]));
    return w;
}

} // namespace

TEST_CASE("the SU(2) session keeps its state through the measurements, project and restart") {
    const FCIDUMP fd = h4();
    Session sess(fd, fd.nelec, 0, su2_opts());
    const double e = sess.compute(64, 2);
    CHECK_THAT(e, WithinAbs(efci, 1e-9));
    CHECK(sess.has_mps());

    // the state through its uncoupled member: the U(1) ground state, in the right gauge here
    U1Reference u1(fd);
    const state::Gauge g_compute = check_against_u1(sess, u1.session, fd, "after compute");

    // observables and RDMs of the retained state, through the uncoupled passes
    const double s2 = sess.measure_s2();
    const RdmResults& r = sess.rdms();
    double tr = 0.0, erec = fd.ecore;
    const Integrals ints{&fd};
    const int K = fd.norb;
    for (int p = 0; p < K; ++p) {
        tr += r.dm1a[static_cast<std::size_t>(p) * K + p] + r.dm1b[static_cast<std::size_t>(p) * K + p];
        for (int q = 0; q < K; ++q)
            erec += ints.h(p, q)
                    * (r.dm1a[static_cast<std::size_t>(q) * K + p] + r.dm1b[static_cast<std::size_t>(q) * K + p]);
    }
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            for (int rr = 0; rr < K; ++rr)
                for (int s = 0; s < K; ++s) {
                    const std::size_t i = ((static_cast<std::size_t>(p) * K + q) * K + rr) * K + s;
                    erec += 0.5 * ints.v(p, q, rr, s) * (r.dm2aa[i] + r.dm2bb[i] + 2.0 * r.dm2ab[i]);
                }
    CAPTURE(s2, tr, erec);
    CHECK(std::fabs(s2) < 1e-9);
    CHECK_THAT(tr, WithinAbs(fd.nelec, 1e-8));
    CHECK_THAT(erec, WithinAbs(e, 1e-7));
    CHECK(static_cast<int>(sess.orbital_entropy().size()) == K);
    // the two-orbital mutual information of the uncoupled member is the U(1) state's
    {
        const std::vector<double> a = sess.mutual_information(), b = u1.session.mutual_information();
        double d = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
            d = std::fmax(d, std::fabs(a[i] - b[i]));
        CAPTURE(d);
        CHECK((a.size() == b.size() && d < 5e-6));
    }
    // the measurement pass ends forward: the other gauge
    CHECK(check_against_u1(sess, u1.session, fd, "after the measurements") != g_compute);

    // project: re-optimize at a smaller multiplet count, then back up
    const double ep = sess.project(3, 3);
    CAPTURE(ep, sess.discarded_weight());
    CHECK(ep >= efci - 1e-10);
    CHECK_THAT(sess.project(64, 3), WithinAbs(efci, 1e-9));

    // restart on rotated integrals: the exact energy is invariant, so the chain is a legal trial
    CHECK_THAT(sess.restart(rotate(fd, 0.3), 64, 3), WithinAbs(efci, 1e-9));

    // the exported chain is an SU(2) one: a new spin-adapted session starts from it, a U(1) one
    // refuses it
    const state::Mps iso = sess.export_isometries();
    CHECK((iso.sym == SymMode::SU2 && !iso.has_centre()));
    Session fresh(rotate(fd, 0.3), fd.nelec, 0, su2_opts());
    CHECK_THAT(fresh.trial_mps(iso, 64, 2), WithinAbs(efci, 1e-9));
    CHECK_THROWS_MATCHES((void)u1.session.trial_mps(iso, 64, 1),
                         std::runtime_error,
                         MessageMatches(ContainsSubstring("an SU(2) one, this session is U(1)")));
}

TEST_CASE("the SU(2) session out of core equals the in-core one") {
    const FCIDUMP fd = h4();
    // the in-core run: compute, the observables and RDMs, a projection down
    Session sess(fd, fd.nelec, 0, su2_opts());
    const double e = sess.compute(64, 2);
    const double s2 = sess.measure_s2();
    const RdmResults r = sess.rdms();
    const double ep = sess.project(3, 3);

    // the same with the chain paged to scratch, and a projection back up
    RunOptions g = su2_opts();
    g.ooc = true;
    Session oo(fd, fd.nelec, 0, g);
    CHECK_THAT(oo.compute(64, 2), WithinAbs(e, 1e-9));
    CHECK_THAT(oo.measure_s2(), WithinAbs(s2, 1e-9));
    const RdmResults& ro = oo.rdms();
    double dr = 0.0;
    for (std::size_t i = 0; i < r.dm1a.size(); ++i)
        dr = std::fmax(dr, std::fabs(ro.dm1a[i] - r.dm1a[i]));
    CAPTURE(dr);
    CHECK(dr < 1e-8);
    CHECK_THAT(oo.project(3, 3), WithinAbs(ep, 1e-9));
    CHECK_THAT(oo.project(64, 3), WithinAbs(efci, 1e-9));
    U1Reference u1(fd);
    (void)check_against_u1(oo, u1.session, fd, "out of core");
}

TEST_CASE("the serializer refuses a block written in the other symmetry mode") {
    const FCIDUMP fd = h4();
    const Integrals ints{&fd};
    const RenormBlock b = init_renorm_block(su2, 0, ints, {1, 2, 3});
    std::stringstream ss;
    write_renorm_block(ss, b, SymMode::SU2);
    const std::string bytes = ss.str();
    {
        std::stringstream in(bytes);
        const RenormBlock back = read_renorm_block(in, SymMode::SU2);
        CHECK(back.dim() == b.dim());
        CHECK(back.secs.size() == b.secs.size());
        CHECK(des_dev(b, back) == 0.0);
    }
    std::stringstream in2(bytes);
    CHECK_THROWS_MATCHES((void)read_renorm_block(in2, SymMode::U1),
                         std::runtime_error,
                         MessageMatches(ContainsSubstring("different symmetry mode")));
}

TEST_CASE("the out-of-core workers give the SU(2) block back") {
    // saves and prefetches on the worker threads, in the pager's mode
    const FCIDUMP fd = h4();
    const Integrals ints{&fd};
    const RenormBlock b = init_renorm_block(su2, 0, ints, {1, 2, 3});
    BlockPager pager(std::filesystem::temp_directory_path().string(), SymMode::SU2);
    AsyncOoc ooc(pager);
    ooc.save('L', 0, b);
    ooc.wait_saved('L', 0);
    const RenormBlock early = ooc.ensure('L', 0);
    {
        ooc.save('L', 1, b);
        ooc.wait_saved('L', 1);
        ooc.prefetch('L', 0);
        (void)ooc.ensure('L', 0);
    }
    const RenormBlock late = ooc.ensure('L', 1);
    ooc.prefetch('L', 1);
    const RenormBlock during = ooc.ensure('L', 1);
    CHECK(des_dev(b, early) == 0.0);
    CHECK(des_dev(b, late) == 0.0);
    CHECK(des_dev(b, during) == 0.0);
}
