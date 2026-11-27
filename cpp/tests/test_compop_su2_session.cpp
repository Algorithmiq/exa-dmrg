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
#include <cstdio>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "compop/api/session.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/state/mps.hpp"
#include "compop/store/async_ooc.hpp"
#include "compop/store/block_pager.hpp"
#include "compop/store/serialize.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {
const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
} // namespace

namespace {

bool refuses(const std::function<void()>& f, const char* needle) {
    try {
        f();
    }
    catch (const std::runtime_error& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

RunOptions su2_opts() {
    RunOptions o;
    o.n_threads = 1;
    o.sym = SymMode::SU2;
    return o;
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

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s h4.fcidump E_fci\n", argv[0]);
        return 1;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const double efci = std::atof(argv[2]);

    Session sess(fd, fd.nelec, 0, su2_opts());
    const double e = sess.compute(64, 2);
    std::printf("  session compute (SU(2), lossless): %.10f\n", e);
    CHECK_CLOSE(e, efci, 1e-9);
    CHECK(sess.has_mps());

    // the state through its uncoupled member: the U(1) ground state, in the right gauge here
    RunOptions uo;
    uo.n_threads = 1;
    Session u1(fd, fd.nelec, 0, uo);
    CHECK_CLOSE(u1.compute(64, 2), efci, 1e-9);
    const auto against_u1 = [&](Session& s, const char* when) {
        const state::Mps x = s.export_state();
        state::validate(x);
        const double self = s.overlap(s.chain(), s.chain(), 0);
        const double ov = s.overlap(s.chain(), u1.chain(), 0);
        const double ox = s.overlap(state::to_chain(std::make_shared<const state::Mps>(x)), u1.chain(), 0);
        std::printf("  %s: export %s gauge, U(1) labels %s, target (%d, %d)  <a|a> %.15f  |<su2|u1>| %.15f\n",
                    when,
                    state::gauge_name(x.gauge),
                    x.sym == SymMode::U1 ? "yes" : "no",
                    x.target.n,
                    x.target.two_sz,
                    self,
                    std::fabs(ov));
        CHECK(x.sym == SymMode::U1 && x.target == SZ(fd.nelec, 0));
        CHECK_CLOSE(self, 1.0, 1e-10);
        CHECK(std::fabs(ov) >= 1.0 - 1e-10);
        CHECK_CLOSE(ox, ov, 1e-14);
        return x.gauge;
    };
    const state::Gauge g_compute = against_u1(sess, "after compute");

    // observables and RDMs of the retained state, through the uncoupled passes
    const double s2 = sess.measure_s2();
    const RdmResults r = sess.rdms(); // a copy: the session drops its RDMs on project()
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
    std::printf("  session observables: <S^2> %.2e  tr dm1 %.6f  E from RDMs %.10f\n", s2, tr, erec);
    CHECK(std::fabs(s2) < 1e-9);
    CHECK_CLOSE(tr, fd.nelec, 1e-8);
    CHECK_CLOSE(erec, e, 1e-7);
    CHECK(static_cast<int>(sess.orbital_entropy().size()) == K);
    // the two-orbital mutual information of the uncoupled member is the U(1) state's
    {
        const std::vector<double> a = sess.mutual_information(), b = u1.mutual_information();
        double d = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
            d = std::fmax(d, std::fabs(a[i] - b[i]));
        std::printf("  mutual information against the U(1) state: max |d| %.2e\n", d);
        CHECK(a.size() == b.size() && d < 5e-6);
    }
    // the measurement pass ends forward: the other gauge
    CHECK(against_u1(sess, "after the measurements") != g_compute);

    // project: re-optimize at a smaller multiplet count, then back up
    const double ep = sess.project(3, 3);
    std::printf("  session project M=3: %.10f (+%.2e)  dw %.1e\n", ep, ep - efci, sess.discarded_weight());
    CHECK(ep >= efci - 1e-10);
    const double eu = sess.project(64, 3);
    std::printf("  session project back to lossless: %.10f\n", eu);
    CHECK_CLOSE(eu, efci, 1e-9);

    // restart on rotated integrals: the exact energy is invariant, so the chain is a legal trial
    const double er = sess.restart(rotate(fd, 0.3), 64, 3);
    std::printf("  session restart (rotated integrals): %.10f\n", er);
    CHECK_CLOSE(er, efci, 1e-9);

    // the exported chain is an SU(2) one: a new spin-adapted session starts from it, a U(1) one
    // refuses it
    {
        const state::Mps iso = sess.export_isometries();
        CHECK(iso.sym == SymMode::SU2 && !iso.has_centre());
        Session fresh(rotate(fd, 0.3), fd.nelec, 0, su2_opts());
        const double et = fresh.trial_mps(iso, 64, 2);
        std::printf("  trial_mps from the exported SU(2) chain: %.10f\n", et);
        CHECK_CLOSE(et, efci, 1e-9);
        CHECK(refuses([&] { (void)u1.trial_mps(iso, 64, 1); }, "an SU(2) one, this session is U(1)"));
    }
    // Out of core: the same session contract with the chain paged to scratch — compute, the
    // on-demand observables and RDMs, and a projection down and back up, all equal to the in-core run.
    {
        RunOptions g = su2_opts();
        g.ooc = true;
        Session oo(fd, fd.nelec, 0, g);
        const double eo = oo.compute(64, 2);
        CHECK_CLOSE(eo, e, 1e-9);
        CHECK_CLOSE(oo.measure_s2(), s2, 1e-9);
        const RdmResults& ro = oo.rdms();
        double dr = 0.0;
        for (std::size_t i = 0; i < r.dm1a.size(); ++i)
            dr = std::fmax(dr, std::fabs(ro.dm1a[i] - r.dm1a[i]));
        CHECK(dr < 1e-8);
        const double epo = oo.project(3, 3);
        CHECK_CLOSE(epo, ep, 1e-9);
        CHECK_CLOSE(oo.project(64, 3), efci, 1e-9);
        (void)against_u1(oo, "out of core");
        std::printf("  out of core: compute %.10f  s2 dev %.1e  1-RDM dev %.1e  project(3) %.10f\n",
                    eo,
                    std::fabs(oo.measure_s2() - s2),
                    dr,
                    epo);
    }

    // the serializer carries the mode: a block written in one mode is refused in the other
    {
        const RenormBlock b = init_renorm_block(su2, 0, ints, {1, 2, 3});
        // des is regenerated through the adjoint tensor, not a plain transpose
        const auto des_dev = [&](const RenormBlock& back) {
            const DenseMatrix d0 = b.des[0][0].to_dense(b.secs, b.dim(), b.secs, b.dim());
            const DenseMatrix d1 = back.des[0][0].to_dense(back.secs, back.dim(), back.secs, back.dim());
            double w = 0.0;
            for (std::size_t i = 0; i < d0.data().size(); ++i)
                w = std::fmax(w, std::fabs(d0.data()[i] - d1.data()[i]));
            return w;
        };
        std::stringstream ss;
        write_renorm_block(ss, b, SymMode::SU2);
        const std::string bytes = ss.str();
        {
            std::stringstream in(bytes);
            const RenormBlock back = read_renorm_block(in, SymMode::SU2);
            CHECK(back.dim() == b.dim());
            CHECK(back.secs.size() == b.secs.size());
            const double w = des_dev(back);
            std::printf("  serializer round trip in SU(2) mode: des deviation %.2e\n", w);
            CHECK(w == 0.0);
        }
        std::stringstream in2(bytes);
        CHECK(refuses([&] { (void)read_renorm_block(in2, SymMode::U1); }, "different symmetry mode"));

        // The out-of-core workers write and read in the pager's mode: saves and prefetches on the
        // worker threads give the SU(2) block back.
        {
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
            {
                ooc.prefetch('L', 1);
                const RenormBlock during = ooc.ensure('L', 1);
                const double w = std::fmax(des_dev(early), std::fmax(des_dev(late), des_dev(during)));
                std::printf("  pager round trip on the workers: des deviation %.2e\n", w);
                CHECK(w == 0.0);
            }
        }
    }
    return dmrg_test::summary();
}
