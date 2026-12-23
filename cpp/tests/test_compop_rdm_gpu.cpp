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

// RDM gate for the device path (compop/rdm.hpp via the session, gpu + out-of-core + A/B offload):
// the grouped sandwich runs on the GPU and every element is cross-checked against the per-element
// reference evaluation (config rdm_verify), first with the automatic batch budget and then with a
// budget so small that every bond spans many batches — the batch boundaries are where the residual
// accounting has to be right. The sum rules and the energy reconstruction gate the assembled RDMs.
// Last, the RDMs and <S^2> with the measurement's A/B read on the device match host hydration.
// Skips without a CUDA device.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "compop/api/session.hpp"
#include "compop/backend/gpu_runtime.hpp" // gpu_available
#include "compop/core/fcidump.hpp"
#include "test_support.hpp"

using namespace compop;
using Catch::Matchers::WithinAbs;

TEST_CASE("the grouped RDMs on the device match the per-element reference", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    const int K = fd.norb;
    // the automatic batch budget, then 1 MB
    const long batch_mb = GENERATE(0L, 1L);
    CAPTURE(batch_mb);
    RunOptions so;
    so.gpu = true;
    so.ooc = true;
    so.cfg.ab_offload = 1;
    so.cfg.rdm_verify = true;
    so.cfg.rdm_batch_mb = batch_mb;
    Session sess(fd, fd.nelec, 0, so);
    const double e = sess.compute(64, 4);
    const RdmResults& r = sess.rdms();
    auto d1 = [&](const std::vector<double>& g, int p, int q) { return g[static_cast<std::size_t>(p) * K + q]; };
    auto d2 = [&](const std::vector<double>& g, int p, int q, int rr, int s) {
        return g[((static_cast<std::size_t>(p) * K + q) * K + rr) * K + s];
    };
    CHECK(r.verify_max_dev >= 0.0); // the cross-check ran
    CHECK(r.verify_max_dev < 1e-12);
    double tra = 0.0;
    for (int p = 0; p < K; ++p)
        tra += d1(r.dm1a, p, p);
    CHECK_THAT(tra, WithinAbs(fd.nelec / 2.0, 1e-8)); // Tr dm1a = Na
    double mx = 0.0;
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q) {
            double t = 0.0;
            for (int rr = 0; rr < K; ++rr)
                t += d2(r.dm2ab, p, q, rr, rr);
            mx = std::max(mx, std::fabs(t - (fd.nelec / 2.0) * d1(r.dm1a, p, q)));
        }
    CHECK(mx < 1e-7); // the partial trace of dm2ab
    // Energy reconstruction: E - ecore = Σ h·(γa+γb)ᵀ + ½ Σ g·Γtot (chemist).
    double erec = fd.ecore;
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            erec += fd.h1e[static_cast<std::size_t>(p) * K + q] * (d1(r.dm1a, q, p) + d1(r.dm1b, q, p));
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            for (int rr = 0; rr < K; ++rr)
                for (int s = 0; s < K; ++s) {
                    const double g = fd.h2e[((static_cast<std::size_t>(p) * K + q) * K + rr) * K + s];
                    if (g == 0.0)
                        continue;
                    erec += 0.5 * g
                            * (d2(r.dm2aa, p, q, rr, s) + d2(r.dm2bb, p, q, rr, s) + d2(r.dm2ab, p, q, rr, s)
                               + d2(r.dm2ab, rr, s, p, q));
                }
    CHECK_THAT(erec, WithinAbs(e, 1e-8));
}

TEST_CASE("the RDMs and <S^2> do not depend on where the A/B are read", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    // The measurement sweep with its A/B read on the device (the default) against host hydration
    // (meas_ab_device = 0): the same RDMs and <S^2>. A triplet, so <S^2> is not zero.
    RdmResults rr[2];
    double s2[2] = {0.0, 0.0};
    for (int m = 0; m < 2; ++m) {
        RunOptions so;
        so.gpu = true;
        so.ooc = true;
        so.cfg.ab_offload = 1;
        so.cfg.meas_ab_device = m == 0 ? 0 : -1;
        Session sess(fd, fd.nelec, 2, so);
        sess.compute(64, 4);
        rr[m] = sess.rdms();
        s2[m] = sess.measure_s2();
    }
    double dmax = 0.0;
    auto cmp = [&](const std::vector<double>& a, const std::vector<double>& c) {
        if (a.size() != c.size()) {
            dmax = 1.0;
            return;
        }
        for (std::size_t i = 0; i < a.size(); ++i)
            dmax = std::max(dmax, std::fabs(a[i] - c[i]));
    };
    cmp(rr[0].dm1a, rr[1].dm1a);
    cmp(rr[0].dm1b, rr[1].dm1b);
    cmp(rr[0].dm2aa, rr[1].dm2aa);
    cmp(rr[0].dm2ab, rr[1].dm2ab);
    cmp(rr[0].dm2bb, rr[1].dm2bb);
    CHECK(dmax < 1e-12);
    CHECK_THAT(s2[1], WithinAbs(s2[0], 1e-12));
}
