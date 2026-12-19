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

// RDM / mutual-information gate (compop/rdm.hpp via the session): H4/STO-3G at lossless bond
// dimension against independently computed references (pyscf FCI make_rdm12s for the 1-RDM
// anchor; a mode-reordering exact-diagonalization partial trace — verified identical to
// Block2's get_orbital_entropies — for the mutual-information matrix). Structural gates:
// hermiticity, dm2aa antisymmetry, trace sum rules, and the ENERGY RECONSTRUCTION
// E − ecore = Σ h·γ + ½ Σ g·Γ, which exercises every element class at once. H2 gates the
// pure-state identities (the (0,1) pair IS the whole system: S2 = 0, S1_0 = S1_1). Both
// retention paths (in-RAM and OOC) and the project-invalidates-cache semantics are covered.
// Li/def2-SVP CAS(5,3) (open-shell, degenerate p shell, fully lossless) gates the cold-start
// excited-state trap — see the gate's comment below.
#include <algorithm>
#include <cmath>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "compop/api/session.hpp"
#include "compop/core/fcidump.hpp"
#include "test_support.hpp"

using namespace compop;

extern "C" int openblas_get_num_threads(void) __attribute__((weak));

namespace {

double d1(const std::vector<double>& g, int K, int p, int q) {
    return g[static_cast<std::size_t>(p) * K + q];
}
double d2(const std::vector<double>& g, int K, int p, int q, int rr, int s) {
    return g[((static_cast<std::size_t>(p) * K + q) * K + rr) * K + s];
}

// Energy reconstruction: E - ecore = Σ h·(γa+γb)ᵀ + ½ Σ g·Γtot (chemist).
double energy_from_rdms(const FCIDUMP& fd, const RdmResults& r) {
    const int K = fd.norb;
    double erec = fd.ecore;
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            erec += fd.h1e[static_cast<std::size_t>(p) * K + q] * (d1(r.dm1a, K, q, p) + d1(r.dm1b, K, q, p));
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            for (int rr = 0; rr < K; ++rr)
                for (int s = 0; s < K; ++s) {
                    const double g = fd.h2e[((static_cast<std::size_t>(p) * K + q) * K + rr) * K + s];
                    if (g == 0.0)
                        continue;
                    erec += 0.5 * g
                            * (d2(r.dm2aa, K, p, q, rr, s) + d2(r.dm2bb, K, p, q, rr, s) + d2(r.dm2ab, K, p, q, rr, s)
                               + d2(r.dm2ab, K, rr, s, p, q));
                }
    return erec;
}

} // namespace

// In-RAM retention and the on-disk (pager) retention.
TEST_CASE("the lossless H4 RDMs and mutual information match the references") {
    const bool ooc = GENERATE(false, true);
    CAPTURE(ooc);
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    const int K = fd.norb;
    REQUIRE(K == 4);

    // pyscf FCI references for tests/data/h4_sto3g.fcidump (fixed integrals).
    const double kDm1aDiag[4] = {0.98302587, 0.95300065, 0.04949291, 0.01448057};
    // Mode-reordering partial-trace mutual information (== Block2 get_orbital_entropies).
    const double kMi[4][4] = {{0.0, 0.06131035, 0.06902887, 0.06538154},
                              {0.06131035, 0.0, 0.19103629, 0.05862546},
                              {0.06902887, 0.19103629, 0.0, 0.05899123},
                              {0.06538154, 0.05862546, 0.05899123, 0.0}};

    RunOptions so;
    so.ooc = ooc;
    Session sess(fd, fd.nelec, 0, so);
    const double e = sess.compute(64, 4);
    const RdmResults& r = sess.rdms();
    // the BLAS threads are one outside a large LAPACK call, the RDMs' too
    if (openblas_get_num_threads)
        CHECK(openblas_get_num_threads() == 1);
    // 1-RDM: anchor + hermiticity + trace.
    double tra = 0.0, mx = 0.0;
    for (int p = 0; p < K; ++p) {
        tra += d1(r.dm1a, K, p, p);
        mx = std::max(mx, std::fabs(d1(r.dm1a, K, p, p) - kDm1aDiag[p]));
        for (int q = 0; q < K; ++q)
            mx = std::max(mx, std::fabs(d1(r.dm1a, K, p, q) - d1(r.dm1a, K, q, p)));
    }
    CAPTURE(tra, mx);
    CHECK(std::fabs(tra - fd.nelec / 2.0) < 1e-8); // Tr dm1a = Na
    CHECK(mx < 1e-6);                              // dm1a anchor and hermiticity
    // dm2aa antisymmetry: dm2aa[p,q,r,s] = <p† r† s q> = -dm2aa[r,q,p,s].
    double anti = 0.0;
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            for (int rr = 0; rr < K; ++rr)
                for (int s = 0; s < K; ++s)
                    anti = std::max(anti, std::fabs(d2(r.dm2aa, K, p, q, rr, s) + d2(r.dm2aa, K, rr, q, p, s)));
    CAPTURE(anti);
    CHECK(anti < 1e-8);
    // Partial-trace sum rule: Σ_r dm2ab[p,q,r,r] = N_b · dm1a[p,q].
    double ptr = 0.0;
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q) {
            double t = 0.0;
            for (int rr = 0; rr < K; ++rr)
                t += d2(r.dm2ab, K, p, q, rr, rr);
            ptr = std::max(ptr, std::fabs(t - (fd.nelec / 2.0) * d1(r.dm1a, K, p, q)));
        }
    CAPTURE(ptr);
    CHECK(ptr < 1e-7);
    const double erec = energy_from_rdms(fd, r);
    CAPTURE(e, erec);
    CHECK(std::fabs(erec - e) < 1e-8);
    // <S^2> from the RDM contraction with W = 1 (singlet: 0).
    std::vector<double> W(static_cast<std::size_t>(K) * K, 0.0);
    for (int p = 0; p < K; ++p)
        W[static_cast<std::size_t>(p) * K + p] = 1.0;
    const double s2 = sess.measure_s2_ovlp(W);
    CAPTURE(s2);
    CHECK(std::fabs(s2) < 1e-7);
    // Mutual information vs the partial-trace truth (== Block2).
    const std::vector<double> mi = sess.mutual_information();
    REQUIRE(mi.size() == static_cast<std::size_t>(K) * K);
    double dmi = 0.0;
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            dmi = std::max(dmi, std::fabs(mi[static_cast<std::size_t>(p) * K + q] - kMi[p][q]));
    CAPTURE(dmi);
    CHECK(dmi < 1e-6);
    // Spin-orbital MI: symmetric, non-negative, zero diagonal, nonzero somewhere.
    const std::vector<double> ms = sess.mutual_information(/*spin_orbital=*/true);
    const int n2 = 2 * K;
    REQUIRE(ms.size() == static_cast<std::size_t>(n2) * n2);
    double asym = 0.0, mn = 0.0, top = 0.0;
    for (int u = 0; u < n2; ++u)
        for (int v = 0; v < n2; ++v) {
            asym = std::max(
                asym,
                std::fabs(ms[static_cast<std::size_t>(u) * n2 + v] - ms[static_cast<std::size_t>(v) * n2 + u]));
            mn = std::min(mn, ms[static_cast<std::size_t>(u) * n2 + v]);
            top = std::max(top, ms[static_cast<std::size_t>(u) * n2 + v]);
        }
    CAPTURE(asym, mn, top);
    CHECK((asym < 1e-12 && mn > -1e-10 && top > 1e-3));
    sess.cleanup();
}

TEST_CASE("project recomputes the RDMs of the new state") {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    const int K = fd.norb;
    Session sess(fd, fd.nelec, 0, RunOptions{});
    sess.compute(64, 4);
    double n_full = 0.0;
    for (int p = 0; p < K; ++p)
        n_full += sess.rdms().dm1a[static_cast<std::size_t>(p) * K + p];
    sess.project(4, 3); // truncated: the RDMs must be recomputed for the new state
    double t = 0.0;
    for (int p = 0; p < K; ++p)
        t += sess.rdms().dm1a[static_cast<std::size_t>(p) * K + p];
    CAPTURE(n_full, t);
    CHECK(std::fabs(t - n_full) < 1e-6);
    sess.cleanup();
}

// The pair (0,1) is the whole system.
TEST_CASE("the H2 entropies obey the pure-state identities") {
    const FCIDUMP fd2 = read_fcidump(exa_dmrg_test::data_file("h2_sto3g.fcidump"));
    Session sess(fd2, fd2.nelec, 0, RunOptions{});
    sess.compute(16, 3);
    const std::vector<double> s1 = sess.orbital_entropy();
    const std::vector<double> mi = sess.mutual_information();
    REQUIRE(s1.size() >= 2);
    REQUIRE(mi.size() >= 2);
    CAPTURE(s1[0], s1[1], mi[1]);
    // complementary subsystems of a pure state have equal entropy; S2(0,1) = 0
    CHECK(std::fabs(s1[0] - s1[1]) < 1e-9);
    CHECK(std::fabs(mi[1] - 0.5 * (s1[0] + s1[1])) < 1e-9); // I01 = (S1_0 + S1_1) / 2
    sess.cleanup();
}

// Li/def2-SVP CAS(5,3), open shell (2Sz = 1): a fully lossless run (M = 64 covers the whole
// Hilbert space) that guards two failure modes at once: (a) an all-lossless warm-up must still
// produce real isometries — with empty "lossless marker" BlockCs the first sweep has no White
// transport and every bond solves from a cold start; (b) the cold-start Davidson seed must overlap
// the ground state — a poorly seeded solve can converge onto an excited eigenstate that all later
// sweeps reproduce self-consistently. Either way the reported best-bond energy can still be the
// ground state (one lucky bond), so only the measurements expose the wrong retained state: E_rec
// disagrees with E by the excitation energy.
TEST_CASE("the degenerate Li atom converges onto the ground state its RDMs reproduce") {
    const FCIDUMP fd3 = read_fcidump(exa_dmrg_test::data_file("li_def2svp_cas53.fcidump"));
    const double e_fci = -7.425173090475; // pyscf FCI on this fcidump (see tests/data)
    Session sess(fd3, fd3.nelec, fd3.ms2, RunOptions{});
    const double e = sess.compute(64, 8);
    const double erec = energy_from_rdms(fd3, sess.rdms());
    CAPTURE(e, e_fci, erec);
    CHECK(std::fabs(e - e_fci) < 1e-8); // the cold-start excited trap
    CHECK(std::fabs(erec - e) < 1e-8);  // the retained-state identity
    sess.cleanup();
}

// BeH2/6-31G CAS(4,4), closed shell: the sharpest trigger of the retained-state failure class.
// With 4 active orbitals the exact bond-dimension ceiling is 16. Below it (bd = 12) the run
// truncates and stays healthy; at and above it every warm-up step is lossless — precisely the
// regime where a cold-started sweep can lock onto a pure triplet eigenstate (E_rec off by 0.26 Ha
// and <S^2> = 2 on a singlet, for every bd >= 16).
TEST_CASE("BeH2 stays on the singlet ground state on both sides of the lossless ceiling") {
    const int bd = GENERATE(12, 16, 64);
    CAPTURE(bd);
    const FCIDUMP fd4 = read_fcidump(exa_dmrg_test::data_file("beh2_631g_cas44.fcidump"));
    const double e_fci = -15.761755689744; // pyscf FCI on this fcidump (see tests/data)
    Session sess(fd4, fd4.nelec, fd4.ms2, RunOptions{});
    const double e = sess.compute(bd, 8);
    const double erec = energy_from_rdms(fd4, sess.rdms());
    const double s2 = sess.measure_s2();
    CAPTURE(e, e_fci, erec, s2);
    CHECK(std::fabs(e - e_fci) < 1e-8);
    CHECK(std::fabs(erec - e) < 1e-8);
    CHECK(std::fabs(s2) < 1e-7); // the singlet must not read back as a triplet
    sess.cleanup();
}
