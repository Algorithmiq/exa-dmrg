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

// Reduced density matrices and the run-end observables in SU(2) mode. The spin-adapted objects are UNCOUPLED to the
// Abelian representation at the measurement bond (Wigner-Eckart; the M = S component of the state) and the U(1)
// engine's RDM pass runs on them unchanged. Gates: the uncoupled two-orbital block equals the explicit U(1) operators
// in the coupled basis element by element; the SU(2) RDMs of H4 (S = 0) and Li CAS(5,3) (S = ½) equal the U(1) engine's
// own RDMs of the same states at lossless bond dimension; traces and the energy reconstruction hold. ⟨S²⟩ and the
// single-orbital entropies come out of the same uncoupled pass: ⟨S²⟩ must equal S(S+1) of the target label exactly (the
// evaluation is what makes that a check on the retained state) and the entropies must equal the U(1) engine's.

#include <cmath>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "compop/api/session.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/core/explicit_su2.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/measure/rdm12.hpp"
#include "compop/measure/spin_entropy.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/state/uncouple_su2.hpp"
#include "compop/sweep/driver.hpp"
#include "test_support.hpp"

using namespace compop;
using Catch::Matchers::WithinAbs;

namespace {

const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);

double maxabs(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        m = std::fmax(m, std::fabs(a[i] - b[i]));
    return m;
}

// A state of a fixture: its spin and the multiplet count that makes the sweep lossless.
struct Target {
    std::string fixture;
    int two_s;
    int M;
};

struct Su2Rdms {
    double energy;
    RdmResults rdm;
};

RunOptions one_thread() {
    RunOptions o;
    o.n_threads = 1;
    return o;
}

// The spin-adapted session and its measurement sweep: the RDMs of the M = S component.
Su2Rdms su2_rdms(const FCIDUMP& fd, const Target& t, bool gpu) {
    RunOptions so = one_thread();
    so.sym = SymMode::SU2;
    so.gpu = gpu;
    Session s(fd, fd.nelec, t.two_s, so);
    const double e = s.compute(t.M, 2);
    return Su2Rdms{e, s.rdms()};
}

} // namespace

// The uncoupled lossless {0,1} block vs Uᵀ O U of the explicit U(1) operators (U = the coupled
// basis), rows/columns permuted to the uncoupled (N, 2M)-sorted layout.
TEST_CASE("the uncoupled two-orbital block equals the explicit U(1) operators") {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    const Integrals ints{&fd};
    RenormBlock Y;
    SU2Basis b;
    {
        const RenormBlock X = init_renorm_block(su2, 0, ints, {1, 2, 3});
        const CoupledBasis cb = couple(su2, X.secs, X.dim(), true);
        Y = grow_su2(X, 1, ints, {2, 3}, blockc_identity_su2(cb, X.secs), true, true);
        b = explicit_su2_basis(2);
    }
    const RenormBlock Yu = [&] { return uncouple_block(Y); }();
    REQUIRE(Yu.dim() == 16);
    // column k of U carries (N, 2S, 2M, mult); the uncoupled state of that column: its (N, 2M)
    // sector run for (SU(2) sector of (N,2S), 2M) + the multiplet's position in its sector.
    // The grown block's sector order equals the explicit coupling order for a system-side
    // growth of a single orbital, so the multiplet index inside a sector is the coupling index.
    std::vector<int> perm(16, -1); // explicit column → uncoupled state
    {
        const UncoupledLayout L = uncoupled_layout(Y.secs);
        std::map<std::pair<int, int>, int> pos_in_sec; // mult → position (per sector), by order
        std::vector<int> count(Y.secs.size(), 0);
        std::map<int, int> mult_pos, mult_sec;
        for (int c = 0; c < 16; ++c) {
            const SU2Multiplet& mu = b.mults[static_cast<std::size_t>(b.mult_of_col[static_cast<std::size_t>(c)])];
            const int mid = b.mult_of_col[static_cast<std::size_t>(c)];
            int sec = -1;
            for (int s = 0; s < static_cast<int>(Y.secs.size()); ++s)
                if (Y.secs[static_cast<std::size_t>(s)].q == SZ{mu.n, mu.two_s})
                    sec = s;
            REQUIRE(sec >= 0);
            if (!mult_pos.count(mid)) {
                mult_pos[mid] = count[static_cast<std::size_t>(sec)]++;
                mult_sec[mid] = sec;
            }
            perm[static_cast<std::size_t>(c)] =
                L.run.at({sec, b.two_m_of_col[static_cast<std::size_t>(c)]}) + mult_pos[mid];
        }
    }
    const ExplicitBlock ex = build_explicit_block({0, 1});
    auto in_coupled = [&](const DenseMatrix& O) { // Uᵀ O U, permuted to the uncoupled layout
        const DenseMatrix c = matmul(transpose(b.u), matmul(O, b.u));
        DenseMatrix p(16, 16, 0.0);
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 16; ++j)
                p(perm[static_cast<std::size_t>(i)], perm[static_cast<std::size_t>(j)]) = c(i, j);
        return p;
    };
    double worst = 0.0;
    for (int i = 0; i < 2; ++i)
        for (int s = 0; s < 2; ++s) {
            const DenseMatrix got = Yu.cre[static_cast<std::size_t>(i)][s].to_dense(Yu.secs, 16, Yu.secs, 16);
            const DenseMatrix want = in_coupled(ex.cre[static_cast<std::size_t>(i)][s]);
            for (std::size_t e = 0; e < got.data().size(); ++e)
                worst = std::fmax(worst, std::fabs(got.data()[e] - want.data()[e]));
        }
    for (int gi = 0; gi < 2; ++gi)
        for (int gj = 0; gj < 2; ++gj)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    if (gi * 2 + s < gj * 2 + t) {
                        const DenseMatrix got = Yu.A.at({gi, gj, s, t});
                        const DenseMatrix want = in_coupled(matmul(ex.cre[gi][s], ex.cre[gj][t]));
                        for (std::size_t e = 0; e < got.data().size(); ++e)
                            worst = std::fmax(worst, std::fabs(got.data()[e] - want.data()[e]));
                    }
                    if (gi * 2 + s <= gj * 2 + t) {
                        const DenseMatrix got = Yu.B.at({gi, gj, s, t});
                        const DenseMatrix want = in_coupled(matmul(ex.cre[gi][s], ex.des[gj][t]));
                        for (std::size_t e = 0; e < got.data().size(); ++e)
                            worst = std::fmax(worst, std::fabs(got.data()[e] - want.data()[e]));
                    }
                }
    CAPTURE(worst);
    CHECK(worst < 1e-12);
}

TEST_CASE("the SU(2) RDMs equal the U(1) engine's") {
    // H4 S = 0 and Li CAS(5,3) S = 1/2 (the MS2 of its FCIDUMP)
    const Target t = GENERATE(values<Target>({{"h4_sto3g.fcidump", 0, 64}, {"li_def2svp_cas53.fcidump", 1, 256}}));
    CAPTURE(t.fixture, t.two_s);
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file(t.fixture));
    Session sess(fd, fd.nelec, t.two_s, one_thread());
    const double e1 = sess.compute(t.M, 4);
    const RdmResults& r1 = sess.rdms();
    const Su2Rdms r2 = su2_rdms(fd, t, false);
    CHECK(r2.rdm.valid());
    const int K = fd.norb;
    const double d1a = maxabs(r1.dm1a, r2.rdm.dm1a), d1b = maxabs(r1.dm1b, r2.rdm.dm1b);
    const double d2aa = maxabs(r1.dm2aa, r2.rdm.dm2aa), d2ab = maxabs(r1.dm2ab, r2.rdm.dm2ab),
                 d2bb = maxabs(r1.dm2bb, r2.rdm.dm2bb);
    // traces and the energy reconstruction from the SU(2) arrays
    double tra = 0.0, trb = 0.0, e_rec = fd.ecore;
    const Integrals ints{&fd};
    for (int p = 0; p < K; ++p) {
        tra += r2.rdm.dm1a[static_cast<std::size_t>(p) * K + p];
        trb += r2.rdm.dm1b[static_cast<std::size_t>(p) * K + p];
        for (int q = 0; q < K; ++q)
            e_rec +=
                ints.h(p, q)
                * (r2.rdm.dm1a[static_cast<std::size_t>(q) * K + p] + r2.rdm.dm1b[static_cast<std::size_t>(q) * K + p]);
    }
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            for (int r = 0; r < K; ++r)
                for (int s = 0; s < K; ++s) {
                    const std::size_t i = ((static_cast<std::size_t>(p) * K + q) * K + r) * K + s;
                    const double g = r2.rdm.dm2aa[i] + r2.rdm.dm2bb[i] + 2.0 * r2.rdm.dm2ab[i];
                    e_rec += 0.5 * ints.v(p, q, r, s) * g;
                }
    CAPTURE(e1, r2.energy, e_rec, tra, trb, d1a, d1b, d2aa, d2ab, d2bb);
    CHECK_THAT(e1, WithinAbs(r2.energy, 1e-9));
    CHECK_THAT(e_rec, WithinAbs(r2.energy, 1e-7));
    CHECK_THAT(tra + trb, WithinAbs(fd.nelec, 1e-8));
    CHECK_THAT(tra - trb, WithinAbs(t.two_s, 1e-8));
    // both sides converge to the default residual threshold (1e-6); the arrays agree to a few times that
    CHECK((d1a < 5e-6 && d1b < 5e-6 && d2aa < 5e-6 && d2ab < 5e-6 && d2bb < 5e-6));
}

TEST_CASE("the SU(2) RDMs on the device equal the host ones", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    // the bond solve, the grow and the grouped sandwich on the device (a device session's measurement sweep)
    const Target t = GENERATE(values<Target>({{"h4_sto3g.fcidump", 0, 64}, {"li_def2svp_cas53.fcidump", 1, 256}}));
    CAPTURE(t.fixture, t.two_s);
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file(t.fixture));
    const Su2Rdms r2 = su2_rdms(fd, t, false);
    const Su2Rdms rg = su2_rdms(fd, t, true);
    CHECK(rg.rdm.valid());
    const double g1 = std::fmax(maxabs(rg.rdm.dm1a, r2.rdm.dm1a), maxabs(rg.rdm.dm1b, r2.rdm.dm1b));
    const double g2 = std::fmax(maxabs(rg.rdm.dm2aa, r2.rdm.dm2aa),
                                std::fmax(maxabs(rg.rdm.dm2ab, r2.rdm.dm2ab), maxabs(rg.rdm.dm2bb, r2.rdm.dm2bb)));
    CAPTURE(g1, g2);
    CHECK_THAT(rg.energy, WithinAbs(r2.energy, 1e-9));
    // the two runs converge the same state to the Davidson tolerance; the RDMs are first order
    // in the state, the energy second order — the same margin as the host-vs-U(1) comparison
    CHECK((g1 < 1e-7 && g2 < 1e-7));
}

TEST_CASE("<S^2> and the orbital entropies of the SU(2) state equal the U(1) engine's") {
    // H4 S = 0 and S = 1, Li CAS(5,3) S = 1/2
    const Target t = GENERATE(values<Target>(
        {{"h4_sto3g.fcidump", 0, 64}, {"h4_sto3g.fcidump", 2, 64}, {"li_def2svp_cas53.fcidump", 1, 256}}));
    CAPTURE(t.fixture, t.two_s);
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file(t.fixture));
    Session sess(fd, fd.nelec, t.two_s, one_thread());
    sess.compute(t.M, 4);
    const double s2_u1 = sess.measure_s2();
    const std::vector<double> ent_u1 = sess.orbital_entropy(), sent_u1 = sess.spin_orbital_entropy();
    // the spin-adapted session's measurement sweep hands every bond's Abelian view to the
    // observables
    RunOptions so = one_thread();
    so.sym = SymMode::SU2;
    Session su2s(fd, fd.nelec, t.two_s, so);
    su2s.compute(t.M, 2);
    Measurements r;
    r.s2 = su2s.measure_s2();
    r.orbital_entropy = su2s.orbital_entropy();
    r.spin_orbital_entropy = su2s.spin_orbital_entropy();
    const double S = 0.5 * t.two_s;
    double de = 0.0, dse = 0.0;
    for (int i = 0; i < fd.norb; ++i)
        de = std::fmax(de,
                       std::fabs(r.orbital_entropy[static_cast<std::size_t>(i)] - ent_u1[static_cast<std::size_t>(i)]));
    for (std::size_t i = 0; i < r.spin_orbital_entropy.size(); ++i)
        dse = std::fmax(dse, std::fabs(r.spin_orbital_entropy[i] - sent_u1[i]));
    CAPTURE(r.s2, s2_u1, de, dse);
    CHECK_THAT(r.s2, WithinAbs(S * (S + 1.0), 1e-9)); // the label IS the spin: the evaluation is the check
    CHECK_THAT(r.s2, WithinAbs(s2_u1, 1e-7));
    CHECK((de < 5e-6 && dse < 5e-6));
}
