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

// Gate: a full SU(2) two-site sweep reproduces the exact energies. H4/STO-3G: the
// lossless sweep equals FCI for the singlet and matches the U(1) engine's lossless run for the
// singlet and the triplet; truncated sweeps are variational and improve with the multiplet count.
// Li CAS(5,3): the lossless SU(2) sweep equals the U(1) engine's lossless sweep on the same
// integrals for the doublet ground state. A lossless production sweep is exact at every bond of the
// last sweep, on either layout of the two-index terms (the normal pairs on the shorter half). On a
// device, out of core, the A/B host offload leaves every energy unchanged to the bit.
// Above one rank (the multi-rank gates) every rank runs every case; the energies are rank 0's.

#include <algorithm>
#include <cmath>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "compop/backend/gpu_runtime.hpp" // gpu_available
#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/util/config.hpp"
#include "test_support.hpp"

using namespace compop;
using Catch::Matchers::WithinAbs;

namespace {

constexpr double efci = exa_dmrg_test::fci_h4_sto3g;

FCIDUMP h4() {
    return read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
}

FCIDUMP li() {
    return read_fcidump(exa_dmrg_test::data_file("li_def2svp_cas53.fcidump"));
}

RunOptions u1_opts() {
    RunOptions o;
    o.n_threads = 1;
    return o;
}

RunOptions su2_opts() {
    RunOptions o = u1_opts();
    o.sym = SymMode::SU2;
    return o;
}

// An SU(2) run through run_dmrg, with the test modes `t`.
RunResult su2_run(const FCIDUMP& fd, int n_elec, int two_s, int M, int n_sweeps, SweepTestOptions* t = nullptr) {
    return run_dmrg(fd, n_elec, two_s, M, n_sweeps, su2_opts(), nullptr, nullptr, t);
}

// The dense reference sweep: every bond's Hamiltonian assembled and diagonalized densely, after a
// lossless warm-up.
RunResult su2_dense(const FCIDUMP& fd, int n_elec, int two_s, int M, int n_sweeps) {
    SweepTestOptions t;
    t.dense_solve = true;
    t.lossless_warmup = true;
    return su2_run(fd, n_elec, two_s, M, n_sweeps, &t);
}

// The production sweep with the energy of every transported guess checked.
RunResult su2_checked(const FCIDUMP& fd, int n_elec, int two_s, int M, int n_sweeps, double& prediction_error) {
    SweepTestOptions t;
    t.check_prediction = true;
    const RunResult r = su2_run(fd, n_elec, two_s, M, n_sweeps, &t);
    prediction_error = t.prediction_error;
    return r;
}

// A device run out of core with the A/B host offload on equals the same run with it off, every bond
// energy to the bit: the offload only moves the A/B between the host, the pager and the device.
// Returns the offload run.
RunResult offload_same(const FCIDUMP& fd, int n_elec, int two_s, int M, int warmup_bond, const char* what) {
    INFO(what);
    RunOptions o = su2_opts();
    o.gpu = true;
    o.ooc = true;
    o.warmup_bond = warmup_bond;
    o.cfg.ab_offload = 0;
    const RunResult off = run_dmrg(fd, n_elec, two_s, M, 2, o);
    o.cfg.ab_offload = 1;
    const RunResult on = run_dmrg(fd, n_elec, two_s, M, 2, o);
    CHECK(on.energy == off.energy);
    CHECK(on.last_bond_energies == off.last_bond_energies);
    return on;
}

// The largest deviation of a bond energy of the last sweep from `ref`.
double bond_deviation(const RunResult& r, double ref) {
    CHECK(!r.last_bond_energies.empty());
    double w = 0.0;
    for (double e : r.last_bond_energies)
        w = std::fmax(w, std::fabs(e - ref));
    return w;
}

// The lossless U(1) energy of Li CAS(5,3).
double li_u1(const FCIDUMP& fd) {
    return run_dmrg(fd, fd.nelec, fd.ms2, 256, 2, u1_opts()).energy;
}

} // namespace

TEST_CASE("the lossless SU(2) sweep of the H4 singlet equals FCI") {
    // 16 multiplets >= every block
    const RunResult s0 = su2_dense(h4(), 4, 0, 64, 2);
    CAPTURE(s0.discarded);
    CHECK_THAT(s0.energy, WithinAbs(efci, 1e-9));
    CHECK(s0.discarded < 1e-12);
}

TEST_CASE("the lossless SU(2) sweep of the H4 triplet equals the U(1) one") {
    // SU(2) 2S = 2 vs the U(1) engine with 2Sz = 2
    const FCIDUMP fd = h4();
    const double u1_t = run_dmrg(fd, 4, 2, 64, 2, u1_opts()).energy;
    CHECK_THAT(su2_dense(fd, 4, 2, 64, 2).energy, WithinAbs(u1_t, 1e-9));
}

TEST_CASE("the SU(2) production sweep of the H4 singlet is exact at every bond") {
    // Davidson, truncated warm-up and the transported guesses, at lossless M
    const RunResult r0 = run_dmrg(h4(), 4, 0, 64, 2, su2_opts());
    CHECK_THAT(r0.energy, WithinAbs(efci, 1e-9));
    CHECK(bond_deviation(r0, efci) < 1e-10);
}

TEST_CASE("the SU(2) production sweep of an H4 quartet equals the U(1) one at every bond") {
    // 3 electrons, 2S = 3, against the U(1) engine at 2Sz = 3
    const FCIDUMP fd = h4();
    const double u1_q = run_dmrg(fd, 3, 3, 64, 2, u1_opts()).energy;
    const RunResult rq = run_dmrg(fd, 3, 3, 64, 2, su2_opts());
    CHECK_THAT(rq.energy, WithinAbs(u1_q, 1e-9));
    CHECK(bond_deviation(rq, u1_q) < 1e-10);
}

TEST_CASE("the transported guesses of the lossless SU(2) sweep of H4 are exact") {
    double perr = 0.0;
    const RunResult pr = su2_checked(h4(), 4, 0, 64, 2, perr);
    CAPTURE(perr);
    CHECK_THAT(pr.energy, WithinAbs(efci, 1e-9));
    CHECK(perr < 1e-9);
}

TEST_CASE("the device bond solve gives the host energies of the SU(2) sweep", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    // the spin-adapted plan run by the Abelian executor, truncated as well as lossless
    const FCIDUMP fd = h4();
    const int M = GENERATE(8, 64);
    CAPTURE(M);
    const double ecpu = run_dmrg(fd, 4, 0, M, 2, su2_opts()).energy;
    RunOptions gp = su2_opts();
    gp.gpu = true;
    CHECK_THAT(run_dmrg(fd, 4, 0, M, 2, gp).energy, WithinAbs(ecpu, 1e-9));
}

TEST_CASE("the device route of the SU(2) sweep of H4 is exact at every bond", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    // the complementary operators formed on the device
    const FCIDUMP fd = h4();
    RunOptions gp = su2_opts();
    gp.gpu = true;
    const RunResult d0 = run_dmrg(fd, 4, 0, 64, 2, gp);
    const double u1_q = run_dmrg(fd, 3, 3, 64, 2, u1_opts()).energy;
    const RunResult dq = run_dmrg(fd, 3, 3, 64, 2, gp);
    CHECK(bond_deviation(d0, efci) < 1e-10);
    CHECK(bond_deviation(dq, u1_q) < 1e-10);
    CHECK(bond_deviation(offload_same(fd, 4, 0, 64, 0, "H4 S=0"), efci) < 1e-10);
    CHECK(bond_deviation(offload_same(fd, 3, 3, 64, 0, "H4 3e S=3/2"), u1_q) < 1e-10);
}

// Li CAS(5,3): five orbitals, so the interior blocks are truncated and reused.

TEST_CASE("the lossless SU(2) sweep of Li equals the U(1) one") {
    const FCIDUMP fd = li();
    const double u1 = li_u1(fd);
    CAPTURE(fd.ms2);
    CHECK_THAT(su2_dense(fd, fd.nelec, fd.ms2, 256, 2).energy, WithinAbs(u1, 1e-9));
}

TEST_CASE("the lossless SU(2) production sweep of Li is exact at every bond") {
    const FCIDUMP fd = li();
    const double u1 = li_u1(fd);
    double perr = 0.0;
    const RunResult pr = su2_checked(fd, fd.nelec, fd.ms2, 256, 2, perr);
    CAPTURE(perr);
    CHECK_THAT(pr.energy, WithinAbs(u1, 1e-9));
    CHECK(bond_deviation(pr, u1) < 1e-10);
    CHECK(perr < 1e-9);
}

TEST_CASE("the lossless device SU(2) sweep of Li is exact at every bond", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    const FCIDUMP fd = li();
    const double u1 = li_u1(fd);
    RunOptions gp = su2_opts();
    gp.gpu = true;
    CHECK(bond_deviation(run_dmrg(fd, fd.nelec, fd.ms2, 256, 2, gp), u1) < 1e-10);
    CHECK(bond_deviation(offload_same(fd, fd.nelec, fd.ms2, 256, 0, "Li lossless"), u1) < 1e-10);
    offload_same(fd, fd.nelec, fd.ms2, 4, 4, "Li M=4"); // a truncated warm-up seeds from the block H
}

TEST_CASE("truncated SU(2) production sweeps of Li are variational and monotone in M") {
    // with a truncated warm-up; M = 10 (the two-orbital blocks' multiplet count) is lossless
    const FCIDUMP fd = li();
    const double u1 = li_u1(fd);
    double prev = 1e9;
    for (const int M : {2, 4, 10}) {
        RunOptions su2 = su2_opts();
        su2.warmup_bond = M;
        const double e = run_dmrg(fd, fd.nelec, fd.ms2, M, 4, su2).energy;
        CAPTURE(M, e, e - u1);
        CHECK(e >= u1 - 1e-10);
        CHECK(e <= prev + 1e-10);
        prev = e;
    }
    CHECK_THAT(prev, WithinAbs(u1, 1e-8));
}

TEST_CASE("truncated dense SU(2) sweeps of Li are variational at their worst bond") {
    // The sweep minimum can sit on a bond whose cut the truncation leaves exact (a weakly
    // correlated state), so the truncation's effect is read off the WORST bond of the last
    // sweep: above the exact energy at M = 2, exact again at the lossless M = 10.
    const FCIDUMP fd = li();
    const double u1 = li_u1(fd);
    double prev = 1e9, prev_worst = 1e9;
    for (const int M : {2, 3, 5, 10}) {
        const RunResult r = su2_dense(fd, fd.nelec, fd.ms2, M, 4);
        CHECK(!r.last_bond_energies.empty());
        const double worst_bond = r.last_bond_energies.empty()
                                      ? r.energy
                                      : *std::max_element(r.last_bond_energies.begin(), r.last_bond_energies.end());
        CAPTURE(M, r.energy, r.energy - u1, worst_bond - u1, r.discarded);
        CHECK(r.energy >= u1 - 1e-10);
        CHECK(r.energy <= prev + 1e-10);
        CHECK(worst_bond <= prev_worst + 1e-10);
        if (M == 2)
            CHECK(worst_bond > u1 + 1e-6); // the truncation is real and variational
        prev = r.energy;
        prev_worst = worst_bond;
    }
    CHECK_THAT(prev, WithinAbs(u1, 1e-9));
    CHECK_THAT(prev_worst, WithinAbs(u1, 1e-9));
}

TEST_CASE("the truncated SU(2) sweep of N2 converges to the U(1) energy", "[.][n2]") {
    // Hidden: no registration ran it. The SU(2) production sweep at M multiplets against the U(1)
    // engine at a large state count: variational, monotone in M, and converging to the U(1) energy.
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("n2_sto3g.fcidump"));
    const double u1 = run_dmrg(fd, fd.nelec, fd.ms2, 200, 4, u1_opts()).energy;
    double prev = 1e9;
    for (const int M : {10, 20, 40}) {
        RunOptions su2 = su2_opts();
        su2.warmup_bond = M;
        const RunResult r = run_dmrg(fd, fd.nelec, fd.ms2, M, 4, su2);
        CAPTURE(M, r.energy, r.energy - u1, r.discarded);
        CHECK(r.energy >= u1 - 1e-6);
        CHECK(r.energy <= prev + 1e-10);
        prev = r.energy;
    }
    CHECK(prev - u1 < 1e-3);
}
