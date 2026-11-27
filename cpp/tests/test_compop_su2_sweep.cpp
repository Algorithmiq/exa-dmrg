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

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "compop/backend/gpu_runtime.hpp" // gpu_available
#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/util/config.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {
const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
} // namespace

namespace {

// An SU(2) run through run_dmrg, with the test modes `t`.
RunResult su2_run(const FCIDUMP& fd, int n_elec, int two_s, int M, int n_sweeps, SweepTestOptions* t = nullptr) {
    RunOptions o;
    o.n_threads = 1;
    o.sym = SymMode::SU2;
    return run_dmrg(fd, n_elec, two_s, M, n_sweeps, o, nullptr, nullptr, t);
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
    RunOptions o;
    o.n_threads = 1;
    o.sym = SymMode::SU2;
    o.gpu = true;
    o.ooc = true;
    o.warmup_bond = warmup_bond;
    o.cfg.ab_offload = 0;
    const RunResult off = run_dmrg(fd, n_elec, two_s, M, 2, o);
    o.cfg.ab_offload = 1;
    const RunResult on = run_dmrg(fd, n_elec, two_s, M, 2, o);
    std::printf("  %s A/B offload: on %.12f  off %.12f  (%s)\n",
                what,
                on.energy,
                off.energy,
                on.energy == off.energy && on.last_bond_energies == off.last_bond_energies ? "bitwise" : "differs");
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

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s h4.fcidump E_fci [li.fcidump]\n", argv[0]);
        return 1;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0); // keep the partial log if a run aborts
    const FCIDUMP h4 = read_fcidump(argv[1]);
    const double efci = std::atof(argv[2]);

    // H4 singlet, lossless (16 multiplets ≥ every block)
    const RunResult s0 = su2_dense(h4, 4, 0, 64, 2);
    std::printf("  H4 S=0 lossless SU(2): %.10f  (FCI %.10f, dw %.1e)\n", s0.energy, efci, s0.discarded);
    CHECK_CLOSE(s0.energy, efci, 1e-9);
    CHECK(s0.discarded < 1e-12);

    // H4 triplet: SU(2) 2S=2 vs the U(1) engine with 2Sz=2, both lossless
    RunOptions o;
    o.n_threads = 1;
    const double u1_t = run_dmrg(h4, 4, 2, 64, 2, o).energy;
    const RunResult s1 = su2_dense(h4, 4, 2, 64, 2);
    std::printf("  H4 S=1 lossless: SU(2) %.10f  U(1) %.10f\n", s1.energy, u1_t);
    CHECK_CLOSE(s1.energy, u1_t, 1e-9);

    // The production path (Davidson, truncated warm-up, F3 prediction) through run_dmrg in
    // SU(2) mode equals the dense reference sweep at lossless M; the transported guesses are exact.
    {
        RunOptions su2 = o;
        su2.sym = SymMode::SU2;
        const RunResult r0 = run_dmrg(h4, 4, 0, 64, 2, su2);
        const double e = r0.energy;
        std::printf("  H4 S=0 production SU(2) sweep: %.10f  worst bond %.2e\n", e, bond_deviation(r0, efci));
        CHECK_CLOSE(e, efci, 1e-9);
        CHECK(bond_deviation(r0, efci) < 1e-10);
        // an odd-electron quartet: 3 electrons, 2S = 3, against the U(1) engine at 2Sz = 3
        const double u1_q = run_dmrg(h4, 3, 3, 64, 2, o).energy;
        const RunResult rq = run_dmrg(h4, 3, 3, 64, 2, su2);
        std::printf("  H4 3e S=3/2 lossless: SU(2) %.10f  U(1) %.10f  worst bond %.2e\n",
                    rq.energy,
                    u1_q,
                    bond_deviation(rq, u1_q));
        CHECK_CLOSE(rq.energy, u1_q, 1e-9);
        CHECK(bond_deviation(rq, u1_q) < 1e-10);
        double perr = 0.0;
        const RunResult pr = su2_checked(h4, 4, 0, 64, 2, perr);
        std::printf("  H4 S=0 lossless: prediction error %.2e\n", perr);
        CHECK_CLOSE(pr.energy, efci, 1e-9);
        CHECK(perr < 1e-9);
    }
    // The device bond solve (the spin-adapted plan run by the Abelian executor) through the whole
    // production sweep: same energies as the host solve, truncated as well as lossless. Skipped
    // without a device.
    if (gpu_available()) {
        RunOptions su2 = o;
        su2.sym = SymMode::SU2;
        for (const int M : {8, 64}) {
            const double ecpu = run_dmrg(h4, 4, 0, M, 2, su2).energy;
            RunOptions gp = su2;
            gp.gpu = true;
            const double egpu = run_dmrg(h4, 4, 0, M, 2, gp).energy;
            std::printf("  H4 S=0 M=%2d: host %.10f  device %.10f\n", M, ecpu, egpu);
            CHECK_CLOSE(egpu, ecpu, 1e-9);
        }
        // the device route (the complementary operators formed on the device) exact at every bond
        RunOptions gp = su2;
        gp.gpu = true;
        const RunResult d0 = run_dmrg(h4, 4, 0, 64, 2, gp);
        const double u1_q = run_dmrg(h4, 3, 3, 64, 2, o).energy;
        const RunResult dq = run_dmrg(h4, 3, 3, 64, 2, gp);
        std::printf("  H4 lossless device: S=0 worst bond %.2e, 3e S=3/2 worst bond %.2e\n",
                    bond_deviation(d0, efci),
                    bond_deviation(dq, u1_q));
        CHECK(bond_deviation(d0, efci) < 1e-10);
        CHECK(bond_deviation(dq, u1_q) < 1e-10);
        CHECK(bond_deviation(offload_same(h4, 4, 0, 64, 0, "H4 S=0"), efci) < 1e-10);
        CHECK(bond_deviation(offload_same(h4, 3, 3, 64, 0, "H4 3e S=3/2"), u1_q) < 1e-10);
    }
    else
        std::printf("  (no device: the device bond solve is not exercised)\n");
    if (argc > 3) {
        // Li CAS(5,3): five orbitals, so the interior blocks are truncated and reused; the lossless
        // SU(2) sweep equals the U(1) engine's; truncated sweeps are variational and monotone in
        // the multiplet count, and M = 10 (the two-orbital blocks' multiplet count) is lossless.
        const FCIDUMP li = read_fcidump(argv[3]);
        const double u1 = run_dmrg(li, li.nelec, li.ms2, 256, 2, o).energy;
        const RunResult s = su2_dense(li, li.nelec, li.ms2, 256, 2);
        std::printf("  Li CAS(5,3) 2S=%d lossless: SU(2) %.10f  U(1) %.10f\n", li.ms2, s.energy, u1);
        CHECK_CLOSE(s.energy, u1, 1e-9);
        double perr = 0.0;
        const RunResult pr = su2_checked(li, li.nelec, li.ms2, 256, 2, perr);
        std::printf("  Li lossless production sweep: %.10f  prediction error %.2e  worst bond %.2e\n",
                    pr.energy,
                    perr,
                    bond_deviation(pr, u1));
        CHECK_CLOSE(pr.energy, u1, 1e-9);
        CHECK(bond_deviation(pr, u1) < 1e-10);
        CHECK(perr < 1e-9);
        if (gpu_available()) {
            RunOptions gp = o;
            gp.sym = SymMode::SU2;
            gp.gpu = true;
            const RunResult d = run_dmrg(li, li.nelec, li.ms2, 256, 2, gp);
            std::printf("  Li lossless device sweep: %.10f  worst bond %.2e\n", d.energy, bond_deviation(d, u1));
            CHECK(bond_deviation(d, u1) < 1e-10);
            CHECK(bond_deviation(offload_same(li, li.nelec, li.ms2, 256, 0, "Li lossless"), u1) < 1e-10);
            offload_same(li, li.nelec, li.ms2, 4, 4, "Li M=4"); // a truncated warm-up seeds from the block H
        }
        // truncated production sweeps with a truncated warm-up: variational and monotone
        double prev2 = 1e9;
        for (const int M : {2, 4, 10}) {
            RunOptions su2 = o;
            su2.sym = SymMode::SU2;
            su2.warmup_bond = M;
            const double e = run_dmrg(li, li.nelec, li.ms2, M, 4, su2).energy;
            std::printf("  Li M=%2d production: %.10f (+%.2e)\n", M, e, e - u1);
            CHECK(e >= u1 - 1e-10);
            CHECK(e <= prev2 + 1e-10);
            prev2 = e;
        }
        CHECK_CLOSE(prev2, u1, 1e-8);
        // The sweep minimum can sit on a bond whose cut the truncation leaves exact (a weakly
        // correlated state), so the truncation's effect is read off the WORST bond of the last
        // sweep: above the exact energy at M = 2, exact again at the lossless M = 10.
        double prev = 1e9, prev_worst = 1e9;
        for (const int M : {2, 3, 5, 10}) {
            const RunResult r = su2_dense(li, li.nelec, li.ms2, M, 4);
            const double worst_bond = *std::max_element(r.last_bond_energies.begin(), r.last_bond_energies.end());
            std::printf("  Li M=%2d multiplets: min %.10f (+%.2e)  worst bond +%.2e  dw %.2e\n",
                        M,
                        r.energy,
                        r.energy - u1,
                        worst_bond - u1,
                        r.discarded);
            CHECK(r.energy >= u1 - 1e-10);
            CHECK(r.energy <= prev + 1e-10);
            CHECK(worst_bond <= prev_worst + 1e-10);
            if (M == 2)
                CHECK(worst_bond > u1 + 1e-6); // the truncation is real and variational
            prev = r.energy;
            prev_worst = worst_bond;
        }
        CHECK_CLOSE(prev, u1, 1e-9);
        CHECK_CLOSE(prev_worst, u1, 1e-9);
    }
    if (argc > 4) {
        // N2/STO-3G, truncated: the SU(2) production sweep at M multiplets against the U(1) engine
        // at a large state count. Variational, monotone in M, and converging to the U(1) energy.
        const FCIDUMP n2 = read_fcidump(argv[4]);
        const double u1 = run_dmrg(n2, n2.nelec, n2.ms2, 200, 4, o).energy;
        std::printf("  N2 U(1) M=200 states: %.10f\n", u1);
        double prev = 1e9;
        for (const int M : {10, 20, 40}) {
            RunOptions su2 = o;
            su2.sym = SymMode::SU2;
            su2.warmup_bond = M;
            const RunResult r = run_dmrg(n2, n2.nelec, n2.ms2, M, 4, su2);
            const double e = r.energy;
            std::printf("  N2 SU(2) M=%2d multiplets: %.10f (+%.2e vs U(1)/200)  dw %.1e\n", M, e, e - u1, r.discarded);
            CHECK(e >= u1 - 1e-6);
            CHECK(e <= prev + 1e-10);
            prev = e;
        }
        CHECK(prev - u1 < 1e-3);
    }
    return dmrg_test::summary();
}
