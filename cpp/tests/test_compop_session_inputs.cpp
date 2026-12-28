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

// What the session does with its inputs before and after a run, for every entry point alike:
//  (a) the noise schedule: amplitudes finite and >= 0, the final sweep without noise — a schedule
//      too long for the sweeps is cut to fit (fit_noise_schedule), and a run given one equals the
//      run given the cut schedule, to the bit;
//  (b) the spin-traced RDMs: the sums of the spin blocks in pyscf's make_rdm12 convention, to the
//      bit against the same sums written out here;
//  (c) above one rank, rank 0's integrals are every rank's: ranks handed different integrals return
//      rank 0's energy to the bit, restricted and unrestricted, and ranks that disagree about the
//      active space raise on every rank.
// CPU, one thread per rank, so the runs it compares are deterministic. Every check is the verdict
// of all the ranks, so that they run the same assertions.
#include <omp.h>

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "compop/api/session.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/measure/rdm12.hpp"
#include "compop/sweep/driver.hpp"
#include "test_support.hpp"

using namespace compop;

namespace {
// true when `ok` holds on every rank
bool on_all_ranks(bool ok) {
    int all = ok ? 1 : 0;
    compop_allreduce_min(all);
    return all != 0;
}

constexpr int kM = 16, kSweeps = 4;

FCIDUMP h4_on_one_cpu_thread() {
    unsetenv("COMPOP_GPU");
    unsetenv("COMPOP_OOC");
    omp_set_num_threads(1);
    return read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
}

double energy(const FCIDUMP& fd, int n_elec, int two_sz, std::vector<double> noise = {}) {
    Session s(fd, n_elec, two_sz, RunOptions{});
    return s.compute(kM, kSweeps, 0, 0.0, std::move(noise));
}
} // namespace

TEST_CASE("the noise schedule leaves the final sweep clean") {
    const std::vector<double> two{1e-3, 1e-4};
    SECTION("a schedule that fits is untouched either way") {
        CHECK(on_all_ranks(fit_noise_schedule(two, 8, false) == two && fit_noise_schedule(two, 8, true) == two));
    }
    SECTION("a schedule as long as the sweeps is cut") {
        CHECK(on_all_ranks(fit_noise_schedule(std::vector<double>(8, 1e-4), 8, true).size() == 7));
    }
    SECTION("one sweep runs without noise") {
        CHECK(on_all_ranks(fit_noise_schedule({1e-4}, 1, true).empty()));
    }
    SECTION("a schedule too long is refused when not cut") {
        CHECK_THROWS_AS(fit_noise_schedule(std::vector<double>(8, 1e-4), 8, false), std::invalid_argument);
    }
    SECTION("a negative amplitude is refused") {
        CHECK_THROWS_AS(fit_noise_schedule({1e-4, -1e-5}, 8, true), std::invalid_argument);
    }
    SECTION("a non-finite amplitude is refused") {
        CHECK_THROWS_AS(fit_noise_schedule({std::numeric_limits<double>::quiet_NaN()}, 8, true), std::invalid_argument);
    }
    SECTION("the run cuts the schedule itself") {
        const FCIDUMP fd = h4_on_one_cpu_thread();
        const double cut = energy(fd, fd.nelec, 0, std::vector<double>(kSweeps, 1e-3));
        const double fit = energy(fd, fd.nelec, 0, std::vector<double>(kSweeps - 1, 1e-3));
        CAPTURE(cut, fit);
        CHECK(on_all_ranks(cut == fit));
    }
}

TEST_CASE("the spin-traced RDMs are the sums of the spin blocks") {
    const FCIDUMP fd = h4_on_one_cpu_thread();
    const int K = fd.norb;
    Session s(fd, fd.nelec, 0, RunOptions{});
    s.compute(kM, kSweeps);
    const RdmResults& r = s.rdms();
    const std::size_t k2 = static_cast<std::size_t>(K) * K, k4 = k2 * k2;
    std::vector<double> dm1(k2), dm2(k4);
    rdm1_spin_traced(r, dm1.data());
    rdm2_spin_traced(r, dm2.data());

    bool same1 = true;
    for (std::size_t i = 0; i < k2; ++i)
        same1 = same1 && dm1[i] == r.dm1a[i] + r.dm1b[i];
    CHECK(on_all_ranks(same1)); // dm1 = dm1a + dm1b

    bool same2 = true;
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            for (int t = 0; t < K; ++t)
                for (int u = 0; u < K; ++u) {
                    const std::size_t o = ((static_cast<std::size_t>(p) * K + q) * K + t) * K + u;
                    const std::size_t x = ((static_cast<std::size_t>(t) * K + u) * K + p) * K + q;
                    double v = r.dm2aa[o] + r.dm2bb[o];
                    v += r.dm2ab[o];
                    v += r.dm2ab[x];
                    same2 = same2 && dm2[o] == v;
                }
    CHECK(on_all_ranks(same2)); // dm2 = dm2aa + dm2bb + dm2ab + dm2ab[r,s,p,q]

    double tr = 0.0;
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            tr += dm2[((static_cast<std::size_t>(p) * K + p) * K + q) * K + q];
    CAPTURE(tr);
    CHECK(on_all_ranks(std::fabs(tr - fd.nelec * (fd.nelec - 1.0)) < 1e-8)); // tr dm2 = N(N-1)
}

TEST_CASE("every rank takes the integrals of rank 0", "[mpi]") {
    const int rank = compop_mpi().rank, np = compop_mpi().size;
    if (np == 1)
        EXA_DMRG_SKIP("needs more than one rank");
    const FCIDUMP fd = h4_on_one_cpu_thread();
    const int K = fd.norb;

    SECTION("restricted") {
        const double e_clean = energy(fd, fd.nelec, 0);
        FCIDUMP off = fd;
        if (rank != 0) {
            for (int p = 0; p < K; ++p)
                off.h1e[static_cast<std::size_t>(p) * K + p] += 1e-3;
            for (double& v : off.h2e)
                v *= 1.001;
            off.ecore += 1e-3;
        }
        CHECK(on_all_ranks(energy(off, fd.nelec, 0) == e_clean));
    }

    SECTION("the three unrestricted ERI blocks") {
        FCIDUMP u = fd; // degenerate UHF: the restricted blocks in every spin slot
        u.uhf = true;
        u.h1b = fd.h1e;
        u.h2bb = fd.h2e;
        u.h2ab = fd.h2e;
        const double e_u = energy(u, fd.nelec, 0);
        FCIDUMP u_off = u;
        if (rank != 0) {
            for (double& v : u_off.h2ab)
                v *= 1.001;
            u_off.h1b[0] += 1e-3;
        }
        CHECK(on_all_ranks(energy(u_off, fd.nelec, 0) == e_u));
    }

    SECTION("a rank that disagrees about the active space raises on every rank") {
        bool mine = false, others = false;
        try {
            Session s(fd, rank == np - 1 ? fd.nelec - 2 : fd.nelec, 0, RunOptions{});
        }
        catch (const std::invalid_argument& e) {
            mine = std::string(e.what()).find("disagrees with rank 0") != std::string::npos;
        }
        catch (const std::exception&) {
            others = true;
        }
        CHECK(on_all_ranks(rank == np - 1 ? mine : others));
    }
}
