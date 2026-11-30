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
// CPU, one thread per rank, so the runs it compares are deterministic.
// Usage: test_compop_session_inputs <h4 fcidump>
#include <omp.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "compop/api/session.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/measure/rdm12.hpp"
#include "compop/sweep/driver.hpp"

using namespace compop;

namespace {
int failures = 0;
void gate(bool ok, const std::string& what) {
    int all = ok ? 1 : 0;
    compop_allreduce_min(all); // every rank reports the same verdict
    if (compop_mpi().rank == 0)
        std::printf("  %s  %s\n", all ? "ok  " : "FAIL", what.c_str());
    if (!all)
        ++failures;
}
bool throws_invalid(const std::function<void()>& f) {
    try {
        f();
    }
    catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

constexpr int kM = 16, kSweeps = 4;

double energy(const FCIDUMP& fd, int n_elec, int two_sz, std::vector<double> noise = {}) {
    Session s(fd, n_elec, two_sz, RunOptions{});
    return s.compute(kM, kSweeps, 0, 0.0, std::move(noise));
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <h4 fcidump>\n", argv[0]);
        return 2;
    }
    unsetenv("COMPOP_GPU");
    unsetenv("COMPOP_OOC");
    omp_set_num_threads(1);
    const FCIDUMP fd = read_fcidump(argv[1]);
    const int K = fd.norb;
    const int rank = compop_mpi().rank, np = compop_mpi().size;

    // ---- (a) the noise schedule
    if (rank == 0)
        std::printf("[session_inputs] noise schedule\n");
    const std::vector<double> two{1e-3, 1e-4};
    gate(fit_noise_schedule(two, 8, false) == two && fit_noise_schedule(two, 8, true) == two,
         "a schedule that fits is untouched either way");
    gate(fit_noise_schedule(std::vector<double>(8, 1e-4), 8, true).size() == 7,
         "a schedule as long as the sweeps is cut to leave the final sweep clean");
    gate(fit_noise_schedule({1e-4}, 1, true).empty(), "one sweep runs without noise");
    gate(throws_invalid([] { fit_noise_schedule(std::vector<double>(8, 1e-4), 8, false); }),
         "refused instead when not cut");
    gate(throws_invalid([] { fit_noise_schedule({1e-4, -1e-5}, 8, true); }), "a negative amplitude is refused");
    gate(throws_invalid([] { fit_noise_schedule({std::numeric_limits<double>::quiet_NaN()}, 8, true); }),
         "a non-finite amplitude is refused");
    {
        const double cut = energy(fd, fd.nelec, 0, std::vector<double>(kSweeps, 1e-3));
        const double fit = energy(fd, fd.nelec, 0, std::vector<double>(kSweeps - 1, 1e-3));
        char buf[96];
        std::snprintf(buf, sizeof buf, "the run cuts the schedule itself (%.12f vs %.12f)", cut, fit);
        gate(cut == fit, buf);
    }

    // ---- (b) the spin-traced RDMs
    if (rank == 0)
        std::printf("[session_inputs] spin-traced RDMs\n");
    {
        Session s(fd, fd.nelec, 0, RunOptions{});
        s.compute(kM, kSweeps);
        const RdmResults& r = s.rdms();
        const std::size_t k2 = static_cast<std::size_t>(K) * K, k4 = k2 * k2;
        std::vector<double> dm1(k2), dm2(k4);
        rdm1_spin_traced(r, dm1.data());
        rdm2_spin_traced(r, dm2.data());
        bool same1 = true, same2 = true;
        for (std::size_t i = 0; i < k2; ++i)
            same1 = same1 && dm1[i] == r.dm1a[i] + r.dm1b[i];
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
        gate(same1, "dm1 = dm1a + dm1b");
        gate(same2, "dm2 = dm2aa + dm2bb + dm2ab + dm2ab[r,s,p,q]");
        double tr = 0.0;
        for (int p = 0; p < K; ++p)
            for (int q = 0; q < K; ++q)
                tr += dm2[((static_cast<std::size_t>(p) * K + p) * K + q) * K + q];
        char buf[96];
        std::snprintf(buf, sizeof buf, "tr dm2 = N(N-1) (%.10f)", tr);
        gate(std::fabs(tr - fd.nelec * (fd.nelec - 1.0)) < 1e-8, buf);
    }

    // ---- (c) the integral broadcast
    if (np > 1) {
        if (rank == 0)
            std::printf("[session_inputs] rank 0's integrals on %d ranks\n", np);
        const double e_clean = energy(fd, fd.nelec, 0);
        FCIDUMP off = fd;
        if (rank != 0) {
            for (int p = 0; p < K; ++p)
                off.h1e[static_cast<std::size_t>(p) * K + p] += 1e-3;
            for (double& v : off.h2e)
                v *= 1.001;
            off.ecore += 1e-3;
        }
        const double e_off = energy(off, fd.nelec, 0);
        gate(e_off == e_clean, "ranks handed different integrals return rank 0's energy");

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
        gate(energy(u_off, fd.nelec, 0) == e_u, "the same for the three unrestricted ERI blocks");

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
        gate(rank == np - 1 ? mine : others, "a rank that disagrees about the active space raises on every rank");
    }

    if (rank == 0)
        std::printf(failures ? "FAIL (%d)\n" : "OK\n", failures);
    return failures ? 1 : 0;
}
