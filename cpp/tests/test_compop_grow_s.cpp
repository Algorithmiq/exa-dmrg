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

// Gate: the grow's complementary S from the matvec's completed S' (grow_s_mv). With the check
// (grow_s_mv = 2) every grow compares the kept S' with the S' its own recipe forms, and the projection
// of the kept S' with the grown S of the old path, and stops the run on a difference beyond roundoff;
// with grow_s_mv = 1 the final energies agree with the old path to roundoff. Both in 1D, with every comp-S
// key split into parts (the parts summed onto the key owners by a reduce-scatter among their holders, and
// with grow_s_rs = 0 sent whole to the owners), on the 2D grid with the comp-S by columns and with the
// matvec by cells. At one rank the gate changes nothing, bit for bit.
//
// Usage: test_compop_grow_s <fcidump> <fci_energy> [<second fcidump>]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/sweep/driver.hpp"

using namespace compop;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  rank %d FAIL: %s\n", compop_mpi().rank, what.c_str());
        ++g_fail;
    }
}

struct Setup {
    const char* name;
    int dist2d = 0, cols = 0, comps = 0, s_split = -1;
};

RunResult solve(const FCIDUMP& fd, int max_bond, const Setup& s, int grow_s_mv, int grow_s_rs = 1) {
    RunOptions o = RunOptions::from_env();
    o.gpu = true;
    o.cfg.grow_s_mv = grow_s_mv;
    o.cfg.grow_s_rs = grow_s_rs;
    o.cfg.dist2d = s.dist2d;
    o.cfg.dist2d_cols = s.cols;
    o.cfg.dist2d_comps = s.comps;
    o.cfg.s_device_reduce = true; // the device-region comp-S, also without a device transport
    if (s.s_split >= 0) {
        o.cfg.s_split = s.s_split;
        o.cfg.s_split_parts = 4;
    }
    return run_dmrg(fd, fd.nelec, fd.ms2, max_bond, 4, o);
}

// Every setup at this rank count: the check runs through and leaves the run as it is, the gate's
// final energy agrees with the old path's within tol and every sweep energy within band. The S of
// the two paths differ by roundoff, which changes the Davidson iterations of a sweep that has not
// converged and can change the states an early, still truncating sweep keeps, so the energies of
// those sweeps agree only to about 1e-4.
void compare(const FCIDUMP& fd, int max_bond, double tol, double band, const char* what) {
    const int np = compop_mpi().size;
    std::vector<Setup> setups = {{"1D"}};
    if (np > 1) {
        setups.push_back({"1D, every key split", 0, 0, 0, 2});
        if (np % 2 == 0) {
            setups.push_back({"2D two columns, comp-S by columns", 1, 2, 1});
            setups.push_back({"2D two columns, comp-S by columns, every key split", 1, 2, 1, 2});
            setups.push_back({"2D cells, two columns", 2, 2, 0});
            setups.push_back({"2D cells, two columns, comp-S by columns", 2, 2, 1});
        }
    }
    for (const Setup& s : setups) {
        const std::string tag = std::string(what) + ", " + s.name;
        const RunResult ref = solve(fd, max_bond, s, 0);
        std::string why;
        try {
            const RunResult chk = solve(fd, max_bond, s, 2);
            check(chk.sweep_energies == ref.sweep_energies, tag + ": the check changed the run");
        }
        catch (const std::exception& e) {
            why = e.what();
        }
        check(why.empty(), tag + ": the check stopped the run: " + why);
        const RunResult r = solve(fd, max_bond, s, 1);
        check(r.sweep_energies.size() == ref.sweep_energies.size(), tag + ": sweep count");
        double de = 0.0;
        for (std::size_t i = 0; i < r.sweep_energies.size() && i < ref.sweep_energies.size(); ++i)
            de = std::max(de, std::fabs(r.sweep_energies[i] - ref.sweep_energies[i]));
        const double d_final = std::fabs(r.energy - ref.energy);
        check(d_final <= tol, tag + ": the energy differs by " + std::to_string(d_final));
        check(de <= band, tag + ": a sweep energy differs by " + std::to_string(de));
        if (np == 1)
            check(r.sweep_energies == ref.sweep_energies && r.discarded == ref.discarded,
                  tag + ": one rank differs from the gate off");
        // The parts summed onto their owner directly instead of by the reduce-scatter.
        if (np > 1 && s.s_split >= 0) {
            const RunResult d = solve(fd, max_bond, s, 1, 0);
            double dd = 0.0;
            for (std::size_t i = 0; i < r.sweep_energies.size() && i < d.sweep_energies.size(); ++i)
                dd = std::max(dd, std::fabs(r.sweep_energies[i] - d.sweep_energies[i]));
            check(std::fabs(d.energy - r.energy) <= tol,
                  tag + ": the parts summed on the owner differ by " + std::to_string(std::fabs(d.energy - r.energy)));
            check(dd <= band, tag + ": the parts summed on the owner: a sweep energy differs by " + std::to_string(dd));
            if (compop_mpi().root())
                std::printf("  %s, the parts summed on the owner: dE %.1e (max |dE| over the sweeps %.1e)\n",
                            tag.c_str(),
                            std::fabs(d.energy - r.energy),
                            dd);
        }
        if (compop_mpi().root())
            std::printf("  %s: %.12f (dE %.1e, max |dE| over the sweeps %.1e)\n", tag.c_str(), r.energy, d_final, de);
        std::fflush(stdout);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <fcidump> <fci> [<second fcidump>]\n", argv[0]);
        return 2;
    }
    if (!gpu_available()) {
        std::printf("SKIP: test_compop_grow_s (no CUDA device)\n");
        return 0;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const double fci = std::atof(argv[2]);

    const RunResult lossless = solve(fd, 64, Setup{"1D"}, 1);
    check(std::fabs(lossless.energy - fci) < 1e-9, "the lossless energy: " + std::to_string(lossless.energy - fci));
    compare(fd, 64, 1e-12, 1e-12, "lossless");
    if (argc > 3) {
        const FCIDUMP tr = read_fcidump(argv[3]);
        compare(tr, 160, 1e-10, 1e-3, "N2 M=160");
    }
    int fail = g_fail;
    compop_allreduce_max(fail);
    if (compop_mpi().root())
        std::printf("%s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
