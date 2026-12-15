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

// Gate: the streamed cre/des region delivered by what each rank reads (cd_gather) gives the energies
// of the all-reduce of the whole region, in 1D and with the matvec by cells (its forming sources in the
// windows of the columns' cells, cd_windows, and whole), with the default slices
// and with slices so small that every operator block is a slice of its own (several wide slices and
// narrow rounds per bond). The lossless system reaches FCI. With a device on every rank and more
// than one rank the gather must have run (its ledger line); without a device the stream does not
// run and the runs only agree.
//
// Usage: test_compop_cd_gather <fcidump> <fci_energy> [<second fcidump>]

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/comm/commledger.hpp"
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

// The calls booked under the ledger line `name` so far.
double ledger_calls(const char* name) {
    for (int i = 0; i < comm_ledger_size(); ++i) {
        const char* n = nullptr;
        double calls = 0.0;
        comm_ledger_row(i, &n, &calls, nullptr, nullptr, nullptr, nullptr);
        if (n && std::strcmp(n, name) == 0)
            return calls;
    }
    return 0.0;
}

RunResult solve(const FCIDUMP& fd, int max_bond, int dist2d, int cols, int gather, long slice, int windows = 1) {
    RunOptions o = RunOptions::from_env();
    o.gpu = true;
    o.cfg.cd_stream = 1;
    o.cfg.cd_gather = gather;
    o.cfg.cd_windows = windows;
    if (slice > 0)
        o.cfg.cd_stream_slice = slice;
    o.cfg.dist2d = dist2d;
    o.cfg.dist2d_cols = cols;
    return run_dmrg(fd, fd.nelec, fd.ms2, max_bond, 4, o);
}

void compare(const FCIDUMP& fd, int max_bond, double tol, double fci, const char* what) {
    const int np = compop_mpi().size;
    int device = gpu_available() ? 1 : 0;
    compop_allreduce_min(device);
    struct Grid {
        int dist2d, cols;
        const char* name;
    };
    std::vector<Grid> grids = {{0, 0, "1D"}, {2, 0, "cells, default columns"}};
    if (np % 2 == 0 && np > 2)
        grids.push_back({2, 2, "cells, two columns"});
    for (const Grid& g : grids)
        for (const long slice : {0L, 16L})
            for (const int windows : {1, 0}) {
                if (!windows && g.dist2d != 2)
                    continue; // the windows are the cells' only
                const RunResult ref = solve(fd, max_bond, g.dist2d, g.cols, 0, slice);
                const double before = ledger_calls("cd/need");
                const RunResult r = solve(fd, max_bond, g.dist2d, g.cols, 1, slice, windows);
                const double ran = ledger_calls("cd/need") - before;
                const double de = r.energy - ref.energy;
                const std::string tag = std::string(what) + ", " + g.name + (slice ? ", one block a slice" : "")
                                        + (g.dist2d == 2 && !windows ? ", whole operators" : "");
                check(std::fabs(de) <= tol, tag + ": dE gather vs all-reduce " + std::to_string(de));
                check(std::fabs(r.discarded - ref.discarded) <= 1e-9, tag + ": discarded weights differ");
                if (fci == fci)
                    check(std::fabs(r.energy - fci) < 1e-9, tag + ": misses the lossless energy");
                if (device && np > 1)
                    check(ran > 0.0, tag + ": the gather did not run");
                if (compop_mpi().root())
                    std::printf("  %s: %.12f (dE vs all-reduce %.1e, %.0f gathers)\n", tag.c_str(), r.energy, de, ran);
                std::fflush(stdout);
            }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: test_compop_cd_gather <fcidump> <fci_energy> [<second fcidump>]\n");
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const double fci = std::atof(argv[2]);
    compare(fd, 64, 1e-11, fci, "lossless");
    if (argc > 3) {
        const FCIDUMP tr = read_fcidump(argv[3]);
        compare(tr, 160, 1e-10, std::nan(""), "N2 M=160");
    }
    int fail = g_fail;
    compop_allreduce_max(fail);
    if (compop_mpi().root())
        std::printf(fail ? "FAIL\n" : "test_compop_cd_gather: OK (np %d)\n", compop_mpi().size);
    return fail ? 1 : 0;
}
