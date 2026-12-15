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

// Gate: the 2D distribution's grid. At every rank count a setting the grid cannot honour stops the
// run on every rank with the reason, a grid of one column runs bit-identical to 1D, and the grid of
// every column count that divides the ranks reaches the lossless energy. On every such grid the sums
// and gathers on the rows and columns, on the host and on the device, equal the ones taken from an
// all-gather over every rank. Run over several hosts, the grids include rows that span hosts (with
// the ranks placed host by host or in any other order). The P/Q and comp-S forming of the columns (and the
// 1D P/Q reduce-scatter onto the owners) agrees with the 1D forming at roundoff on the lossless
// system and on a nearly lossless one, and within the band on a truncated one, also with the
// forming's slabs forced small and, for the comp-S, with every key split. The matvec by cells
// agrees with 1D the same way, with whole sectors and with the sectors in row ranges, also when its
// forming is cut by volume and the completed rows are handed to the cells' columns. The row exchanges
// of the forming in rounds give the same run bit for bit at every round budget and agree with one slab
// per exchange to roundoff. The cells' cut holds every row of every sector in exactly one column, also
// a sector whose weight is zero or not finite.
//
// Usage: test_compop_dist2d <fcidump> <fci_energy> [<second fcidump>]

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <string>
#include <vector>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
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

// The column counts above one that divide the ranks, other than the default (the ranks per host).
std::vector<int> other_cols() {
    const int np = compop_mpi().size, per_host = compop_node_local_size();
    std::vector<int> out;
    for (int c = 2; c <= np; ++c)
        if (np % c == 0 && c != per_host)
            out.push_back(c);
    return out;
}

RunResult solve(const FCIDUMP& fd,
                int max_bond,
                int dist2d,
                int cols,
                SymMode sym = SymMode::U1,
                int pq_scatter = 0,
                long chunk = 0,
                int s_split = -1,
                int ranges = 1,
                int comps = 1,
                long round = -1,
                int cells_cut = 0,
                int weights_device = 1) {
    RunOptions o = RunOptions::from_env();
    o.cfg.pq_pack_device = weights_device;
    o.cfg.pq_round_doubles = round;
    o.cfg.pq_cells_cut = cells_cut;
    o.cfg.pq_weights_device = weights_device;
    o.gpu = true; // the device path where there is one, the host one otherwise
    o.sym = sym;
    o.cfg.dist2d = dist2d;
    o.cfg.dist2d_cols = cols;
    o.cfg.dist2d_ranges = ranges;
    o.cfg.dist2d_comps = comps;
    o.cfg.pq_scatter = pq_scatter;
    if (chunk > 0)
        o.cfg.wastack_chunk_doubles = chunk;
    if (s_split >= 0) {
        o.cfg.s_split = s_split;
        o.cfg.s_split_parts = 4;
    }
    return run_dmrg(fd, fd.nelec, fd.ms2, max_bond, 4, o);
}

// The column path of the P/Q forming against the 1D forming of the same budget: the default grid,
// the grid of every other column count that divides the ranks and the 1D reduce-scatter onto the
// owners; and the matvec by cells on the same grids, with whole sectors, the default cut and every
// sector in row ranges; the comp-S by columns and by the directed completion.
void pq_columns(const FCIDUMP& fd, int max_bond, double tol, const char* what) {
    struct Cell {
        int dist2d, cols, scatter;
        const char* name;
        int ranges = 1, comps = 1, cut = 0;
    };
    std::vector<Cell> cells = {{1, 0, 0, "2D, default columns"},
                               {1, 0, 0, "2D, default columns, comp-S directed", 1, 0},
                               {0, 0, 1, "1D, reduce-scatter"},
                               {2, 0, 0, "2D cells, default columns"},
                               {2, 0, 0, "2D cells, default columns, comp-S directed", 1, 0},
                               {2, 0, 0, "2D cells, default columns, whole sectors", 0},
                               {2, 0, 0, "2D cells, default columns, every sector in ranges", 2},
                               {2, 1, 0, "2D cells, one column"},
                               {2, 0, 0, "2D cells, default columns, forming cut by volume", 1, 1, 1}};
    // per other column count: the names of its four cells
    std::vector<std::string> names;
    for (const int c : other_cols()) {
        const std::string n = std::to_string(c) + " columns";
        names.push_back("2D, " + n);
        names.push_back("2D cells, " + n);
        names.push_back("2D cells, " + n + ", every sector in ranges");
        names.push_back("2D cells, " + n + ", forming cut by volume");
    }
    {
        std::size_t k = 0;
        for (const int c : other_cols()) {
            cells.push_back({1, c, 0, names[k++].c_str()});
            cells.push_back({2, c, 0, names[k++].c_str()});
            cells.push_back({2, c, 0, names[k++].c_str(), 2});
            cells.push_back({2, c, 0, names[k++].c_str(), 1, 1, 1});
        }
    }
    for (const long chunk : {0L, 2048L}) {
        const RunResult ref = solve(fd, max_bond, 0, 0, SymMode::U1, 0, chunk);
        for (const Cell& c : cells) {
            const RunResult r =
                solve(fd, max_bond, c.dist2d, c.cols, SymMode::U1, c.scatter, chunk, -1, c.ranges, c.comps, -1, c.cut);
            const double de = r.energy - ref.energy;
            check(std::fabs(de) <= tol,
                  std::string(what) + ", " + c.name + (chunk ? ", small slabs" : "") + ": dE vs 1D "
                      + std::to_string(de));
            if (compop_mpi().root())
                std::printf("  %s, %s%s: %.12f (dE vs 1D %.1e)\n",
                            what,
                            c.name,
                            chunk ? ", small slabs" : "",
                            r.energy,
                            de);
            std::fflush(stdout);
        }
    }
}

// The row exchanges of the forming by columns in rounds, on the nearly lossless system with small
// slabs: one round for a whole group (the default budget) and rounds of a few slabs give the same run
// bit for bit, and so do the weights and the pack on the host instead of on the device; one slab per
// exchange (budget 0) lays its buffers out unpadded, which moves the GEMMs' operands and so their
// sums, and agrees to roundoff.
void pq_rounds(const FCIDUMP& fd, int max_bond, double tol, const char* what) {
    const int np = compop_mpi().size;
    std::vector<std::array<int, 2>> grids = {{2, 0}, {1, 0}};
    if (np % 2 == 0)
        grids.push_back({2, 2});
    const long chunk = 2048;
    for (const std::array<int, 2>& g : grids) {
        const RunResult ref = solve(fd, max_bond, g[0], g[1], SymMode::U1, 0, chunk, -1, 1, 1, -1);
        // the budget of the rounds and whether the weights and the pack run on the device
        for (const std::array<long, 2>& v : {std::array<long, 2>{4096, 1}, {1L << 20, 1}, {-1, 0}, {0, 1}}) {
            const RunResult r =
                solve(fd, max_bond, g[0], g[1], SymMode::U1, 0, chunk, -1, 1, 1, v[0], 0, static_cast<int>(v[1]));
            const bool same =
                r.energy == ref.energy && r.sweep_energies == ref.sweep_energies && r.discarded == ref.discarded;
            const double de = r.energy - ref.energy;
            const std::string tag = std::string(what) + ", dist2d " + std::to_string(g[0]) + " cols "
                                    + std::to_string(g[1]) + ", rounds of " + std::to_string(v[0])
                                    + (v[1] ? "" : ", weights and pack on the host");
            if (v[0] != 0)
                check(same, tag + ": differs from the default rounds");
            else
                check(std::fabs(de) <= tol, tag + ": dE vs the default rounds " + std::to_string(de));
            if (compop_mpi().root())
                std::printf("  %s: %s (dE %.1e)\n", tag.c_str(), same ? "bitwise" : "differs", de);
            std::fflush(stdout);
        }
    }
}

// The comp-S forming of the columns with every key split (s_split = 2, at least four parts a key)
// against the 1D forming of the same split: the parts reach their ranks through the row gather.
void s_split_columns(const FCIDUMP& fd, int max_bond, double tol, const char* what) {
    std::vector<int> grids = {0};
    for (const int c : other_cols())
        grids.push_back(c);
    for (const long chunk : {0L, 2048L}) {
        const RunResult ref = solve(fd, max_bond, 0, 0, SymMode::U1, 0, chunk, 2);
        for (const int cols : grids) {
            const RunResult r = solve(fd, max_bond, 1, cols, SymMode::U1, 0, chunk, 2);
            const double de = r.energy - ref.energy;
            check(std::fabs(de) <= tol,
                  std::string(what) + ", S split, dist2d_cols " + std::to_string(cols) + (chunk ? ", small slabs" : "")
                      + ": dE vs 1D " + std::to_string(de));
            if (compop_mpi().root())
                std::printf("  %s, S split, dist2d_cols %d%s: %.12f (dE vs 1D %.1e)\n",
                            what,
                            cols,
                            chunk ? ", small slabs" : "",
                            r.energy,
                            de);
        }
    }
}

// Whether the columns of `cut` hold every row of every sector of `rows` in exactly one column, as one run
// of ascending ranges, and a sector of no rows in none (the cells terms apply the rows of the cut only).
bool cut_holds_every_row_once(const CellCut& cut, const std::vector<int>& rows) {
    std::vector<std::vector<RowRange>> by_sec(rows.size());
    for (const std::vector<RowRange>& col : cut)
        for (const RowRange& rr : col) {
            if (rr.sector < 0 || static_cast<std::size_t>(rr.sector) >= rows.size())
                return false;
            by_sec[static_cast<std::size_t>(rr.sector)].push_back(rr);
        }
    for (std::size_t s = 0; s < rows.size(); ++s) {
        std::vector<RowRange>& v = by_sec[s];
        if (rows[s] <= 0) {
            if (!v.empty())
                return false;
            continue;
        }
        std::sort(v.begin(), v.end(), [](const RowRange& a, const RowRange& b) { return a.lo < b.lo; });
        int at = 0;
        for (const RowRange& rr : v) {
            if (rr.lo != at || rr.hi <= rr.lo)
                return false;
            at = rr.hi;
        }
        if (at != rows[s])
            return false;
    }
    return true;
}

// The cells' cut of a block: every sector of rows in one contiguous run of ranges over the columns, at
// most one range per column, the columns' ranges ascending; whole sectors with ranges 0, every sector
// of at least `cols` rows in `cols` ranges with ranges 2, and with ranges 1 the heaviest column
// within 5 % of the share where whole sectors cannot be. A sector of rows without weight is still in
// the cut, whole (the cells terms apply the rows of the cut only).
void cut_checks() {
    const std::vector<int> rows = {10, 100, 5, 30, 0, 7};
    const std::vector<double> w = {1.0, 1.0, 1.0, 2.0, 1.0, 0.0};
    const int cols = 4;
    double total = 0.0;
    for (std::size_t s = 0; s < rows.size(); ++s)
        total += w[s] * rows[s];
    double whole_max = 0.0;
    for (const int ranges : {0, 1, 2}) {
        const CellCut cut = cell_cut(rows, w, cols, ranges);
        const std::string tag = "cell_cut ranges " + std::to_string(ranges);
        std::vector<std::vector<RowRange>> by_sec(rows.size());
        std::vector<double> load(cols, 0.0);
        for (int c = 0; c < cols; ++c)
            for (std::size_t i = 0; i < cut[static_cast<std::size_t>(c)].size(); ++i) {
                const RowRange& rr = cut[static_cast<std::size_t>(c)][i];
                check(i == 0 || cut[static_cast<std::size_t>(c)][i - 1].sector < rr.sector, tag + ": ascending");
                by_sec[static_cast<std::size_t>(rr.sector)].push_back(rr);
                load[static_cast<std::size_t>(c)] += w[static_cast<std::size_t>(rr.sector)] * (rr.hi - rr.lo);
            }
        for (std::size_t s = 0; s < rows.size(); ++s) {
            const std::vector<RowRange>& v = by_sec[s];
            if (rows[s] <= 0) {
                check(v.empty(), tag + ": a sector of no rows has a column");
                continue;
            }
            int at = 0;
            for (const RowRange& rr : v) {
                check(rr.lo == at && rr.hi > rr.lo, tag + ": the ranges of a sector are not contiguous");
                at = rr.hi;
            }
            check(at == rows[s], tag + ": the ranges do not cover the sector");
            if (ranges == 0 || w[s] <= 0.0)
                check(v.size() == 1, tag + ": a sector is cut");
            if (ranges == 2 && rows[s] >= cols && w[s] > 0.0)
                check(v.size() == static_cast<std::size_t>(cols), tag + ": a sector is not in every column");
        }
        check(cut_holds_every_row_once(cut, rows), tag + ": a row is in no column or in two");
        const double lmax = *std::max_element(load.begin(), load.end());
        if (ranges == 0)
            whole_max = lmax;
        if (ranges == 1)
            check(lmax <= 1.05 * total / cols && lmax < whole_max,
                  tag + ": the heaviest column " + std::to_string(lmax));
    }
}

// The weights of a cut are counts from a bond's last visit: a sector can weigh nothing (no work counted
// then) or have no finite weight and still hold rows whose terms the cells must apply. Every such
// sector is in the cut, whole, beside the weighed ones.
void zero_weight_checks() {
    const std::vector<int> rows = {40, 12, 0, 25, 3, 60, 9};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<std::vector<double>> weights = {
        {1.0, 0.0, 1.0, 2.0, 0.0, 1.5, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {1.0, nan, 1.0, -1.0, std::numeric_limits<double>::infinity(), 1.0, 1.0},
    };
    for (const std::vector<double>& w : weights)
        for (const int cols : {1, 2, 4})
            for (const int ranges : {0, 1, 2}) {
                const std::string tag =
                    "zero weights, cols " + std::to_string(cols) + ", ranges " + std::to_string(ranges);
                const CellCut cut = cell_cut(rows, w, cols, ranges);
                std::vector<int> held(rows.size(), 0);
                for (const std::vector<RowRange>& col : cut)
                    for (const RowRange& rr : col)
                        held[static_cast<std::size_t>(rr.sector)] += rr.hi - rr.lo;
                for (std::size_t s = 0; s < rows.size(); ++s)
                    check(held[s] == rows[s],
                          tag + ": sector " + std::to_string(s) + " holds " + std::to_string(held[s]) + " of "
                              + std::to_string(rows[s]) + " rows");
                check(cut_holds_every_row_once(cut, rows), tag + ": a row is in no column or in two");
            }
    // the check itself: a cut without sector 1, and one with a row of sector 0 in two columns
    const CellCut missing = {{{0, 0, 40}}, {{3, 0, 25}, {4, 0, 3}, {5, 0, 60}, {6, 0, 9}}};
    const CellCut twice = {{{0, 0, 30}, {1, 0, 12}}, {{0, 29, 40}, {3, 0, 25}, {4, 0, 3}, {5, 0, 60}, {6, 0, 9}}};
    check(!cut_holds_every_row_once(missing, rows), "the coverage check takes a cut that misses rows");
    check(!cut_holds_every_row_once(twice, rows), "the coverage check takes a cut that doubles rows");
}

// The run stops on every rank, and the reason names `want`.
void expect_stop(const FCIDUMP& fd, int dist2d, int cols, SymMode sym, const char* want) {
    std::string why;
    try {
        solve(fd, 8, dist2d, cols, sym);
    }
    catch (const std::exception& e) {
        why = e.what();
    }
    check(why.find(want) != std::string::npos,
          "dist2d " + std::to_string(dist2d) + " cols " + std::to_string(cols) + ": expected a stop naming '" + want
              + "', got '" + why + "'");
    if (compop_mpi().root())
        std::printf("  stops: %s\n", why.c_str());
}

// The world ranks of this rank's axis, in the axis order.
std::vector<int> axis_ranks(const Grid& g, Distribution::Axis a, int rank) {
    std::vector<int> out;
    if (a == Distribution::Axis::Row)
        for (int c = 0; c < g.cols; ++c)
            out.push_back(g.at(g.row_of(rank), c));
    else if (a == Distribution::Axis::Col)
        for (int r = 0; r < g.rows; ++r)
            out.push_back(g.at(r, g.col_of(rank)));
    else
        for (int r = 0; r < g.rows * g.cols; ++r)
            out.push_back(r);
    return out;
}

// Sums and gathers on every axis against the world all-gather of every rank's values.
void axis_collectives(const Distribution& d, bool device) {
    constexpr std::size_t n = 5;
    const Comm& world = d.axis_comm(Distribution::Axis::All);
    std::vector<double> mine(n);
    for (std::size_t i = 0; i < n; ++i)
        mine[i] = 100.0 * world.rank + static_cast<double>(i) + 1.0;
    std::vector<double> all(n * static_cast<std::size_t>(world.size));
    compop_allgather_doubles(mine.data(), all.data(), n, world);
    const char* names[] = {"all", "row", "column"};
    for (const Distribution::Axis a : {Distribution::Axis::All, Distribution::Axis::Row, Distribution::Axis::Col}) {
        const std::vector<int> ranks = axis_ranks(d.grid(), a, world.rank);
        const std::string tag = std::string(device ? "device " : "host ") + names[static_cast<int>(a)];
        const Comm& c = d.axis_comm(a);
        check(c.size == static_cast<int>(ranks.size()), tag + ": the axis communicator's size");
        std::vector<double> sum = mine, want(n, 0.0), got(n * ranks.size(), 0.0);
        for (const int r : ranks)
            for (std::size_t i = 0; i < n; ++i)
                want[i] += all[static_cast<std::size_t>(r) * n + i];
        if (device) {
            double* d_v = gpu_region_scratch_slot(n * ranks.size(), 0);
            double* d_full = gpu_region_scratch_slot(n * ranks.size(), 1);
            gpu_region_upload(d_v, mine.data(), n);
            d.axis_sum_device(a, d_v, n);
            gpu_region_download(sum.data(), d_v, n);
            gpu_region_upload(d_v, mine.data(), n);
            d.axis_allgather_device(a, d_v, d_full, n);
            gpu_region_download(got.data(), d_full, got.size());
        }
        else {
            d.axis_sum_host(a, sum.data(), n);
            d.axis_allgather_host(a, mine.data(), got.data(), n);
        }
        check(sum == want, tag + " sum");
        bool gathered = true;
        for (std::size_t k = 0; k < ranks.size(); ++k)
            for (std::size_t i = 0; i < n; ++i)
                gathered &= got[k * n + i] == all[static_cast<std::size_t>(ranks[k]) * n + i];
        check(gathered, tag + " gather");
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <fcidump> <fci> [<second fcidump>]\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const double fci = std::atof(argv[2]);
    const int np = compop_mpi().size;
    const bool root = compop_mpi().root();

    cut_checks();
    zero_weight_checks();

    // A setting the grid cannot honour.
    expect_stop(fd, 1, np + 1, SymMode::U1, "is not a multiple of");
    expect_stop(fd, 1, -1, SymMode::U1, "dist2d_cols = -1");
    expect_stop(fd, 3, 0, SymMode::U1, "dist2d = 3");
    {
        std::string why;
        try {
            solve(fd, 8, 2, 0, SymMode::U1, 0, 0, -1, 3);
        }
        catch (const std::exception& e) {
            why = e.what();
        }
        check(why.find("dist2d_ranges = 3") != std::string::npos,
              "dist2d_ranges 3: expected a stop, got '" + why + "'");
    }
    expect_stop(fd, 1, 0, SymMode::SU2, "su2");

    // One column: the 1D run bit for bit (truncated, so the bases depend on every number).
    const RunResult one = solve(fd, 8, 0, 0);
    const RunResult col1 = solve(fd, 8, 1, 1);
    check(col1.energy == one.energy && col1.discarded == one.discarded && col1.sweep_energies == one.sweep_energies,
          "one column differs from 1D");
    if (root)
        std::printf("  M=8: 1D %.12f, one column %.12f (dE %.1e), discarded %.3e\n",
                    one.energy,
                    col1.energy,
                    col1.energy - one.energy,
                    one.discarded);

    // The default columns and every other column count, lossless.
    std::vector<int> grids = {0};
    for (const int c : other_cols())
        grids.push_back(c);
    for (const int cols : grids) {
        const double e = solve(fd, 64, 1, cols).energy;
        check(std::fabs(e - fci) < 1e-9, "dist2d_cols " + std::to_string(cols) + " misses the lossless energy");
        if (root)
            std::printf("  lossless, dist2d_cols %d: %.12f (dE %.1e)\n", cols, e, e - fci);
    }

    // The P/Q forming of the columns: lossless and nearly lossless at roundoff, truncated within a
    // band wider than the change a different slab budget alone makes to the 1D energy at M = 64.
    pq_columns(fd, 64, 1e-12, "lossless");
    if (np > 1)
        s_split_columns(fd, 64, 1e-12, "lossless");
    if (argc > 3) {
        const FCIDUMP tr = read_fcidump(argv[3]);
        if (np > 1)
            pq_rounds(tr, 160, 1e-11, "N2 M=160");
        pq_columns(tr, 160, 1e-11, "N2 M=160");
        pq_columns(tr, 64, 1e-3, "N2 M=64");
        if (np > 1)
            s_split_columns(tr, 160, 1e-11, "N2 M=160");
    }

    // The axis collectives of every grid of several columns, on the communicators the runs above used.
    for (int c = 2; c <= np; ++c) {
        if (np % c != 0)
            continue;
        Dist2D d(symmetry_rules(SymMode::U1), compop_mpi(), c);
        d.open_device_axes();
        if (root)
            std::printf("  %s\n", d.describe().c_str());
        axis_collectives(d, false);
        int device = gpu_available() ? 1 : 0;
        compop_allreduce_min(device);
        if (device)
            axis_collectives(d, true);
        else if (root)
            std::printf("  no device on every rank: the device collectives are not run\n");
    }

    int fail = g_fail;
    compop_allreduce_max(fail);
    if (root)
        std::printf(fail ? "FAIL\n" : "test_compop_dist2d: OK (np %d)\n", np);
    return fail ? 1 : 0;
}
