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

// The pieces of H summed before projecting (Config::h_sum), single rank, no device:
//   contiguous_cut: the runs cover the items in order, the largest run's work equals the least of
//     every contiguous cut (brute force), every run holds an item while there are as many items as
//     runs, and only the trailing runs are empty past that;
//   h_factor_layout from block shapes: the blocks of every unit are the sector pairs that feed one
//     kept sector through the unit's two dot states, each once; the pieces cut the block's sectors
//     into contiguous runs, hold the blocks of their rows back to back, and the same layout comes out
//     for every rank count from 1 to 7 over the same blocks; the slabs of a piece cover it in runs of
//     whole blocks within the budget;
//   on a grid (Config::h_cols): the columns cut the sectors into contiguous runs in column order, the
//     pieces of a column cut its run in row order, every block's row sector lies in its piece's column
//     (col_of), and on one column the pieces follow each other in rank order (grids 1 × 2, 1 × 4,
//     2 × 2, 2 × 3, 3 × 2 and np × 1).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "compop/core/symmetry.hpp"
#include "compop/memory/shape.hpp"
#include "compop/renorm/h_factors.hpp"

using namespace compop;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}

// The least largest run over every contiguous cut of w into `parts` runs (empty runs allowed).
double best_cut(const std::vector<double>& w, int parts) {
    const int n = static_cast<int>(w.size());
    double best = std::numeric_limits<double>::infinity();
    std::function<void(int, int, double)> go = [&](int i, int r, double mx) {
        if (r == parts - 1) {
            double s = 0.0;
            for (int k = i; k < n; ++k)
                s += w[static_cast<std::size_t>(k)];
            best = std::min(best, std::max(mx, s));
            return;
        }
        double s = 0.0;
        for (int j = i; j <= n; ++j) {
            go(j, r + 1, std::max(mx, s));
            if (j < n)
                s += w[static_cast<std::size_t>(j)];
        }
    };
    go(0, 0, 0.0);
    return best;
}

void test_cut() {
    const std::vector<std::vector<double>> sets = {
        {1, 1, 1, 1},
        {5, 1, 1, 1, 1, 1},
        {1, 2, 3, 4, 5, 6, 7},
        {9, 1, 1, 1, 1, 1, 1, 9},
        {0, 0, 3, 0, 0},
        {2.5, 0.1, 7.0, 3.3, 3.3, 0.2, 1.1, 4.0},
        {1},
        {},
    };
    for (std::size_t q = 0; q < sets.size(); ++q) {
        const std::vector<double>& w = sets[q];
        const int n = static_cast<int>(w.size());
        for (int parts = 1; parts <= 7; ++parts) {
            const std::vector<int> cut = contiguous_cut(w, parts);
            const std::string tag = "set " + std::to_string(q) + ", " + std::to_string(parts) + " runs";
            check(static_cast<int>(cut.size()) == parts + 1 && cut.front() == 0 && cut.back() == n, tag + ": bounds");
            double mx = 0.0;
            int empty = 0;
            bool trailing = true;
            for (int r = 0; r < parts; ++r) {
                check(cut[static_cast<std::size_t>(r)] <= cut[static_cast<std::size_t>(r) + 1], tag + ": order");
                double s = 0.0;
                for (int k = cut[static_cast<std::size_t>(r)]; k < cut[static_cast<std::size_t>(r) + 1]; ++k)
                    s += w[static_cast<std::size_t>(k)];
                mx = std::max(mx, s);
                if (cut[static_cast<std::size_t>(r)] == cut[static_cast<std::size_t>(r) + 1])
                    ++empty;
                else if (empty > 0)
                    trailing = false;
            }
            const double best = best_cut(w, parts);
            check(mx <= best * (1.0 + 1e-12) + 1e-300,
                  tag + ": largest run " + std::to_string(mx) + " above " + std::to_string(best));
            check(empty == std::max(parts - n, 0), tag + ": " + std::to_string(empty) + " empty runs");
            check(trailing, tag + ": an empty run before a held one");
        }
    }
}

// The sectors (N, 2Sz) of a block of `orbs` spatial orbitals with dimension len(N, 2Sz) = 1 + N + |2Sz|.
BlockShape shape_of(int orbs) {
    BlockShape s;
    int at = 0;
    for (int n = 0; n <= 2 * orbs; ++n)
        for (int sz = -std::min(n, 2 * orbs - n); sz <= std::min(n, 2 * orbs - n); sz += 2) {
            SecRange r;
            r.q = SZ{n, sz};
            r.start = at;
            r.len = 1 + n + std::abs(sz);
            at += r.len;
            s.secs.push_back(r);
        }
    return s;
}

void test_layout() {
    const SymmetryRules& rules = symmetry_rules(SymMode::U1);
    const int nd = rules.n_dot_states;
    const BlockShape X = shape_of(3), Y = shape_of(4);
    // the expected blocks
    std::set<std::tuple<int, int, int>> want; // (unit, bra, ket)
    for (int a = 0; a < nd; ++a)
        for (int b = 0; b < nd; ++b)
            for (const SecRange& y : Y.secs)
                for (std::size_t x = 0; x < X.secs.size(); ++x)
                    for (std::size_t x2 = 0; x2 < X.secs.size(); ++x2)
                        if (rules.fuses_to(X.secs[x].q, rules.dot_qn(a), y.q)
                            && rules.fuses_to(X.secs[x2].q, rules.dot_qn(b), y.q))
                            want.insert({a * nd + b, static_cast<int>(x), static_cast<int>(x2)});
    std::vector<Grid> grids;
    for (int np = 1; np <= 7; ++np)
        grids.push_back({np, 1});
    for (const Grid& g : {Grid{1, 2}, Grid{1, 4}, Grid{2, 2}, Grid{2, 3}, Grid{3, 2}})
        grids.push_back(g);
    for (const Grid& grid : grids) {
        const int np = grid.rows * grid.cols;
        const std::string tag =
            std::to_string(np) + " pieces (" + std::to_string(grid.rows) + " x " + std::to_string(grid.cols) + ")";
        const HFactorLayout lay = h_factor_layout(rules, X, Y, grid);
        const int nx = static_cast<int>(X.secs.size());
        check(static_cast<int>(lay.col_cut.size()) == grid.cols + 1 && lay.col_cut.front() == 0
                  && lay.col_cut.back() == nx && std::is_sorted(lay.col_cut.begin(), lay.col_cut.end()),
              tag + ": the column runs");
        for (int c = 0; c < grid.cols; ++c) {
            int next = lay.col_cut[static_cast<std::size_t>(c)];
            for (int r = 0; r < grid.rows; ++r) {
                const std::array<int, 2>& run = lay.run[static_cast<std::size_t>(grid.at(r, c))];
                check(run[0] == next && run[1] >= run[0], tag + ": the pieces of a column in row order");
                next = run[1];
            }
            check(next == lay.col_cut[static_cast<std::size_t>(c) + 1], tag + ": the pieces cover their column");
        }
        std::set<std::tuple<int, int, int>> got;
        double work = 0.0, worst = 0.0;
        for (int r = 0; r < np; ++r) {
            long off = 0;
            for (int b = lay.first[static_cast<std::size_t>(r)]; b < lay.first[static_cast<std::size_t>(r) + 1]; ++b) {
                const HFactorLayout::Block& k = lay.blocks[static_cast<std::size_t>(b)];
                check(
                    k.bra >= lay.run[static_cast<std::size_t>(r)][0] && k.bra < lay.run[static_cast<std::size_t>(r)][1],
                    tag + ": a block outside its piece's rows");
                check(lay.col_of(k.bra) == grid.col_of(r), tag + ": a block outside its piece's column");
                check(k.off == off, tag + ": blocks not back to back");
                check(k.rows == X.secs[static_cast<std::size_t>(k.bra)].len
                          && k.cols == X.secs[static_cast<std::size_t>(k.ket)].len,
                      tag + ": block dimensions");
                off += static_cast<long>(k.rows) * k.cols;
                check(got.insert({k.unit, k.bra, k.ket}).second, tag + ": a block twice");
            }
            check(off == lay.len[static_cast<std::size_t>(r)], tag + ": piece length");
            work += lay.work[static_cast<std::size_t>(r)];
            worst = std::max(worst, lay.work[static_cast<std::size_t>(r)]);
            // the slabs: whole blocks, in order, within the budget unless a block alone is larger
            const long budget = 64;
            int next = lay.first[static_cast<std::size_t>(r)];
            for (const std::array<int, 2>& sl : h_factor_slabs(lay, r, budget)) {
                check(sl[0] == next && sl[1] > sl[0], tag + ": slabs in order");
                long n = 0;
                for (int b = sl[0]; b < sl[1]; ++b)
                    n += static_cast<long>(lay.blocks[static_cast<std::size_t>(b)].rows)
                         * lay.blocks[static_cast<std::size_t>(b)].cols;
                check(n <= budget || sl[1] - sl[0] == 1, tag + ": a slab above the budget");
                next = sl[1];
            }
            check(next == lay.first[static_cast<std::size_t>(r) + 1], tag + ": slabs cover the piece");
        }
        check(got == want, tag + ": the blocks are not the sector pairs of the kept sectors");
        std::printf("  %s: %zu blocks, largest piece's work / mean %.3f\n",
                    tag.c_str(),
                    lay.blocks.size(),
                    work > 0.0 ? worst * np / work : 0.0);
    }
}

} // namespace

int main() {
    test_cut();
    test_layout();
    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
