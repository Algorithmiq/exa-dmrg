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

#include "compop/renorm/h_factors.hpp"

#include <algorithm>
#include <map>
#include <tuple>

#include "compop/decimate/renorm_bs.hpp"

namespace compop {

namespace {

// The runs a greedy cut needs when no run may exceed `bound`.
int runs_within(const std::vector<double>& work, double bound) {
    int runs = 1;
    double s = 0.0;
    for (const double w : work) {
        if (s > 0.0 && s + w > bound) {
            ++runs;
            s = w;
        }
        else {
            s += w;
        }
    }
    return runs;
}

} // namespace

std::vector<int> contiguous_cut(const std::vector<double>& work, int parts) {
    const int n = static_cast<int>(work.size());
    parts = std::max(parts, 1);
    std::vector<int> cut(static_cast<std::size_t>(parts) + 1, n);
    cut[0] = 0;
    double hi = 0.0, lo = 0.0;
    for (const double w : work) {
        hi += std::max(w, 0.0);
        lo = std::max(lo, w);
    }
    // The least bound a greedy cut into `parts` runs meets lies in [largest item, total]: bisect it.
    double bound = hi;
    if (runs_within(work, lo) <= parts)
        bound = lo;
    else
        for (int it = 0; it < 200; ++it) {
            const double mid = lo + 0.5 * (hi - lo);
            if (mid <= lo || mid >= hi)
                break;
            if (runs_within(work, mid) <= parts)
                hi = mid;
            else
                lo = mid;
            bound = hi;
        }
    // Greedy under the bound; a run leaves at least one item for every later run, and the last
    // takes the rest.
    int i = 0;
    for (int r = 0; r < parts; ++r) {
        cut[static_cast<std::size_t>(r)] = i;
        if (r == parts - 1) {
            i = n;
            break;
        }
        const int later = parts - r - 1;
        double s = 0.0;
        bool took = false;
        while (i < n) {
            if (took && (s + work[static_cast<std::size_t>(i)] > bound || n - i - 1 < later))
                break;
            s += work[static_cast<std::size_t>(i)];
            took = true;
            ++i;
        }
    }
    cut[static_cast<std::size_t>(parts)] = n;
    return cut;
}

int HFactorLayout::col_of(int x) const {
    return static_cast<int>(std::upper_bound(col_cut.begin(), col_cut.end(), x) - col_cut.begin()) - 1;
}

HFactorLayout h_factor_layout(int n_dot,
                              const std::vector<int>& xlen,
                              const std::vector<int>& ylen,
                              const std::vector<std::vector<std::vector<int>>>& feed,
                              const Grid& grid) {
    const int pr = std::max(grid.rows, 1), pc = std::max(grid.cols, 1), np = pr * pc;
    const int nx = static_cast<int>(xlen.size()), ny = static_cast<int>(ylen.size());
    // Every block once, with the projection flops of the kept sectors it reaches: stage 1
    // F·C_b (rows × cols times cols × len y), stage 2 C_aᵀ·P1 (len y × rows times rows × len y).
    std::map<std::tuple<int, int, int>, double> blk; // (bra, unit, ket) → flops
    for (int a = 0; a < n_dot; ++a)
        for (int b = 0; b < n_dot; ++b)
            for (int y = 0; y < ny; ++y) {
                const double ly = ylen[static_cast<std::size_t>(y)];
                for (const int x : feed[static_cast<std::size_t>(a)][static_cast<std::size_t>(y)])
                    for (const int x2 : feed[static_cast<std::size_t>(b)][static_cast<std::size_t>(y)]) {
                        const double r = xlen[static_cast<std::size_t>(x)], c = xlen[static_cast<std::size_t>(x2)];
                        blk[{x, a * n_dot + b, x2}] += 2.0 * r * c * ly + 2.0 * ly * r * ly;
                    }
            }
    std::vector<double> sector_work(static_cast<std::size_t>(nx), 0.0);
    for (const auto& [k, w] : blk)
        sector_work[static_cast<std::size_t>(std::get<0>(k))] += w;
    HFactorLayout lay;
    lay.col_cut = contiguous_cut(sector_work, pc);
    lay.run.assign(static_cast<std::size_t>(np), {0, 0});
    std::vector<int> piece_of(static_cast<std::size_t>(nx), 0);
    for (int c = 0; c < pc; ++c) {
        const int lo = lay.col_cut[static_cast<std::size_t>(c)], hi = lay.col_cut[static_cast<std::size_t>(c) + 1];
        const std::vector<double> w(sector_work.begin() + lo, sector_work.begin() + hi);
        const std::vector<int> sub = contiguous_cut(w, pr);
        for (int r = 0; r < pr; ++r) {
            const int q = grid.at(r, c);
            const std::array<int, 2> run{lo + sub[static_cast<std::size_t>(r)],
                                         lo + sub[static_cast<std::size_t>(r) + 1]};
            lay.run[static_cast<std::size_t>(q)] = run;
            for (int x = run[0]; x < run[1]; ++x)
                piece_of[static_cast<std::size_t>(x)] = q;
        }
    }
    lay.len.assign(static_cast<std::size_t>(np), 0);
    lay.work.assign(static_cast<std::size_t>(np), 0.0);
    std::vector<std::vector<HFactorLayout::Block>> per(static_cast<std::size_t>(np));
    for (const auto& [k, w] : blk) {
        const int bra = std::get<0>(k);
        const int q = piece_of[static_cast<std::size_t>(bra)];
        HFactorLayout::Block b;
        b.unit = std::get<1>(k);
        b.bra = bra;
        b.ket = std::get<2>(k);
        b.rows = xlen[static_cast<std::size_t>(bra)];
        b.cols = xlen[static_cast<std::size_t>(b.ket)];
        b.off = lay.len[static_cast<std::size_t>(q)];
        lay.len[static_cast<std::size_t>(q)] += static_cast<long>(b.rows) * b.cols;
        lay.work[static_cast<std::size_t>(q)] += w;
        per[static_cast<std::size_t>(q)].push_back(b);
    }
    lay.first.assign(static_cast<std::size_t>(np) + 1, 0);
    for (int q = 0; q < np; ++q) {
        lay.first[static_cast<std::size_t>(q)] = static_cast<int>(lay.blocks.size());
        lay.blocks.insert(lay.blocks.end(),
                          per[static_cast<std::size_t>(q)].begin(),
                          per[static_cast<std::size_t>(q)].end());
    }
    lay.first[static_cast<std::size_t>(np)] = static_cast<int>(lay.blocks.size());
    return lay;
}

HFactorLayout h_factor_layout(const BlockC& C, const Grid& grid) {
    const int nd = static_cast<int>(C.slice.size());
    std::vector<int> xlen, ylen;
    for (const SecRange& s : C.blockSecs)
        xlen.push_back(s.len);
    for (const SecRange& s : C.keptSecs)
        ylen.push_back(s.len);
    std::vector<std::vector<std::vector<int>>> feed(static_cast<std::size_t>(nd),
                                                    std::vector<std::vector<int>>(ylen.size()));
    for (int a = 0; a < nd; ++a) {
        const BlockSparseOp& sl = C.slice[static_cast<std::size_t>(a)];
        for (int j = 0; j < sl.nblocks(); ++j)
            feed[static_cast<std::size_t>(a)][static_cast<std::size_t>(sl.ket[static_cast<std::size_t>(j)])].push_back(
                sl.bra[static_cast<std::size_t>(j)]);
    }
    return h_factor_layout(nd, xlen, ylen, feed, grid);
}

HFactorLayout h_factor_layout(const SymmetryRules& rules, const BlockShape& X, const BlockShape& Y, const Grid& grid) {
    const int nd = rules.n_dot_states;
    std::vector<int> xlen, ylen;
    for (const SecRange& s : X.secs)
        xlen.push_back(s.len);
    for (const SecRange& s : Y.secs)
        ylen.push_back(s.len);
    std::vector<std::vector<std::vector<int>>> feed(static_cast<std::size_t>(nd),
                                                    std::vector<std::vector<int>>(ylen.size()));
    std::map<int, std::vector<int>> by_n; // the block's sectors by particle number
    for (std::size_t x = 0; x < X.secs.size(); ++x)
        by_n[X.secs[x].q.n].push_back(static_cast<int>(x));
    for (int a = 0; a < nd; ++a)
        for (std::size_t y = 0; y < Y.secs.size(); ++y) {
            const auto it = by_n.find(Y.secs[y].q.n - rules.dot_qn(a).n);
            if (it == by_n.end() || !Y.secs[y].len)
                continue;
            for (const int x : it->second)
                if (X.secs[static_cast<std::size_t>(x)].len
                    && rules.fuses_to(X.secs[static_cast<std::size_t>(x)].q, rules.dot_qn(a), Y.secs[y].q))
                    feed[static_cast<std::size_t>(a)][y].push_back(x);
        }
    return h_factor_layout(nd, xlen, ylen, feed, grid);
}

std::vector<std::array<int, 2>> h_factor_slabs(const HFactorLayout& lay, int piece, long budget) {
    std::vector<std::array<int, 2>> slabs;
    const int b0 = lay.first[static_cast<std::size_t>(piece)], b1 = lay.first[static_cast<std::size_t>(piece) + 1];
    long n = 0;
    for (int b = b0; b < b1; ++b) {
        const HFactorLayout::Block& k = lay.blocks[static_cast<std::size_t>(b)];
        const long len = static_cast<long>(k.rows) * k.cols;
        if (slabs.empty() || n + len > budget) {
            slabs.push_back({b, b});
            n = 0;
        }
        slabs.back()[1] = b + 1;
        n += len;
    }
    return slabs;
}

} // namespace compop
