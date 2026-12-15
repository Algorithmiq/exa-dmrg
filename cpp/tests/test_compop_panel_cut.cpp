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

// The cut of the panel rule of the growth by panels (grow_panel_cut) on sector sets of several shapes
// (given out of (N, 2Sz) order, one label in two sectors, one sector holding most of the work) and rank
// counts below, at and above the sector count: every sector on one rank, the runs contiguous in
// (N, 2Sz) order and in rank order, the largest run's work the least any cut into np contiguous runs
// reaches (every cut enumerated), and every rank holding a sector while there are as many sectors as
// ranks. With more ranks than sectors the cut is sector-granular: at most one rank per sector holds rows.
//
// Usage: test_compop_panel_cut

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "compop/algebra/dotblocks.hpp"

using namespace compop;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}

struct Case {
    std::string name;
    std::vector<SecRange> kept;
    std::vector<double> work;
};

// The least largest run over every cut of the weights w (in order) into np contiguous runs, empty ones
// allowed.
double best_bound(const std::vector<double>& w, int np) {
    const int n = static_cast<int>(w.size());
    double best = std::numeric_limits<double>::infinity();
    std::function<void(int, int, double)> go = [&](int at, int left, double worst) {
        if (left == 1) {
            double run = 0.0;
            for (int k = at; k < n; ++k)
                run += w[static_cast<std::size_t>(k)];
            best = std::min(best, std::max(worst, run));
            return;
        }
        double run = 0.0;
        for (int end = at; end <= n; ++end) {
            if (end > at)
                run += w[static_cast<std::size_t>(end - 1)];
            if (std::max(worst, run) >= best)
                break;
            go(end, left - 1, std::max(worst, run));
        }
    };
    go(0, np, 0.0);
    return n == 0 ? 0.0 : best;
}

void run_case(const Case& c, int np) {
    const std::string tag = c.name + ", np " + std::to_string(np);
    const int nk = static_cast<int>(c.kept.size());
    const std::vector<int> h = grow_panel_cut(c.kept, c.work, np);
    check(static_cast<int>(h.size()) == nk, tag + ": one holder per sector");
    if (static_cast<int>(h.size()) != nk)
        return;
    for (int k = 0; k < nk; ++k)
        check(h[static_cast<std::size_t>(k)] >= 0 && h[static_cast<std::size_t>(k)] < np,
              tag + ": a holder out of range");
    // the sectors in (N, 2Sz) order, ties by index
    std::vector<int> order(static_cast<std::size_t>(nk));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const SZ& qa = c.kept[static_cast<std::size_t>(a)].q;
        const SZ& qb = c.kept[static_cast<std::size_t>(b)].q;
        return std::make_pair(qa.n, qa.two_sz) < std::make_pair(qb.n, qb.two_sz);
    });
    std::vector<double> w, load(static_cast<std::size_t>(np), 0.0);
    for (int i = 0; i < nk; ++i) {
        const int k = order[static_cast<std::size_t>(i)];
        w.push_back(c.work[static_cast<std::size_t>(k)]);
        load[static_cast<std::size_t>(h[static_cast<std::size_t>(k)])] += c.work[static_cast<std::size_t>(k)];
        if (i > 0)
            check(h[static_cast<std::size_t>(order[static_cast<std::size_t>(i - 1)])] <= h[static_cast<std::size_t>(k)],
                  tag + ": the runs are not contiguous in (N, 2Sz) order");
    }
    const double mx = nk ? *std::max_element(load.begin(), load.end()) : 0.0;
    const double opt = best_bound(w, np);
    check(mx == opt, tag + ": largest run " + std::to_string(mx) + ", least possible " + std::to_string(opt));
    const std::set<int> holding(h.begin(), h.end());
    if (nk >= np)
        check(static_cast<int>(holding.size()) == np, tag + ": a rank holds no sector");
    else
        check(static_cast<int>(holding.size()) <= nk, tag + ": more holders than sectors");
    const double mean = std::accumulate(load.begin(), load.end(), 0.0) / np;
    std::printf("  %s: largest run %.0f (least %.0f), mean %.1f, %zu of %d ranks hold rows\n",
                tag.c_str(),
                mx,
                opt,
                mean,
                holding.size(),
                np);
}

} // namespace

int main() {
    std::vector<Case> cases;
    {
        // a bell over N = 4..8 and 2Sz = -2, 0, 2, given in reverse order
        Case c{"bell", {}, {}};
        for (int n = 8; n >= 4; --n)
            for (int s = 2; s >= -2; s -= 2) {
                const int len = 1 + 6 - 2 * std::abs(n - 6) - std::abs(s);
                c.kept.push_back({SZ(n, s), 0, std::max(len, 1)});
                c.work.push_back(static_cast<double>(std::max(len, 1)) * 3 * std::max(len, 1));
            }
        cases.push_back(c);
    }
    {
        // pseudo-random weights, one label in two sectors
        Case c{"random", {}, {}};
        std::uint64_t x = 88172645463325252ull;
        for (int k = 0; k < 9; ++k) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            c.kept.push_back({SZ(3 + k % 4, (k % 3) * 2 - 2), 0, 1});
            c.work.push_back(static_cast<double>(1 + x % 50));
        }
        c.kept.push_back({SZ(4, 0), 0, 1});
        c.work.push_back(7.0);
        cases.push_back(c);
    }
    {
        // one sector with most of the work
        Case c{"one large", {}, {}};
        for (int k = 0; k < 6; ++k) {
            c.kept.push_back({SZ(k, 0), 0, 1});
            c.work.push_back(k == 2 ? 100.0 : 3.0);
        }
        cases.push_back(c);
    }
    cases.push_back({"three sectors", {{SZ(2, 0), 0, 1}, {SZ(1, 1), 0, 1}, {SZ(1, -1), 0, 1}}, {4.0, 2.0, 2.0}});
    cases.push_back({"one sector", {{SZ(0, 0), 0, 1}}, {1.0}});
    for (const Case& c : cases)
        for (int np : {1, 2, 3, 4, 5, 7})
            run_case(c, np);
    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
