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

// The S-split placement (place_s_parts): every key's parts tile its rows and keep its cost, the
// parts fill the least loaded ranks first, the forced minimum cuts keys, and the result depends on
// the input only.
// Usage: test_compop_s_split
#include <cmath>
#include <cstdio>
#include <vector>

#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"

using namespace compop;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("  FAIL %s\n", what);
        ++failures;
    }
}

// Every key's parts are ascending, tile [0, rows) and sum to the key's cost; returns the per-rank
// S work.
std::vector<double> verify(const SCost& c, const SSplit& sp, int np) {
    std::vector<double> w(static_cast<std::size_t>(np), 0.0);
    for (const auto& kv : c.rows) {
        const std::vector<SPart>* ps = sp.parts(kv.first[0], kv.first[1]);
        check(ps && !ps->empty(), "every key has parts");
        if (!ps)
            continue;
        int next = 0;
        for (const SPart& p : *ps) {
            check(p.lo == next && p.hi > p.lo, "parts tile the rows");
            check(p.rank >= 0 && p.rank < np, "part rank in range");
            for (int x = p.lo; x < p.hi; ++x)
                w[static_cast<std::size_t>(p.rank)] += kv.second[static_cast<std::size_t>(x)];
            next = p.hi;
        }
        check(next == static_cast<int>(kv.second.size()), "parts cover every row");
    }
    return w;
}

} // namespace

int main() {
    // The default: SU(2) below four keys a rank, U(1) when the ranks outnumber the keys.
    {
        const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
        const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
        check(!s_split_at(1, 4, -1, su2) && !s_split_at(1, 4, 2, su2), "one rank never splits");
        check(!s_split_at(4, 76, -1, su2), "SU(2) 19 keys a rank stay whole");
        check(!s_split_at(19, 76, -1, su2), "SU(2) four keys a rank stay whole");
        check(s_split_at(20, 76, -1, su2), "SU(2) below four keys a rank splits");
        check(!s_split_at(76, 152, -1, u1) && s_split_at(153, 152, -1, u1), "U(1) splits above one key a rank");
        check(s_split_at(2, 76, 2, su2) && !s_split_at(2, 76, 0, su2) && !s_split_at(2, 76, 1, su2),
              "explicit settings");
    }
    // 8 keys of 6 rows each, uneven rows.
    SCost c;
    for (int i = 0; i < 4; ++i)
        for (int s = 0; s < 2; ++s)
            c.rows[{i, s}] = {1.0, 4.0, 2.0, 0.0, 3.0, 1.0 + i};
    double total = 0.0;
    for (const auto& kv : c.rows)
        for (double x : kv.second)
            total += x;

    // Fewer ranks than keys: the keys stay whole.
    {
        const SSplit sp = place_s_parts(c, 2, 0);
        const std::vector<double> w = verify(c, sp, 2);
        check(std::fabs(w[0] + w[1] - total) < 1e-12, "cost conserved at np 2");
        std::printf("np 2: S work %.1f / %.1f\n", w[0], w[1]);
    }
    // More ranks than keys: keys are cut and the S work spreads over every rank.
    {
        const int np = 32;
        const SSplit sp = place_s_parts(c, np, 0);
        const std::vector<double> w = verify(c, sp, np);
        double mx = 0.0, sum = 0.0;
        int busy = 0;
        for (double x : w) {
            mx = std::max(mx, x);
            sum += x;
            busy += x > 0.0;
        }
        std::printf("np 32: busy ranks %d, max/mean %.2f\n", busy, mx / (sum / np));
        check(busy > 8, "more ranks than keys get S work");
        check(std::fabs(sum - total) < 1e-12, "cost conserved at np 32");
    }
    // The fill: a loaded rank gets the parts last.
    {
        SCost f = c;
        f.load = {1000.0, 0.0, 0.0, 0.0};
        const SSplit sp = place_s_parts(f, 4, 0);
        const std::vector<double> w = verify(f, sp, 4);
        check(w[0] == 0.0, "the loaded rank takes no part");
        std::printf("fill: S work %.1f %.1f %.1f %.1f\n", w[0], w[1], w[2], w[3]);
    }
    // The forced minimum: every key with enough nonzero rows is cut.
    {
        const SSplit sp = place_s_parts(c, 4, 4);
        verify(c, sp, 4);
        int cut = 0;
        for (const auto& kv : sp.all())
            cut += kv.second.size() >= 2;
        std::printf("forced 4 parts at np 4: %d of %zu keys cut\n", cut, sp.all().size());
        check(cut == static_cast<int>(sp.all().size()), "every key cut");
        // rows() merges a rank's adjacent parts
        for (const auto& kv : sp.all()) {
            int covered = 0;
            for (int r = 0; r < 4; ++r)
                for (const auto& rg : sp.rows(kv.first[0], kv.first[1], r))
                    covered += rg.second - rg.first;
            check(covered == 6, "rows() covers the key once");
        }
    }
    // By host (two hosts of four ranks): every key's parts share a host, the forced minimum still
    // cuts the keys inside it, and both hosts get S work.
    {
        const std::vector<int> host = {0, 0, 0, 0, 4, 4, 4, 4};
        const SSplit sp = place_s_parts(c, 8, 4, nullptr, &host);
        const std::vector<double> w = verify(c, sp, 8);
        int one_host = 0, cut = 0;
        for (const auto& kv : sp.all()) {
            bool same = true;
            for (const SPart& p : kv.second)
                same =
                    same && host[static_cast<std::size_t>(p.rank)] == host[static_cast<std::size_t>(kv.second[0].rank)];
            one_host += same;
            cut += kv.second.size() >= 2;
        }
        double h0 = 0.0, h1 = 0.0;
        for (int r = 0; r < 8; ++r)
            (r < 4 ? h0 : h1) += w[static_cast<std::size_t>(r)];
        std::printf("by host: %d of %zu keys on one host, %d cut, host S work %.1f / %.1f\n",
                    one_host,
                    sp.all().size(),
                    cut,
                    h0,
                    h1);
        check(one_host == static_cast<int>(sp.all().size()), "a key's parts share a host");
        check(cut == static_cast<int>(sp.all().size()), "keys cut inside their host");
        check(h0 > 0.0 && h1 > 0.0, "both hosts get S work");
    }
    // Deterministic: the same input gives the same parts.
    {
        const SSplit a = place_s_parts(c, 16, 0), b = place_s_parts(c, 16, 0);
        bool same = a.all().size() == b.all().size();
        for (const auto& kv : a.all()) {
            const std::vector<SPart>* q = b.parts(kv.first[0], kv.first[1]);
            same = same && q && q->size() == kv.second.size();
            for (std::size_t k = 0; same && k < kv.second.size(); ++k)
                same =
                    (*q)[k].rank == kv.second[k].rank && (*q)[k].lo == kv.second[k].lo && (*q)[k].hi == kv.second[k].hi;
        }
        check(same, "deterministic");
    }
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
