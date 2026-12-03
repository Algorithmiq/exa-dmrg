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
#include <algorithm>
#include <cmath>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "compop/dist/distribution.hpp"

using namespace compop;

namespace {

// 8 keys of 6 rows each, uneven rows.
SCost eight_keys() {
    SCost c;
    for (int i = 0; i < 4; ++i)
        for (int s = 0; s < 2; ++s)
            c.rows[{i, s}] = {1.0, 4.0, 2.0, 0.0, 3.0, 1.0 + i};
    return c;
}

double total_cost(const SCost& c) {
    double total = 0.0;
    for (const auto& kv : c.rows)
        for (double x : kv.second)
            total += x;
    return total;
}

// Every key's parts are ascending, tile [0, rows) and sum to the key's cost; returns the per-rank
// S work.
std::vector<double> verify(const SCost& c, const SSplit& sp, int np) {
    std::vector<double> w(static_cast<std::size_t>(np), 0.0);
    for (const auto& kv : c.rows) {
        const int key_i = kv.first[0], key_s = kv.first[1];
        CAPTURE(np, key_i, key_s);
        const std::vector<SPart>* ps = sp.parts(key_i, key_s);
        CHECK((ps && !ps->empty())); // every key has parts
        if (!ps)
            continue;
        int next = 0;
        for (const SPart& p : *ps) {
            CAPTURE(p.lo, p.hi, p.rank);
            CHECK((p.lo == next && p.hi > p.lo)); // parts tile the rows
            CHECK((p.rank >= 0 && p.rank < np));  // part rank in range
            for (int x = p.lo; x < p.hi; ++x)
                w[static_cast<std::size_t>(p.rank)] += kv.second[static_cast<std::size_t>(x)];
            next = p.hi;
        }
        CHECK(next == static_cast<int>(kv.second.size())); // parts cover every row
    }
    return w;
}

} // namespace

TEST_CASE("at fewer ranks than keys the keys stay whole and keep their cost") {
    const SCost c = eight_keys();
    const SSplit sp = place_s_parts(c, 2, 0);
    const std::vector<double> w = verify(c, sp, 2);
    CAPTURE(w[0], w[1]);
    CHECK(std::fabs(w[0] + w[1] - total_cost(c)) < 1e-12);
}

TEST_CASE("at more ranks than keys the keys are cut and the S work spreads") {
    const SCost c = eight_keys();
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
    CAPTURE(busy, mx / (sum / np));
    CHECK(busy > 8); // more ranks than keys get S work
    CHECK(std::fabs(sum - total_cost(c)) < 1e-12);
}

TEST_CASE("a loaded rank gets the parts last") {
    SCost f = eight_keys();
    f.load = {1000.0, 0.0, 0.0, 0.0};
    const SSplit sp = place_s_parts(f, 4, 0);
    const std::vector<double> w = verify(f, sp, 4);
    CAPTURE(w[0], w[1], w[2], w[3]);
    CHECK(w[0] == 0.0);
}

TEST_CASE("the forced minimum cuts every key") {
    const SCost c = eight_keys();
    const SSplit sp = place_s_parts(c, 4, 4);
    verify(c, sp, 4);
    int cut = 0;
    for (const auto& kv : sp.all())
        cut += kv.second.size() >= 2;
    CAPTURE(cut, sp.all().size());
    CHECK(cut == static_cast<int>(sp.all().size()));
    // rows() merges a rank's adjacent parts and covers the key once
    for (const auto& kv : sp.all()) {
        int covered = 0;
        for (int r = 0; r < 4; ++r)
            for (const auto& rg : sp.rows(kv.first[0], kv.first[1], r))
                covered += rg.second - rg.first;
        CAPTURE(kv.first[0], kv.first[1]);
        CHECK(covered == 6);
    }
}

// Two hosts of four ranks.
TEST_CASE("by host the parts of a key share a host and the keys are cut inside it") {
    const SCost c = eight_keys();
    const std::vector<int> host = {0, 0, 0, 0, 4, 4, 4, 4};
    const SSplit sp = place_s_parts(c, 8, 4, nullptr, &host);
    const std::vector<double> w = verify(c, sp, 8);
    int one_host = 0, cut = 0;
    for (const auto& kv : sp.all()) {
        bool same = true;
        for (const SPart& p : kv.second)
            same = same && host[static_cast<std::size_t>(p.rank)] == host[static_cast<std::size_t>(kv.second[0].rank)];
        one_host += same;
        cut += kv.second.size() >= 2;
    }
    double h0 = 0.0, h1 = 0.0;
    for (int r = 0; r < 8; ++r)
        (r < 4 ? h0 : h1) += w[static_cast<std::size_t>(r)];
    CAPTURE(one_host, cut, sp.all().size(), h0, h1);
    CHECK(one_host == static_cast<int>(sp.all().size())); // a key's parts share a host
    CHECK(cut == static_cast<int>(sp.all().size()));      // keys cut inside their host
    CHECK((h0 > 0.0 && h1 > 0.0));                        // both hosts get S work
}

TEST_CASE("the same input gives the same parts") {
    const SCost c = eight_keys();
    const SSplit a = place_s_parts(c, 16, 0), b = place_s_parts(c, 16, 0);
    bool same = a.all().size() == b.all().size();
    for (const auto& kv : a.all()) {
        const std::vector<SPart>* q = b.parts(kv.first[0], kv.first[1]);
        same = same && q && q->size() == kv.second.size();
        for (std::size_t k = 0; same && k < kv.second.size(); ++k)
            same = (*q)[k].rank == kv.second[k].rank && (*q)[k].lo == kv.second[k].lo && (*q)[k].hi == kv.second[k].hi;
    }
    CHECK(same);
}
