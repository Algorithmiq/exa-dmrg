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

// The geometry of the grow's box (Config::grow_box), single rank, no device:
//   shape: the group is the largest divisor of the rank count not above the request, the column
//     windows the largest divisor of the group not above the request (0: picked per projection);
//   rows: every row of every sector in exactly one panel, the panels contiguous in (N, 2Sz, row) order,
//     each within one row's weight of the even share, the same cut from a second call;
//   columns: every kept sector's columns in cb windows, each within one column of even;
//   reach: a single panel reaches the whole isometry, every panel at most all of it;
//   spread: one panel feeds every kept sector once, cx panels at most cx times;
//   plan: the cheapest shape of the cost model (checked against every divisor), the configured shape
//     when the windows are fixed, no box when the factors outweigh the isometry unless the isometry is
//     above the cap (then the cheapest box whose pieces fit it, else the least pieces), a box of 16
//     without factors; the windows never grow with the factor volume and no box stays no box;
//   isometry pieces from the shapes: the unsplit box reads the isometry once, rows only never more, a
//     box of four panels or more less per rank.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "compop/core/symmetry.hpp"
#include "compop/memory/shape.hpp"
#include "compop/renorm/grow_box.hpp"

using namespace compop;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}

void test_shape() {
    struct Case {
        int want, cols, np, g, cx, cb;
        bool pick;
    };
    const std::vector<Case> cases = {
        {1, 0, 4, 1, 1, 1, false},
        {4, 0, 1, 1, 1, 1, false},
        {2, 0, 4, 2, 2, 1, true},
        {2, 2, 4, 2, 1, 2, false},
        {4, 0, 4, 4, 4, 1, true},
        {4, 1, 4, 4, 4, 1, false},
        {4, 4, 4, 4, 1, 4, false},
        {4, 3, 4, 4, 2, 2, false},
        {4, 0, 6, 3, 3, 1, true},
        {8, 0, 8, 8, 8, 1, true},
        {16, 4, 16, 16, 4, 4, false},
        {16, 3, 12, 12, 4, 3, false},
        {5, 0, 3, 3, 3, 1, true},
        {64, 8, 512, 64, 8, 8, false},
    };
    for (const Case& c : cases) {
        const GrowBoxShape s = grow_box_shape(c.want, c.cols, c.np);
        const std::string tag =
            "shape want " + std::to_string(c.want) + " cols " + std::to_string(c.cols) + " np " + std::to_string(c.np);
        check(s.g == c.g && s.cx == c.cx && s.cb == c.cb && s.pick == c.pick,
              tag + ": got " + std::to_string(s.g) + " = " + std::to_string(s.cx) + " x " + std::to_string(s.cb)
                  + (s.pick ? " picked" : ""));
        check(s.cx * s.cb == s.g && c.np % s.g == 0, tag + ": the box does not tile the ranks");
    }
}

// Sectors of a block of `orbs` spatial orbitals, in a scrambled order, with length 1 + N + |2Sz| + salt.
std::vector<SecRange> sectors(int orbs, int salt) {
    std::vector<SecRange> v;
    for (int n = 0; n <= 2 * orbs; ++n)
        for (int sz = -std::min(n, 2 * orbs - n); sz <= std::min(n, 2 * orbs - n); sz += 2) {
            SecRange r;
            r.q = SZ{n, sz};
            r.len = 1 + n + std::abs(sz) + (salt * (n + 3 * sz + 7)) % 5;
            v.push_back(r);
        }
    std::reverse(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2));
    int at = 0;
    for (SecRange& r : v) {
        r.start = at;
        at += r.len;
    }
    return v;
}

void test_rows() {
    for (int orbs = 1; orbs <= 4; ++orbs)
        for (int salt = 0; salt < 3; ++salt) {
            const std::vector<SecRange> secs = sectors(orbs, salt);
            const int ns = static_cast<int>(secs.size());
            std::vector<double> work(static_cast<std::size_t>(ns));
            for (int s = 0; s < ns; ++s)
                work[static_cast<std::size_t>(s)] = salt == 2 && s % 4 == 1 ? 0.0 : 1.0 + (s * 7 + salt) % 9;
            std::vector<int> order(static_cast<std::size_t>(ns));
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                const SZ& qa = secs[static_cast<std::size_t>(a)].q;
                const SZ& qb = secs[static_cast<std::size_t>(b)].q;
                return std::make_pair(qa.n, qa.two_sz) < std::make_pair(qb.n, qb.two_sz);
            });
            double total = 0.0, wmax = 0.0;
            for (int s = 0; s < ns; ++s) {
                total += work[static_cast<std::size_t>(s)] * secs[static_cast<std::size_t>(s)].len;
                wmax = std::max(wmax, work[static_cast<std::size_t>(s)]);
            }
            for (int cx = 1; cx <= 7; ++cx) {
                const std::string tag = std::to_string(orbs) + " orbitals, salt " + std::to_string(salt) + ", "
                                        + std::to_string(cx) + " panels";
                const std::vector<std::vector<int>> rows = grow_box_rows(secs, work, cx);
                check(rows == grow_box_rows(secs, work, cx), tag + ": not the same cut twice");
                check(static_cast<int>(rows.size()) == ns, tag + ": a sector without bounds");
                std::vector<double> held(static_cast<std::size_t>(cx), 0.0);
                int panel = 0; // the panel of the row walked last, in (N, 2Sz, row) order
                bool contiguous = true, cover = true;
                for (const int s : order) {
                    const std::vector<int>& b = rows[static_cast<std::size_t>(s)];
                    const int len = secs[static_cast<std::size_t>(s)].len;
                    if (static_cast<int>(b.size()) != cx + 1 || b.front() != 0 || b.back() != len) {
                        cover = false;
                        continue;
                    }
                    for (int r = 0; r < len; ++r) {
                        int in = 0, p_of = -1;
                        for (int p = 0; p < cx; ++p)
                            if (b[static_cast<std::size_t>(p)] <= r && r < b[static_cast<std::size_t>(p) + 1]) {
                                ++in;
                                p_of = p;
                            }
                        if (in != 1) {
                            cover = false;
                            continue;
                        }
                        if (p_of < panel)
                            contiguous = false;
                        panel = p_of;
                        held[static_cast<std::size_t>(p_of)] += work[static_cast<std::size_t>(s)];
                    }
                }
                check(cover, tag + ": a row in no panel or in two");
                check(contiguous, tag + ": the panels are not contiguous in (N, 2Sz, row) order");
                for (int p = 0; p < cx; ++p)
                    check(std::fabs(held[static_cast<std::size_t>(p)] - total / cx) <= wmax * (1.0 + 1e-12),
                          tag + ": panel " + std::to_string(p) + " holds "
                              + std::to_string(held[static_cast<std::size_t>(p)]) + " of an even "
                              + std::to_string(total / cx));
            }
        }
}

void test_cols() {
    const std::vector<int> len = {0, 1, 2, 3, 7, 10, 64, 129};
    for (int cb = 1; cb <= 5; ++cb) {
        const std::vector<std::vector<int>> c = grow_box_cols(len, cb);
        for (std::size_t y = 0; y < len.size(); ++y) {
            const std::string tag = "length " + std::to_string(len[y]) + ", " + std::to_string(cb) + " windows";
            const std::vector<int>& b = c[y];
            check(static_cast<int>(b.size()) == cb + 1 && b.front() == 0 && b.back() == len[y], tag + ": bounds");
            for (int p = 0; p < cb; ++p) {
                const int w = b[static_cast<std::size_t>(p) + 1] - b[static_cast<std::size_t>(p)];
                check(w >= len[y] / cb && w <= (len[y] + cb - 1) / cb, tag + ": a window of " + std::to_string(w));
            }
        }
    }
}

// The sectors of a block of `orbs` spatial orbitals with length 1 + N + |2Sz|, in (N, 2Sz) order.
BlockShape shape_of(int orbs) {
    BlockShape s;
    for (const SecRange& r : sectors(orbs, 0))
        s.secs.push_back(r);
    std::sort(s.secs.begin(), s.secs.end(), [](const SecRange& a, const SecRange& b) {
        return std::make_pair(a.q.n, a.q.two_sz) < std::make_pair(b.q.n, b.q.two_sz);
    });
    int at = 0;
    for (SecRange& r : s.secs) {
        r.start = at;
        at += r.len;
    }
    return s;
}

// The isometry pieces and the cost of shape (g / d) x d in the plan's model, recomputed from reach and
// spread.
double plan_pieces(const GrowBoxIso& iso, int g, int d) {
    const int cx = g / d;
    const double c = iso.elems(), phi = grow_box_reach(iso.secs, iso.work, cx);
    return d == 1 ? phi * c : c / cx + phi * c / d;
}
double plan_cost(const GrowBoxIso& iso, int g, int d, double facs, double outs) {
    return plan_pieces(iso, g, d) + d * facs + grow_box_spread(iso, g / d) * outs;
}

void test_reach_spread() {
    for (int orbs = 1; orbs <= 4; ++orbs)
        for (int salt = 0; salt < 2; ++salt) {
            const std::vector<SecRange> secs = sectors(orbs, salt);
            std::vector<double> work(secs.size());
            for (std::size_t s = 0; s < secs.size(); ++s)
                work[s] = 1.0 + static_cast<double>((s * 5 + static_cast<std::size_t>(salt)) % 7);
            const std::string tag = std::to_string(orbs) + " orbitals, salt " + std::to_string(salt);
            check(std::fabs(grow_box_reach(secs, work, 1) - 1.0) < 1e-12, tag + ": one panel reaches less than all");
            for (int cx = 2; cx <= 16; ++cx) {
                const double r = grow_box_reach(secs, work, cx);
                check(r > 0.0 && r <= 1.0 + 1e-12,
                      tag + ", " + std::to_string(cx) + " panels: reach " + std::to_string(r));
            }
        }
    const SymmetryRules& rules = symmetry_rules(SymMode::U1);
    for (int orbs = 1; orbs <= 5; ++orbs) {
        const GrowBoxIso iso = grow_box_iso(rules, shape_of(orbs), shape_of(orbs + 1));
        const std::string tag = std::to_string(orbs) + " orbitals";
        check(std::fabs(grow_box_spread(iso, 1) - 1.0) < 1e-12,
              tag + ": one panel spreads " + std::to_string(grow_box_spread(iso, 1)));
        for (int cx = 2; cx <= 16; ++cx) {
            const double p = grow_box_spread(iso, cx);
            check(p >= 1.0 - 1e-12 && p <= cx + 1e-12,
                  tag + ", " + std::to_string(cx) + " panels: spread " + std::to_string(p));
        }
    }
}

void test_plan() {
    const SymmetryRules& rules = symmetry_rules(SymMode::U1);
    for (const int orbs : {1, 3, 5, 6}) {
        const GrowBoxIso iso = grow_box_iso(rules, shape_of(orbs), shape_of(orbs + 1));
        const double c = iso.elems();
        const std::string tag = std::to_string(orbs) + " orbitals";
        for (const int g : {2, 4, 6, 8, 16}) {
            const std::string gt = tag + ", group " + std::to_string(g);
            const GrowBoxShape picked = grow_box_shape(g, 0, g);
            // the cheapest shape of the model, every divisor tried
            for (const double f : {0.0, 1e-3, 0.03, 0.1, 0.3, 1.0}) {
                const GrowBoxPlan p = grow_box_plan(iso, picked, f * c, f * c, 0.0);
                int best = 1;
                for (int d = 2; d <= g; ++d)
                    if (g % d == 0 && plan_cost(iso, g, d, f * c, f * c) < plan_cost(iso, g, best, f * c, f * c))
                        best = d;
                const double t = plan_cost(iso, g, best, f * c, f * c);
                check(std::fabs(p.t_box - t) <= 1e-12 * t && p.t_none == c,
                      gt + ", factors " + std::to_string(f) + " ‖C‖: T_box " + std::to_string(p.t_box) + ", least "
                          + std::to_string(t));
                const bool box = t < c;
                check(box ? p.shape.g == g && p.shape.cb == best && p.shape.cx * best == g : p.shape.g == 1,
                      gt + ", factors " + std::to_string(f) + " ‖C‖: " + std::to_string(p.shape.cx) + " x "
                          + std::to_string(p.shape.cb) + " of " + std::to_string(p.shape.g));
            }
            // fixed windows: that shape whatever it costs
            for (int cb = 1; cb <= g; ++cb) {
                if (g % cb != 0)
                    continue;
                const GrowBoxPlan p = grow_box_plan(iso, grow_box_shape(g, cb, g), 100.0 * c, 100.0 * c, 0.0);
                check(p.shape.g == g && p.shape.cb == cb && !p.shape.pick,
                      gt + ": fixed " + std::to_string(cb) + " windows not kept");
            }
            // the factors outweigh the isometry: no box, unless the isometry is above the cap
            const GrowBoxPlan none = grow_box_plan(iso, picked, 10.0 * c, 10.0 * c, 0.0);
            check(none.shape.g == 1 && !none.forced && none.t_none < none.t_box, gt + ": a box with factors 10 ‖C‖");
            const GrowBoxPlan forced = grow_box_plan(iso, picked, 10.0 * c, 10.0 * c, 0.5 * c);
            int fit = 0, least = 1;
            for (int d = 1; d <= g; ++d) {
                if (g % d != 0)
                    continue;
                if (plan_pieces(iso, g, d) <= 0.5 * c
                    && (fit == 0
                        || plan_cost(iso, g, d, 10.0 * c, 10.0 * c) < plan_cost(iso, g, fit, 10.0 * c, 10.0 * c)))
                    fit = d;
                if (plan_pieces(iso, g, d) < plan_pieces(iso, g, least))
                    least = d;
            }
            check(forced.shape.g == g && forced.forced && forced.shape.cb == (fit ? fit : least)
                      && forced.pieces == plan_pieces(iso, g, forced.shape.cb),
                  gt + ": above the cap " + std::to_string(forced.shape.cx) + " x " + std::to_string(forced.shape.cb)
                      + " of " + std::to_string(forced.shape.g) + ", expected windows "
                      + std::to_string(fit ? fit : least));
            // the windows never grow with the factors, and no box stays no box
            int last = g + 1;
            for (double f = 1e-4 * c; f <= 100.0 * c; f *= 1.5) {
                const GrowBoxPlan p = grow_box_plan(iso, picked, f, 0.0, 0.0);
                const int cb = p.shape.g > 1 ? p.shape.cb : 0;
                check(cb <= last, gt + ": more windows for more factors");
                last = cb;
            }
        }
        // without factors a box of 16 reads at most 2‖C‖/4 at 4 x 4: always a box
        const GrowBoxPlan p16 = grow_box_plan(iso, grow_box_shape(16, 0, 16), 0.0, 0.0, 0.0);
        check(p16.shape.g == 16 && p16.t_box < p16.t_none, tag + ": no box of 16 without factors");
        const GrowBoxPlan t = grow_box_plan(iso, grow_box_shape(16, 0, 16), 0.1 * c, 0.1 * c, 0.0);
        std::printf("  %s, group 16, ‖C‖ = 10 facs = 10 outs: %d x %d of %d, T_box/T_none %.2f (reach %.2f, spread "
                    "%.2f)\n",
                    tag.c_str(),
                    t.shape.cx,
                    t.shape.cb,
                    t.shape.g,
                    t.t_box / t.t_none,
                    t.reach,
                    t.spread);
    }
}

void test_iso() {
    const SymmetryRules& rules = symmetry_rules(SymMode::U1);
    const BlockShape X = shape_of(3), Y = shape_of(4);
    std::size_t total = 0;
    for (int a = 0; a < rules.n_dot_states; ++a)
        for (const SecRange& x : X.secs)
            for (const SecRange& y : Y.secs)
                if (rules.fuses_to(x.q, rules.dot_qn(a), y.q))
                    total += static_cast<std::size_t>(x.len) * static_cast<std::size_t>(y.len);
    const std::size_t one = grow_box_iso_doubles(rules, X, Y, GrowBoxShape{}, 0);
    check(one == total, "one rank: the isometry once, " + std::to_string(one) + " of " + std::to_string(total));
    std::vector<double> work(X.secs.size(), 0.0);
    for (int a = 0; a < rules.n_dot_states; ++a)
        for (std::size_t x = 0; x < X.secs.size(); ++x)
            for (const SecRange& y : Y.secs)
                if (rules.fuses_to(X.secs[x].q, rules.dot_qn(a), y.q))
                    work[x] += y.len;
    check(grow_box_row_work(rules, X, Y) == work, "the row weights from the shapes");
    for (const GrowBoxShape& sh : {grow_box_shape(2, 1, 2),
                                   grow_box_shape(4, 2, 4),
                                   grow_box_shape(4, 1, 4),
                                   grow_box_shape(4, 4, 4),
                                   grow_box_shape(16, 4, 16)}) {
        const std::string tag = std::to_string(sh.cx) + " x " + std::to_string(sh.cb);
        std::size_t mx = 0;
        for (int r = 0; r < sh.g; ++r)
            mx = std::max(mx, grow_box_iso_doubles(rules, X, Y, sh, r));
        if (sh.cb == 1)
            check(mx <= one, tag + ": rows only read " + std::to_string(mx) + ", the isometry " + std::to_string(one));
        if (sh.cx >= 4)
            check(mx < one, tag + ": a rank reads " + std::to_string(mx) + ", the unsplit box " + std::to_string(one));
        std::printf("  %s: largest share of the isometry read %.2f\n",
                    tag.c_str(),
                    static_cast<double>(mx) / static_cast<double>(total));
    }
}

} // namespace

int main() {
    test_shape();
    test_rows();
    test_cols();
    test_reach_spread();
    test_plan();
    test_iso();
    if (g_fail) {
        std::printf("FAIL: test_compop_grow_box (%d)\n", g_fail);
        return 1;
    }
    std::printf("PASS: test_compop_grow_box\n");
    return 0;
}
