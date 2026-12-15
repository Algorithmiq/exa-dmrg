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

#include "compop/renorm/grow_box.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <utility>

#include "compop/decimate/renorm_bs.hpp"
#include "compop/util/config.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

namespace {
// The largest divisor of n not above cap (1 at least).
int divisor_at_most(int n, int cap) {
    for (int d = std::min(n, cap); d > 1; --d)
        if (n % d == 0)
            return d;
    return 1;
}
} // namespace

GrowBoxShape grow_box_shape(int want, int cols, int np) {
    GrowBoxShape s;
    s.g = divisor_at_most(std::max(np, 1), std::max(want, 1));
    s.cb = cols > 0 ? divisor_at_most(s.g, cols) : 1;
    s.cx = s.g / s.cb;
    s.pick = cols <= 0 && s.g > 1;
    return s;
}

GrowBoxShape grow_box_of(const RunContext& run) {
    if (run.cfg.grow_box <= 1 || run.comm.size <= 1 || run.sym.spin_adapted() || run.cfg.grow_panels != 0)
        return {};
    return grow_box_shape(run.cfg.grow_box, run.cfg.grow_box_cols, run.comm.size);
}

std::vector<std::vector<int>> grow_box_rows(const std::vector<SecRange>& secs,
                                            const std::vector<double>& work,
                                            int cx) {
    const int ns = static_cast<int>(secs.size());
    std::vector<int> order(static_cast<std::size_t>(ns));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const SZ& qa = secs[static_cast<std::size_t>(a)].q;
        const SZ& qb = secs[static_cast<std::size_t>(b)].q;
        return std::make_pair(qa.n, qa.two_sz) < std::make_pair(qb.n, qb.two_sz);
    });
    // the weight before each sector in that order
    std::vector<double> pre(static_cast<std::size_t>(ns) + 1, 0.0);
    for (int i = 0; i < ns; ++i) {
        const int s = order[static_cast<std::size_t>(i)];
        pre[static_cast<std::size_t>(i) + 1] =
            pre[static_cast<std::size_t>(i)]
            + work[static_cast<std::size_t>(s)] * secs[static_cast<std::size_t>(s)].len;
    }
    const double total = pre[static_cast<std::size_t>(ns)];
    // cut p (1 ≤ p < cx): the row boundary (position in the order, rows of that sector before it)
    // nearest p·total/cx; positions never decrease
    std::vector<std::pair<int, int>> cut(static_cast<std::size_t>(cx) + 1, {0, 0});
    cut[static_cast<std::size_t>(cx)] = {ns, 0};
    std::pair<int, int> last{0, 0};
    for (int p = 1; p < cx; ++p) {
        const double t = total * p / cx;
        std::pair<int, int> best = last;
        double bd = -1.0;
        for (int i = last.first; i < ns; ++i) {
            const int s = order[static_cast<std::size_t>(i)];
            const int len = secs[static_cast<std::size_t>(s)].len;
            const double w = work[static_cast<std::size_t>(s)];
            const int lo = i == last.first ? last.second : 0;
            // the boundary after r rows of this sector, r in [lo, len]
            int r = lo;
            if (w > 0.0)
                r = std::clamp(static_cast<int>(std::lround((t - pre[static_cast<std::size_t>(i)]) / w)), lo, len);
            for (const int rr : {r, std::max(lo, r - 1), std::min(len, r + 1)}) {
                const double d = std::fabs(pre[static_cast<std::size_t>(i)] + w * rr - t);
                const std::pair<int, int> at{i, rr};
                if (bd < 0.0 || d < bd || (d == bd && at < best)) {
                    bd = d;
                    best = at;
                }
            }
            if (pre[static_cast<std::size_t>(i) + 1] >= t)
                break;
        }
        cut[static_cast<std::size_t>(p)] = best;
        last = best;
    }
    std::vector<std::vector<int>> bounds(static_cast<std::size_t>(ns),
                                         std::vector<int>(static_cast<std::size_t>(cx) + 1, 0));
    for (int i = 0; i < ns; ++i) {
        const int s = order[static_cast<std::size_t>(i)];
        const int len = secs[static_cast<std::size_t>(s)].len;
        for (int p = 0; p <= cx; ++p) {
            const std::pair<int, int>& c = cut[static_cast<std::size_t>(p)];
            bounds[static_cast<std::size_t>(s)][static_cast<std::size_t>(p)] = c.first < i   ? 0
                                                                               : c.first > i ? len
                                                                                             : c.second;
        }
    }
    return bounds;
}

std::vector<std::vector<int>> grow_box_cols(const std::vector<int>& len, int cb) {
    std::vector<std::vector<int>> bounds(len.size(), std::vector<int>(static_cast<std::size_t>(cb) + 1, 0));
    for (std::size_t y = 0; y < len.size(); ++y)
        for (int p = 0; p <= cb; ++p)
            bounds[y][static_cast<std::size_t>(p)] = static_cast<int>(static_cast<long>(len[y]) * p / cb);
    return bounds;
}

std::vector<double> grow_box_row_work(const BlockC& C) {
    std::vector<double> work(C.blockSecs.size(), 0.0);
    for (const BlockSparseOp& sl : C.slice)
        for (int j = 0; j < sl.nblocks(); ++j)
            work[static_cast<std::size_t>(sl.bra[static_cast<std::size_t>(j)])] +=
                sl.blk[static_cast<std::size_t>(j)].cols();
    return work;
}

std::vector<double> grow_box_row_work(const SymmetryRules& rules, const BlockShape& X, const BlockShape& Y) {
    std::vector<double> work(X.secs.size(), 0.0);
    for (int a = 0; a < rules.n_dot_states; ++a)
        for (std::size_t x = 0; x < X.secs.size(); ++x)
            for (const SecRange& ys : Y.secs)
                if (X.secs[x].len && ys.len && rules.fuses_to(X.secs[x].q, rules.dot_qn(a), ys.q))
                    work[x] += ys.len;
    return work;
}

double grow_box_reach(const std::vector<SecRange>& secs, const std::vector<double>& work, int cx) {
    if (secs.empty())
        return 1.0;
    const std::vector<std::vector<int>> rows = grow_box_rows(secs, work, cx);
    int n0 = secs.front().q.n, n1 = n0;
    for (const SecRange& r : secs) {
        n0 = std::min(n0, r.q.n);
        n1 = std::max(n1, r.q.n);
    }
    // the isometry's elements per particle number
    std::vector<double> by_n(static_cast<std::size_t>(n1 - n0) + 1, 0.0);
    double total = 0.0;
    for (std::size_t s = 0; s < secs.size(); ++s) {
        const double w = work[s] * secs[s].len;
        by_n[static_cast<std::size_t>(secs[s].q.n - n0)] += w;
        total += w;
    }
    if (total <= 0.0)
        return 1.0;
    double best = 0.0;
    for (int px = 0; px < cx; ++px) {
        std::vector<char> hit(by_n.size(), 0);
        for (std::size_t s = 0; s < secs.size(); ++s)
            if (rows[s][static_cast<std::size_t>(px) + 1] > rows[s][static_cast<std::size_t>(px)])
                hit[static_cast<std::size_t>(secs[s].q.n - n0)] = 1;
        double reach = 0.0;
        const int nn = static_cast<int>(by_n.size());
        for (int n = 0; n < nn; ++n)
            for (int m = std::max(0, n - 2); m <= std::min(nn - 1, n + 2); ++m)
                if (hit[static_cast<std::size_t>(m)]) {
                    reach += by_n[static_cast<std::size_t>(n)];
                    break;
                }
        best = std::max(best, reach / total);
    }
    return best;
}

double GrowBoxIso::elems() const {
    double n = 0.0;
    for (std::size_t s = 0; s < secs.size(); ++s)
        n += work[s] * secs[s].len;
    return n;
}

GrowBoxIso grow_box_iso(const BlockC& C) {
    GrowBoxIso iso;
    iso.secs = C.blockSecs;
    iso.work = grow_box_row_work(C);
    iso.klen.reserve(C.keptSecs.size());
    for (const SecRange& y : C.keptSecs)
        iso.klen.push_back(y.len);
    iso.feed.assign(C.keptSecs.size(), {});
    for (const BlockSparseOp& sl : C.slice)
        for (int j = 0; j < sl.nblocks(); ++j)
            iso.feed[static_cast<std::size_t>(sl.ket[static_cast<std::size_t>(j)])].push_back(
                sl.bra[static_cast<std::size_t>(j)]);
    return iso;
}

GrowBoxIso grow_box_iso(const SymmetryRules& rules, const BlockShape& X, const BlockShape& Y) {
    GrowBoxIso iso;
    iso.secs = X.secs;
    iso.work = grow_box_row_work(rules, X, Y);
    iso.klen.reserve(Y.secs.size());
    for (const SecRange& y : Y.secs)
        iso.klen.push_back(y.len);
    iso.feed.assign(Y.secs.size(), {});
    for (int a = 0; a < rules.n_dot_states; ++a)
        for (std::size_t x = 0; x < X.secs.size(); ++x)
            for (std::size_t y = 0; y < Y.secs.size(); ++y)
                if (X.secs[x].len && Y.secs[y].len && rules.fuses_to(X.secs[x].q, rules.dot_qn(a), Y.secs[y].q))
                    iso.feed[y].push_back(static_cast<int>(x));
    return iso;
}

double grow_box_spread(const GrowBoxIso& iso, int cx) {
    const std::vector<std::vector<int>> rows = grow_box_rows(iso.secs, iso.work, cx);
    double sum = 0.0, weight = 0.0;
    std::vector<char> hit(static_cast<std::size_t>(cx));
    for (std::size_t y = 0; y < iso.klen.size(); ++y) {
        std::fill(hit.begin(), hit.end(), 0);
        for (const int x : iso.feed[y])
            for (int p = 0; p < cx; ++p)
                if (rows[static_cast<std::size_t>(x)][static_cast<std::size_t>(p) + 1]
                    > rows[static_cast<std::size_t>(x)][static_cast<std::size_t>(p)])
                    hit[static_cast<std::size_t>(p)] = 1;
        const double w = static_cast<double>(iso.klen[y]) * iso.klen[y];
        sum += w * static_cast<double>(std::count(hit.begin(), hit.end(), 1));
        weight += w;
    }
    return weight > 0.0 ? sum / weight : 1.0;
}

GrowBoxPlan grow_box_plan(const GrowBoxIso& iso, GrowBoxShape cfg, double facs, double outs, double iso_cap) {
    GrowBoxPlan plan;
    plan.t_none = iso.elems();
    const double c = plan.t_none;
    plan.forced = iso_cap > 0.0 && c > iso_cap;
    // the shapes in order of preference: by cost, those whose pieces fit the cap first when forced, and
    // the least pieces when none fits
    bool any = false, fits = false;
    for (int d = 1; d <= cfg.g; ++d) {
        if (cfg.g % d != 0 || (!cfg.pick && d != cfg.cb))
            continue;
        const int cx = cfg.g / d;
        const double phi = grow_box_reach(iso.secs, iso.work, cx), psi = grow_box_spread(iso, cx);
        const double pieces = d == 1 ? phi * c : c / cx + phi * c / d;
        const double t = pieces + d * facs + psi * outs;
        const bool f = plan.forced && pieces <= iso_cap;
        const bool better = !any || (f != fits ? f : (plan.forced && !fits ? pieces < plan.pieces : t < plan.t_box));
        if (better) {
            any = true;
            fits = f;
            plan.t_box = t;
            plan.pieces = pieces;
            plan.reach = phi;
            plan.spread = psi;
            plan.shape = {cfg.g, cx, d, false};
        }
    }
    if (cfg.pick && !plan.forced && plan.t_none <= plan.t_box)
        plan.shape = GrowBoxShape{};
    return plan;
}

GrowBox grow_box(const BlockC& C, GrowBoxShape shape, int rank) {
    GrowBox box;
    box.shape = shape;
    box.base = rank / shape.g * shape.g;
    const int loc = rank - box.base;
    box.x = loc / shape.cb;
    box.b = loc % shape.cb;
    box.rows = grow_box_rows(C.blockSecs, grow_box_row_work(C), shape.cx);
    std::vector<int> klen;
    klen.reserve(C.keptSecs.size());
    for (const SecRange& s : C.keptSecs)
        klen.push_back(s.len);
    box.cols = grow_box_cols(klen, shape.cb);
    return box;
}

std::size_t grow_box_iso_doubles(const SymmetryRules& rules,
                                 const BlockShape& X,
                                 const BlockShape& Y,
                                 GrowBoxShape shape,
                                 int rank) {
    const int nx = static_cast<int>(X.secs.size()), ny = static_cast<int>(Y.secs.size());
    // the isometry's blocks: per dot state the kept sector each block sector feeds
    std::vector<std::vector<int>> feeds(static_cast<std::size_t>(nx));
    for (int a = 0; a < rules.n_dot_states; ++a)
        for (int x = 0; x < nx; ++x)
            for (int y = 0; y < ny; ++y) {
                const SecRange& xs = X.secs[static_cast<std::size_t>(x)];
                const SecRange& ys = Y.secs[static_cast<std::size_t>(y)];
                if (xs.len && ys.len && rules.fuses_to(xs.q, rules.dot_qn(a), ys.q))
                    feeds[static_cast<std::size_t>(x)].push_back(y);
            }
    const std::vector<double> work = grow_box_row_work(rules, X, Y);
    const std::vector<std::vector<int>> rows = grow_box_rows(X.secs, work, shape.cx);
    const int loc = rank % shape.g, px = loc / shape.cb;
    double bra = 0.0, ket = 0.0;
    std::vector<char> reach(static_cast<std::size_t>(nx), 0);
    for (int x = 0; x < nx; ++x) {
        const int r = rows[static_cast<std::size_t>(x)][static_cast<std::size_t>(px) + 1]
                      - rows[static_cast<std::size_t>(x)][static_cast<std::size_t>(px)];
        if (r == 0)
            continue;
        bra += static_cast<double>(r) * work[static_cast<std::size_t>(x)];
        for (int z = 0; z < nx; ++z)
            if (std::abs(X.secs[static_cast<std::size_t>(z)].q.n - X.secs[static_cast<std::size_t>(x)].q.n) <= 2)
                reach[static_cast<std::size_t>(z)] = 1;
    }
    for (int z = 0; z < nx; ++z)
        if (reach[static_cast<std::size_t>(z)])
            for (const int y : feeds[static_cast<std::size_t>(z)])
                ket += static_cast<double>(X.secs[static_cast<std::size_t>(z)].len)
                       * ((Y.secs[static_cast<std::size_t>(y)].len + shape.cb - 1) / shape.cb);
    return static_cast<std::size_t>(shape.cb == 1 ? ket : bra + ket);
}

} // namespace compop
