// The S-split placement (place_s_parts): every key's parts tile its rows and keep its cost, the
// parts fill the least loaded ranks first, the forced minimum cuts keys, and the result depends on
// the input only.
// Usage: test_compop_s_split
#include <cmath>
#include <cstdio>
#include <vector>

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
