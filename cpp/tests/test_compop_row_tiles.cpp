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

// Row tiles of stored operators, single rank, no device: for keys of several shapes and 1 to 7 holders,
// the tiles are ascending, start at the key's first row and end at its last, every cut lies at a row
// end, every chunk is within one row of the even share (two rows where a holder takes a row to keep
// one), every holder holds rows while the key has at least as many rows as holders (also more holders
// than sectors, as at the chain's ends), the ranks' held doubles add up to the key, and the windows a
// rank holds put back together give every element of the key exactly once. The parts of a sector (how the
// cre/des region fills a slot from the tiles' holders) cover its rows once, in order, each the rows its
// holder holds, and a holder's window of a block starts at its part's first row and has its rows.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "compop/store/row_tiles.hpp"

using namespace compop;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}

struct Key {
    std::vector<SecRange> secs;
    std::vector<std::array<int, 4>> blocks; // bra, ket, rows, cols
};

// Sectors of the given lengths; a block on every sector with a positive column count.
Key make_key(const std::vector<int>& lens, const std::vector<int>& cols) {
    Key k;
    int at = 0;
    for (std::size_t s = 0; s < lens.size(); ++s) {
        SecRange r;
        r.q = SZ{static_cast<int>(s), 0};
        r.start = at;
        r.len = lens[s];
        at += lens[s];
        k.secs.push_back(r);
        if (cols[s] > 0)
            k.blocks.push_back({static_cast<int>(s), static_cast<int>(s), lens[s], cols[s]});
    }
    return k;
}

void test_key(const Key& k, const std::string& name, int slack = 1) {
    long total = 0;
    int widest = 0, rows = 0;
    for (const auto& b : k.blocks) {
        total += static_cast<long>(b[2]) * b[3];
        widest = std::max(widest, b[3]);
        rows += b[2];
    }
    BlockSparseOp op;
    double v = 0.0;
    for (const auto& b : k.blocks) {
        op.bra.push_back(b[0]);
        op.ket.push_back(b[1]);
        DenseMatrix m(b[2], b[3], 0.0);
        for (double& e : m.data())
            e = v += 1.0;
        op.blk.push_back(std::move(m));
    }
    for (int p = 1; p <= 7; ++p) {
        std::vector<int> holders;
        for (int j = 0; j < p; ++j)
            holders.push_back(2 * j + 1); // ranks 1, 3, 5, ...
        const std::string tag = name + ", " + std::to_string(p) + " holders";
        const RowTiles t = row_tiles(k.blocks, k.secs, holders);
        check(t.tiles() == p && static_cast<int>(t.row.size()) == p + 1, tag + ": tile count");
        check(t.row.front() == k.secs[static_cast<std::size_t>(k.blocks.front()[0])].start, tag + ": first row");
        const SecRange& ls = k.secs[static_cast<std::size_t>(k.blocks.back()[0])];
        check(t.row.back() == ls.start + ls.len, tag + ": last row");
        for (int j = 0; j < p; ++j)
            check(t.row[static_cast<std::size_t>(j)] <= t.row[static_cast<std::size_t>(j) + 1], tag + ": order");
        std::size_t held = 0;
        for (int j = 0; j < p; ++j) {
            const std::size_t d = t.doubles_of(holders[static_cast<std::size_t>(j)], k.blocks, k.secs);
            held += d;
            check(std::fabs(static_cast<double>(d) - static_cast<double>(total) / p) <= slack * widest + 1e-9,
                  tag + ": chunk " + std::to_string(j) + " of " + std::to_string(d) + " doubles");
            if (rows >= p)
                check(d > 0, tag + ": holder " + std::to_string(j) + " holds no row");
        }
        check(held == static_cast<std::size_t>(total), tag + ": the held doubles do not add up");
        check(t.doubles_of(0, k.blocks, k.secs) == 0, tag + ": a rank that is no holder holds rows");
        // the parts of every sector inside the tiles: its rows once, in order, each as its holder holds them
        for (const SecRange& sec : k.secs) {
            if (sec.start < t.row.front() || sec.start + sec.len > t.row.back())
                continue;
            const std::vector<RowPart> parts = t.parts(sec);
            int at = 0;
            for (const RowPart& pt : parts) {
                check(pt.lo == at && pt.hi > pt.lo, tag + ": the parts of a sector leave a gap or overlap");
                check(t.rows_of(pt.holder, sec) == std::pair<int, int>{pt.lo, pt.hi},
                      tag + ": a part is not the rows its holder holds");
                at = pt.hi;
            }
            check(at == sec.len, tag + ": the parts do not reach the sector's end");
        }
        for (int j = 0; j < p; ++j) {
            const int h = holders[static_cast<std::size_t>(j)];
            const HeldRows hr = held_rows(op, k.secs, t, h);
            for (const auto& b : k.blocks)
                for (const RowPart& pt : t.parts(k.secs[static_cast<std::size_t>(b[0])]))
                    if (pt.holder == h) {
                        const HeldRows::Win* w = hr.find(b[0], b[1]);
                        check(w && w->r0 == pt.lo && w->m.rows() == pt.hi - pt.lo,
                              tag + ": a holder's window is not its part");
                    }
        }
        // the windows back together
        std::vector<int> seen(static_cast<std::size_t>(v), 0);
        for (int rank = 0; rank < 2 * p + 1; ++rank)
            for (const HeldRows::Win& w : held_rows(op, k.secs, t, rank).win) {
                int x = 0;
                while (op.bra[static_cast<std::size_t>(x)] != w.bra)
                    ++x;
                const DenseMatrix& m = op.blk[static_cast<std::size_t>(x)];
                for (int r = 0; r < w.m.rows(); ++r)
                    for (int c = 0; c < w.m.cols(); ++c) {
                        const double e = w.m(r, c);
                        check(e == m(w.r0 + r, c), tag + ": a window's value");
                        ++seen[static_cast<std::size_t>(e) - 1];
                    }
            }
        check(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }),
              tag + ": not every element held exactly once");
    }
}

} // namespace

int main() {
    test_key(make_key({3, 2, 5, 2, 7}, {4, 0, 6, 1, 3}), "five sectors, one without a block");
    test_key(make_key({40}, {9}), "one sector");
    test_key(make_key({1, 1, 1}, {5, 5, 5}), "one row per sector");
    test_key(make_key({6, 4, 9, 3}, {2, 8, 5, 1}), "uneven rows");
    test_key(make_key({2, 3}, {4, 5}), "more holders than sectors");
    test_key(make_key({1, 2, 1}, {3, 2, 4}), "a chain end: four rows");
    test_key(make_key({1, 5, 1, 1}, {1, 60, 1, 1}), "one wide sector between short rows", 2);
    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
