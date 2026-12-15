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

#include "compop/store/row_tiles.hpp"

#include <algorithm>

namespace compop {

std::pair<int, int> RowTiles::rows_of(int rank, const SecRange& sec) const {
    const int s0 = sec.start, s1 = sec.start + sec.len;
    for (int t = 0; t < tiles(); ++t) {
        if (holder[static_cast<std::size_t>(t)] != rank)
            continue;
        const int lo = std::max(s0, row[static_cast<std::size_t>(t)]);
        const int hi = std::min(s1, row[static_cast<std::size_t>(t) + 1]);
        if (hi > lo)
            return {lo - s0, hi - s0};
    }
    return {0, 0};
}

std::vector<RowPart> RowTiles::parts(const SecRange& sec) const {
    std::vector<RowPart> v;
    const int s0 = sec.start, s1 = sec.start + sec.len;
    for (int t = 0; t < tiles(); ++t) {
        const int lo = std::max(s0, row[static_cast<std::size_t>(t)]);
        const int hi = std::min(s1, row[static_cast<std::size_t>(t) + 1]);
        if (hi > lo)
            v.push_back({holder[static_cast<std::size_t>(t)], lo - s0, hi - s0});
    }
    return v;
}

std::size_t RowTiles::doubles_of(int rank,
                                 const std::vector<std::array<int, 4>>& blocks,
                                 const std::vector<SecRange>& secs) const {
    std::size_t n = 0;
    for (const std::array<int, 4>& b : blocks) {
        const auto [lo, hi] = rows_of(rank, secs[static_cast<std::size_t>(b[0])]);
        n += static_cast<std::size_t>(hi - lo) * static_cast<std::size_t>(b[3]);
    }
    return n;
}

long RowTiles::flat_at(int t, const std::vector<std::array<int, 4>>& blocks, const std::vector<SecRange>& secs) const {
    const int at = row[static_cast<std::size_t>(t)];
    long n = 0;
    for (const std::array<int, 4>& b : blocks) {
        const SecRange& s = secs[static_cast<std::size_t>(b[0])];
        const int rows = std::min(std::max(at - s.start, 0), b[2]);
        n += static_cast<long>(rows) * b[3];
    }
    return n;
}

RowTiles row_tiles(const std::vector<std::array<int, 4>>& blocks,
                   const std::vector<SecRange>& secs,
                   const std::vector<int>& holders) {
    RowTiles t;
    if (holders.empty())
        return t;
    // every row of the layout: the flat doubles up to its end and the basis row after it
    std::vector<long> end_at;
    std::vector<int> end_pos;
    int first = 0, last = 0;
    long at = 0;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const SecRange& s = secs[static_cast<std::size_t>(blocks[i][0])];
        if (i == 0)
            first = s.start;
        last = s.start + s.len;
        for (int r = 0; r < blocks[i][2]; ++r) {
            at += blocks[i][3];
            end_at.push_back(at);
            end_pos.push_back(s.start + r + 1);
        }
    }
    const int n = static_cast<int>(end_at.size()), p = static_cast<int>(holders.size());
    t.row.push_back(first);
    int k = 0; // the rows before the last cut
    for (int j = 1; j < p; ++j) {
        // the row end nearest the even share (the lower one of two as near)
        const long want = at * j / p;
        int c = static_cast<int>(std::lower_bound(end_at.begin(), end_at.end(), want) - end_at.begin());
        if (c < n) {
            const long below = c > 0 ? end_at[static_cast<std::size_t>(c) - 1] : 0;
            if (end_at[static_cast<std::size_t>(c)] - want < want - below)
                ++c;
        }
        // with at least as many rows as holders every tile keeps a row
        const int lo = n >= p ? k + 1 : k, hi = n >= p ? n - (p - j) : n;
        k = std::clamp(c, lo, hi);
        t.row.push_back(k > 0 ? end_pos[static_cast<std::size_t>(k) - 1] : first);
    }
    t.row.push_back(std::max(last, t.row.back()));
    t.holder = holders;
    return t;
}

std::size_t HeldRows::doubles() const {
    std::size_t n = 0;
    for (const Win& w : win)
        n += w.m.data().size();
    return n;
}

const HeldRows::Win* HeldRows::find(int bra, int ket) const {
    for (const Win& w : win)
        if (w.bra == bra && w.ket == ket)
            return &w;
    return nullptr;
}

HeldRows held_rows(const BlockSparseOp& op, const std::vector<SecRange>& secs, const RowTiles& tiles, int rank) {
    HeldRows h;
    for (int x = 0; x < op.nblocks(); ++x) {
        const std::size_t xs = static_cast<std::size_t>(x);
        const auto [lo, hi] = tiles.rows_of(rank, secs[static_cast<std::size_t>(op.bra[xs])]);
        if (hi <= lo)
            continue;
        const DenseMatrix& m = op.blk[xs];
        HeldRows::Win w;
        w.bra = op.bra[xs];
        w.ket = op.ket[xs];
        w.r0 = lo;
        w.m = DenseMatrix(hi - lo, m.cols(), 0.0);
        std::copy(m.data().begin() + static_cast<std::ptrdiff_t>(lo) * m.cols(),
                  m.data().begin() + static_cast<std::ptrdiff_t>(hi) * m.cols(),
                  w.m.data().begin());
        h.win.push_back(std::move(w));
    }
    return h;
}

} // namespace compop

namespace compop {

HeldRows held_from_flat(const RowTiles& tiles,
                        int t,
                        const std::vector<std::array<int, 4>>& blocks,
                        const std::vector<SecRange>& secs,
                        const double* flat) {
    HeldRows h;
    const int r0 = tiles.row[static_cast<std::size_t>(t)], r1 = tiles.row[static_cast<std::size_t>(t) + 1];
    long at = 0;
    for (const std::array<int, 4>& b : blocks) {
        const SecRange& s = secs[static_cast<std::size_t>(b[0])];
        const int lo = std::min(std::max(r0 - s.start, 0), b[2]), hi = std::min(std::max(r1 - s.start, 0), b[2]);
        if (hi <= lo)
            continue;
        HeldRows::Win w;
        w.bra = b[0];
        w.ket = b[1];
        w.r0 = lo;
        w.m = DenseMatrix(hi - lo, b[3], 0.0);
        const long n = static_cast<long>(hi - lo) * b[3];
        std::copy(flat + at, flat + at + n, w.m.data().begin());
        at += n;
        h.win.push_back(std::move(w));
    }
    return h;
}

} // namespace compop
