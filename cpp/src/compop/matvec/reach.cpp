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

// The reads and writes of a matvec plan over its packed layout (matvec/reach.hpp).
#include "compop/matvec/reach.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "compop/matvec/plan.hpp"

namespace compop {

void PlanReach::Rect::add(const Rect& o) {
    if (o.empty())
        return;
    if (empty()) {
        *this = o;
        return;
    }
    r0 = std::min(r0, o.r0);
    r1 = std::max(r1, o.r1);
    c0 = std::min(c0, o.c0);
    c1 = std::max(c1, o.c1);
}

namespace {

// The rectangles one side of a plan touches, per block, deduplicated.
class Touch {
public:
    explicit Touch(const PsiLayout& L) : L_(L), seen_(L.blk.size()) {
        by_off_.reserve(L.blk.size());
        for (std::size_t b = 0; b < L.blk.size(); ++b)
            if (L.blk[b].size() > 0)
                by_off_.push_back({L.blk[b].off, static_cast<int>(b)});
        std::sort(by_off_.begin(), by_off_.end());
    }
    // rows × cols doubles at packed offset off, ld doubles apart.
    void add(long off, int rows, int cols, long ld) {
        if (rows <= 0 || cols <= 0)
            return;
        const auto it = std::upper_bound(by_off_.begin(),
                                         by_off_.end(),
                                         std::pair<long, int>{off, static_cast<int>(L_.blk.size())});
        if (it == by_off_.begin())
            return;
        const int b = std::prev(it)->second;
        const PsiLayout::Blk& k = L_.blk[static_cast<std::size_t>(b)];
        const long rel = off - k.off;
        PlanReach::Rect r;
        r.r0 = static_cast<int>(rel / k.cols);
        r.c0 = static_cast<int>(rel % k.cols);
        r.r1 = r.r0 + rows;
        r.c1 = r.c0 + cols;
        // a rectangle the block's stride does not describe: the whole block
        if ((ld != k.cols && rows > 1) || r.r1 > k.rows || r.c1 > k.cols)
            r = {0, k.rows, 0, k.cols};
        std::set<std::array<int, 4>>& s = seen_[static_cast<std::size_t>(b)];
        s.insert({r.r0, r.r1, r.c0, r.c1});
    }
    // The rectangles per block and the exact unions.
    void finish(std::vector<PlanReach::Rect>& box, long& boxed, long& exact, bool unions) const {
        box.assign(L_.blk.size(), PlanReach::Rect{});
        boxed = exact = 0;
        for (std::size_t b = 0; b < L_.blk.size(); ++b) {
            const std::set<std::array<int, 4>>& s = seen_[b];
            if (s.empty())
                continue;
            for (const auto& a : s)
                box[b].add({a[0], a[1], a[2], a[3]});
            boxed += box[b].size();
            if (!unions || s.size() == 1 || box[b].size() == 0) {
                exact += box[b].size();
                continue;
            }
            // the union on a mask of the bounding rectangle
            const PlanReach::Rect& bb = box[b];
            const int w = bb.c1 - bb.c0;
            std::vector<char> m(static_cast<std::size_t>(bb.size()), 0);
            for (const auto& a : s)
                for (int r = a[0]; r < a[1]; ++r)
                    std::fill(
                        m.begin() + static_cast<std::ptrdiff_t>((r - bb.r0) * static_cast<long>(w) + a[2] - bb.c0),
                        m.begin() + static_cast<std::ptrdiff_t>((r - bb.r0) * static_cast<long>(w) + a[3] - bb.c0),
                        1);
            exact += std::count(m.begin(), m.end(), 1);
        }
    }

private:
    const PsiLayout& L_;
    std::vector<std::pair<long, int>> by_off_;
    std::vector<std::set<std::array<int, 4>>> seen_;
};

} // namespace

PlanReach plan_reach(const MatvecPlan& p, bool exact) {
    Touch in(p.psi), out(p.psi);
    for (const MatvecPlan::G1& e : p.g1) {
        if (e.op_left) // op(B) · Ψ: k rows × cols of Ψ
            in.add(e.a_off, e.k, e.cols, e.a_ld);
        else // Ψ · op(B): rows × k of Ψ
            in.add(e.a_off, e.rows, e.k, e.a_ld);
    }
    for (const MatvecPlan::G2& e : p.g2) {
        if (!e.b_psi)
            continue;
        if (e.op_right) // Ψ · op(A): rows × k
            in.add(e.b_off, e.rows, e.k, e.psi_ld());
        else // op(A) · Ψ: k rows × cols
            in.add(e.b_off, e.k, e.cols, e.psi_ld());
    }
    for (const MatvecPlan::Red& r : p.red) {
        if (r.s_rows > 0) {
            const long at = r.s_off + static_cast<long>(r.r0) * r.s_cols + r.c0;
            out.add(at, r.rows, r.cols, r.s_cols);
        }
        else {
            out.add(r.s_off, r.rows, r.cols, r.cols);
        }
    }
    PlanReach pr;
    in.finish(pr.in, pr.in_box, pr.in_exact, exact);
    out.finish(pr.out, pr.out_box, pr.out_exact, exact);
    return pr;
}

namespace {

// The compact form of one side: per block its rectangle's offset in the compact buffer, the
// segments, and the lookup of a packed offset's block.
struct Compact {
    std::vector<long> base; // per block (-1: nothing)
    std::vector<std::pair<long, int>> by_off;

    Compact(const PsiLayout& L,
            const std::vector<PlanReach::Rect>& rect,
            std::vector<long>& off,
            std::vector<long>& len,
            std::vector<long>& pos,
            long& n) {
        base.assign(L.blk.size(), -1);
        for (std::size_t b = 0; b < L.blk.size(); ++b)
            if (L.blk[b].size() > 0)
                by_off.push_back({L.blk[b].off, static_cast<int>(b)});
        std::sort(by_off.begin(), by_off.end());
        off.clear();
        len.clear();
        pos.clear();
        n = 0;
        // a segment that continues the last one in both orders extends it
        const auto push = [&](long o, long l) {
            if (!off.empty() && off.back() + len.back() == o && pos.back() + len.back() == n) {
                len.back() += l;
            }
            else {
                off.push_back(o);
                len.push_back(l);
                pos.push_back(n);
            }
            n += l;
        };
        for (const auto& [o, b] : by_off) {
            const PlanReach::Rect& r = rect[static_cast<std::size_t>(b)];
            if (r.empty())
                continue;
            const PsiLayout::Blk& k = L.blk[static_cast<std::size_t>(b)];
            base[static_cast<std::size_t>(b)] = n;
            if (r.c0 == 0 && r.c1 == k.cols) {
                push(k.off + static_cast<long>(r.r0) * k.cols, static_cast<long>(r.r1 - r.r0) * k.cols);
                continue;
            }
            for (int row = r.r0; row < r.r1; ++row)
                push(k.off + static_cast<long>(row) * k.cols + r.c0, r.c1 - r.c0);
        }
    }
    int block_of(long x) const {
        const auto it = std::upper_bound(by_off.begin(), by_off.end(), std::pair<long, int>{x, INT_MAX});
        if (it == by_off.begin())
            throw std::logic_error("make_reach_plan: an offset before the first block");
        return std::prev(it)->second;
    }
};

} // namespace

void make_reach_plan(MatvecPlan& p) {
    if (p.vw.count() != 1 || p.vw.win[0].lo != 0 || p.vw.win[0].pos != 0 || p.vw.win[0].spos != 0)
        throw std::logic_error("make_reach_plan: the plan is not of one window over the whole vector");
    const PlanReach pr = plan_reach(p, false);
    VecReach& v = p.reach;
    const Compact in(p.psi, pr.in, v.in_off, v.in_len, v.in_pos, v.in_n);
    const Compact out(p.psi, pr.out, v.out_off, v.out_len, v.out_pos, v.out_n);
    // Ψ at packed offset x of a read of nr rows and nc columns with stride ld: its compact offset
    // and stride
    const auto read = [&](long x, int ld, int nr, int nc) -> std::pair<long, int> {
        const int b = in.block_of(x);
        const PsiLayout::Blk& k = p.psi.blk[static_cast<std::size_t>(b)];
        const PlanReach::Rect& r = pr.in[static_cast<std::size_t>(b)];
        const long rel = x - k.off;
        const int row = static_cast<int>(rel / k.cols), col = static_cast<int>(rel % k.cols);
        const int w = r.c1 - r.c0;
        if (ld != k.cols || row < r.r0 || row + nr > r.r1 || col < r.c0 || col + nc > r.c1)
            throw std::logic_error("make_reach_plan: a read outside its block's rectangle");
        return {in.base[static_cast<std::size_t>(b)] + static_cast<long>(row - r.r0) * w + (col - r.c0), w};
    };
    for (MatvecPlan::G1& e : p.g1) {
        if (e.rows <= 0 || e.cols <= 0 || e.k <= 0)
            continue;
        const auto [x, w] = e.op_left ? read(e.a_off, e.a_ld, e.k, e.cols) : read(e.a_off, e.a_ld, e.rows, e.k);
        e.a_off = x;
        e.a_ld = w;
    }
    for (MatvecPlan::G2& e : p.g2) {
        if (!e.b_psi || e.rows <= 0 || e.cols <= 0 || e.k <= 0)
            continue;
        const auto [x, w] =
            e.op_right ? read(e.b_off, e.psi_ld(), e.rows, e.k) : read(e.b_off, e.psi_ld(), e.k, e.cols);
        e.b_off = x;
        e.b_ld = w == (e.op_right ? e.k : e.cols) ? 0 : w;
    }
    for (MatvecPlan::Red& e : p.red) {
        if (e.rows <= 0 || e.cols <= 0)
            continue;
        const int b = out.block_of(e.s_off);
        const PsiLayout::Blk& k = p.psi.blk[static_cast<std::size_t>(b)];
        const PlanReach::Rect& r = pr.out[static_cast<std::size_t>(b)];
        if (e.s_off != k.off)
            throw std::logic_error("make_reach_plan: a reduction entry not at its block's start");
        e.s_off = out.base[static_cast<std::size_t>(b)];
        if (r.r0 == 0 && r.c0 == 0 && r.r1 == k.rows && r.c1 == k.cols)
            continue;
        if (e.s_rows == 0) {
            e.r0 = 0;
            e.c0 = 0;
        }
        e.r0 -= r.r0;
        e.c0 -= r.c0;
        e.s_rows = r.r1 - r.r0;
        e.s_cols = r.c1 - r.c0;
        if (e.r0 < 0 || e.c0 < 0 || e.r0 + e.rows > e.s_rows || e.c0 + e.cols > e.s_cols)
            throw std::logic_error("make_reach_plan: a reduction entry outside its block's rectangle");
        p.sub_blocks = true;
    }
    v.on = true;
    // the buffers of one column; the longest σ window stays the window's (the same on every rank)
    p.vw.in_doubles = v.in_n;
    p.vw.sig_len = v.out_n;
}

} // namespace compop
