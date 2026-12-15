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

// The windows of the windowed matvec (matvec/windows.hpp): the cut into whole q-groups, the input
// sets and the slots of the input buffer.
#include "compop/matvec/windows.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/matvec/psi_layout.hpp"
#include "compop/util/config.hpp"

namespace compop {

int VecWindows::window_of(long x) const {
    int a = 0, b = count() - 1;
    while (a < b) {
        const int mid = (a + b + 1) / 2;
        if (win[static_cast<std::size_t>(mid)].lo <= x)
            a = mid;
        else
            b = mid - 1;
    }
    return a;
}

bool VecWindows::reads(int k, int j) const {
    const auto lo = in.begin() + in_lo[static_cast<std::size_t>(k)];
    const auto hi = in.begin() + in_lo[static_cast<std::size_t>(k) + 1];
    return std::binary_search(lo, hi, j);
}

std::uint64_t VecWindows::hash() const {
    std::uint64_t h = 1469598103934665603ull;
    const auto mix = [&h](long long x) {
        for (int i = 0; i < 8; ++i)
            h = (h ^ ((static_cast<std::uint64_t>(x) >> (8 * i)) & 0xffu)) * 1099511628211ull;
    };
    mix(np);
    mix(lean ? 1 : 0);
    mix(count());
    for (const Win& w : win) {
        mix(w.lo);
        mix(w.hi);
        mix(w.part);
        mix(w.pos);
        mix(w.spos);
        mix(w.first);
        mix(w.last);
    }
    for (int j : in)
        mix(j);
    return h;
}

std::vector<SZ> u1_group_shifts() {
    std::vector<SZ> s;
    for (int dn = -2; dn <= 2; ++dn)
        for (int ds = -2; ds <= 2; ++ds)
            if (((dn - ds) & 1) == 0)
                s.push_back(SZ(dn, ds));
    return s;
}

long vec_window_doubles(long cfg_doubles, long total) {
    if (cfg_doubles > 0)
        return cfg_doubles;
    return std::max((total + 7) / 8, 1L << 20);
}

bool vec_windows_on(const Config& cfg, bool spin_adapted, int np) {
    return cfg.mv_windows != 0 && (np > 1 || cfg.mv_windows == 2) && !spin_adapted && cfg.psi_qgroup != 0
           && !cfg.host_davidson;
}

VecWindows vec_windows_of(const SZ& target,
                          const std::vector<SecRange>& Ls,
                          const std::vector<SecRange>& Rs,
                          const Config& cfg,
                          int np) {
    const PsiLayout L = psi_layout_u1(target, Ls, Rs, PsiOrder::QGroup);
    if (L.total <= 0)
        return {};
    return plan_vec_windows(L,
                            u1_group_shifts(),
                            vec_window_doubles(cfg.mv_window_doubles, L.total),
                            np,
                            cfg.mv_window_lean != 0);
}

VecWindows plan_vec_windows(const PsiLayout& L, const std::vector<SZ>& shifts, long max_doubles, int np, bool lean) {
    if (L.order != PsiOrder::QGroup)
        throw std::logic_error("plan_vec_windows: the windows cut a layout in q-group order");
    VecWindows w;
    w.np = std::max(np, 1);
    w.lean = lean;
    const int ng = static_cast<int>(L.grp.size());
    std::vector<int> wof(static_cast<std::size_t>(ng), 0); // group → window
    for (int g = 0; g < ng;) {
        VecWindows::Win x;
        x.g_lo = g;
        x.lo = L.grp[static_cast<std::size_t>(g)].off;
        long len = L.grp[static_cast<std::size_t>(g)].len;
        for (++g; g < ng && len + L.grp[static_cast<std::size_t>(g)].len <= max_doubles; ++g)
            len += L.grp[static_cast<std::size_t>(g)].len;
        x.g_hi = g;
        x.hi = x.lo + len;
        x.b_lo = L.grp[static_cast<std::size_t>(x.g_lo)].b0;
        x.b_hi = L.grp[static_cast<std::size_t>(g - 1)].b1;
        x.part = (len + w.np - 1) / w.np;
        x.off = w.rows;
        w.rows += x.part;
        for (int h = x.g_lo; h < x.g_hi; ++h)
            wof[static_cast<std::size_t>(h)] = w.count();
        w.win.push_back(x);
    }
    // the input sets: the windows of the groups q − δ (the groups are in label order)
    const int m = w.count();
    w.in_lo.assign(static_cast<std::size_t>(m) + 1, 0);
    for (int k = 0; k < m; ++k) {
        std::vector<int> s;
        const VecWindows::Win& x = w.win[static_cast<std::size_t>(k)];
        for (int g = x.g_lo; g < x.g_hi; ++g)
            for (const SZ& d : shifts) {
                const SZ q = L.grp[static_cast<std::size_t>(g)].q - d;
                const auto it =
                    std::lower_bound(L.grp.begin(), L.grp.end(), q, [](const PsiLayout::Group& a, const SZ& b) {
                        return a.q < b;
                    });
                if (it != L.grp.end() && it->q == q)
                    s.push_back(wof[static_cast<std::size_t>(it - L.grp.begin())]);
            }
        std::sort(s.begin(), s.end());
        s.erase(std::unique(s.begin(), s.end()), s.end());
        for (int j : s) {
            VecWindows::Win& y = w.win[static_cast<std::size_t>(j)];
            if (y.first < 0)
                y.first = k;
            y.last = k;
        }
        w.in.insert(w.in.end(), s.begin(), s.end());
        w.in_lo[static_cast<std::size_t>(k) + 1] = static_cast<int>(w.in.size());
    }
    for (int j = 0; j < m; ++j)
        w.sig_doubles = std::max(w.sig_doubles, w.slot(j));
    if (!lean) { // one slot and one σ place per window, in window order
        for (int j = 0; j < m; ++j) {
            VecWindows::Win& y = w.win[static_cast<std::size_t>(j)];
            y.spos = w.sig_len;
            w.sig_len += w.slot(j);
            if (y.first >= 0) {
                y.pos = w.in_doubles;
                w.in_doubles += w.slot(j);
            }
        }
        return w;
    }
    for (int j = 0; j < m; ++j)
        w.win[static_cast<std::size_t>(j)].spos = (j % 2) * w.sig_doubles;
    w.sig_len = (m > 1 ? 2 : 1) * w.sig_doubles;
    // the slots: first fit, the windows by their first reader; two windows whose live steps
    // [first − 1, last] meet never overlap
    std::vector<int> order;
    for (int j = 0; j < m; ++j)
        if (w.win[static_cast<std::size_t>(j)].first >= 0)
            order.push_back(j);
    std::stable_sort(order.begin(), order.end(), [&w](int a, int b) {
        return w.win[static_cast<std::size_t>(a)].first < w.win[static_cast<std::size_t>(b)].first;
    });
    std::vector<int> placed;
    for (int j : order) {
        const VecWindows::Win& y = w.win[static_cast<std::size_t>(j)];
        const long len = w.slot(j);
        std::vector<int> meet;
        for (int i : placed) {
            const VecWindows::Win& z = w.win[static_cast<std::size_t>(i)];
            if (z.first - 1 <= y.last && y.first - 1 <= z.last)
                meet.push_back(i);
        }
        std::vector<long> cand{0};
        for (int i : meet)
            cand.push_back(w.win[static_cast<std::size_t>(i)].pos + w.slot(i));
        std::sort(cand.begin(), cand.end());
        long at = -1;
        for (long c : cand) {
            bool free = true;
            for (int i : meet) {
                const long p = w.win[static_cast<std::size_t>(i)].pos;
                if (c < p + w.slot(i) && p < c + len) {
                    free = false;
                    break;
                }
            }
            if (free) {
                at = c;
                break;
            }
        }
        w.win[static_cast<std::size_t>(j)].pos = at;
        w.in_doubles = std::max(w.in_doubles, at + len);
        placed.push_back(j);
    }
    return w;
}

} // namespace compop
