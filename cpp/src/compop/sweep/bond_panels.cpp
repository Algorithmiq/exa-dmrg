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

#include "compop/sweep/bond_panels.hpp"

#include <array>
#include <map>

#include "compop/matvec/estimate.hpp"
#include "compop/store/estimate.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/util/config.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

bool bond_slot_keys(const Config& cfg, const Distribution& dist, bool spin_adapted, bool device) {
    return cfg.slot_panels != 0 && device && !spin_adapted && dist.size() > 1 && dist.cells() && dist.box_shape().on();
}

bool bond_ab_panels(const Config& cfg, const Distribution& dist, bool spin_adapted, bool device) {
    return cfg.ab_panels != 0 && device && !spin_adapted && dist.size() > 1 && dist.cells() && dist.box_shape().on();
}

AbWindows ab_panel_windows(int rows, int cols, const BoxShape& box, int k) {
    const BoxWindows b = box_windows(rows, cols, box, k);
    AbWindows w;
    w.win = {b.win[0], b.win[1], b.win[2], b.win[3]};
    w.win2 = {b.win2[0], b.win2[1], b.win2[2], b.win2[3]};
    return w;
}

std::pair<std::vector<int>, int> bond_pair_sides(int b, int K) {
    const bool sys_normal = sys_normal_at(b, K);
    std::vector<int> orbs;
    for (int o = sys_normal ? 0 : b + 1; o <= (sys_normal ? b : K - 1); ++o)
        orbs.push_back(o);
    return {orbs, sys_normal ? b + 1 : b};
}

AbPanelDoubles estimate_ab_panels(const RunContext& run,
                                  const BlockShape& N,
                                  const BoxShape& box,
                                  const SlotTable& slots,
                                  int rank) {
    AbPanelDoubles d;
    const Distribution& dist = run.dist;
    const SymmetryRules& rules = run.sym;
    const Grid g = dist.grid();
    const int row = g.row_of(rank), col = g.col_of(rank);
    const int k = box.k_of(col), slot = box.slot_of(col);
    // per operator symmetry the doubles of its windows on every panel of the normal side
    std::map<std::array<int, 3>, std::vector<std::size_t>> memo;
    const auto per_panel = [&](OpKind kind, int s, int t) -> const std::vector<std::size_t>& {
        const std::array<int, 3> key{static_cast<int>(kind), s, t};
        const auto [it, fresh] = memo.try_emplace(key);
        if (fresh) {
            it->second.assign(static_cast<std::size_t>(box.k), 0);
            for (const std::array<int, 2>& rc : allowed_shapes(rules, N.secs, op_sym(rules, kind, s, t)))
                for (int q = 0; q < box.k; ++q)
                    it->second[static_cast<std::size_t>(q)] +=
                        static_cast<std::size_t>(ab_panel_windows(rc[0], rc[1], box, q).doubles());
        }
        return it->second;
    };
    for (int i : N.orbs)
        for (int j : N.orbs)
            for (const std::array<int, 2>& st : pair_channels(rules)) {
                const int mi = rules.pair_site(i, st[0]), mj = rules.pair_site(j, st[1]);
                if (mi > mj)
                    continue;
                const bool held = dist.key_row(mi, mj) == row && slots.of_pair(dist, mi, mj).slot == slot;
                const bool owned = dist.pair_owner(mi, mj) == rank;
                if (!held && !owned)
                    continue;
                for (const OpKind kind : {OpKind::A, OpKind::B}) {
                    if (kind == OpKind::A && mi == mj && !rules.diagonal_a(st[0]))
                        continue;
                    const std::vector<std::size_t>& v = per_panel(kind, st[0], st[1]);
                    if (held)
                        d.held += v[static_cast<std::size_t>(k)];
                    if (owned)
                        for (const std::size_t x : v)
                            d.sent += x;
                }
            }
    d.on = true;
    return d;
}

AbPanelDoubles forecast_ab_panels(const RunContext& run,
                                  const BlockShape& N,
                                  int b,
                                  int K,
                                  int rank,
                                  bool device,
                                  const BoxShape& want) {
    const Distribution& dist = run.dist;
    if (run.cfg.ab_panels == 0 || !device || run.sym.spin_adapted() || dist.size() <= 1 || !dist.cells_run()
        || N.empty() || N.orbs.empty())
        return {};
    const auto [orbs, comp_dot] = bond_pair_sides(b, K);
    const std::vector<std::vector<long long>> rows = bond_key_rows(dist, run.sym, orbs, comp_dot);
    const BoxShape box = want.on() ? bond_box(want, dist.grid().cols, rows, run.cfg.mv_box_adj != 0) : want;
    if (!box.on())
        return {};
    return estimate_ab_panels(run, N, box, slot_of_key(dist, run.sym, orbs, comp_dot, {}, box.p), rank);
}

std::size_t forecast_s_panels(const RunContext& run,
                              const BlockShape& N,
                              int b,
                              int K,
                              int rank,
                              bool device,
                              const BoxShape& want) {
    const Distribution& dist = run.dist;
    const Config& cfg = run.cfg;
    if (cfg.s_panels == 0 || cfg.slot_panels == 0 || !device || run.sym.spin_adapted() || dist.size() <= 1
        || !dist.cells_run() || N.empty())
        return 0;
    const auto [orbs, comp_dot] = bond_pair_sides(b, K);
    const std::vector<std::vector<long long>> rows = bond_key_rows(dist, run.sym, orbs, comp_dot);
    const BoxShape box = want.on() ? bond_box(want, dist.grid().cols, rows, run.cfg.mv_box_adj != 0) : want;
    if (!box.on())
        return 0;
    std::vector<int> all(static_cast<std::size_t>(K));
    for (int o = 0; o < K; ++o)
        all[static_cast<std::size_t>(o)] = o;
    const SlotTable slots = slot_of_key(dist, run.sym, orbs, comp_dot, all, box.p);
    const Grid g = dist.grid();
    const int row = g.row_of(rank), col = g.col_of(rank);
    const bool sys_normal = sys_normal_at(b, K);
    std::size_t n = 0;
    std::size_t per[2] = {0, 0};
    for (int s = 0; s < n_one_channels(run.sym); ++s)
        per[s] = estimate_comp_s_panel_doubles(run, N, sys_normal, s, box, box.k_of(col));
    // the normal half's comp-S orbitals: those of the complementary half
    for (int i = sys_normal ? b + 1 : 0; i <= (sys_normal ? K - 1 : b); ++i)
        for (int s = 0; s < n_one_channels(run.sym); ++s) {
            const SlotTable::At at = slots.of_one(i, s);
            if (at.row == row && at.slot == box.slot_of(col))
                n += per[s];
        }
    return n;
}

std::size_t forecast_comp_s_slot_doubles(const RunContext& run,
                                         const BlockShape& L,
                                         const BlockShape& R,
                                         int b,
                                         int K,
                                         int rank,
                                         const BoxShape& box) {
    const Distribution& dist = run.dist;
    const auto [orbs, comp_dot] = bond_pair_sides(b, K);
    std::vector<int> all(static_cast<std::size_t>(K));
    for (int o = 0; o < K; ++o)
        all[static_cast<std::size_t>(o)] = o;
    const SlotTable slots = slot_of_key(dist, run.sym, orbs, comp_dot, all, box.p);
    const Grid g = dist.grid();
    const int row = g.row_of(rank), col = g.col_of(rank);
    const bool sys_normal = sys_normal_at(b, K);
    std::size_t n = 0;
    // the sys half's keys are the orbitals b + 1 .. K − 1 (their S′ on L), the env half's 0 .. b (on R)
    for (int side = 0; side < 2; ++side) {
        const BlockShape& X = side == 0 ? L : R;
        if (X.empty())
            continue;
        const bool normal = (side == 0) == sys_normal;
        std::size_t per[2] = {0, 0};
        for (int s = 0; s < n_one_channels(run.sym); ++s)
            per[s] = estimate_comp_s_panel_doubles(run, X, side == 0, s, BoxShape{}, 0)
                     / static_cast<std::size_t>(normal ? 1 : std::max(box.j, 1));
        for (int i = side == 0 ? b + 1 : 0; i <= (side == 0 ? K - 1 : b); ++i)
            for (int s = 0; s < n_one_channels(run.sym); ++s) {
                const SlotTable::At at = slots.of_one(i, s);
                if (at.row == row && at.slot == box.slot_of(col))
                    n += per[s];
            }
    }
    return n;
}

std::vector<BoxShape> box_candidates(int cols, bool adj) {
    std::vector<BoxShape> c;
    for (const int n : {4, 2, 1})
        if (cols % (n * n) == 0)
            c.push_back(make_box(n, n, cols, adj));
    return c;
}

} // namespace compop
