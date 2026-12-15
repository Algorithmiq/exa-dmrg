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

// The cross terms of a bond that both symmetries emit alike, enumerated from the rules: the S
// couplings and the two-index family. Each builder resolves the factors of a key on its own halves
// and makes the terms. Private to cpp/src/compop.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/core/blocksparse.hpp"
#include "compop/core/operand_id.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/heff/term_list.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {

// The S couplings: a†_i(sys) · S_i(env) for every orbital i of the sys half, then S_i(sys) · a†_i(env)
// for every orbital of the env half, each per one-index channel s, with the sign
// SymmetryRules::s_env_sign on the second family. emit(sys_cre, i, s, sign).
template <class Emit>
void emit_s_terms(const SymmetryRules& rules,
                  const std::vector<int>& sys_orbs,
                  const std::vector<int>& env_orbs,
                  Emit&& emit) {
    const int nc = n_one_channels(rules);
    for (int i : sys_orbs)
        for (int s = 0; s < nc; ++s)
            emit(true, i, s, 1.0);
    const double sign = rules.s_env_sign();
    for (int i : env_orbs)
        for (int s = 0; s < nc; ++s)
            emit(false, i, s, sign);
}

// The two-index family over the orbitals of the normal half (the shorter one): for every canonical
// store key (i, j, channels), in the order i, j, channels, the A·P term where it exists and the B·Q
// term, with the multiplicities and transposes of SymmetryRules::pair_terms, owned by the key's
// pair owner. emit(key, fam, mult, with_hc, owner, mi, mj): fam is Fam::A for A·P and Fam::B for B·Q;
// the caller takes the normal factor of the key on the normal half and the complementary one on
// the other.
template <class Emit>
void emit_pair_terms(const SymmetryRules& rules, const std::vector<int>& orbs, const Distribution& dist, Emit&& emit) {
    const std::vector<std::array<int, 2>> chans = pair_channels(rules);
    for (int i : orbs)
        for (int j : orbs)
            for (const std::array<int, 2>& c : chans) {
                const int mi = rules.pair_site(i, c[0]), mj = rules.pair_site(j, c[1]);
                if (mi > mj)
                    continue;
                const std::array<int, 4> key{i, j, c[0], c[1]};
                const int owner = dist.pair_key_owner(key);
                const PairTerms pt = rules.pair_terms(mi, mj, c[0]);
                if (pt.a)
                    emit(key, Fam::A, pt.a_mult, true, owner, mi, mj);
                emit(key, Fam::B, pt.b_mult, pt.b_hc, owner, mi, mj);
            }
}

// The pair keys of a bond per grid row, ascending and distinct: the two-index keys of the normal half's
// orbitals (their sites' pairs in the channels of the run's symmetry) and the pairs of the
// complementary side's dot. Row boxes deal them to the slots of their row.
inline std::vector<std::vector<long long>> bond_key_rows(const Distribution& dist,
                                                         const SymmetryRules& rules,
                                                         const std::vector<int>& normal_orbs,
                                                         int comp_dot) {
    std::vector<std::vector<long long>> rows(static_cast<std::size_t>(dist.grid().rows));
    const auto add = [&](int mi, int mj) {
        if (mi > mj)
            std::swap(mi, mj);
        rows[static_cast<std::size_t>(dist.key_row(mi, mj))].push_back(compop_pair_index(mi, mj));
    };
    for (int i : normal_orbs)
        for (int j : normal_orbs)
            for (const std::array<int, 2>& ch : pair_channels(rules)) {
                const int mi = rules.pair_site(i, ch[0]), mj = rules.pair_site(j, ch[1]);
                if (mi <= mj)
                    add(mi, mj);
            }
    for (int s = 0; s < 2; ++s)
        for (int t = s; t < 2; ++t)
            add(rules.pair_site(comp_dot, s), rules.pair_site(comp_dot, t));
    for (std::vector<long long>& v : rows) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    }
    return rows;
}

// The box of a bond: `want` when every grid row that holds keys holds at least as many as the box has
// slots, else the smallest box that gives every slot a key: more panels of the complementary side
// first, then of the normal side; with `adj` a box takes two halves where its slots split (make_box).
// A row without keys of the bond idles in any box.
inline BoxShape bond_box(const BoxShape& want,
                         int cols,
                         const std::vector<std::vector<long long>>& rows,
                         bool adj = false) {
    std::size_t fewest = static_cast<std::size_t>(-1);
    for (const std::vector<long long>& v : rows)
        if (!v.empty())
            fewest = std::min(fewest, v.size());
    const auto fits = [&](int k, int j) {
        return k * j <= cols && cols % (k * j) == 0 && static_cast<std::size_t>(make_box(k, j, cols, adj).p) <= fewest;
    };
    if (fits(want.k, want.j))
        return want;
    for (int j = want.j + 1; j * want.k <= cols; ++j)
        if (fits(want.k, j))
            return make_box(want.k, j, cols, adj);
    for (int k = want.k + 1; k <= cols; ++k)
        for (int j = 1; k * j <= cols; ++j)
            if (fits(k, j))
                return make_box(k, j, cols, adj);
    return make_box(want.k, cols / want.k, cols, false);
}

// The slots of a bond's keys in the row boxes of `slots` slots per row: in every grid row its pair keys
// (bond_key_rows) in pair order dealt to the slots in turn, then its one-index keys (i, s) of the
// orbitals one_orbs in order (the row of their owner, Distribution::s_key_owner), then H of the normal
// half on row 0 and H of the complementary half on row 1 % rows, the turn going on in each row. The
// pair keys decide the bond's box (bond_box); a pure function of replicated data, the same on every
// rank.
struct SlotTable {
    struct At {
        int row = 0, slot = 0;
    };
    int slots = 1;
    std::vector<std::vector<long long>> pair_rows; // the pair keys of every grid row
    std::map<long long, At> pair;                  // by compop_pair_index
    std::map<std::array<int, 2>, At> one;          // by (i, s)
    At h_normal, h_comp;
    // The place of pair key (mi, mj); a pair outside the bond's keys: its row, slot pair index % slots.
    At of_pair(const Distribution& dist, int mi, int mj) const {
        const auto it = pair.find(compop_pair_index(mi, mj));
        if (it != pair.end())
            return it->second;
        return {dist.key_row(mi, mj), static_cast<int>(compop_pair_index(mi, mj) % slots)};
    }
    // The place of one-index key (i, s).
    At of_one(int i, int s) const { return one.at({i, s}); }
};

inline SlotTable slot_of_key(const Distribution& dist,
                             const SymmetryRules& rules,
                             const std::vector<int>& normal_orbs,
                             int comp_dot,
                             std::vector<int> one_orbs,
                             int slots) {
    SlotTable t;
    t.slots = slots;
    t.pair_rows = bond_key_rows(dist, rules, normal_orbs, comp_dot);
    const Grid g = dist.grid();
    std::vector<int> next(static_cast<std::size_t>(g.rows), 0);
    auto deal = [&](int row) {
        int& n = next[static_cast<std::size_t>(row)];
        return SlotTable::At{row, n++ % slots};
    };
    // the pair keys by the one dealing rule (deal_pair_slots, as Distribution::bond_pair_slot)
    const std::map<long long, int> dealt = deal_pair_slots(t.pair_rows, slots);
    for (int r = 0; r < g.rows; ++r) {
        const std::vector<long long>& v = t.pair_rows[static_cast<std::size_t>(r)];
        for (const long long k : v)
            t.pair[k] = {r, dealt.at(k)};
        next[static_cast<std::size_t>(r)] = static_cast<int>(v.size());
    }
    std::sort(one_orbs.begin(), one_orbs.end());
    one_orbs.erase(std::unique(one_orbs.begin(), one_orbs.end()), one_orbs.end());
    for (int r = 0; r < g.rows; ++r)
        for (const int i : one_orbs)
            for (int s = 0; s < n_one_channels(rules); ++s)
                if (g.row_of(dist.s_key_owner(i, s)) == r)
                    t.one[{i, s}] = deal(r);
    t.h_normal = deal(0);
    t.h_comp = deal(1 % g.rows);
    return t;
}

// Panel `part` of `parts` of a block's sectors: of every sector the rows [⌊len·part/parts⌋,
// ⌊len·(part + 1)/parts⌋). The rows K of a row box's normal side (part k of c_K) in the sectors of the
// normal block, which its stored operators' blocks (bra, ket) index: a plain term reads a block's
// columns K(ket), an adjoint that contracts the rows K reads its rows K(bra).
inline std::shared_ptr<KeepRows> box_panel(const std::vector<SecRange>& secs, int part, int parts) {
    auto k = std::make_shared<KeepRows>();
    for (const SecRange& sr : secs) {
        k->lo.push_back(static_cast<int>(static_cast<long>(sr.len) * part / parts));
        k->hi.push_back(static_cast<int>(static_cast<long>(sr.len) * (part + 1) / parts));
    }
    return k;
}

// The comp-S parts of a bond's keys in the row boxes: every key (i, s) whole (its row sectors
// [0, nsec)) on every rank of its slot (SlotTable::of_one: the columns c of its row with
// c % slots == slot). The same on every rank.
inline SSplit slot_s_parts(const Distribution& dist,
                           const SlotTable& slots,
                           const std::vector<std::array<int, 2>>& keys,
                           int nsec) {
    SSplit sp;
    const Grid g = dist.grid();
    for (const std::array<int, 2>& k : keys) {
        const SlotTable::At at = slots.of_one(k[0], k[1]);
        std::vector<SPart> parts;
        for (int c = 0; c < g.cols; ++c)
            if (c % slots.slots == at.slot)
                parts.push_back({g.at(at.row, c), 0, nsec});
        sp.set(k[0], k[1], std::move(parts));
    }
    return sp;
}

// The comp-S parts of the complementary side's keys in the row boxes: every key (i, s) on every rank
// of its slot, with the sectors that its column's J panel (cut[c], the bond's cells cut) touches, one
// part per run of consecutive sectors. The terms of such a key read its rows J only. The same on
// every rank.
inline SSplit slot_s_panels(const Distribution& dist,
                            const SlotTable& slots,
                            const std::vector<std::array<int, 2>>& keys,
                            const CellCut& cut) {
    const Grid g = dist.grid();
    // per column its runs [lo, hi) of touched sectors
    std::vector<std::vector<std::pair<int, int>>> runs(static_cast<std::size_t>(g.cols));
    for (int c = 0; c < g.cols && static_cast<std::size_t>(c) < cut.size(); ++c) {
        std::vector<int> secs;
        for (const RowRange& rr : cut[static_cast<std::size_t>(c)])
            if (rr.hi > rr.lo)
                secs.push_back(rr.sector);
        std::sort(secs.begin(), secs.end());
        secs.erase(std::unique(secs.begin(), secs.end()), secs.end());
        for (std::size_t q = 0; q < secs.size(); ++q)
            if (q == 0 || secs[q] != secs[q - 1] + 1)
                runs[static_cast<std::size_t>(c)].push_back({secs[q], secs[q] + 1});
            else
                runs[static_cast<std::size_t>(c)].back().second = secs[q] + 1;
    }
    SSplit sp;
    for (const std::array<int, 2>& k : keys) {
        const SlotTable::At at = slots.of_one(k[0], k[1]);
        std::vector<SPart> parts;
        for (int c = 0; c < g.cols; ++c)
            if (c % slots.slots == at.slot)
                for (const std::pair<int, int>& r : runs[static_cast<std::size_t>(c)])
                    parts.push_back({g.at(at.row, c), r.first, r.second});
        std::sort(parts.begin(), parts.end(), [](const SPart& a, const SPart& b) {
            return a.lo != b.lo ? a.lo < b.lo : a.rank < b.rank;
        });
        sp.set(k[0], k[1], std::move(parts));
    }
    return sp;
}

} // namespace compop
