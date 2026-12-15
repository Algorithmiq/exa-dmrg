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

// The column path of the matvec's comp-S forming: on a grid of several columns, column c forms the
// rows of every S key that the call's sector cut gives it, from the contributions of its row. Per
// slab of its column region a rank receives from its row partners, in one exchange, the row slices of
// their sources in the outputs' orientation (scaled by the block parities), forms its rows of every
// key with one GEMM per source group and sending column, and the column completes the slab by a
// reduce-scatter in equal chunks of the rows' pieces, each chunk's parts then sent to the rows of the
// keys' consumers (the S-key owners, or the parts of the S split). Every consumer gathers its rows
// from its row partners into one device buffer laid out like the host staging of the 1D path,
// downloaded once.
#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <functional>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/backend/kernels.hpp"
#include "compop/backend/memory.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/heff/forming_internal.hpp"
#include "compop/memory/forecast.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/run_context.hpp"

namespace compop {
namespace detail {

namespace {

// An output group: the slots of one dot id in the keys of one spin, at the sector pairs its shift
// allows (the same for every key of the spin).
struct SOut {
    int did = 0, spin = 0;
    // the spin's keys (indices into the call's keys), in layout order
    std::vector<int> keys;
    // per sector pair ob · nsec + ok: whether the keys hold a slot there
    std::vector<char> pair;
};

// A source group: the contributions to one output group with one transpose and parity class, the
// distinct sources of each rank of this rank's row and their weights on the group's keys.
struct SSrc {
    int o = 0;
    bool tr = false, par_bra = false, par_ket = false;
    // per column of the row, in recipe order
    std::vector<std::vector<const BlockSparseOp*>> src;
    // per column: sources × keys, column-major
    std::vector<std::vector<double>> w;
    // the most sources a row of the grid holds
    long cap = 0;
    // the most sources a rank holds
    long cap_rank = 0;
};

// The rows of a key one rank downloads (row sectors, ascending ranges).
struct SUnit {
    int key = 0, owner = 0;
    std::vector<std::pair<int, int>> rows;
    // every row
    bool all = false;
    bool holds(int ob) const {
        for (const std::pair<int, int>& r : rows)
            if (ob >= r.first && ob < r.second)
                return true;
        return false;
    }
};

// Rows [r0, r1) of the sector pair (ob, ok), size doubles per key of an output group.
struct SEnt {
    int ob = 0, ok = 0, r0 = 0, r1 = 0;
    long size = 0;
};

// One slab of a column: its entries and, per output group, its rows in the slab (the entries'
// slices one after the other), the group's offset in the formed slab and each entry's offset in
// the group's rows (-1: the group holds no slot there); per unit its doubles and its offset in its
// grid row's piece; the rows' pieces one after the other (roff, rows + 1 offsets) and the equal share
// of them each member of the column completes.
struct SSlab {
    std::vector<int> ent;
    std::vector<long> rows, foff;
    std::vector<std::vector<long>> eoff;
    long form = 0;
    std::vector<long> ulen, ufirst;
    std::vector<long> roff;
    long chunk = 0;
    long row_len(int r) const { return roff[static_cast<std::size_t>(r) + 1] - roff[static_cast<std::size_t>(r)]; }
};

// The layout of one call over the grid, the same on every rank.
struct SPlan {
    Grid grid;
    std::vector<SOut> outs;
    std::vector<SSrc> srcs;
    // per source group, per column of this rank's row: its sources
    std::vector<std::vector<long>> n;
    // per key: its position among the keys of its spin
    std::vector<int> kpos;
    // the units, in owner order
    std::vector<SUnit> units;
    // per grid row: its first unit (rows + 1 entries)
    std::vector<int> row_first;
    // per column: its entries
    std::vector<std::vector<SEnt>> ent;
    // per column: its slabs
    std::vector<std::vector<SSlab>> slab;
    int steps = 0;
    const SSlab* at(int c, int s) const {
        const std::vector<SSlab>& v = slab[static_cast<std::size_t>(c)];
        return s < static_cast<int>(v.size()) ? &v[static_cast<std::size_t>(s)] : nullptr;
    }
};

// The plan of a call: the output and source groups from the recipe, the units from the S split (or
// the S-key owners), the sector cut of the slots' rows by forming cost, the entries capped so that
// one fits the budgets, and per column the slabs under them: b_out doubles formed and laid out for
// the completion, b_src doubles of sources received, b_snd sent per partner column.
SPlan s_plan(const RunContext& run,
             const RenormBlock& X,
             const std::vector<SContrib>& recipe,
             const std::vector<const std::array<int, 2>*>& keys,
             const SLayout& layout,
             const std::vector<SecRange>& secs,
             const SSplit* split,
             long b_out,
             long b_src) {
    const Distribution& dist = run.dist;
    SPlan pl;
    pl.grid = dist.grid();
    const Grid g = pl.grid;
    const int np = dist.size(), nsec = static_cast<int>(secs.size());
    const int my_row = g.row_of(dist.rank());
    const std::size_t npair = static_cast<std::size_t>(nsec) * nsec;
    std::map<std::array<int, 2>, int> kidx;
    for (std::size_t k = 0; k < keys.size(); ++k)
        kidx[*keys[k]] = static_cast<int>(k);

    // The output groups, (dot id, spin) in order, and the source groups, (output, transpose,
    // parities) in order.
    std::map<std::array<int, 2>, int> oidx;
    std::map<std::array<int, 4>, int> gidx;
    for (const SContrib& c : recipe)
        oidx.emplace(std::array<int, 2>{c.did, c.key[1]}, 0);
    {
        int n = 0;
        for (auto& kv : oidx)
            kv.second = n++;
    }
    for (const SContrib& c : recipe)
        gidx.emplace(std::array<int, 4>{oidx.at({c.did, c.key[1]}), c.tr, c.parBra, c.parKet}, 0);
    {
        int n = 0;
        for (auto& kv : gidx)
            kv.second = n++;
    }
    pl.outs.resize(oidx.size());
    for (const auto& [k, o] : oidx) {
        SOut& O = pl.outs[static_cast<std::size_t>(o)];
        O.did = k[0];
        O.spin = k[1];
        O.pair.assign(npair, 0);
    }
    pl.kpos.assign(keys.size(), 0);
    int nspin[2] = {0, 0};
    for (std::size_t k = 0; k < keys.size(); ++k) {
        const int s = (*keys[k])[1];
        pl.kpos[k] = nspin[s]++;
        for (SOut& O : pl.outs)
            if (O.spin == s)
                O.keys.push_back(static_cast<int>(k));
        for (const SSlot& sl : layout.at(*keys[k])) {
            const auto it = oidx.find({sl.did, s});
            if (it != oidx.end())
                pl.outs[static_cast<std::size_t>(it->second)].pair[static_cast<std::size_t>(sl.ob) * nsec + sl.ok] = 1;
        }
    }
    pl.srcs.resize(gidx.size());
    for (const auto& [k, gi] : gidx) {
        SSrc& G = pl.srcs[static_cast<std::size_t>(gi)];
        G.o = k[0];
        G.tr = k[1] != 0;
        G.par_bra = k[2] != 0;
        G.par_ket = k[3] != 0;
        G.src.resize(static_cast<std::size_t>(g.cols));
        G.w.resize(static_cast<std::size_t>(g.cols));
    }

    // Distinct sources per source group and rank, in recipe order: every rank counts them (the
    // caps), the ranks of this row also list them and their weights.
    // A stored source has one owner; a source every rank holds may be formed by several (its
    // contributions' owners, sh_contrib_owner), each listing it once.
    std::unordered_map<const BlockSparseOp*, int> owner_of;
    std::vector<std::map<std::pair<const BlockSparseOp*, int>, int>> jdx(pl.srcs.size());
    std::vector<std::vector<long>> cnt(pl.srcs.size(), std::vector<long>(static_cast<std::size_t>(np), 0));
    // per contribution: its source group, column and source index
    std::vector<std::array<int, 3>> where(recipe.size(), {-1, -1, -1});
    for (std::size_t i = 0; i < recipe.size(); ++i) {
        const SContrib& c = recipe[i];
        int q;
        if (c.src->id.get().blk == X.id && dist.owner(c.src->id.get()) >= 0) {
            auto ow = owner_of.find(c.src);
            if (ow == owner_of.end())
                ow = owner_of.emplace(c.src, sh_contrib_owner(dist, c, X)).first;
            q = ow->second;
        }
        else {
            q = sh_contrib_owner(dist, c, X);
        }
        const int gi = gidx.at({oidx.at({c.did, c.key[1]}), c.tr, c.parBra, c.parKet});
        auto [it, fresh] =
            jdx[static_cast<std::size_t>(gi)].try_emplace({c.src, q},
                                                          static_cast<int>(cnt[static_cast<std::size_t>(gi)][q]));
        if (fresh) {
            ++cnt[static_cast<std::size_t>(gi)][static_cast<std::size_t>(q)];
            if (g.row_of(q) == my_row)
                pl.srcs[static_cast<std::size_t>(gi)].src[static_cast<std::size_t>(g.col_of(q))].push_back(c.src);
        }
        if (g.row_of(q) == my_row && c.w != 0.0)
            where[i] = {gi, g.col_of(q), it->second};
    }
    pl.n.assign(pl.srcs.size(), std::vector<long>(static_cast<std::size_t>(g.cols), 0));
    // every rank's sources of an output group
    std::vector<double> nsrc(pl.outs.size(), 0.0);
    for (std::size_t gi = 0; gi < pl.srcs.size(); ++gi) {
        SSrc& G = pl.srcs[gi];
        const long nk = static_cast<long>(pl.outs[static_cast<std::size_t>(G.o)].keys.size());
        for (int c = 0; c < g.cols; ++c) {
            pl.n[gi][static_cast<std::size_t>(c)] = static_cast<long>(G.src[static_cast<std::size_t>(c)].size());
            G.w[static_cast<std::size_t>(c)].assign(
                static_cast<std::size_t>(pl.n[gi][static_cast<std::size_t>(c)] * nk),
                0.0);
        }
        for (int r = 0; r < g.rows; ++r) {
            long row = 0;
            for (int c = 0; c < g.cols; ++c)
                row += cnt[gi][static_cast<std::size_t>(g.at(r, c))];
            G.cap = std::max(G.cap, row);
        }
        for (int q = 0; q < np; ++q) {
            G.cap_rank = std::max(G.cap_rank, cnt[gi][static_cast<std::size_t>(q)]);
            nsrc[static_cast<std::size_t>(G.o)] += static_cast<double>(cnt[gi][static_cast<std::size_t>(q)]);
        }
    }
    for (std::size_t i = 0; i < recipe.size(); ++i) {
        const std::array<int, 3>& wh = where[i];
        if (wh[0] < 0)
            continue;
        SSrc& G = pl.srcs[static_cast<std::size_t>(wh[0])];
        const long n = pl.n[static_cast<std::size_t>(wh[0])][static_cast<std::size_t>(wh[1])];
        const int k = kidx.at({recipe[i].key[0], recipe[i].key[1]});
        G.w[static_cast<std::size_t>(wh[1])]
           [static_cast<std::size_t>(wh[2] + n * pl.kpos[static_cast<std::size_t>(k)])] += recipe[i].w;
    }

    // The units: the parts of a split key, one per rank with its merged rows, or the whole key on
    // its S-key owner; in owner order.
    for (std::size_t k = 0; k < keys.size(); ++k) {
        const std::array<int, 2>& key = *keys[k];
        const std::vector<SPart>* parts = split ? split->parts(key[0], key[1]) : nullptr;
        if (!parts) {
            pl.units.push_back({static_cast<int>(k), dist.s_key_owner(key[0], key[1]), {{0, nsec}}, true});
            continue;
        }
        std::vector<int> ranks;
        for (const SPart& p : *parts)
            ranks.push_back(p.rank);
        std::sort(ranks.begin(), ranks.end());
        ranks.erase(std::unique(ranks.begin(), ranks.end()), ranks.end());
        for (const int r : ranks) {
            SUnit un{static_cast<int>(k), r, split->rows(key[0], key[1], r), false};
            un.all = un.rows.size() == 1 && un.rows[0].first <= 0 && un.rows[0].second >= nsec;
            pl.units.push_back(std::move(un));
        }
    }
    std::stable_sort(pl.units.begin(), pl.units.end(), [](const SUnit& a, const SUnit& b) {
        return a.owner < b.owner;
    });
    pl.row_first.assign(static_cast<std::size_t>(g.rows) + 1, static_cast<int>(pl.units.size()));
    for (int u = static_cast<int>(pl.units.size()) - 1; u >= 0; --u)
        pl.row_first[static_cast<std::size_t>(g.row_of(pl.units[static_cast<std::size_t>(u)].owner))] = u;
    for (int r = g.rows - 1; r >= 0; --r)
        pl.row_first[static_cast<std::size_t>(r)] =
            std::min(pl.row_first[static_cast<std::size_t>(r)], pl.row_first[static_cast<std::size_t>(r) + 1]);

    // Per grid row, spin and sector: the units of the row and spin that hold the sector's rows.
    std::vector<long> holding(static_cast<std::size_t>(g.rows) * 2 * nsec, 0);
    for (const SUnit& un : pl.units) {
        const int sp = (*keys[static_cast<std::size_t>(un.key)])[1];
        for (const std::pair<int, int>& r : un.rows)
            for (int ob = std::max(r.first, 0); ob < std::min(r.second, nsec); ++ob)
                ++holding[(static_cast<std::size_t>(g.row_of(un.owner)) * 2 + sp) * nsec + ob];
    }

    // The sector cut by the forming cost of a row of each sector.
    std::vector<int> rows(static_cast<std::size_t>(nsec), 0);
    std::vector<double> cost(static_cast<std::size_t>(nsec), 0.0);
    for (std::size_t o = 0; o < pl.outs.size(); ++o) {
        const SOut& O = pl.outs[o];
        for (int ob = 0; ob < nsec; ++ob)
            for (int ok = 0; ok < nsec; ++ok)
                if (O.pair[static_cast<std::size_t>(ob) * nsec + ok]) {
                    rows[static_cast<std::size_t>(ob)] = secs[static_cast<std::size_t>(ob)].len;
                    cost[static_cast<std::size_t>(ob)] +=
                        static_cast<double>(secs[static_cast<std::size_t>(ok)].len) * O.keys.size() * nsrc[o];
                }
    }
    const std::vector<std::vector<RowRange>> cut = sector_cut(rows, cost, g.cols);

    // The entries of every column, capped so that one entry fits every budget.
    const long b_snd = std::max<long>(1, b_src / std::max(1, g.cols - 1));
    pl.ent.resize(static_cast<std::size_t>(g.cols));
    for (int c = 0; c < g.cols; ++c)
        for (const RowRange& rr : cut[static_cast<std::size_t>(c)]) {
            const int ob = rr.sector;
            for (int ok = 0; ok < nsec; ++ok) {
                const long len = secs[static_cast<std::size_t>(ok)].len;
                long f_row = 0, s_row = 0, x_row = 0;
                for (const SOut& O : pl.outs)
                    if (O.pair[static_cast<std::size_t>(ob) * nsec + ok])
                        f_row += static_cast<long>(O.keys.size()) * len;
                if (f_row == 0 || len == 0)
                    continue;
                for (const SSrc& G : pl.srcs)
                    if (pl.outs[static_cast<std::size_t>(G.o)].pair[static_cast<std::size_t>(ob) * nsec + ok]) {
                        s_row += G.cap * len;
                        x_row += G.cap_rank * len;
                    }
                long rcap = std::min<long>(b_out / f_row, INT_MAX / len);
                if (s_row > 0)
                    rcap = std::min(rcap, b_src / s_row);
                if (x_row > 0)
                    rcap = std::min(rcap, b_snd / x_row);
                const int rmax = static_cast<int>(std::max<long>(1, rcap));
                for (int r0 = rr.lo; r0 < rr.hi; r0 += rmax) {
                    const int r1 = std::min(rr.hi, r0 + rmax);
                    pl.ent[static_cast<std::size_t>(c)].push_back({ob, ok, r0, r1, static_cast<long>(r1 - r0) * len});
                }
            }
        }

    // The slabs of every column: entries in order while the formed slab, its member-major copy,
    // the sources received and sent fit their budgets.
    const std::size_t nout = pl.outs.size(), nunit = pl.units.size();
    pl.slab.resize(static_cast<std::size_t>(g.cols));
    for (int c = 0; c < g.cols; ++c) {
        const std::vector<SEnt>& ent = pl.ent[static_cast<std::size_t>(c)];
        std::vector<SSlab>& slabs = pl.slab[static_cast<std::size_t>(c)];
        std::vector<long> orow(nout, 0), piece(static_cast<std::size_t>(g.rows), 0);
        long form = 0, recv = 0, send = 0;
        std::vector<int> cur;
        auto flush = [&] {
            if (cur.empty())
                return;
            SSlab sl;
            sl.ent = cur;
            sl.rows.assign(nout, 0);
            sl.foff.assign(nout, 0);
            sl.eoff.assign(nout, std::vector<long>(cur.size(), -1));
            for (std::size_t k = 0; k < cur.size(); ++k) {
                const SEnt& e = ent[static_cast<std::size_t>(cur[k])];
                for (std::size_t o = 0; o < nout; ++o)
                    if (pl.outs[o].pair[static_cast<std::size_t>(e.ob) * nsec + e.ok]) {
                        sl.eoff[o][k] = sl.rows[o];
                        sl.rows[o] += e.size;
                    }
            }
            for (std::size_t o = 0; o < nout; ++o) {
                sl.foff[o] = sl.form;
                sl.form += static_cast<long>(pl.outs[o].keys.size()) * sl.rows[o];
            }
            // per spin and sector the doubles of a key's rows there, then per unit over its rows
            std::vector<long> at_sec(2 * static_cast<std::size_t>(nsec), 0);
            long all_spin[2] = {0, 0};
            for (std::size_t o = 0; o < nout; ++o)
                for (std::size_t k = 0; k < cur.size(); ++k)
                    if (sl.eoff[o][k] >= 0) {
                        const SEnt& e = ent[static_cast<std::size_t>(cur[k])];
                        at_sec[static_cast<std::size_t>(pl.outs[o].spin) * nsec + e.ob] += e.size;
                        all_spin[pl.outs[o].spin] += e.size;
                    }
            sl.ulen.assign(nunit, 0);
            sl.ufirst.assign(nunit, 0);
            for (std::size_t u = 0; u < nunit; ++u) {
                const SUnit& un = pl.units[u];
                const int sp = (*keys[static_cast<std::size_t>(un.key)])[1];
                if (un.all) {
                    sl.ulen[u] = all_spin[sp];
                    continue;
                }
                for (const std::pair<int, int>& r : un.rows)
                    for (int ob = std::max(r.first, 0); ob < std::min(r.second, nsec); ++ob)
                        sl.ulen[u] += at_sec[static_cast<std::size_t>(sp) * nsec + ob];
            }
            sl.roff.assign(static_cast<std::size_t>(g.rows) + 1, 0);
            for (int r = 0; r < g.rows; ++r) {
                long at = 0;
                for (int u = pl.row_first[static_cast<std::size_t>(r)];
                     u < pl.row_first[static_cast<std::size_t>(r) + 1];
                     ++u) {
                    sl.ufirst[static_cast<std::size_t>(u)] = at;
                    at += sl.ulen[static_cast<std::size_t>(u)];
                }
                sl.roff[static_cast<std::size_t>(r) + 1] = sl.roff[static_cast<std::size_t>(r)] + at;
            }
            sl.chunk = (sl.roff[static_cast<std::size_t>(g.rows)] + g.rows - 1) / g.rows;
            slabs.push_back(std::move(sl));
            cur.clear();
            std::fill(orow.begin(), orow.end(), 0);
            std::fill(piece.begin(), piece.end(), 0);
            form = recv = send = 0;
        };
        for (int i = 0; i < static_cast<int>(ent.size()); ++i) {
            const SEnt& e = ent[static_cast<std::size_t>(i)];
            const std::size_t pi = static_cast<std::size_t>(e.ob) * nsec + e.ok;
            long d_form = 0, d_recv = 0, d_send = 0, nspin_at[2] = {0, 0};
            bool too_tall = false;
            for (std::size_t o = 0; o < nout; ++o)
                if (pl.outs[o].pair[pi]) {
                    d_form += static_cast<long>(pl.outs[o].keys.size()) * e.size;
                    ++nspin_at[pl.outs[o].spin];
                    too_tall |= orow[o] + e.size > INT_MAX;
                }
            for (const SSrc& G : pl.srcs)
                if (pl.outs[static_cast<std::size_t>(G.o)].pair[pi]) {
                    d_recv += G.cap * e.size;
                    d_send += G.cap_rank * e.size;
                }
            std::vector<long> d_piece(static_cast<std::size_t>(g.rows), 0);
            long layout = 0;
            for (int r = 0; r < g.rows; ++r) {
                for (int sp = 0; sp < 2; ++sp)
                    d_piece[static_cast<std::size_t>(r)] +=
                        holding[(static_cast<std::size_t>(r) * 2 + sp) * nsec + e.ob] * nspin_at[sp] * e.size;
                layout += piece[static_cast<std::size_t>(r)] + d_piece[static_cast<std::size_t>(r)];
            }
            if (!cur.empty()
                && (form + d_form > b_out || recv + d_recv > b_src || send + d_send > b_snd || layout + g.rows > b_out
                    || too_tall))
                flush();
            cur.push_back(i);
            form += d_form;
            recv += d_recv;
            send += d_send;
            for (std::size_t o = 0; o < nout; ++o)
                if (pl.outs[o].pair[pi])
                    orow[o] += e.size;
            for (int r = 0; r < g.rows; ++r)
                piece[static_cast<std::size_t>(r)] += d_piece[static_cast<std::size_t>(r)];
        }
        flush();
        pl.steps = std::max(pl.steps, static_cast<int>(slabs.size()));
    }
    return pl;
}

// The device doubles this rank's column path needs: the formed slab, its member-major copy, the
// completed piece, the gathered slices (the column region), the sources sent and received and the
// weights (the source slices).
struct SNeed {
    long form = 0, send = 0, piece = 0, gather = 0, src_send = 0, src_recv = 0, weights = 0;
};

SNeed s_need(const SPlan& pl, int rank) {
    const Grid g = pl.grid;
    const int me = g.col_of(rank);
    SNeed nd;
    for (std::size_t gi = 0; gi < pl.srcs.size(); ++gi)
        for (int c = 0; c < g.cols; ++c)
            nd.weights += pl.n[gi][static_cast<std::size_t>(c)]
                          * static_cast<long>(pl.outs[static_cast<std::size_t>(pl.srcs[gi].o)].keys.size());
    for (int s = 0; s < pl.steps; ++s) {
        if (const SSlab* sl = pl.at(me, s)) {
            nd.form = std::max(nd.form, sl->form);
            nd.send = std::max(nd.send, g.rows * sl->chunk);
            nd.piece = std::max(nd.piece, sl->chunk + sl->row_len(g.row_of(rank)));
            long recv = 0;
            for (std::size_t gi = 0; gi < pl.srcs.size(); ++gi)
                for (int c = 0; c < g.cols; ++c)
                    recv += pl.n[gi][static_cast<std::size_t>(c)] * sl->rows[static_cast<std::size_t>(pl.srcs[gi].o)];
            nd.src_recv = std::max(nd.src_recv, recv);
        }
        long gather = 0, send = 0;
        for (int c = 0; c < g.cols; ++c) {
            const SSlab* sl = pl.at(c, s);
            if (!sl)
                continue;
            for (std::size_t u = 0; u < pl.units.size(); ++u)
                if (pl.units[u].owner == rank)
                    gather += sl->ulen[u];
            if (c != me)
                for (std::size_t gi = 0; gi < pl.srcs.size(); ++gi)
                    send += pl.n[gi][static_cast<std::size_t>(me)] * sl->rows[static_cast<std::size_t>(pl.srcs[gi].o)];
        }
        nd.gather = std::max(nd.gather, gather);
        nd.src_send = std::max(nd.src_send, send);
    }
    return nd;
}

} // namespace

const double* comp_s_columns(const RunContext& run,
                             const RenormBlock& X,
                             const std::vector<SContrib>& recipe,
                             const SLayout& layout,
                             const std::vector<SecRange>& secs,
                             const SSplit* split,
                             const SOwnRuns& runs,
                             long own_total,
                             long own_host,
                             double* stage,
                             bool stage_pinned,
                             const GpuBondCtx* ctx) {
    const Distribution& dist = run.dist;
    const Grid g = dist.grid();
    const int rank = dist.rank(), me = g.col_of(rank), my_row = g.row_of(rank);
    const int nsec = static_cast<int>(secs.size());
    const long b_out = std::max<long>(1, run.mem.comps_slab_budget()), b_src = std::max<long>(1, b_out / 2);
    std::vector<const std::array<int, 2>*> keys;
    for (const auto& kv : layout)
        keys.push_back(&kv.first);
    SPlan pl;
    // (key, dot id, ob, ok) of this rank's slots → staging offset
    std::unordered_map<long, long> slot_stage;
    int ndid = 1;
    {
        CProfScope _p("compSg/recipe");
        pl = s_plan(run, X, recipe, keys, layout, secs, split, b_out, b_src);
        for (const auto& kv : layout)
            for (const SSlot& sl : kv.second)
                ndid = std::max(ndid, sl.did + 1);
        for (std::size_t k = 0; k < keys.size(); ++k) {
            const auto it = runs.find(keys[k]);
            if (it == runs.end())
                continue;
            const std::vector<SSlot>& sls = layout.at(*keys[k]);
            const long kbeg = sls.front().off;
            for (const SOwnRun& r : it->second)
                for (int i = r.s0; i < r.s1; ++i) {
                    const SSlot& sl = sls[static_cast<std::size_t>(i)];
                    slot_stage[((static_cast<long>(k) * ndid + sl.did) * nsec + sl.ob) * nsec + sl.ok] =
                        r.stage + (sl.off - kbeg - r.koff);
                }
        }
    }
    auto stage_of = [&](int k, int did, int ob, int ok) {
        const auto it = slot_stage.find(((static_cast<long>(k) * ndid + did) * nsec + ob) * nsec + ok);
        if (it == slot_stage.end())
            throw std::logic_error("comp_s_columns: a gathered slice outside this rank's staging");
        return it->second;
    };
    const SNeed nd = s_need(pl, rank);
    const long n_col = nd.form + nd.send + nd.piece + nd.gather + own_total;
    // the source slices sent and received, the received ones by source group, the weights
    const long n_src = nd.src_send + 2 * nd.src_recv + nd.weights;
    if (MemForecast* f = run.mem.bond_forecast()) {
        f->raise(MemTag::ColRegion, MemPhase::CompS, static_cast<std::size_t>(n_col) * sizeof(double));
        f->raise(MemTag::SrcSlices, MemPhase::CompS, static_cast<std::size_t>(n_src) * sizeof(double));
    }
    double *F = nullptr, *G2 = nullptr, *pbase = nullptr, *piece = nullptr, *got = nullptr, *own = nullptr;
    double *send = nullptr, *recv = nullptr, *stk = nullptr, *dV = nullptr;
    std::vector<long> voff(pl.srcs.size(), 0), ntot(pl.srcs.size(), 0);
    {
        CProfScope _a("compSg/alloc");
        F = gpu_tagged_scratch(MemTag::ColRegion, 0, static_cast<std::size_t>(n_col), false);
        G2 = F + nd.form;
        // the completed chunk, then this rank's row piece
        pbase = G2 + nd.send;
        piece = pbase;
        got = pbase + nd.piece;
        own = got + nd.gather;
        send = gpu_tagged_scratch(MemTag::SrcSlices, 0, static_cast<std::size_t>(n_src), false);
        recv = send + nd.src_send;
        stk = recv + nd.src_recv;
        dV = stk + nd.src_recv;
        if (own_total > 0)
            gpu_region_zero(own, static_cast<std::size_t>(own_total));
        std::vector<double> V;
        V.reserve(static_cast<std::size_t>(nd.weights));
        // per source group the row's sources (column by column) × the group's keys, column-major
        for (std::size_t gi = 0; gi < pl.srcs.size(); ++gi) {
            voff[gi] = static_cast<long>(V.size());
            for (int c = 0; c < g.cols; ++c)
                ntot[gi] += pl.n[gi][static_cast<std::size_t>(c)];
            const long nk = static_cast<long>(pl.outs[static_cast<std::size_t>(pl.srcs[gi].o)].keys.size());
            for (long k = 0; k < nk; ++k)
                for (int c = 0; c < g.cols; ++c) {
                    const long n = pl.n[gi][static_cast<std::size_t>(c)];
                    const std::vector<double>& w = pl.srcs[gi].w[static_cast<std::size_t>(c)];
                    V.insert(V.end(), w.begin() + k * n, w.begin() + (k + 1) * n);
                }
        }
        if (!V.empty())
            gpu_region_upload(dV, V.data(), V.size());
    }
    // The block of each of this rank's sources at an output sector pair, in its orientation.
    // ordered by std::less: the pair's own < compares pointers to different objects with the
    // built-in <, whose order is unspecified (ASan's pointer-compare check reports it)
    struct SrcLess {
        bool operator()(const std::pair<const BlockSparseOp*, bool>& a,
                        const std::pair<const BlockSparseOp*, bool>& b) const {
            if (a.first != b.first)
                return std::less<const BlockSparseOp*>{}(a.first, b.first);
            return a.second < b.second;
        }
    };
    std::map<std::pair<const BlockSparseOp*, bool>, std::unordered_map<long, int>, SrcLess> block_at;
    for (const SSrc& G : pl.srcs)
        for (const BlockSparseOp* src : G.src[static_cast<std::size_t>(me)]) {
            auto [it, fresh] = block_at.try_emplace({src, G.tr});
            if (!fresh)
                continue;
            for (int x = 0; x < src->nblocks(); ++x) {
                const int ob = G.tr ? src->ket[static_cast<std::size_t>(x)] : src->bra[static_cast<std::size_t>(x)];
                const int ok = G.tr ? src->bra[static_cast<std::size_t>(x)] : src->ket[static_cast<std::size_t>(x)];
                it->second[static_cast<long>(ob) * nsec + ok] = x;
            }
        }
    const auto parity = [&](int sec) { return (secs[static_cast<std::size_t>(sec)].q.n & 1) ? -1.0 : 1.0; };
    const long budget = static_cast<long>(forming_budget_doubles(run.cfg));
    std::vector<std::size_t> roff(static_cast<std::size_t>(g.cols) + 1, 0);
    auto out_keys = [&](std::size_t o) { return static_cast<long>(pl.outs[o].keys.size()); };

    // X(s): the row exchange of the source slices of every column's slab s, this rank's own straight
    // into its place; per sender [source group][source][the group's rows], absent blocks zero.
    auto exchange = [&](int s) {
        // the first exchange under a label of its own
        CProfScope _x(s == 0 ? "compSg/rowx0" : "compSg/rowx");
        const SSlab* mine = pl.at(me, s);
        for (int q = 0; q < g.cols; ++q) {
            long n = 0;
            if (mine)
                for (std::size_t gi = 0; gi < pl.srcs.size(); ++gi)
                    n += pl.n[gi][static_cast<std::size_t>(q)] * mine->rows[static_cast<std::size_t>(pl.srcs[gi].o)];
            roff[static_cast<std::size_t>(q) + 1] = roff[static_cast<std::size_t>(q)] + static_cast<std::size_t>(n);
        }
        const long rbase = static_cast<long>(recv - send);
        std::vector<std::size_t> so(static_cast<std::size_t>(g.cols), 0), sn(so), ro(so), rn(so);
        std::size_t at = 0;
        for (int c = 0; c < g.cols; ++c) {
            if (c == me)
                continue;
            long n = 0;
            if (const SSlab* theirs = pl.at(c, s))
                for (std::size_t gi = 0; gi < pl.srcs.size(); ++gi)
                    n += pl.n[gi][static_cast<std::size_t>(me)] * theirs->rows[static_cast<std::size_t>(pl.srcs[gi].o)];
            so[static_cast<std::size_t>(c)] = at;
            sn[static_cast<std::size_t>(c)] = static_cast<std::size_t>(n);
            at += static_cast<std::size_t>(n);
            ro[static_cast<std::size_t>(c)] = roff[static_cast<std::size_t>(c)];
            rn[static_cast<std::size_t>(c)] = roff[static_cast<std::size_t>(c) + 1] - roff[static_cast<std::size_t>(c)];
        }
        {
            CProfScope _k("compSg/pack");
            std::vector<RowSlice> todo;
            for (int c = 0; c < g.cols; ++c) {
                const SSlab* theirs = pl.at(c, s);
                if (!theirs)
                    continue;
                const std::vector<SEnt>& ent = pl.ent[static_cast<std::size_t>(c)];
                long off = c == me ? rbase + static_cast<long>(roff[static_cast<std::size_t>(me)])
                                   : static_cast<long>(so[static_cast<std::size_t>(c)]);
                for (const SSrc& G : pl.srcs) {
                    const std::size_t o = static_cast<std::size_t>(G.o);
                    const long R = theirs->rows[o];
                    const std::vector<const BlockSparseOp*>& mys = G.src[static_cast<std::size_t>(me)];
                    if (R == 0 || mys.empty())
                        continue;
                    for (std::size_t j = 0; j < mys.size(); ++j) {
                        const std::unordered_map<long, int>& bm = block_at.at({mys[j], G.tr});
                        for (std::size_t k = 0; k < theirs->ent.size(); ++k) {
                            if (theirs->eoff[o][k] < 0)
                                continue;
                            const SEnt& e = ent[static_cast<std::size_t>(theirs->ent[k])];
                            const auto it = bm.find(static_cast<long>(e.ob) * nsec + e.ok);
                            if (it == bm.end())
                                continue;
                            const int x = it->second;
                            double w = 1.0;
                            if (G.par_bra)
                                w *= parity(mys[j]->bra[static_cast<std::size_t>(x)]);
                            if (G.par_ket)
                                w *= parity(mys[j]->ket[static_cast<std::size_t>(x)]);
                            todo.push_back({mys[j],
                                            x,
                                            G.tr,
                                            e.r0,
                                            e.r1,
                                            secs[static_cast<std::size_t>(e.ob)].len,
                                            secs[static_cast<std::size_t>(e.ok)].len,
                                            w,
                                            off + static_cast<long>(j) * R + theirs->eoff[o][k]});
                        }
                    }
                    off += static_cast<long>(mys.size()) * R;
                }
            }
            gpu_region_zero(send, at);
            gpu_region_zero(recv, roff.back());
            pack_row_slices(todo, send, ctx, budget);
        }
        dist.row_exchange(send, so, sn, recv, ro, rn);
    };

    // F(s): the column's slab s, [output group][key][the group's rows], one GEMM per source group
    // over the sources of the whole row.
    auto form = [&](int s) {
        CProfScope _f("compSg/form");
        const SSlab& sl = *pl.at(me, s);
        gpu_region_zero(F, static_cast<std::size_t>(sl.form));
        // the received slices by source group, the row's sources of a group one after the other
        std::vector<long> goff(static_cast<std::size_t>(g.cols), 0), gbase(pl.srcs.size(), 0);
        std::vector<std::array<long, 3>> segs;
        long at = 0;
        for (std::size_t gi = 0; gi < pl.srcs.size(); ++gi) {
            const long R = sl.rows[static_cast<std::size_t>(pl.srcs[gi].o)];
            gbase[gi] = at;
            for (int q = 0; q < g.cols; ++q) {
                const long nr = pl.n[gi][static_cast<std::size_t>(q)] * R;
                if (nr > 0)
                    segs.push_back(
                        {at,
                         static_cast<long>(roff[static_cast<std::size_t>(q)]) + goff[static_cast<std::size_t>(q)],
                         nr});
                at += nr;
                goff[static_cast<std::size_t>(q)] += nr;
            }
        }
        gpu_region_copy_batched(stk, recv, segs);
        const int span = cprof_on() ? gpu_span_open() : -1;
        for (std::size_t gi = 0; gi < pl.srcs.size(); ++gi) {
            const std::size_t o = static_cast<std::size_t>(pl.srcs[gi].o);
            const long R = sl.rows[o], n = ntot[gi];
            if (n == 0 || R == 0)
                continue;
            gpu_stack_gemm(static_cast<int>(R),
                           static_cast<int>(out_keys(o)),
                           static_cast<int>(n),
                           1.0,
                           stk + gbase[gi],
                           R,
                           dV + voff[gi],
                           F + sl.foff[o],
                           R,
                           1.0,
                           static_cast<int>(n));
            col_gemm_count(false, static_cast<double>(R) * static_cast<double>(out_keys(o)), static_cast<double>(n));
        }
        if (span >= 0)
            gpu_span_close(span);
    };

    // The slab laid out by member for the reduce-scatter: [grid row][unit][output group][its
    // entries' slices], the rows' pieces one after the other, padded to the column's members times
    // the chunk.
    auto unit_segs = [&](const SSlab& sl, const std::vector<SEnt>& ent, const SUnit& un, auto&& emit) {
        const int sp = (*keys[static_cast<std::size_t>(un.key)])[1];
        for (std::size_t o = 0; o < pl.outs.size(); ++o) {
            if (pl.outs[o].spin != sp || sl.rows[o] == 0)
                continue;
            for (std::size_t k = 0; k < sl.ent.size(); ++k)
                if (sl.eoff[o][k] >= 0 && un.holds(ent[static_cast<std::size_t>(sl.ent[k])].ob))
                    emit(o, k, ent[static_cast<std::size_t>(sl.ent[k])]);
        }
    };
    auto layout_slab = [&](int s) {
        CProfScope _f("compSg/form");
        const SSlab& sl = *pl.at(me, s);
        const std::vector<SEnt>& ent = pl.ent[static_cast<std::size_t>(me)];
        gpu_region_zero(G2, static_cast<std::size_t>(g.rows * sl.chunk));
        std::vector<std::array<long, 3>> segs;
        for (int r = 0; r < g.rows; ++r) {
            long at = sl.roff[static_cast<std::size_t>(r)];
            for (int u = pl.row_first[static_cast<std::size_t>(r)]; u < pl.row_first[static_cast<std::size_t>(r) + 1];
                 ++u) {
                const SUnit& un = pl.units[static_cast<std::size_t>(u)];
                const long kc = pl.kpos[static_cast<std::size_t>(un.key)];
                if (un.all) { // the key's column of every output group of its spin
                    const int sp = (*keys[static_cast<std::size_t>(un.key)])[1];
                    for (std::size_t o = 0; o < pl.outs.size(); ++o)
                        if (pl.outs[o].spin == sp && sl.rows[o] > 0) {
                            segs.push_back({at, sl.foff[o] + kc * sl.rows[o], sl.rows[o]});
                            at += sl.rows[o];
                        }
                    continue;
                }
                unit_segs(sl, ent, un, [&](std::size_t o, std::size_t k, const SEnt& e) {
                    const long src = sl.foff[o] + kc * sl.rows[o] + sl.eoff[o][k];
                    if (!segs.empty() && segs.back()[0] + segs.back()[2] == at
                        && segs.back()[1] + segs.back()[2] == src)
                        segs.back()[2] += e.size;
                    else
                        segs.push_back({at, src, e.size});
                    at += e.size;
                });
            }
        }
        gpu_region_copy_batched(G2, F, segs);
    };

    // G(s): every unit owner gathers its slices of every column's slab s from its row and places
    // them at their staging offsets.
    std::vector<int> my_units;
    for (std::size_t u = 0; u < pl.units.size(); ++u)
        if (pl.units[u].owner == rank)
            my_units.push_back(static_cast<int>(u));
    auto gather = [&](int s) {
        CProfScope _g("compSg/rowg");
        const SSlab* mine = pl.at(me, s);
        std::vector<std::size_t> so(static_cast<std::size_t>(g.cols), 0), sn(so), ro(so), rn(so);
        if (mine)
            for (int u = pl.row_first[static_cast<std::size_t>(my_row)];
                 u < pl.row_first[static_cast<std::size_t>(my_row) + 1];
                 ++u) {
                const std::size_t c = static_cast<std::size_t>(g.col_of(pl.units[static_cast<std::size_t>(u)].owner));
                if (sn[c] == 0)
                    so[c] = static_cast<std::size_t>(mine->ufirst[static_cast<std::size_t>(u)]);
                sn[c] += static_cast<std::size_t>(mine->ulen[static_cast<std::size_t>(u)]);
            }
        std::size_t tot = 0;
        for (int c = 0; c < g.cols; ++c) {
            ro[static_cast<std::size_t>(c)] = tot;
            if (const SSlab* theirs = pl.at(c, s))
                for (const int u : my_units)
                    rn[static_cast<std::size_t>(c)] +=
                        static_cast<std::size_t>(theirs->ulen[static_cast<std::size_t>(u)]);
            tot += rn[static_cast<std::size_t>(c)];
        }
        dist.row_exchange(piece, so, sn, got, ro, rn);
        std::vector<std::array<long, 3>> segs;
        for (int c = 0; c < g.cols; ++c) {
            const SSlab* theirs = pl.at(c, s);
            if (!theirs)
                continue;
            const std::vector<SEnt>& ent = pl.ent[static_cast<std::size_t>(c)];
            long at = static_cast<long>(ro[static_cast<std::size_t>(c)]);
            for (const int u : my_units) {
                const SUnit& un = pl.units[static_cast<std::size_t>(u)];
                unit_segs(*theirs, ent, un, [&](std::size_t o, std::size_t, const SEnt& e) {
                    const long dst = stage_of(un.key, pl.outs[o].did, e.ob, e.ok)
                                     + static_cast<long>(e.r0) * secs[static_cast<std::size_t>(e.ok)].len;
                    segs.push_back({dst, at, e.size});
                    at += e.size;
                });
            }
        }
        if (!segs.empty())
            gpu_region_copy_batched(own, got, segs);
    };

    // Slab s + 1 is exchanged before slab s's completion starts and formed while it runs; every
    // collective runs on the one collective lane in this order on every rank.
    if (pl.steps > 0) {
        exchange(0);
        if (pl.at(me, 0)) {
            form(0);
            layout_slab(0);
        }
    }
    for (int s = 0; s < pl.steps; ++s) {
        const bool next = s + 1 < pl.steps && pl.at(me, s + 1);
        if (s + 1 < pl.steps)
            exchange(s + 1);
        const SSlab* mine = pl.at(me, s);
        int ticket = -1;
        if (mine) {
            CProfScope _c("compSg/complete");
            piece = pbase + mine->chunk;
            ticket = dist.col_slab_begin(G2, pbase, static_cast<std::size_t>(mine->chunk));
        }
        if (next)
            form(s + 1);
        if (mine) {
            {
                CProfScope _c("compSg/complete");
                dist.col_slab_end(ticket);
            }
            CProfScope _x("compSg/rsx");
            dist.col_chunks_to_rows(mine->roff, mine->chunk, pbase, piece);
        }
        gather(s);
        if (next)
            layout_slab(s + 1);
    }
    col_gemm_time("compSg/col-gemm");
    CProfScope _u("compSg/unpack");
    if (own_host > 0 && stage_pinned) // drained before the host reads the staging
        gpu_region_download_async(stage, own, static_cast<std::size_t>(own_host), 0);
    else if (own_host > 0)
        gpu_region_download(stage, own, static_cast<std::size_t>(own_host));
    return own;
}

} // namespace detail

bool comp_s_by_columns(const RunContext& run) {
    return run.dist.distributed() && run.dist.grid().cols > 1 && !run.sym.spin_adapted() && run.cfg.dist2d_comps != 0;
}

} // namespace compop
