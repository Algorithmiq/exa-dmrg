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

#include "compop/matvec/row_forming.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <vector>

#include "compop/algebra/dotblocks.hpp"
#include "compop/backend/memory.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/commledger.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/heff/comp.hpp"
#include "compop/matvec/compiler.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/lawcount.hpp"

namespace compop {

namespace {

// Per column of the grid row and sector of block blk of the streamed layout, the column's part of the sector's rows
// under the fine cut: [lo, hi), empty when lo == hi.
std::vector<std::vector<std::array<int, 2>>> fine_parts(const Distribution& dist, int blk) {
    const std::vector<int> rows = compop_cd_stream_sec_rows(blk);
    const CellCut cut = dist.fine_cut(rows);
    std::vector<std::vector<std::array<int, 2>>> f(cut.size(), std::vector<std::array<int, 2>>(rows.size(), {0, 0}));
    for (std::size_t c = 0; c < cut.size(); ++c)
        for (const RowRange& r : cut[c])
            f[c][static_cast<std::size_t>(r.sector)] = {r.lo, r.hi};
    return f;
}

} // namespace

bool fine_forming(const Config& cfg, const Distribution& dist) {
    return cfg.cd_fine != 0 && cfg.dotext_cells != 0 && cfg.cd_gather != 0 && dist.size() > 1
           && !dist.rules().spin_adapted() && dist.cells() && dist.box_shape().on() && compop_cd_stream_active();
}

std::vector<MatvecPlan::RowForm> row_forms_of(const CompH& h) {
    std::vector<MatvecPlan::RowForm> out;
    const auto take = [&](const std::map<std::array<int, 4>, DotOp>& m) {
        for (const auto& kv : m)
            for (const Fac& f : kv.second.facs)
                for (int x = 0; x < f.block.nblocks(); ++x) {
                    const double* blk = f.block.blk[static_cast<std::size_t>(x)].data().data();
                    const auto it = h.comp_forms.find(blk);
                    if (it == h.comp_forms.end())
                        continue;
                    MatvecPlan::RowForm rf;
                    rf.block = blk;
                    rf.rows = f.block.brows(x);
                    rf.cols = f.block.bcols(x);
                    for (const FormEntry& e : it->second) {
                        const OperandHandle src = source_operand(e);
                        std::size_t off = 0;
                        bool slot_tr = false;
                        int b = -1, bra = -1, ket = -1;
                        if (!compop_cd_stream_slot(src, &off, nullptr, &slot_tr)
                            || !compop_cd_stream_slot_sectors(src, &b, &bra, &ket))
                            continue;
                        // a transposed read forms the block's rows from the columns of the stored cre block
                        const bool tr = e.transpose != slot_tr;
                        rf.blk = b;
                        rf.bra = tr ? ket : bra;
                        rf.off.push_back(off);
                        rf.w.push_back(e.w * e.scale);
                        rf.tr.push_back(tr ? 1 : 0);
                    }
                    if (!rf.off.empty())
                        out.push_back(std::move(rf));
                }
    };
    take(h.sys.P);
    take(h.sys.Q);
    take(h.env.P);
    take(h.env.Q);
    return out;
}

std::size_t fine_forming_doubles(const std::vector<MatvecPlan::RowForm>& forms, const Distribution& dist) {
    const int me = dist.axis_comm(Distribution::Axis::Row).rank;
    std::array<std::vector<std::vector<std::array<int, 2>>>, 2> cut;
    std::size_t tot = 0;
    for (const MatvecPlan::RowForm& f : forms) {
        auto& c = cut[static_cast<std::size_t>(f.blk)];
        if (c.empty())
            c = fine_parts(dist, f.blk);
        const std::array<int, 2> p = c[static_cast<std::size_t>(me)][static_cast<std::size_t>(f.bra)];
        tot += static_cast<std::size_t>(p[1] - p[0]) * static_cast<std::size_t>(f.cols);
    }
    return tot;
}

RowForming::RowForming(const MatvecPlan& plan, std::vector<StreamFormed> own, const Distribution& dist)
    : plan_(plan),
      dist_(dist) {
    CProfScope _s("cd/fine-setup");
    const Comm& row = dist.axis_comm(Distribution::Axis::Row);
    cols_ = row.size;
    me_ = row.rank;
    // Every rank's reads of the row forms, as (form, first row, end row) triples, all-gathered in the row.
    for (StreamFormed& f : own)
        if (f.key >= 0)
            own_.push_back(f);
    std::vector<double> mine;
    for (const StreamFormed& f : own_)
        mine.insert(mine.end(),
                    {static_cast<double>(f.key), static_cast<double>(f.r0), static_cast<double>(f.r0 + f.rows)});
    const std::size_t up = static_cast<std::size_t>(cols_);
    double n_mine = static_cast<double>(mine.size());
    std::vector<double> n_all(up, 0.0);
    {
        CommLabel _l("cd/fine-need");
        compop_allgather_doubles(&n_mine, n_all.data(), 1, row);
    }
    const std::size_t most = static_cast<std::size_t>(*std::max_element(n_all.begin(), n_all.end()));
    mine.resize(most, -1.0);
    std::vector<double> all(most * up);
    if (most) {
        CommLabel _l("cd/fine-need");
        compop_allgather_doubles(mine.data(), all.data(), most, row);
    }
    needs_.assign(up, {});
    for (std::size_t q = 0; q < up; ++q)
        for (std::size_t k = 0; k + 2 < static_cast<std::size_t>(n_all[q]); k += 3) {
            const double* t = all.data() + q * most + k;
            needs_[q].push_back({static_cast<int>(t[0]), static_cast<int>(t[1]), static_cast<int>(t[2])});
        }
    // Every column's part of the rows of every row form.
    const std::size_t nf = plan.row_forms.size();
    std::array<std::vector<std::vector<std::array<int, 2>>>, 2> cut;
    fine_.assign(nf, std::vector<std::array<int, 2>>(up, {0, 0}));
    for (std::size_t n = 0; n < nf; ++n) {
        const MatvecPlan::RowForm& f = plan.row_forms[n];
        auto& c = cut[static_cast<std::size_t>(f.blk)];
        if (c.empty())
            c = fine_parts(dist, f.blk);
        for (std::size_t q = 0; q < up; ++q)
            fine_[n][q] = c[q][static_cast<std::size_t>(f.bra)];
    }
    // The rows this rank forms of each row form: the span of what the reads take of its part.
    mine_.assign(nf, {0, 0});
    for (std::size_t q = 0; q < up; ++q)
        for (const Need& d : needs_[q]) {
            const std::array<int, 2> p = fine_[static_cast<std::size_t>(d.key)][static_cast<std::size_t>(me_)];
            const int lo = std::max(d.r0, p[0]), hi = std::min(d.r1, p[1]);
            if (hi <= lo)
                continue;
            std::array<int, 2>& m = mine_[static_cast<std::size_t>(d.key)];
            m = m[1] > m[0] ? std::array<int, 2>{std::min(m[0], lo), std::max(m[1], hi)} : std::array<int, 2>{lo, hi};
        }
    at_.assign(nf, 0);
    std::size_t tot = 0;
    for (std::size_t n = 0; n < nf; ++n) {
        at_[n] = tot;
        tot += static_cast<std::size_t>(mine_[n][1] - mine_[n][0]) * static_cast<std::size_t>(plan.row_forms[n].cols);
    }
    rows_ = gpu_tagged_scratch(MemTag::CdRegion, 0, tot, /*zero=*/true);
    law_max("cd/fine", "B", static_cast<double>(tot) * 8.0);
    for (std::size_t n = 0; n < nf; ++n) {
        const MatvecPlan::RowForm& f = plan.row_forms[n];
        const int rows = mine_[n][1] - mine_[n][0];
        if (rows <= 0)
            continue;
        for (std::size_t j = 0; j < f.off.size(); ++j)
            forms_.push_back({rows_ + at_[n], rows, f.cols, f.tr[j] ? 1 : 0, f.off[j], f.w[j], mine_[n][0], f.rows});
    }
}

RowForming::~RowForming() {
    if (rows_)
        gpu_tagged_scratch_release(MemTag::CdRegion);
}

std::vector<std::size_t> RowForming::reads() const {
    std::vector<std::size_t> offs;
    offs.reserve(forms_.size());
    for (const SliceForm& f : forms_)
        offs.push_back(f.off);
    std::sort(offs.begin(), offs.end());
    offs.erase(std::unique(offs.begin(), offs.end()), offs.end());
    return offs;
}

void RowForming::slice(const CdSlice& s) {
    gpu_slice_forming(forms_, s);
}

void RowForming::regroup(std::size_t budget) {
    CProfScope _s("cd/regroup");
    const std::size_t up = static_cast<std::size_t>(cols_), me = static_cast<std::size_t>(me_);
    const std::size_t nf = plan_.row_forms.size();
    // The rows of read d that column c formed.
    const auto piece = [&](const Need& d, std::size_t c) {
        const std::array<int, 2> p = fine_[static_cast<std::size_t>(d.key)][c];
        return std::array<int, 2>{std::max(d.r0, p[0]), std::min(d.r1, p[1])};
    };
    const auto width = [&](const Need& d) {
        return static_cast<std::size_t>(plan_.row_forms[static_cast<std::size_t>(d.key)].cols);
    };
    // Per row form, its reads: the reading column and the read's place in its list.
    std::vector<std::vector<std::array<std::size_t, 2>>> by_key(nf);
    for (std::size_t q = 0; q < up; ++q)
        for (std::size_t i = 0; i < needs_[q].size(); ++i)
            by_key[static_cast<std::size_t>(needs_[q][i].key)].push_back({q, i});
    // Rounds of row forms [k0, k1), cut by what every rank sends and receives (the same cut on every rank).
    std::vector<std::size_t> cuts{0};
    {
        std::vector<std::size_t> snd(up, 0), rcv(up, 0);
        for (std::size_t n = 0; n < nf; ++n) {
            std::vector<std::size_t> s2 = snd, r2 = rcv;
            for (const auto& [q, i] : by_key[n]) {
                const Need& d = needs_[q][i];
                for (std::size_t c = 0; c < up; ++c) {
                    const std::array<int, 2> p = piece(d, c);
                    if (c == q || p[1] <= p[0])
                        continue;
                    const std::size_t v = static_cast<std::size_t>(p[1] - p[0]) * width(d);
                    s2[c] += v;
                    r2[q] += v;
                }
            }
            const std::size_t peak =
                std::max(*std::max_element(s2.begin(), s2.end()), *std::max_element(r2.begin(), r2.end()));
            if (peak > budget && n > cuts.back()) {
                cuts.push_back(n);
                std::fill(s2.begin(), s2.end(), 0);
                std::fill(r2.begin(), r2.end(), 0);
                for (const auto& [q, i] : by_key[n]) {
                    const Need& d = needs_[q][i];
                    for (std::size_t c = 0; c < up; ++c) {
                        const std::array<int, 2> p = piece(d, c);
                        if (c == q || p[1] <= p[0])
                            continue;
                        const std::size_t v = static_cast<std::size_t>(p[1] - p[0]) * width(d);
                        s2[c] += v;
                        r2[q] += v;
                    }
                }
            }
            snd = std::move(s2);
            rcv = std::move(r2);
        }
        if (nf > cuts.back())
            cuts.push_back(nf);
    }
    double in = 0.0;
    for (std::size_t r = 0; r + 1 < cuts.size(); ++r) {
        const auto in_round = [&](const Need& d) {
            return static_cast<std::size_t>(d.key) >= cuts[r] && static_cast<std::size_t>(d.key) < cuts[r + 1];
        };
        // Sends: to every other column its reads of the round, in its order, the rows this rank formed.
        std::vector<std::size_t> so(up, 0), sn(up, 0), ro(up, 0), rn(up, 0);
        std::vector<std::array<long, 3>> pack;
        std::size_t s_tot = 0;
        for (std::size_t q = 0; q < up; ++q) {
            so[q] = s_tot;
            if (q == me)
                continue;
            for (const Need& d : needs_[q]) {
                const std::array<int, 2> p = piece(d, me);
                if (!in_round(d) || p[1] <= p[0])
                    continue;
                const std::size_t k = static_cast<std::size_t>(d.key),
                                  v = static_cast<std::size_t>(p[1] - p[0]) * width(d);
                pack.push_back({static_cast<long>(s_tot),
                                static_cast<long>(at_[k] + static_cast<std::size_t>(p[0] - mine_[k][0]) * width(d)),
                                static_cast<long>(v)});
                s_tot += v;
            }
            sn[q] = s_tot - so[q];
        }
        // Receives: from every other column the rows it formed of this rank's reads of the round, in their order.
        std::size_t r_tot = 0;
        for (std::size_t c = 0; c < up; ++c) {
            ro[c] = r_tot;
            if (c == me)
                continue;
            for (const Need& d : needs_[me]) {
                const std::array<int, 2> p = piece(d, c);
                if (in_round(d) && p[1] > p[0])
                    r_tot += static_cast<std::size_t>(p[1] - p[0]) * width(d);
            }
            rn[c] = r_tot - ro[c];
        }
        double* d_send = gpu_tagged_scratch(MemTag::CdRegion, 1, std::max<std::size_t>(s_tot, 1), false);
        double* d_recv = gpu_tagged_scratch(MemTag::CdRegion, 2, std::max<std::size_t>(r_tot, 1), false);
        if (!pack.empty())
            gpu_region_copy_batched(d_send, rows_, pack);
        {
            CommLabel _l("cd/regroup");
            dist_.row_exchange(d_send, so, sn, d_recv, ro, rn);
        }
        in += static_cast<double>(r_tot) * 8.0;
        // Every column's rows of this rank's reads onto the executor's slots: its own from its rows, the others' as
        // received.
        std::vector<RowPiece> add;
        for (std::size_t c = 0; c < up; ++c) {
            std::size_t at = ro[c];
            for (std::size_t i = 0; i < needs_[me].size(); ++i) {
                const Need& d = needs_[me][i];
                const std::array<int, 2> p = piece(d, c);
                if (!in_round(d) || p[1] <= p[0])
                    continue;
                const std::size_t k = static_cast<std::size_t>(d.key), w = width(d);
                const std::size_t v = static_cast<std::size_t>(p[1] - p[0]) * w;
                const double* src =
                    c == me ? rows_ + at_[k] + static_cast<std::size_t>(p[0] - mine_[k][0]) * w : d_recv + at;
                if (c != me)
                    at += v;
                add.push_back(
                    {own_[i].dst + static_cast<std::size_t>(p[0] - d.r0) * w, src, p[1] - p[0], static_cast<int>(w)});
            }
        }
        gpu_add_row_pieces(add);
    }
    law_add("cd/regroup", "B", in);
    gpu_tagged_scratch_release(MemTag::CdRegion);
    rows_ = nullptr;
}

} // namespace compop
