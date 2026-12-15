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

// Device-resident GPU grow: the fused form+project executor (form_and_project_facs_gpu) behind the entry
// points form_project_all_sys/env_gpu (renorm_block.cpp) and form_project_facs_gpu (a given recipe).
#include "compop/algebra/dotblocks.hpp"
#include "compop/core/coupled.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/memory/query.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/util/run_context.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/algebra/resident_exec.hpp"
#include "compop/backend/device.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/site.hpp"
#include "compop/decimate/renorm_bs.hpp" // BlockC
#include "compop/dist/distribution.hpp"  // the distributed grow's A/B output split
#include "compop/matvec/executor.hpp"    // gpu_bs_release_matvec_buffers (free the matvec pool before the grow)
#include "compop/renorm/grow_box.hpp"
#include "compop/renorm/grow_box_gpu.hpp"
#include "compop/renorm/h_factors.hpp"
#include "compop/store/operand.hpp"
#include "compop/store/residency.hpp"
#include "compop/store/row_tiles.hpp"
#include "compop/util/config.hpp" // grow_res_chunk_doubles / ab_stash_doubles
#include "compop/util/cprof.hpp"
#include "compop/util/lawcount.hpp"

namespace compop {

namespace {
// Projection GEMM flops per output family (index recipe_code), summed over the process and printed per
// grow in debug mode.
double g_fap_family_flops[7] = {0, 0, 0, 0, 0, 0, 0};

// Where the growth by panels puts its A/B output blocks: called once, after the plan, with every A/B
// output block the call forms ({family, key 0..3, bra, ket, rows, cols}, in plan order), it returns a
// zeroed device buffer and each block's offset in it (doubles). The blocks accumulate there on the
// device and are never downloaded. Collective: every rank calls it once, with or without blocks.
using AbRoute = std::function<double*(const std::vector<std::array<int, 9>>&, std::vector<std::size_t>&)>;

// Block j of isometry slice b as an operand: the slice's id, else the one the truncation's identity
// gives it (a copied isometry keeps its BlockC id, not its slices'), else a call-local one.
OperandHandle iso_handle(const BlockC& C, int b, int j) {
    const BlockSparseOp& sl = C.slice[static_cast<std::size_t>(b)];
    OperandHandle h = operand_handle(sl, j);
    if (!h.id.named()) {
        const BlockId id = C.id.gen != 0 ? C.id : local_block_id(C.sysSide ? 'L' : 'R', -1);
        h.id = make_operand_id(make_op_id(id, Fam::Iso, kViewPlain, b),
                               sl.bra[static_cast<std::size_t>(j)],
                               sl.ket[static_cast<std::size_t>(j)]);
    }
    return h;
}

// The blocks of the isometry c for the grow's context (each once; a block of another rank's kept
// sector that this call does not read is left out), counted as the grow's isometry upload.
void add_iso(const BlockC& c, int nds, std::vector<OperandHandle>& cb, std::unordered_map<const double*, char>& seen) {
    double bytes = 0.0;
    for (int b = 0; b < nds; ++b)
        for (int j = 0; j < c.slice[static_cast<std::size_t>(b)].nblocks(); ++j) {
            const OperandHandle h = iso_handle(c, b, j);
            if (!h.host && h.size > 0)
                continue;
            if (seen.emplace(h.host, 0).second) {
                cb.push_back(h);
                bytes += static_cast<double>(h.size) * sizeof(double);
            }
        }
    law_add("grow/iso-upload", "B", bytes);
}

// This rank's factor and output doubles of a projection: the distinct (dot, bra sector, ket sector)
// blocks of its keys' contributions, and the kept sector pairs those reach through the isometry. The
// structure-only keys project nothing.
std::array<double, 2> box_volumes(
    const std::unordered_map<std::array<int, 5>, std::vector<const SContrib*>, ArrayHash>& bykey,
    const std::vector<std::array<int, 5>>& keys,
    const std::vector<char>& struct_only,
    const std::vector<DenseMatrix>& dots,
    const BlockC& C,
    int nds) {
    // per slice and block sector: the kept sectors of its blocks
    std::vector<std::vector<std::vector<int>>> ket_of(static_cast<std::size_t>(nds));
    for (int s = 0; s < nds; ++s) {
        const BlockSparseOp& sl = C.slice[static_cast<std::size_t>(s)];
        ket_of[static_cast<std::size_t>(s)].assign(C.blockSecs.size(), {});
        for (int j = 0; j < sl.nblocks(); ++j)
            ket_of[static_cast<std::size_t>(s)][static_cast<std::size_t>(sl.bra[static_cast<std::size_t>(j)])]
                .push_back(sl.ket[static_cast<std::size_t>(j)]);
    }
    const long nk = static_cast<long>(C.keptSecs.size());
    const long nkeys = static_cast<long>(keys.size());
    double facs = 0.0, outs = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : facs, outs)
    for (long k = 0; k < nkeys; ++k) {
        if (struct_only[static_cast<std::size_t>(k)])
            continue;
        std::unordered_set<std::array<int, 4>, ArrayHash> fset;
        std::unordered_set<long> oset;
        for (const SContrib* cp : bykey.at(keys[static_cast<std::size_t>(k)])) {
            const BlockSparseOp& src = *cp->src;
            const bool tr = cp->tr != cp->hc_pair;
            const DenseMatrix& d = dots[static_cast<std::size_t>(cp->did)];
            for (int x = 0; x < src.nblocks(); ++x) {
                const int ob = tr ? src.ket[static_cast<std::size_t>(x)] : src.bra[static_cast<std::size_t>(x)];
                const int ok = tr ? src.bra[static_cast<std::size_t>(x)] : src.ket[static_cast<std::size_t>(x)];
                if (!fset.insert({cp->did, ob, ok, cp->hc_pair ? 1 : 0}).second)
                    continue;
                facs += static_cast<double>(src.brows(x)) * src.bcols(x);
                for (int sa = 0; sa < nds; ++sa)
                    for (int sb = 0; sb < nds; ++sb) {
                        if (d(sa, sb) == 0.0)
                            continue;
                        for (const int y : ket_of[static_cast<std::size_t>(sa)][static_cast<std::size_t>(ob)])
                            for (const int y2 : ket_of[static_cast<std::size_t>(sb)][static_cast<std::size_t>(ok)])
                                if (oset.insert(y * nk + y2).second)
                                    outs += static_cast<double>(C.keptSecs[static_cast<std::size_t>(y)].len)
                                            * C.keptSecs[static_cast<std::size_t>(y2)].len;
                    }
            }
        }
    }
    return {facs, outs};
}
// The windows of the S keys held by row tiles that this rank forms into the H factors (Config::h_cols), by
// the stored operator they belong to.
using HWindows = std::map<const BlockSparseOp*, const HeldRows*>;

// The H factors by the columns of the grid (Config::h_cols): the path of h_factors_by_rows with h_cols.
bool h_by_cols(const RunContext& run, const ShDevice* shd) {
    return shd && run.comm.size > 1 && run.cfg.h_sum != 0 && run.cfg.h_cols != 0 && !run.sym.spin_adapted();
}

void panel_exchange(const double* d_send,
                    const std::vector<std::size_t>& send_off,
                    const std::vector<std::size_t>& send_n,
                    double* d_recv,
                    const std::vector<std::size_t>& recv_off,
                    const std::vector<std::size_t>& recv_n,
                    const Comm& comm);

// H summed before projecting, above one rank (Config::h_sum): the H contributions of this rank
// (`hc`, on the dot's units) are formed into the factors F_ab of h_factor_layout(C) slab by slab, each
// slab summed onto the rank of its piece by a directed reduce, so that `hctx` ends up holding this
// rank's piece complete. views/contribs receive the H key's recipe over that piece: one contribution
// per unit, a stub view of its blocks registered in hctx. ctx: the grow's context, which holds the
// sources; src_ctx: hctx's parent.
// With Config::h_cols the layout follows the grid: every rank forms the rows of its column only. A
// source block enters on the rank of its holder's row and of its row sector's column (blocks of other
// columns go there along the row first, label grow/h-src; the replicated sources on the column's rank
// of row 0), untransposed: a transposed contribution enters as its source on the swapped unit, every
// contribution at half weight, and every view is projected also transposed on the swapped unit, so
// that H = Σ_ab C_aᵀ F″_ab C_b + its transpose. The pieces are then completed inside each column.
// h_win: the S keys held by row tiles whose contributions this rank forms from its windows, each window
// laid into a zeroed block of its sector pair first.
// Collective.
void h_factors_by_rows(const RunContext& run,
                       const std::vector<const SContrib*>& hc,
                       const std::vector<DenseMatrix>& dots,
                       const std::vector<SecRange>& secs,
                       const BlockC& C,
                       const GpuBondCtx& ctx,
                       const GpuBondCtx* src_ctx,
                       const HWindows* h_win,
                       GpuBondCtx& hctx,
                       std::vector<BlockSparseOp>& views,
                       std::vector<SContrib>& contribs) {
    CProfScope _t("grow/h-rows");
    const int nds = run.sym.n_dot_states;
    const int np = run.comm.size, me = run.comm.rank;
    const Distribution& dist = run.dist;
    const bool cols = run.cfg.h_cols != 0;
    const Grid grid = cols ? dist.grid() : Grid{np, 1};
    const int my_row = grid.row_of(me), my_col = grid.col_of(me);
    const std::vector<int> unit_did = h_unit_dots(dots, nds);
    std::unordered_map<int, int> unit_of; // dot id → unit
    for (int u = 0; u < static_cast<int>(unit_did.size()); ++u)
        if (unit_did[static_cast<std::size_t>(u)] >= 0)
            unit_of.emplace(unit_did[static_cast<std::size_t>(u)], u);
    const auto swap_unit = [nds](int u) { return (u % nds) * nds + u / nds; };
    const HFactorLayout lay = h_factor_layout(C, grid);
    std::unordered_map<std::array<int, 3>, int, ArrayHash> at; // (unit, bra, ket) → block
    for (int b = 0; b < static_cast<int>(lay.blocks.size()); ++b) {
        const HFactorLayout::Block& k = lay.blocks[static_cast<std::size_t>(b)];
        at.emplace(std::array<int, 3>{k.unit, k.bra, k.ket}, b);
    }
    // This rank's sources of every block: the contributions' blocks in the factor's orientation.
    struct Src {
        OperandHandle h;
        double w;
        bool tr;
    };
    std::vector<std::vector<Src>> per(lay.blocks.size());
    auto parity = [&](int sec) { return (secs[static_cast<std::size_t>(sec)].q.n & 1) ? -1.0 : 1.0; };
    // By columns: the blocks this rank sends along its row, per column, each once, with its uses (factor
    // block, weight).
    struct Send {
        OperandHandle h;
        std::vector<std::pair<int, double>> uses;
    };
    std::vector<std::vector<Send>> sends(static_cast<std::size_t>(cols ? grid.cols : 0));
    std::vector<std::unordered_map<const double*, int>> send_at(sends.size());
    // a block of this rank enters on its column's rank of this row: here, or sent there
    const auto enter = [&](const OperandHandle& h, int b, int col, double w) {
        if (col == my_col) {
            per[static_cast<std::size_t>(b)].push_back({h, w, false});
            return;
        }
        std::vector<Send>& sv = sends[static_cast<std::size_t>(col)];
        const auto [si, fresh] = send_at[static_cast<std::size_t>(col)].emplace(h.host, static_cast<int>(sv.size()));
        if (fresh)
            sv.push_back({h, {}});
        sv[static_cast<std::size_t>(si->second)].uses.push_back({b, w});
    };
    // The windows of S keys held by tiles, each in a zeroed block of its sector pair (wctx), once.
    GpuBondCtx wctx;
    wctx.set_parent(src_ctx);
    struct Pad {
        const HeldRows::Win* win;
        long off, n;
        OperandHandle h;
    };
    std::vector<Pad> pads;
    std::unordered_map<const HeldRows::Win*, int> pad_of;
    std::vector<double> pkeys; // one host address per padded block: the executor's operand key
    long pad_len = 0;
    if (cols && h_win)
        for (const auto& kv : *h_win)
            for (const HeldRows::Win& wn : kv.second->win) {
                (void)wn;
                pkeys.push_back(0.0);
            }
    const BlockId pid = local_block_id(C.sysSide ? 'L' : 'R', -3);
    for (const SContrib* cp : hc) {
        const SContrib& c = *cp;
        const int unit = unit_of.at(c.did);
        const BlockSparseOp& src = *c.src;
        const bool tr = c.tr != c.hc_pair;
        if (cols && h_win) {
            const auto wi = h_win->find(&src);
            if (wi != h_win->end()) {
                for (const HeldRows::Win& wn : wi->second->win) {
                    double w = c.w;
                    if (c.parBra)
                        w *= parity(wn.bra);
                    if (c.parKet)
                        w *= parity(wn.ket);
                    const auto it = at.find({tr ? swap_unit(unit) : unit, wn.bra, wn.ket});
                    if (it == at.end())
                        continue;
                    const auto [pi, fresh] = pad_of.emplace(&wn, static_cast<int>(pads.size()));
                    if (fresh) {
                        const int i = pi->second;
                        const long n = static_cast<long>(secs[static_cast<std::size_t>(wn.bra)].len) * wn.m.cols();
                        const OperandId id =
                            make_operand_id(make_op_id(pid, Fam::H, kViewExt, i / 30000, i % 30000), 0, 0);
                        pads.push_back({&wn, pad_len, n, {&pkeys[static_cast<std::size_t>(i)], n, true, id}});
                        pad_len += n;
                    }
                    enter(pads[static_cast<std::size_t>(pi->second)].h, it->second, lay.col_of(wn.bra), 0.5 * w);
                }
                continue;
            }
        }
        // the source's holder: this rank (a stored operator of X it owns) or every rank (replicated)
        const bool repl = cols && dist.owner(src.id.get()) != me;
        for (int x = 0; x < src.nblocks(); ++x) {
            double w = c.w;
            if (c.parBra)
                w *= parity(src.bra[static_cast<std::size_t>(x)]);
            if (c.parKet)
                w *= parity(src.ket[static_cast<std::size_t>(x)]);
            if (!cols) {
                const int ob = tr ? src.ket[static_cast<std::size_t>(x)] : src.bra[static_cast<std::size_t>(x)];
                const int ok = tr ? src.bra[static_cast<std::size_t>(x)] : src.ket[static_cast<std::size_t>(x)];
                const auto it = at.find({unit, ob, ok});
                if (it == at.end()) // a sector pair no kept sector couples: it projects to nothing
                    continue;
                per[static_cast<std::size_t>(it->second)].push_back({operand_handle(src, x), w, tr});
                continue;
            }
            const int bra = src.bra[static_cast<std::size_t>(x)], ket = src.ket[static_cast<std::size_t>(x)];
            const auto it = at.find({tr ? swap_unit(unit) : unit, bra, ket});
            if (it == at.end())
                continue;
            const int col = lay.col_of(bra);
            if (repl) {
                if (my_row == 0 && col == my_col)
                    per[static_cast<std::size_t>(it->second)].push_back({operand_handle(src, x), 0.5 * w, false});
                continue;
            }
            enter(operand_handle(src, x), it->second, col, 0.5 * w);
        }
    }
    if (!pads.empty()) {
        wctx.set_mem_tag(MemTag::Staging);
        wctx.alloc_resident(static_cast<std::size_t>(pad_len));
        double* const base = wctx.resident_base();
        for (const Pad& pd : pads) {
            wctx.register_resident(pd.h.id, static_cast<std::size_t>(pd.off));
            const DenseMatrix& m = pd.win->m;
            gpu_region_upload(base + pd.off + static_cast<long>(pd.win->r0) * m.cols(),
                              m.data().data(),
                              static_cast<std::size_t>(m.rows()) * static_cast<std::size_t>(m.cols()));
        }
    }
    // By columns: the blocks of other columns to their column's rank of this row, on the device. The
    // metadata per block {uses, (factor block, weight) per use} go by the host; the receiver registers the
    // blocks in rctx under ids of their own and forms them with its own.
    GpuBondCtx rctx;
    rctx.set_parent(&wctx);
    std::vector<double> rkeys; // one host address per received block: the executor's operand key
    const bool moved = cols && grid.cols > 1;
    if (moved) {
        CProfScope _s("grow/h-src");
        const Comm& row = dist.axis_comm(Distribution::Axis::Row);
        const std::size_t uc = static_cast<std::size_t>(grid.cols);
        std::vector<std::vector<double>> meta(uc);
        std::vector<std::size_t> s_off(uc, 0), s_n(uc, 0), r_off(uc, 0), r_n(uc, 0);
        for (std::size_t q = 0; q < uc; ++q)
            for (const Send& sd : sends[q]) {
                meta[q].push_back(static_cast<double>(sd.uses.size()));
                for (const auto& [b, w] : sd.uses)
                    meta[q].insert(meta[q].end(), {static_cast<double>(b), w});
                s_n[q] += static_cast<std::size_t>(sd.h.size);
            }
        const std::vector<std::vector<double>> got = exchange_doubles(meta, row);
        // what arrives: per column of origin the blocks in their order, each the size of its factor block
        struct Recv {
            std::vector<std::pair<int, double>> uses;
            std::size_t n;
        };
        std::vector<std::vector<Recv>> recv(uc);
        for (std::size_t q = 0; q < uc; ++q)
            for (std::size_t i = 0; i < got[q].size();) {
                Recv rv;
                const int nu = static_cast<int>(got[q][i++]);
                for (int u = 0; u < nu; ++u, i += 2)
                    rv.uses.push_back({static_cast<int>(got[q][i]), got[q][i + 1]});
                const HFactorLayout::Block& k = lay.blocks[static_cast<std::size_t>(rv.uses.front().first)];
                rv.n = static_cast<std::size_t>(k.rows) * static_cast<std::size_t>(k.cols);
                r_n[q] += rv.n;
                recv[q].push_back(std::move(rv));
            }
        std::size_t s_tot = 0, r_tot = 0, nrecv = 0;
        for (std::size_t q = 0; q < uc; ++q) {
            s_off[q] = s_tot;
            s_tot += s_n[q];
            r_off[q] = r_tot;
            r_tot += r_n[q];
            nrecv += recv[q].size();
        }
        rctx.set_mem_tag(MemTag::Staging);
        rctx.alloc_resident(std::max<std::size_t>(r_tot, 1));
        GpuBondCtx sctx;
        sctx.set_mem_tag(MemTag::Staging);
        sctx.alloc_resident(std::max<std::size_t>(s_tot, 1));
        double* const d_send = sctx.resident_base();
        // the senders' blocks into the send buffer, from wherever the grow's context resolves them (those of
        // the source stash by one batched copy)
        const OperandResolver res(&ctx);
        const double* const stash = src_ctx ? src_ctx->resident_base() : nullptr;
        const std::size_t stash_n = src_ctx ? src_ctx->resident_bytes() / sizeof(double) : 0;
        std::vector<std::array<long, 3>> from_stash;
        for (std::size_t q = 0; q < uc; ++q) {
            std::size_t at_q = s_off[q];
            for (const Send& sd : sends[q]) {
                const double* dev = wctx.has_own(sd.h) ? wctx.device(sd.h) : res.locate(sd.h).dev;
                const long n = sd.h.size;
                if (stash && dev >= stash && dev + n <= stash + stash_n)
                    from_stash.push_back({static_cast<long>(at_q), static_cast<long>(dev - stash), n});
                else
                    gpu_region_copy(d_send, dev, {{static_cast<long>(at_q), 0, n}});
                at_q += static_cast<std::size_t>(n);
            }
        }
        if (!from_stash.empty())
            gpu_region_copy_batched(d_send, stash, from_stash);
        panel_exchange(d_send, s_off, s_n, rctx.resident_base(), r_off, r_n, row);
        double in = 0.0;
        for (std::size_t q = 0; q < uc; ++q)
            if (static_cast<int>(q) != my_col)
                in += static_cast<double>(r_n[q]) * sizeof(double);
        law_add("grow/h-src", "B", in);
        // every received block under an id of its own, its uses into the blocks' sources
        rkeys.assign(std::max<std::size_t>(nrecv, 1), 0.0);
        const BlockId rid = local_block_id(C.sysSide ? 'L' : 'R', -2);
        std::size_t i = 0;
        for (std::size_t q = 0; q < uc; ++q) {
            std::size_t off = r_off[q];
            for (const Recv& rv : recv[q]) {
                const OperandId id = make_operand_id(
                    make_op_id(rid, Fam::H, kViewExt, static_cast<int>(i / 30000), static_cast<int>(i % 30000)),
                    0,
                    0);
                rctx.register_resident(id, off);
                const OperandHandle h{&rkeys[i], static_cast<long>(rv.n), true, id};
                for (const auto& [b, w] : rv.uses)
                    per[static_cast<std::size_t>(b)].push_back({h, w, false});
                off += rv.n;
                ++i;
            }
        }
    }
    // One cut into slabs on every rank; by columns the pieces of this rank's column only.
    double budget = static_cast<double>(std::max(run.mem.comps_slab_budget(), 1L));
    compop_allreduce_min(budget);
    const Comm& colc = cols ? dist.axis_comm(Distribution::Axis::Col) : run.comm;
    std::vector<std::pair<int, std::array<int, 2>>> slabs; // (root in colc, blocks), piece by piece
    for (int r = 0; r < grid.rows; ++r)
        for (const std::array<int, 2>& sl : h_factor_slabs(lay, grid.at(r, my_col), static_cast<long>(budget)))
            slabs.push_back({r, sl});
    const long mine = lay.len[static_cast<std::size_t>(me)];
    hctx.alloc_resident(static_cast<std::size_t>(mine));
    double* const piece = hctx.stash_buffer();
    law_add("grow/h-factors", "elem", static_cast<double>(mine));
    // The received sources resolve below hctx while the factors are formed.
    if (cols)
        hctx.set_parent(&rctx);
    // Form the blocks [b0, b1) of a slab into dest (zeroed, laid out from block b0).
    double formed = 0.0;
    auto form = [&](int b0, int b1, double* dest) {
        CProfScope _f("grow/h-form");
        std::vector<OperandHandle> ops;
        std::unordered_map<const double*, int> opi;
        std::vector<int> out_size;
        std::vector<ResidentRed> reds;
        std::vector<std::array<long, 5>> keep;
        const long base = lay.blocks[static_cast<std::size_t>(b0)].off;
        for (int b = b0; b < b1; ++b) {
            if (per[static_cast<std::size_t>(b)].empty())
                continue;
            const HFactorLayout::Block& k = lay.blocks[static_cast<std::size_t>(b)];
            const int o = static_cast<int>(out_size.size());
            out_size.push_back(k.rows * k.cols);
            keep.push_back({o, k.off - base, 1, 0, 0});
            for (const Src& sc : per[static_cast<std::size_t>(b)]) {
                const auto [it, fresh] = opi.emplace(sc.h.host, static_cast<int>(ops.size()));
                if (fresh)
                    ops.push_back(sc.h);
                ResidentRed r;
                r.res_src = it->second;
                r.src_pool = 0;
                r.out_idx = o;
                r.weight = sc.w;
                r.transpose = sc.tr;
                r.rows = k.rows;
                r.cols = k.cols;
                reds.push_back(r);
                formed += static_cast<double>(k.rows) * k.cols;
            }
        }
        if (out_size.empty())
            return;
        std::vector<std::vector<double>> out;
        gpu_resident_batched_gemm(ops, {}, {}, out, out_size, reds, &ctx, {}, dest, keep, /*keep_only=*/true);
    };
    // The slabs in order, at most two reduces in flight; the slabs of other pieces alternate between
    // the two scratch slots, each slot free again once the reduce that read it has ended. A column of
    // one rank needs no reduce.
    const bool reduce = colc.size > 1;
    std::vector<int> pending; // tickets, oldest first
    std::vector<int> pending_slot;
    auto end_oldest = [&] {
        CProfScope _w("grow/h-complete");
        gpu_allreduce_region_end(pending.front());
        pending.erase(pending.begin());
        pending_slot.erase(pending_slot.begin());
    };
    int next_slot = 0;
    for (const auto& [root, sl] : slabs) {
        const long off0 = lay.blocks[static_cast<std::size_t>(sl[0])].off;
        const HFactorLayout::Block& last = lay.blocks[static_cast<std::size_t>(sl[1]) - 1];
        const long n = last.off + static_cast<long>(last.rows) * last.cols - off0;
        double* dest = nullptr;
        int slot = -1;
        if (grid.at(root, my_col) == me) {
            dest = piece + off0;
        }
        else {
            slot = next_slot;
            next_slot ^= 1;
            while (std::find(pending_slot.begin(), pending_slot.end(), slot) != pending_slot.end())
                end_oldest();
            dest = gpu_region_scratch_slot(static_cast<std::size_t>(n), slot);
        }
        form(sl[0], sl[1], dest);
        if (!reduce)
            continue;
        while (pending.size() >= 2)
            end_oldest();
        CProfScope _c("grow/h-complete");
        pending.push_back(cols ? gpu_reduce_region_begin(dest, static_cast<std::size_t>(n), root, colc)
                               : gpu_reduce_region_begin(dest, static_cast<std::size_t>(n), root));
        pending_slot.push_back(slot);
    }
    while (!pending.empty())
        end_oldest();
    if (cols) {
        hctx.set_parent(src_ctx);
        rctx.release_buffer();
        wctx.release_buffer();
    }
    law_add("grow/h-form", "elem", formed);
    // The views of this rank's piece, one per unit, their blocks registered in hctx.
    std::map<int, std::vector<int>> by_unit; // unit → blocks
    for (int b = lay.first[static_cast<std::size_t>(me)]; b < lay.first[static_cast<std::size_t>(me) + 1]; ++b)
        by_unit[lay.blocks[static_cast<std::size_t>(b)].unit].push_back(b);
    views.clear();
    views.reserve(by_unit.size());
    const BlockId vid = local_block_id(C.sysSide ? 'L' : 'R', -1);
    for (const auto& [unit, blocks] : by_unit) {
        views.emplace_back();
        BlockSparseOp& v = views.back();
        v.id.set(make_op_id(vid, Fam::H, kViewExt, unit));
        v.why = StubWhy::Formed;
        for (const int b : blocks) {
            const HFactorLayout::Block& k = lay.blocks[static_cast<std::size_t>(b)];
            v.bra.push_back(k.bra);
            v.ket.push_back(k.ket);
            v.vrows.push_back(k.rows);
            v.vcols.push_back(k.cols);
            v.blk.emplace_back(std::min(k.rows, k.cols), 1, 0.0);
            hctx.register_resident(make_operand_id(v.id.get(), k.bra, k.ket), static_cast<std::size_t>(k.off));
        }
    }
    contribs.clear();
    std::size_t i = 0;
    for (const auto& kv : by_unit) {
        SContrib c{};
        c.key = {0, 0, 0, 0};
        c.did = unit_did[static_cast<std::size_t>(kv.first)];
        c.src = &views[i++];
        c.w = 1.0;
        c.tr = false;
        c.parBra = false;
        c.parKet = false;
        c.family = recipe_code(Fam::H);
        contribs.push_back(c);
        // by columns: the factor's transpose on the swapped unit
        if (cols) {
            c.did = unit_did[static_cast<std::size_t>(swap_unit(kv.first))];
            c.tr = true;
            contribs.push_back(c);
        }
    }
}

// Forms every output operator of a recipe on the device and projects it with C, in chunks whose
// intermediates stay within the result-pool budget (COMPOP_GROW_RES_CHUNK_DOUBLES). Per operator: each
// factor Σ_k w_k·op(src_k) is summed from the stored operators into the result pool (pre_reds),
// P1 = factor·C_b and M = C_aᵀ·P1 are two GEMM stages, and the output block accumulates dot(a,b)·M, in
// SU(2) mode times the recoupling scalar. Returns one projected operator per (family, key) of the recipe.
// Above one rank the A/B/P/Q keys other ranks own are left out and, with distributed cre/des, the cre
// they own come back as stubs.
// ab_ctx, ab_layout: when all A/B outputs fit stash_cap doubles they are also accumulated into ab_ctx's
// device buffer, and ab_layout receives {family, k0..3, bra, ket} → offset in doubles.
// src_ctx: a context that already holds sources; they are referenced, not uploaded.
// shd: above one rank S and H are completed across the ranks on the device and returned in it
// (collective); their entries in the returned map stay empty.
// ab_sink: takes each completed A/B operator when they are not stashed; the returned map keeps stubs.
// out_rows: the kept sectors of C whose output rows this call forms, for every output key of the
// recipe (every rank's A/B and cre too): the growth by panels. Only the stored blocks those rows read
// are resolved. Null: every row.
// ab_route: with out_rows, where the A/B output blocks go (see AbRoute); they stay out of the returned map.
// With Config::h_sum and shd above one rank (U(1), all rows), the H contributions are summed into the
// factors of the dot's units and completed by pieces first (h_factors_by_rows); each rank projects its
// piece, and the device completion of H sums the projections.
// Requires a device.
std::map<std::array<int, 5>, BlockSparseOp> form_and_project_facs_gpu(
    const RunContext& run,
    const std::vector<SContrib>& recipe,
    const std::vector<DenseMatrix>& dots,
    const std::vector<SecRange>& secs,
    const BlockC& C,
    GpuBondCtx* ab_ctx = nullptr,
    std::map<std::array<int, 7>, std::size_t>* ab_layout = nullptr,
    const GpuBondCtx* src_ctx = nullptr,
    std::size_t stash_cap = 0,
    ShDevice* shd = nullptr,
    const AbSink* ab_sink = nullptr,
    const std::vector<char>* out_rows = nullptr,
    const AbRoute* ab_route = nullptr,
    const HWindows* h_win = nullptr) {
    auto parity = [&](int sec) { return (secs[sec].q.n & 1) ? -1.0 : 1.0; };
    // By panels: the block sectors whose rows reach this call's output rows through some dot.
    std::vector<char> row_ok;
    if (out_rows) {
        row_ok.assign(secs.size(), 0);
        for (int a = 0; a < 4; ++a)
            for (int x = 0; x < C.slice[static_cast<std::size_t>(a)].nblocks(); ++x)
                if ((*out_rows)[static_cast<std::size_t>(
                        C.slice[static_cast<std::size_t>(a)].ket[static_cast<std::size_t>(x)])])
                    row_ok[static_cast<std::size_t>(
                        C.slice[static_cast<std::size_t>(a)].bra[static_cast<std::size_t>(x)])] = 1;
    }
    // Group the recipe by (family, output operator key). The family tag keeps e.g. S {i,s,0,0} distinct
    // from A {i,0,0,0} in the unified call. keyList is sorted so a chunk is a contiguous range of operators
    // and the grouping is deterministic.
    std::unordered_map<std::array<int, 5>, std::vector<const SContrib*>, ArrayHash> bykey;
    const SymmetryRules& rules = run.sym;
    const Distribution& dist = run.dist;
    const bool su2 = rules.spin_adapted();
    const int nds = rules.n_dot_states;
    for (const SContrib& c : recipe) {
        // Multi-rank: drop the A/B (and P/Q) outputs owned by other ranks — this rank forms
        // and projects only its 2-index share (the K²·M³-dominant grow work). The missing keys
        // come back as empty take()s and the stores stay owned-share (every downstream consumer
        // is ownership-aligned); cre/S/H stay replicated-compute (their inputs are all local).
        if (!out_rows
            && (c.family == recipe_code(Fam::A) || c.family == recipe_code(Fam::B) || c.family == recipe_code(Fam::P)
                || c.family == recipe_code(Fam::Q))
            && dist.pair_owner(rules.pair_site(c.key[0], c.key[2]), rules.pair_site(c.key[1], c.key[3])) != dist.rank())
            continue;
        bykey[{c.family, c.key[0], c.key[1], c.key[2], c.key[3]}].push_back(&c);
    }
    // H summed before projecting: the H key takes part on every rank (h_factors_by_rows).
    const std::array<int, 5> h_key{recipe_code(Fam::H), 0, 0, 0, 0};
    const bool h_rows = shd && run.comm.size > 1 && run.cfg.h_sum != 0 && !su2 && !out_rows;
    std::vector<const SContrib*> h_src;
    if (h_rows)
        h_src.swap(bykey[h_key]);
    std::vector<std::array<int, 5>> keyList;
    for (const auto& kv : bykey)
        keyList.push_back(kv.first);
    std::sort(keyList.begin(), keyList.end());
    const int nop = static_cast<int>(keyList.size());
    // The box of the rank's group (Config::grow_box): the factors are projected there, with pieces of C,
    // when the plan below keeps it.
    const GrowBoxShape box_cfg = out_rows ? GrowBoxShape{} : grow_box_of(run);

    // Foreign-owned cre is structure-only under distributed stores: its values are never
    // read on this rank — distribute_stores stubs them the moment the grow returns, and a consumer
    // that needs a foreign value hydrates it from the owner — so projecting them is pure waste
    // (K·M³ of GEMMs plus a K·M² download per bond, on every rank, i.e. a cost that does not shrink
    // with the rank count). The plan is still built for them: their block keys and dims must stay
    // rank-uniform, because the hydration layout and the recipe/region enumerations read the
    // structure. Only the execution is dropped (see the flattening below). des follows cre — it is
    // the transpose of it, and the transpose of a stub is a stub.
    std::vector<char> structOnly(nop, 0);
    if (run.comm.size > 1 && cd_distributed(rules, run.comm.size) && !out_rows)
        for (int i = 0; i < nop; ++i)
            if (keyList[i][0] == recipe_code(Fam::Cre) && dist.s_key_owner(keyList[i][1], keyList[i][2]) != dist.rank())
                structOnly[i] = 1;

    // Res-pool cap (formed facs + P1 + M) — the actual d_res device allocation. Chunks close when
    // the total res reaches RES_BUDGET, bounding the projection-intermediate pool directly (at high
    // M with heavily sector-fragmented blocks — e.g. the lossless-edge bonds where nR≈MR — the
    // combined P1+M would otherwise explode past the device memory). Chunking is math-invariant
    // (per-operator projection is self-contained) → bit-identical. COMPOP_GROW_RES_CHUNK_DOUBLES overrides
    // (raise it on a big GPU for fewer/larger chunks, lower it on a small card).
    std::size_t RES_BUDGET = 256u << 20; // 256M doubles = 2 GB d_res — safe on large and small cards alike
    if (run.cfg.grow_res_chunk_doubles > 0)
        RES_BUDGET = static_cast<std::size_t>(run.cfg.grow_res_chunk_doubles);

    std::map<std::array<int, 5>, BlockSparseOp> result;
    for (const auto& k : keyList)
        result[k]; // ensure every operator key is present (maybe empty)

    // ---- Device-resident S/H completion (ShDevice; see dotblocks.hpp) --------------------------
    // Rank-uniform key set (externals × spin, then H) and region layout over the output basis:
    // S(i,s) holds every Δq-allowed sector pair (Δq = one annihilated electron of spin s), H the
    // diagonal ones. Keys pack into slabs of whole keys (H alone — it accumulates until the last
    // chunk); a slab's completion starts on the collective stream as soon as this rank's plans
    // have passed its keys (the plan list is key-sorted, so completion is monotone and every
    // rank issues the collectives in the same slab order), and it drains — owned keys down, the
    // rest as stubs — before its scratch slot is needed again. No chunk may span more than two
    // slabs (the ping-pong pair); the chunk cut below enforces that.
    const bool sh_dev = shd && run.comm.size > 1;
    std::optional<CProfScope> setup_scope;
    setup_scope.emplace("grow/sh_setup");
    struct ShKey {
        std::array<int, 5> key;                  // the S/H output key
        std::map<std::array<int, 2>, long> slot; // (bra,ket) → offset inside the key
        std::vector<std::array<int, 4>> blocks;  // bra, ket, rows, cols in slot order
        long off = 0, len = 0;                   // region offset / length (doubles)
        int slab = -1;
    };
    struct ShSlab {
        int k0 = 0, k1 = 0; // sh key range
        long off0 = 0, len = 0;
        double* buf = nullptr;
        int ticket = -1;
        bool begun = false, drained = false;
    };
    std::vector<ShKey> shk;
    std::vector<ShSlab> shs;
    std::unordered_map<std::array<int, 5>, int, ArrayHash> sh_index; // output key → sh key
    if (sh_dev) {
        const std::vector<SecRange>& os = shd->out_secs;
        const int nos = static_cast<int>(os.size());
        auto add_key = [&](std::array<int, 5> key) {
            ShKey k;
            k.key = key;
            const OpSymSet s_sym = op_sym(rules, OpKind::S, key[2], 0);
            for (int ob = 0; ob < nos; ++ob)
                for (int ok = 0; ok < nos; ++ok) {
                    const bool allowed =
                        key[0] == recipe_code(Fam::S) ? rules.allows(s_sym, os[ob].q, os[ok].q) : ob == ok;
                    if (!allowed)
                        continue;
                    k.slot[{ob, ok}] = k.len;
                    k.blocks.push_back({ob, ok, os[ob].len, os[ok].len});
                    k.len += static_cast<long>(os[ob].len) * os[ok].len;
                }
            sh_index[key] = static_cast<int>(shk.size());
            shk.push_back(std::move(k));
        };
        std::vector<int> ext(shd->externals);
        std::sort(ext.begin(), ext.end());
        if (!shd->h_only)
            for (int i : ext)
                for (int sp = 0; sp < n_one_channels(rules); ++sp)
                    add_key({recipe_code(Fam::S), i, sp, 0, 0});
        add_key({recipe_code(Fam::H), 0, 0, 0, 0});
        // Slab budget: the run's comp-S slab budget, the same on every rank (one collective per slab).
        const long budget = run.mem.comps_slab_budget();
        long off = 0;
        for (std::size_t q = 0; q < shk.size(); ++q) {
            const bool isH = shk[q].key[0] == recipe_code(Fam::H);
            if (shs.empty() || isH || shk[shs.back().k0].key[0] == recipe_code(Fam::H)
                || shs.back().len + shk[q].len > budget) {
                ShSlab sl;
                sl.k0 = static_cast<int>(q);
                sl.off0 = off;
                shs.push_back(sl);
            }
            shk[q].off = off;
            shk[q].slab = static_cast<int>(shs.size()) - 1;
            shs.back().k1 = static_cast<int>(q) + 1;
            shs.back().len += shk[q].len;
            off += shk[q].len;
        }
        if (prof_level() >= 3 && run.comm.rank == 0)
            std::fprintf(stderr,
                         "    [growSH] device completion: %zu keys · %.0f MB in %zu slab(s)\n",
                         shk.size(),
                         off * 8 / 1048576.0,
                         shs.size());
        // Every rank issues the same slab collectives: the structure of every slab (its keys and
        // their lengths) is agreed before the first one starts.
        std::uint64_t h = 1469598103934665603ull;
        auto mix = [&h](long long v) { h = (h ^ static_cast<std::uint64_t>(v)) * 1099511628211ull; };
        for (const ShSlab& sl : shs) {
            mix(sl.len);
            for (int q = sl.k0; q < sl.k1; ++q) {
                for (int v : shk[static_cast<std::size_t>(q)].key)
                    mix(v);
                mix(shk[static_cast<std::size_t>(q)].len);
            }
        }
        if (!compop_all_agree_u64(h))
            throw std::runtime_error("grow S/H: the slab structure differs between the ranks");
    }
    // Owned-key staging for the whole completion: every owned S key and the H key at a fixed
    // pinned offset, so a slab's download is queued to the download lane the moment its
    // completion ends and the host rebuild runs once, after the last slab. Between one completion's
    // end and the next slab's issue nothing rank-dependent remains on the critical path.
    std::vector<long> sh_stage_off(shk.size(), -1);
    long sh_stage_total = 0;
    for (std::size_t q = 0; q < shk.size(); ++q) {
        const ShKey& k = shk[q];
        const bool owned = k.key[0] == recipe_code(Fam::H) || dist.s_key_owner(k.key[1], k.key[2]) == dist.rank();
        if (!owned || k.len == 0)
            continue;
        sh_stage_off[q] = sh_stage_total;
        sh_stage_total += k.len;
    }
    double* sh_stage = gpu_pinned_stage(static_cast<std::size_t>(std::max(sh_stage_total, 1L)));
    std::unique_ptr<double[]> sh_stage_fallback; // no pinned memory: plain host + synchronous copies
    if (!sh_stage) {
        sh_stage_fallback.reset(new double[static_cast<std::size_t>(std::max(sh_stage_total, 1L))]);
        sh_stage = sh_stage_fallback.get();
    }
    setup_scope.reset();
    // Drain slab j: wait its completion and queue its owned keys to the download lane.
    auto sh_drain = [&](int j) {
        ShSlab& sl = shs[static_cast<std::size_t>(j)];
        if (sl.drained)
            return;
        {
            CProfScope _w("grow/sh_reduce");
            gpu_allreduce_region_end(sl.ticket);
        }
        CProfScope _u("grow/sh_unpack");
        for (int q = sl.k0; q < sl.k1; ++q) {
            const long o = sh_stage_off[static_cast<std::size_t>(q)];
            if (o < 0)
                continue; // foreign key: no values land here
            const ShKey& k = shk[static_cast<std::size_t>(q)];
            if (sh_stage_fallback)
                gpu_region_download(sh_stage + o, sl.buf + (k.off - sl.off0), static_cast<std::size_t>(k.len));
            else
                gpu_region_download_async(sh_stage + o,
                                          sl.buf + (k.off - sl.off0),
                                          static_cast<std::size_t>(k.len),
                                          j & 1);
        }
        sl.buf = nullptr;
        sl.drained = true;
    };
    // After the last slab: materialize owned S keys / H on the host from the staging and stub the
    // foreign S keys (rank-uniform structure: every Δq-allowed block, zeros included).
    auto sh_rebuild_all = [&]() {
        CProfScope _u("grow/sh_unpack");
        gpu_region_download_drain();
        for (std::size_t q = 0; q < shk.size(); ++q) {
            const ShKey& k = shk[q];
            const long o0 = sh_stage_off[q];
            const bool owned = k.key[0] == recipe_code(Fam::H) || dist.s_key_owner(k.key[1], k.key[2]) == dist.rank();
            BlockSparseOp bs;
            if (owned) {
                for (const auto& b : k.blocks) {
                    const long o = k.slot.at({b[0], b[1]});
                    DenseMatrix m(b[2], b[3], 0.0);
                    if (o0 >= 0)
                        std::copy(sh_stage + o0 + o,
                                  sh_stage + o0 + o + static_cast<long>(b[2]) * b[3],
                                  m.data().begin());
                    bs.bra.push_back(b[0]);
                    bs.ket.push_back(b[1]);
                    bs.blk.push_back(std::move(m));
                }
            }
            else {
                bs.why = StubWhy::Foreign;
                for (const auto& b : k.blocks) {
                    bs.bra.push_back(b[0]);
                    bs.ket.push_back(b[1]);
                    bs.vrows.push_back(b[2]);
                    bs.vcols.push_back(b[3]);
                    bs.blk.emplace_back(std::min(b[2], b[3]), 1, 0.0);
                }
            }
            if (k.key[0] == recipe_code(Fam::H))
                shd->H = std::move(bs);
            else
                shd->S[{k.key[1], k.key[2]}] = std::move(bs);
        }
    };
    // Make slab j's buffer live (zeroed); the slot it takes belonged to slab j-2, which must be
    // complete by then (the two-slab chunk cut guarantees it is). A rank whose recipe never
    // touched slab j-2 still owes the collective its zero contribution, so that slab is given a
    // buffer, begun and drained here before its slot is reused. The collectives match only if
    // every rank begins them in slab order, so every slab before j-2 that has not begun yet (a
    // rank whose first chunk already reaches far into the S keys) begins first, in order.
    std::function<void(int)> sh_ensure = [&](int j) {
        ShSlab& sl = shs[static_cast<std::size_t>(j)];
        if (sl.buf)
            return;
        if (j >= 2) {
            ShSlab& prev = shs[static_cast<std::size_t>(j) - 2];
            if (!prev.drained) {
                for (int t = 0; t <= j - 2; ++t) {
                    ShSlab& st = shs[static_cast<std::size_t>(t)];
                    if (st.begun)
                        continue;
                    sh_ensure(t);
                    st.ticket = gpu_allreduce_region_begin(st.buf, static_cast<std::size_t>(st.len));
                    st.begun = true;
                }
                sh_drain(j - 2);
            }
        }
        gpu_region_slot_reuse_fence(j & 1); // slab j-2's download may still read the slot
        sl.buf = gpu_region_scratch_slot(static_cast<std::size_t>(std::max(sl.len, 1L)), j & 1);
    };
    // sh key of a plan's output key, or -1 for the other families.
    auto sh_of = [&](int keyidx) -> int {
        if (!sh_dev)
            return -1;
        const auto it = sh_index.find(keyList[keyidx]);
        return it == sh_index.end() ? -1 : it->second;
    };

    // The grow's device context: the source blocks of the recipe and the isometry slices are uploaded
    // once and every chunk references them.
    GpuBondCtx hctx; // this rank's piece of the H factors (h_rows)
    hctx.set_parent(src_ctx);
    GpuBondCtx ctx;
    // A,B sources resident in the predecessor's stash are referenced, not re-uploaded
    ctx.set_parent(h_rows ? &hctx : src_ctx);
    {
        CProfScope _ctx("grow/fap_ctx"); // resident-compop upload setup (dedup + ctx.add H2D)
        std::vector<OperandHandle> cb;
        std::unordered_map<const double*, char> seen;
        auto add = [&](const BlockSparseOp& op, int x) {
            const DenseMatrix& m = op.blk[static_cast<std::size_t>(x)];
            if (m.data().empty() && m.rows() > 0 && m.cols() > 0) // a block without values: rows this call
                return;                                           // does not read
            const double* p = m.data().data();
            if (seen.emplace(p, 0).second)
                cb.push_back({p, static_cast<long>(m.data().size()), false, operand_id(op, x)});
        };
        // A stub source (another rank's cre/des or A/B) holds no values here: it resolves through
        // the chain (stash, regions) at execution or is never executed, never by an upload.
        for (const SContrib& c : recipe) {
            if (c.src->shell())
                continue;
            for (int x = 0; x < c.src->nblocks(); ++x)
                add(*c.src, x);
        }
        if (box_cfg.g <= 1)
            add_iso(C, nds, cb, seen);
        ctx.add(cb);
    }
    std::vector<BlockSparseOp> h_views;
    std::vector<SContrib> h_contribs;
    if (h_rows) {
        h_factors_by_rows(run, h_src, dots, secs, C, ctx, src_ctx, h_win, hctx, h_views, h_contribs);
        std::vector<const SContrib*>& hk = bykey.at(h_key);
        for (const SContrib& c : h_contribs)
            hk.push_back(&c);
    }
    // The box or none, from the cost model on this call's factor and output volumes (the largest of a
    // rank): without it the projection reads the whole isometry, gathered first when its owners keep it.
    GrowBoxShape box_shape;
    BlockC C_whole;
    const BlockC* Ci = &C; // the isometry whose values the key-parallel plans read
    if (box_cfg.g > 1) {
        CProfScope _b("grow/box-plan");
        const std::array<double, 2> v = box_volumes(bykey, keyList, structOnly, dots, C, nds);
        std::array<double, 2> vmax = v;
        compop_allreduce_max_doubles(vmax.data(), vmax.size(), run.comm);
        const Capacity& cap = run.mem.capacity();
        const double device =
            cap.device_total > cap.device_overhead ? static_cast<double>(cap.device_total - cap.device_overhead) : 0.0;
        const GrowBoxIso giso = grow_box_iso(C);
        const GrowBoxPlan plan = grow_box_plan(giso, box_cfg, vmax[0], vmax[1], device / 4.0 / sizeof(double));
        box_shape = plan.shape;
        law_add(box_shape.g > 1 ? "grow/box-on" : "grow/box-off", "calls", 1.0);
        if (box_shape.g > 1) {
            law_add("grow/box-facs", "B", v[0] * sizeof(double));
            law_max("grow/box-cX", "ranks", box_shape.cx);
            law_max("grow/box-cB", "ranks", box_shape.cb);
        }
        if (prof_level() >= 1) {
            long dy = 0;
            for (const SecRange& y : C.keptSecs)
                dy += y.len;
            char shape[64];
            if (box_shape.g > 1)
                std::snprintf(shape, sizeof(shape), "%d x %d of %d", box_shape.cx, box_shape.cb, box_shape.g);
            else
                std::snprintf(shape, sizeof(shape), "none");
            std::fprintf(stderr,
                         "[grow-box] %c D %ld: %s%s (T_box %.3g with pieces %.3g, T_none = isometry %.3g; factors "
                         "%.3g, outputs %.3g, reach %.2f, spread %.2f)\n",
                         C.sysSide ? 'L' : 'R',
                         dy,
                         shape,
                         plan.forced ? ", forced" : "",
                         plan.t_box,
                         plan.pieces,
                         plan.t_none,
                         vmax[0],
                         vmax[1],
                         plan.reach,
                         plan.spread);
        }
        if (box_shape.g <= 1) {
            if (C.part()) {
                C_whole = iso_view(C, nullptr, run.comm);
                Ci = &C_whole;
            }
            std::vector<OperandHandle> cb;
            std::unordered_map<const double*, char> seen;
            add_iso(*Ci, nds, cb, seen);
            ctx.add(cb);
        }
    }
    const bool boxed = box_shape.g > 1;

    // Phase 1 (parallel over operators, mirrors make_device_plan): each operator key is independent
    // (every dedup map below is per-operator), so build each one's complete descriptor bundle locally —
    // op blocks as (ptr,size), res/out indices 0-based, stage-1 colors = occ, stage-2 colors stored as the
    // bare occurrence `o` (the chunk-global C1MAX offset is added at merge time). Phase 2 (sequential) packs
    // operators into byte-bounded chunks and remaps the local indices to the global pools — producing the
    // same executor arrays as a serial build (the executor sorts GEMMs by color, so only the color
    // values and the per-block accumulation order matter, both preserved here) → bit-identical.
    struct SubPlan {
        int keyidx = 0; // output operator = keyList[keyidx]
        std::vector<OperandHandle> lop;
        std::vector<int> res_size, res_cols; // local res pool: formed facs, then P1, then M
        std::vector<ResidentRed> pre_reds;
        std::vector<ResidentGemm> g1, g2; // g2.color = bare occurrence (chunk C1MAX added at merge)
        std::vector<ResidentRed> reds;
        std::vector<int> out_size, out_rows, out_cols;
        std::vector<std::array<int, 2>> out_bk; // per local out idx: (Mbra, Mket)
        int c1max = 1;
        std::size_t res_doubles = 0;
    };
    // Intra-operator chunking: a sub-plan is a res-bounded batch of one operator's facs (form + project +
    // reduce into the operator's output). cre/A/B/S need a single sub-plan; the folded Hamiltonian H — a
    // single operator whose projection intermediates reach tens of GB at high M (it folds Σ A·P + Σ B·Q + …
    // over the whole block) — is split into many. The output accumulates across a key's sub-plans (phase-2
    // unpack adds), so no single operator can blow the d_res pool past the budget → VRAM ≈ operators holds
    // for any operator, not just the small ones. The projection is a sum over facs, so splitting it is
    // math-invariant (a reordered FP sum, within executor roundoff).
    std::vector<std::vector<SubPlan>> perKey(nop);               // ≥1 sub-plan per operator key
    std::vector<std::vector<GrowFac>> box_facs(boxed ? nop : 0); // with the box: the factors per key
    // The recoupling scalar of a chain depends only on the side, the fac's ranks, the spins of its
    // block sectors, the dot transition and the spins of the kept sector pair (a partner's taken in
    // the untransposed order); each thread memoizes it by those.
    auto f1_key = [&C](const std::array<int, 3>& ranks, int sb, int sk, int a, int b, int kb, int kk) -> std::uint64_t {
        std::uint64_t x = static_cast<std::uint64_t>((ranks[0] * 3 + ranks[1]) * 3 + ranks[2]);
        x = x << 1 | (C.sysSide ? 1u : 0u);
        x = x << 4 | static_cast<std::uint64_t>(a * 3 + b);
        for (const int v : {sb, sk, kb, kk})
            x = x << 12 | static_cast<std::uint64_t>(v);
        return x;
    };
    // Phase 1 (parallel descriptor build): the operator sums expanded into matrix products on the
    // host. Scope created by the master before the parallel region → wall time.
    auto _p1 = std::make_unique<CProfScope>("grow/fap_plan1");
#pragma omp parallel for schedule(dynamic, 1)
    for (int op = 0; op < nop; ++op) {
        // (1) gather the key's formed-fac descriptors — dedup contributions by (did, ob, ok).
        using Contrib = GrowFacSrc;
        // A formed fac is one (dot, effective bra sector, effective ket sector) — and, in SU(2)
        // mode, one rank triple and partner class: the projection's recoupling scalar is
        // evaluated per fac from its ranks, so contributions of different rank must not merge
        // even when they share the dot (the Abelian ranks are all zero — one fac per (did, ob, ok)).
        using FacDesc = GrowFac;
        std::vector<FacDesc> facs;
        std::unordered_map<std::array<int, 7>, int, ArrayHash> fbmap; // (did, ob, ok, ranks, hc_pair) → facs idx
        for (const SContrib* cp : bykey.at(keyList[op])) {
            const SContrib& c = *cp;
            const BlockSparseOp& src = *c.src;
            for (int x = 0; x < src.nblocks(); ++x) {
                double w = c.w;
                // the parity flags anchor to the stored matrix's sectors (sector-constant ±1)
                if (c.parBra)
                    w *= parity(src.bra[x]);
                if (c.parKet)
                    w *= parity(src.ket[x]);
                // `tr` is the adjoint tensor of the stored operator: its transpose, in SU(2) mode
                // scaled per block by c_adj of the adjoint's (bra, ket) labels — the stored block's
                // (ket, bra). A literal-transpose partner (hc_pair) transposes the result once more.
                if (c.tr && su2)
                    w *= rules.c_adj(secs[src.ket[x]].q.two_sz, secs[src.bra[x]].q.two_sz, c.two_k_src);
                const bool tr = c.tr != c.hc_pair;
                const int ob = tr ? src.ket[x] : src.bra[x];
                const int ok = tr ? src.bra[x] : src.ket[x];
                if (out_rows && !row_ok[static_cast<std::size_t>(ob)])
                    continue; // rows of other panels
                // Virtual dims (brows/bcols == blk dims for full blocks): a stub A/B source
                // (host-offload) stores only its diagonal — its real shape must come from the
                // virtual dims, and its data from the ctx-resident device copy.
                const int rows = tr ? src.bcols(x) : src.brows(x);
                const int cols = tr ? src.brows(x) : src.bcols(x);
                const std::array<int, 7> fk{c.did, ob, ok, c.two_k_src, c.two_k_dot, c.two_k_out, c.hc_pair ? 1 : 0};
                auto it = fbmap.find(fk);
                int fi;
                if (it == fbmap.end()) {
                    fi = static_cast<int>(facs.size());
                    fbmap.emplace(fk, fi);
                    facs.push_back(
                        {c.did, ob, ok, rows, cols, c.two_k_src, c.two_k_dot, c.two_k_out, c.hc_pair, 0, {}});
                }
                else {
                    fi = it->second;
                }
                facs[fi].contribs.push_back({operand_handle(src, x), w, tr});
            }
        }
        if (boxed && !structOnly[op]) { // projected by the box below
            box_facs[op] = std::move(facs);
            continue;
        }
        // (2) estimate each fac's projection res (fac + P1 + M) from the C block dims (size arithmetic, no
        // allocation; over-counts since it ignores P1/M dedup, so the actual res stays ≤ the estimate).
        for (FacDesc& f : facs) {
            const DenseMatrix& dot = dots[f.did];
            std::size_t e = static_cast<std::size_t>(f.rows) * f.cols; // fac
            for (int b = 0; b < nds; ++b) {
                bool need = false;
                for (int a = 0; a < nds; ++a)
                    if (dot(a, b) != 0.0) {
                        need = true;
                        break;
                    }
                if (!need)
                    continue;
                const BlockSparseOp& Cb = C.slice[b];
                for (int j = 0; j < Cb.nblocks(); ++j)
                    if (f.ok == Cb.bra[j])
                        e += static_cast<std::size_t>(f.rows) * Cb.blk[j].cols(); // P1
            }
            for (int a = 0; a < nds; ++a)
                for (int b = 0; b < nds; ++b) {
                    if (dot(a, b) == 0.0)
                        continue;
                    const BlockSparseOp& Cb = C.slice[b];
                    const BlockSparseOp& Ca = C.slice[a];
                    for (int j = 0; j < Cb.nblocks(); ++j) {
                        if (f.ok != Cb.bra[j])
                            continue;
                        for (int ip = 0; ip < Ca.nblocks(); ++ip)
                            if (Ca.bra[ip] == f.ob)
                                e += static_cast<std::size_t>(Ca.blk[ip].cols()) * Cb.blk[j].cols(); // M
                    }
                }
            f.est = e;
        }
        // (3) batch the facs: a batch closes once its estimate reaches RES_BUDGET (at least one fac). Each
        // batch is one sub-plan: forming (step A), projection stage 1 (step B), stage 2 with the reduction.
        for (std::size_t flo = 0; flo < facs.size();) {
            std::size_t fhi = flo, est = 0;
            while (fhi < facs.size()) {
                est += facs[fhi].est;
                ++fhi;
                if (est >= RES_BUDGET)
                    break;
            }
            SubPlan pl;
            pl.keyidx = op;
            std::unordered_map<const double*, int> lopmap;
            auto add_op_ptr = [&](const OperandHandle& oh) {
                auto it = lopmap.find(oh.host);
                if (it != lopmap.end())
                    return it->second;
                const int idx = static_cast<int>(pl.lop.size());
                lopmap.emplace(oh.host, idx);
                pl.lop.push_back(oh);
                return idx;
            };
            auto add_res = [&](int rows, int cols) {
                const int idx = static_cast<int>(pl.res_size.size());
                pl.res_size.push_back(rows * cols);
                pl.res_cols.push_back(cols);
                pl.res_doubles += static_cast<std::size_t>(rows) * cols;
                return idx;
            };

            // Step A — form this batch's facs (each contrib summed into its fac via pre_reds).
            std::map<int, std::vector<std::array<int, 5>>> opfacs; // did → [(ob,ok,res,rows,fac)] (drives emission)
            for (std::size_t fi = flo; fi < fhi; ++fi) {
                const FacDesc& f = facs[fi];
                const int fres = add_res(f.rows, f.cols);
                opfacs[f.did].push_back({f.ob, f.ok, fres, f.rows, static_cast<int>(fi)});
                for (const Contrib& cc : f.contribs) {
                    ResidentRed pr;
                    pr.res_src = add_op_ptr(cc.src);
                    pr.out_idx = fres;
                    pr.weight = cc.w;
                    pr.src_pool = 0;
                    pr.transpose = cc.tr;
                    pr.rows = f.rows;
                    pr.cols = f.cols;
                    pl.pre_reds.push_back(pr);
                }
            }

            // Step B — projection stage 1: P1(ob, C_b.ket[j]) += formed_res[ob,ok] · C_b.blk[j]. In SU(2)
            // mode the slot is keyed by the fac instead of its dot: the recoupling scalar applied at the
            // reduction depends on the fac's ket sector, so two block sectors coupling into the same kept
            // sector (S ± ½ through one dot) must not sum here. The Abelian slots stay keyed by the dot
            // — an Abelian basis may carry one label in several sector runs, and those do sum here.
            std::unordered_map<std::array<int, 4>, int, ArrayHash> p1map; // (did | fac, b, ob, Cket) → res idx
            std::unordered_map<std::array<int, 2>, std::vector<std::array<int, 4>>, ArrayHash> p1_by_fb;
            std::unordered_map<int, int> occ;
            for (const auto& fkv : opfacs) {
                const int did = fkv.first;
                const DenseMatrix& dot = dots[did];
                for (int b = 0; b < nds; ++b) {
                    bool need = false;
                    for (int a = 0; a < nds; ++a)
                        if (dot(a, b) != 0.0) {
                            need = true;
                            break;
                        }
                    if (!need)
                        continue;
                    const BlockSparseOp& Cb = C.slice[b];
                    for (const auto& fb : fkv.second) {
                        const int ob = fb[0], ok = fb[1], fres = fb[2], frows = fb[3], fidx = fb[4];
                        const int fcols = pl.res_cols[fres];
                        for (int j = 0; j < Cb.nblocks(); ++j) {
                            if (ok != Cb.bra[j])
                                continue;
                            const std::array<int, 4> key{su2 ? fidx : did, b, ob, Cb.ket[j]};
                            auto pit = p1map.find(key);
                            int ridx;
                            if (pit == p1map.end()) {
                                ridx = add_res(frows, Cb.blk[j].cols());
                                p1map.emplace(key, ridx);
                                p1_by_fb[{did, b}].push_back({ob, Cb.ket[j], ridx, fidx});
                            }
                            else {
                                ridx = pit->second;
                            }
                            const int o = occ[ridx]++;
                            ResidentGemm g;
                            g.m = frows;
                            g.k = fcols;
                            g.n = Cb.blk[j].cols();
                            g.a_pool = 1;
                            g.a_idx = fres; // formed fac block (res pool, local)
                            g.b_pool = 0;
                            g.b_idx = add_op_ptr(iso_handle(*Ci, b, j)); // C.slice block (op pool, local)
                            g.c_idx = ridx;
                            g.beta = o == 0 ? 0.0 : 1.0;
                            g.color = o;
                            pl.g1.push_back(g);
                        }
                    }
                }
            }
            for (const auto& kv : occ)
                pl.c1max = std::max(pl.c1max, kv.second);

            // Stage 2 + reduction: M(C_a.ket[ip], Pket) += C_a^T·P1 ; R(Mbra,Mket) += w·M with w =
            // dot(a,b) times, in SU(2) mode, the recoupling scalar of the chain — a function of the
            // fac's block sectors and ranks, the dot transition and the kept sector pair, all known
            // here and nowhere earlier (which is why the SU(2) M slot is keyed by the fac as well).
            std::unordered_map<std::array<int, 5>, int, ArrayHash> mmap; // (did | fac, a, b, Mbra, Mket) → res idx
            std::unordered_map<int, int> mocc;
            std::unordered_map<std::array<int, 2>, int, ArrayHash> rmap; // (Mbra, Mket) → local out idx
            for (const auto& fkv : opfacs) {
                const int did = fkv.first;
                const DenseMatrix& dot = dots[did];
                for (int a = 0; a < nds; ++a)
                    for (int b = 0; b < nds; ++b) {
                        const double wd = dot(a, b); // fac coeff folded into forming ⇒ just dot(a,b)
                        if (wd == 0.0)
                            continue;
                        auto pit = p1_by_fb.find({did, b});
                        if (pit == p1_by_fb.end())
                            continue;
                        const BlockSparseOp& Ca = C.slice[a];
                        for (const auto& p1 : pit->second) {
                            const int Pbra = p1[0], Pket = p1[1], p1res = p1[2], fidx = p1[3];
                            const int Pcols = pl.res_cols[p1res];
                            for (int ip = 0; ip < Ca.nblocks(); ++ip) {
                                if (Ca.bra[ip] != Pbra)
                                    continue;
                                if (out_rows && !(*out_rows)[static_cast<std::size_t>(Ca.ket[ip])])
                                    continue; // output rows of other panels
                                const int Mbra = Ca.ket[ip], Mket = Pket;
                                double w = wd;
                                if (su2) {
                                    // the partner evaluates the scalar with the untransposed labels
                                    const FacDesc& f = facs[static_cast<std::size_t>(fidx)];
                                    const std::vector<SecRange>& kept = C.keptSecs;
                                    const SZ& sb = f.hc_pair ? secs[f.ok].q : secs[f.ob].q;
                                    const SZ& sk = f.hc_pair ? secs[f.ob].q : secs[f.ok].q;
                                    const SZ& kb = f.hc_pair ? kept[Mket].q : kept[Mbra].q;
                                    const SZ& kk = f.hc_pair ? kept[Mbra].q : kept[Mket].q;
                                    const int da = f.hc_pair ? b : a, db = f.hc_pair ? a : b;
                                    const std::uint64_t key = f1_key({f.two_k_src, f.two_k_dot, f.two_k_out},
                                                                     sb.two_sz,
                                                                     sk.two_sz,
                                                                     da,
                                                                     db,
                                                                     kb.two_sz,
                                                                     kk.two_sz);
                                    static thread_local std::unordered_map<std::uint64_t, double> f1_memo;
                                    auto fit = f1_memo.find(key);
                                    if (fit == f1_memo.end())
                                        fit = f1_memo
                                                  .emplace(key,
                                                           rules.block_dot(f.two_k_src,
                                                                           f.two_k_dot,
                                                                           f.two_k_out,
                                                                           sb,
                                                                           sk,
                                                                           da,
                                                                           db,
                                                                           kb,
                                                                           kk,
                                                                           C.sysSide))
                                                  .first;
                                    w *= fit->second;
                                    if (w == 0.0)
                                        continue;
                                }
                                const std::array<int, 5> mkey{su2 ? fidx : did, a, b, Mbra, Mket};
                                auto mit = mmap.find(mkey);
                                int mres;
                                if (mit == mmap.end()) {
                                    mres = add_res(Ca.blk[ip].cols(), Pcols);
                                    mmap.emplace(mkey, mres);
                                    const std::array<int, 2> rkey{Mbra, Mket};
                                    auto rit = rmap.find(rkey);
                                    int outidx;
                                    if (rit == rmap.end()) {
                                        outidx = static_cast<int>(pl.out_size.size());
                                        pl.out_size.push_back(Ca.blk[ip].cols() * Pcols);
                                        pl.out_rows.push_back(Ca.blk[ip].cols());
                                        pl.out_cols.push_back(Pcols);
                                        pl.out_bk.push_back({Mbra, Mket});
                                        rmap.emplace(rkey, outidx);
                                    }
                                    else {
                                        outidx = rit->second;
                                    }
                                    ResidentRed r;
                                    r.res_src = mres;   // local res idx (M); src_pool stays 1
                                    r.out_idx = outidx; // local out idx
                                    r.weight = w;
                                    pl.reds.push_back(r);
                                }
                                else {
                                    mres = mit->second;
                                }
                                const int o = mocc[mres]++;
                                ResidentGemm g;
                                g.transA = true;
                                g.m = Ca.blk[ip].cols();
                                g.k = Ca.blk[ip].rows();
                                g.n = Pcols;
                                g.a_pool = 0;
                                g.a_idx = add_op_ptr(iso_handle(*Ci, a, ip)); // C.slice block (op pool, local)
                                g.b_pool = 1;
                                g.b_idx = p1res; // P1 block (res pool, local)
                                g.c_idx = mres;
                                g.beta = o == 0 ? 0.0 : 1.0;
                                g.color = o; // bare occurrence; phase 2 adds the chunk C1MAX offset
                                pl.g2.push_back(g);
                            }
                        }
                    }
            }
            perKey[op].push_back(std::move(pl));
            flo = fhi;
        } // end fac-batch loop
    } // end per-key loop
    _p1.reset(); // close grow/fap_plan1 (phase 1 wall)

    // With the box: the factors are projected by the group's box and come back summed into actx; each
    // key's sub-plan then copies its blocks from there into its outputs.
    GpuBondCtx actx;
    std::vector<BlockSparseOp> box_views;
    if (boxed) {
        std::vector<int> fam(static_cast<std::size_t>(nop));
        for (int op = 0; op < nop; ++op)
            fam[static_cast<std::size_t>(op)] = keyList[static_cast<std::size_t>(op)][0];
        box_views = project_by_box(run,
                                   grow_box(C, box_shape, run.comm.rank),
                                   box_facs,
                                   fam,
                                   dots,
                                   C,
                                   ctx,
                                   RES_BUDGET,
                                   actx,
                                   run.cfg.debug || cprof_on() ? g_fap_family_flops : nullptr);
        for (int op = 0; op < nop; ++op) {
            const BlockSparseOp& v = box_views[static_cast<std::size_t>(op)];
            if (v.nblocks() == 0)
                continue;
            SubPlan pl;
            pl.keyidx = op;
            for (int x = 0; x < v.nblocks(); ++x) {
                pl.lop.push_back(operand_handle(v, x));
                ResidentRed r;
                r.res_src = x;
                r.src_pool = 0;
                r.out_idx = x;
                pl.reds.push_back(r);
                pl.out_size.push_back(v.brows(x) * v.bcols(x));
                pl.out_rows.push_back(v.brows(x));
                pl.out_cols.push_back(v.bcols(x));
                pl.out_bk.push_back({v.bra[static_cast<std::size_t>(x)], v.ket[static_cast<std::size_t>(x)]});
                pl.res_doubles += static_cast<std::size_t>(v.brows(x)) * static_cast<std::size_t>(v.bcols(x));
            }
            perKey[static_cast<std::size_t>(op)].push_back(std::move(pl));
        }
    }

    // Flatten the per-key sub-plans into one list (the unit phase 2 chunks over). A structure-only
    // key never reaches it: its output is emitted here as a stub (block keys + true dims from the
    // plan, zero payload). The stub's compact bytes are the diagonals of the blocks, which carry no
    // meaning for cre (ΔN = ±1 ⇒ no diagonal sector blocks at all), so zeros are exact. Block order
    // matches the owner's: the executor unpack's first-seen order, or (bra, ket) order under the box,
    // keeping the structure byte-comparable to the owner's.
    std::vector<SubPlan> plans;
    std::optional<CProfScope> flat_scope;
    flat_scope.emplace("grow/flatten");
    for (int op = 0; op < nop; ++op) {
        if (structOnly[op]) {
            BlockSparseOp& bs = result[keyList[op]];
            bs.why = StubWhy::Foreign;
            std::set<std::array<int, 2>> seen;
            std::vector<std::array<int, 4>> blocks; // bra, ket, rows, cols
            for (const SubPlan& sp : perKey[op])
                for (std::size_t li = 0; li < sp.out_bk.size(); ++li)
                    if (seen.emplace(std::array<int, 2>{sp.out_bk[li][0], sp.out_bk[li][1]}).second)
                        blocks.push_back({sp.out_bk[li][0], sp.out_bk[li][1], sp.out_rows[li], sp.out_cols[li]});
            if (boxed) // the box's sums come in (bra, ket) order
                std::sort(blocks.begin(), blocks.end());
            for (const std::array<int, 4>& b : blocks) {
                bs.bra.push_back(b[0]);
                bs.ket.push_back(b[1]);
                bs.vrows.push_back(b[2]);
                bs.vcols.push_back(b[3]);
                bs.blk.emplace_back(std::min(b[2], b[3]), 1, 0.0);
            }
            continue;
        }
        for (SubPlan& sp : perKey[op])
            plans.push_back(std::move(sp));
    }
    const int nplan = static_cast<int>(plans.size());
    flat_scope.reset();

    // The growth by panels: every A/B output block's place in the caller's device buffer.
    const auto is_ab = [&](int keyidx) {
        const int fam = keyList[static_cast<std::size_t>(keyidx)][0];
        return fam == recipe_code(Fam::A) || fam == recipe_code(Fam::B);
    };
    std::map<std::array<int, 3>, std::size_t> route_off; // (keyidx, bra, ket) → offset in route_dev
    double* route_dev = nullptr;
    if (ab_route) {
        std::vector<std::array<int, 9>> blocks;
        for (const SubPlan& pl : plans) {
            if (!is_ab(pl.keyidx))
                continue;
            const std::array<int, 5>& k = keyList[static_cast<std::size_t>(pl.keyidx)];
            for (std::size_t li = 0; li < pl.out_bk.size(); ++li)
                if (route_off.emplace(std::array<int, 3>{pl.keyidx, pl.out_bk[li][0], pl.out_bk[li][1]}, blocks.size())
                        .second)
                    blocks.push_back({k[0],
                                      k[1],
                                      k[2],
                                      k[3],
                                      k[4],
                                      pl.out_bk[li][0],
                                      pl.out_bk[li][1],
                                      pl.out_rows[li],
                                      pl.out_cols[li]});
        }
        std::vector<std::size_t> off;
        route_dev = (*ab_route)(blocks, off);
        for (auto& kv : route_off)
            kv.second = off[kv.second];
    }

    // Diagnostic: the result pool summed over all sub-plans and the largest sub-plan, which holds about
    // RES_BUDGET (more only for a single larger fac).
    if (prof_level() >= 3) { // grow res-pool footprint diagnostic — deep debug only
        std::size_t tot = 0, mx = 0;
        int mxp = 0;
        for (int p = 0; p < nplan; ++p) {
            tot += plans[p].res_doubles;
            if (plans[p].res_doubles > mx) {
                mx = plans[p].res_doubles;
                mxp = p;
            }
        }
        if (mx * 8 > (1ull << 30) || tot * 8 > (4ull << 30)) { // >1 GB max sub-plan or >4 GB total
            const std::array<int, 5>& k = keyList[plans[mxp].keyidx];
            std::fprintf(stderr,
                         "    [debug] grow res-pool: nop=%d nsubplan=%d total_res=%.2fGB · max_subplan=%.2fGB "
                         "key={fam%d,%d,%d,%d,%d} g1=%zu g2=%zu · RES_BUDGET=%.2fGB\n",
                         nop,
                         nplan,
                         tot * 8 / 1e9,
                         mx * 8 / 1e9,
                         k[0],
                         k[1],
                         k[2],
                         k[3],
                         k[4],
                         plans[mxp].g1.size(),
                         plans[mxp].g2.size(),
                         RES_BUDGET * 8 / 1e9);
        }
    }

    // Phase 2 (sequential): pack sub-plans into byte-bounded chunks (d_res ≤ ~RES_BUDGET), remap local
    // indices to the chunk-global pools, run the executor, unpack. A key's sub-plans may span chunks, so the
    // unpack accumulates into result[key] (add to an existing (bra,ket) block, else push) — accmap tracks
    // which result block each (keyidx, bra, ket) lives in across chunks.
    // A/B stash: when all A/B output blocks fit stash_cap, each gets an offset (doubles) in ab_ctx's
    // buffer by cumulative block size, the chunk loop accumulates them there (keep) and ab_layout (keyed
    // {family,k0..3,bra,ket}) reports the offsets. A block that several sub-plans contribute to has one
    // offset (the keep sums the contributions, as the host unpack does). Otherwise ab_off stays empty:
    // no keep, no layout, and the P/Q forming uploads its A/B sources.
    std::map<std::array<int, 3>, std::size_t> ab_off; // (keyidx,bra,ket) → offset (doubles) in ab_ctx
    if (ab_ctx) {
        std::map<std::array<int, 3>, std::size_t> cand;
        std::size_t ab_total = 0;
        for (int p = 0; p < nplan; ++p) {
            // Stash A,B (families 1,2): they are the P,Q forming inputs and the bulk of the
            // staging traffic; the residual staging is C.slice (the per-grow truncation matrix,
            // not resident-able), so stashing cre/S/H would gain nothing and enlarge the stash.
            const int fam = keyList[plans[p].keyidx][0];
            if (fam != recipe_code(Fam::A) && fam != recipe_code(Fam::B))
                continue;
            for (std::size_t li = 0; li < plans[p].out_bk.size(); ++li) {
                const std::array<int, 3> k{plans[p].keyidx, plans[p].out_bk[li][0], plans[p].out_bk[li][1]};
                if (cand.emplace(k, ab_total).second)
                    ab_total += plans[p].out_size[li];
            }
        }
        if (ab_total <= stash_cap) { // fits ⇒ stash device-resident
            ab_off = std::move(cand);
            CProfScope _a("grow/ab_alloc");
            ab_ctx->alloc_resident(ab_total);
            if (ab_layout)
                for (const auto& kv : ab_off) {
                    const std::array<int, 5>& fk = keyList[kv.first[0]];
                    (*ab_layout)[{fk[0], fk[1], fk[2], fk[3], fk[4], kv.first[1], kv.first[2]}] = kv.second;
                }
        }
        // else: ab_off stays empty, no device stash.
    }

    std::map<std::array<int, 3>, int> accmap; // (keyidx, bra, ket) → block index in result[key]
    int ab_next = 0;                          // the first operator key not yet handed to ab_sink
    int lo = 0;
    while (lo < nplan) {
        int hi = lo;
        std::size_t rr = 0;
        while (hi < nplan) {
            rr += plans[hi].res_doubles;
            ++hi;
            if (rr >= RES_BUDGET)
                break;
        } // ≥1 sub-plan
        if (sh_dev) { // never span more than two S/H slabs (the ping-pong pair)
            int first = -1;
            for (int p = lo; p < hi; ++p) {
                const int q = sh_of(plans[p].keyidx);
                if (q < 0)
                    continue;
                const int sl = shk[static_cast<std::size_t>(q)].slab;
                if (first < 0)
                    first = sl;
                if (sl > first + 1) {
                    hi = p;
                    break;
                }
            }
            if (hi == lo)
                hi = lo + 1; // a single plan always fits
        }
        int C1MAX = 1; // chunk-global stage-2 color base (= max stage-1 occurrence over the chunk)
        for (int p = lo; p < hi; ++p)
            C1MAX = std::max(C1MAX, plans[p].c1max);

        std::unordered_map<const double*, int> opmap; // global op pool: distinct source + C.slice blocks
        std::vector<OperandHandle> ops;
        auto add_op = [&](const OperandHandle& oh) {
            auto it = opmap.find(oh.host);
            if (it != opmap.end())
                return it->second;
            const int idx = static_cast<int>(ops.size());
            opmap.emplace(oh.host, idx);
            ops.push_back(oh);
            return idx;
        };
        std::vector<int> res_size, res_cols;
        std::vector<ResidentRed> pre_reds, reds;
        std::vector<ResidentGemm> gemms;
        std::vector<int> out_size, out_rows, out_cols;
        struct Unp {
            int keyidx, outidx, bra, ket;
        };
        std::vector<Unp> unp;
        {
            CProfScope _m("grow/fap_merge"); // phase 2 sequential remap (local→global pool indices)
            for (int p = lo; p < hi; ++p) {
                SubPlan& pl = plans[p];
                if (run.cfg.debug || cprof_on()) { // per-family GEMM work: what distributing a family buys
                    double fl = 0.0;
                    for (const ResidentGemm& g : pl.g1)
                        fl += 2.0 * g.m * g.n * g.k;
                    for (const ResidentGemm& g : pl.g2)
                        fl += 2.0 * g.m * g.n * g.k;
                    g_fap_family_flops[keyList[pl.keyidx][0]] += fl;
                }
                const int res_base = static_cast<int>(res_size.size());
                const int out_base = static_cast<int>(out_size.size());
                std::vector<int> gop(pl.lop.size()); // local op idx → global op idx
                for (std::size_t i = 0; i < pl.lop.size(); ++i)
                    gop[i] = add_op(pl.lop[i]);
                res_size.insert(res_size.end(), pl.res_size.begin(), pl.res_size.end());
                res_cols.insert(res_cols.end(), pl.res_cols.begin(), pl.res_cols.end());
                for (ResidentRed r : pl.pre_reds) {
                    r.res_src = gop[r.res_src];
                    r.out_idx += res_base;
                    pre_reds.push_back(r);
                }
                for (ResidentGemm g : pl.g1) {
                    g.a_idx += res_base;
                    g.b_idx = gop[g.b_idx];
                    g.c_idx += res_base;
                    gemms.push_back(g);
                }
                for (ResidentGemm g : pl.g2) {
                    g.a_idx = gop[g.a_idx];
                    g.b_idx += res_base;
                    g.c_idx += res_base;
                    g.color += C1MAX;
                    gemms.push_back(g);
                }
                for (ResidentRed r : pl.reds) {
                    if (r.src_pool == 0) // a block of the box's sums
                        r.res_src = gop[static_cast<std::size_t>(r.res_src)];
                    else
                        r.res_src += res_base;
                    r.out_idx += out_base;
                    reds.push_back(r);
                }
                out_size.insert(out_size.end(), pl.out_size.begin(), pl.out_size.end());
                out_rows.insert(out_rows.end(), pl.out_rows.begin(), pl.out_rows.end());
                out_cols.insert(out_cols.end(), pl.out_cols.begin(), pl.out_cols.end());
                for (std::size_t li = 0; li < pl.out_bk.size(); ++li)
                    unp.push_back({pl.keyidx, out_base + static_cast<int>(li), pl.out_bk[li][0], pl.out_bk[li][1]});
            }
        } // close grow/fap_merge

        // A/B stash (only when it fit the cap, ab_off non-empty): this chunk's A/B output blocks are also
        // accumulated into ab_ctx's device buffer (keep), where the P/Q forming and the next grow read
        // them. If not stashed, keep is empty.
        const bool ab_stashed = !ab_off.empty();
        std::vector<std::array<long, 5>> keep; // {out_idx, ab_ctx offset, 1, 0, 0} (contiguous)
        if (ab_stashed)
            for (const Unp& u : unp) {
                const int fam = keyList[u.keyidx][0];
                if (fam == recipe_code(Fam::A) || fam == recipe_code(Fam::B)) // stash set: see ab_off loop
                    keep.push_back({u.outidx, static_cast<long>(ab_off.at({u.keyidx, u.bra, u.ket})), 1, 0, 0});
            }
        if (route_dev)
            for (const Unp& u : unp)
                if (is_ab(u.keyidx))
                    keep.push_back({u.outidx, static_cast<long>(route_off.at({u.keyidx, u.bra, u.ket})), 1, 0, 0});

        // Device-resident S/H: route those output blocks into their slab regions (D2D accumulate,
        // no host download). The region layout enumerates every Δq-allowed block, so a projected
        // block outside it means a wrong operator — fail loud.
        std::vector<std::pair<int, double*>> route;
        if (sh_dev) {
            for (const Unp& u : unp) {
                const int q = sh_of(u.keyidx);
                if (q < 0)
                    continue;
                const ShKey& k = shk[static_cast<std::size_t>(q)];
                sh_ensure(k.slab);
                const auto it = k.slot.find({u.bra, u.ket});
                if (it == k.slot.end())
                    throw std::runtime_error("grow S/H: projected block outside the Δq layout");
                const ShSlab& sl = shs[static_cast<std::size_t>(k.slab)];
                route.push_back({u.outidx, sl.buf + (k.off - sl.off0) + it->second});
            }
        }
        // Executor call for this chunk: pre_reds (form facs) → GEMMs (project) → reds (R += dot·M).
        std::vector<std::vector<double>> out;
        {
            CProfScope _e("grow/fap_exec");
            gpu_resident_batched_gemm(ops,
                                      res_size,
                                      gemms,
                                      out,
                                      out_size,
                                      reds,
                                      boxed ? &actx : &ctx,
                                      pre_reds,
                                      ab_stashed ? ab_ctx->stash_buffer() : route_dev,
                                      keep,
                                      false,
                                      route.empty() ? nullptr : &route,
                                      route_dev != nullptr);
        }
        {
            CProfScope _u("grow/fap_unpack");
            for (const Unp& u : unp) {
                if ((sh_dev && sh_of(u.keyidx) >= 0) || (route_dev && is_ab(u.keyidx)))
                    continue; // routed to the device region
                BlockSparseOp& bs = result[keyList[u.keyidx]];
                const std::array<int, 3> ak{u.keyidx, u.bra, u.ket};
                auto it = accmap.find(ak);
                if (it == accmap.end()) { // first contribution to this output block
                    accmap.emplace(ak, static_cast<int>(bs.blk.size()));
                    // Move the executor's download buffer straight into the block (it already holds exactly
                    // out_rows·out_cols doubles) — no std::copy, no zero-fill.
                    bs.bra.push_back(u.bra);
                    bs.ket.push_back(u.ket);
                    bs.blk.emplace_back(out_rows[u.outidx], out_cols[u.outidx], std::move(out[u.outidx]));
                }
                else { // a later sub-plan of the same operator → accumulate into the existing block
                    std::vector<double>& dst = bs.blk[it->second].data();
                    const std::vector<double>& src = out[u.outidx];
                    for (std::size_t e = 0; e < src.size(); ++e)
                        dst[e] += src[e];
                }
            }
        }
        if (ab_sink && !ab_stashed) {
            // The A/B operators whose last sub-plan ran go to the sink; the map keeps their stubs.
            const int next_key = hi < nplan ? plans[hi].keyidx : nop;
            AbOps done;
            for (; ab_next < next_key; ++ab_next) {
                const std::array<int, 5>& k = keyList[ab_next];
                if (k[0] != recipe_code(Fam::A) && k[0] != recipe_code(Fam::B))
                    continue;
                BlockSparseOp& op = result[k];
                if (op.nblocks() == 0)
                    continue;
                BlockSparseOp full = std::move(op);
                op = bs_stub_of(full, StubWhy::Offloaded);
                done.emplace_back(k, std::move(full));
            }
            if (!done.empty()) {
                CProfScope _s("grow/ab_stream");
                (*ab_sink)(std::move(done));
            }
        }
        if (sh_dev) {
            // Slabs whose last key lies before the next chunk's first key are complete here.
            int next_q = static_cast<int>(shk.size());
            if (hi < nplan) {
                next_q = -1;
                for (int p = hi; p < nplan && next_q < 0; ++p)
                    next_q = sh_of(plans[p].keyidx);
                if (next_q < 0)
                    next_q = static_cast<int>(shk.size());
            }
            for (std::size_t j = 0; j < shs.size(); ++j) {
                ShSlab& sl = shs[j];
                if (sl.k1 > next_q)
                    break;
                if (sl.begun)
                    continue;
                sh_ensure(static_cast<int>(j)); // a slab this rank never touched still joins the sum
                CProfScope _b("grow/sh_reduce");
                sl.ticket = gpu_allreduce_region_begin(sl.buf, static_cast<std::size_t>(sl.len));
                sl.begun = true;
            }
        }
        lo = hi;
    }
    if (sh_dev) { // finish: every slab completes (untouched ones as zeros) and drains in order
        for (std::size_t j = 0; j < shs.size(); ++j) {
            ShSlab& sl = shs[j];
            if (!sl.begun) {
                sh_ensure(static_cast<int>(j));
                CProfScope _b("grow/sh_reduce");
                sl.ticket = gpu_allreduce_region_begin(sl.buf, static_cast<std::size_t>(sl.len));
                sl.begun = true;
            }
        }
        for (std::size_t j = 0; j < shs.size(); ++j)
            sh_drain(static_cast<int>(j));
        sh_rebuild_all();
        shd->used = true;
    }
    if (run.cfg.debug && run.comm.rank == 0) {
        double t = 0.0;
        for (double f : g_fap_family_flops)
            t += f;
        if (t > 0)
            std::fprintf(stderr,
                         "[fap] cumulative GEMM TFLOP by family: cre %.2f · A %.2f · B %.2f · S "
                         "%.2f · H %.2f · P %.2f · Q %.2f\n",
                         g_fap_family_flops[0] / 1e12,
                         g_fap_family_flops[1] / 1e12,
                         g_fap_family_flops[2] / 1e12,
                         g_fap_family_flops[3] / 1e12,
                         g_fap_family_flops[4] / 1e12,
                         g_fap_family_flops[5] / 1e12,
                         g_fap_family_flops[6] / 1e12);
    }
    return result;
}
} // namespace

void grow_family_flops(double out[7]) {
    for (int i = 0; i < 7; ++i)
        out[i] = g_fap_family_flops[i];
}

std::map<std::array<int, 5>, BlockSparseOp> form_project_facs_gpu(const RunContext& run,
                                                                  const std::vector<SContrib>& recipe,
                                                                  const std::vector<DenseMatrix>& dots,
                                                                  const std::vector<SecRange>& secs,
                                                                  const BlockC& C,
                                                                  ShDevice* shd) {
    gpu_bs_release_matvec_buffers(); // the bond's matvec is done → its pool is the grow's VRAM
    return form_and_project_facs_gpu(run,
                                     recipe,
                                     dots,
                                     secs,
                                     C,
                                     /*ab_ctx=*/nullptr,
                                     /*ab_layout=*/nullptr,
                                     /*src_ctx=*/nullptr,
                                     /*stash_cap=*/0,
                                     shd);
}

namespace {
// The H factors by columns with the grow's S from the matvec's S′ (Config::h_cols, no S recipe): the S keys
// X holds by row tiles enter the factors by their windows on the tiles' holders; per key this rank's
// windows (none: an empty set).
HWindows h_tile_windows(const RunContext& run, const RenormBlock& X, const ShDevice* shd, bool with_s) {
    HWindows w;
    if (!h_by_cols(run, shd) || with_s)
        return w;
    static const HeldRows none;
    for (const auto& kv : X.s_tiles) {
        const auto it = X.s_held.find(kv.first);
        w[&X.S.m.at(kv.first)] = it == X.s_held.end() ? &none : &it->second;
    }
    return w;
}
} // namespace

// The system-side entry (contract in algebra/dotblocks.hpp): builds the U(1) grow recipe of cre, A, B, S
// and H, releases the matvec's device buffers and runs the executor. The environment-side entry follows.
std::map<std::array<int, 5>, BlockSparseOp> form_project_all_sys_gpu(
    const RunContext& run,
    const RenormBlock& X,
    int p,
    const Integrals& ints,
    const std::vector<int>& externals,
    const BlockC& C,
    GpuBondCtx* ab_ctx,
    std::map<std::array<int, 7>, std::size_t>* ab_layout,
    const GpuBondCtx* src_ctx,
    std::size_t stash_cap,
    ShDevice* shd,
    const AbSink* ab_sink,
    bool with_s) {
    const BSBlock bx = bs_block(X);
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots; // shared across families (each comp_*_recipe dedups dots into it)
    {
        CProfScope _r("grow/recipe");
        comp_grow_recipe(run, X, p, ints, externals, bx, /*sysSide=*/true, recipe, dots, false, with_s, false);
        filter_sh_recipe(run.dist, recipe, X, false, h_by_cols(run, shd), h_by_cols(run, shd) && !with_s);
    }
    const HWindows h_win = h_tile_windows(run, X, shd, with_s);
    {
        CProfScope _r("grow/release_mv");
        gpu_bs_release_matvec_buffers(); // matvec done for this bond → free its pool so the grow reuses the VRAM
    }
    return form_and_project_facs_gpu(run,
                                     recipe,
                                     dots,
                                     bx.secs,
                                     C,
                                     ab_ctx,
                                     ab_layout,
                                     src_ctx,
                                     stash_cap,
                                     shd,
                                     ab_sink,
                                     nullptr,
                                     nullptr,
                                     &h_win);
}
std::map<std::array<int, 5>, BlockSparseOp> form_project_all_env_gpu(
    const RunContext& run,
    const RenormBlock& X,
    int p,
    const Integrals& ints,
    const std::vector<int>& externals,
    const BlockC& C,
    GpuBondCtx* ab_ctx,
    std::map<std::array<int, 7>, std::size_t>* ab_layout,
    const GpuBondCtx* src_ctx,
    std::size_t stash_cap,
    ShDevice* shd,
    const AbSink* ab_sink,
    bool with_s) {
    const BSBlock bx = bs_block(X);
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _r("grow/recipe");
        comp_grow_recipe(run, X, p, ints, externals, bx, /*sysSide=*/false, recipe, dots, false, with_s, false);
        filter_sh_recipe(run.dist, recipe, X, false, h_by_cols(run, shd), h_by_cols(run, shd) && !with_s);
    }
    const HWindows h_win = h_tile_windows(run, X, shd, with_s);
    {
        CProfScope _r("grow/release_mv");
        gpu_bs_release_matvec_buffers(); // matvec done for this bond → free its pool so the grow reuses the VRAM
    }
    return form_and_project_facs_gpu(run,
                                     recipe,
                                     dots,
                                     bx.secs,
                                     C,
                                     ab_ctx,
                                     ab_layout,
                                     src_ctx,
                                     stash_cap,
                                     shd,
                                     ab_sink,
                                     nullptr,
                                     nullptr,
                                     &h_win);
}

namespace {

// A structural stub of the blocks (bra, ket, rows, cols).
BlockSparseOp stub_of_blocks(const std::vector<std::array<int, 4>>& blocks) {
    BlockSparseOp bs;
    bs.why = StubWhy::Foreign;
    for (const std::array<int, 4>& b : blocks) {
        bs.bra.push_back(b[0]);
        bs.ket.push_back(b[1]);
        bs.vrows.push_back(b[2]);
        bs.vcols.push_back(b[3]);
        bs.blk.emplace_back(std::min(b[2], b[3]), 1, 0.0);
    }
    return bs;
}

// A structural stub of op's blocks: their dimensions, no values.
BlockSparseOp stub_of(const BlockSparseOp& op) {
    std::vector<std::array<int, 4>> blocks;
    blocks.reserve(op.blk.size());
    for (int x = 0; x < op.nblocks(); ++x)
        blocks.push_back(
            {op.bra[static_cast<std::size_t>(x)], op.ket[static_cast<std::size_t>(x)], op.brows(x), op.bcols(x)});
    return stub_of_blocks(blocks);
}

// A host block on its way to its place on the device.
struct HostPiece {
    const double* host;
    double* dev;
    std::size_t n;
};

// The host blocks to their places through the pinned upload lane: consecutive blocks whose places follow
// each other share a lane chunk, and every thread copies a share of a chunk into the lane.
void upload_pieces(const std::vector<HostPiece>& pieces) {
    if (pieces.empty())
        return;
    const std::size_t cap = gpu_upload_stage_doubles();
    constexpr std::size_t kSlice = std::size_t{1} << 16; // doubles one thread copies at a time
    gpu_upload_stage_begin();
    int lane = 0;
    std::size_t i = 0, part = 0; // part: the doubles of pieces[i] already in a chunk
    while (i < pieces.size()) {
        if (pieces[i].n == 0) {
            ++i;
            continue;
        }
        double* const dev0 = pieces[i].dev + part;
        // the chunk's slices: {lane offset, host, doubles}
        std::vector<std::tuple<std::size_t, const double*, std::size_t>> cp;
        std::size_t fill = 0;
        while (i < pieces.size() && fill < cap) {
            const HostPiece& h = pieces[i];
            if (h.n == 0) {
                ++i;
                continue;
            }
            if (h.dev + part != dev0 + fill)
                break;
            const std::size_t take = std::min(h.n - part, cap - fill);
            for (std::size_t o = 0; o < take; o += kSlice)
                cp.emplace_back(fill + o, h.host + part + o, std::min(kSlice, take - o));
            fill += take;
            part += take;
            if (part == h.n) {
                ++i;
                part = 0;
            }
        }
        double* const buf = gpu_upload_stage(lane);
        const long ns = static_cast<long>(cp.size());
#pragma omp parallel for schedule(dynamic, 4) if (ns > 1)
        for (long k = 0; k < ns; ++k) {
            const auto& [at, h, n] = cp[static_cast<std::size_t>(k)];
            std::copy(h, h + n, buf + at);
        }
        gpu_upload_stage_issue(lane, dev0, fill);
        lane ^= 1;
    }
    gpu_upload_stage_drain();
}

// The device all-to-all of the growth by panels: on the device point to point while every rank shares
// one host, else through the host over MPI.
void panel_exchange(const double* d_send,
                    const std::vector<std::size_t>& send_off,
                    const std::vector<std::size_t>& send_n,
                    double* d_recv,
                    const std::vector<std::size_t>& recv_off,
                    const std::vector<std::size_t>& recv_n,
                    const Comm& comm) {
    if (compop_node_local_size(comm) == comm.size)
        gpu_alltoallv_region(d_send, send_off, send_n, d_recv, recv_off, recv_n, comm);
    else
        gpu_alltoallv_region_mpi(d_send, send_off, send_n, d_recv, recv_off, recv_n, comm);
}

} // namespace

std::vector<std::vector<double>> exchange_doubles(const std::vector<std::vector<double>>& send, const Comm& comm) {
    const std::size_t up = static_cast<std::size_t>(comm.size);
    std::vector<std::size_t> one_off(up), one_n(up, 1);
    for (std::size_t q = 0; q < up; ++q)
        one_off[q] = q;
    std::vector<double> sc(up), rc(up);
    for (std::size_t q = 0; q < up; ++q)
        sc[q] = static_cast<double>(send[q].size());
    compop_alltoallv_doubles(sc.data(), one_off, one_n, rc.data(), one_off, one_n, comm);
    std::vector<std::size_t> so(up), sn(up), ro(up), rn(up);
    std::vector<double> sb;
    std::size_t tot = 0;
    for (std::size_t q = 0; q < up; ++q) {
        so[q] = sb.size();
        sn[q] = send[q].size();
        sb.insert(sb.end(), send[q].begin(), send[q].end());
        ro[q] = tot;
        rn[q] = static_cast<std::size_t>(rc[q]);
        tot += rn[q];
    }
    std::vector<double> rb(std::max<std::size_t>(tot, 1));
    sb.resize(std::max<std::size_t>(sb.size(), 1));
    compop_alltoallv_doubles_large(sb.data(), so, sn, rb.data(), ro, rn, comm);
    std::vector<std::vector<double>> out(up);
    for (std::size_t q = 0; q < up; ++q)
        out[q].assign(rb.begin() + static_cast<std::ptrdiff_t>(ro[q]),
                      rb.begin() + static_cast<std::ptrdiff_t>(ro[q] + rn[q]));
    return out;
}

namespace {

// op with the blocks of `layout` in its order (zeros where op has none), op's other blocks after them.
void to_layout(BlockSparseOp& op, const std::vector<std::array<int, 4>>& layout) {
    std::map<std::array<int, 2>, int> have;
    for (int b = 0; b < op.nblocks(); ++b)
        have[{op.bra[static_cast<std::size_t>(b)], op.ket[static_cast<std::size_t>(b)]}] = b;
    std::vector<char> used(op.blk.size(), 0);
    BlockSparseOp out;
    for (const std::array<int, 4>& l : layout) {
        out.bra.push_back(l[0]);
        out.ket.push_back(l[1]);
        const auto it = have.find({l[0], l[1]});
        if (it == have.end()) {
            out.blk.emplace_back(l[2], l[3], 0.0);
            continue;
        }
        out.blk.push_back(std::move(op.blk[static_cast<std::size_t>(it->second)]));
        used[static_cast<std::size_t>(it->second)] = 1;
    }
    for (int b = 0; b < op.nblocks(); ++b)
        if (!used[static_cast<std::size_t>(b)]) {
            out.bra.push_back(op.bra[static_cast<std::size_t>(b)]);
            out.ket.push_back(op.ket[static_cast<std::size_t>(b)]);
            out.blk.push_back(std::move(op.blk[static_cast<std::size_t>(b)]));
        }
    op = std::move(out);
}

} // namespace

namespace {
// The blocks of S(i, s) over the output sectors os, in the order of the S/H completion's layout: every
// sector pair (bra, ket) the annihilation of channel s allows, bra-major. Per block: bra, ket, rows,
// cols.
std::vector<std::array<int, 4>> s_key_blocks(const SymmetryRules& rules, const std::vector<SecRange>& os, int s) {
    std::vector<std::array<int, 4>> blocks;
    const OpSymSet s_sym = op_sym(rules, OpKind::S, s, 0);
    const int nos = static_cast<int>(os.size());
    for (int ob = 0; ob < nos; ++ob)
        for (int ok = 0; ok < nos; ++ok)
            if (rules.allows(s_sym, os[ob].q, os[ok].q))
                blocks.push_back({ob, ok, os[ob].len, os[ok].len});
    return blocks;
}
} // namespace

long kept_s_key_doubles(const SymmetryRules& rules, const std::vector<SecRange>& out_secs, int s) {
    long n = 0;
    for (const std::array<int, 4>& b : s_key_blocks(rules, out_secs, s))
        n += static_cast<long>(b[2]) * b[3];
    return n;
}

bool grow_by_panels(const RunContext& run) {
    return run.cfg.grow_panels != 0 && run.comm.size > 1 && !run.sym.spin_adapted();
}

bool grow_h_by_cols(const RunContext& run) {
    return run.cfg.h_sum != 0 && run.cfg.h_cols != 0 && run.comm.size > 1 && !run.sym.spin_adapted()
           && !grow_by_panels(run);
}

bool grow_keeps_s_rows(const RunContext& run) {
    return grow_by_panels(run) && run.cfg.s_rows != 0;
}

bool grow_keeps_s_tiles(const RunContext& run) {
    return run.cfg.s_rows != 0 && run.cfg.grow_s_mv == 1 && run.cfg.grow_s_rs != 0 && run.comm.size > 1
           && !grow_by_panels(run) && !run.sym.spin_adapted();
}

namespace {
// The projection work of each kept sector of C: the elements of its isometry blocks.
std::vector<double> grow_panel_work(const BlockC& C) {
    std::vector<double> work(C.keptSecs.size(), 0.0);
    for (int a = 0; a < 4; ++a) {
        const BlockSparseOp& sl = C.slice[static_cast<std::size_t>(a)];
        for (int x = 0; x < sl.nblocks(); ++x)
            work[static_cast<std::size_t>(sl.ket[static_cast<std::size_t>(x)])] +=
                static_cast<double>(sl.blk[static_cast<std::size_t>(x)].rows())
                * sl.blk[static_cast<std::size_t>(x)].cols();
    }
    return work;
}
} // namespace

std::vector<int> grow_panel_cut(const std::vector<SecRange>& kept, const std::vector<double>& work, int np) {
    const int nk = static_cast<int>(kept.size());
    // the kept sectors in (N, 2Sz) order and the prefix sums of their work in that order
    std::vector<int> order(static_cast<std::size_t>(nk));
    for (int k = 0; k < nk; ++k)
        order[static_cast<std::size_t>(k)] = k;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const SZ& qa = kept[static_cast<std::size_t>(a)].q;
        const SZ& qb = kept[static_cast<std::size_t>(b)].q;
        return std::make_pair(qa.n, qa.two_sz) < std::make_pair(qb.n, qb.two_sz);
    });
    std::vector<double> pre(static_cast<std::size_t>(nk) + 1, 0.0);
    for (int i = 0; i < nk; ++i)
        pre[static_cast<std::size_t>(i) + 1] =
            pre[static_cast<std::size_t>(i)] + work[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])];
    const auto run = [&](int i, int j) { return pre[static_cast<std::size_t>(j)] - pre[static_cast<std::size_t>(i)]; };
    // need[i]: the fewest runs of at most `bound` that cover the sectors from i on (greedy, which is optimal)
    std::vector<int> need(static_cast<std::size_t>(nk) + 1, 0);
    const auto count = [&](double bound) {
        need[static_cast<std::size_t>(nk)] = 0;
        int j = nk;
        for (int i = nk - 1; i >= 0; --i) {
            // the run from i ends where the greedy from i ends: the first j with run(i, j + 1) > bound
            if (run(i, i + 1) > bound)
                return false;
            while (run(i, j) > bound)
                --j;
            need[static_cast<std::size_t>(i)] = 1 + need[static_cast<std::size_t>(j)];
        }
        return need[0] <= np;
    };
    // The smallest bound np runs meet is the work of some run: bisect over the sorted run sums.
    std::vector<double> sums;
    sums.reserve(static_cast<std::size_t>(nk) * static_cast<std::size_t>(nk + 1) / 2);
    for (int i = 0; i < nk; ++i)
        for (int j = i + 1; j <= nk; ++j)
            sums.push_back(run(i, j));
    std::sort(sums.begin(), sums.end());
    sums.erase(std::unique(sums.begin(), sums.end()), sums.end());
    double bound = sums.empty() ? 0.0 : sums.back();
    for (std::size_t lo = 0, hi = sums.size(); lo < hi;) {
        const std::size_t mid = (lo + hi) / 2;
        if (count(sums[mid])) {
            bound = sums[mid];
            hi = mid;
        }
        else
            lo = mid + 1;
    }
    count(bound);
    // Rank r's run ends at the cut nearest the even share (r + 1)·W/np among those that keep its run within
    // the bound and leave runs enough for the ranks after it, the earlier cut on a tie. While as many
    // sectors as ranks are left, every run takes one at least and leaves one for each rank after it.
    std::vector<int> holder(static_cast<std::size_t>(nk), 0);
    int i = 0;
    for (int r = 0; r < np; ++r) {
        int e = i;
        if (r == np - 1)
            e = nk;
        else {
            const double target = pre[static_cast<std::size_t>(nk)] * (r + 1) / np;
            const bool each = nk - i >= np - r;
            const int last = each ? nk - (np - r - 1) : nk;
            double best = -1.0;
            for (int j = each ? i + 1 : i; j <= last && run(i, j) <= bound; ++j) {
                if (need[static_cast<std::size_t>(j)] > np - r - 1)
                    continue;
                const double d = std::fabs(pre[static_cast<std::size_t>(j)] - target);
                if (best < 0.0 || d < best) {
                    best = d;
                    e = j;
                }
            }
        }
        for (int k = i; k < e; ++k)
            holder[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])] = r;
        i = e;
    }
    return holder;
}

std::vector<int> grow_panel_holders(const BlockC& C, int np) {
    return grow_panel_cut(C.keptSecs, grow_panel_work(C), np);
}

void hold_s_rows(const RunContext& run, RenormBlock& X, std::vector<int> holders) {
    const SymmetryRules& rules = run.sym;
    const Distribution& dist = run.dist;
    const int me = run.comm.rank;
    const std::size_t up = static_cast<std::size_t>(run.comm.size);
    const int n1 = n_one_channels(rules);
    std::vector<std::vector<std::array<int, 4>>> lay(static_cast<std::size_t>(n1));
    for (int sp = 0; sp < n1; ++sp)
        lay[static_cast<std::size_t>(sp)] = s_key_blocks(rules, X.secs, sp);
    // the block (bra, ket) of op, -1 if it has none
    const auto block_of = [](const BlockSparseOp& op) {
        std::map<std::array<int, 2>, int> at;
        for (int x = 0; x < op.nblocks(); ++x)
            at[{op.bra[static_cast<std::size_t>(x)], op.ket[static_cast<std::size_t>(x)]}] = x;
        return at;
    };
    // per key in the store's order and per block of its layout: from the key's owner to the holder of the row sector
    std::vector<std::vector<double>> send(up);
    for (const auto& [k, op] : X.S.m) {
        if (dist.s_key_owner(k[0], k[1]) != me)
            continue;
        const std::map<std::array<int, 2>, int> at = block_of(op);
        for (const std::array<int, 4>& b : lay[static_cast<std::size_t>(k[1])]) {
            const int q = holders[static_cast<std::size_t>(b[0])];
            if (q == me)
                continue;
            std::vector<double>& v = send[static_cast<std::size_t>(q)];
            const auto it = at.find({b[0], b[1]});
            if (it == at.end())
                v.insert(v.end(), static_cast<std::size_t>(b[2]) * static_cast<std::size_t>(b[3]), 0.0);
            else
                v.insert(v.end(),
                         op.blk[static_cast<std::size_t>(it->second)].data().begin(),
                         op.blk[static_cast<std::size_t>(it->second)].data().end());
        }
    }
    const std::vector<std::vector<double>> got = exchange_doubles(send, run.comm);
    std::vector<std::size_t> pos(up, 0);
    for (auto& [k, op] : X.S.m) {
        const int ow = dist.s_key_owner(k[0], k[1]);
        const std::map<std::array<int, 2>, int> at = ow == me ? block_of(op) : std::map<std::array<int, 2>, int>();
        BlockSparseOp held;
        held.id = std::move(op.id);
        for (const std::array<int, 4>& b : lay[static_cast<std::size_t>(k[1])]) {
            if (holders[static_cast<std::size_t>(b[0])] != me)
                continue;
            held.bra.push_back(b[0]);
            held.ket.push_back(b[1]);
            if (ow != me) {
                const std::vector<double>& v = got[static_cast<std::size_t>(ow)];
                std::size_t& o = pos[static_cast<std::size_t>(ow)];
                const std::size_t n = static_cast<std::size_t>(b[2]) * static_cast<std::size_t>(b[3]);
                held.blk.emplace_back(b[2],
                                      b[3],
                                      std::vector<double>(v.begin() + static_cast<std::ptrdiff_t>(o),
                                                          v.begin() + static_cast<std::ptrdiff_t>(o + n)));
                o += n;
                continue;
            }
            const auto it = at.find({b[0], b[1]});
            if (it == at.end())
                held.blk.emplace_back(b[2], b[3], 0.0);
            else
                held.blk.push_back(std::move(op.blk[static_cast<std::size_t>(it->second)]));
        }
        op = std::move(held);
    }
    X.s_rows = std::move(holders);
}

std::map<std::array<int, 2>, BlockSparseOp> project_kept_s(const RunContext& run,
                                                           const KeptS& kept,
                                                           const std::vector<SecRange>& secs,
                                                           const BlockC& C,
                                                           const std::vector<SecRange>& out_secs,
                                                           const std::vector<int>& externals,
                                                           std::map<std::array<int, 2>, RowTiles>* tiles,
                                                           std::map<std::array<int, 2>, HeldRows>* held) {
    const SymmetryRules& rules = run.sym;
    const Distribution& dist = run.dist;
    const int np = dist.size(), me = dist.rank();
    const int n1 = n_one_channels(rules);
    // The layout of a key per channel: its blocks and their offsets in the key's flat region.
    std::vector<std::vector<std::array<int, 4>>> lay(static_cast<std::size_t>(n1));
    std::vector<std::map<std::array<int, 2>, long>> slot(static_cast<std::size_t>(n1));
    std::vector<long> klen(static_cast<std::size_t>(n1), 0);
    for (int sp = 0; sp < n1; ++sp) {
        lay[static_cast<std::size_t>(sp)] = s_key_blocks(rules, out_secs, sp);
        for (const std::array<int, 4>& b : lay[static_cast<std::size_t>(sp)]) {
            slot[static_cast<std::size_t>(sp)][{b[0], b[1]}] = klen[static_cast<std::size_t>(sp)];
            klen[static_cast<std::size_t>(sp)] += static_cast<long>(b[2]) * b[3];
        }
    }
    std::vector<std::array<int, 2>> keys;
    {
        std::vector<int> ext(externals);
        std::sort(ext.begin(), ext.end());
        for (int i : ext)
            for (int sp = 0; sp < n1; ++sp)
                keys.push_back({i, sp});
    }
    // The ranks that hold rows of a key: the ranks of its parts under the split, else its S-key owner.
    const bool split = !kept.split.empty();
    auto holders = [&](const std::array<int, 2>& k) {
        std::vector<int> r;
        if (split)
            if (const std::vector<SPart>* ps = kept.split.parts(k[0], k[1])) {
                for (const SPart& pt : *ps)
                    if (pt.hi > pt.lo)
                        r.push_back(pt.rank);
                std::sort(r.begin(), r.end());
                r.erase(std::unique(r.begin(), r.end()), r.end());
                return r;
            }
        r.push_back(dist.s_key_owner(k[0], k[1]));
        return r;
    };
    // Every rank sends the same messages only if every rank holds the same split.
    if (np > 1) {
        std::uint64_t h = 1469598103934665603ull;
        auto mix = [&h](long long v) { h = (h ^ static_cast<std::uint64_t>(v)) * 1099511628211ull; };
        mix(static_cast<long long>(keys.size()));
        for (const std::array<int, 2>& k : keys)
            for (int r : holders(k))
                mix(r);
        if (!compop_all_agree_u64(h))
            throw std::runtime_error("grow S from the matvec: the ranks hold different S splits");
    }
    // Held by row tiles: every key's tiles over its holders.
    if (tiles)
        for (const std::array<int, 2>& k : keys)
            (*tiles)[k] = row_tiles(lay[static_cast<std::size_t>(k[1])], out_secs, holders(k));

    // Parts of one key may overlap (the row boxes' slots give a key to every rank of its slot): of a row
    // sector held by several parts only the first part's rank projects it, so the holders' sum counts it once.
    // Per key, the blocks this rank projects, where it holds rows another part holds first; absent: all.
    std::map<std::array<int, 2>, std::vector<char>> first_rows;
    if (split)
        for (const std::array<int, 2>& k : keys) {
            const std::vector<SPart>* ps = kept.split.parts(k[0], k[1]);
            if (!ps)
                continue;
            int top = 0;
            for (const SPart& pt : *ps)
                top = std::max(top, pt.hi);
            std::vector<int> first(static_cast<std::size_t>(top), -1);
            bool shared = false;
            for (const SPart& pt : *ps)
                for (int q = pt.lo; q < pt.hi; ++q) {
                    int& f = first[static_cast<std::size_t>(q)];
                    if (f < 0)
                        f = pt.rank;
                    else if (f != pt.rank)
                        shared = true;
                }
            if (!shared)
                continue;
            std::vector<char> mine(first.size(), 0);
            for (std::size_t q = 0; q < first.size(); ++q)
                mine[q] = first[q] == me ? 1 : 0;
            first_rows[k] = std::move(mine);
        }
    std::deque<BlockSparseOp> firsts; // a factor's blocks of the sectors this rank projects first

    // The projection of the factors this rank holds: one contribution per factor, as it is.
    std::map<std::array<int, 5>, BlockSparseOp> R;
    {
        std::vector<SContrib> recipe;
        std::vector<DenseMatrix> dots;
        {
            CProfScope _r("grow/s_mv/recipe");
            auto did_of = [&](const DenseMatrix& d) {
                for (std::size_t x = 0; x < dots.size(); ++x)
                    if (dots[x].rows() == d.rows() && dots[x].cols() == d.cols() && dots[x].data() == d.data())
                        return static_cast<int>(x);
                dots.push_back(d);
                return static_cast<int>(dots.size()) - 1;
            };
            for (const auto& [key, O] : kept.S)
                for (const Fac& f : O.facs) {
                    const BlockSparseOp* src = &f.ref();
                    if (const auto fr = first_rows.find(key); fr != first_rows.end()) {
                        const std::vector<char>& mine = fr->second;
                        BlockSparseOp sub; // the factor's blocks of those sectors, under its name
                        sub.id.set(src->id.get());
                        sub.why = src->why;
                        for (int x = 0; x < src->nblocks(); ++x) {
                            const std::size_t i = static_cast<std::size_t>(x);
                            const int bra = src->bra[i];
                            if (bra >= static_cast<int>(mine.size()) || !mine[static_cast<std::size_t>(bra)])
                                continue;
                            sub.blk.push_back(src->blk[i]);
                            sub.bra.push_back(bra);
                            sub.ket.push_back(src->ket[i]);
                            if (src->shell()) {
                                sub.vrows.push_back(src->vrows[i]);
                                sub.vcols.push_back(src->vcols[i]);
                            }
                        }
                        if (sub.nblocks() != src->nblocks()) { // else every block is this rank's first
                            firsts.push_back(std::move(sub));
                            src = &firsts.back();
                        }
                    }
                    const BlockSparseOp& b = *src;
                    if (b.nblocks() == 0)
                        continue;
                    SContrib c{};
                    c.key = {key[0], key[1], 0, 0};
                    c.did = did_of(f.dot);
                    c.src = &b;
                    c.w = f.coeff;
                    c.tr = false;
                    c.parBra = false;
                    c.parKet = f.oddL; // the open ket parity of a borrowed factor
                    c.family = recipe_code(Fam::S);
                    recipe.push_back(c);
                }
        }
        if (!recipe.empty() || grow_box_of(run).g > 1) // the box is collective
            R = form_and_project_facs_gpu(run, recipe, dots, secs, C);
    }
    // A key's projection on this rank, flat in the key's layout (zeros where it has no block).
    auto flat_into = [&](const std::array<int, 2>& k, double* out) {
        const auto it = R.find({recipe_code(Fam::S), k[0], k[1], 0, 0});
        if (it == R.end())
            return;
        const BlockSparseOp& op = it->second;
        const std::map<std::array<int, 2>, long>& sl = slot[static_cast<std::size_t>(k[1])];
        for (int x = 0; x < op.nblocks(); ++x) {
            const auto si = sl.find({op.bra[static_cast<std::size_t>(x)], op.ket[static_cast<std::size_t>(x)]});
            if (si == sl.end())
                throw std::runtime_error("grow S from the matvec: projected block outside the Δq layout");
            const std::vector<double>& v = op.blk[static_cast<std::size_t>(x)].data();
            for (std::size_t e = 0; e < v.size(); ++e)
                out[si->second + static_cast<long>(e)] += v[e];
        }
    };
    // The owned keys: this rank's projection, then the parts of the other holders in rank order.
    std::map<std::array<int, 2>, std::vector<double>> acc;
    for (const std::array<int, 2>& k : keys)
        if (dist.s_key_owner(k[0], k[1]) == me) {
            std::vector<double>& a = acc[k];
            a.assign(static_cast<std::size_t>(klen[static_cast<std::size_t>(k[1])]), 0.0);
            flat_into(k, a.data());
        }
    if (split && np > 1 && run.cfg.grow_s_rs != 0) {
        // The holders of a key sum its projections by a reduce-scatter: holder j of p (in rank order) sums
        // the j-th of p equal chunks of the key's flat layout over the holders in rank order, then sends
        // the sum to the key's owner, which lays the chunks side by side. A rank so sends and receives
        // about the size of the keys it holds parts of, whatever the parts per key. Batches of whole keys
        // keep every rank's send and receive volume of either exchange within the budget; every rank cuts
        // the same batches from the shared split.
        // With tiles the chunks are the tiles.
        struct RsKey {
            int q = 0, owner = 0;
            std::vector<int> h;
            long len = 0;
            std::vector<long> cut; // with tiles: the tiles' flat bounds
            long lo(int j) const {
                return cut.empty() ? len * j / static_cast<long>(h.size()) : cut[static_cast<std::size_t>(j)];
            }
            long size(int j) const { return lo(j + 1) - lo(j); }
        };
        std::vector<RsKey> rk;
        for (std::size_t q = 0; q < keys.size(); ++q) {
            RsKey k;
            k.q = static_cast<int>(q);
            k.owner = dist.s_key_owner(keys[q][0], keys[q][1]);
            k.h = holders(keys[q]);
            k.len = klen[static_cast<std::size_t>(keys[q][1])];
            if (k.h.size() == 1 && k.h[0] == k.owner)
                continue; // the owner holds the key whole
            if (tiles) {
                const RowTiles& t = tiles->at(keys[q]);
                for (int j = 0; j <= t.tiles(); ++j)
                    k.cut.push_back(t.flat_at(j, lay[static_cast<std::size_t>(keys[q][1])], out_secs));
            }
            rk.push_back(std::move(k));
        }
        const long budget = std::max(run.mem.comps_slab_budget(), 1L);
        const std::size_t P = static_cast<std::size_t>(np);
        CProfScope _x("grow/s_parts");
        std::size_t b0 = 0;
        while (b0 < rk.size()) {
            // per rank: doubles sent and received in the reduce-scatter and in the gather
            std::vector<long> vol(4 * P, 0);
            std::size_t b1 = b0;
            while (b1 < rk.size()) {
                // the key's additions: holder j sends the other chunks and receives p − 1 of its own,
                // and sends its sum to the owner unless it is the owner
                const RsKey& k = rk[b1];
                const int p = static_cast<int>(k.h.size());
                std::vector<std::pair<std::size_t, long>> add;
                for (int j = 0; j < p; ++j) {
                    const std::size_t hj = static_cast<std::size_t>(k.h[static_cast<std::size_t>(j)]);
                    add.push_back({4 * hj, k.len - k.size(j)});
                    add.push_back({4 * hj + 1, (p - 1) * k.size(j)});
                    if (k.h[static_cast<std::size_t>(j)] != k.owner) {
                        add.push_back({4 * hj + 2, k.size(j)});
                        add.push_back({4 * static_cast<std::size_t>(k.owner) + 3, k.size(j)});
                    }
                }
                for (const auto& [at, n] : add)
                    vol[at] += n;
                bool over = false;
                for (const auto& [at, n] : add)
                    over = over || vol[at] > budget;
                if (b1 > b0 && over) {
                    for (const auto& [at, n] : add)
                        vol[at] -= n;
                    break;
                }
                ++b1;
            }
            // this rank's place among a key's holders, -1 if none
            auto place_of = [&](const RsKey& k) {
                const auto it = std::lower_bound(k.h.begin(), k.h.end(), me);
                return it != k.h.end() && *it == me ? static_cast<int>(it - k.h.begin()) : -1;
            };
            // this rank's projection of every key of the batch it holds
            std::map<std::size_t, std::vector<double>> flat;
            for (std::size_t b = b0; b < b1; ++b)
                if (place_of(rk[b]) >= 0) {
                    std::vector<double>& f = flat[b];
                    f.assign(static_cast<std::size_t>(rk[b].len), 0.0);
                    flat_into(keys[static_cast<std::size_t>(rk[b].q)], f.data());
                }
            // The reduce-scatter: by peer, the batch's keys in order, the peer's chunk of this rank's
            // projection; received, this rank's chunk of the peer's.
            std::vector<std::size_t> soff(P, 0), sn(P, 0), roff(P, 0), rn(P, 0);
            for (std::size_t b = b0; b < b1; ++b) {
                const int mine = place_of(rk[b]);
                if (mine < 0)
                    continue;
                for (int j = 0; j < static_cast<int>(rk[b].h.size()); ++j)
                    if (j != mine) {
                        const std::size_t peer = static_cast<std::size_t>(rk[b].h[static_cast<std::size_t>(j)]);
                        sn[peer] += static_cast<std::size_t>(rk[b].size(j));
                        rn[peer] += static_cast<std::size_t>(rk[b].size(mine));
                    }
            }
            std::size_t st = 0, rt = 0;
            for (std::size_t p = 0; p < P; ++p) {
                soff[p] = st;
                roff[p] = rt;
                st += sn[p];
                rt += rn[p];
            }
            std::vector<double> sbuf(std::max<std::size_t>(st, 1), 0.0), rbuf(std::max<std::size_t>(rt, 1), 0.0);
            // per key of the batch and holder: where its chunk of this rank's share starts in rbuf
            std::map<std::pair<std::size_t, int>, std::size_t> got;
            {
                std::vector<std::size_t> sat = soff, rat = roff;
                for (std::size_t b = b0; b < b1; ++b) {
                    const int mine = place_of(rk[b]);
                    if (mine < 0)
                        continue;
                    const std::vector<double>& f = flat.at(b);
                    for (int j = 0; j < static_cast<int>(rk[b].h.size()); ++j) {
                        if (j == mine)
                            continue;
                        const std::size_t peer = static_cast<std::size_t>(rk[b].h[static_cast<std::size_t>(j)]);
                        std::copy(f.begin() + rk[b].lo(j), f.begin() + rk[b].lo(j + 1), sbuf.begin() + sat[peer]);
                        sat[peer] += static_cast<std::size_t>(rk[b].size(j));
                        got[{b, j}] = rat[peer];
                        rat[peer] += static_cast<std::size_t>(rk[b].size(mine));
                    }
                }
            }
            compop_alltoallv_doubles_large(sbuf.data(), soff, sn, rbuf.data(), roff, rn, run.comm);
            // This rank's chunk of every key it holds, summed over the holders in rank order.
            std::map<std::size_t, std::vector<double>> sum;
            for (std::size_t b = b0; b < b1; ++b) {
                const int mine = place_of(rk[b]);
                if (mine < 0)
                    continue;
                const std::vector<double>& f = flat.at(b);
                std::vector<double>& a = sum[b];
                a.assign(static_cast<std::size_t>(rk[b].size(mine)), 0.0);
                for (int j = 0; j < static_cast<int>(rk[b].h.size()); ++j) {
                    const double* x = j == mine ? f.data() + rk[b].lo(mine) : rbuf.data() + got.at({b, j});
                    for (std::size_t e = 0; e < a.size(); ++e)
                        a[e] += x[e];
                }
            }
            // Held by tiles: every holder keeps its summed chunk.
            if (tiles) {
                for (std::size_t b = b0; b < b1; ++b) {
                    const int mine = place_of(rk[b]);
                    if (mine < 0)
                        continue;
                    const std::array<int, 2>& k = keys[static_cast<std::size_t>(rk[b].q)];
                    (*held)[k] = held_from_flat(tiles->at(k),
                                                mine,
                                                lay[static_cast<std::size_t>(k[1])],
                                                out_secs,
                                                sum.at(b).data());
                }
                b0 = b1;
                continue;
            }
            // The gather: every holder but the owner sends its summed chunk to the key's owner.
            std::fill(sn.begin(), sn.end(), 0);
            std::fill(rn.begin(), rn.end(), 0);
            for (std::size_t b = b0; b < b1; ++b) {
                const RsKey& k = rk[b];
                const int mine = place_of(k);
                if (mine >= 0 && me != k.owner)
                    sn[static_cast<std::size_t>(k.owner)] += static_cast<std::size_t>(k.size(mine));
                if (me == k.owner)
                    for (int j = 0; j < static_cast<int>(k.h.size()); ++j)
                        if (k.h[static_cast<std::size_t>(j)] != me)
                            rn[static_cast<std::size_t>(k.h[static_cast<std::size_t>(j)])] +=
                                static_cast<std::size_t>(k.size(j));
            }
            st = rt = 0;
            for (std::size_t p = 0; p < P; ++p) {
                soff[p] = st;
                roff[p] = rt;
                st += sn[p];
                rt += rn[p];
            }
            sbuf.assign(std::max<std::size_t>(st, 1), 0.0);
            rbuf.assign(std::max<std::size_t>(rt, 1), 0.0);
            {
                std::vector<std::size_t> sat = soff;
                for (std::size_t b = b0; b < b1; ++b) {
                    const RsKey& k = rk[b];
                    const int mine = place_of(k);
                    if (mine < 0 || me == k.owner)
                        continue;
                    const std::vector<double>& a = sum.at(b);
                    std::copy(a.begin(), a.end(), sbuf.begin() + sat[static_cast<std::size_t>(k.owner)]);
                    sat[static_cast<std::size_t>(k.owner)] += a.size();
                }
            }
            compop_alltoallv_doubles_large(sbuf.data(), soff, sn, rbuf.data(), roff, rn, run.comm);
            // The owner lays the chunks side by side, in the order its peers sent them.
            std::vector<std::size_t> rat = roff;
            for (std::size_t b = b0; b < b1; ++b) {
                const RsKey& k = rk[b];
                if (me != k.owner)
                    continue;
                std::vector<double>& a = acc.at(keys[static_cast<std::size_t>(k.q)]);
                for (int j = 0; j < static_cast<int>(k.h.size()); ++j) {
                    const int h = k.h[static_cast<std::size_t>(j)];
                    const double* x = nullptr;
                    if (h == me)
                        x = sum.at(b).data();
                    else {
                        x = rbuf.data() + rat[static_cast<std::size_t>(h)];
                        rat[static_cast<std::size_t>(h)] += static_cast<std::size_t>(k.size(j));
                    }
                    std::copy(x, x + k.size(j), a.begin() + k.lo(j));
                }
            }
            b0 = b1;
        }
    }
    else if (split && np > 1) {
        // The messages: every holder of a key but its owner sends its projection to the owner. Batches of
        // whole keys keep each rank's send and receive volume of one exchange within the budget; every
        // rank cuts the same batches from the shared split.
        struct Msg {
            int key, from, to;
        };
        std::vector<Msg> msgs;
        for (std::size_t q = 0; q < keys.size(); ++q) {
            const int o = dist.s_key_owner(keys[q][0], keys[q][1]);
            for (int r : holders(keys[q]))
                if (r != o)
                    msgs.push_back({static_cast<int>(q), r, o});
        }
        const long budget = std::max(run.mem.comps_slab_budget(), 1L);
        CProfScope _x("grow/s_parts");
        std::size_t m0 = 0;
        while (m0 < msgs.size()) {
            std::vector<long> snd(static_cast<std::size_t>(np), 0), rcv(static_cast<std::size_t>(np), 0);
            std::size_t m1 = m0;
            while (m1 < msgs.size()) {
                // whole keys only: the messages of one key go together
                std::size_t m2 = m1;
                const int key = msgs[m1].key;
                long add_s = 0, add_r = 0;
                std::vector<long> s2 = snd, r2 = rcv;
                while (m2 < msgs.size() && msgs[m2].key == key) {
                    const long n = klen[static_cast<std::size_t>(keys[static_cast<std::size_t>(key)][1])];
                    s2[static_cast<std::size_t>(msgs[m2].from)] += n;
                    r2[static_cast<std::size_t>(msgs[m2].to)] += n;
                    add_s = std::max(add_s, s2[static_cast<std::size_t>(msgs[m2].from)]);
                    add_r = std::max(add_r, r2[static_cast<std::size_t>(msgs[m2].to)]);
                    ++m2;
                }
                if (m1 > m0 && std::max(add_s, add_r) > budget)
                    break;
                snd = std::move(s2);
                rcv = std::move(r2);
                m1 = m2;
            }
            // This rank's buffers: by peer, the batch's messages in order.
            std::vector<std::size_t> soff(static_cast<std::size_t>(np), 0), sn(static_cast<std::size_t>(np), 0),
                roff(static_cast<std::size_t>(np), 0), rn(static_cast<std::size_t>(np), 0);
            for (std::size_t m = m0; m < m1; ++m) {
                const long n = klen[static_cast<std::size_t>(keys[static_cast<std::size_t>(msgs[m].key)][1])];
                if (msgs[m].from == me)
                    sn[static_cast<std::size_t>(msgs[m].to)] += static_cast<std::size_t>(n);
                if (msgs[m].to == me)
                    rn[static_cast<std::size_t>(msgs[m].from)] += static_cast<std::size_t>(n);
            }
            std::size_t st = 0, rt = 0;
            for (int p = 0; p < np; ++p) {
                soff[static_cast<std::size_t>(p)] = st;
                roff[static_cast<std::size_t>(p)] = rt;
                st += sn[static_cast<std::size_t>(p)];
                rt += rn[static_cast<std::size_t>(p)];
            }
            std::vector<double> sbuf(std::max<std::size_t>(st, 1), 0.0), rbuf(std::max<std::size_t>(rt, 1), 0.0);
            {
                std::vector<std::size_t> at = soff;
                for (std::size_t m = m0; m < m1; ++m)
                    if (msgs[m].from == me) {
                        const std::array<int, 2>& k = keys[static_cast<std::size_t>(msgs[m].key)];
                        std::size_t& o = at[static_cast<std::size_t>(msgs[m].to)];
                        flat_into(k, sbuf.data() + o);
                        o += static_cast<std::size_t>(klen[static_cast<std::size_t>(k[1])]);
                    }
            }
            compop_alltoallv_doubles_large(sbuf.data(), soff, sn, rbuf.data(), roff, rn);
            // The received parts, summed onto the owned keys in the order of their senders.
            std::vector<std::size_t> at = roff;
            for (int p = 0; p < np; ++p)
                for (std::size_t m = m0; m < m1; ++m) {
                    if (msgs[m].to != me || msgs[m].from != p)
                        continue;
                    const std::array<int, 2>& k = keys[static_cast<std::size_t>(msgs[m].key)];
                    std::vector<double>& a = acc.at(k);
                    std::size_t& o = at[static_cast<std::size_t>(p)];
                    for (std::size_t e = 0; e < a.size(); ++e)
                        a[e] += rbuf[o + e];
                    o += a.size();
                }
            m0 = m1;
        }
    }
    // Every key: the owned ones in full, the others as the structural stubs of the same blocks; held by
    // tiles, the owner of a key it holds alone keeps it as its one tile and every key is a stub.
    std::map<std::array<int, 2>, BlockSparseOp> out;
    for (const std::array<int, 2>& k : keys) {
        BlockSparseOp bs;
        const std::vector<std::array<int, 4>>& bl = lay[static_cast<std::size_t>(k[1])];
        auto ai = acc.find(k);
        if (tiles && ai != acc.end()) {
            const RowTiles& t = tiles->at(k);
            if (t.tiles() == 1 && t.holder[0] == me)
                (*held)[k] = held_from_flat(t, 0, bl, out_secs, ai->second.data());
            ai = acc.end();
        }
        if (ai != acc.end()) {
            long o = 0;
            for (const std::array<int, 4>& b : bl) {
                const long n = static_cast<long>(b[2]) * b[3];
                DenseMatrix m(b[2], b[3], 0.0);
                std::copy(ai->second.begin() + o, ai->second.begin() + o + n, m.data().begin());
                o += n;
                bs.bra.push_back(b[0]);
                bs.ket.push_back(b[1]);
                bs.blk.push_back(std::move(m));
            }
        }
        else {
            bs.why = StubWhy::Foreign;
            for (const std::array<int, 4>& b : bl) {
                bs.bra.push_back(b[0]);
                bs.ket.push_back(b[1]);
                bs.vrows.push_back(b[2]);
                bs.vcols.push_back(b[3]);
                bs.blk.emplace_back(std::min(b[2], b[3]), 1, 0.0);
            }
        }
        out[k] = std::move(bs);
    }
    return out;
}

std::map<std::array<int, 5>, BlockSparseOp> form_project_panels_gpu(
    const RunContext& run,
    const RenormBlock& X,
    int p,
    const Integrals& ints,
    const std::vector<int>& externals,
    const BlockC& C,
    bool sysSide,
    const GpuBondCtx* src_ctx,
    ShDevice& shd,
    GpuBondCtx& ab_ctx,
    std::map<std::array<int, 7>, std::size_t>& ab_layout,
    std::size_t stash_cap) {
    const SymmetryRules& rules = run.sym;
    const Distribution& dist = run.dist;
    const Comm& comm = run.comm;
    const int np = comm.size, me = comm.rank;
    const std::size_t up = static_cast<std::size_t>(np);
    const int nk = static_cast<int>(C.keptSecs.size()), nx = static_cast<int>(X.secs.size());
    const int n1 = n_one_channels(rules);

    // The panels: each kept sector to a rank by the panel rule (grow_panel_holders).
    std::vector<int> panel_of;
    std::vector<char> mine(static_cast<std::size_t>(nk), 0);
    std::vector<std::vector<int>> readers(static_cast<std::size_t>(nx)); // per block sector: the ranks reading its rows
    {
        CProfScope _pp("grow/panel-plan");
        panel_of = grow_panel_holders(C, np);
        const std::vector<double> work = grow_panel_work(C);
        double held = 0.0;
        for (int k = 0; k < nk; ++k)
            if (panel_of[static_cast<std::size_t>(k)] == me) {
                mine[static_cast<std::size_t>(k)] = 1;
                held += work[static_cast<std::size_t>(k)];
            }
        law_add("grow/panel-work", "el", held);
        for (int a = 0; a < 4; ++a) {
            const BlockSparseOp& sl = C.slice[static_cast<std::size_t>(a)];
            for (int x = 0; x < sl.nblocks(); ++x)
                readers[static_cast<std::size_t>(sl.bra[static_cast<std::size_t>(x)])].push_back(
                    panel_of[static_cast<std::size_t>(sl.ket[static_cast<std::size_t>(x)])]);
        }
        for (std::vector<int>& r : readers) {
            std::sort(r.begin(), r.end());
            r.erase(std::unique(r.begin(), r.end()), r.end());
        }
    }

    // The source view Xv: every stored operator of X as a stub of its layout (the A/B of every rank: their
    // layouts gathered from their owners). The blocks this rank reads resolve in the receive context below.
    RenormBlock Xv;
    Xv.id = issue_block_id(sysSide ? 'L' : 'R', -1);
    Xv.e.orbs = X.e.orbs;
    Xv.e.dim = X.e.dim;
    Xv.qn = X.qn;
    Xv.setbasis();
    Xv.cre.resize(X.cre.size());
    Xv.des.resize(X.des.size());
    for (std::size_t a = 0; a < X.cre.size(); ++a)
        for (int sp = 0; sp < 2; ++sp) {
            Xv.cre[a][static_cast<std::size_t>(sp)] = stub_of(X.cre[a][static_cast<std::size_t>(sp)]);
            if (a < X.des.size())
                Xv.des[a][static_cast<std::size_t>(sp)] = stub_of(X.des[a][static_cast<std::size_t>(sp)]);
        }
    // S with its rows divided (s_rows): every rank holds the rows of its sectors of the Δq-allowed layout
    const std::vector<int>* xs = X.s_rows.empty() ? nullptr : &X.s_rows;
    for (const auto& kv : X.S.m)
        Xv.S.m[kv.first] = xs ? stub_of_blocks(s_key_blocks(rules, X.secs, kv.first[1])) : stub_of(kv.second);
    Xv.H = stub_of(X.H);
    {
        CProfScope _l("grow/panel-layouts");
        // this rank's A/B pairs: family, key, blocks (bra, ket, rows, cols)
        std::vector<double> lay;
        for (int fam = 0; fam < 2; ++fam)
            for (const auto& kv : (fam ? X.B : X.A).m) {
                if (dist.pair_key_owner(kv.first) != me)
                    continue;
                const BlockSparseOp& op = kv.second;
                lay.insert(lay.end(),
                           {static_cast<double>(fam),
                            static_cast<double>(kv.first[0]),
                            static_cast<double>(kv.first[1]),
                            static_cast<double>(kv.first[2]),
                            static_cast<double>(kv.first[3]),
                            static_cast<double>(op.nblocks())});
                for (int x = 0; x < op.nblocks(); ++x)
                    lay.insert(lay.end(),
                               {static_cast<double>(op.bra[static_cast<std::size_t>(x)]),
                                static_cast<double>(op.ket[static_cast<std::size_t>(x)]),
                                static_cast<double>(op.brows(x)),
                                static_cast<double>(op.bcols(x))});
            }
        const std::vector<std::vector<double>> got = exchange_doubles(std::vector<std::vector<double>>(up, lay), comm);
        for (const std::vector<double>& v : got)
            for (std::size_t at = 0; at < v.size();) {
                const int fam = static_cast<int>(v[at]);
                const std::array<int, 4> key{static_cast<int>(v[at + 1]),
                                             static_cast<int>(v[at + 2]),
                                             static_cast<int>(v[at + 3]),
                                             static_cast<int>(v[at + 4])};
                const int nb = static_cast<int>(v[at + 5]);
                at += 6;
                std::vector<std::array<int, 4>> bl;
                for (int x = 0; x < nb; ++x, at += 4)
                    bl.push_back({static_cast<int>(v[at]),
                                  static_cast<int>(v[at + 1]),
                                  static_cast<int>(v[at + 2]),
                                  static_cast<int>(v[at + 3])});
                (fam ? Xv.B : Xv.A).m[key] = stub_of_blocks(bl);
            }
    }
    seal_ids(Xv);

    // The recipe of every output over the view (every rank's keys), and the ranks each source block
    // reaches: the readers of the block sector its rows feed (the transposed sources by their columns).
    const BSBlock bx = bs_block(Xv);
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _r("grow/recipe");
        comp_grow_recipe(run, Xv, p, ints, externals, bx, sysSide, recipe, dots, false, true, /*owned=*/false);
    }
    std::map<const BlockSparseOp*, std::vector<std::vector<int>>> need; // per source and block: its readers
    for (const SContrib& c : recipe) {
        std::vector<std::vector<int>>& nv = need[c.src];
        nv.resize(static_cast<std::size_t>(c.src->nblocks()));
        const bool tr = c.tr != c.hc_pair;
        for (int x = 0; x < c.src->nblocks(); ++x) {
            const int ob = tr ? c.src->ket[static_cast<std::size_t>(x)] : c.src->bra[static_cast<std::size_t>(x)];
            for (const int r : readers[static_cast<std::size_t>(ob)])
                nv[static_cast<std::size_t>(x)].push_back(r);
        }
    }
    for (auto& [op, nv] : need)
        for (std::vector<int>& r : nv) {
            std::sort(r.begin(), r.end());
            r.erase(std::unique(r.begin(), r.end()), r.end());
        }
    // the readers of block x of a view (none when the recipe does not read the view)
    const auto readers_of = [&](const BlockSparseOp* view, int x) {
        const auto it = need.find(view);
        return it == need.end() ? std::vector<int>() : it->second[static_cast<std::size_t>(x)];
    };

    // The deliveries, in one order every rank enumerates: a block of X with the values on its owner (-1:
    // every rank holds it), the view block its readers register it as, and the readers. A cre block also
    // serves the des block that is its transpose (des = creᵀ): it goes to the readers of either, once, and
    // its slot is registered with its adjoint. With cd_rows the holder of a cre block's row sector holds
    // it; with s_rows the holder of an S block's row sector.
    struct Unit {
        const BlockSparseOp* held; // the operator of X that holds the values on the owner
        int hx;                    // its block (on the owner)
        OperandId id;              // the view block the readers register
        bool adj;                  // the slot also serves the adjoint view
        std::size_t n;
        int owner;
        std::vector<int> rs; // the readers, ascending
    };
    std::vector<Unit> units;
    const auto add_unit = [&](const BlockSparseOp* held,
                              int hx,
                              const BlockSparseOp& view,
                              int x,
                              bool adj,
                              int owner,
                              std::vector<int> rs) {
        if (rs.empty())
            return;
        const std::size_t n = static_cast<std::size_t>(view.brows(x)) * static_cast<std::size_t>(view.bcols(x));
        units.push_back({held, hx, operand_id(view, x), adj, n, owner, std::move(rs)});
    };
    const bool xcr = !X.cre_rows.empty();
    for (std::size_t a = 0; a < X.cre.size(); ++a)
        for (int sp = 0; sp < 2; ++sp) {
            const BlockSparseOp& cv = Xv.cre[a][static_cast<std::size_t>(sp)];
            const BlockSparseOp* dv = a < Xv.des.size() ? &Xv.des[a][static_cast<std::size_t>(sp)] : nullptr;
            const BlockSparseOp& held =
                xcr ? X.cre_rows[a][static_cast<std::size_t>(sp)] : X.cre[a][static_cast<std::size_t>(sp)];
            const int key_owner = dist.owner(X.cre[a][static_cast<std::size_t>(sp)].id.get());
            std::map<std::array<int, 2>, int> des_at, held_at;
            if (dv)
                for (int x = 0; x < dv->nblocks(); ++x)
                    des_at[{dv->bra[static_cast<std::size_t>(x)], dv->ket[static_cast<std::size_t>(x)]}] = x;
            if (xcr)
                for (int x = 0; x < held.nblocks(); ++x)
                    held_at[{held.bra[static_cast<std::size_t>(x)], held.ket[static_cast<std::size_t>(x)]}] = x;
            for (int x = 0; x < cv.nblocks(); ++x) {
                const int b = cv.bra[static_cast<std::size_t>(x)], k = cv.ket[static_cast<std::size_t>(x)];
                std::vector<int> rs = readers_of(&cv, x);
                if (dv) {
                    const std::vector<int> rd = readers_of(dv, des_at.at({k, b}));
                    std::vector<int> u;
                    std::set_union(rs.begin(), rs.end(), rd.begin(), rd.end(), std::back_inserter(u));
                    rs = std::move(u);
                }
                const int owner = xcr ? X.s_rows[static_cast<std::size_t>(b)] : key_owner;
                const int hx = !xcr ? x : owner == me ? held_at.at({b, k}) : -1;
                add_unit(&held, hx, cv, x, true, owner, std::move(rs));
            }
        }
    for (const auto& kv : Xv.S.m) {
        const BlockSparseOp& view = kv.second;
        const BlockSparseOp& held = X.S.m.at(kv.first);
        const int key_owner = dist.s_key_owner(kv.first[0], kv.first[1]);
        std::map<std::array<int, 2>, int> held_at;
        if (xs)
            for (int x = 0; x < held.nblocks(); ++x)
                held_at[{held.bra[static_cast<std::size_t>(x)], held.ket[static_cast<std::size_t>(x)]}] = x;
        for (int x = 0; x < view.nblocks(); ++x) {
            const int b = view.bra[static_cast<std::size_t>(x)], k = view.ket[static_cast<std::size_t>(x)];
            const int owner = xs ? (*xs)[static_cast<std::size_t>(b)] : key_owner;
            const int hx = !xs ? x : owner == me ? held_at.at({b, k}) : -1;
            add_unit(&held, hx, view, x, false, owner, readers_of(&view, x));
        }
    }
    for (int x = 0; x < Xv.H.nblocks(); ++x)
        add_unit(&X.H, x, Xv.H, x, false, -1, readers_of(&Xv.H, x));
    for (int fam = 0; fam < 2; ++fam)
        for (const auto& kv : (fam ? Xv.B : Xv.A).m) {
            const int owner = dist.pair_key_owner(kv.first);
            const BlockSparseOp* held = owner == me ? &(fam ? X.B : X.A).m.at(kv.first) : nullptr;
            for (int x = 0; x < kv.second.nblocks(); ++x)
                add_unit(held, x, kv.second, x, false, owner, readers_of(&kv.second, x));
        }

    // The sources on the device: the owners pack the blocks for each reader into a send buffer (host blocks
    // through the upload lane, blocks resident in the source stash by one batched copy), the blocks this
    // rank holds and reads go straight into the receive context, and one all-to-all brings the rest. The
    // receive context holds this rank's own reads first, then those of every peer in rank order.
    GpuBondCtx rctx;
    double src_in = 0.0;
    {
        CProfScope _s("grow/panel-src");
        std::vector<std::size_t> s_off(up, 0), s_n(up, 0), r_off(up, 0), r_n(up, 0);
        std::size_t self_n = 0;
        for (const Unit& u : units) {
            const bool here = std::binary_search(u.rs.begin(), u.rs.end(), me);
            if (u.owner < 0 || u.owner == me) {
                if (here)
                    self_n += u.n;
                if (u.owner == me)
                    for (const int q : u.rs)
                        if (q != me)
                            s_n[static_cast<std::size_t>(q)] += u.n;
            }
            else if (here)
                r_n[static_cast<std::size_t>(u.owner)] += u.n;
        }
        std::size_t s_tot = 0, r_tot = self_n;
        for (std::size_t q = 0; q < up; ++q) {
            s_off[q] = s_tot;
            s_tot += s_n[q];
            r_off[q] = r_tot;
            r_tot += r_n[q];
        }
        rctx.alloc_resident(std::max<std::size_t>(r_tot, 1));
        GpuBondCtx sctx;
        sctx.set_mem_tag(MemTag::Staging);
        sctx.alloc_resident(std::max<std::size_t>(s_tot, 1));
        double* const d_recv = rctx.resident_base();
        double* const d_send = sctx.resident_base();
        // where the source stash lies: its blocks go by one batched copy per destination buffer
        const double* const stash = src_ctx ? src_ctx->resident_base() : nullptr;
        const std::size_t stash_n = src_ctx ? src_ctx->resident_bytes() / sizeof(double) : 0;
        std::vector<HostPiece> host;
        std::vector<std::array<long, 3>> from_stash_send, from_stash_self;
        std::vector<std::unique_ptr<double[]>> transposed; // device blocks held transposed, put right on the host
        const OperandResolver res(src_ctx);
        // the values of a unit on its owner, from the device where a resident set holds them, else from the
        // host, to their place
        const auto place = [&](const Unit& u, double* base, std::size_t at) {
            const BlockSparseOp& op = *u.held;
            const int x = u.hx;
            const std::vector<double>& d = op.blk[static_cast<std::size_t>(x)].data();
            const bool on_host = !op.shell() && d.size() == u.n;
            const OperandLoc loc = res.locate(operand_handle(op, x));
            if (on_host && (!loc.dev || loc.transposed)) {
                host.push_back({d.data(), base + at, u.n});
                return;
            }
            if (!loc.dev)
                throw std::runtime_error("grow by panels: a stored block of this rank holds no values");
            if (loc.transposed) {
                const int r = op.brows(x), c = op.bcols(x);
                std::vector<double> t(u.n);
                gpu_region_download(t.data(), loc.dev, u.n);
                transposed.emplace_back(new double[u.n]);
                double* v = transposed.back().get();
                for (int i = 0; i < r; ++i)
                    for (int j = 0; j < c; ++j)
                        v[static_cast<std::size_t>(i) * c + j] = t[static_cast<std::size_t>(j) * r + i];
                host.push_back({v, base + at, u.n});
                return;
            }
            if (stash && loc.dev >= stash && loc.dev + u.n <= stash + stash_n) {
                (base == d_recv ? from_stash_self : from_stash_send)
                    .push_back({static_cast<long>(at), static_cast<long>(loc.dev - stash), static_cast<long>(u.n)});
                return;
            }
            gpu_region_copy(base, loc.dev, {{static_cast<long>(at), 0, static_cast<long>(u.n)}});
        };
        std::vector<std::size_t> s_at = s_off, r_at = r_off;
        std::size_t self_at = 0;
        for (const Unit& u : units) {
            const bool here = std::binary_search(u.rs.begin(), u.rs.end(), me);
            if (u.owner < 0 || u.owner == me) {
                if (here) {
                    rctx.register_resident(u.id, self_at, u.adj);
                    if (u.n)
                        place(u, d_recv, self_at);
                    self_at += u.n;
                }
                if (u.owner == me)
                    for (const int q : u.rs) {
                        if (q == me)
                            continue;
                        std::size_t& at = s_at[static_cast<std::size_t>(q)];
                        if (u.n)
                            place(u, d_send, at);
                        at += u.n;
                    }
            }
            else if (here) {
                std::size_t& at = r_at[static_cast<std::size_t>(u.owner)];
                rctx.register_resident(u.id, at, u.adj);
                at += u.n;
            }
        }
        upload_pieces(host);
        if (!from_stash_send.empty())
            gpu_region_copy_batched(d_send, stash, from_stash_send);
        if (!from_stash_self.empty())
            gpu_region_copy_batched(d_recv, stash, from_stash_self);
        panel_exchange(d_send, s_off, s_n, d_recv, r_off, r_n, comm);
        for (std::size_t q = 0; q < up; ++q)
            src_in += static_cast<double>(r_n[q]) * sizeof(double);
    }
    law_add("grow/panel-src", "B", src_in);

    // The isometry: this rank's kept sectors (the bra side) and those its sources' columns reach (the
    // ket side).
    std::vector<char> want(static_cast<std::size_t>(nk), 0);
    for (int k = 0; k < nk; ++k)
        want[static_cast<std::size_t>(k)] = mine[static_cast<std::size_t>(k)];
    {
        std::vector<char> cols(static_cast<std::size_t>(nx), 0);
        for (const SContrib& c : recipe) {
            const bool tr = c.tr != c.hc_pair;
            const std::vector<std::vector<int>>& nv = need.at(c.src);
            for (int x = 0; x < c.src->nblocks(); ++x)
                if (std::binary_search(nv[static_cast<std::size_t>(x)].begin(),
                                       nv[static_cast<std::size_t>(x)].end(),
                                       me))
                    cols[static_cast<std::size_t>(tr ? c.src->bra[static_cast<std::size_t>(x)]
                                                     : c.src->ket[static_cast<std::size_t>(x)])] = 1;
        }
        for (int a = 0; a < 4; ++a) {
            const BlockSparseOp& sl = C.slice[static_cast<std::size_t>(a)];
            for (int x = 0; x < sl.nblocks(); ++x)
                if (cols[static_cast<std::size_t>(sl.bra[static_cast<std::size_t>(x)])])
                    want[static_cast<std::size_t>(sl.ket[static_cast<std::size_t>(x)])] = 1;
        }
    }
    const BlockC Cv = C.part() ? iso_view(C, &want, comm) : BlockC();

    // The projected A/B rows go to their pair owners on the device: the executor accumulates them into one
    // send buffer, by owner in rank order (this rank's own share too), and after it one all-to-all lands
    // them in the owners' stash, every sender's blocks in its plan order, the senders in rank order. The
    // blocks' layouts go ahead by the host.
    GpuBondCtx octx;
    octx.set_mem_tag(MemTag::Staging);
    std::vector<std::size_t> o_soff(up, 0), o_sn(up, 0), o_roff(up, 0), o_rn(up, 0);
    struct OwnedBlock {
        std::array<int, 5> key;
        int bra, ket, rows, cols;
        std::size_t off;
    };
    std::vector<OwnedBlock> owned;
    std::size_t ab_total = 0;
    const AbRoute route = [&](const std::vector<std::array<int, 9>>& blocks, std::vector<std::size_t>& off) {
        CProfScope _o("grow/panel-out");
        std::vector<std::vector<std::size_t>> by(up);
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            const std::array<int, 9>& b = blocks[i];
            by[static_cast<std::size_t>(dist.pair_owner(rules.pair_site(b[1], b[3]), rules.pair_site(b[2], b[4])))]
                .push_back(i);
        }
        off.assign(blocks.size(), 0);
        std::vector<std::vector<double>> meta(up);
        std::size_t at = 0;
        for (std::size_t q = 0; q < up; ++q) {
            o_soff[q] = at;
            for (const std::size_t i : by[q]) {
                off[i] = at;
                at += static_cast<std::size_t>(blocks[i][7]) * static_cast<std::size_t>(blocks[i][8]);
                for (const int v : blocks[i])
                    meta[q].push_back(static_cast<double>(v));
            }
            o_sn[q] = at - o_soff[q];
        }
        const std::vector<std::vector<double>> got = exchange_doubles(meta, comm);
        for (std::size_t q = 0; q < up; ++q) {
            o_roff[q] = ab_total;
            const std::vector<double>& v = got[q];
            for (std::size_t j = 0; j + 9 <= v.size(); j += 9) {
                OwnedBlock ob;
                for (int e = 0; e < 5; ++e)
                    ob.key[static_cast<std::size_t>(e)] = static_cast<int>(v[j + static_cast<std::size_t>(e)]);
                ob.bra = static_cast<int>(v[j + 5]);
                ob.ket = static_cast<int>(v[j + 6]);
                ob.rows = static_cast<int>(v[j + 7]);
                ob.cols = static_cast<int>(v[j + 8]);
                ob.off = ab_total;
                ab_total += static_cast<std::size_t>(ob.rows) * static_cast<std::size_t>(ob.cols);
                owned.push_back(ob);
            }
            o_rn[q] = ab_total - o_roff[q];
        }
        octx.alloc_resident(std::max<std::size_t>(at, 1));
        return octx.resident_base();
    };
    std::map<std::array<int, 5>, BlockSparseOp> R;
    {
        CProfScope _r("grow/release_mv");
        gpu_bs_release_matvec_buffers();
    }
    R = form_and_project_facs_gpu(run,
                                  recipe,
                                  dots,
                                  bx.secs,
                                  C.part() ? Cv : C,
                                  nullptr,
                                  nullptr,
                                  &rctx,
                                  0,
                                  nullptr,
                                  nullptr,
                                  &mine,
                                  &route);
    recipe.clear();
    rctx.release_buffer();

    double out_sent = 0.0;
    std::map<std::array<int, 5>, BlockSparseOp> out;
    {
        CProfScope _o("grow/panel-out");
        // The blocks land by sender and move into the stash key after key, each key's blocks in (bra, ket)
        // order: an operator's device blocks lie end to end in its block order.
        std::vector<std::size_t> ord(owned.size());
        for (std::size_t i = 0; i < ord.size(); ++i)
            ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](std::size_t a, std::size_t b) {
            return std::tie(owned[a].key, owned[a].bra, owned[a].ket)
                   < std::tie(owned[b].key, owned[b].bra, owned[b].ket);
        });
        std::vector<std::array<long, 3>> segs;
        segs.reserve(ord.size());
        {
            std::size_t at = 0;
            for (const std::size_t i : ord) {
                const std::size_t n = static_cast<std::size_t>(owned[i].rows) * static_cast<std::size_t>(owned[i].cols);
                segs.push_back({static_cast<long>(at), static_cast<long>(owned[i].off), static_cast<long>(n)});
                owned[i].off = at;
                at += n;
            }
        }
        {
            GpuBondCtx land;
            land.set_mem_tag(MemTag::Staging);
            land.alloc_resident(std::max<std::size_t>(ab_total, 1));
            panel_exchange(octx.resident_base(), o_soff, o_sn, land.resident_base(), o_roff, o_rn, comm);
            octx.release_buffer();
            ab_ctx.alloc_resident(std::max<std::size_t>(ab_total, 1));
            if (!segs.empty())
                gpu_region_copy_batched(ab_ctx.resident_base(), land.resident_base(), segs);
        }
        for (std::size_t q = 0; q < up; ++q)
            if (static_cast<int>(q) != me)
                out_sent += static_cast<double>(o_sn[q]) * sizeof(double);
        // The owned A/B on the host too, in the stash's order.
        std::unique_ptr<double[]> flat(new double[std::max<std::size_t>(ab_total, 1)]);
        gpu_lane_download(flat.get(), ab_ctx.resident_base(), ab_total);
        std::map<std::array<int, 5>, std::vector<std::size_t>> by_key;
        for (const std::size_t i : ord)
            by_key[owned[i].key].push_back(i);
        std::vector<std::pair<std::array<int, 5>, BlockSparseOp>> ops(by_key.size());
        std::vector<const std::pair<const std::array<int, 5>, std::vector<std::size_t>>*> kv;
        for (const auto& e : by_key)
            kv.push_back(&e);
        const long nkey = static_cast<long>(kv.size());
#pragma omp parallel for schedule(dynamic, 8)
        for (long i = 0; i < nkey; ++i) {
            const std::vector<std::size_t>& ix = kv[static_cast<std::size_t>(i)]->second;
            BlockSparseOp& op = ops[static_cast<std::size_t>(i)].second;
            ops[static_cast<std::size_t>(i)].first = kv[static_cast<std::size_t>(i)]->first;
            for (const std::size_t j : ix) {
                const OwnedBlock& ob = owned[j];
                const double* v = flat.get() + ob.off;
                op.bra.push_back(ob.bra);
                op.ket.push_back(ob.ket);
                op.blk.emplace_back(ob.rows,
                                    ob.cols,
                                    std::vector<double>(v, v + static_cast<std::size_t>(ob.rows) * ob.cols));
            }
        }
        for (auto& [k, op] : ops)
            out[k] = std::move(op);
        // the stash, while it fits its budget
        ab_layout.clear();
        if (ab_total <= stash_cap) {
            for (const OwnedBlock& ob : owned)
                ab_layout[{ob.key[0], ob.key[1], ob.key[2], ob.key[3], ob.key[4], ob.bra, ob.ket}] = ob.off;
        }
        else {
            ab_ctx.release_buffer();
        }
    }

    // The other projected rows to the owners of their outputs: cre and S to their S-key owners (with s_rows
    // S stays here, with cd_rows also cre), H to every rank. Per key: family, key, blocks; per block bra,
    // ket, rows, cols, values.
    const bool keep_s = grow_keeps_s_rows(run);
    const bool keep_cre = keep_s && run.cfg.cd_rows != 0;
    std::map<std::array<int, 5>, BlockSparseOp> whole, cre_here;
    if (keep_s)
        for (auto it = R.begin(); it != R.end();)
            if (it->first[0] == recipe_code(Fam::S)) {
                whole[it->first] = std::move(it->second);
                it = R.erase(it);
            }
            else if (keep_cre && it->first[0] == recipe_code(Fam::Cre)) {
                cre_here[it->first] = std::move(it->second);
                it = R.erase(it);
            }
            else {
                ++it;
            }
    {
        CProfScope _o("grow/panel-out");
        std::vector<std::vector<double>> send(up);
        auto put = [&](std::vector<double>& v, const std::array<int, 5>& k, const BlockSparseOp& op) {
            v.insert(v.end(),
                     {static_cast<double>(k[0]),
                      static_cast<double>(k[1]),
                      static_cast<double>(k[2]),
                      static_cast<double>(k[3]),
                      static_cast<double>(k[4]),
                      static_cast<double>(op.nblocks())});
            for (int x = 0; x < op.nblocks(); ++x) {
                const DenseMatrix& m = op.blk[static_cast<std::size_t>(x)];
                v.insert(v.end(),
                         {static_cast<double>(op.bra[static_cast<std::size_t>(x)]),
                          static_cast<double>(op.ket[static_cast<std::size_t>(x)]),
                          static_cast<double>(m.rows()),
                          static_cast<double>(m.cols())});
                v.insert(v.end(), m.data().begin(), m.data().end());
            }
        };
        for (const auto& [k, op] : R) {
            if (op.nblocks() == 0)
                continue;
            std::vector<int> to;
            if (k[0] == recipe_code(Fam::H))
                for (int q = 0; q < np; ++q)
                    to.push_back(q);
            else
                to.push_back(dist.s_key_owner(k[1], k[2]));
            for (const int q : to) {
                const std::size_t before = send[static_cast<std::size_t>(q)].size();
                put(send[static_cast<std::size_t>(q)], k, op);
                if (q != me)
                    out_sent += static_cast<double>(send[static_cast<std::size_t>(q)].size() - before) * sizeof(double);
            }
        }
        R.clear();
        const std::vector<std::vector<double>> got = exchange_doubles(send, comm);
        for (const std::vector<double>& v : got)
            for (std::size_t at = 0; at < v.size();) {
                const std::array<int, 5> k{static_cast<int>(v[at]),
                                           static_cast<int>(v[at + 1]),
                                           static_cast<int>(v[at + 2]),
                                           static_cast<int>(v[at + 3]),
                                           static_cast<int>(v[at + 4])};
                const int nb = static_cast<int>(v[at + 5]);
                at += 6;
                BlockSparseOp& op = whole[k];
                for (int x = 0; x < nb; ++x) {
                    const int br = static_cast<int>(v[at]), kt = static_cast<int>(v[at + 1]);
                    const int r = static_cast<int>(v[at + 2]), c = static_cast<int>(v[at + 3]);
                    at += 4;
                    const std::size_t n = static_cast<std::size_t>(r) * static_cast<std::size_t>(c);
                    op.bra.push_back(br);
                    op.ket.push_back(kt);
                    op.blk.emplace_back(r,
                                        c,
                                        std::vector<double>(v.begin() + static_cast<std::ptrdiff_t>(at),
                                                            v.begin() + static_cast<std::ptrdiff_t>(at + n)));
                    at += n;
                }
            }
        // a block comes from one panel: the blocks in (bra, ket) order
        for (auto& [k, op] : whole) {
            std::vector<int> ord(static_cast<std::size_t>(op.nblocks()));
            for (int x = 0; x < op.nblocks(); ++x)
                ord[static_cast<std::size_t>(x)] = x;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                return std::make_pair(op.bra[static_cast<std::size_t>(a)], op.ket[static_cast<std::size_t>(a)])
                       < std::make_pair(op.bra[static_cast<std::size_t>(b)], op.ket[static_cast<std::size_t>(b)]);
            });
            BlockSparseOp s2;
            for (const int x : ord) {
                s2.bra.push_back(op.bra[static_cast<std::size_t>(x)]);
                s2.ket.push_back(op.ket[static_cast<std::size_t>(x)]);
                s2.blk.push_back(std::move(op.blk[static_cast<std::size_t>(x)]));
            }
            op = std::move(s2);
        }
    }
    law_add("grow/panel-out", "B", out_sent);

    // a block in (bra, ket) order
    const auto by_sectors = [](BlockSparseOp& op) {
        std::vector<int> ord(static_cast<std::size_t>(op.nblocks()));
        for (int x = 0; x < op.nblocks(); ++x)
            ord[static_cast<std::size_t>(x)] = x;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            return std::make_pair(op.bra[static_cast<std::size_t>(a)], op.ket[static_cast<std::size_t>(a)])
                   < std::make_pair(op.bra[static_cast<std::size_t>(b)], op.ket[static_cast<std::size_t>(b)]);
        });
        BlockSparseOp s2;
        for (const int x : ord) {
            s2.bra.push_back(op.bra[static_cast<std::size_t>(x)]);
            s2.ket.push_back(op.ket[static_cast<std::size_t>(x)]);
            s2.blk.push_back(std::move(op.blk[static_cast<std::size_t>(x)]));
        }
        op = std::move(s2);
    };
    // cre: the owners' layouts to every rank, the other ranks' cre as stubs of them; with cd_rows every
    // rank's rows' layouts to every rank, and on every rank the cre as a stub of their union.
    if (keep_cre) {
        CProfScope _c("grow/panel-layouts");
        std::vector<double> lay;
        for (auto& [k, op] : cre_here) {
            by_sectors(op);
            if (op.nblocks() == 0)
                continue;
            lay.insert(lay.end(),
                       {static_cast<double>(k[1]), static_cast<double>(k[2]), static_cast<double>(op.nblocks())});
            for (int x = 0; x < op.nblocks(); ++x)
                lay.insert(lay.end(),
                           {static_cast<double>(op.bra[static_cast<std::size_t>(x)]),
                            static_cast<double>(op.ket[static_cast<std::size_t>(x)]),
                            static_cast<double>(op.blk[static_cast<std::size_t>(x)].rows()),
                            static_cast<double>(op.blk[static_cast<std::size_t>(x)].cols())});
        }
        const std::vector<std::vector<double>> got = exchange_doubles(std::vector<std::vector<double>>(up, lay), comm);
        std::map<std::array<int, 2>, std::vector<std::array<int, 4>>> uni;
        for (const std::vector<double>& v : got)
            for (std::size_t at = 0; at < v.size();) {
                const int orb = static_cast<int>(v[at]), sp = static_cast<int>(v[at + 1]);
                const int nb = static_cast<int>(v[at + 2]);
                at += 3;
                std::vector<std::array<int, 4>>& bl = uni[{orb, sp}];
                for (int x = 0; x < nb; ++x, at += 4)
                    bl.push_back({static_cast<int>(v[at]),
                                  static_cast<int>(v[at + 1]),
                                  static_cast<int>(v[at + 2]),
                                  static_cast<int>(v[at + 3])});
            }
        for (auto& [key, bl] : uni) {
            std::sort(bl.begin(), bl.end()); // (bra, ket) order: a sector pair comes from one panel
            out[{recipe_code(Fam::Cre), key[0], key[1], 0, 0}] = stub_of_blocks(bl);
        }
        for (auto& [k, op] : cre_here)
            shd.cre_rows[{k[1], k[2]}] = std::move(op);
    }
    else {
        CProfScope _c("grow/panel-layouts");
        std::vector<double> lay;
        for (const auto& [k, op] : whole)
            if (k[0] == recipe_code(Fam::Cre)) {
                lay.insert(lay.end(),
                           {static_cast<double>(k[1]), static_cast<double>(k[2]), static_cast<double>(op.nblocks())});
                for (int x = 0; x < op.nblocks(); ++x)
                    lay.insert(lay.end(),
                               {static_cast<double>(op.bra[static_cast<std::size_t>(x)]),
                                static_cast<double>(op.ket[static_cast<std::size_t>(x)]),
                                static_cast<double>(op.blk[static_cast<std::size_t>(x)].rows()),
                                static_cast<double>(op.blk[static_cast<std::size_t>(x)].cols())});
            }
        const std::vector<std::vector<double>> got = exchange_doubles(std::vector<std::vector<double>>(up, lay), comm);
        for (int q = 0; q < np; ++q) {
            if (q == me)
                continue;
            const std::vector<double>& v = got[static_cast<std::size_t>(q)];
            for (std::size_t at = 0; at < v.size();) {
                const int orb = static_cast<int>(v[at]), sp = static_cast<int>(v[at + 1]);
                const int nb = static_cast<int>(v[at + 2]);
                at += 3;
                std::vector<std::array<int, 4>> bl;
                for (int x = 0; x < nb; ++x, at += 4)
                    bl.push_back({static_cast<int>(v[at]),
                                  static_cast<int>(v[at + 1]),
                                  static_cast<int>(v[at + 2]),
                                  static_cast<int>(v[at + 3])});
                out[{recipe_code(Fam::Cre), orb, sp, 0, 0}] = stub_of_blocks(bl);
            }
        }
    }
    // S on the Δq-allowed layout (the owners' with zeros where no block came, the others as stubs of
    // it), H on the diagonal one on every rank.
    const std::vector<SecRange>& os = shd.out_secs;
    std::vector<std::vector<std::array<int, 4>>> s_lay(static_cast<std::size_t>(n1));
    for (int sp = 0; sp < n1; ++sp)
        s_lay[static_cast<std::size_t>(sp)] = s_key_blocks(rules, os, sp);
    for (const int i : externals)
        for (int sp = 0; sp < n1; ++sp) {
            if (keep_s) { // the rows of this rank's kept sectors
                std::vector<std::array<int, 4>> lay;
                for (const std::array<int, 4>& b : s_lay[static_cast<std::size_t>(sp)])
                    if (mine[static_cast<std::size_t>(b[0])])
                        lay.push_back(b);
                BlockSparseOp& op = whole[{recipe_code(Fam::S), i, sp, 0, 0}];
                to_layout(op, lay);
                shd.S[{i, sp}] = std::move(op);
                continue;
            }
            if (dist.s_key_owner(i, sp) != me) {
                shd.S[{i, sp}] = stub_of_blocks(s_lay[static_cast<std::size_t>(sp)]);
                continue;
            }
            BlockSparseOp& op = whole[{recipe_code(Fam::S), i, sp, 0, 0}];
            to_layout(op, s_lay[static_cast<std::size_t>(sp)]);
            shd.S[{i, sp}] = std::move(op);
        }
    std::vector<std::array<int, 4>> h_lay;
    for (std::size_t q = 0; q < os.size(); ++q)
        h_lay.push_back({static_cast<int>(q), static_cast<int>(q), os[q].len, os[q].len});
    {
        BlockSparseOp& h = whole[{recipe_code(Fam::H), 0, 0, 0, 0}];
        to_layout(h, h_lay);
        shd.H = std::move(h);
    }
    shd.used = true;
    if (keep_s)
        shd.s_rows = panel_of;
    for (auto& [k, op] : whole)
        if (k[0] == recipe_code(Fam::Cre))
            out[k] = std::move(op);
    return out;
}

} // namespace compop
