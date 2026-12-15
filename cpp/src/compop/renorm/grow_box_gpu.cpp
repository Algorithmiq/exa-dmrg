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

// The projection of the grow's factors by the box of the rank's group (Config::grow_box).

#include "compop/renorm/grow_box_gpu.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp" // exchange_doubles
#include "compop/algebra/resident_exec.hpp"
#include "compop/backend/memory.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/operand_id.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/lawcount.hpp"

namespace compop {

namespace {

// A factor of an owner as the ranks of its group see it; did indexes the owner's dot table.
struct BoxFac {
    int round, key, did, ob, ok, rows, cols, fam;
};

// An owner's factors and the dot matrices they use.
struct OwnerFacs {
    std::vector<BoxFac> facs;
    std::vector<DenseMatrix> dots;
};

// The blocks of each slice of C by their row (block) sector.
using CIndex = std::array<std::vector<std::vector<int>>, 4>;

CIndex index_by_bra(const BlockC& C) {
    CIndex ci;
    for (std::size_t s = 0; s < ci.size(); ++s) {
        ci[s].assign(C.blockSecs.size(), {});
        const BlockSparseOp& sl = C.slice[s];
        for (int j = 0; j < sl.nblocks(); ++j)
            ci[s][static_cast<std::size_t>(sl.bra[static_cast<std::size_t>(j)])].push_back(j);
    }
    return ci;
}

bool row_nonzero(const DenseMatrix& d, int a, int nds) {
    for (int b = 0; b < nds; ++b)
        if (d(a, b) != 0.0)
            return true;
    return false;
}
bool col_nonzero(const DenseMatrix& d, int b, int nds) {
    for (int a = 0; a < nds; ++a)
        if (d(a, b) != 0.0)
            return true;
    return false;
}

// The partial output blocks {key, y, y′, rows, window columns} the rank at panel px and window pb
// projects from an owner's factors of round `round`, in (key, y, y′) order: the owner lays out what it
// receives from that rank by the same list.
std::vector<std::array<int, 5>> box_partials(const OwnerFacs& of,
                                             int round,
                                             const CIndex& ci,
                                             const BlockC& C,
                                             const GrowBox& box,
                                             int px,
                                             int pb,
                                             int nds) {
    std::vector<std::array<int, 5>> s;
    for (const BoxFac& f : of.facs) {
        if (f.round != round || box.r1(f.ob, px) <= box.r0(f.ob, px))
            continue;
        const DenseMatrix& d = of.dots[static_cast<std::size_t>(f.did)];
        for (int sa = 0; sa < nds; ++sa)
            for (int sb = 0; sb < nds; ++sb) {
                if (d(sa, sb) == 0.0)
                    continue;
                const BlockSparseOp& Cb = C.slice[static_cast<std::size_t>(sb)];
                const BlockSparseOp& Ca = C.slice[static_cast<std::size_t>(sa)];
                for (const int j : ci[static_cast<std::size_t>(sb)][static_cast<std::size_t>(f.ok)]) {
                    const int yk = Cb.ket[static_cast<std::size_t>(j)];
                    const int w = box.c1(yk, pb) - box.c0(yk, pb);
                    if (w == 0)
                        continue;
                    for (const int ip : ci[static_cast<std::size_t>(sa)][static_cast<std::size_t>(f.ob)])
                        s.push_back({f.key,
                                     Ca.ket[static_cast<std::size_t>(ip)],
                                     yk,
                                     Ca.blk[static_cast<std::size_t>(ip)].cols(),
                                     w});
                }
            }
    }
    std::sort(s.begin(), s.end());
    s.erase(std::unique(s.begin(), s.end()), s.end());
    return s;
}

// The device all-to-all of the box: point to point on the device while every rank shares one host,
// else through the host over MPI.
void box_exchange(const double* d_send,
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

// One projection batch of the box: windows times C pieces into partial outputs.
struct BoxPlan {
    std::vector<OperandHandle> lop;
    std::vector<int> res_size;
    std::vector<ResidentGemm> g1, g2; // g2.color: the bare occurrence, the chunk's stage-1 colors added on merge
    std::vector<ResidentRed> reds;
    std::vector<int> out_size;
    std::vector<long> out_at; // per output: its place in the send buffer
    int fam = 0;
    int c1max = 1;
    std::size_t res_doubles = 0;
};

} // namespace

std::vector<BlockSparseOp> project_by_box(const RunContext& run,
                                          const GrowBox& box,
                                          const std::vector<std::vector<GrowFac>>& facs,
                                          const std::vector<int>& fam,
                                          const std::vector<DenseMatrix>& dots,
                                          const BlockC& C,
                                          const GpuBondCtx& src,
                                          std::size_t res_budget,
                                          GpuBondCtx& actx,
                                          double* fam_flops) {
    CProfScope _t("grow/box");
    const Comm& comm = run.comm;
    const int nds = run.sym.n_dot_states;
    const int me = comm.rank, g = box.shape.g, cx = box.shape.cx, cb = box.shape.cb;
    const std::size_t up = static_cast<std::size_t>(comm.size);
    const int nkey = static_cast<int>(facs.size());
    const char side = C.sysSide ? 'L' : 'R';
    const CIndex ci = index_by_bra(C);
    const auto wrows = [&box](int ob, int px) { return box.r1(ob, px) - box.r0(ob, px); };
    const auto wcols = [&box](int y, int pb) { return box.c1(y, pb) - box.c0(y, pb); };

    // This rank's factors, its keys in rounds within the slab budget (the same count of rounds on
    // every rank), and its output blocks: every (y, y′) a factor reaches, as the projection forms them.
    std::vector<std::vector<std::array<int, 4>>> outs(static_cast<std::size_t>(nkey)); // y, y′, rows, cols
    std::vector<std::map<std::array<int, 2>, long>> asm_at(static_cast<std::size_t>(nkey));
    long asm_len = 0;
    OwnerFacs mine;
    std::vector<const GrowFac*> mine_src;
    std::vector<int> key_round(static_cast<std::size_t>(nkey), -1);
    int rounds = 0;
    {
        CProfScope _p("grow/box-plan");
        double budget = static_cast<double>(std::max(run.mem.comps_slab_budget(), 1L));
        compop_allreduce_min(budget, comm);
        std::unordered_map<int, int> cdid;
        double fill = 0.0;
        for (int k = 0; k < nkey; ++k) {
            double vol = 0.0;
            for (const GrowFac& f : facs[static_cast<std::size_t>(k)])
                vol += static_cast<double>(f.rows) * f.cols;
            if (vol == 0.0)
                continue;
            if (rounds == 0 || (fill > 0.0 && fill + vol > budget)) {
                ++rounds;
                fill = 0.0;
            }
            fill += vol;
            key_round[static_cast<std::size_t>(k)] = rounds - 1;
            std::vector<std::array<int, 2>> blocks;
            for (const GrowFac& f : facs[static_cast<std::size_t>(k)]) {
                if (f.rows == 0 || f.cols == 0)
                    continue;
                const auto [it, fresh] = cdid.emplace(f.did, static_cast<int>(mine.dots.size()));
                if (fresh)
                    mine.dots.push_back(dots[static_cast<std::size_t>(f.did)]);
                mine.facs.push_back(
                    {rounds - 1, k, it->second, f.ob, f.ok, f.rows, f.cols, fam[static_cast<std::size_t>(k)]});
                mine_src.push_back(&f);
                const DenseMatrix& d = dots[static_cast<std::size_t>(f.did)];
                for (int sa = 0; sa < nds; ++sa)
                    for (int sb = 0; sb < nds; ++sb)
                        if (d(sa, sb) != 0.0)
                            for (const int j : ci[static_cast<std::size_t>(sb)][static_cast<std::size_t>(f.ok)])
                                for (const int ip : ci[static_cast<std::size_t>(sa)][static_cast<std::size_t>(f.ob)])
                                    blocks.push_back(
                                        {C.slice[static_cast<std::size_t>(sa)].ket[static_cast<std::size_t>(ip)],
                                         C.slice[static_cast<std::size_t>(sb)].ket[static_cast<std::size_t>(j)]});
            }
            std::sort(blocks.begin(), blocks.end());
            blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
            for (const std::array<int, 2>& yy : blocks) {
                const int rows = C.keptSecs[static_cast<std::size_t>(yy[0])].len;
                const int cols = C.keptSecs[static_cast<std::size_t>(yy[1])].len;
                outs[static_cast<std::size_t>(k)].push_back({yy[0], yy[1], rows, cols});
                asm_at[static_cast<std::size_t>(k)][yy] = asm_len;
                asm_len += static_cast<long>(rows) * cols;
            }
        }
        compop_allreduce_max(rounds, comm);
    }

    // What the group's ranks own: their factors and dot tables, sent to every other rank of the group.
    std::vector<OwnerFacs> owners(static_cast<std::size_t>(g));
    {
        CProfScope _m("grow/box-plan");
        const std::size_t nd2 = static_cast<std::size_t>(nds) * static_cast<std::size_t>(nds);
        std::vector<double> meta;
        meta.push_back(static_cast<double>(mine.dots.size()));
        for (const DenseMatrix& d : mine.dots)
            meta.insert(meta.end(), d.data().begin(), d.data().end());
        meta.push_back(static_cast<double>(mine.facs.size()));
        for (const BoxFac& f : mine.facs)
            meta.insert(meta.end(),
                        {static_cast<double>(f.round),
                         static_cast<double>(f.key),
                         static_cast<double>(f.did),
                         static_cast<double>(f.ob),
                         static_cast<double>(f.ok),
                         static_cast<double>(f.rows),
                         static_cast<double>(f.cols),
                         static_cast<double>(f.fam)});
        std::vector<std::vector<double>> send(up);
        for (int m = 0; m < g; ++m)
            if (box.base + m != me)
                send[static_cast<std::size_t>(box.base + m)] = meta;
        const std::vector<std::vector<double>> got = exchange_doubles(send, comm);
        for (int m = 0; m < g; ++m) {
            OwnerFacs& o = owners[static_cast<std::size_t>(m)];
            if (box.base + m == me) {
                o = mine;
                continue;
            }
            const std::vector<double>& v = got[static_cast<std::size_t>(box.base + m)];
            std::size_t at = 0;
            const int ndot = static_cast<int>(v[at++]);
            for (int i = 0; i < ndot; ++i, at += nd2)
                o.dots.emplace_back(nds,
                                    nds,
                                    std::vector<double>(v.begin() + static_cast<std::ptrdiff_t>(at),
                                                        v.begin() + static_cast<std::ptrdiff_t>(at + nd2)));
            const int nf = static_cast<int>(v[at++]);
            for (int i = 0; i < nf; ++i, at += 8)
                o.facs.push_back({static_cast<int>(v[at]),
                                  static_cast<int>(v[at + 1]),
                                  static_cast<int>(v[at + 2]),
                                  static_cast<int>(v[at + 3]),
                                  static_cast<int>(v[at + 4]),
                                  static_cast<int>(v[at + 5]),
                                  static_cast<int>(v[at + 6]),
                                  static_cast<int>(v[at + 7])});
        }
    }

    // The pieces of C this rank reads, from the ranks that hold them: for the row sector of every
    // factor it receives the rows of its panel of the blocks there (bra), for the column sector its
    // column window of the blocks there (ket). A bra piece inside a whole-block ket piece (one column
    // window) is that piece's rows: each element goes up once.
    GpuBondCtx cctx;
    std::vector<double> piece_addr;                    // an address of its own for every piece operand
    std::map<std::array<int, 3>, OperandHandle> piece; // (bra 0 | ket 1, slice, block) → its operand
    {
        CProfScope _c("grow/box-c");
        std::array<std::vector<char>, 8> flag; // (bra 0 | ket 1) · 4 + slice → per block
        for (int k = 0; k < 2; ++k)
            for (int s = 0; s < nds; ++s)
                flag[static_cast<std::size_t>(4 * k + s)].assign(
                    static_cast<std::size_t>(C.slice[static_cast<std::size_t>(s)].nblocks()),
                    0);
        for (const OwnerFacs& o : owners)
            for (const BoxFac& f : o.facs) {
                if (wrows(f.ob, box.x) == 0)
                    continue;
                const DenseMatrix& d = o.dots[static_cast<std::size_t>(f.did)];
                for (int s = 0; s < nds; ++s) {
                    if (row_nonzero(d, s, nds))
                        for (const int ip : ci[static_cast<std::size_t>(s)][static_cast<std::size_t>(f.ob)])
                            flag[static_cast<std::size_t>(s)][static_cast<std::size_t>(ip)] = 1;
                    if (col_nonzero(d, s, nds))
                        for (const int j : ci[static_cast<std::size_t>(s)][static_cast<std::size_t>(f.ok)])
                            if (wcols(C.slice[static_cast<std::size_t>(s)].ket[static_cast<std::size_t>(j)], box.b) > 0)
                                flag[static_cast<std::size_t>(4 + s)][static_cast<std::size_t>(j)] = 1;
                }
            }
        std::set<std::array<int, 3>> want;
        for (int k = 0; k < 2; ++k)
            for (int s = 0; s < nds; ++s)
                for (std::size_t j = 0; j < flag[static_cast<std::size_t>(4 * k + s)].size(); ++j)
                    if (flag[static_cast<std::size_t>(4 * k + s)][j])
                        want.insert({k, s, static_cast<int>(j)});
        // a ket piece is the whole block when its window is all of the kept sector's columns
        const auto whole = [&](int s, int j) {
            const int ket = C.slice[static_cast<std::size_t>(s)].ket[static_cast<std::size_t>(j)];
            return wcols(ket, box.b) == C.keptSecs[static_cast<std::size_t>(ket)].len;
        };
        std::vector<IsoPiece> pieces;
        std::vector<std::array<int, 3>> sent; // the pieces asked for, in that order
        for (const std::array<int, 3>& w : want) {
            const BlockSparseOp& sl = C.slice[static_cast<std::size_t>(w[1])];
            const int bra = sl.bra[static_cast<std::size_t>(w[2])], ket = sl.ket[static_cast<std::size_t>(w[2])];
            if (w[0] == 0) {
                if (want.count({1, w[1], w[2]}) && whole(w[1], w[2]))
                    continue;
                pieces.push_back({w[1],
                                  w[2],
                                  box.r0(bra, box.x),
                                  box.r1(bra, box.x),
                                  0,
                                  C.keptSecs[static_cast<std::size_t>(ket)].len});
            }
            else
                pieces.push_back({w[1],
                                  w[2],
                                  0,
                                  C.blockSecs[static_cast<std::size_t>(bra)].len,
                                  box.c0(ket, box.b),
                                  box.c1(ket, box.b)});
            sent.push_back(w);
        }
        const std::vector<std::vector<double>> val = iso_pieces(C, pieces, comm);
        std::map<std::array<int, 3>, std::size_t> at;
        std::size_t total = 0;
        for (std::size_t i = 0; i < sent.size(); ++i) {
            at[sent[i]] = total;
            total += val[i].size();
        }
        std::vector<double> stage;
        stage.reserve(total);
        for (const std::vector<double>& v : val)
            stage.insert(stage.end(), v.begin(), v.end());
        cctx.alloc_resident(std::max<std::size_t>(total, 1));
        if (total)
            gpu_region_h2d(cctx.stash_buffer(), 0, stage.data(), total);
        const BlockId pid = local_block_id(side, -3);
        piece_addr.assign(std::max<std::size_t>(want.size(), 1), 0.0);
        std::size_t i = 0;
        for (const std::array<int, 3>& w : want) {
            const BlockSparseOp& sl = C.slice[static_cast<std::size_t>(w[1])];
            const DenseMatrix& m = sl.blk[static_cast<std::size_t>(w[2])];
            const int bra = sl.bra[static_cast<std::size_t>(w[2])], ket = sl.ket[static_cast<std::size_t>(w[2])];
            OperandHandle h;
            h.host = &piece_addr[i++];
            h.stub = true;
            h.id = make_operand_id(make_op_id(pid, Fam::Iso, kViewExt, w[0], w[1]), bra, ket);
            std::size_t off = 0;
            if (w[0] == 0) {
                h.size = static_cast<long>(box.r1(bra, box.x) - box.r0(bra, box.x)) * m.cols();
                const auto it = at.find(w);
                off = it != at.end()
                          ? it->second
                          : at.at({1, w[1], w[2]})
                                + static_cast<std::size_t>(box.r0(bra, box.x)) * static_cast<std::size_t>(m.cols());
            }
            else {
                h.size = static_cast<long>(m.rows()) * wcols(ket, box.b);
                off = at.at(w);
            }
            cctx.register_resident(h.id, off);
            piece[w] = h;
        }
        law_add("grow/iso-upload", "B", static_cast<double>(total) * sizeof(double));
    }

    // The assembled outputs of this rank's keys, whole blocks, filled round by round.
    actx.set_mem_tag(MemTag::Staging);
    actx.alloc_resident(static_cast<std::size_t>(std::max(asm_len, 1L)));
    double* const d_asm = actx.stash_buffer();

    for (int r = 0; r < rounds; ++r) {
        // 1. Form this rank's factors of the round and lay the rows of each panel out back to back,
        // panel after panel, the factors in order.
        std::vector<int> mi; // this round's factors (indices into mine.facs)
        for (int i = 0; i < static_cast<int>(mine.facs.size()); ++i)
            if (mine.facs[static_cast<std::size_t>(i)].round == r)
                mi.push_back(i);
        std::vector<std::vector<long>> win_at(mi.size(), std::vector<long>(static_cast<std::size_t>(cx), -1));
        std::vector<std::size_t> panel_off(static_cast<std::size_t>(cx), 0), panel_len(static_cast<std::size_t>(cx), 0);
        std::size_t flen = 0;
        for (int px = 0; px < cx; ++px) {
            panel_off[static_cast<std::size_t>(px)] = flen;
            for (std::size_t q = 0; q < mi.size(); ++q) {
                const BoxFac& f = mine.facs[static_cast<std::size_t>(mi[q])];
                const int wr = wrows(f.ob, px);
                if (wr == 0)
                    continue;
                win_at[q][static_cast<std::size_t>(px)] = static_cast<long>(flen);
                flen += static_cast<std::size_t>(wr) * static_cast<std::size_t>(f.cols);
            }
            panel_len[static_cast<std::size_t>(px)] = flen - panel_off[static_cast<std::size_t>(px)];
        }
        GpuBondCtx fsend;
        fsend.set_mem_tag(MemTag::Staging);
        fsend.alloc_resident(std::max<std::size_t>(flen, 1));
        double* const d_fs = fsend.stash_buffer();
        {
            CProfScope _f("grow/box-form");
            for (std::size_t lo = 0; lo < mi.size();) {
                std::vector<OperandHandle> ops;
                std::unordered_map<const double*, int> opi;
                std::vector<int> res_size, out_size;
                std::vector<ResidentRed> pre, reds;
                std::vector<std::array<long, 5>> keep;
                std::size_t used = 0, hi = lo;
                while (hi < mi.size() && (hi == lo || used < res_budget)) {
                    const BoxFac& f = mine.facs[static_cast<std::size_t>(mi[hi])];
                    const GrowFac& gf = *mine_src[static_cast<std::size_t>(mi[hi])];
                    const int res = static_cast<int>(res_size.size());
                    res_size.push_back(f.rows * f.cols);
                    used += static_cast<std::size_t>(f.rows) * static_cast<std::size_t>(f.cols);
                    for (const GrowFacSrc& c : gf.contribs) {
                        const auto [it, fresh] = opi.emplace(c.src.host, static_cast<int>(ops.size()));
                        if (fresh)
                            ops.push_back(c.src);
                        ResidentRed p;
                        p.res_src = it->second;
                        p.out_idx = res;
                        p.weight = c.w;
                        p.src_pool = 0;
                        p.transpose = c.tr;
                        p.rows = f.rows;
                        p.cols = f.cols;
                        pre.push_back(p);
                    }
                    for (int px = 0; px < cx; ++px) {
                        const long at = win_at[hi][static_cast<std::size_t>(px)];
                        if (at < 0)
                            continue;
                        const int wr = wrows(f.ob, px);
                        ResidentRed w;
                        w.res_src = res;
                        w.out_idx = static_cast<int>(out_size.size());
                        w.weight = 1.0;
                        w.src_pool = 1;
                        w.rows = wr;
                        w.cols = f.cols;
                        w.src_off = static_cast<long>(box.r0(f.ob, px)) * f.cols;
                        keep.push_back({w.out_idx, at, 1, 0, 0});
                        out_size.push_back(wr * f.cols);
                        reds.push_back(w);
                    }
                    ++hi;
                }
                std::vector<std::vector<double>> out;
                gpu_resident_batched_gemm(ops, res_size, {}, out, out_size, reds, &src, pre, d_fs, keep, true);
                lo = hi;
            }
        }

        // 2. Every panel's rows to the ranks of that panel; this rank receives the rows of its panel from
        // every rank of the group, in rank order. Each window becomes an operand of the receive context.
        std::vector<std::size_t> so(up, 0), sn(up, 0), ro(up, 0), rn(up, 0);
        for (int px = 0; px < cx; ++px)
            for (int pb = 0; pb < cb; ++pb) {
                const std::size_t q = static_cast<std::size_t>(box.rank_of(px, pb));
                so[q] = panel_off[static_cast<std::size_t>(px)];
                sn[q] = panel_len[static_cast<std::size_t>(px)];
            }
        std::vector<std::vector<int>> win_of(static_cast<std::size_t>(g)); // per owner and factor: its window
        std::vector<OperandHandle> win;
        std::vector<std::size_t> win_off;
        std::size_t rlen = 0;
        double from_others = 0.0;
        for (int m = 0; m < g; ++m) {
            const OwnerFacs& o = owners[static_cast<std::size_t>(m)];
            const std::size_t q = static_cast<std::size_t>(box.base + m);
            ro[q] = rlen;
            win_of[static_cast<std::size_t>(m)].assign(o.facs.size(), -1);
            for (std::size_t i = 0; i < o.facs.size(); ++i) {
                const BoxFac& f = o.facs[i];
                const int wr = wrows(f.ob, box.x);
                if (f.round != r || wr == 0)
                    continue;
                const int fi = static_cast<int>(i);
                OperandHandle h;
                h.size = static_cast<long>(wr) * f.cols;
                h.stub = true;
                h.id =
                    make_operand_id(make_op_id(local_block_id(side, -4), Fam::Iso, kViewExt, m, fi >> 15, fi & 0x7FFF),
                                    f.ob,
                                    f.ok);
                win_of[static_cast<std::size_t>(m)][i] = static_cast<int>(win.size());
                win.push_back(h);
                win_off.push_back(rlen);
                rlen += static_cast<std::size_t>(h.size);
            }
            rn[q] = rlen - ro[q];
            if (box.base + m != me)
                from_others += static_cast<double>(rn[q]) * sizeof(double);
        }
        std::vector<double> win_addr(std::max<std::size_t>(win.size(), 1), 0.0);
        GpuBondCtx rctx;
        rctx.alloc_resident(std::max<std::size_t>(rlen, 1));
        rctx.set_parent(&cctx);
        for (std::size_t i = 0; i < win.size(); ++i) {
            win[i].host = &win_addr[i];
            rctx.register_resident(win[i].id, win_off[i]);
        }
        {
            CProfScope _x("grow/box-in");
            box_exchange(d_fs, so, sn, rctx.stash_buffer(), ro, rn, comm);
        }
        law_add("grow/box-in", "B", from_others);
        fsend.release_buffer();

        // 3. Project the windows: P1 = F[panel rows, :]·C_b[:, window], M = C_a[panel rows, y]ᵀ·P1, and the
        // partial output (key, y, y′) of the window += dot(a, b)·M, laid out per owner by box_partials.
        std::vector<std::size_t> po(up, 0), pn(up, 0);
        std::unordered_map<std::array<int, 4>, long, ArrayHash> part_at; // (owner, key, y, y′) → place
        std::size_t plen = 0;
        for (int m = 0; m < g; ++m) {
            const std::size_t q = static_cast<std::size_t>(box.base + m);
            po[q] = plen;
            for (const std::array<int, 5>& p :
                 box_partials(owners[static_cast<std::size_t>(m)], r, ci, C, box, box.x, box.b, nds)) {
                part_at[{m, p[0], p[1], p[2]}] = static_cast<long>(plen);
                plen += static_cast<std::size_t>(p[3]) * static_cast<std::size_t>(p[4]);
            }
            pn[q] = plen - po[q];
        }
        GpuBondCtx psend;
        psend.set_mem_tag(MemTag::Staging);
        psend.alloc_resident(std::max<std::size_t>(plen, 1));
        double* const d_ps = psend.stash_buffer();
        {
            CProfScope _p("grow/box-proj");
            // the windows of one owner's key: the unit the batches are built for, in parallel
            std::vector<std::array<std::size_t, 3>> groups; // owner, first and end factor
            for (int m = 0; m < g; ++m) {
                const OwnerFacs& o = owners[static_cast<std::size_t>(m)];
                for (std::size_t lo = 0, hi = 0; lo < o.facs.size(); lo = hi) {
                    hi = lo;
                    bool any = false;
                    for (; hi < o.facs.size() && o.facs[hi].key == o.facs[lo].key; ++hi)
                        any = any || win_of[static_cast<std::size_t>(m)][hi] >= 0;
                    if (any)
                        groups.push_back({static_cast<std::size_t>(m), lo, hi});
                }
            }
            std::vector<std::vector<BoxPlan>> gplans(groups.size());
            const long ng = static_cast<long>(groups.size());
#pragma omp parallel for schedule(dynamic, 1)
            for (long gi = 0; gi < ng; ++gi) {
                const int m = static_cast<int>(groups[static_cast<std::size_t>(gi)][0]);
                const OwnerFacs& o = owners[static_cast<std::size_t>(m)];
                std::vector<std::size_t> mine_w;
                for (std::size_t i = groups[static_cast<std::size_t>(gi)][1];
                     i < groups[static_cast<std::size_t>(gi)][2];
                     ++i)
                    if (win_of[static_cast<std::size_t>(m)][i] >= 0)
                        mine_w.push_back(i);
                for (std::size_t a0 = 0; a0 < mine_w.size();) {
                    BoxPlan pl;
                    pl.fam = o.facs[mine_w[a0]].fam;
                    std::unordered_map<const double*, int> lopi;
                    const auto add_op = [&](const OperandHandle& h) {
                        const auto [it, fresh] = lopi.emplace(h.host, static_cast<int>(pl.lop.size()));
                        if (fresh)
                            pl.lop.push_back(h);
                        return it->second;
                    };
                    const auto add_res = [&](int rows, int cols) {
                        pl.res_size.push_back(rows * cols);
                        pl.res_doubles += static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
                        return static_cast<int>(pl.res_size.size()) - 1;
                    };
                    std::unordered_map<std::array<int, 4>, int, ArrayHash> p1map;        // (did, b, ob, y′) → P1
                    std::map<std::array<int, 2>, std::vector<std::array<int, 4>>> p1_of; // (did, b) → ob, y′, P1, wr
                    std::unordered_map<int, int> occ;
                    std::size_t a1 = a0;
                    while (a1 < mine_w.size() && (a1 == a0 || pl.res_doubles < res_budget)) {
                        const std::size_t i = mine_w[a1];
                        const BoxFac& f = o.facs[i];
                        const DenseMatrix& d = o.dots[static_cast<std::size_t>(f.did)];
                        const int wr = wrows(f.ob, box.x);
                        const int fop = add_op(win[static_cast<std::size_t>(win_of[static_cast<std::size_t>(m)][i])]);
                        for (int sb = 0; sb < nds; ++sb) {
                            if (!col_nonzero(d, sb, nds))
                                continue;
                            const BlockSparseOp& Cb = C.slice[static_cast<std::size_t>(sb)];
                            for (const int j : ci[static_cast<std::size_t>(sb)][static_cast<std::size_t>(f.ok)]) {
                                const int yk = Cb.ket[static_cast<std::size_t>(j)];
                                const int w = wcols(yk, box.b);
                                if (w == 0)
                                    continue;
                                const std::array<int, 4> key{f.did, sb, f.ob, yk};
                                auto pit = p1map.find(key);
                                if (pit == p1map.end()) {
                                    pit = p1map.emplace(key, add_res(wr, w)).first;
                                    p1_of[{f.did, sb}].push_back({f.ob, yk, pit->second, wr});
                                }
                                const int o1 = occ[pit->second]++;
                                ResidentGemm gm;
                                gm.m = wr;
                                gm.k = f.cols;
                                gm.n = w;
                                gm.a_pool = 0;
                                gm.a_idx = fop;
                                gm.b_pool = 0;
                                gm.b_idx = add_op(piece.at({1, sb, j}));
                                gm.c_idx = pit->second;
                                gm.beta = o1 == 0 ? 0.0 : 1.0;
                                gm.color = o1;
                                pl.g1.push_back(gm);
                            }
                        }
                        ++a1;
                    }
                    for (const auto& kv : occ)
                        pl.c1max = std::max(pl.c1max, kv.second);
                    // stage 2 and the partial outputs, per dot of the batch
                    const int key = o.facs[mine_w[a0]].key;
                    std::unordered_map<std::array<int, 5>, int, ArrayHash> mmap; // (did, a, b, y, y′) → M
                    std::unordered_map<int, int> mocc;
                    std::unordered_map<std::array<int, 2>, int, ArrayHash> outi; // (y, y′) → output
                    for (const auto& [db, list] : p1_of) {
                        const DenseMatrix& d = o.dots[static_cast<std::size_t>(db[0])];
                        const int sb = db[1];
                        for (int sa = 0; sa < nds; ++sa) {
                            const double wd = d(sa, sb);
                            if (wd == 0.0)
                                continue;
                            const BlockSparseOp& Ca = C.slice[static_cast<std::size_t>(sa)];
                            for (const std::array<int, 4>& p1 : list) {
                                const int ob = p1[0], yk = p1[1], p1res = p1[2], wr = p1[3];
                                const int w = wcols(yk, box.b);
                                for (const int ip : ci[static_cast<std::size_t>(sa)][static_cast<std::size_t>(ob)]) {
                                    const int y = Ca.ket[static_cast<std::size_t>(ip)];
                                    const int ky = Ca.blk[static_cast<std::size_t>(ip)].cols();
                                    const std::array<int, 5> mk{db[0], sa, sb, y, yk};
                                    auto mit = mmap.find(mk);
                                    if (mit == mmap.end()) {
                                        mit = mmap.emplace(mk, add_res(ky, w)).first;
                                        auto oit = outi.find({y, yk});
                                        if (oit == outi.end()) {
                                            oit = outi.emplace(std::array<int, 2>{y, yk},
                                                               static_cast<int>(pl.out_size.size()))
                                                      .first;
                                            pl.out_size.push_back(ky * w);
                                            pl.out_at.push_back(part_at.at({m, key, y, yk}));
                                        }
                                        ResidentRed rd;
                                        rd.res_src = mit->second;
                                        rd.out_idx = oit->second;
                                        rd.weight = wd;
                                        pl.reds.push_back(rd);
                                    }
                                    const int o2 = mocc[mit->second]++;
                                    ResidentGemm gm;
                                    gm.transA = true;
                                    gm.m = ky;
                                    gm.k = wr;
                                    gm.n = w;
                                    gm.a_pool = 0;
                                    gm.a_idx = add_op(piece.at({0, sa, ip}));
                                    gm.b_pool = 1;
                                    gm.b_idx = p1res;
                                    gm.c_idx = mit->second;
                                    gm.beta = o2 == 0 ? 0.0 : 1.0;
                                    gm.color = o2;
                                    pl.g2.push_back(gm);
                                }
                            }
                        }
                    }
                    gplans[static_cast<std::size_t>(gi)].push_back(std::move(pl));
                    a0 = a1;
                }
            }
            std::vector<BoxPlan> plans;
            for (std::vector<BoxPlan>& v : gplans)
                for (BoxPlan& pl : v)
                    plans.push_back(std::move(pl));
            // the batches in chunks within the budget, each one executor call into the send buffer
            for (std::size_t lo = 0; lo < plans.size();) {
                std::size_t hi = lo, rr = 0;
                while (hi < plans.size() && (hi == lo || rr < res_budget)) {
                    rr += plans[hi].res_doubles;
                    ++hi;
                }
                int c1 = 1;
                for (std::size_t p = lo; p < hi; ++p)
                    c1 = std::max(c1, plans[p].c1max);
                std::vector<OperandHandle> ops;
                std::unordered_map<const double*, int> opi;
                std::vector<int> res_size, out_size;
                std::vector<ResidentGemm> gemms;
                std::vector<ResidentRed> reds;
                std::vector<std::array<long, 5>> keep;
                for (std::size_t p = lo; p < hi; ++p) {
                    const BoxPlan& pl = plans[p];
                    if (fam_flops) {
                        for (const ResidentGemm& gm : pl.g1)
                            fam_flops[pl.fam] += 2.0 * gm.m * gm.n * gm.k;
                        for (const ResidentGemm& gm : pl.g2)
                            fam_flops[pl.fam] += 2.0 * gm.m * gm.n * gm.k;
                    }
                    const int rb = static_cast<int>(res_size.size()), ob = static_cast<int>(out_size.size());
                    std::vector<int> gop(pl.lop.size());
                    for (std::size_t i = 0; i < pl.lop.size(); ++i) {
                        const auto [it, fresh] = opi.emplace(pl.lop[i].host, static_cast<int>(ops.size()));
                        if (fresh)
                            ops.push_back(pl.lop[i]);
                        gop[i] = it->second;
                    }
                    res_size.insert(res_size.end(), pl.res_size.begin(), pl.res_size.end());
                    for (ResidentGemm gm : pl.g1) {
                        gm.a_idx = gop[static_cast<std::size_t>(gm.a_idx)];
                        gm.b_idx = gop[static_cast<std::size_t>(gm.b_idx)];
                        gm.c_idx += rb;
                        gemms.push_back(gm);
                    }
                    for (ResidentGemm gm : pl.g2) {
                        gm.a_idx = gop[static_cast<std::size_t>(gm.a_idx)];
                        gm.b_idx += rb;
                        gm.c_idx += rb;
                        gm.color += c1;
                        gemms.push_back(gm);
                    }
                    for (ResidentRed rd : pl.reds) {
                        rd.res_src += rb;
                        rd.out_idx += ob;
                        reds.push_back(rd);
                    }
                    for (std::size_t i = 0; i < pl.out_size.size(); ++i) {
                        keep.push_back({ob + static_cast<long>(i), pl.out_at[i], 1, 0, 0});
                        out_size.push_back(pl.out_size[i]);
                    }
                }
                std::vector<std::vector<double>> out;
                gpu_resident_batched_gemm(ops, res_size, gemms, out, out_size, reds, &rctx, {}, d_ps, keep, true);
                lo = hi;
            }
        }
        rctx.release_buffer();

        // 4. The partial outputs back to their owners: from the rank at (px, pb) of the group this rank
        // receives what box_partials lists for its own factors there.
        std::vector<std::vector<std::array<int, 5>>> from(static_cast<std::size_t>(g));
        std::vector<std::size_t> qo(up, 0), qn(up, 0);
        std::size_t qlen = 0;
        double back = 0.0;
        for (int m = 0; m < g; ++m) {
            const std::size_t q = static_cast<std::size_t>(box.base + m);
            from[static_cast<std::size_t>(m)] = box_partials(mine, r, ci, C, box, m / cb, m % cb, nds);
            qo[q] = qlen;
            for (const std::array<int, 5>& p : from[static_cast<std::size_t>(m)])
                qlen += static_cast<std::size_t>(p[3]) * static_cast<std::size_t>(p[4]);
            qn[q] = qlen - qo[q];
            if (box.base + m != me)
                back += static_cast<double>(qn[q]) * sizeof(double);
        }
        GpuBondCtx pr;
        pr.set_mem_tag(MemTag::Staging);
        pr.alloc_resident(std::max<std::size_t>(qlen, 1));
        {
            CProfScope _x("grow/box-reduce");
            box_exchange(d_ps, po, pn, pr.stash_buffer(), qo, qn, comm);
        }
        law_add("grow/box-reduce", "B", back);
        psend.release_buffer();

        // 5. Sum them: per output block and column window the partials of its panels in ascending
        // order, placed at the window's columns of the assembled block.
        {
            CProfScope _s("grow/box-sum");
            const BlockId sid = local_block_id(side, -5);
            std::vector<std::unordered_map<std::array<int, 3>, int, ArrayHash>> part_of(
                static_cast<std::size_t>(g)); // (key, y, y′) → op
            std::vector<OperandHandle> ops;
            std::size_t n_parts = 0;
            for (int m = 0; m < g; ++m)
                n_parts += from[static_cast<std::size_t>(m)].size();
            std::vector<double> part_addr(std::max<std::size_t>(n_parts, 1), 0.0);
            std::size_t at = 0;
            for (int m = 0; m < g; ++m)
                for (const std::array<int, 5>& p : from[static_cast<std::size_t>(m)]) {
                    OperandHandle h;
                    h.host = &part_addr[ops.size()];
                    h.size = static_cast<long>(p[3]) * p[4];
                    h.stub = true;
                    h.id =
                        make_operand_id(make_op_id(sid, Fam::Iso, kViewExt, m, p[0] >> 15, p[0] & 0x7FFF), p[1], p[2]);
                    pr.register_resident(h.id, at);
                    at += static_cast<std::size_t>(h.size);
                    part_of[static_cast<std::size_t>(m)][{p[0], p[1], p[2]}] = static_cast<int>(ops.size());
                    ops.push_back(h);
                }
            std::vector<int> out_size;
            std::vector<ResidentRed> reds;
            std::vector<std::array<long, 5>> keep;
            for (int k = 0; k < nkey; ++k)
                for (const std::array<int, 4>& o : outs[static_cast<std::size_t>(k)]) {
                    if (key_round[static_cast<std::size_t>(k)] != r)
                        continue;
                    const long base = asm_at[static_cast<std::size_t>(k)].at({o[0], o[1]});
                    for (int pb = 0; pb < cb; ++pb) {
                        const int w = wcols(o[1], pb);
                        if (w == 0)
                            continue;
                        const int oi = static_cast<int>(out_size.size());
                        out_size.push_back(o[2] * w);
                        for (int px = 0; px < cx; ++px) {
                            const auto& pm = part_of[static_cast<std::size_t>(px * cb + pb)];
                            const auto it = pm.find({k, o[0], o[1]});
                            if (it == pm.end())
                                continue;
                            ResidentRed rd;
                            rd.res_src = it->second;
                            rd.src_pool = 0;
                            rd.out_idx = oi;
                            rd.weight = 1.0;
                            reds.push_back(rd);
                        }
                        if (w == o[3])
                            keep.push_back({oi, base, 1, 0, 0});
                        else
                            keep.push_back({oi, base + box.c0(o[1], pb), o[2], w, o[3]});
                    }
                }
            if (!out_size.empty()) {
                std::vector<std::vector<double>> out;
                gpu_resident_batched_gemm(ops, {}, {}, out, out_size, reds, &pr, {}, d_asm, keep, true);
            }
        }
    }

    // Every key's assembled blocks as a stub registered in actx.
    std::vector<BlockSparseOp> views(static_cast<std::size_t>(nkey));
    const BlockId aid = local_block_id(side, -6);
    for (int k = 0; k < nkey; ++k) {
        if (outs[static_cast<std::size_t>(k)].empty())
            continue;
        BlockSparseOp& v = views[static_cast<std::size_t>(k)];
        v.id.set(make_op_id(aid, Fam::Iso, kViewExt, k >> 15, k & 0x7FFF));
        v.why = StubWhy::Formed;
        for (const std::array<int, 4>& o : outs[static_cast<std::size_t>(k)]) {
            v.bra.push_back(o[0]);
            v.ket.push_back(o[1]);
            v.vrows.push_back(o[2]);
            v.vcols.push_back(o[3]);
            v.blk.emplace_back(1, 1, 0.0);
            actx.register_resident(make_operand_id(v.id.get(), o[0], o[1]),
                                   static_cast<std::size_t>(asm_at[static_cast<std::size_t>(k)].at({o[0], o[1]})));
        }
    }
    return views;
}

} // namespace compop
