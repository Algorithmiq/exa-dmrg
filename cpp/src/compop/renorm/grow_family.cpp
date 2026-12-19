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

#include "compop/renorm/grow_family.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>

#include "compop/backend/transfer.hpp"
#include "compop/util/cprof.hpp"

namespace compop {

namespace {
OpKind kind_of(Fam f) {
    return f == Fam::A ? OpKind::A : OpKind::B;
}
} // namespace

std::vector<GrowFamily> plan_grow_families(const RunContext& run,
                                           const std::vector<std::array<int, 5>>& keys,
                                           const std::vector<const SContrib*>& single,
                                           const std::vector<DenseMatrix>& dots,
                                           const std::vector<SecRange>& secs,
                                           const BlockC& C,
                                           const GpuBondCtx& ctx,
                                           const std::vector<std::vector<const double*>>& cdev) {
    const SymmetryRules& rules = run.sym;
    const bool su2 = rules.spin_adapted();
    const int nds = rules.n_dot_states;
    const std::size_t nsec = secs.size();
    const auto parity = [&](int sec) { return (secs[static_cast<std::size_t>(sec)].q.n & 1) ? -1.0 : 1.0; };
    // Candidates by family: the contribution's form, the source's class (its offsets) and the output's class.
    struct Cand {
        int key;
        const double* src;
    };
    std::map<std::vector<std::int64_t>, std::vector<Cand>> groups;
    std::map<std::vector<std::int64_t>, const StackClass*> group_cls;
    for (std::size_t k = 0; k < keys.size(); ++k) {
        const SContrib* c = single[k];
        if (!c || c->src->nblocks() == 0)
            continue;
        const OpId id = c->src->id.get();
        if (!id.named() || (id.fam != Fam::A && id.fam != Fam::B))
            continue;
        const StackClass* cls = nullptr;
        const double* p = ctx.stacked(id.blk, kind_of(id.fam), {id.key[0], id.key[1], id.key[2], id.key[3]}, &cls);
        if (!p)
            continue;
        std::int64_t wb = 0;
        std::memcpy(&wb, &c->w, sizeof wb);
        std::vector<std::int64_t> g{keys[k][0],
                                    keys[k][3],
                                    keys[k][4],
                                    static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(cls)),
                                    c->did,
                                    c->two_k_src | c->two_k_dot << 10 | c->two_k_out << 20,
                                    (c->hc_pair ? 1 : 0) | (c->tr ? 2 : 0) | (c->parBra ? 4 : 0) | (c->parKet ? 8 : 0),
                                    wb};
        groups[g].push_back({static_cast<int>(k), p});
        group_cls[g] = cls;
    }
    std::vector<GrowFamily> fams;
    for (const auto& [g, cand] : groups) {
        if (cand.size() < 2)
            continue;
        const StackClass& cls = *group_cls.at(g);
        const SContrib& c0 = *single[static_cast<std::size_t>(cand.front().key)];
        const std::array<int, 5>& k0 = keys[static_cast<std::size_t>(cand.front().key)];
        GrowFamily f;
        f.out_kind = k0[0] == recipe_code(Fam::A) ? OpKind::A : OpKind::B;
        // The union of the members' source blocks at their offsets in a source slot, and per member the
        // union blocks it holds.
        struct Src {
            int rows, cols;
            long off;
            int idx;
        };
        std::map<std::array<int, 2>, Src> ub;
        std::vector<std::vector<int>> held;
        for (const Cand& m : cand) {
            const BlockSparseOp& src = *single[static_cast<std::size_t>(m.key)]->src;
            std::vector<int> h;
            bool ok = true;
            for (int x = 0; x < src.nblocks(); ++x) {
                const int bra = src.bra[static_cast<std::size_t>(x)], ket = src.ket[static_cast<std::size_t>(x)];
                const long off = cls.pair_off[static_cast<std::size_t>(bra) * nsec + static_cast<std::size_t>(ket)];
                if (off < 0) { // outside the class's sector pairs: the per-key path takes the key
                    ok = false;
                    break;
                }
                const auto [it, fresh] =
                    ub.try_emplace({bra, ket}, Src{src.brows(x), src.bcols(x), off, static_cast<int>(ub.size())});
                h.push_back(it->second.idx);
            }
            if (!ok)
                continue;
            f.members.push_back(m.key);
            f.src.push_back(m.src);
            held.push_back(std::move(h));
        }
        if (f.members.size() < 2)
            continue;
        // The output offsets: the output class's layout over the kept sectors.
        const StackLayout ol = stack_layout(rules, C.keptSecs, {{f.out_kind, {k0[1], k0[2], k0[3], k0[4]}}});
        const StackClass& oc = ol.classes.front();
        const std::size_t nkept = C.keptSecs.size();
        const bool tr = c0.tr != c0.hc_pair;
        const DenseMatrix& dot = dots[static_cast<std::size_t>(c0.did)];
        std::map<const double*, long> shared_ix;
        const auto shared = [&](const double* p) {
            const auto [it, fresh] = shared_ix.try_emplace(p, static_cast<long>(f.prog.shared.size()));
            if (fresh)
                f.prog.shared.push_back(p);
            return it->second;
        };
        // Stage 1: P1 = Σ cw · op(source block) · C_b per scratch block, keyed (source block in SU(2), b, ob, kept
        // ket).
        struct P1 {
            int rows, cols;
            long at;
            int ok;
            std::vector<int> from; // union source blocks
        };
        std::map<std::array<int, 4>, P1> p1;
        long scratch = 0;
        for (const auto& [bk, s] : ub) {
            const int ob = tr ? bk[1] : bk[0], ok = tr ? bk[0] : bk[1];
            const int frows = tr ? s.cols : s.rows, fcols = tr ? s.rows : s.cols;
            double cw = c0.w;
            if (c0.parBra)
                cw *= parity(bk[0]);
            if (c0.parKet)
                cw *= parity(bk[1]);
            if (c0.tr && su2)
                cw *= rules.c_adj(secs[static_cast<std::size_t>(bk[1])].q.two_sz,
                                  secs[static_cast<std::size_t>(bk[0])].q.two_sz,
                                  c0.two_k_src);
            for (int b = 0; b < nds; ++b) {
                bool need = false;
                for (int a = 0; a < nds; ++a)
                    need = need || dot(a, b) != 0.0;
                if (!need)
                    continue;
                const BlockSparseOp& Cb = C.slice[static_cast<std::size_t>(b)];
                for (int j = 0; j < Cb.nblocks(); ++j) {
                    if (Cb.bra[static_cast<std::size_t>(j)] != ok)
                        continue;
                    const int nc = Cb.blk[static_cast<std::size_t>(j)].cols();
                    const std::array<int, 4> pk{su2 ? s.idx : -1, b, ob, Cb.ket[static_cast<std::size_t>(j)]};
                    auto [pit, pfresh] = p1.try_emplace(pk, P1{frows, nc, scratch, ok, {}});
                    if (pfresh)
                        scratch += static_cast<long>(frows) * nc;
                    pit->second.from.push_back(s.idx);
                    FamGemm gm;
                    gm.pa = FamPool::Src;
                    gm.oa = s.off;
                    gm.ta = tr;
                    gm.pb = FamPool::Shared;
                    gm.ob = shared(cdev[static_cast<std::size_t>(b)][static_cast<std::size_t>(j)]);
                    gm.pc = FamPool::Scratch;
                    gm.oc = pit->second.at;
                    gm.m = frows;
                    gm.k = fcols;
                    gm.n = nc;
                    gm.alpha = cw;
                    f.prog.stage1.push_back(gm);
                    f.flops += 2.0 * gm.m * gm.n * gm.k;
                }
            }
        }
        f.prog.scratch = scratch;
        // Stage 2: out(Mbra, Pket) = Σ w · C_aᵀ · P1, w = dot(a, b) (SU(2): times the recoupling scalar).
        std::map<std::array<int, 2>, std::set<int>> out_from;
        bool outside = false; // an output outside the class's sector pairs: the per-key path takes the family
        for (const auto& [pk, P] : p1) {
            const int b = pk[1], ob = pk[2], Pket = pk[3];
            for (int a = 0; a < nds; ++a) {
                const double wd = dot(a, b);
                if (wd == 0.0)
                    continue;
                const BlockSparseOp& Ca = C.slice[static_cast<std::size_t>(a)];
                for (int ip = 0; ip < Ca.nblocks(); ++ip) {
                    if (Ca.bra[static_cast<std::size_t>(ip)] != ob)
                        continue;
                    const int Mbra = Ca.ket[static_cast<std::size_t>(ip)];
                    double w = wd;
                    if (su2) {
                        const std::vector<SecRange>& kept = C.keptSecs;
                        const bool hp = c0.hc_pair;
                        const SZ& sb =
                            hp ? secs[static_cast<std::size_t>(P.ok)].q : secs[static_cast<std::size_t>(ob)].q;
                        const SZ& sk =
                            hp ? secs[static_cast<std::size_t>(ob)].q : secs[static_cast<std::size_t>(P.ok)].q;
                        const SZ& kb =
                            hp ? kept[static_cast<std::size_t>(Pket)].q : kept[static_cast<std::size_t>(Mbra)].q;
                        const SZ& kk =
                            hp ? kept[static_cast<std::size_t>(Mbra)].q : kept[static_cast<std::size_t>(Pket)].q;
                        w *= rules.block_dot(c0.two_k_src,
                                             c0.two_k_dot,
                                             c0.two_k_out,
                                             sb,
                                             sk,
                                             hp ? b : a,
                                             hp ? a : b,
                                             kb,
                                             kk,
                                             C.sysSide);
                        if (w == 0.0)
                            continue;
                    }
                    const long off =
                        oc.pair_off[static_cast<std::size_t>(Mbra) * nkept + static_cast<std::size_t>(Pket)];
                    if (off < 0) {
                        outside = true;
                        continue;
                    }
                    FamGemm gm;
                    gm.pa = FamPool::Shared;
                    gm.oa = shared(cdev[static_cast<std::size_t>(a)][static_cast<std::size_t>(ip)]);
                    gm.ta = true;
                    gm.pb = FamPool::Scratch;
                    gm.ob = P.at;
                    gm.pc = FamPool::Out;
                    gm.oc = off;
                    gm.m = Ca.blk[static_cast<std::size_t>(ip)].cols();
                    gm.k = Ca.blk[static_cast<std::size_t>(ip)].rows();
                    gm.n = P.cols;
                    gm.alpha = w;
                    f.prog.stage2.push_back(gm);
                    f.flops += 2.0 * gm.m * gm.n * gm.k;
                    out_from[{Mbra, Pket}].insert(P.from.begin(), P.from.end());
                }
            }
        }
        if (outside)
            continue;
        // The outputs by (bra, ket), and per member those fed by a source block it holds.
        std::vector<std::vector<char>> feeds;
        for (const auto& [bk, from] : out_from) {
            f.outs.push_back({bk[0],
                              bk[1],
                              C.keptSecs[static_cast<std::size_t>(bk[0])].len,
                              C.keptSecs[static_cast<std::size_t>(bk[1])].len,
                              oc.pair_off[static_cast<std::size_t>(bk[0]) * nkept + static_cast<std::size_t>(bk[1])]});
            std::vector<char> v(ub.size(), 0);
            for (const int s : from)
                v[static_cast<std::size_t>(s)] = 1;
            feeds.push_back(std::move(v));
        }
        f.member_outs.resize(f.members.size());
        for (std::size_t m = 0; m < f.members.size(); ++m)
            for (std::size_t q = 0; q < f.outs.size(); ++q)
                for (const int s : held[m])
                    if (feeds[q][static_cast<std::size_t>(s)]) {
                        f.member_outs[m].push_back(static_cast<int>(q));
                        break;
                    }
        fams.push_back(std::move(f));
    }
    return fams;
}

void run_grow_families(const std::vector<GrowFamily>& fams,
                       const std::vector<std::array<int, 5>>& keys,
                       const StackLayout& lay,
                       double* base,
                       std::size_t scratch_cap,
                       std::map<std::array<int, 5>, BlockSparseOp>& result,
                       bool unpack) {
    if (fams.empty())
        return;
    // The member slots: offset and stride.
    std::vector<std::vector<long>> off(fams.size());
    std::vector<std::size_t> stride(fams.size(), 0);
    {
        CProfScope _r("grow/family_run");
        std::vector<FamCall> calls;
        calls.reserve(fams.size());
        for (std::size_t fi = 0; fi < fams.size(); ++fi) {
            const GrowFamily& f = fams[fi];
            FamCall c{&f.prog, f.src, {}, 0};
            for (const int op : f.members) {
                const std::array<int, 5>& k = keys[static_cast<std::size_t>(op)];
                const StackClass* cls = nullptr;
                const long o = lay.member_offset(f.out_kind, {k[1], k[2], k[3], k[4]}, &cls);
                off[fi].push_back(o);
                stride[fi] = cls->stride;
                c.out.push_back(base + o);
            }
            calls.push_back(std::move(c));
        }
        gpu_family_run_batch(calls, scratch_cap);
    }
    if (!unpack)
        return;
    CProfScope _d("grow/family_unpack");
    constexpr std::size_t kHostPiece = std::size_t{32} << 20; // doubles of one download piece
    std::vector<double> h;
    for (std::size_t fi = 0; fi < fams.size(); ++fi) {
        const GrowFamily& f = fams[fi];
        const std::size_t M = f.members.size(), S = stride[fi];
        // members in slot order, downloaded in runs of adjacent slots within a piece
        std::vector<std::size_t> ord(M);
        for (std::size_t m = 0; m < M; ++m)
            ord[m] = m;
        std::sort(ord.begin(), ord.end(), [&](std::size_t a, std::size_t b) { return off[fi][a] < off[fi][b]; });
        const std::size_t per = std::max<std::size_t>(1, kHostPiece / std::max<std::size_t>(S, 1));
        for (std::size_t i0 = 0; i0 < M; i0 += per) {
            const std::size_t i1 = std::min(M, i0 + per);
            h.resize((i1 - i0) * S);
            for (std::size_t i = i0; i < i1;) {
                std::size_t j = i + 1;
                while (j < i1 && off[fi][ord[j]] == off[fi][ord[j - 1]] + static_cast<long>(S))
                    ++j;
                gpu_lane_download(h.data() + (i - i0) * S, base + off[fi][ord[i]], (j - i) * S);
                i = j;
            }
#pragma omp parallel for schedule(dynamic, 4)
            for (std::size_t i = i0; i < i1; ++i) {
                const std::size_t m = ord[i];
                BlockSparseOp& op = result.at(keys[static_cast<std::size_t>(f.members[m])]);
                const double* slot = h.data() + (i - i0) * S;
                for (const int q : f.member_outs[m]) {
                    const GrowFamily::Out& o = f.outs[static_cast<std::size_t>(q)];
                    const std::size_t n = static_cast<std::size_t>(o.rows) * static_cast<std::size_t>(o.cols);
                    op.bra.push_back(o.bra);
                    op.ket.push_back(o.ket);
                    op.blk.emplace_back(o.rows, o.cols, std::vector<double>(slot + o.off, slot + o.off + n));
                }
            }
        }
    }
}

} // namespace compop
