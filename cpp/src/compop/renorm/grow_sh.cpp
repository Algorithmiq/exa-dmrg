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

#include "compop/renorm/grow_sh.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <set>
#include <stdexcept>
#include <unordered_map>

#include "compop/store/operand.hpp"
#include "compop/store/stack_layout.hpp"
#include "compop/util/cprof.hpp"

namespace compop {

namespace {

// One contribution of a group: its member (source), output (position in the group's outputs), weight
// and dot.
struct Ent {
    int member, out;
    double w;
    int did;
};

// A group being collected: the stacked class of its sources (null: packed), the class's device base,
// per member its source operator, and whether the sources are stored transposed.
struct Coll {
    const StackClass* cls = nullptr;
    const double* base = nullptr;
    bool st = false;
    const SContrib* c0 = nullptr;
    std::vector<const BlockSparseOp*> src;             // packed: per member
    std::unordered_map<const BlockSparseOp*, int> mix; // packed: source → member
    std::map<int, const BlockSparseOp*> held;          // stacked: class member → its source
    std::vector<Ent> ents;
    std::set<int> outs;
};

} // namespace

std::vector<ShGroup> plan_grow_sh(const RunContext& run,
                                  const std::vector<std::array<int, 5>>& keys,
                                  const std::vector<int>& outs,
                                  const std::vector<const std::vector<const SContrib*>*>& contribs,
                                  const std::vector<ShClassGroup>& cgroups,
                                  const std::vector<const ShSlot*>& slot,
                                  const std::vector<DenseMatrix>& dots,
                                  const std::vector<SecRange>& secs,
                                  const BlockC& C,
                                  const GpuBondCtx& ctx,
                                  const std::vector<std::vector<const double*>>& cdev) {
    CProfScope _p("grow/sh_plan");
    const SymmetryRules& rules = run.sym;
    const bool su2 = rules.spin_adapted();
    const int nds = rules.n_dot_states;
    const std::size_t nsec = secs.size();
    const auto parity = [&](int sec) { return (secs[static_cast<std::size_t>(sec)].q.n & 1) ? -1.0 : 1.0; };
    // The device blocks of a packed source and whether they are stored transposed (one answer per source).
    std::unordered_map<const BlockSparseOp*, std::pair<std::vector<const double*>, bool>> dev;
    const auto resolve = [&](const BlockSparseOp& src) -> const std::pair<std::vector<const double*>, bool>& {
        const auto [it, fresh] = dev.try_emplace(&src);
        if (!fresh)
            return it->second;
        for (int x = 0; x < src.nblocks(); ++x) {
            bool trp = false;
            const double* d = ctx.device(operand_handle(src, x), &trp);
            if (!d)
                throw std::runtime_error("grow S/H: a source block is not on the device");
            if (x > 0 && trp != it->second.second)
                throw std::runtime_error("grow S/H: a source with blocks of both orientations");
            it->second.first.push_back(d);
            it->second.second = trp;
        }
        return it->second;
    };
    // Per source: its stacked class, the class's device base and its member there, or (class null) the
    // group fields of a packed source: family and view, ΔN, Δ2Sz and the orientation.
    struct SrcInfo {
        const StackClass* cls = nullptr;
        const double* base = nullptr;
        int member = 0;
        std::array<std::int64_t, 4> form{};
    };
    std::unordered_map<const BlockSparseOp*, SrcInfo> info;
    const auto source = [&](const BlockSparseOp& src) -> const SrcInfo& {
        const auto [it, fresh] = info.try_emplace(&src);
        if (!fresh)
            return it->second;
        SrcInfo& x = it->second;
        const OpId id = src.id.get();
        const double* p = nullptr;
        if (id.named() && (id.fam == Fam::A || id.fam == Fam::B))
            p = ctx.stacked(id.blk,
                            id.fam == Fam::A ? OpKind::A : OpKind::B,
                            {id.key[0], id.key[1], id.key[2], id.key[3]},
                            &x.cls);
        if (p) {
            const auto m = std::lower_bound(x.cls->members.begin(),
                                            x.cls->members.end(),
                                            std::array<int, 2>{id.key[0], id.key[1]});
            x.member = static_cast<int>(m - x.cls->members.begin());
            x.base = p - static_cast<long>(x.member) * static_cast<long>(x.cls->stride);
            return x;
        }
        x.cls = nullptr;
        const SZ& qb = secs[static_cast<std::size_t>(src.bra[0])].q;
        const SZ& qk = secs[static_cast<std::size_t>(src.ket[0])].q;
        x.form = {id.named() ? (static_cast<std::int64_t>(id.fam) << 8 | id.view) : -1,
                  qb.n - qk.n,
                  su2 ? 0 : qb.two_sz - qk.two_sz,
                  resolve(src).second ? 1 : 0};
        return x;
    };
    std::map<std::array<std::int64_t, 9>, Coll> coll;
    for (std::size_t n = 0; n < outs.size(); ++n) {
        const std::array<int, 5>& key = keys[static_cast<std::size_t>(outs[n])];
        for (const SContrib* cp : *contribs[n]) {
            const SContrib& c = *cp;
            const BlockSparseOp& src = *c.src;
            if (src.nblocks() == 0 || c.w == 0.0)
                continue;
            const std::int64_t ranks = c.two_k_src | c.two_k_dot << 10 | c.two_k_out << 20;
            const std::int64_t flags = (c.hc_pair ? 1 : 0) | (c.tr ? 2 : 0) | (c.parBra ? 4 : 0) | (c.parKet ? 8 : 0);
            const SrcInfo& si = source(src);
            int member = 0;
            Coll* g = nullptr;
            if (si.cls) {
                g = &coll[{key[0],
                           key[2],
                           ranks,
                           flags,
                           1,
                           static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(si.cls)),
                           0,
                           0,
                           0}];
                g->cls = si.cls;
                g->base = si.base;
                member = si.member;
                g->held.emplace(member, &src);
            }
            else {
                g = &coll[{key[0], key[2], ranks, flags, 0, si.form[0], si.form[1], si.form[2], si.form[3]}];
                g->st = si.form[3] != 0;
                const auto [it, fresh] = g->mix.try_emplace(&src, static_cast<int>(g->src.size()));
                if (fresh)
                    g->src.push_back(&src);
                member = it->second;
            }
            if (!g->c0)
                g->c0 = &c;
            g->ents.push_back({member, static_cast<int>(n), c.w, c.did});
            g->outs.insert(static_cast<int>(n));
        }
    }
    // The class groups: per member row and output key, the weight W of the row.
    std::unordered_map<std::array<int, 5>, int, ArrayHash> at;
    for (std::size_t n = 0; n < outs.size(); ++n)
        at.emplace(keys[static_cast<std::size_t>(outs[n])], static_cast<int>(n));
    std::deque<SContrib> c0s; // the flags and ranks of a class group, as the first contribution of its collection
    for (const ShClassGroup& cg : cgroups) {
        const SGroup& G = *cg.g;
        const std::int64_t ranks = G.two_k_src | G.two_k_dot << 10 | G.two_k_out << 20;
        const std::int64_t flags = (G.hc_pair ? 1 : 0) | (G.tr ? 2 : 0) | (G.parBra ? 4 : 0) | (G.parKet ? 8 : 0);
        const std::size_t nm = G.members.size();
        const SContrib* c0 = nullptr;
        for (std::size_t c = 0; c < G.keys.size(); ++c) {
            const std::array<int, 4>& k = G.keys[c];
            const auto it = at.find({G.family, k[0], k[1], k[2], k[3]});
            if (it == at.end())
                continue;
            const int n = it->second;
            Coll* g = nullptr;
            for (std::size_t r = 0; r < cg.row.size(); ++r) {
                const double w = G.W[static_cast<std::size_t>(cg.row[r]) + nm * c];
                if (w == 0.0 || cg.src[r]->nblocks() == 0)
                    continue;
                if (!g) {
                    g = &coll[{G.family,
                               k[1],
                               ranks,
                               flags,
                               1,
                               static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(cg.cls)),
                               0,
                               0,
                               0}];
                    g->cls = cg.cls;
                    g->base = cg.base;
                    if (!g->c0) {
                        if (!c0) {
                            SContrib& x =
                                c0s.emplace_back(SContrib{k, G.did, cg.src[r], w, G.tr, G.parBra, G.parKet, G.family});
                            x.hc_pair = G.hc_pair;
                            x.two_k_src = G.two_k_src;
                            x.two_k_dot = G.two_k_dot;
                            x.two_k_out = G.two_k_out;
                            c0 = &x;
                        }
                        g->c0 = c0;
                    }
                }
                g->held.emplace(cg.member[r], cg.src[r]);
                g->ents.push_back({cg.member[r], n, w, G.did});
            }
            if (g)
                g->outs.insert(n);
        }
    }
    std::vector<ShGroup> groups;
    for (auto& [sig, g] : coll) {
        const SContrib& c0 = *g.c0;
        ShGroup sg;
        sg.outs.assign(g.outs.begin(), g.outs.end());
        const int N = static_cast<int>(sg.outs.size());
        std::vector<int> col(outs.size(), -1);
        for (int i = 0; i < N; ++i)
            col[static_cast<std::size_t>(sg.outs[static_cast<std::size_t>(i)])] = i;
        // The members (K rows of the stack) and the union of their source blocks: in the stack at the
        // class's pair offsets (stacked) or at offsets of their own (packed).
        struct U {
            int rows, cols;
            long toff;
            int idx;
        };
        std::map<std::array<int, 2>, U> ub;
        int mlo = 0, K = 0;
        long ldt = 0;
        if (g.cls) {
            mlo = g.held.begin()->first;
            K = g.held.rbegin()->first - mlo + 1;
            ldt = static_cast<long>(g.cls->stride);
            for (const auto& [m, src] : g.held)
                for (int x = 0; x < src->nblocks(); ++x) {
                    const int bra = src->bra[static_cast<std::size_t>(x)], ket = src->ket[static_cast<std::size_t>(x)];
                    const long off =
                        g.cls->pair_off[static_cast<std::size_t>(bra) * nsec + static_cast<std::size_t>(ket)];
                    if (off < 0)
                        throw std::runtime_error("grow S/H: a stacked source block outside its class");
                    ub.try_emplace({bra, ket}, U{src->brows(x), src->bcols(x), off, static_cast<int>(ub.size())});
                }
        }
        else {
            K = static_cast<int>(g.src.size());
            for (const BlockSparseOp* src : g.src)
                for (int x = 0; x < src->nblocks(); ++x)
                    ub.try_emplace({src->bra[static_cast<std::size_t>(x)], src->ket[static_cast<std::size_t>(x)]},
                                   U{src->brows(x), src->bcols(x), 0, static_cast<int>(ub.size())});
            for (auto& [bk, u] : ub) {
                u.toff = ldt;
                ldt += static_cast<long>(u.rows) * u.cols;
            }
            for (int m = 0; m < K; ++m) {
                const BlockSparseOp& src = *g.src[static_cast<std::size_t>(m)];
                const std::vector<const double*>& d = resolve(src).first;
                std::map<std::array<int, 2>, int> at;
                for (int x = 0; x < src.nblocks(); ++x)
                    at[{src.bra[static_cast<std::size_t>(x)], src.ket[static_cast<std::size_t>(x)]}] = x;
                for (const auto& [bk, u] : ub) {
                    const auto it = at.find(bk);
                    sg.prog.pack.push_back({it == at.end() ? nullptr : d[static_cast<std::size_t>(it->second)],
                                            static_cast<long>(m) * ldt + u.toff,
                                            g.st ? u.cols : u.rows,
                                            g.st ? u.rows : u.cols});
                }
            }
            sg.prog.pack_doubles = static_cast<long>(K) * ldt;
        }
        // The dot elements (a, b) of the group's dots, and per element the weights W (K × N).
        std::vector<std::array<int, 2>> els;
        {
            std::set<int> dids;
            for (const Ent& e : g.ents)
                dids.insert(e.did);
            for (int a = 0; a < nds; ++a)
                for (int b = 0; b < nds; ++b)
                    for (const int d : dids)
                        if (dots[static_cast<std::size_t>(d)](a, b) != 0.0) {
                            els.push_back({a, b});
                            break;
                        }
        }
        const int nel = static_cast<int>(els.size());
        sg.prog.w.assign(static_cast<std::size_t>(nel) * K * N, 0.0);
        for (int ei = 0; ei < nel; ++ei)
            for (const Ent& e : g.ents) {
                const double dv = dots[static_cast<std::size_t>(e.did)](els[static_cast<std::size_t>(ei)][0],
                                                                        els[static_cast<std::size_t>(ei)][1]);
                if (dv != 0.0)
                    sg.prog.w[(static_cast<std::size_t>(ei) * K + static_cast<std::size_t>(e.member - mlo)) * N
                              + static_cast<std::size_t>(col[static_cast<std::size_t>(e.out)])] += e.w * dv;
            }
        std::map<const double*, long> shared_ix;
        const auto shared = [&](const double* p) {
            const auto [it, fresh] = shared_ix.try_emplace(p, static_cast<long>(sg.prog.shared.size()));
            if (fresh)
                sg.prog.shared.push_back(p);
            return it->second;
        };
        const bool trl = c0.tr != c0.hc_pair; // the factor's operator is the logical block transposed
        const bool ta = trl != g.st;          // ... and so is the stored factor block
        // The factors: per element and union block, rows of every output's scratch.
        long fac_per = 0;
        for (int ei = 0; ei < nel; ++ei)
            for (const auto& [bk, u] : ub) {
                double cw = 1.0;
                if (c0.parBra)
                    cw *= parity(bk[0]);
                if (c0.parKet)
                    cw *= parity(bk[1]);
                if (c0.tr && su2)
                    cw *= rules.c_adj(secs[static_cast<std::size_t>(bk[1])].q.two_sz,
                                      secs[static_cast<std::size_t>(bk[0])].q.two_sz,
                                      c0.two_k_src);
                FamFac f;
                if (g.cls)
                    f.t = g.base + static_cast<long>(mlo) * ldt + u.toff;
                else
                    f.ot = u.toff;
                f.ldt = ldt;
                f.ow = static_cast<long>(ei) * K * N;
                f.oc = fac_per;
                f.ldw = N;
                f.k = K;
                f.n = u.rows * u.cols;
                f.alpha = cw;
                sg.prog.fac.push_back(f);
                sg.flops += 2.0 * K * N * static_cast<double>(f.n);
                fac_per += static_cast<long>(f.n);
            }
        // Stage 1: P1 = op(factor) · C_b, keyed (a, union block in SU(2), b, ob, kept ket).
        struct P1 {
            int rows, cols;
            long at;
            int ok;
        };
        std::map<std::array<int, 5>, P1> p1;
        long scratch = fac_per;
        long fo = 0;
        for (int ei = 0; ei < nel; ++ei) {
            const int ea = els[static_cast<std::size_t>(ei)][0], eb = els[static_cast<std::size_t>(ei)][1];
            for (const auto& [bk, u] : ub) {
                const long fat = fo;
                fo += static_cast<long>(u.rows) * u.cols;
                const int ob = trl ? bk[1] : bk[0], ok = trl ? bk[0] : bk[1];
                const int frows = trl ? u.cols : u.rows, fcols = trl ? u.rows : u.cols;
                const BlockSparseOp& Cb = C.slice[static_cast<std::size_t>(eb)];
                for (int j = 0; j < Cb.nblocks(); ++j) {
                    if (Cb.bra[static_cast<std::size_t>(j)] != ok)
                        continue;
                    const int nc = Cb.blk[static_cast<std::size_t>(j)].cols();
                    const std::array<int, 5> pk{ea, su2 ? u.idx : -1, eb, ob, Cb.ket[static_cast<std::size_t>(j)]};
                    auto [pit, pfresh] = p1.try_emplace(pk, P1{frows, nc, scratch, ok});
                    if (pfresh)
                        scratch += static_cast<long>(frows) * nc;
                    FamGemm gm;
                    gm.pa = FamPool::Scratch;
                    gm.oa = fat;
                    gm.ta = ta;
                    gm.pb = FamPool::Shared;
                    gm.ob = shared(cdev[static_cast<std::size_t>(eb)][static_cast<std::size_t>(j)]);
                    gm.pc = FamPool::Scratch;
                    gm.oc = pit->second.at;
                    gm.m = frows;
                    gm.k = fcols;
                    gm.n = nc;
                    sg.prog.stage1.push_back(gm);
                    sg.flops += 2.0 * N * gm.m * gm.n * static_cast<double>(gm.k);
                }
            }
        }
        sg.prog.scratch = scratch;
        // Stage 2: out(Mbra, Pket) += w · C_aᵀ · P1 (w: the SU(2) recoupling scalar, 1 in U(1)).
        const ShSlot& os = *slot[static_cast<std::size_t>(sg.outs.front())];
        std::set<std::array<int, 2>> written;
        for (const auto& [pk, P] : p1) {
            const int a = pk[0], b = pk[2], ob = pk[3], Pket = pk[4];
            const BlockSparseOp& Ca = C.slice[static_cast<std::size_t>(a)];
            for (int ip = 0; ip < Ca.nblocks(); ++ip) {
                if (Ca.bra[static_cast<std::size_t>(ip)] != ob)
                    continue;
                const int Mbra = Ca.ket[static_cast<std::size_t>(ip)];
                double w = 1.0;
                if (su2) {
                    const std::vector<SecRange>& kept = C.keptSecs;
                    const bool hp = c0.hc_pair;
                    const SZ& sb = hp ? secs[static_cast<std::size_t>(P.ok)].q : secs[static_cast<std::size_t>(ob)].q;
                    const SZ& sk = hp ? secs[static_cast<std::size_t>(ob)].q : secs[static_cast<std::size_t>(P.ok)].q;
                    const SZ& kb = hp ? kept[static_cast<std::size_t>(Pket)].q : kept[static_cast<std::size_t>(Mbra)].q;
                    const SZ& kk = hp ? kept[static_cast<std::size_t>(Mbra)].q : kept[static_cast<std::size_t>(Pket)].q;
                    w = rules.block_dot(c0.two_k_src,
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
                const auto it = os.find({Mbra, Pket});
                if (it == os.end())
                    throw std::runtime_error("grow S/H: projected block outside the Δq layout");
                FamGemm gm;
                gm.pa = FamPool::Shared;
                gm.oa = shared(cdev[static_cast<std::size_t>(a)][static_cast<std::size_t>(ip)]);
                gm.ta = true;
                gm.pb = FamPool::Scratch;
                gm.ob = P.at;
                gm.pc = FamPool::Out;
                gm.oc = it->second;
                gm.m = Ca.blk[static_cast<std::size_t>(ip)].cols();
                gm.k = Ca.blk[static_cast<std::size_t>(ip)].rows();
                gm.n = P.cols;
                gm.alpha = w;
                sg.prog.stage2.push_back(gm);
                sg.flops += 2.0 * N * gm.m * gm.n * static_cast<double>(gm.k);
                written.insert({Mbra, Pket});
            }
        }
        sg.written.assign(written.begin(), written.end());
        sg.prog.accumulate = true;
        groups.push_back(std::move(sg));
    }
    return groups;
}

void run_grow_sh(const std::vector<ShGroup>& groups,
                 int lo,
                 int hi,
                 const std::vector<double*>& out,
                 std::size_t scratch_cap) {
    CProfScope _r("grow/sh_run");
    std::vector<FamCall> calls;
    for (const ShGroup& g : groups) {
        const auto a = std::lower_bound(g.outs.begin(), g.outs.end(), lo);
        const auto b = std::lower_bound(g.outs.begin(), g.outs.end(), hi);
        if (a == b)
            continue;
        FamCall c{&g.prog,
                  std::vector<const double*>(static_cast<std::size_t>(b - a), nullptr),
                  {},
                  static_cast<int>(a - g.outs.begin())};
        c.out.reserve(c.src.size());
        for (auto it = a; it != b; ++it)
            c.out.push_back(out[static_cast<std::size_t>(*it)]);
        calls.push_back(std::move(c));
    }
    gpu_family_run_batch(calls, scratch_cap);
}

} // namespace compop
