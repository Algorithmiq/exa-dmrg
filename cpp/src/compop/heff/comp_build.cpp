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

// build_comp: assemble the per-bond four-operator µ-term list (CompH) for the two-site
// superblock L | c1 | c2 | R — the dot-extended sys/env factors (the complementary ones reduced
// from their recipes, with the device-forming reductions), the internal-coupling terms that reuse
// the stored block operators and the cross sys⊗env families. Pure host term assembly; the
// executor/plan side lives in comp.cpp / comp_plan.cpp.
#include "compop/heff/comp.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>

#include <array>
#include <memory>
#include <utility>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp" // the complementary recipes and their reducer

#include "compop/backend/gpu_runtime.hpp" // gpu_available
#include "compop/backend/transfer.hpp"    // the forming buffers
#include "compop/comm/mpi.hpp"            // compop_pair_index — the cost keys
#include "compop/core/site.hpp"           // make_site_operators (the centre-site parity of the internal coupling)
#include "compop/core/symmetry.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/heff/term_emit.hpp"
#include "compop/matvec/term_cost.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/config.hpp" // poison_foreign — the audit print
#include "compop/util/cprof.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

namespace {

// A U(1) term of the bond: the four operators, the coefficient, the transpose partner, the
// sys|env coupling parity and the owner.
HTerm u1_term(const BlockSparseOp* L,
              const DenseMatrix* D1,
              const DenseMatrix* D2,
              const BlockSparseOp* R,
              double coeff,
              bool hc,
              bool sys_jw,
              int owner) {
    HTerm t;
    t.L = L;
    t.D1 = D1;
    t.D2 = D2;
    t.R = R;
    t.coeff = coeff;
    t.hc = hc;
    t.sys_jw = sys_jw;
    t.owner = owner;
    return t;
}

// The operand attribution of the bond's matvec, keyed by block data pointer: the family of every
// operand block (op_family: the [BSMEM] d_op breakdown and the plan's op_fam) and, at profiling
// >= 3, its origin and key ownership (op_tag: the [vram-ledger] attribution). It covers the
// dot-extended sys/env factors and the stored Lb/Rb operators the internal-coupling terms read, so a
// stored block gets its own family whichever of two byte-identical blocks reaches the plan's operand
// table first. Under COMPOP_POISON_FOREIGN it also names a stored block that holds a NaN.
void tag_operands(const RunContext& run, CompH& h, const RenormBlock& Lb, const RenormBlock& Rb) {
    const Distribution& dist = run.dist;
    auto tagbs = [&](const BlockSparseOp& o, signed char fam) {
        for (const DenseMatrix& m : o.blk) {
            h.op_family[m.data().data()] = fam;
            if (run.cfg.poison_foreign) // audit: locate the store still carrying NaN
                for (double v : m.data())
                    if (std::isnan(v)) {
                        std::fprintf(stderr, "[poison] rank %d NaN in tagged store fam=%d\n", dist.rank(), fam);
                        break;
                    }
        }
    };
    auto tagdot = [&](const DotOp& d, signed char fam) {
        for (const Fac& f : d.facs)
            tagbs(f.ref(), fam); // borrow-transparent: ref() = stored block
    };
    auto tag_sysenv = [&](const auto& X) {
        for (const auto& kv : X.cre)
            tagdot(kv.second, fam_code(Fam::Cre));
        for (const auto& kv : X.A)
            tagdot(kv.second, fam_code(Fam::A));
        for (const auto& kv : X.B)
            tagdot(kv.second, fam_code(Fam::B));
        for (const auto& kv : X.S)
            tagdot(kv.second, fam_code(Fam::S));
        for (const auto& kv : X.P)
            tagdot(kv.second, fam_code(Fam::P));
        for (const auto& kv : X.Q)
            tagdot(kv.second, fam_code(Fam::Q));
        for (const auto& kv : X.leg)
            tagdot(kv.second, fam_code(Fam::P));
        tagdot(X.H, fam_code(Fam::H));
    };
    tag_sysenv(h.sys);
    tag_sysenv(h.env);
    if (prof_level() >= 3) {
        // the [vram-ledger] tags: origin, family and key ownership of every operand block
        const int rank = dist.rank();
        auto put = [&](const BlockSparseOp& o, signed char origin, signed char fam, int owner) {
            const signed char own = owner < 0 ? -1 : (owner == rank ? 1 : 0);
            for (const DenseMatrix& m : o.blk)
                h.op_tag[m.data().data()] = OpTag{origin, fam, own};
        };
        auto pair_own = [&](const std::array<int, 4>& k) { return dist.pair_key_owner(k); };
        auto facs = [&](const auto& m, signed char origin, signed char fam, auto own_of) {
            for (const auto& kv : m)
                for (const Fac& f : kv.second.facs)
                    put(f.ref(), origin, fam, own_of(kv.first));
        };
        auto side_facs = [&](const auto& X, signed char og) {
            auto one = [&](const auto& k) { return dist.s_key_owner(k[0], k[1]); };
            facs(X.cre, og, fam_code(Fam::Cre), one);
            facs(X.A, og, fam_code(Fam::A), pair_own);
            facs(X.B, og, fam_code(Fam::B), pair_own);
            facs(X.S, og, fam_code(Fam::S), one);
            facs(X.P, og, fam_code(Fam::P), pair_own);
            facs(X.Q, og, fam_code(Fam::Q), pair_own);
            for (const Fac& f : X.H.facs)
                put(f.ref(), og, fam_code(Fam::H), -1);
        };
        side_facs(h.sys, OpTag::SysFac);
        side_facs(h.env, OpTag::EnvFac);
        for (int side = 0; side < 2; ++side) {
            const RenormBlock& B = side == 0 ? Lb : Rb;
            const signed char og = side == 0 ? OpTag::StoredL : OpTag::StoredR;
            for (std::size_t a = 0; a < B.cre.size(); ++a)
                for (int sp = 0; sp < static_cast<int>(B.cre[a].size()); ++sp)
                    put(B.cre[a][static_cast<std::size_t>(sp)],
                        og,
                        fam_code(Fam::Cre),
                        dist.s_key_owner(B.e.orbs[a], sp));
            for (const auto& kv : B.A.m)
                put(kv.second, og, fam_code(Fam::A), pair_own(kv.first));
            for (const auto& kv : B.B.m)
                put(kv.second, og, fam_code(Fam::B), pair_own(kv.first));
            for (const auto& kv : B.S.m)
                put(kv.second, og, fam_code(Fam::S), dist.s_key_owner(kv.first[0], kv.first[1]));
            for (const auto& kv : B.P.m)
                put(kv.second, og, fam_code(Fam::P), pair_own(kv.first));
            for (const auto& kv : B.Q.m)
                put(kv.second, og, fam_code(Fam::Q), pair_own(kv.first));
            put(B.H, og, fam_code(Fam::H), -1);
        }
    }
    auto tag_block = [&](const RenormBlock& B) {
        for (const auto& cc : B.cre)
            for (const BlockSparseOp& o : cc)
                tagbs(o, fam_code(Fam::Cre));
        for (const auto& kv : B.A.m)
            tagbs(kv.second, fam_code(Fam::A));
        for (const auto& kv : B.B.m)
            tagbs(kv.second, fam_code(Fam::B));
        for (const auto& kv : B.S.m)
            tagbs(kv.second, fam_code(Fam::S));
        for (const auto& kv : B.P.m)
            tagbs(kv.second, fam_code(Fam::P));
        for (const auto& kv : B.Q.m)
            tagbs(kv.second, fam_code(Fam::Q));
        tagbs(B.H, fam_code(Fam::H));
    };
    tag_block(Lb);
    tag_block(Rb);
}

// Keep the blocks of the factors whose row sector lies in `rows`; factors left without a block go.
// A kept factor owns its blocks (anonymous, uploaded from the host).
void keep_rows(std::vector<Fac>& facs, const std::vector<std::pair<int, int>>& rows) {
    auto in = [&](int x) {
        for (const std::pair<int, int>& r : rows)
            if (x >= r.first && x < r.second)
                return true;
        return false;
    };
    std::vector<Fac> kept;
    for (Fac& f : facs) {
        const BlockSparseOp& o = f.ref();
        bool all = true;
        for (int x = 0; x < o.nblocks() && all; ++x)
            all = in(o.bra[x]);
        if (all) {
            if (o.nblocks())
                kept.push_back(std::move(f));
            continue;
        }
        BlockSparseOp b;
        for (int x = 0; x < o.nblocks(); ++x) {
            if (!in(o.bra[x]))
                continue;
            b.bra.push_back(o.bra[x]);
            b.ket.push_back(o.ket[x]);
            b.blk.push_back(o.blk[x]);
            if (o.shell()) {
                b.vrows.push_back(o.vrows[x]);
                b.vcols.push_back(o.vcols[x]);
            }
        }
        if (b.blk.empty())
            continue;
        f.ident = false; // some rows of the identity are no identity
        f.block = std::move(b);
        f.src = nullptr;
        kept.push_back(std::move(f));
    }
    facs = std::move(kept);
}

using FacMap = std::map<std::array<int, 2>, const std::vector<Fac>*>;

// The placer of one half's comp-S keys from the region layout: one factor per dot id (its ranks set in
// SU(2)) whose blocks are shells of the region's slots, handed to place(side, factors).
template <class Place>
SPlacer shape_placer(Place& place, int side) {
    return [&place, side](const SLayout& lay,
                          const std::vector<DenseMatrix>& dots,
                          const std::vector<std::array<int, 3>>& ranks) -> const SSplit* {
        std::map<std::array<int, 2>, std::vector<Fac>> shapes;
        for (const auto& kv : lay) {
            std::map<int, Fac> by;
            for (const SSlot& sl : kv.second) {
                Fac& f = by[sl.did];
                if (f.block.bra.empty()) {
                    f.block.why = StubWhy::Formed;
                    f.dot = dots[static_cast<std::size_t>(sl.did)];
                    if (!ranks.empty()) {
                        const std::array<int, 3>& r = ranks[static_cast<std::size_t>(sl.did)];
                        f.two_k_src = r[0];
                        f.two_k_dot = r[1];
                        f.two_k_out = r[2];
                    }
                }
                // a shell block (the diagonal stored, the true dims aside): the term costs read the
                // block's dims and tell the blocks apart by their storage
                f.block.bra.push_back(sl.ob);
                f.block.ket.push_back(sl.ok);
                f.block.blk.emplace_back(std::max(1, std::min(sl.rows, sl.cols)), 1, 0.0);
                f.block.vrows.push_back(sl.rows);
                f.block.vcols.push_back(sl.cols);
            }
            std::vector<Fac>& v = shapes[kv.first];
            for (auto& d : by)
                v.push_back(std::move(d.second));
        }
        FacMap sf;
        for (const auto& kv : shapes)
            sf[kv.first] = &kv.second;
        return place(side, sf);
    };
}

// The rows of the S keys summed over the ranks, every rank having costed its own keys.
// Everything a key's row costs depend on but the operators' data: per term the operators' block sectors, the
// zero pattern of the dots and of the coefficient (a chain runs where its weight is nonzero), the flags and the
// spin payload, the row restriction, and which earlier term shares each operator. Keys of one signature have the
// same rows.
std::vector<std::int64_t> rows_signature(const TermList& ts) {
    std::vector<std::int64_t> s;
    const auto op = [&](const BlockSparseOp* O) {
        if (!O) {
            s.push_back(-1);
            return;
        }
        s.push_back(O->nblocks());
        for (int x = 0; x < O->nblocks(); ++x)
            s.push_back(static_cast<std::int64_t>(O->bra[static_cast<std::size_t>(x)]) << 32
                        | static_cast<std::uint32_t>(O->ket[static_cast<std::size_t>(x)]));
    };
    const auto dot = [&](const DenseMatrix* D) {
        if (!D) {
            s.push_back(-1);
            return;
        }
        s.push_back(D->rows());
        s.push_back(D->cols());
        std::int64_t bits = 0;
        int n = 0;
        for (const double v : D->data()) {
            bits = bits << 1 | (v != 0.0 ? 1 : 0);
            if (++n == 62) {
                s.push_back(bits);
                bits = 0;
                n = 0;
            }
        }
        s.push_back(bits);
    };
    for (std::size_t j = 0; j < ts.size(); ++j) {
        const HTerm& t = ts[j];
        op(t.L);
        op(t.R);
        dot(t.D1);
        dot(t.D2);
        const SymPayload& y = t.sym;
        s.insert(s.end(),
                 {t.coeff != 0.0 ? 1 : 0,
                  t.hc,
                  t.sys_jw,
                  y.kL,
                  y.kC1,
                  y.kSys,
                  y.kC2,
                  y.kR,
                  y.kEnv,
                  y.trL,
                  y.trR,
                  y.swapL,
                  y.swapR,
                  t.keep_side,
                  reinterpret_cast<std::intptr_t>(t.keep.get())});
        long shL = -1, shR = -1;
        for (std::size_t q = 0; q < j; ++q) {
            if (shL < 0 && t.L && ts[q].L == t.L)
                shL = static_cast<long>(q);
            if (shR < 0 && t.R && ts[q].R == t.R)
                shR = static_cast<long>(q);
        }
        s.push_back(shL);
        s.push_back(shR);
    }
    return s;
}

// The rows of this rank's keys (k = rank, rank + size, ...): each key's terms from terms(k, ts) (false: the key
// has none), costed by rows(ts, out); the keys of one signature costed once, in parallel over the signatures.
template <class Terms, class Rows>
void key_rows(const Distribution& dist,
              std::size_t nkeys,
              const std::vector<std::vector<double>*>& out,
              Terms&& terms,
              Rows&& rows) {
    std::vector<long> mine;
    for (long k = dist.rank(); k < static_cast<long>(nkeys); k += dist.size())
        mine.push_back(k);
    std::vector<TermList> ts(mine.size());
    std::vector<std::vector<std::int64_t>> sig(mine.size());
    std::vector<char> has(mine.size(), 0);
    std::optional<CProfScope> _ks(std::in_place, "rows/sig");
#pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < static_cast<long>(mine.size()); ++i)
        if (terms(mine[static_cast<std::size_t>(i)], ts[static_cast<std::size_t>(i)])) {
            has[static_cast<std::size_t>(i)] = 1;
            sig[static_cast<std::size_t>(i)] = rows_signature(ts[static_cast<std::size_t>(i)]);
        }
    std::map<std::vector<std::int64_t>, std::size_t> first; // signature → its first key
    std::vector<std::size_t> rep(mine.size());
    std::vector<std::size_t> reps;
    for (std::size_t i = 0; i < mine.size(); ++i) {
        if (!has[i])
            continue;
        const auto [it, fresh] = first.try_emplace(std::move(sig[i]), i);
        rep[i] = it->second;
        if (fresh)
            reps.push_back(i);
    }
    if (prof_level() >= 3 && dist.rank() == 0) {
        // the structures' sizes: what one signature less would save
        std::size_t nt = 0;
        for (const TermList& t : ts)
            nt += t.size();
        std::fprintf(stderr,
                     "    [debug] S rows: %zu keys of this rank in %zu structures, %zu terms\n",
                     mine.size(),
                     reps.size(),
                     nt);
    }
    _ks.emplace("rows/cost");
#pragma omp parallel for schedule(dynamic, 1)
    for (long r = 0; r < static_cast<long>(reps.size()); ++r) {
        const std::size_t i = reps[static_cast<std::size_t>(r)];
        rows(ts[i], *out[static_cast<std::size_t>(mine[i])]);
    }
    _ks.reset();
    for (std::size_t i = 0; i < mine.size(); ++i)
        if (has[i] && rep[i] != i)
            *out[static_cast<std::size_t>(mine[i])] = *out[static_cast<std::size_t>(mine[rep[i]])];
}

void sum_rows(const Distribution& dist, const std::vector<std::vector<double>*>& out, std::size_t nsec) {
    if (dist.size() == 1 || out.empty())
        return;
    std::vector<double> all;
    all.reserve(out.size() * nsec);
    for (const std::vector<double>* rows : out)
        all.insert(all.end(), rows->begin(), rows->end());
    dist.sum_host(all.data(), all.size());
    for (std::size_t k = 0; k < out.size(); ++k)
        std::copy(all.begin() + static_cast<long>(k * nsec),
                  all.begin() + static_cast<long>((k + 1) * nsec),
                  out[k]->begin());
}

// Every rank's GEMM flops of its own terms among h.terms and post, in the groups the plan expands them
// in (by_key: the terms of one cost key together; Cost::load), summed in a fixed order so that the
// placement does not move from run to run; one all-gather.
template <class Cost>
std::vector<double> rank_loads(const CompH& h,
                               const TermList& post,
                               const Distribution& dist,
                               const Cost& tc,
                               bool by_key) {
    std::vector<const HTerm*> mine;
    for (const TermList* tl : {static_cast<const TermList*>(&h.terms), &post})
        for (const HTerm& t : *tl)
            if (t.owner == dist.rank())
                mine.push_back(&t);
    double own = 0.0;
    {
        CProfScope _l("build/compS-split/loads");
        own = tc.load(mine, by_key);
    }
    std::vector<double> load(static_cast<std::size_t>(dist.size()), 0.0);
    dist.allgather_host(&own, load.data(), 1);
    return load;
}

// The S split of a bond: every rank's GEMM flops of its other terms (h.terms and post; each rank
// its own, one all-gather), the comp-S keys costed by row sector from their structure against the
// other half's cre factors, the parts of the sys half and then of the env half placed on top of
// the loads. form(place_sys, place_env) forms the comp-S: on the device region the placers see the
// region layout and the rank downloads its rows; otherwise the completed factors are cut to them.
template <class Form>
void form_split_s(CompH& h, const TermList& post, Form&& form, bool region, const RunContext& run) {
    const Distribution& dist = run.dist;
    CProfScope _sp("build/compS-split");
    const U1TermCost tc(h.target, h.sysSecs, h.envSecs);
    std::vector<double> load = rank_loads(h, post, dist, tc, run.cfg.matvec_group != 0);
    // On the device region with a directed completion a key's parts share a host, so its slab
    // still completes on that host only.
    const bool by_host = region && dist.s_slab_directed();
    // 0: the sys half (S on L, keys i of env), 1: the env half
    SSplit sp[2];
    auto place = [&](int side, const FacMap& sf) -> const SSplit* {
        const bool s_left = side == 0;
        SCost c;
        c.load = load;
        std::vector<std::pair<const std::array<int, 2>*, const std::vector<Fac>*>> keys;
        std::vector<std::vector<double>*> out;
        for (const auto& kv : sf) {
            keys.push_back({&kv.first, kv.second});
            out.push_back(&c.rows[kv.first]);
        }
        CProfScope _r("build/compS-split/rows");
        // the keys in turn over the ranks, one key per thread, its rows summed in a fixed order; the
        // rows then summed over the ranks (one rank's values and zeros: exact)
        const std::size_t nsec = (s_left ? h.sysSecs : h.envSecs).size();
        for (std::vector<double>* rows : out)
            rows->assign(nsec, 0.0);
        key_rows(
            dist,
            keys.size(),
            out,
            [&](long k, TermList& ts) {
                // the key's terms, expanded as the plan expands them (one group with a cost key)
                const auto& [key, facs] = keys[static_cast<std::size_t>(k)];
                const std::vector<Fac>& cre = (s_left ? h.env.cre : h.sys.cre).at(*key).facs;
                for (const Fac& a : *facs)
                    for (const Fac& b : cre)
                        for (const bool hc : {false, true})
                            ts.push_back(s_left ? u1_term(a.ptr(), &a.dot, &b.dot, b.ptr(), 1.0, hc, true, 0)
                                                : u1_term(b.ptr(), &b.dot, &a.dot, a.ptr(), 1.0, hc, true, 0));
                return true;
            },
            [&](const TermList& ts, std::vector<double>& rows) {
                std::vector<const HTerm*> group;
                for (const HTerm& t : ts)
                    group.push_back(&t);
                if (run.cfg.matvec_group != 0)
                    tc.s_rows(group, s_left, rows);
                else
                    for (const HTerm* t : group)
                        tc.s_rows(*t, s_left, rows);
            });
        sum_rows(dist, out, nsec);
        sp[side] = dist.s_split(c, run.cfg, &load, by_host);
        return &sp[side];
    };
    if (region) {
        form(shape_placer(place, 0), shape_placer(place, 1));
        return;
    }
    form(SPlacer(), SPlacer());
    for (int side = 0; side < 2; ++side) {
        std::map<std::array<int, 2>, DotOp>& S = side == 0 ? h.sys.S : h.env.S;
        FacMap sf;
        for (const auto& kv : S)
            sf[kv.first] = &kv.second.facs;
        const SSplit* s = place(side, sf);
        for (auto& kv : S)
            keep_rows(kv.second.facs, s->rows(kv.first[0], kv.first[1], dist.rank()));
    }
}

// The S split of an SU(2) bond, as form_split_s over the SU(2) costs: the S' keys {i, 0}, each against
// the cre of orbital i on the other half. region: form_s(place_sys, place_env) forms the S' of both
// halves on the device region with the placers and returns them; otherwise the S' that
// build_comp_su2 reduced on the host is cut to the parts.
template <class FormS>
void form_split_s_su2(CompH& h, const TermList& post, FormS&& form_s, bool region, const RunContext& run) {
    const Distribution& dist = run.dist;
    CProfScope _sp("build/compS-split");
    const SU2TermCost tc(run.sym, h, run.cfg.matvec_family != 0);
    std::vector<double> load = rank_loads(h, post, dist, tc, run.cfg.matvec_group != 0);
    const bool by_host = region && dist.s_slab_directed();
    // 0: the sys half (S' on L, keys i of env), 1: the env half
    SSplit sp[2];
    auto place = [&](int side, const FacMap& sf) -> const SSplit* {
        const bool s_left = side == 0;
        SCost c;
        c.load = load;
        std::vector<std::pair<const std::array<int, 2>*, const std::vector<Fac>*>> keys;
        std::vector<std::vector<double>*> out;
        for (const auto& kv : sf) {
            if (kv.first[1] != 0)
                continue; // one channel
            keys.push_back({&kv.first, kv.second});
            out.push_back(&c.rows[kv.first]);
        }
        const std::map<std::array<int, 2>, DotOp>& cre_of = s_left ? h.env.cre : h.sys.cre;
        CProfScope _r("build/compS-split/rows");
        // the keys in turn over the ranks, one key per thread, its rows summed in a fixed order; the
        // rows then summed over the ranks (one rank's values and zeros: exact)
        const std::size_t nsec = (s_left ? h.sysSecs : h.envSecs).size();
        for (std::vector<double>* rows : out)
            rows->assign(nsec, 0.0);
        key_rows(
            dist,
            keys.size(),
            out,
            [&](long k, TermList& ts) {
                // the key's terms, expanded as the plan expands them (one unit with a cost key)
                const auto& [key, facs] = keys[static_cast<std::size_t>(k)];
                const auto ci = cre_of.find({(*key)[0], 0});
                if (ci == cre_of.end())
                    return false;
                for (const Fac& a : *facs)
                    for (const Fac& b : ci->second.facs)
                        for (const bool hc : {false, true}) {
                            ts.push_back(s_left ? su2_cross_term(a, b, 1.0, true, 0)
                                                : su2_cross_term(b, a, 1.0, true, 0));
                            ts.back().hc = hc;
                        }
                return true;
            },
            [&](const TermList& ts, std::vector<double>& rows) {
                std::vector<const HTerm*> group;
                for (const HTerm& t : ts)
                    group.push_back(&t);
                if (run.cfg.matvec_group != 0)
                    tc.s_rows(group, s_left, rows);
                else
                    for (const HTerm* t : group)
                        tc.s_rows(*t, s_left, rows);
            });
        sum_rows(dist, out, nsec);
        sp[side] = dist.s_split(c, run.cfg, &load, by_host);
        return &sp[side];
    };
    if (region) {
        std::map<std::array<int, 2>, DotOp> S[2];
        form_s(shape_placer(place, 0), shape_placer(place, 1), S[0], S[1]);
        for (int side = 0; side < 2; ++side)
            for (auto& [key, O] : S[side])
                if (key[1] == 0)
                    (side == 0 ? h.sys.S : h.env.S)[key] = std::move(O);
        return;
    }
    for (int side = 0; side < 2; ++side) {
        std::map<std::array<int, 2>, DotOp>& S = side == 0 ? h.sys.S : h.env.S;
        FacMap sf;
        for (const auto& kv : S)
            sf[kv.first] = &kv.second.facs;
        const SSplit* s = place(side, sf);
        for (auto& kv : S)
            if (kv.first[1] == 0)
                keep_rows(kv.second.facs, s->rows(kv.first[0], kv.first[1], dist.rank()));
    }
}

// The factors of the one-leg regroup (see build_comp) from the cross terms taken out of the
// complementary P/Q, keyed (l, class, u, v) on both halves: on the complementary half the stored
// a_lu (a†_lu for class 4) on the site operator of its class, on the normal half the weighted sum
// of the pairs' A (classes 0, 1) or B (classes 3, 4) on the identity dot. The complementary
// factors are borrows: in env order the parity lives in the dot, in sys order it is the factor's
// open ket scale (a class 1 or 3 operand is PX·a = −a·PX).
void form_one_leg(const SymmetryRules& rules,
                  bool sys_normal,
                  const RenormBlock& Lb,
                  const RenormBlock& Rb,
                  const BSBlock& bxL,
                  const BSBlock& bxR,
                  const std::vector<PQLeg>& legs,
                  bool comp_shell,
                  CompH& h) {
    const SiteOperators so = make_site_operators();
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const RenormBlock& Xc = sys_normal ? Rb : Lb;
    const RenormBlock& Xn = sys_normal ? Lb : Rb;
    const BSBlock& bc = sys_normal ? bxR : bxL;
    const BSBlock& bn = sys_normal ? bxL : bxR;
    std::map<std::array<int, 4>, DotOp>& comp = sys_normal ? h.env.leg : h.sys.leg;
    std::map<std::array<int, 4>, DotOp>& normal = sys_normal ? h.sys.leg : h.env.leg;
    std::vector<SContrib> recipe;
    const std::vector<DenseMatrix> dots = {so.identity.to_dense()};
    recipe.reserve(legs.size());
    for (const PQLeg& x : legs) {
        const std::array<int, 4> key{x.g, x.cls, x.u, x.v};
        if (const auto [it, fresh] = comp.try_emplace(key); fresh) {
            const int a = loc(Xc, x.g);
            const BlockSparseOp& op = x.cls == 4 ? Xc.cre[a][x.u] : Xc.des[a][x.u];
            const bool right = x.cls == 0 || x.cls == 4; // the site operator right of the parity
            if (sys_normal)
                addf_ref(it->second,
                         op,
                         right ? matmul(oP, oa[x.v]) : matmul(x.cls == 1 ? oa[x.v] : oc[x.v], oP),
                         1.0,
                         bc.secs,
                         bc.M);
            else
                addf_ref_oddL(it->second, op, x.cls == 3 ? oc[x.v] : oa[x.v], right ? 1.0 : -1.0, bc.secs, bc.M);
        }
        const bool a = x.cls < 2;
        const double mult = a ? 2.0 : (x.key[0] == x.key[1] && x.key[2] == x.key[3] ? 0.5 : 1.0);
        recipe.push_back({key, 0, &(a ? Xn.A : Xn.B).m.at(x.key), mult * x.w, false, false, false, kLegCode});
    }
    for (auto& [fk, O] : reduce_recipe(rules, recipe, dots, bn.secs, bn.M, comp_shell, &h.comp_forms))
        normal[fk.second] = std::move(O);
}

} // namespace

CompH build_comp(const RunContext& run,
                 const RenormBlock& Lb,
                 int c1,
                 const RenormBlock& Rb,
                 int c2,
                 const Integrals& ints,
                 int n_elec,
                 int two_sz,
                 bool sys_normal,
                 bool comp_shell,
                 const GpuBondCtx* ab_ctx,
                 bool device,
                 int one_leg,
                 std::array<GpuBondCtx*, 2> s_out) {
    const Distribution& dist = run.dist;
    if (one_leg < 0)
        one_leg = run.cfg.matvec_one_leg;
    // sys externals = env orbitals {c2}∪R; env externals = sys orbitals L∪{c1}.
    std::vector<int> sysExt = {c2};
    for (int o : Rb.e.orbs)
        sysExt.push_back(o);
    std::vector<int> envExt = Lb.e.orbs;
    envExt.push_back(c1);
    if (run.sym.spin_adapted()) {
        // The device forms the shells and the S' of both halves: owner-partial from the owned
        // sources, completed in slabs, this rank's keys downloaded. With the S split the S' is
        // formed once the other terms are known (their loads place the parts), the rows of this
        // rank's parts downloaded; on the host the S' reduced with the terms is cut to them.
        const bool forming = comp_shell && device && gpu_available();
        const int n_keys = n_one_channels(run.sym) * static_cast<int>(Lb.e.orbs.size() + Rb.e.orbs.size() + 2);
        const bool split_on = dist.s_split_on(n_keys, run.cfg);
        SU2Formed fs;
        if (forming) {
            fs.s = true;
            fs.ab_ctx = ab_ctx;
            if (!split_on) {
                CProfScope _s("build/compS-form-gpu");
                fs.s_sys =
                    comp_S_facs_su2_gpu_reduced(run, Lb, c1, ints, sysExt, /*sysSide=*/true, ab_ctx, {}, s_out[0]);
                fs.s_env =
                    comp_S_facs_su2_gpu_reduced(run, Rb, c2, ints, envExt, /*sysSide=*/false, ab_ctx, {}, s_out[1]);
            }
        }
        SU2SplitS split;
        if (split_on)
            split = [&](CompH& h, const TermList& post) {
                auto form_s = [&](const SPlacer& place_sys,
                                  const SPlacer& place_env,
                                  std::map<std::array<int, 2>, DotOp>& s_sys,
                                  std::map<std::array<int, 2>, DotOp>& s_env) {
                    CProfScope _s("build/compS-form-gpu");
                    s_sys = comp_S_facs_su2_gpu_reduced(run, Lb, c1, ints, sysExt, true, ab_ctx, place_sys);
                    s_env = comp_S_facs_su2_gpu_reduced(run, Rb, c2, ints, envExt, false, ab_ctx, place_env);
                };
                form_split_s_su2(h, post, form_s, forming, run);
            };
        CProfScope _t("build/su2-terms");
        return build_comp_su2(dist, Lb, c1, Rb, c2, ints, SZ{n_elec, two_sz}, sys_normal, forming, &fs, split, one_leg);
    }
    CompH h;
    h.target = SZ{n_elec, two_sz};
    // The normal families and H of both dot-extended blocks (sys_normal: the normal A,B on sys).
    {
        CProfScope _s("build/sys");
        h.sys = build_sys_dotblocks(run, Lb, c1, ints, /*with_factors=*/true, /*with_pairs=*/sys_normal);
    }
    {
        CProfScope _e("build/env");
        h.env = build_env_dotblocks(run, Rb, c2, ints, /*with_factors=*/true, /*with_pairs=*/!sys_normal);
    }
    // The complementary factor lists come from the recipes over the stored operators. comp_shell: the
    // formed factors are compact shells (structure + block diagonals) whose values the matvec executor
    // forms from comp_forms, which skips the host sums; else they are materialized on the host. The
    // forming reductions are emitted in both modes (the executors form the values either way).
    // The identity/parity operands they read live in h.keep.
    h.keep.push_back(std::make_shared<BSBlock>(bs_block(Lb)));
    h.keep.push_back(std::make_shared<BSBlock>(bs_block(Rb)));
    const BSBlock& bxL = *h.keep[0];
    const BSBlock& bxR = *h.keep[1];
    // Multi-rank comp-S. With comp_shell it is formed on the device (owner-partial):
    //   • device region (Distribution::s_completion: CUDA-aware transport or the COMPOP_S_DEVICE_REDUCE force flag):
    //     build_comp_S_facs_*_gpu_reduced forms owner-partial into a rank-uniform Δq device region
    //     and completes it with one gpu_allreduce_region (device-direct over NVLink under CUDA-aware
    //     MPI) → the returned S is already full; no host merge.
    //   • else: build_comp_S_facs_*_gpu forms owner-partial (rank-uniform via zero-weight + pad_facs)
    //     and the host compop_allreduce_bsops merge below completes it.
    // Otherwise (no shells, or a host bond) the host factor lists are owner-partial (zero weights for
    // the contributions another rank owns, same structure everywhere) and the host merge completes
    // them. The forming of comp-S from comp_forms runs at one rank only.
    const bool s_device = comp_shell && device;
    const Distribution::SCompletion s_done = dist.s_completion(s_device, run.cfg);
    // The S split: with it the comp-S is formed after the other terms, whose loads the parts fill.
    const bool split_on = dist.s_split_on(2 * static_cast<int>(h.sys.orbs.size() + h.env.orbs.size()), run.cfg);
    // The comp-S of both halves: formed and completed (with the S split, the rows of this rank's
    // parts only).
    auto form_comp_s = [&](const SPlacer& place_sys, const SPlacer& place_env) {
        if (dist.distributed() && s_device) {
            CProfScope _sf("build/compS-form-gpu");
            if (s_done == Distribution::SCompletion::DeviceRegion) {
                h.sys.S = build_comp_S_facs_sys_gpu_reduced(run, Lb, c1, ints, sysExt, ab_ctx, place_sys, s_out[0]);
                h.env.S = build_comp_S_facs_env_gpu_reduced(run, Rb, c2, ints, envExt, ab_ctx, place_env, s_out[1]);
                // the column path's buffers serve both halves, then go
                gpu_tagged_scratch_release(MemTag::ColRegion);
                gpu_tagged_scratch_release(MemTag::SrcSlices);
            }
            else {
                h.sys.S = build_comp_S_facs_sys_gpu(run, Lb, c1, ints, sysExt, ab_ctx);
                h.env.S = build_comp_S_facs_env_gpu(run, Rb, c2, ints, envExt, ab_ctx);
            }
        }
        else {
            CProfScope _csf("build/compS-form");
            auto* forms = dist.size() == 1 ? &h.comp_forms : nullptr;
            const bool s_shell = comp_shell && !dist.distributed();
            h.sys.S = comp_S_facs(run, Lb, c1, ints, sysExt, bxL, /*sysSide=*/true, s_shell, forms);
            h.env.S = comp_S_facs(run, Rb, c2, ints, envExt, bxR, /*sysSide=*/false, s_shell, forms);
        }
        // Host merge — completes the comp-S only when it is owner-partial on the host (owner-filtered
        // device forming at np>1 GPU without device-reduce, or the zero-weighted host materialization
        // for CPU np>1). The device-region path already completed it on the GPU.
        if (s_done == Distribution::SCompletion::HostMerge) {
            CProfScope _sm("build/compS-merge");
            std::vector<BlockSparseOp*> ops;
            auto collect = [&](auto& S) {
                for (auto& kv : S)
                    for (Fac& f : kv.second.facs)
                        ops.push_back(&f.block);
            };
            collect(h.sys.S);
            collect(h.env.S);
            dist.sum_ops_host(ops);
        }
    };
    if (!split_on)
        form_comp_s({}, {});
    // The one-leg regroup of the pair coupling. The cross terms of a complementary P_k/Q_k with one
    // summed index on the site and the other, l, in the complementary block are, per pair k, a formed
    // sum over l. With the regroup they leave P_k/Q_k: the complementary half keeps per (class, l,
    // u, v) the stored a_lu or a†_lu on its dot (a borrow), and the normal half forms the pair sum
    // Σ_k mult_k · w_k F_k over this rank's pairs of its block (F = A for P, B for Q; a diagonal
    // B·Q pair, hermitian, at half weight with its transpose), so the coupling applies one stored
    // operator per orbital and class instead of one formed sum per pair. The pairs on the normal
    // half's site keep their cross terms: their pair sums would each need a factor per site
    // operator. On where the pairs per rank outnumber four times the orbitals of the complementary
    // block, off for the matvec by cells (its rows are cut per pair); the same on every rank.
    const RenormBlock& Xn = sys_normal ? Lb : Rb;
    const RenormBlock& Xc = sys_normal ? Rb : Lb;
    const bool leg_on = [&] {
        if (dist.cells() || Xc.e.orbs.empty() || Xn.e.orbs.empty())
            return false;
        if (one_leg >= 0)
            return one_leg == 1;
        const long nso = 2L * static_cast<long>(Xn.e.orbs.size());
        return nso * (nso + 1) / 2 > 4L * dist.size() * static_cast<long>(Xc.e.orbs.size());
    }();
    PQLegs legs;
    legs.site = sys_normal ? c1 : c2;
    {
        CProfScope _cpqf("build/compPQ-form");
        // comp-P/Q live on the complementary side only: sys_normal ⇒ env carries P/Q, else sys does.
        // Above one rank only this rank's pairs (the 2-index µ-terms that read them are owner-sliced
        // by the same pair owner).
        PQLegs* lp = leg_on ? &legs : nullptr;
        CompPQFacs pq = sys_normal ? comp_PQ_facs(run, Rb, c2, ints, envExt, bxR, false, comp_shell, &h.comp_forms, lp)
                                   : comp_PQ_facs(run, Lb, c1, ints, sysExt, bxL, true, comp_shell, &h.comp_forms, lp);
        (sys_normal ? h.env.P : h.sys.P) = std::move(pq.P);
        (sys_normal ? h.env.Q : h.sys.Q) = std::move(pq.Q);
    }
    if (leg_on) {
        CProfScope _leg("build/one-leg");
        form_one_leg(run.sym, sys_normal, Lb, Rb, bxL, bxR, legs.terms, comp_shell, h);
    }
    CProfScope _asm("build/assembly"); // secs setup + the sys⊗env μ-term emission (to fn return)
    h.ML = h.sys.M;
    h.MR = h.env.M;
    // Sector ranges of the L block (qn_L(l) = sys.qn[l*4]) and R block (qn_R(r) = env.qn[r]) —
    // the bases the block-sparse O^L / O^R factors live on.
    std::vector<SZ> lq(h.ML), rq(h.MR);
    for (int l = 0; l < h.ML; ++l)
        lq[l] = h.sys.qn[l * 4];
    for (int r = 0; r < h.MR; ++r)
        rq[r] = h.env.qn[r];
    h.sysSecs = sector_ranges(lq);
    h.envSecs = sector_ranges(rq);

    // MPI µ-term ownership (HTerm::owner): 2-index terms follow their spin-orbital pair's owner
    // (Distribution::pair_owner — the same map that splits the P/Q forming and the grow); terms over
    // replicated operators (a†/S/H/site couplings) round-robin. Every rank builds the identical
    // µ list in the same order, so the assignment is identical everywhere (all 0 at 1 rank).
    int rrobin = 0;
    auto rr_owner = [&] { return dist.position_owner(rrobin++); };
    // The owner of a term over a formed P/Q of pair (mi, mj): its pair owner, or with the matvec by cells
    // every rank of the pair's grid row (each holds its column's rows of the P/Q).
    const int my_row = dist.grid().row_of(dist.rank());
    auto pq_term_owner = [&](int mi, int mj, int ow) {
        return dist.cells() && dist.key_row(mi, mj) == my_row ? dist.rank() : ow;
    };
    // The rows of this rank's cells of the P/Q operators of block X: those of its column in the bond's
    // cut of the block (Distribution::cell_cut), the same cut the forming restricted the formed
    // outputs to.
    std::map<const RenormBlock*, std::shared_ptr<const KeepRows>> cell_masks;
    auto pq_cell_mask = [&](const RenormBlock& X) {
        std::shared_ptr<const KeepRows>& m = cell_masks[&X];
        if (!m) {
            std::vector<int> rows(X.secs.size());
            for (std::size_t s = 0; s < rows.size(); ++s)
                rows[s] = X.secs[s].len;
            const CellCut cut = dist.cell_cut(rows);
            auto v = std::make_shared<KeepRows>();
            v->lo.assign(rows.size(), 0);
            v->hi.assign(rows.size(), 0);
            for (const RowRange& rr : cut[static_cast<std::size_t>(dist.grid().col_of(dist.rank()))]) {
                v->lo[static_cast<std::size_t>(rr.sector)] = rr.lo;
                v->hi[static_cast<std::size_t>(rr.sector)] = rr.hi;
            }
            m = std::move(v);
        }
        return m;
    };
    // A cells term over a P/Q of block X on side `side` (0 = L, 1 = R) applies its column's rows.
    auto mask_cells = [&](std::size_t n0, int mi, int mj, const RenormBlock& X, int side) {
        if (!dist.cells() || dist.key_row(mi, mj) != my_row)
            return;
        const auto mask = pq_cell_mask(X);
        for (std::size_t t = n0; t < h.terms.size(); ++t) {
            h.terms[t].keep_side = static_cast<signed char>(side);
            h.terms[t].keep = mask;
        }
    };
    // The cost key (HTerm::cost_key) of a pair-keyed (i·2+s, j·2+t) and of an S-keyed (i, s) term.
    auto pkey = [](int mi, int mj, int cls) { return static_cast<int>(compop_pair_index(mi, mj)) * 8 + cls; };
    auto skey = [](int i, int s, int cls) {
        return static_cast<int>(compop_pair_index(i * 2 + s, i * 2 + s)) * 8 + cls;
    };

    const DenseMatrix oPmu = make_site_operators().parity.to_dense(); // the oddL dot·oP fold

    // sys⊗env factor product → term. contract + optional h.c. Fac::ptr() is borrow-transparent:
    // a borrow-fac contributes the stored operator pointer — the plan's operand table has one slot
    // per host pointer, so every fac sharing a stored block uploads it once. A factor that is a
    // multiple of its block's identity (Fac::ident) enters as the identity, except on the side the
    // matvec by cells restricts to rows (masked: 0 = L, 1 = R) and on the L side of an odd h.c. term,
    // whose output parity rides on the L operand.
    auto emit = [&](const std::vector<Fac>& sf,
                    const std::vector<Fac>& ef,
                    double sign,
                    bool odd,
                    bool with_hc,
                    int owner,
                    int key,
                    int masked = -1) {
        for (const Fac& s : sf)
            for (const Fac& e : ef) {
                // oddL borrow: (src·PX) ⊗ dot ≡ odd flag + dot·oP (the c1-coupling identity).
                // The oP-folded dot lives in mu_dots (deque — stable addresses) so the fac's own
                // dot stays pure for the factor projection.
                const bool q_odd = odd != s.oddL;
                const DenseMatrix* sd = &s.dot;
                if (s.oddL) {
                    h.mu_dots.push_back(matmul(s.dot, oPmu));
                    sd = &h.mu_dots.back();
                }
                const bool idR = e.ident && masked != 1;
                for (const bool hc : {false, true}) {
                    if (hc && !with_hc)
                        break;
                    const bool idL = s.ident && !s.oddL && masked != 0 && !(hc && q_odd);
                    const double c = sign * (idL ? s.ident_w : s.coeff) * (idR ? e.ident_w : e.coeff);
                    h.terms.push_back(
                        u1_term(idL ? nullptr : s.ptr(), sd, &e.dot, idR ? nullptr : e.ptr(), c, hc, q_odd, owner));
                    h.terms.back().cost_key = key;
                }
            }
    };

    // H^S ⊗ 1  and  1 ⊗ H^E (one side identity → null operators)
    for (const Fac& s : h.sys.H.facs) {
        const bool id = s.ident && !s.oddL;
        h.terms.push_back(u1_term(id ? nullptr : s.ptr(),
                                  &s.dot,
                                  nullptr,
                                  nullptr,
                                  id ? s.ident_w : s.coeff,
                                  false,
                                  false,
                                  rr_owner()));
        h.terms.back().cost_key = (rrobin - 1) * 8 + 4;
    }
    for (const Fac& e : h.env.H.facs) {
        h.terms.push_back(u1_term(nullptr,
                                  nullptr,
                                  &e.dot,
                                  e.ident ? nullptr : e.ptr(),
                                  e.ident ? e.ident_w : e.coeff,
                                  false,
                                  false,
                                  rr_owner()));
        h.terms.back().cost_key = (rrobin - 1) * 8 + 4;
    }

    // Lb↔c1 internal coupling (1-index a†·S and S·a†, 2-index A·comp_P and B·comp_Q) as terms of
    // its own: the H factor list of the matvec build leaves it out (build_sys_dotblocks). Every O^L
    // reuses one of Lb's stored operators (cre/S/A/B) — disk-streamable, never a copy/transpose/
    // parity-scaled block. The per-bond work is only the 4×4 c1 dots (owned by h.mu_dots) + flags:
    // the bs_transpose partner of the folded H is the hc=true term (apply transposes O^L and O^C1);
    // the sys JW parity the folded H has in the block (·PX) is carried by odd=true + the dot's oP
    // column-scale (odd negates (l,c1) by (-1)^{N_L+N_c1}; dot·oP adds (-1)^{N_c1} ⇒ net (-1)^{N_L}
    // = the PX block-scale). A·P/B·Q are even (odd=false). Same total operator as the folded H.
    // The 2-index internal coupling of a block X with its dot d (A·P and B·Q over X's pairs below)
    // equals, term class by term class, the complementary form over the dot's pairs — X's own
    // P^X_pq/Q^X_pq for the dot's spin-orbitals (p, q) times the dot's A^d_pq = a†_p a†_q /
    // B^d_pq = a†_p a_q, with the same ×2 / h.c. rules as the 2-index family. On the
    // complementary side the block carries exactly those operators (formed for every external,
    // the dot included), so the coupling then reads them instead of X's normal A/B — the matvec
    // needs no normal pair operator of the complementary block at all, only 4 terms instead of
    // one per pair of X. The test is on the canonical keys, present on every rank (foreign ones
    // empty), so the choice is rank-uniform.
    auto has_dot_pq = [](const RenormBlock& X, int d) {
        if (X.e.orbs.empty() || !X.P.m.count({d, d, 0, 1}))
            return false;
        for (int s = 0; s < 2; ++s)
            for (int t = s; t < 2; ++t)
                if (!X.Q.m.count({d, d, s, t}))
                    return false;
        return true;
    };
    auto emit_dot_comp = [&](const RenormBlock& X, int d, const ExplicitBlock& dp, bool sys) {
        for (int s = 0; s < 2; ++s)
            for (int t = s; t < 2; ++t) {
                const std::array<int, 4> k{d, d, s, t};
                const int mi = d * 2 + s, mj = d * 2 + t;
                const int ow = pq_term_owner(mi, mj, dist.pair_owner(mi, mj));
                auto quad = [&](const BlockSparseOp* O, const DenseMatrix* D, double c, bool hc) {
                    h.terms.push_back(sys ? u1_term(O, D, nullptr, nullptr, c, hc, false, ow)
                                          : u1_term(nullptr, nullptr, D, O, c, hc, false, ow));
                    h.terms.back().cost_key = pkey(mi, mj, 2);
                    mask_cells(h.terms.size() - 1, mi, mj, X, sys ? 0 : 1);
                };
                if (mi < mj) { // A·P: ×2 + h.c.
                    h.mu_dots.push_back(matmul(dp.cre[0][s], dp.cre[0][t]));
                    const DenseMatrix* Ad = &h.mu_dots.back();
                    quad(&X.P.m.at(k), Ad, 2.0, false);
                    quad(&X.P.m.at(k), Ad, 2.0, true);
                }
                h.mu_dots.push_back(matmul(dp.cre[0][s], dp.des[0][t])); // B·Q: h.c. off the diagonal
                const DenseMatrix* Bd = &h.mu_dots.back();
                quad(&X.Q.m.at(k), Bd, 1.0, false);
                if (mi < mj)
                    quad(&X.Q.m.at(k), Bd, 1.0, true);
            }
    };
    const bool sys_dot_comp = !sys_normal && has_dot_pq(Lb, c1);
    const bool env_dot_comp = sys_normal && has_dot_pq(Rb, c2);
    {
        const ExplicitBlock dpc1 = build_explicit_block({c1});
        const DenseMatrix oP = make_site_operators().parity.to_dense();
        // a†_i^Lb · S^c1  (i ∈ Lb): OL = raw Lb.cre[a], OC1 = comp_S·oP, odd=true (+ hc partner)
        for (int a = 0; a < static_cast<int>(Lb.e.orbs.size()); ++a)
            for (int s = 0; s < 2; ++s) {
                const BlockSparseOp* cre = &Lb.cre[a][s];
                h.mu_dots.push_back(matmul(comp_S(dpc1, ints, Lb.e.orbs[a], s), oP));
                const DenseMatrix* d = &h.mu_dots.back();
                const int ow = dist.s_key_owner(Lb.e.orbs[a], s); // keyed: reads stored cre(a,s)
                h.terms.push_back(u1_term(cre, d, nullptr, nullptr, 1.0, false, true, ow));
                h.terms.back().cost_key = skey(Lb.e.orbs[a], s, 3);
                h.terms.push_back(u1_term(cre, d, nullptr, nullptr, 1.0, true, true, ow));
                h.terms.back().cost_key = skey(Lb.e.orbs[a], s, 3);
            }
        // S^Lb · a†^c1  (the S_p term, coeff −1): OL = raw Lb.S[c1], OC1 = a†_c1·oP, odd=true.
        // Keyed owner (not round-robin): the term reads the stored S(c1,s) values, so it must sit
        // on the rank that owns that store — the alignment a distributed S depends on.
        for (int s = 0; s < 2; ++s) {
            const BlockSparseOp* S = &Lb.S.m.at({c1, s});
            h.mu_dots.push_back(matmul(dpc1.cre[0][s], oP));
            const DenseMatrix* d = &h.mu_dots.back();
            const int ow = dist.s_key_owner(c1, s);
            h.terms.push_back(u1_term(S, d, nullptr, nullptr, -1.0, false, true, ow));
            h.terms.back().cost_key = skey(c1, s, 3);
            h.terms.push_back(u1_term(S, d, nullptr, nullptr, -1.0, true, true, ow));
            h.terms.back().cost_key = skey(c1, s, 3);
        }
        if (sys_dot_comp)
            emit_dot_comp(Lb, c1, dpc1, /*sys=*/true);
        // A^Lb · comp_P^c1  and  B^Lb · comp_Q^c1  (even, odd=false; A·P h.c. via hc=true).
        // Base-only storage (KY09 §III.A), mirroring the 2-index family emission below: the (q,p)
        // term of the full ordered sum equals the (p,q) one for A·P (A_qp=−A_pq and P^c1_qp=−P^c1_pq
        // ⇒ ×2) and its h.c. for B·Q (B_qp=B_pq^T, Q^c1_qp=Q^c1_pq^T ⇒ the hc=true term). Diagonal μ:
        // A_ii^{ss}=0 (skip); B_ii^{ss}·Q_ii^{ss} appears once (self-hermitian, no hc entry).
        for (int gi : sys_dot_comp ? std::vector<int>{} : Lb.e.orbs)
            for (int gj : Lb.e.orbs)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const int mi = gi * 2 + s, mj = gj * 2 + t;
                        if (mi > mj)
                            continue; // canonical half only
                        const std::array<int, 4> k{gi, gj, s, t};
                        const int ow = dist.pair_owner(mi, mj);
                        if (mi < mj) {
                            const BlockSparseOp* A = &Lb.A.m.at(k);
                            h.mu_dots.push_back(comp_P(dpc1, ints, gi, gj, s, t));
                            const DenseMatrix* Pd = &h.mu_dots.back();
                            h.terms.push_back(u1_term(A, Pd, nullptr, nullptr, 2.0, false, false, ow));
                            h.terms.back().cost_key = pkey(mi, mj, 2);
                            h.terms.push_back(u1_term(A, Pd, nullptr, nullptr, 2.0, true, false, ow));
                            h.terms.back().cost_key = pkey(mi, mj, 2);
                        }
                        const BlockSparseOp* B = &Lb.B.m.at(k);
                        h.mu_dots.push_back(comp_Q(dpc1, ints, gi, gj, s, t));
                        const DenseMatrix* Qd = &h.mu_dots.back();
                        h.terms.push_back(u1_term(B, Qd, nullptr, nullptr, 1.0, false, false, ow));
                        h.terms.back().cost_key = pkey(mi, mj, 2);
                        if (mi < mj) {
                            h.terms.push_back(u1_term(B, Qd, nullptr, nullptr, 1.0, true, false, ow));
                            h.terms.back().cost_key = pkey(mi, mj, 2);
                        }
                    }
    }
    // env mirror: c2↔Rb internal coupling. O^R reuses Rb's stored cre/S/A/B (disk-streamable); env is
    // dot-most-significant so the parity sits in the dot (oP·comp_S / a†·oP) ⇒ odd=false; hc=true is
    // the transpose partner. Mirrors the build_env_dotblocks fold.
    {
        const ExplicitBlock dpc2 = build_explicit_block({c2});
        const DenseMatrix oP = make_site_operators().parity.to_dense();
        for (int a = 0; a < static_cast<int>(Rb.e.orbs.size()); ++a)
            for (int s = 0; s < 2; ++s) {
                const BlockSparseOp* cre = &Rb.cre[a][s];
                h.mu_dots.push_back(matmul(oP, comp_S(dpc2, ints, Rb.e.orbs[a], s)));
                const DenseMatrix* d = &h.mu_dots.back();
                const int ow = dist.s_key_owner(Rb.e.orbs[a], s); // keyed: reads stored cre(a,s)
                h.terms.push_back(u1_term(nullptr, nullptr, d, cre, 1.0, false, false, ow));
                h.terms.back().cost_key = skey(Rb.e.orbs[a], s, 3);
                h.terms.push_back(u1_term(nullptr, nullptr, d, cre, 1.0, true, false, ow));
                h.terms.back().cost_key = skey(Rb.e.orbs[a], s, 3);
            }
        for (int s = 0; s < 2; ++s) { // keyed owner — see the sys S(c1) coupling above
            const BlockSparseOp* S = &Rb.S.m.at({c2, s});
            h.mu_dots.push_back(matmul(dpc2.cre[0][s], oP));
            const DenseMatrix* d = &h.mu_dots.back();
            const int ow = dist.s_key_owner(c2, s);
            h.terms.push_back(u1_term(nullptr, nullptr, d, S, 1.0, false, false, ow));
            h.terms.back().cost_key = skey(c2, s, 3);
            h.terms.push_back(u1_term(nullptr, nullptr, d, S, 1.0, true, false, ow));
            h.terms.back().cost_key = skey(c2, s, 3);
        }
        if (env_dot_comp)
            emit_dot_comp(Rb, c2, dpc2, /*sys=*/false);
        // Base-only storage (KY09 §III.A): see the sys coupling above (×2 for A·P, hc partner for B·Q).
        for (int gi : env_dot_comp ? std::vector<int>{} : Rb.e.orbs)
            for (int gj : Rb.e.orbs)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const int mi = gi * 2 + s, mj = gj * 2 + t;
                        if (mi > mj)
                            continue; // canonical half only
                        const std::array<int, 4> k{gi, gj, s, t};
                        const int ow = dist.pair_owner(mi, mj);
                        if (mi < mj) {
                            const BlockSparseOp* A = &Rb.A.m.at(k);
                            h.mu_dots.push_back(comp_P(dpc2, ints, gi, gj, s, t));
                            const DenseMatrix* Pd = &h.mu_dots.back();
                            h.terms.push_back(u1_term(nullptr, nullptr, Pd, A, 2.0, false, false, ow));
                            h.terms.back().cost_key = pkey(mi, mj, 2);
                            h.terms.push_back(u1_term(nullptr, nullptr, Pd, A, 2.0, true, false, ow));
                            h.terms.back().cost_key = pkey(mi, mj, 2);
                        }
                        const BlockSparseOp* B = &Rb.B.m.at(k);
                        h.mu_dots.push_back(comp_Q(dpc2, ints, gi, gj, s, t));
                        const DenseMatrix* Qd = &h.mu_dots.back();
                        h.terms.push_back(u1_term(nullptr, nullptr, Qd, B, 1.0, false, false, ow));
                        h.terms.back().cost_key = pkey(mi, mj, 2);
                        if (mi < mj) {
                            h.terms.push_back(u1_term(nullptr, nullptr, Qd, B, 1.0, true, false, ow));
                            h.terms.back().cost_key = pkey(mi, mj, 2);
                        }
                    }
    }
    // a†_i^S · S_i^E + h.c.   (i ∈ sys). Keyed owner (Distribution::s_key_owner, not round-robin): the
    // owner is the only rank whose term slice reads S(i,s) values, and the same function drives
    // comp_S_region_reduce's owned-only download/unpack — a foreign rank's S(i,s) stays an empty
    // (value-less) DotOp there, so its emit produces no terms: each rank's µ list carries the
    // shared terms plus exactly its S-coupling terms. That is precisely the owner slice the plan
    // would have cut — collectives never key on the µ list (σ/diag are element-wise allreduces).
    // With the S split a rank's S(i,s) holds the rows of its parts, and its terms are its own
    // (owner this rank).
    auto emit_s = [&]() {
        emit_s_terms(run.sym, h.sys.orbs, h.env.orbs, [&](bool sys_cre, int i, int s, double sign) {
            const int ow = split_on ? dist.rank() : dist.s_key_owner(i, s);
            if (sys_cre)
                emit(h.sys.cre.at({i, s}).facs, h.env.S.at({i, s}).facs, sign, true, true, ow, skey(i, s, 1));
            else
                emit(h.sys.S.at({i, s}).facs, h.env.cre.at({i, s}).facs, sign, true, true, ow, skey(i, s, 1));
        });
    };
    // 2-index family (dynamic NC/CN): the normal A,B on the shorter half, the complementary P,Q on the
    // other, indexed by the normal half's orbitals. Base-only storage (KY09 §III.A): only the canonical
    // half (μ=2·orb+spin) of A,B,P,Q is built; the (q,p) partner of each ordered (p,q) term is the
    // (p,q) one (A⊗P: A_qp=−A_pq and P_qp=−P_pq ⇒ ×2) or its h.c. (B⊗Q), SymmetryRules::pair_terms.
    auto emit_two_index = [&]() {
        emit_pair_terms(run.sym,
                        sys_normal ? h.sys.orbs : h.env.orbs,
                        dist,
                        [&](const std::array<int, 4>& k, Fam f, double mult, bool hc, int ow, int mi, int mj) {
                            const bool a = f == Fam::A;
                            const std::size_t n0 = h.terms.size();
                            const std::vector<Fac>& sf =
                                sys_normal ? (a ? h.sys.A : h.sys.B).at(k).facs : (a ? h.sys.P : h.sys.Q).at(k).facs;
                            const std::vector<Fac>& ef =
                                sys_normal ? (a ? h.env.P : h.env.Q).at(k).facs : (a ? h.env.A : h.env.B).at(k).facs;
                            emit(sf,
                                 ef,
                                 mult,
                                 false,
                                 hc,
                                 pq_term_owner(mi, mj, ow),
                                 pkey(mi, mj, 0),
                                 dist.cells() ? (sys_normal ? 1 : 0) : -1);
                            // this rank's share: the rows of its column of the P/Q side's operators
                            mask_cells(n0, mi, mj, sys_normal ? Rb : Lb, sys_normal ? 1 : 0);
                        });
        // the one-leg terms of this rank's pairs, per (l, class, u, v), with their transpose
        for (const auto& [key, C] : sys_normal ? h.env.leg : h.sys.leg) {
            const DotOp& N = (sys_normal ? h.sys.leg : h.env.leg).at(key);
            emit(sys_normal ? N.facs : C.facs,
                 sys_normal ? C.facs : N.facs,
                 1.0,
                 false,
                 true,
                 dist.rank(),
                 key[0] * 8 + 5);
        }
    };

    if (!split_on) {
        emit_s();
        emit_two_index();
    }
    else {
        // The other terms first (the two-index family set aside to keep the term order), the comp-S
        // split over their loads, then the S couplings.
        const std::size_t n_pre = h.terms.size();
        emit_two_index();
        TermList post(h.terms.begin() + static_cast<std::ptrdiff_t>(n_pre), h.terms.end());
        h.terms.resize(n_pre);
        form_split_s(h, post, form_comp_s, s_device && s_done == Distribution::SCompletion::DeviceRegion, run);
        emit_s();
        h.terms.insert(h.terms.end(), post.begin(), post.end());
    }

    tag_operands(run, h, Lb, Rb);
    return h;
}

} // namespace compop
