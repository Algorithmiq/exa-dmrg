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
#include <cstdlib>
#include <map>

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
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
        f.block = std::move(b);
        f.src = nullptr;
        kept.push_back(std::move(f));
    }
    facs = std::move(kept);
}

using FacMap = std::map<std::array<int, 2>, const std::vector<Fac>*>;

// The placer of one half's comp-S keys from the region layout: one shape-only factor per dot id
// (its ranks set in SU(2)), handed to place(side, factors).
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
                    f.dot = dots[static_cast<std::size_t>(sl.did)];
                    if (!ranks.empty()) {
                        const std::array<int, 3>& r = ranks[static_cast<std::size_t>(sl.did)];
                        f.two_k_src = r[0];
                        f.two_k_dot = r[1];
                        f.two_k_out = r[2];
                    }
                }
                f.block.bra.push_back(sl.ob);
                f.block.ket.push_back(sl.ok);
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

// Every rank's GEMM flops of its own terms among h.terms and post (cost(term)), costed in parallel and
// summed in a fixed order so that the placement does not move from run to run; one all-gather.
template <class Cost>
std::vector<double> rank_loads(const CompH& h, const TermList& post, const Distribution& dist, const Cost& tc) {
    std::vector<const HTerm*> mine;
    for (const TermList* tl : {static_cast<const TermList*>(&h.terms), &post})
        for (const HTerm& t : *tl)
            if (t.owner == dist.rank())
                mine.push_back(&t);
    std::vector<double> fl(mine.size(), 0.0);
#pragma omp parallel for schedule(dynamic, 16)
    for (long k = 0; k < static_cast<long>(mine.size()); ++k)
        fl[static_cast<std::size_t>(k)] = tc.flops(*mine[static_cast<std::size_t>(k)]);
    double own = 0.0;
    for (double x : fl)
        own += x;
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
    std::vector<double> load = rank_loads(h, post, dist, tc);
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
        // one key per thread, its rows summed in a fixed order
#pragma omp parallel for schedule(dynamic, 1)
        for (long k = 0; k < static_cast<long>(keys.size()); ++k) {
            const auto& [key, facs] = keys[static_cast<std::size_t>(k)];
            const std::vector<Fac>& cre = (s_left ? h.env.cre : h.sys.cre).at(*key).facs;
            std::vector<double>& rows = *out[static_cast<std::size_t>(k)];
            rows.assign((s_left ? h.sysSecs : h.envSecs).size(), 0.0);
            for (const Fac& a : *facs)
                for (const Fac& b : cre)
                    for (const bool hc : {false, true}) {
                        HTerm t = s_left ? u1_term(a.ptr(), &a.dot, &b.dot, b.ptr(), 1.0, hc, true, 0)
                                         : u1_term(b.ptr(), &b.dot, &a.dot, a.ptr(), 1.0, hc, true, 0);
                        tc.s_rows(t, s_left, rows);
                    }
        }
        sp[side] = dist.s_split(c, run.cfg, &load, by_host);
        return &sp[side];
    };
    if (region) {
        form(shape_placer(place, 0), shape_placer(place, 1));
        h.s_parts = {sp[0], sp[1]};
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
    h.s_parts = {sp[0], sp[1]};
}

// The S split of an SU(2) bond, as form_split_s over the SU(2) costs: the S' keys {i, 0}, each against
// the cre of orbital i on the other half. region: form_s(place_sys, place_env) forms the S' of both
// halves on the device region with the placers and returns them; otherwise the S' that
// build_comp_su2 reduced on the host is cut to the parts.
template <class FormS>
void form_split_s_su2(CompH& h, const TermList& post, FormS&& form_s, bool region, const RunContext& run) {
    const Distribution& dist = run.dist;
    CProfScope _sp("build/compS-split");
    const SU2TermCost tc(run.sym, h);
    std::vector<double> load = rank_loads(h, post, dist, tc);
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
        // one key per thread, its rows summed in a fixed order
#pragma omp parallel for schedule(dynamic, 1)
        for (long k = 0; k < static_cast<long>(keys.size()); ++k) {
            const auto& [key, facs] = keys[static_cast<std::size_t>(k)];
            std::vector<double>& rows = *out[static_cast<std::size_t>(k)];
            rows.assign((s_left ? h.sysSecs : h.envSecs).size(), 0.0);
            const auto ci = cre_of.find({(*key)[0], 0});
            if (ci == cre_of.end())
                continue;
            for (const Fac& a : *facs)
                for (const Fac& b : ci->second.facs)
                    for (const bool hc : {false, true}) {
                        HTerm t = s_left ? su2_cross_term(a, b, 1.0, true, 0) : su2_cross_term(b, a, 1.0, true, 0);
                        t.hc = hc;
                        tc.s_rows(t, s_left, rows);
                    }
        }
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
                 const PanelStore& panels) {
    const Distribution& dist = run.dist;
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
            if (!split_on) {
                CProfScope _s("build/compS-form-gpu");
                fs.s_sys = comp_S_facs_su2_gpu_reduced(run, Lb, c1, ints, sysExt, /*sysSide=*/true, ab_ctx);
                fs.s_env = comp_S_facs_su2_gpu_reduced(run, Rb, c2, ints, envExt, /*sysSide=*/false, ab_ctx);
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
        return build_comp_su2(dist, Lb, c1, Rb, c2, ints, SZ{n_elec, two_sz}, sys_normal, forming, &fs, split);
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
    // A block that holds its S by rows (s_rows) hands its rows to the comp-S forming of the device region.
    if ((!Lb.s_rows.empty() || !Rb.s_rows.empty() || !Lb.s_tiles.empty() || !Rb.s_tiles.empty())
        && !(dist.distributed() && s_device && s_done == Distribution::SCompletion::DeviceRegion))
        throw std::runtime_error("s_rows: the S held by rows needs the comp-S formed and completed on the device");
    // With the store's one-index and H panels (PanelStore::slot_keys) every comp-S key goes whole to the
    // ranks of its slot (slot_s_parts), formed after the other terms, in place of its owner or the S
    // split.
    const bool slot_keys = dist.cells() && dist.box_shape().on() && panels.slot_keys();
    const bool split_on =
        !slot_keys && dist.s_split_on(2 * static_cast<int>(h.sys.orbs.size() + h.env.orbs.size()), run.cfg);
    // The comp-S of both halves: formed and completed (with the S split, the rows of this rank's
    // parts only).
    auto form_comp_s = [&](const SPlacer& place_sys, const SPlacer& place_env) {
        if (dist.distributed() && s_device) {
            CProfScope _sf("build/compS-form-gpu");
            if (s_done == Distribution::SCompletion::DeviceRegion) {
                h.sys.S = build_comp_S_facs_sys_gpu_reduced(run, Lb, c1, ints, sysExt, ab_ctx, place_sys);
                h.env.S = build_comp_S_facs_env_gpu_reduced(run, Rb, c2, ints, envExt, ab_ctx, place_env);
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
    if (!split_on && !slot_keys)
        form_comp_s({}, {});
    h.s_region = dist.distributed() && s_device && s_done == Distribution::SCompletion::DeviceRegion;
    {
        CProfScope _cpqf("build/compPQ-form");
        // comp-P/Q live on the complementary side only: sys_normal ⇒ env carries P/Q, else sys does.
        // Above one rank only this rank's pairs (the 2-index µ-terms that read them are owner-sliced
        // by the same pair owner).
        if (sys_normal) {
            CompPQFacs pq = comp_PQ_facs(run, Rb, c2, ints, envExt, bxR, /*sysSide=*/false, comp_shell, &h.comp_forms);
            h.env.P = std::move(pq.P);
            h.env.Q = std::move(pq.Q);
        }
        else {
            CompPQFacs pq = comp_PQ_facs(run, Lb, c1, ints, sysExt, bxL, /*sysSide=*/true, comp_shell, &h.comp_forms);
            h.sys.P = std::move(pq.P);
            h.sys.Q = std::move(pq.Q);
        }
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
    const int my_row = dist.grid().row_of(dist.rank()), my_col = dist.grid().col_of(dist.rank());
    // The row boxes (Distribution::box_shape): the slot of a pair key inside its row, and this rank's
    // panel of the normal side's index (its rows of every sector of that side).
    const BoxShape& box = dist.box_shape();
    const bool boxes = dist.cells() && box.on();
    const int n_side = sys_normal ? 0 : 1;
    // The slots of the bond's keys (slot_of_key): the pair keys of a row in pair order dealt to its slots
    // in turn, then its one-index keys and H. The bond's box gives every slot of a row with pair keys a
    // key (BondOps chooses it by bond_box over the same rows). With the store's one-index and H panels
    // (PanelStore::slot_keys) their terms go on their slots too, boxed; else on their owners, whole.
    SlotTable slots;
    if (boxes) {
        std::vector<int> one_orbs = h.sys.orbs;
        one_orbs.insert(one_orbs.end(), h.env.orbs.begin(), h.env.orbs.end());
        slots = slot_of_key(dist,
                            run.sym,
                            sys_normal ? h.sys.orbs : h.env.orbs,
                            sys_normal ? c2 : c1,
                            std::move(one_orbs),
                            box.p);
    }
    auto pair_slot = [&](int mi, int mj) { return slots.of_pair(dist, mi, mj).slot; };
    std::shared_ptr<KeepRows> k_panel;
    if (boxes)
        k_panel = box_panel(sys_normal ? h.sysSecs : h.envSecs, box.k_of(my_col), box.k);
    // In a row box a key of this row in another slot belongs to that slot's ranks, never to this one,
    // even when this rank stores it.
    auto pq_term_owner = [&](int mi, int mj, int ow) {
        if (!dist.cells() || dist.key_row(mi, mj) != my_row)
            return ow;
        if (!boxes)
            return dist.rank();
        const int slot = pair_slot(mi, mj);
        return slot == box.slot_of(my_col) ? dist.rank() : dist.grid().at(my_row, slot);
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
    // In a row box it also contracts or writes only the rank's panel of the normal side: the
    // columns of the normal operator (a plain term's input, its adjoint's output). An adjoint term
    // contracts the panel's rows of the normal operator instead when the complementary side has one
    // panel (the whole complementary operator on every rank: it writes whole complementary sectors)
    // or when the store holds the complementary side's column panels (it writes their columns).
    auto box_term = [&](HTerm& t, const std::shared_ptr<const KeepRows>& mask, int side) {
        t.keep_side = static_cast<signed char>(side);
        t.keep = mask;
        if (!boxes)
            return;
        if (t.hc && (box.j == 1 || panels.column_panels(side))) {
            t.keep_side = static_cast<signed char>(n_side);
            t.keep = k_panel;
            if (box.j > 1) {
                t.cols_side = static_cast<signed char>(side);
                t.cols = mask;
            }
            return;
        }
        t.cols_side = static_cast<signed char>(n_side);
        t.cols = k_panel;
    };
    // With two halves (box.h = 2) a term of this rank goes to the half of its kind at the same panels and
    // slot: a term to half 0, an adjoint to half 1.
    auto to_half = [&](HTerm& t) {
        if (!boxes || box.h < 2 || t.owner != dist.rank())
            return;
        const int half = t.hc ? 1 : 0;
        if (box.h_of(my_col) != half)
            t.owner = dist.grid().at(my_row, box.col_in_half(my_col, half));
    };
    auto mask_cells = [&](std::size_t n0, int mi, int mj, const RenormBlock& X, int side) {
        if (!dist.cells() || dist.key_row(mi, mj) != my_row)
            return;
        const auto mask = pq_cell_mask(X);
        for (std::size_t t = n0; t < h.terms.size(); ++t) {
            box_term(h.terms[t], mask, side);
            to_half(h.terms[t]);
        }
    };
    // In a row box the terms [n0, end) on the grid row and slot `at`: applied by that slot's ranks in
    // their boxes.
    auto box_at = [&](std::size_t n0, const SlotTable::At& at) {
        const bool mine = at.row == my_row && box.slot_of(my_col) == at.slot;
        const RenormBlock& X = sys_normal ? Rb : Lb;
        for (std::size_t t = n0; t < h.terms.size(); ++t) {
            h.terms[t].owner = mine ? dist.rank() : dist.grid().at(at.row, at.slot);
            if (mine) {
                box_term(h.terms[t], pq_cell_mask(X), sys_normal ? 1 : 0);
                to_half(h.terms[t]);
            }
        }
    };
    // In a row box an H term: on the slot of its half's H (slot_keys), else by a running index onto a
    // grid row and a slot (the operators on every rank).
    long boxed = 0;
    auto box_owner = [&](std::size_t n0, const SlotTable::At& h_at) {
        if (!boxes)
            return;
        if (slot_keys) {
            box_at(n0, h_at);
            return;
        }
        const long q = boxed++;
        box_at(n0, {static_cast<int>(q % dist.grid().rows), static_cast<int>((q / dist.grid().rows) % box.p)});
    };
    // A one-index term (key (i, s)) on its slot, boxed, with the store's one-index panels; else keyed to
    // its owner `ow`, whole.
    auto one_owner = [&](std::size_t n0, int i, int s, int ow) {
        if (!slot_keys) {
            for (std::size_t t = n0; t < h.terms.size(); ++t)
                h.terms[t].owner = ow;
            return;
        }
        box_at(n0, slots.of_one(i, s));
    };
    // A key (c, s) of block X held by row tiles (RenormBlock::s_tiles): the rows of each of X's sectors this
    // rank holds, an empty mask (no sectors) when it holds none; null when the key is not held by tiles.
    auto tile_rows = [&](const RenormBlock& X, int c, int s) -> std::shared_ptr<const KeepRows> {
        const auto it = X.s_tiles.find({c, s});
        if (it == X.s_tiles.end())
            return nullptr;
        auto m = std::make_shared<KeepRows>();
        bool any = false;
        for (const SecRange& sec : X.secs) {
            const auto [lo, hi] = it->second.rows_of(dist.rank(), sec);
            m->lo.push_back(lo);
            m->hi.push_back(std::max(lo, hi));
            any = any || hi > lo;
        }
        if (!any)
            *m = KeepRows{};
        return m;
    };
    // The cost key (HTerm::cost_key) of a pair-keyed (i·2+s, j·2+t) and of an S-keyed (i, s) term.
    auto pkey = [](int mi, int mj, int cls) { return static_cast<int>(compop_pair_index(mi, mj)) * 8 + cls; };
    auto skey = [](int i, int s, int cls) {
        return static_cast<int>(compop_pair_index(i * 2 + s, i * 2 + s)) * 8 + cls;
    };

    const DenseMatrix oPmu = make_site_operators().parity.to_dense(); // the oddL dot·oP fold

    // sys⊗env factor product → term. contract + optional h.c. Fac::ptr() is borrow-transparent:
    // a borrow-fac contributes the stored operator pointer — the plan's operand table has one slot
    // per host pointer, so every fac sharing a stored block uploads it once.
    auto emit = [&](const std::vector<Fac>& sf,
                    const std::vector<Fac>& ef,
                    double sign,
                    bool odd,
                    bool with_hc,
                    int owner,
                    int key) {
        for (const Fac& s : sf)
            for (const Fac& e : ef) {
                const double c = sign * s.coeff * e.coeff;
                // oddL borrow: (src·PX) ⊗ dot ≡ odd flag + dot·oP (the c1-coupling identity).
                // The oP-folded dot lives in mu_dots (deque — stable addresses) so the fac's own
                // dot stays pure for the factor projection.
                const bool q_odd = odd != s.oddL;
                const DenseMatrix* sd = &s.dot;
                if (s.oddL) {
                    h.mu_dots.push_back(matmul(s.dot, oPmu));
                    sd = &h.mu_dots.back();
                }
                h.terms.push_back(u1_term(s.ptr(), sd, &e.dot, e.ptr(), c, false, q_odd, owner));
                h.terms.back().cost_key = key;
                if (with_hc) {
                    h.terms.push_back(u1_term(s.ptr(), sd, &e.dot, e.ptr(), c, true, q_odd, owner));
                    h.terms.back().cost_key = key;
                }
            }
    };

    // H^S ⊗ 1  and  1 ⊗ H^E (one side identity → null operators)
    for (const Fac& s : h.sys.H.facs) {
        h.terms.push_back(u1_term(s.ptr(), &s.dot, nullptr, nullptr, s.coeff, false, false, rr_owner()));
        h.terms.back().cost_key = (rrobin - 1) * 8 + 4;
        box_owner(h.terms.size() - 1, sys_normal ? slots.h_normal : slots.h_comp);
    }
    for (const Fac& e : h.env.H.facs) {
        h.terms.push_back(u1_term(nullptr, nullptr, &e.dot, e.ptr(), e.coeff, false, false, rr_owner()));
        h.terms.back().cost_key = (rrobin - 1) * 8 + 4;
        box_owner(h.terms.size() - 1, sys_normal ? slots.h_comp : slots.h_normal);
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
                const std::size_t n0 = h.terms.size();
                h.terms.push_back(u1_term(cre, d, nullptr, nullptr, 1.0, false, true, ow));
                h.terms.back().cost_key = skey(Lb.e.orbs[a], s, 3);
                h.terms.push_back(u1_term(cre, d, nullptr, nullptr, 1.0, true, true, ow));
                h.terms.back().cost_key = skey(Lb.e.orbs[a], s, 3);
                one_owner(n0, Lb.e.orbs[a], s, ow);
            }
        // S^Lb · a†^c1  (the S_p term, coeff −1): OL = raw Lb.S[c1], OC1 = a†_c1·oP, odd=true.
        // Keyed owner (not round-robin): the term reads the stored S(c1,s) values, so it must sit
        // on the rank that owns that store — the alignment a distributed S depends on.
        for (int s = 0; s < 2; ++s) {
            const BlockSparseOp* S = &Lb.S.m.at({c1, s});
            // S held by row tiles: the rows of this rank's tile, or no term; with the store's one-index panels
            // the key's slot applies it boxed, from the panels of S gathered from the tiles
            const std::shared_ptr<const KeepRows> tile = tile_rows(Lb, c1, s);
            const bool boxed = slot_keys && tile;
            if (tile && tile->lo.empty() && !boxed)
                continue;
            h.mu_dots.push_back(matmul(dpc1.cre[0][s], oP));
            const DenseMatrix* d = &h.mu_dots.back();
            // S held by rows: every rank applies the rows it holds
            const bool by_rows = !boxed && (!Lb.s_rows.empty() || tile);
            const int ow = by_rows ? dist.rank() : dist.s_key_owner(c1, s);
            const std::size_t n0 = h.terms.size();
            h.terms.push_back(u1_term(S, d, nullptr, nullptr, -1.0, false, true, ow));
            h.terms.back().cost_key = skey(c1, s, 3);
            h.terms.push_back(u1_term(S, d, nullptr, nullptr, -1.0, true, true, ow));
            h.terms.back().cost_key = skey(c1, s, 3);
            if (tile && !boxed)
                for (std::size_t t = n0; t < h.terms.size(); ++t) {
                    h.terms[t].keep_side = 0;
                    h.terms[t].keep = tile;
                }
            if (boxed)
                box_at(n0, slots.of_one(c1, s));
            else if (!by_rows)
                one_owner(n0, c1, s, ow);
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
                        // in a row box the normal block's couplings are boxed like the pair terms
                        const bool nbox = boxes && sys_normal;
                        const int ow = nbox ? pq_term_owner(mi, mj, dist.pair_owner(mi, mj)) : dist.pair_owner(mi, mj);
                        const std::size_t n0 = h.terms.size();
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
                        if (nbox)
                            mask_cells(n0, mi, mj, Rb, 1);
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
                const std::size_t n0 = h.terms.size();
                h.terms.push_back(u1_term(nullptr, nullptr, d, cre, 1.0, false, false, ow));
                h.terms.back().cost_key = skey(Rb.e.orbs[a], s, 3);
                h.terms.push_back(u1_term(nullptr, nullptr, d, cre, 1.0, true, false, ow));
                h.terms.back().cost_key = skey(Rb.e.orbs[a], s, 3);
                one_owner(n0, Rb.e.orbs[a], s, ow);
            }
        for (int s = 0; s < 2; ++s) { // keyed owner — see the sys S(c1) coupling above
            const BlockSparseOp* S = &Rb.S.m.at({c2, s});
            const std::shared_ptr<const KeepRows> tile = tile_rows(Rb, c2, s);
            const bool boxed = slot_keys && tile;
            if (tile && tile->lo.empty() && !boxed)
                continue;
            h.mu_dots.push_back(matmul(dpc2.cre[0][s], oP));
            const DenseMatrix* d = &h.mu_dots.back();
            const bool by_rows = !boxed && (!Rb.s_rows.empty() || tile);
            const int ow = by_rows ? dist.rank() : dist.s_key_owner(c2, s);
            const std::size_t n0 = h.terms.size();
            h.terms.push_back(u1_term(nullptr, nullptr, d, S, 1.0, false, false, ow));
            h.terms.back().cost_key = skey(c2, s, 3);
            h.terms.push_back(u1_term(nullptr, nullptr, d, S, 1.0, true, false, ow));
            h.terms.back().cost_key = skey(c2, s, 3);
            if (tile && !boxed)
                for (std::size_t t = n0; t < h.terms.size(); ++t) {
                    h.terms[t].keep_side = 1;
                    h.terms[t].keep = tile;
                }
            if (boxed)
                box_at(n0, slots.of_one(c2, s));
            else if (!by_rows)
                one_owner(n0, c2, s, ow);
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
                        const bool nbox = boxes && !sys_normal;
                        const int ow = nbox ? pq_term_owner(mi, mj, dist.pair_owner(mi, mj)) : dist.pair_owner(mi, mj);
                        const std::size_t n0 = h.terms.size();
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
                        if (nbox)
                            mask_cells(n0, mi, mj, Lb, 0);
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
            const std::size_t n0 = h.terms.size();
            if (sys_cre)
                emit(h.sys.cre.at({i, s}).facs, h.env.S.at({i, s}).facs, sign, true, true, ow, skey(i, s, 1));
            else
                emit(h.sys.S.at({i, s}).facs, h.env.cre.at({i, s}).facs, sign, true, true, ow, skey(i, s, 1));
            if (!split_on)
                one_owner(n0, i, s, ow);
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
                            emit(sf, ef, mult, false, hc, pq_term_owner(mi, mj, ow), pkey(mi, mj, 0));
                            // this rank's share: the rows of its column of the P/Q side's operators
                            mask_cells(n0, mi, mj, sys_normal ? Rb : Lb, sys_normal ? 1 : 0);
                        });
    };

    if (slot_keys) {
        // every comp-S key on the ranks of its slot: the complementary side's with the sectors of the
        // rank's J panel (its terms read the rows J), the normal side's whole. With the store's column
        // panels the complementary side's whole too: its adjoint terms read the columns J of every row
        // sector (box_term). On the device region each rank downloads its parts, otherwise the completed
        // factors are cut to them.
        SSplit sp[2];
        const int c_side = sys_normal ? 1 : 0;
        const bool c_by_panel = !panels.column_panels(c_side);
        const RenormBlock& X = sys_normal ? Rb : Lb;
        std::vector<int> c_rows(X.secs.size());
        for (std::size_t q = 0; q < c_rows.size(); ++q)
            c_rows[q] = X.secs[q].len;
        const CellCut c_cut = dist.cell_cut(c_rows);
        // the keys of a half: every one-index key of the other half's orbitals (the S of the sys half is
        // keyed by the env orbitals and the other way round), also one without a contribution in the
        // region's layout, whose carried rows then go to its slot as well
        auto place = [&](int side, const FacMap& sf) -> const SSplit* {
            std::vector<std::array<int, 2>> keys;
            for (const auto& kv : sf)
                keys.push_back(kv.first);
            for (const int i : side == 0 ? h.env.orbs : h.sys.orbs)
                for (int ch = 0; ch < n_one_channels(run.sym); ++ch)
                    keys.push_back({i, ch});
            std::sort(keys.begin(), keys.end());
            keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
            sp[side] =
                side == c_side && c_by_panel
                    ? slot_s_panels(dist, slots, keys, c_cut)
                    : slot_s_parts(dist, slots, keys, static_cast<int>((side == 0 ? h.sysSecs : h.envSecs).size()));
            return &sp[side];
        };
        if (h.s_region) {
            form_comp_s(shape_placer(place, 0), shape_placer(place, 1));
            // the slots' parts, which overlap: the growth projects each row of S′ once, from its first part's rank
            h.s_parts = {sp[0], sp[1]};
        }
        else {
            form_comp_s({}, {});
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
        emit_s();
        emit_two_index();
    }
    else if (!split_on) {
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
    if (panels.holds())
        h.panels = &panels;
    return h;
}

} // namespace compop
