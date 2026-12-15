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
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <unordered_map>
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
#include "compop/store/operand.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/config.hpp" // grow_res_chunk_doubles / ab_stash_doubles
#include "compop/util/cprof.hpp"
#include "compop/util/lawcount.hpp"

namespace compop {

namespace {
// Projection GEMM flops per output family (index recipe_code), summed over the process and printed per
// grow in debug mode.
double g_fap_family_flops[7] = {0, 0, 0, 0, 0, 0, 0};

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
// carry values. Null: every row.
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
    const std::vector<char>* out_rows = nullptr) {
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
    std::vector<std::array<int, 5>> keyList;
    for (const auto& kv : bykey)
        keyList.push_back(kv.first);
    std::sort(keyList.begin(), keyList.end());
    const int nop = static_cast<int>(keyList.size());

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
    GpuBondCtx ctx;
    ctx.set_parent(src_ctx); // A,B sources resident in the predecessor's stash are referenced, not re-uploaded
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
        double iso = 0.0;
        for (int b = 0; b < nds; ++b)
            for (int j = 0; j < C.slice[b].nblocks(); ++j) {
                const OperandHandle h = iso_handle(C, b, j);
                if (!h.host && h.size > 0) // a block of another rank's kept sector that this call does not read
                    continue;
                if (seen.emplace(h.host, 0).second) {
                    cb.push_back(h);
                    iso += static_cast<double>(h.size) * sizeof(double);
                }
            }
        law_add("grow/iso-upload", "B", iso);
        ctx.add(cb);
    }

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
    std::vector<std::vector<SubPlan>> perKey(nop); // ≥1 sub-plan per operator key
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
        struct Contrib {
            OperandHandle src;
            double w;
            bool tr;
        };
        // A formed fac is one (dot, effective bra sector, effective ket sector) — and, in SU(2)
        // mode, one rank triple and partner class: the projection's recoupling scalar is
        // evaluated per fac from its ranks, so contributions of different rank must not merge
        // even when they share the dot (the Abelian ranks are all zero — one fac per (did, ob, ok)).
        struct FacDesc {
            int did, ob, ok, rows, cols;
            int two_k_src, two_k_dot, two_k_out;
            bool hc_pair;
            std::size_t est;
            std::vector<Contrib> contribs;
        };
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
                            g.b_idx = add_op_ptr(iso_handle(C, b, j)); // C.slice block (op pool, local)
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
                                g.a_idx = add_op_ptr(iso_handle(C, a, ip)); // C.slice block (op pool, local)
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

    // Flatten the per-key sub-plans into one list (the unit phase 2 chunks over). A structure-only
    // key never reaches it: its output is emitted here as a stub (block keys + true dims from the
    // plan, zero payload). The stub's compact bytes are the diagonals of the blocks, which carry no
    // meaning for cre (ΔN = ±1 ⇒ no diagonal sector blocks at all), so zeros are exact. Block order
    // matches the executor unpack's first-seen order, keeping the structure byte-comparable to the
    // owner's.
    std::vector<SubPlan> plans;
    std::optional<CProfScope> flat_scope;
    flat_scope.emplace("grow/flatten");
    for (int op = 0; op < nop; ++op) {
        if (structOnly[op]) {
            BlockSparseOp& bs = result[keyList[op]];
            bs.why = StubWhy::Foreign;
            std::set<std::array<int, 2>> seen;
            for (const SubPlan& sp : perKey[op])
                for (std::size_t li = 0; li < sp.out_bk.size(); ++li) {
                    if (!seen.emplace(std::array<int, 2>{sp.out_bk[li][0], sp.out_bk[li][1]}).second)
                        continue;
                    const int r = sp.out_rows[li], c = sp.out_cols[li];
                    bs.bra.push_back(sp.out_bk[li][0]);
                    bs.ket.push_back(sp.out_bk[li][1]);
                    bs.vrows.push_back(r);
                    bs.vcols.push_back(c);
                    bs.blk.emplace_back(std::min(r, c), 1, 0.0);
                }
            continue;
        }
        for (SubPlan& sp : perKey[op])
            plans.push_back(std::move(sp));
    }
    const int nplan = static_cast<int>(plans.size());
    flat_scope.reset();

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
                                      &ctx,
                                      pre_reds,
                                      ab_stashed ? ab_ctx->stash_buffer() : nullptr,
                                      keep,
                                      false,
                                      route.empty() ? nullptr : &route);
        }
        {
            CProfScope _u("grow/fap_unpack");
            for (const Unp& u : unp) {
                if (sh_dev && sh_of(u.keyidx) >= 0)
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
        comp_grow_recipe(run, X, p, ints, externals, bx, /*sysSide=*/true, recipe, dots, false, with_s);
    }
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
                                     ab_sink);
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
        comp_grow_recipe(run, X, p, ints, externals, bx, /*sysSide=*/false, recipe, dots, false, with_s);
    }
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
                                     ab_sink);
}

namespace {

// The values of block x of a stored operator this rank holds: its host copy, else the device copy the
// resolver finds (the grow source's A/B stash).
void stored_block_values(const BlockSparseOp& op, int x, const OperandResolver& res, double* out) {
    const int r = op.brows(x), c = op.bcols(x);
    const std::size_t n = static_cast<std::size_t>(r) * static_cast<std::size_t>(c);
    const std::vector<double>& d = op.blk[static_cast<std::size_t>(x)].data();
    if (!op.shell() && d.size() == n) {
        std::copy(d.begin(), d.end(), out);
        return;
    }
    const OperandLoc loc = res.locate(operand_handle(op, x));
    if (!loc.dev)
        throw std::runtime_error("grow by panels: a stored block of this rank holds no values");
    if (!loc.transposed) {
        gpu_region_download(out, loc.dev, n);
        return;
    }
    std::vector<double> t(n);
    gpu_region_download(t.data(), loc.dev, n);
    for (int i = 0; i < r; ++i)
        for (int j = 0; j < c; ++j)
            out[static_cast<std::size_t>(i) * c + j] = t[static_cast<std::size_t>(j) * r + i];
}

// The layout of an operator, its blocks with their dimensions and no values.
BlockSparseOp dims_only(const BlockSparseOp& op) {
    BlockSparseOp o;
    o.bra = op.bra;
    o.ket = op.ket;
    o.blk.reserve(op.blk.size());
    for (int x = 0; x < op.nblocks(); ++x)
        o.blk.emplace_back(op.brows(x), op.bcols(x), std::vector<double>());
    return o;
}

// The layout of the blocks (bra, ket, rows, cols), no values.
BlockSparseOp dims_of_blocks(const std::vector<std::array<int, 4>>& blocks) {
    BlockSparseOp o;
    for (const std::array<int, 4>& b : blocks) {
        o.bra.push_back(b[0]);
        o.ket.push_back(b[1]);
        o.blk.emplace_back(b[2], b[3], std::vector<double>());
    }
    return o;
}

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

bool grow_keeps_s_rows(const RunContext& run) {
    return run.cfg.grow_panels != 0 && run.cfg.s_rows != 0 && run.comm.size > 1 && !run.sym.spin_adapted();
}

std::vector<int> grow_panel_holders(const BlockC& C, int np) {
    const int nk = static_cast<int>(C.keptSecs.size());
    std::vector<double> work(static_cast<std::size_t>(nk), 0.0);
    for (int a = 0; a < 4; ++a) {
        const BlockSparseOp& sl = C.slice[static_cast<std::size_t>(a)];
        for (int x = 0; x < sl.nblocks(); ++x)
            work[static_cast<std::size_t>(sl.ket[static_cast<std::size_t>(x)])] +=
                static_cast<double>(sl.blk[static_cast<std::size_t>(x)].rows())
                * sl.blk[static_cast<std::size_t>(x)].cols();
    }
    std::vector<int> order(static_cast<std::size_t>(nk));
    for (int k = 0; k < nk; ++k)
        order[static_cast<std::size_t>(k)] = k;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return work[static_cast<std::size_t>(a)] > work[static_cast<std::size_t>(b)];
    });
    std::vector<int> holder(static_cast<std::size_t>(nk), 0);
    std::vector<double> load(static_cast<std::size_t>(np), 0.0);
    for (const int k : order) {
        const int r = static_cast<int>(std::min_element(load.begin(), load.end()) - load.begin());
        holder[static_cast<std::size_t>(k)] = r;
        load[static_cast<std::size_t>(r)] += work[static_cast<std::size_t>(k)];
    }
    return holder;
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
                                                           const std::vector<int>& externals) {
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
                    const BlockSparseOp& b = f.ref();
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
        if (!recipe.empty())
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
        struct RsKey {
            int q = 0, owner = 0;
            std::vector<int> h;
            long len = 0;
            long lo(int j) const { return len * j / static_cast<long>(h.size()); }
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
            compop_alltoallv_doubles(sbuf.data(), soff, sn, rbuf.data(), roff, rn);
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
    // Every key: the owned ones in full, the others as the structural stubs of the same blocks.
    std::map<std::array<int, 2>, BlockSparseOp> out;
    for (const std::array<int, 2>& k : keys) {
        BlockSparseOp bs;
        const std::vector<std::array<int, 4>>& bl = lay[static_cast<std::size_t>(k[1])];
        const auto ai = acc.find(k);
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

std::map<std::array<int, 5>, BlockSparseOp> form_project_panels_gpu(const RunContext& run,
                                                                    const RenormBlock& X,
                                                                    int p,
                                                                    const Integrals& ints,
                                                                    const std::vector<int>& externals,
                                                                    const BlockC& C,
                                                                    bool sysSide,
                                                                    const GpuBondCtx* src_ctx,
                                                                    ShDevice& shd) {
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
        for (int k = 0; k < nk; ++k)
            mine[static_cast<std::size_t>(k)] = panel_of[static_cast<std::size_t>(k)] == me ? 1 : 0;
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

    // The source view Xv: every stored operator of X with its layout (the A/B of every rank: their
    // layouts gathered from their owners), the values of the rows this rank reads filled in below.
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
            Xv.cre[a][static_cast<std::size_t>(sp)] = dims_only(X.cre[a][static_cast<std::size_t>(sp)]);
            if (a < X.des.size())
                Xv.des[a][static_cast<std::size_t>(sp)] = dims_only(X.des[a][static_cast<std::size_t>(sp)]);
        }
    // S with its rows divided (s_rows): every rank holds the rows of its sectors of the Δq-allowed layout
    const std::vector<int>* xs = X.s_rows.empty() ? nullptr : &X.s_rows;
    for (const auto& kv : X.S.m)
        Xv.S.m[kv.first] = xs ? dims_of_blocks(s_key_blocks(rules, X.secs, kv.first[1])) : dims_only(kv.second);
    Xv.H = dims_only(X.H);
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
                BlockSparseOp op;
                for (int x = 0; x < nb; ++x, at += 4) {
                    op.bra.push_back(static_cast<int>(v[at]));
                    op.ket.push_back(static_cast<int>(v[at + 1]));
                    op.blk.emplace_back(static_cast<int>(v[at + 2]),
                                        static_cast<int>(v[at + 3]),
                                        std::vector<double>());
                }
                (fam ? Xv.B : Xv.A).m[key] = std::move(op);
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

    // The stored operators in one order every rank enumerates, each with its owner (-1: every rank
    // holds it; rows: the owner of a block is the holder of its row sector, by_ket: of its column sector,
    // the values the transpose of the held block) and the operator of X that holds the values on the owner.
    struct Src {
        BlockSparseOp* view;
        const BlockSparseOp* held;
        int owner;
        const std::vector<int>* rows = nullptr;
        bool by_ket = false;
    };
    const auto owner_at = [](const Src& sc, int x) {
        if (!sc.rows)
            return sc.owner;
        const std::vector<int>& side = sc.by_ket ? sc.view->ket : sc.view->bra;
        return (*sc.rows)[static_cast<std::size_t>(side[static_cast<std::size_t>(x)])];
    };
    std::vector<Src> srcs;
    // cre divided by rows (cd_rows): a cre block from the holder of its row sector, a des block, the
    // transpose of a cre block, from the holder of its column sector
    const bool xcr = !X.cre_rows.empty();
    for (std::size_t a = 0; a < X.cre.size(); ++a)
        for (int sp = 0; sp < 2; ++sp) {
            if (xcr) {
                const BlockSparseOp* held = &X.cre_rows[a][static_cast<std::size_t>(sp)];
                srcs.push_back({&Xv.cre[a][static_cast<std::size_t>(sp)], held, -1, &X.s_rows});
                if (a < X.des.size())
                    srcs.push_back({&Xv.des[a][static_cast<std::size_t>(sp)], held, -1, &X.s_rows, true});
                continue;
            }
            const int ow = dist.owner(X.cre[a][static_cast<std::size_t>(sp)].id.get());
            srcs.push_back({&Xv.cre[a][static_cast<std::size_t>(sp)], &X.cre[a][static_cast<std::size_t>(sp)], ow});
            if (a < X.des.size())
                srcs.push_back({&Xv.des[a][static_cast<std::size_t>(sp)], &X.des[a][static_cast<std::size_t>(sp)], ow});
        }
    for (auto& kv : Xv.S.m)
        srcs.push_back({&kv.second, &X.S.m.at(kv.first), dist.s_key_owner(kv.first[0], kv.first[1]), xs});
    srcs.push_back({&Xv.H, &X.H, -1});
    for (int fam = 0; fam < 2; ++fam)
        for (auto& kv : (fam ? Xv.B : Xv.A).m) {
            const auto& held = (fam ? X.B : X.A).m;
            const auto it = held.find(kv.first);
            const int ow = dist.pair_key_owner(kv.first);
            srcs.push_back({&kv.second, ow == me && it != held.end() ? &it->second : nullptr, ow});
        }

    // The values: the owners send the blocks each rank reads, in the order above; an operator every
    // rank holds is copied here.
    double src_in = 0.0;
    {
        CProfScope _s("grow/panel-src");
        const OperandResolver res(src_ctx);
        std::vector<std::vector<double>> send(up);
        for (const Src& sc : srcs) {
            const auto ni = need.find(sc.view);
            if (ni == need.end())
                continue;
            // the held blocks of divided rows by their sector pair
            std::map<std::array<int, 2>, int> held_at;
            if (sc.rows)
                for (int b = 0; b < sc.held->nblocks(); ++b)
                    held_at[{sc.held->bra[static_cast<std::size_t>(b)], sc.held->ket[static_cast<std::size_t>(b)]}] = b;
            for (int x = 0; x < sc.view->nblocks(); ++x) {
                const std::vector<int>& rs = ni->second[static_cast<std::size_t>(x)];
                if (rs.empty())
                    continue;
                const int r = sc.view->brows(x), c = sc.view->bcols(x);
                const std::size_t n = static_cast<std::size_t>(r) * static_cast<std::size_t>(c);
                const int ow = owner_at(sc, x);
                const bool here = ow < 0 || ow == me;
                if (!here)
                    continue;
                if (!sc.held)
                    throw std::runtime_error("grow by panels: an owned A/B pair is missing on its owner");
                int hx = x;
                if (sc.rows) {
                    const int bra = sc.view->bra[static_cast<std::size_t>(x)],
                              ket = sc.view->ket[static_cast<std::size_t>(x)];
                    const auto it =
                        held_at.find(sc.by_ket ? std::array<int, 2>{ket, bra} : std::array<int, 2>{bra, ket});
                    if (it == held_at.end())
                        throw std::runtime_error(
                            "grow by panels: a block of the divided rows is missing on its holder");
                    hx = it->second;
                }
                std::vector<double> v(n);
                if (n && !sc.by_ket)
                    stored_block_values(*sc.held, hx, res, v.data());
                else if (n) { // the held cre block (c × r), transposed
                    std::vector<double> t(n);
                    stored_block_values(*sc.held, hx, res, t.data());
                    for (int i = 0; i < r; ++i)
                        for (int j = 0; j < c; ++j)
                            v[static_cast<std::size_t>(i) * c + j] = t[static_cast<std::size_t>(j) * r + i];
                }
                if (ow < 0) { // every rank holds it: this rank's own reads
                    if (std::binary_search(rs.begin(), rs.end(), me))
                        sc.view->blk[static_cast<std::size_t>(x)] = DenseMatrix(r, c, std::move(v));
                    continue;
                }
                for (const int q : rs) {
                    if (q == me)
                        continue;
                    send[static_cast<std::size_t>(q)].insert(send[static_cast<std::size_t>(q)].end(),
                                                             v.begin(),
                                                             v.end());
                }
                if (std::binary_search(rs.begin(), rs.end(), me))
                    sc.view->blk[static_cast<std::size_t>(x)] = DenseMatrix(r, c, std::move(v));
            }
        }
        const std::vector<std::vector<double>> got = exchange_doubles(send, comm);
        std::vector<std::size_t> at(up, 0);
        for (const Src& sc : srcs) {
            if (!sc.rows && (sc.owner < 0 || sc.owner == me))
                continue;
            const auto ni = need.find(sc.view);
            if (ni == need.end())
                continue;
            for (int x = 0; x < sc.view->nblocks(); ++x) {
                const std::vector<int>& rs = ni->second[static_cast<std::size_t>(x)];
                if (!std::binary_search(rs.begin(), rs.end(), me))
                    continue;
                const int ow = owner_at(sc, x);
                if (ow == me)
                    continue;
                const std::vector<double>& v = got[static_cast<std::size_t>(ow)];
                std::size_t& o = at[static_cast<std::size_t>(ow)];
                const int r = sc.view->brows(x), c = sc.view->bcols(x);
                const std::size_t n = static_cast<std::size_t>(r) * static_cast<std::size_t>(c);
                sc.view->blk[static_cast<std::size_t>(x)] =
                    DenseMatrix(r,
                                c,
                                std::vector<double>(v.begin() + static_cast<std::ptrdiff_t>(o),
                                                    v.begin() + static_cast<std::ptrdiff_t>(o + n)));
                o += n;
                src_in += static_cast<double>(n) * sizeof(double);
            }
        }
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
                                  nullptr,
                                  0,
                                  nullptr,
                                  nullptr,
                                  &mine);
    recipe.clear();

    // The projected rows to the owners of the outputs: A/B to their pair owners, cre and S to their
    // S-key owners (with s_rows S stays here, with cd_rows also cre), H to every rank. Per key: family,
    // key, blocks; per block bra, ket, rows, cols, values.
    const bool keep_s = grow_keeps_s_rows(run);
    const bool keep_cre = keep_s && run.cfg.cd_rows != 0;
    double out_sent = 0.0;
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
            else if (k[0] == recipe_code(Fam::A) || k[0] == recipe_code(Fam::B))
                to.push_back(dist.pair_owner(rules.pair_site(k[1], k[3]), rules.pair_site(k[2], k[4])));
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
    std::map<std::array<int, 5>, BlockSparseOp> out;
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
        if (k[0] == recipe_code(Fam::Cre) || k[0] == recipe_code(Fam::A) || k[0] == recipe_code(Fam::B))
            out[k] = std::move(op);
    return out;
}

} // namespace compop
