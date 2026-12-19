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
#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/site.hpp"
#include "compop/decimate/renorm_bs.hpp" // BlockC
#include "compop/dist/distribution.hpp"  // the distributed grow's A/B output split
#include "compop/matvec/executor.hpp"    // gpu_bs_release_matvec_buffers (free the matvec pool before the grow)
#include "compop/renorm/grow_family.hpp"
#include "compop/renorm/grow_sh.hpp"
#include "compop/store/residency.hpp"
#include "compop/store/stack_layout.hpp"
#include "compop/util/config.hpp" // grow_res_chunk_doubles / ab_stash_doubles
#include "compop/util/cprof.hpp"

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
// Requires a device.
// The recipe side of a device grow: the contributions by output key, the keys in order, the keys
// this rank keeps as structure only and the families of keys. It follows from the recipe and the
// rank's ownership, not from the isometry.
struct GrowKeys {
    std::unordered_map<std::array<int, 5>, std::vector<const SContrib*>, ArrayHash> bykey;
    std::vector<std::array<int, 5>> keyList;
    std::vector<char> structOnly;
    std::vector<int> tmpl_of;                           // per key: the first key of its family
    std::vector<int> tops;                              // the first keys, in key order
    const std::vector<ShClassGroup>* cgroups = nullptr; // S cross terms in class form, outside bykey
};

GrowKeys group_grow_keys(const RunContext& run,
                         const std::vector<SContrib>& recipe,
                         const std::vector<ShClassGroup>* cgroups = nullptr) {
    GrowKeys gk;
    gk.cgroups = cgroups;
    auto& bykey = gk.bykey;
    const SymmetryRules& rules = run.sym;
    const Distribution& dist = run.dist;
    // Group the recipe by (family, output operator key). The family tag keeps e.g. S {i,s,0,0} distinct
    // from A {i,0,0,0} in the unified call. keyList is sorted so a chunk is a contiguous range of operators
    // and the grouping is deterministic.
    for (const SContrib& c : recipe) {
        // Multi-rank: drop the A/B (and P/Q) outputs owned by other ranks — this rank forms
        // and projects only its 2-index share (the K²·M³-dominant grow work). The missing keys
        // come back as empty take()s and the stores stay owned-share (every downstream consumer
        // is ownership-aligned); cre/S/H stay replicated-compute (their inputs are all local).
        if ((c.family == recipe_code(Fam::A) || c.family == recipe_code(Fam::B) || c.family == recipe_code(Fam::P)
             || c.family == recipe_code(Fam::Q))
            && dist.pair_owner(rules.pair_site(c.key[0], c.key[2]), rules.pair_site(c.key[1], c.key[3])) != dist.rank())
            continue;
        bykey[{c.family, c.key[0], c.key[1], c.key[2], c.key[3]}].push_back(&c);
    }
    // The output keys of the class groups that one of their rows reaches.
    if (cgroups)
        for (const ShClassGroup& cg : *cgroups) {
            const SGroup& G = *cg.g;
            const std::size_t nm = G.members.size();
            for (std::size_t c = 0; c < G.keys.size(); ++c)
                for (const int r : cg.row)
                    if (G.W[static_cast<std::size_t>(r) + nm * c] != 0.0) {
                        bykey.try_emplace({G.family, G.keys[c][0], G.keys[c][1], G.keys[c][2], G.keys[c][3]});
                        break;
                    }
        }
    std::vector<std::array<int, 5>>& keyList = gk.keyList;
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
    std::vector<char>& structOnly = gk.structOnly;
    structOnly.assign(static_cast<std::size_t>(nop), 0);
    if (run.comm.size > 1 && cd_distributed(rules, run.comm.size))
        for (int i = 0; i < nop; ++i)
            if (keyList[i][0] == recipe_code(Fam::Cre) && dist.s_key_owner(keyList[i][1], keyList[i][2]) != dist.rank())
                structOnly[i] = 1;
    // Families of operator keys: keys whose contributions have the same dots, ranks, flags, source sharing
    // and source block patterns get the same sub-plans up to their source blocks and the forming weights.
    // The first key of a family (in key order) is planned; the others take its sub-plans with their own
    // sources and weights (the same products, so the same executor arrays as planning each key).
    std::vector<std::vector<std::int64_t>> sig(static_cast<std::size_t>(nop));
#pragma omp parallel for schedule(dynamic, 16)
    for (int op = 0; op < nop; ++op) {
        std::vector<std::int64_t>& g = sig[static_cast<std::size_t>(op)];
        const std::vector<const SContrib*>& cs = bykey.at(keyList[op]);
        g.push_back(keyList[op][0]);
        g.push_back(structOnly[op]);
        g.push_back(static_cast<std::int64_t>(cs.size()));
        std::unordered_map<const BlockSparseOp*, std::int64_t> first;
        for (std::size_t ci = 0; ci < cs.size(); ++ci) {
            const SContrib& c = *cs[ci];
            g.push_back(c.did);
            g.push_back(c.two_k_src | c.two_k_dot << 10 | c.two_k_out << 20);
            g.push_back((c.hc_pair ? 1 : 0) | (c.tr ? 2 : 0) | (c.parBra ? 4 : 0) | (c.parKet ? 8 : 0));
            const auto [it, fresh] = first.try_emplace(c.src, static_cast<std::int64_t>(ci));
            g.push_back(it->second);
            if (!fresh)
                continue;
            const BlockSparseOp& src = *c.src;
            g.push_back(src.nblocks());
            for (int x = 0; x < src.nblocks(); ++x) {
                g.push_back(static_cast<std::int64_t>(src.bra[static_cast<std::size_t>(x)]) << 32
                            | static_cast<std::uint32_t>(src.ket[static_cast<std::size_t>(x)]));
                g.push_back(static_cast<std::int64_t>(src.brows(x)) << 32 | static_cast<std::uint32_t>(src.bcols(x)));
            }
        }
    }
    gk.tmpl_of.resize(static_cast<std::size_t>(nop));
    std::map<std::vector<std::int64_t>, int> fid;
    for (int op = 0; op < nop; ++op) {
        const auto [it, fresh] = fid.try_emplace(std::move(sig[static_cast<std::size_t>(op)]), op);
        gk.tmpl_of[static_cast<std::size_t>(op)] = it->second;
        if (fresh)
            gk.tops.push_back(op);
    }
    return gk;
}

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
    std::shared_ptr<const StackLayout>* ab_stack = nullptr,
    bool ab_stub_only = false,
    GrowKeys* pre_keys = nullptr) {
    auto parity = [&](int sec) { return (secs[sec].q.n & 1) ? -1.0 : 1.0; };
    const SymmetryRules& rules = run.sym;
    const Distribution& dist = run.dist;
    const bool su2 = rules.spin_adapted();
    const int nds = rules.n_dot_states;
    GrowKeys own_keys;
    if (!pre_keys) {
        CProfScope _f("grow/families");
        own_keys = group_grow_keys(run, recipe);
    }
    GrowKeys& gk = pre_keys ? *pre_keys : own_keys;
    const auto& bykey = gk.bykey;
    const std::vector<std::array<int, 5>>& keyList = gk.keyList;
    const std::vector<char>& structOnly = gk.structOnly;
    const int nop = static_cast<int>(keyList.size());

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
        for (int b = 0; b < nds; ++b)
            for (int j = 0; j < C.slice[b].nblocks(); ++j) {
                const OperandHandle h = iso_handle(C, b, j);
                if (seen.emplace(h.host, 0).second)
                    cb.push_back(h);
            }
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
        std::vector<std::array<int, 2>> lsrc; // per lop entry: (contribution, source block), (−1, −1) for C
        std::vector<int> res_size, res_cols;  // local res pool: formed facs, then P1, then M
        std::vector<ResidentRed> pre_reds;
        std::vector<std::array<int, 2>> pre_src; // per pre_red: its own (contribution, source block)
        std::vector<ResidentGemm> g1, g2;        // g2.color = bare occurrence (chunk C1MAX added at merge)
        std::vector<ResidentRed> reds;
        // per reduction of a fac read in place: its weight without the fac's and the fac's contribution
        // (−1: a formed fac, the weight is the reduction's own)
        std::vector<double> red_w0;
        std::vector<std::array<int, 2>> red_src;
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
    // The weight of block x of contribution c in its formed fac: the parity flags anchor to the stored
    // matrix's sectors (sector-constant ±1); `tr` is the adjoint tensor of the stored operator, its
    // transpose, in SU(2) mode scaled per block by c_adj of the adjoint's (bra, ket) labels — the stored
    // block's (ket, bra).
    const auto cweight = [&](const SContrib& c, int x) {
        const BlockSparseOp& src = *c.src;
        double w = c.w;
        if (c.parBra)
            w *= parity(src.bra[x]);
        if (c.parKet)
            w *= parity(src.ket[x]);
        if (c.tr && su2)
            w *= rules.c_adj(secs[src.ket[x]].q.two_sz, secs[src.bra[x]].q.two_sz, c.two_k_src);
        return w;
    };
    // The A/B stash: every A/B key of this rank gets its member slot in the stacked layout over the kept
    // sectors (stack_layout); it is kept on the device when the layout fits stash_cap.
    auto ab_kind = [&](int keyidx) {
        const int fam = keyList[keyidx][0];
        return fam == recipe_code(Fam::A) ? 0 : fam == recipe_code(Fam::B) ? 1 : -1;
    };
    StackLayout lay;
    bool stash = false;
    if (ab_ctx) {
        std::vector<std::pair<OpKind, std::array<int, 4>>> abkeys;
        for (int op = 0; op < nop; ++op) {
            const int kind = ab_kind(op);
            if (kind >= 0 && !structOnly[op])
                abkeys.push_back({kind == 0 ? OpKind::A : OpKind::B,
                                  {keyList[op][1], keyList[op][2], keyList[op][3], keyList[op][4]}});
        }
        lay = stack_layout(rules, C.keptSecs, abkeys);
        stash = lay.total <= stash_cap;
    }
    // Family programs (grow_family.hpp): stashed A/B keys of one contribution whose source sits in a stacked
    // layout on the device; their keys leave the per-key path.
    std::vector<GrowFamily> gfams;
    std::vector<char> famkey(static_cast<std::size_t>(nop), 0);
    const bool sh_groups_on = gpu_available();
    std::vector<std::vector<const double*>> cdev(static_cast<std::size_t>(nds));
    if ((stash && src_ctx) || sh_groups_on) {
        ctx.ensure_chain_uploaded();
        for (int b = 0; b < nds; ++b)
            for (int j = 0; j < C.slice[static_cast<std::size_t>(b)].nblocks(); ++j)
                cdev[static_cast<std::size_t>(b)].push_back(ctx.device(iso_handle(C, b, j)));
    }
    if (stash && src_ctx) {
        CProfScope _gf("grow/family_plan");
        std::vector<const SContrib*> single(static_cast<std::size_t>(nop), nullptr);
        for (int op = 0; op < nop; ++op) {
            const std::vector<const SContrib*>& cs = bykey.at(keyList[op]);
            if (ab_kind(op) >= 0 && !structOnly[op] && cs.size() == 1)
                single[static_cast<std::size_t>(op)] = cs.front();
        }
        gfams = plan_grow_families(run, keyList, single, dots, secs, C, ctx, cdev);
        for (const GrowFamily& f : gfams)
            for (const int op : f.members)
                famkey[static_cast<std::size_t>(op)] = 1;
    }
    // S/H group programs (grow_sh.hpp): every S/H key of this rank, in the order of their slots (above one
    // rank the completion's key order); their keys leave the per-key path.
    std::vector<int> sh_out;
    std::vector<ShSlot> sh_slot_own;
    std::vector<const ShSlot*> sh_slot;
    std::vector<long> sh_len;
    std::vector<ShGroup> sh_groups;
    if (sh_groups_on) {
        const auto is_sh = [&](int op) {
            const int fam = keyList[static_cast<std::size_t>(op)][0];
            return (fam == recipe_code(Fam::S) || fam == recipe_code(Fam::H)) && !structOnly[op];
        };
        if (sh_dev) {
            for (const ShKey& k : shk) {
                const auto it = std::lower_bound(keyList.begin(), keyList.end(), k.key);
                if (it == keyList.end() || *it != k.key)
                    continue;
                const int op = static_cast<int>(it - keyList.begin());
                if (!is_sh(op))
                    continue;
                sh_out.push_back(op);
                sh_slot.push_back(&k.slot);
                sh_len.push_back(k.len);
            }
        }
        else {
            const std::vector<SecRange>& kept = C.keptSecs;
            for (int op = 0; op < nop; ++op)
                if (is_sh(op))
                    sh_out.push_back(op);
            sh_slot_own.resize(sh_out.size());
            for (std::size_t n = 0; n < sh_out.size(); ++n) {
                const std::array<int, 5>& key = keyList[static_cast<std::size_t>(sh_out[n])];
                const OpSymSet s_sym = op_sym(rules, OpKind::S, key[2], 0);
                long len = 0;
                for (int ob = 0; ob < static_cast<int>(kept.size()); ++ob)
                    for (int ok = 0; ok < static_cast<int>(kept.size()); ++ok) {
                        const bool allowed = key[0] == recipe_code(Fam::S)
                                                 ? rules.allows(s_sym,
                                                                kept[static_cast<std::size_t>(ob)].q,
                                                                kept[static_cast<std::size_t>(ok)].q)
                                                 : ob == ok;
                        if (!allowed)
                            continue;
                        sh_slot_own[n][{ob, ok}] = len;
                        len += static_cast<long>(kept[static_cast<std::size_t>(ob)].len)
                               * kept[static_cast<std::size_t>(ok)].len;
                    }
                sh_len.push_back(len);
            }
            for (const ShSlot& sl : sh_slot_own)
                sh_slot.push_back(&sl);
        }
        std::vector<const std::vector<const SContrib*>*> contribs;
        for (const int op : sh_out)
            contribs.push_back(&bykey.at(keyList[static_cast<std::size_t>(op)]));
        static const std::vector<ShClassGroup> no_cgroups;
        sh_groups = plan_grow_sh(run,
                                 keyList,
                                 sh_out,
                                 contribs,
                                 gk.cgroups ? *gk.cgroups : no_cgroups,
                                 sh_slot,
                                 dots,
                                 secs,
                                 C,
                                 ctx,
                                 cdev);
        for (const int op : sh_out)
            famkey[static_cast<std::size_t>(op)] = 1;
    }
    // The families of keys (group_grow_keys): only the first key of each is planned.
    const std::vector<int>& tmpl_of = gk.tmpl_of;
    std::vector<int> tops = gk.tops;
    {
        if (std::find(famkey.begin(), famkey.end(), 1)
            != famkey.end()) { // a template only the programs use is not planned
            std::vector<char> need(static_cast<std::size_t>(nop), 0);
            for (int op = 0; op < nop; ++op)
                if (!famkey[static_cast<std::size_t>(op)])
                    need[static_cast<std::size_t>(tmpl_of[static_cast<std::size_t>(op)])] = 1;
            tops.erase(
                std::remove_if(tops.begin(), tops.end(), [&](int op) { return !need[static_cast<std::size_t>(op)]; }),
                tops.end());
        }
        if (prof_level() >= 3 && run.comm.rank == 0)
            std::fprintf(stderr,
                         "    [debug] grow families: %d keys · %zu planned · %zu family programs\n",
                         nop,
                         tops.size(),
                         gfams.size());
    }
    // Phase 1 (parallel descriptor build): the operator sums expanded into matrix products on the
    // host, for the first key of every family. Scope created by the master before the parallel region →
    // wall time.
    auto _p1 = std::make_unique<CProfScope>("grow/fap_plan1");
#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t ti = 0; ti < tops.size(); ++ti) {
        const int op = tops[ti];
        // (1) gather the key's formed-fac descriptors — dedup contributions by (did, ob, ok).
        struct Contrib {
            OperandHandle src;
            double w;
            bool tr;
            int ci, x; // the contribution (in the key's list) and its source block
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
        const std::vector<const SContrib*>& cs = bykey.at(keyList[op]);
        for (std::size_t ci = 0; ci < cs.size(); ++ci) {
            const SContrib& c = *cs[ci];
            const BlockSparseOp& src = *c.src;
            for (int x = 0; x < src.nblocks(); ++x) {
                const double w = cweight(c, x);
                // a literal-transpose partner (hc_pair) transposes the adjoint once more
                const bool tr = c.tr != c.hc_pair;
                const int ob = tr ? src.ket[x] : src.bra[x];
                const int ok = tr ? src.bra[x] : src.ket[x];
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
                facs[fi].contribs.push_back({operand_handle(src, x), w, tr, static_cast<int>(ci), x});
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
        // batch is one sub-plan: forming (step A), projection stage 1 (step B), stage 2 with the reduction. The
        // batches are independent (a key of many, the folded H, plans them as tasks); the sub-plans keep their order.
        std::vector<std::array<std::size_t, 2>> batches;
        for (std::size_t flo = 0; flo < facs.size();) {
            std::size_t fhi = flo, est = 0;
            while (fhi < facs.size()) {
                est += facs[fhi].est;
                ++fhi;
                if (est >= RES_BUDGET)
                    break;
            }
            batches.push_back({flo, fhi});
            flo = fhi;
        }
        std::vector<SubPlan> subs(batches.size());
#pragma omp taskloop grainsize(1) default(shared) if (batches.size() > 1)
        for (std::size_t bi = 0; bi < batches.size(); ++bi) {
            const std::size_t flo = batches[bi][0], fhi = batches[bi][1];
            SubPlan& pl = subs[bi];
            pl.keyidx = op;
            std::unordered_map<const double*, int> lopmap;
            auto add_op_ptr = [&](const OperandHandle& oh, std::array<int, 2> from) {
                auto it = lopmap.find(oh.host);
                if (it != lopmap.end())
                    return it->second;
                const int idx = static_cast<int>(pl.lop.size());
                lopmap.emplace(oh.host, idx);
                pl.lop.push_back(oh);
                pl.lsrc.push_back(from);
                return idx;
            };
            auto add_res = [&](int rows, int cols) {
                const int idx = static_cast<int>(pl.res_size.size());
                pl.res_size.push_back(rows * cols);
                pl.res_cols.push_back(cols);
                pl.res_doubles += static_cast<std::size_t>(rows) * cols;
                return idx;
            };

            // Step A — form this batch's facs (each contrib summed into its fac via pre_reds). In SU(2) mode a
            // fac of one stored A/B block is read in place: stage 1 takes op(block) as its operand and the
            // contribution's weight moves to the fac's reductions (its P1 and M slots are its own). A cre/des
            // block may sit transposed in its slot, so those are formed.
            std::map<int, std::vector<std::array<int, 5>>>
                opfacs;                              // did → [(ob,ok,res | ~op,rows,fac)] (drives emission)
            std::vector<char> inplace(fhi - flo, 0); // per fac of the batch (index fi − flo)
            for (std::size_t fi = flo; fi < fhi; ++fi) {
                const FacDesc& f = facs[fi];
                if (su2 && f.contribs.size() == 1) {
                    const Contrib& cc = f.contribs.front();
                    const OpId& oid = cc.src.id.op;
                    if (oid.named() && (oid.fam == Fam::A || oid.fam == Fam::B)) {
                        inplace[fi - flo] = 1;
                        opfacs[f.did].push_back(
                            {f.ob, f.ok, ~add_op_ptr(cc.src, {cc.ci, cc.x}), f.rows, static_cast<int>(fi)});
                        continue;
                    }
                }
                const int fres = add_res(f.rows, f.cols);
                opfacs[f.did].push_back({f.ob, f.ok, fres, f.rows, static_cast<int>(fi)});
                for (const Contrib& cc : f.contribs) {
                    ResidentRed pr;
                    pr.res_src = add_op_ptr(cc.src, {cc.ci, cc.x});
                    pr.out_idx = fres;
                    pr.weight = cc.w;
                    pr.src_pool = 0;
                    pr.transpose = cc.tr;
                    pr.rows = f.rows;
                    pr.cols = f.cols;
                    pl.pre_reds.push_back(pr);
                    pl.pre_src.push_back({cc.ci, cc.x});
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
                        const int fcols = facs[static_cast<std::size_t>(fidx)].cols;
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
                            if (fres >= 0) {
                                g.a_pool = 1;
                                g.a_idx = fres; // formed fac block (res pool, local)
                            }
                            else { // the stored block in place (op pool, local), its transpose for tr
                                g.a_pool = 0;
                                g.a_idx = ~fres;
                                g.transA = facs[static_cast<std::size_t>(fidx)].contribs.front().tr;
                            }
                            g.b_pool = 0;
                            g.b_idx = add_op_ptr(iso_handle(C, b, j), {-1, -1}); // C.slice block (op pool, local)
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
                                    pl.red_w0.push_back(w);
                                    pl.red_src.push_back({-1, -1});
                                    if (inplace[static_cast<std::size_t>(fidx) - flo]) {
                                        const Contrib& cc = facs[static_cast<std::size_t>(fidx)].contribs.front();
                                        r.weight = w * cc.w;
                                        pl.red_src.back() = {cc.ci, cc.x};
                                    }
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
                                g.a_idx = add_op_ptr(iso_handle(C, a, ip), {-1, -1}); // C.slice block (op pool, local)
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
        } // end fac-batch loop
        perKey[op] = std::move(subs);
    } // end per-key loop
    _p1.reset(); // close grow/fap_plan1 (phase 1 wall)

    // Flatten the per-key sub-plans into one list (the unit phase 2 chunks over). A structure-only
    // key never reaches it: its output is emitted here as a stub (block keys + true dims from the
    // plan, zero payload). The stub's compact bytes are the diagonals of the blocks, which carry no
    // meaning for cre (ΔN = ±1 ⇒ no diagonal sector blocks at all), so zeros are exact. Block order
    // matches the executor unpack's first-seen order, keeping the structure byte-comparable to the
    // owner's.
    // A key runs its family's first key's sub-plans with its own source blocks and forming weights (the same
    // formula on the same blocks, so the same doubles a plan of its own gives); the merge puts them in.
    struct PlanRef {
        const SubPlan* sp;
        int keyidx;
    };
    std::vector<PlanRef> plans;
    std::optional<CProfScope> flat_scope;
    flat_scope.emplace("grow/flatten");
    for (int op = 0; op < nop; ++op) {
        const std::vector<SubPlan>& own = perKey[static_cast<std::size_t>(tmpl_of[static_cast<std::size_t>(op)])];
        if (structOnly[op]) {
            BlockSparseOp& bs = result[keyList[op]];
            bs.why = StubWhy::Foreign;
            std::set<std::array<int, 2>> seen;
            for (const SubPlan& sp : own)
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
        if (famkey[static_cast<std::size_t>(op)])
            continue;
        for (const SubPlan& sp : own)
            plans.push_back({&sp, op});
    }
    const int nplan = static_cast<int>(plans.size());
    flat_scope.reset();

    // Diagnostic: the result pool summed over all sub-plans and the largest sub-plan, which holds about
    // RES_BUDGET (more only for a single larger fac).
    if (prof_level() >= 3) { // grow res-pool footprint diagnostic — deep debug only
        std::size_t tot = 0, mx = 0;
        int mxp = 0;
        for (int p = 0; p < nplan; ++p) {
            tot += plans[p].sp->res_doubles;
            if (plans[p].sp->res_doubles > mx) {
                mx = plans[p].sp->res_doubles;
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
                         plans[mxp].sp->g1.size(),
                         plans[mxp].sp->g2.size(),
                         RES_BUDGET * 8 / 1e9);
        }
    }

    // Phase 2 (sequential): pack sub-plans into byte-bounded chunks (d_res ≤ ~RES_BUDGET), remap local
    // indices to the chunk-global pools, run the executor, unpack. A key's sub-plans may span chunks, so the
    // unpack accumulates into result[key] (add to an existing (bra,ket) block, else push) — accmap tracks
    // which result block each (keyidx, bra, ket) lives in across chunks.
    // A/B stash (when the layout fits stash_cap): each A/B output block of the per-key plans gets its offset
    // (doubles) in ab_ctx's buffer from the layout, the chunk loop accumulates it there (keep), the family
    // programs write their members' slots, and ab_layout (keyed {family,k0..3,bra,ket}) reports the offsets.
    // A block that several sub-plans contribute to has one offset (the keep sums the contributions, as the
    // host unpack does). Without the stash: no keep, no layout, and the P/Q forming uploads its A/B sources.
    std::map<std::array<int, 3>, std::size_t> ab_off; // (keyidx,bra,ket) → offset (doubles) in ab_ctx
    if (stash) {
        for (int p = 0; p < nplan; ++p) {
            const int kind = ab_kind(plans[p].keyidx);
            if (kind < 0)
                continue;
            const std::array<int, 5>& fk = keyList[plans[p].keyidx];
            const SubPlan& sp = *plans[p].sp;
            for (std::size_t li = 0; li < sp.out_bk.size(); ++li)
                ab_off.emplace(std::array<int, 3>{plans[p].keyidx, sp.out_bk[li][0], sp.out_bk[li][1]},
                               static_cast<std::size_t>(lay.offset(kind == 0 ? OpKind::A : OpKind::B,
                                                                   {fk[1], fk[2], fk[3], fk[4]},
                                                                   sp.out_bk[li][0],
                                                                   sp.out_bk[li][1])));
        }
        CProfScope _a("grow/ab_alloc");
        ab_ctx->alloc_resident(lay.total);
        if (ab_layout) {
            for (const auto& kv : ab_off) {
                const std::array<int, 5>& fk = keyList[kv.first[0]];
                (*ab_layout)[{fk[0], fk[1], fk[2], fk[3], fk[4], kv.first[1], kv.first[2]}] = kv.second;
            }
            for (const GrowFamily& f : gfams)
                for (std::size_t m = 0; m < f.members.size(); ++m) {
                    const std::array<int, 5>& fk = keyList[static_cast<std::size_t>(f.members[m])];
                    const long base = lay.member_offset(f.out_kind, {fk[1], fk[2], fk[3], fk[4]});
                    for (const int q : f.member_outs[m]) {
                        const GrowFamily::Out& o = f.outs[static_cast<std::size_t>(q)];
                        (*ab_layout)[{fk[0], fk[1], fk[2], fk[3], fk[4], o.bra, o.ket}] =
                            static_cast<std::size_t>(base + o.off);
                    }
                }
        }
        run_grow_families(gfams, keyList, lay, ab_ctx->stash_buffer(), RES_BUDGET, result, !ab_stub_only);
        for (const GrowFamily& f : gfams)
            g_fap_family_flops[keyList[static_cast<std::size_t>(f.members.front())][0]] +=
                f.flops * static_cast<double>(f.members.size());
        if (ab_stack)
            *ab_stack = std::make_shared<const StackLayout>(std::move(lay));
    }

    // The S/H group programs. Above one rank they add into the completion's slabs, in slab order, and each
    // slab's completion starts once its keys are done (before the per-key work, which has no S/H keys left);
    // on one rank into a zeroed region in pieces, downloaded into the result.
    if (sh_groups_on) {
        for (const ShGroup& g : sh_groups)
            g_fap_family_flops[keyList[static_cast<std::size_t>(sh_out[static_cast<std::size_t>(g.outs.front())])]
                                      [0]] += g.flops;
        if (sh_dev) {
            std::size_t n = 0;
            for (std::size_t j = 0; j < shs.size(); ++j) {
                ShSlab& sl = shs[j];
                sh_ensure(static_cast<int>(j));
                const std::size_t lo = n;
                std::vector<double*> outp(sh_out.size(), nullptr);
                for (; n < sh_out.size(); ++n) {
                    const ShKey& k =
                        shk[static_cast<std::size_t>(sh_index.at(keyList[static_cast<std::size_t>(sh_out[n])]))];
                    if (k.slab != static_cast<int>(j))
                        break;
                    outp[n] = sl.buf + (k.off - sl.off0);
                }
                run_grow_sh(sh_groups, static_cast<int>(lo), static_cast<int>(n), outp, RES_BUDGET);
                CProfScope _b("grow/sh_reduce");
                sl.ticket = gpu_allreduce_region_begin(sl.buf, static_cast<std::size_t>(sl.len));
                sl.begun = true;
            }
        }
        else {
            // pieces of whole keys within a bounded region
            constexpr long kPiece = long{64} << 20;
            std::vector<std::vector<std::array<int, 2>>> written(sh_out.size());
            {
                std::vector<std::set<std::array<int, 2>>> w(sh_out.size());
                for (const ShGroup& g : sh_groups)
                    for (const int n : g.outs)
                        w[static_cast<std::size_t>(n)].insert(g.written.begin(), g.written.end());
                for (std::size_t n = 0; n < sh_out.size(); ++n)
                    written[n].assign(w[n].begin(), w[n].end());
            }
            std::vector<double> h;
            for (std::size_t lo = 0; lo < sh_out.size();) {
                std::size_t hi = lo;
                long tot = 0;
                std::vector<long> off;
                while (hi < sh_out.size() && (hi == lo || tot + sh_len[hi] <= kPiece)) {
                    off.push_back(tot);
                    tot += sh_len[hi];
                    ++hi;
                }
                double* buf = gpu_region_scratch(static_cast<std::size_t>(std::max(tot, 1L)));
                std::vector<double*> outp(sh_out.size(), nullptr);
                for (std::size_t n = lo; n < hi; ++n)
                    outp[n] = buf + off[n - lo];
                run_grow_sh(sh_groups, static_cast<int>(lo), static_cast<int>(hi), outp, RES_BUDGET);
                CProfScope _u("grow/sh_unpack");
                h.resize(static_cast<std::size_t>(std::max(tot, 1L)));
                gpu_lane_download(h.data(), buf, static_cast<std::size_t>(tot));
                for (std::size_t n = lo; n < hi; ++n) {
                    BlockSparseOp& op = result[keyList[static_cast<std::size_t>(sh_out[n])]];
                    for (const std::array<int, 2>& bk : written[n]) {
                        const int r = C.keptSecs[static_cast<std::size_t>(bk[0])].len,
                                  c = C.keptSecs[static_cast<std::size_t>(bk[1])].len;
                        const double* v = h.data() + off[n - lo] + sh_slot[n]->at(bk);
                        op.bra.push_back(bk[0]);
                        op.ket.push_back(bk[1]);
                        op.blk.emplace_back(r, c, std::vector<double>(v, v + static_cast<long>(r) * c));
                    }
                }
                lo = hi;
            }
        }
    }

    std::map<std::array<int, 3>, int> accmap; // (keyidx, bra, ket) → block index in result[key]
    int ab_next = 0;                          // the first operator key not yet handed to ab_sink
    // a chunk's executor arrays, kept across the chunks (refilled, not reallocated)
    std::vector<int> res_size, res_cols;
    std::vector<ResidentRed> pre_reds, reds;
    std::vector<ResidentGemm> gemms;
    std::vector<int> out_size, out_rows, out_cols;
    struct Unp {
        int keyidx, outidx, bra, ket;
    };
    std::vector<Unp> unp;
    int lo = 0;
    while (lo < nplan) {
        int hi = lo;
        std::size_t rr = 0;
        while (hi < nplan) {
            rr += plans[hi].sp->res_doubles;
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
            C1MAX = std::max(C1MAX, plans[p].sp->c1max);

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
        for (auto* v : {&res_size, &res_cols, &out_size, &out_rows, &out_cols})
            v->clear();
        pre_reds.clear();
        reds.clear();
        gemms.clear();
        unp.clear();
        {
            CProfScope _m("grow/fap_merge"); // phase 2 remap (local→global pool indices)
            // Per sub-plan its first slot in every pool and list (prefix sums) and its operands' global
            // indices (deduplicated by host buffer, in order of first use); then the sub-plans write their
            // entries at their places in parallel.
            const int npl = hi - lo;
            std::optional<CProfScope> part;
            part.emplace("grow/fap_merge/ops"); // the offsets and the operand pool (serial)
            std::vector<std::array<std::size_t, 5>> at(static_cast<std::size_t>(npl) + 1); // res, out, pre, gemm, red
            std::vector<std::vector<int>> gop(static_cast<std::size_t>(npl));
            // a family member's source blocks and weights (none for the key that was planned)
            const auto member_srcs = [&](const PlanRef& r) -> const std::vector<const SContrib*>* {
                return r.keyidx != r.sp->keyidx ? &bykey.at(keyList[r.keyidx]) : nullptr;
            };
            // a sub-plan's C-block entries in the pool, once per chunk for all the keys that run it
            std::unordered_map<const SubPlan*, std::vector<int>> cglob;
            for (int q = 0; q < npl; ++q) {
                const SubPlan& pl = *plans[lo + q].sp;
                const std::vector<const SContrib*>* cs = member_srcs(plans[lo + q]);
                const std::array<std::size_t, 5>& a = at[static_cast<std::size_t>(q)];
                at[static_cast<std::size_t>(q) + 1] = {a[0] + pl.res_size.size(),
                                                       a[1] + pl.out_size.size(),
                                                       a[2] + pl.pre_reds.size(),
                                                       a[3] + pl.g1.size() + pl.g2.size(),
                                                       a[4] + pl.reds.size()};
                std::vector<int>& g = gop[static_cast<std::size_t>(q)];
                g.resize(pl.lop.size());
                std::vector<int>& cg = cglob[&pl];
                if (cg.size() != pl.lop.size()) {
                    cg.assign(pl.lop.size(), -1);
                    for (std::size_t i = 0; i < pl.lop.size(); ++i)
                        if (pl.lsrc[i][0] < 0)
                            cg[i] = add_op(pl.lop[i]);
                }
                for (std::size_t i = 0; i < pl.lop.size(); ++i) {
                    const auto [ci, x] = pl.lsrc[i];
                    g[i] = ci < 0
                               ? cg[i]
                               : add_op(cs ? operand_handle(*(*cs)[static_cast<std::size_t>(ci)]->src, x) : pl.lop[i]);
                }
            }
            const std::array<std::size_t, 5>& tot = at[static_cast<std::size_t>(npl)];
            part.emplace("grow/fap_merge/alloc");
            res_size.resize(tot[0]);
            res_cols.resize(tot[0]);
            out_size.resize(tot[1]);
            out_rows.resize(tot[1]);
            out_cols.resize(tot[1]);
            unp.resize(tot[1]);
            pre_reds.resize(tot[2]);
            gemms.resize(tot[3]);
            reds.resize(tot[4]);
            part.emplace("grow/fap_merge/fill");
            const bool count_flops =
                run.cfg.debug || cprof_on(); // per-family GEMM work: what distributing a family buys
            std::vector<double> flq(count_flops ? static_cast<std::size_t>(npl) : 0, 0.0);
#pragma omp parallel for schedule(dynamic, 16)
            for (int q = 0; q < npl; ++q) {
                const SubPlan& pl = *plans[lo + q].sp;
                const int keyidx = plans[lo + q].keyidx;
                const std::vector<const SContrib*>* cs = member_srcs(plans[lo + q]);
                const std::array<std::size_t, 5>& a = at[static_cast<std::size_t>(q)];
                const std::vector<int>& g = gop[static_cast<std::size_t>(q)];
                const int res_base = static_cast<int>(a[0]);
                const int out_base = static_cast<int>(a[1]);
                if (count_flops) {
                    double fl = 0.0;
                    for (const ResidentGemm& x : pl.g1)
                        fl += 2.0 * x.m * x.n * x.k;
                    for (const ResidentGemm& x : pl.g2)
                        fl += 2.0 * x.m * x.n * x.k;
                    flq[static_cast<std::size_t>(q)] = fl;
                }
                std::copy(pl.res_size.begin(), pl.res_size.end(), res_size.begin() + static_cast<long>(a[0]));
                std::copy(pl.res_cols.begin(), pl.res_cols.end(), res_cols.begin() + static_cast<long>(a[0]));
                std::size_t w = a[2];
                for (std::size_t i = 0; i < pl.pre_reds.size(); ++i) {
                    ResidentRed r = pl.pre_reds[i];
                    r.res_src = g[static_cast<std::size_t>(r.res_src)];
                    r.out_idx += res_base;
                    if (cs) // its own contribution (two contributions may read one block, each with its weight)
                        r.weight = cweight(*(*cs)[static_cast<std::size_t>(pl.pre_src[i][0])], pl.pre_src[i][1]);
                    pre_reds[w++] = r;
                }
                w = a[3];
                for (ResidentGemm x : pl.g1) { // A: a formed fac (res) or a stored block read in place (op)
                    x.a_idx = x.a_pool == 0 ? g[static_cast<std::size_t>(x.a_idx)] : x.a_idx + res_base;
                    x.b_idx = g[static_cast<std::size_t>(x.b_idx)];
                    x.c_idx += res_base;
                    gemms[w++] = x;
                }
                for (ResidentGemm x : pl.g2) {
                    x.a_idx = g[static_cast<std::size_t>(x.a_idx)];
                    x.b_idx += res_base;
                    x.c_idx += res_base;
                    x.color += C1MAX;
                    gemms[w++] = x;
                }
                w = a[4];
                for (std::size_t i = 0; i < pl.reds.size(); ++i) {
                    ResidentRed r = pl.reds[i];
                    r.res_src += res_base;
                    r.out_idx += out_base;
                    if (cs && pl.red_src[i][0] >= 0) // a fac read in place: the key's weight on the reduction
                        r.weight = pl.red_w0[i]
                                   * cweight(*(*cs)[static_cast<std::size_t>(pl.red_src[i][0])], pl.red_src[i][1]);
                    reds[w++] = r;
                }
                std::copy(pl.out_size.begin(), pl.out_size.end(), out_size.begin() + static_cast<long>(a[1]));
                std::copy(pl.out_rows.begin(), pl.out_rows.end(), out_rows.begin() + static_cast<long>(a[1]));
                std::copy(pl.out_cols.begin(), pl.out_cols.end(), out_cols.begin() + static_cast<long>(a[1]));
                for (std::size_t li = 0; li < pl.out_bk.size(); ++li)
                    unp[a[1] + li] = {keyidx, out_base + static_cast<int>(li), pl.out_bk[li][0], pl.out_bk[li][1]};
            }
            for (int q = 0; q < static_cast<int>(flq.size()); ++q)
                g_fap_family_flops[keyList[plans[lo + q].keyidx][0]] += flq[static_cast<std::size_t>(q)];
        } // close grow/fap_merge

        // A/B stash (only when it fits the cap): this chunk's A/B output blocks are also
        // accumulated into ab_ctx's device buffer (keep), where the P/Q forming and the next grow read
        // them. If not stashed, keep is empty.
        const bool ab_stashed = stash;
        const bool ab_dev_only = stash && ab_stub_only; // the kept A/B are not downloaded
        std::vector<std::array<long, 5>> keep;          // {out_idx, ab_ctx offset, 1, 0, 0} (contiguous)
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
                                      route.empty() ? nullptr : &route,
                                      ab_dev_only);
        }
        {
            CProfScope _u("grow/fap_unpack");
            for (const Unp& u : unp) {
                if (sh_dev && sh_of(u.keyidx) >= 0)
                    continue; // routed to the device region
                if (ab_dev_only && ab_kind(u.keyidx) >= 0)
                    continue; // in the stash only; stubbed below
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
                bs_sort_blocks(full); // the order of the in-memory A/B (take_projected)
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
    // A/B kept on the device only: each operator becomes an offloaded stub of its stash blocks, (bra, ket)
    // ordered, with the diagonals gathered from the stash in one pass.
    if (stash && ab_stub_only) {
        CProfScope _s("grow/ab_stubs");
        const StackLayout& L = ab_stack && *ab_stack ? **ab_stack : lay; // the layout moved out above
        std::vector<std::vector<std::array<long, 3>>> blocks(static_cast<std::size_t>(nop)); // {bra, ket, off}
        for (const auto& [k, o] : ab_off)
            blocks[static_cast<std::size_t>(k[0])].push_back({k[1], k[2], static_cast<long>(o)});
        for (const GrowFamily& f : gfams)
            for (std::size_t m = 0; m < f.members.size(); ++m) {
                const std::array<int, 5>& fk = keyList[static_cast<std::size_t>(f.members[m])];
                const long base = L.member_offset(f.out_kind, {fk[1], fk[2], fk[3], fk[4]});
                for (const int q : f.member_outs[m]) {
                    const GrowFamily::Out& o = f.outs[static_cast<std::size_t>(q)];
                    blocks[static_cast<std::size_t>(f.members[m])].push_back({o.bra, o.ket, base + o.off});
                }
            }
        // The operators with blocks in key order, their stubs and their first block and diagonal element
        // in the download order; then every stub is built on its own.
        std::vector<int> sops;
        std::vector<BlockSparseOp*> sdst;
        std::vector<long> boff{0}, doff{0};
        for (int op = 0; op < nop; ++op) {
            const std::vector<std::array<long, 3>>& bl = blocks[static_cast<std::size_t>(op)];
            if (bl.empty())
                continue;
            long nd = 0;
            for (const std::array<long, 3>& b : bl)
                nd += std::min(C.keptSecs[static_cast<std::size_t>(b[0])].len,
                               C.keptSecs[static_cast<std::size_t>(b[1])].len);
            sops.push_back(op);
            sdst.push_back(&result[keyList[op]]);
            boff.push_back(boff.back() + static_cast<long>(bl.size()));
            doff.push_back(doff.back() + nd);
        }
        const long ns = static_cast<long>(sops.size());
        std::vector<std::array<long, 3>> spec(static_cast<std::size_t>(boff.back()));
#pragma omp parallel for schedule(dynamic, 8)
        for (long i = 0; i < ns; ++i) {
            std::vector<std::array<long, 3>>& bl = blocks[static_cast<std::size_t>(sops[static_cast<std::size_t>(i)])];
            std::sort(bl.begin(), bl.end());
            BlockSparseOp& st = *sdst[static_cast<std::size_t>(i)];
            st = BlockSparseOp();
            st.why = StubWhy::Offloaded;
            st.bra.reserve(bl.size());
            st.ket.reserve(bl.size());
            st.vrows.reserve(bl.size());
            st.vcols.reserve(bl.size());
            st.blk.reserve(bl.size());
            std::array<long, 3>* sp = spec.data() + boff[static_cast<std::size_t>(i)];
            for (const std::array<long, 3>& b : bl) {
                const int r = C.keptSecs[static_cast<std::size_t>(b[0])].len;
                const int c = C.keptSecs[static_cast<std::size_t>(b[1])].len;
                st.bra.push_back(static_cast<int>(b[0]));
                st.ket.push_back(static_cast<int>(b[1]));
                st.vrows.push_back(r);
                st.vcols.push_back(c);
                st.blk.emplace_back(std::min(r, c), 1, 0.0);
                *sp++ = {b[2], std::min(r, c), c};
            }
        }
        std::vector<double> diag(static_cast<std::size_t>(doff.back()));
        gpu_download_diags(ab_ctx->stash_buffer(), spec, diag.data());
#pragma omp parallel for schedule(dynamic, 8)
        for (long i = 0; i < ns; ++i) {
            const double* at = diag.data() + doff[static_cast<std::size_t>(i)];
            for (DenseMatrix& d : sdst[static_cast<std::size_t>(i)]->blk) {
                std::copy(at, at + d.rows(), d.data().begin());
                at += d.rows();
            }
        }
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

namespace {
// A device grow's recipe with its key grouping. The recipe points into bx and the grouping into the
// recipe, so the object is built in place and never moved.
struct GrowPre {
    BSBlock bx;
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots; // shared across families (each comp_*_recipe dedups dots into it)
    std::vector<SGroup> groups;
    std::vector<ShClassGroup> cgroups;
    GrowKeys keys;
    explicit GrowPre(const RenormBlock& X) : bx(bs_block(X)) {}
};

// The grow's recipe and its key grouping. With src_ctx and the S/H group programs, the S cross terms
// over X's A/B come in class form: a group reads the rows this rank owns from its stacked class, and a
// row outside the stack goes to the recipe.
std::unique_ptr<GrowPre> grow_pre_of(const RunContext& run,
                                     const RenormBlock& X,
                                     int p,
                                     const Integrals& ints,
                                     const std::vector<int>& externals,
                                     bool sysSide,
                                     const GpuBondCtx* src_ctx) {
    auto g = std::make_unique<GrowPre>(X);
    const bool classes = src_ctx && gpu_available();
    {
        CProfScope _r("grow/recipe");
        comp_grow_recipe(run,
                         X,
                         p,
                         ints,
                         externals,
                         g->bx,
                         sysSide,
                         g->recipe,
                         g->dots,
                         false,
                         classes ? &g->groups : nullptr);
        const Distribution& dist = run.dist;
        for (const SGroup& G : g->groups) {
            const OpStore<std::array<int, 4>>& st = G.kind == OpKind::A ? X.A : X.B;
            ShClassGroup cg;
            cg.g = &G;
            cg.base = src_ctx->stacked_class(X.id, G.kind, G.s, G.t, &cg.cls);
            const std::size_t nm = G.members.size();
            for (std::size_t r = 0; r < nm; ++r) {
                const auto it = st.m.find(G.members[r]);
                if (it == st.m.end() || (dist.size() > 1 && sh_source_owner(dist, it->second, X) != dist.rank()))
                    continue;
                if (cg.base) {
                    const std::array<int, 2> ij{G.members[r][0], G.members[r][1]};
                    const auto m = std::lower_bound(cg.cls->members.begin(), cg.cls->members.end(), ij);
                    if (m != cg.cls->members.end() && *m == ij) {
                        cg.row.push_back(static_cast<int>(r));
                        cg.member.push_back(static_cast<int>(m - cg.cls->members.begin()));
                        cg.src.push_back(&it->second);
                        continue;
                    }
                }
                for (std::size_t c = 0; c < G.keys.size(); ++c) {
                    const double w = G.W[r + nm * c];
                    if (w == 0.0)
                        continue;
                    SContrib x{G.keys[c], G.did, &it->second, w, G.tr, G.parBra, G.parKet, G.family};
                    x.hc_pair = G.hc_pair;
                    x.two_k_src = G.two_k_src;
                    x.two_k_dot = G.two_k_dot;
                    x.two_k_out = G.two_k_out;
                    g->recipe.push_back(x);
                }
            }
            if (!cg.row.empty())
                g->cgroups.push_back(std::move(cg));
        }
    }
    CProfScope _f("grow/families");
    g->keys = group_grow_keys(run, g->recipe, &g->cgroups);
    return g;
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
    std::shared_ptr<const StackLayout>* ab_stack,
    bool ab_stub_only) {
    std::unique_ptr<GrowPre> g = grow_pre_of(run, X, p, ints, externals, /*sysSide=*/true, src_ctx);
    {
        CProfScope _r("grow/release_mv");
        gpu_bs_release_matvec_buffers(); // matvec done for this bond → free its pool so the grow reuses the VRAM
    }
    return form_and_project_facs_gpu(run,
                                     g->recipe,
                                     g->dots,
                                     g->bx.secs,
                                     C,
                                     ab_ctx,
                                     ab_layout,
                                     src_ctx,
                                     stash_cap,
                                     shd,
                                     ab_sink,
                                     ab_stack,
                                     ab_stub_only,
                                     &g->keys);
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
    std::shared_ptr<const StackLayout>* ab_stack,
    bool ab_stub_only) {
    std::unique_ptr<GrowPre> g = grow_pre_of(run, X, p, ints, externals, /*sysSide=*/false, src_ctx);
    {
        CProfScope _r("grow/release_mv");
        gpu_bs_release_matvec_buffers(); // matvec done for this bond → free its pool so the grow reuses the VRAM
    }
    return form_and_project_facs_gpu(run,
                                     g->recipe,
                                     g->dots,
                                     g->bx.secs,
                                     C,
                                     ab_ctx,
                                     ab_layout,
                                     src_ctx,
                                     stash_cap,
                                     shd,
                                     ab_sink,
                                     ab_stack,
                                     ab_stub_only,
                                     &g->keys);
}

} // namespace compop
