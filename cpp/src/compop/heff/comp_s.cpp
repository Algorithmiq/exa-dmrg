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

// Device forming of the matvec's complementary S: the reduce-only factor builders and the Δq device-region
// reduce with its slab pipeline, plus the forming counters of the profile.
#include "compop/algebra/dotblocks.hpp"
#include "compop/memory/query.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/util/run_context.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/algebra/resident_exec.hpp"
#include "compop/backend/device.hpp"
#include "compop/backend/kernels.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/site.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/heff/forming_internal.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/lawcount.hpp"
#include "compop/util/profiler.hpp"

namespace compop {

namespace detail {
// Shared device-resident reduction for forming a family's factor lists (cre/A/B/S/H) on the GPU: one
// out block per (key, dot-id, out-bra, out-ket); each contribution adds its sector blocks with its
// (parity-folded) weight and optional transpose. Returns one DotOp per distinct key, each with one Fac
// (block, dot) per dot-id — the consolidated factor list (empty-block factors dropped). Keys with no
// non-empty contribution are absent; the caller fills in any its family expects (so the key set matches
// the CPU build). Integral weights live in the reduction (no integrals on the GPU).
// keep_dev != nullptr: accumulate each output block into the caller's device region at
// region_off[okey] (contiguous whole-block), for the matvec-S device-region reduce. With
// keep_only, skip the per-block host download and return {} — the caller reduces + downloads the
// region itself. region_off must cover every output block (the Δq layout is a superset).
std::map<std::array<int, 4>, DotOp> reduce_facs_gpu(const RunContext& run,
                                                    const std::vector<SContrib>& recipe,
                                                    const std::vector<DenseMatrix>& dots,
                                                    const std::vector<SecRange>& secs,
                                                    int M,
                                                    bool pad_facs,
                                                    double* keep_dev,
                                                    const std::map<std::array<int, 7>, long>* region_off,
                                                    bool keep_only,
                                                    const GpuBondCtx* ctx) {
    auto parity = [&](int sec) { return (secs[sec].q.n & 1) ? -1.0 : 1.0; };
    const SymmetryRules& rules = run.sym;
    const bool su2 = rules.spin_adapted();
    OpPool op;
    std::vector<int> out_size, out_rows, out_cols;
    // O(1) lookup — the recipe loop hits this once per (contribution, source block), millions of
    // times per bond; an ordered std::map's log-n array compares would dominate the compS host cost.
    // Consumers below iterate a sorted snapshot, so the emitted structures come out in key order,
    // as an ordered-map walk would emit them.
    std::unordered_map<std::array<int, 7>, int, ArrayHash> outmap;
    std::vector<ResidentRed> reds;
    for (const SContrib& c : recipe) {
        const BlockSparseOp& src = *c.src;
        for (int x = 0; x < src.nblocks(); ++x) {
            double w = c.w;
            if (c.parBra)
                w *= parity(src.bra[x]); // sector-constant ±1 (bx.PX)
            if (c.parKet)
                w *= parity(src.ket[x]);
            const int ob = c.tr ? src.ket[x] : src.bra[x]; // transpose swaps bra/ket
            const int ok = c.tr ? src.bra[x] : src.ket[x];
            if (su2 && c.tr) // the adjoint tensor's per-block scale
                w *= rules.c_adj(secs[ob].q.two_sz, secs[ok].q.two_sz, c.two_k_src);
            // Virtual dims: a stub A/B source (host-offload) stores only its diagonal — shapes
            // must come from brows/bcols (== blk dims for full blocks) and data from the ctx.
            const int rows = c.tr ? src.bcols(x) : src.brows(x);
            const int cols = c.tr ? src.brows(x) : src.bcols(x);
            const std::array<int, 7> okey{c.key[0], c.key[1], c.key[2], c.key[3], c.did, ob, ok};
            auto oit = outmap.find(okey);
            int oidx;
            if (oit == outmap.end()) {
                oidx = static_cast<int>(out_size.size());
                out_size.push_back(rows * cols);
                out_rows.push_back(rows);
                out_cols.push_back(cols);
                outmap.emplace(okey, oidx);
            }
            else {
                oidx = oit->second;
            }
            // Zero-weight contributions exist only to make the output structure rank-uniform
            // (filter_sh_recipe keeps foreign-owned ones at w = 0): the slot above suffices — the
            // read would add exactly zero, would upload the source for nothing, and under a
            // distributed store the foreign values it reads do not exist.
            if (c.w == 0.0)
                continue;
            ResidentRed r;
            // Virtual size (== data().size() for full blocks): a stub's pool entry must cover
            // the full block the ctx-resident device copy holds.
            r.res_src = op.add_ptr(src.blk[x].data().data(), rows * cols, src.shell(), operand_id(src, x));
            r.out_idx = oidx;
            r.weight = w;
            r.src_pool = 0;
            r.transpose = c.tr;
            r.rows = rows;
            r.cols = cols;
            reds.push_back(r);
        }
    }
    // Sorted snapshot (== std::map iteration order) for every consumer below — the keep list and
    // the host fac assembly emit in one deterministic key order.
    std::vector<std::pair<std::array<int, 7>, int>> outs(outmap.begin(), outmap.end());
    std::sort(outs.begin(), outs.end());
    std::vector<std::vector<double>> out;
    // A rank owning no contribution of this call (every entry zero-weight) still needs its
    // structural outputs: zero blocks for the host assembly, nothing for the pre-zeroed region.
    // The executor's empty-reds path would return without sizing `out`.
    if (reds.empty() && !keep_dev) {
        out.resize(out_size.size());
        for (std::size_t j = 0; j < out_size.size(); ++j)
            out[j].assign(static_cast<std::size_t>(out_size[j]), 0.0);
    }
    if (keep_dev) {
        // Stash each output block into the caller's rank-uniform device region (whole-block copy —
        // height 1 ⇒ src/dst pitch unused). The region layout is enumerated from the Δq structure, so
        // it is identical on every rank; owner-partial values land at fixed offsets, un-touched slots
        // stay zero (the caller's alloc_resident zeroes them) → gpu_allreduce_region sums correctly.
        std::vector<std::array<long, 5>> keep;
        keep.reserve(outs.size());
        for (const auto& kv : outs) {
            const auto it = region_off->find(kv.first);
            // Every output block must have a region slot: the caller's Δq layout enumerates every
            // allowed sector pair for every (key, did) in the recipe (zero-dot contributions are
            // pruned before it is built). A miss means a contribution whose block Δq disagrees with
            // its dot's Δq — summing it would produce a wrong operator; dropping it silently would
            // hide that. Fail loud with the offending block's coordinates.
            if (it == region_off->end()) {
                const auto& k = kv.first;
                char msg[160];
                std::snprintf(msg,
                              sizeof msg,
                              "reduce_facs_gpu: output block outside the Δq region layout "
                              "(key={%d,%d,%d,%d} did=%d bra-sec=%d ket-sec=%d)",
                              k[0],
                              k[1],
                              k[2],
                              k[3],
                              k[4],
                              k[5],
                              k[6]);
                throw std::runtime_error(msg);
            }
            keep.push_back({kv.second, it->second, 1, 0, 0});
        }
        if (!reds.empty())
            gpu_resident_batched_gemm(op.ops,
                                      /*res_size=*/{},
                                      /*gemms=*/{},
                                      out,
                                      out_size,
                                      reds,
                                      ctx,
                                      /*pre_reds=*/{},
                                      /*keep_dev=*/keep_dev,
                                      keep,
                                      /*keep_only=*/keep_only);
        if (keep_only)
            return {}; // the caller reads the reduced region, not the host outops
    }
    else if (!reds.empty()) {
        gpu_resident_batched_gemm(op.ops, /*res_size=*/{}, /*gemms=*/{}, out, out_size, reds, ctx);
    }

    std::map<std::array<int, 5>, BlockSparseOp> blocks; // (key0..3, did) → BlockSparseOp
    // Rank-uniform fac structure (pad_facs, multi-rank matvec-S): pre-register a fac for every
    // (key, did) that appears in the recipe — even one whose sources are all empty on this rank
    // (owner-filtered zero-weight non-owned) so it produced no output block. The recipe is
    // identical on every rank (zero-weight keeps every contribution), so the resulting per-operator
    // fac list matches for the order-aligned cross-rank merge (compop_allreduce_bsops — the host
    // materialization path stays uniform the same way, via addf_struct's find-or-create fac). Empty
    // padded facs carry no blocks (harmless: no plan terms, no-op in the merge). np=1: not needed
    // (every source non-empty → every (key,did) already has output).
    if (pad_facs && run.comm.size > 1)
        for (const SContrib& c : recipe)
            blocks.emplace(std::array<int, 5>{c.key[0], c.key[1], c.key[2], c.key[3], c.did}, BlockSparseOp());
    for (const auto& kv : outs) {
        const int oidx = kv.second;
        const std::array<int, 7>& k = kv.first;
        BlockSparseOp& bs = blocks[{k[0], k[1], k[2], k[3], k[4]}];
        bs.bra.push_back(k[5]);
        bs.ket.push_back(k[6]);
        DenseMatrix m(out_rows[oidx], out_cols[oidx], 0.0);
        std::copy(out[oidx].begin(), out[oidx].end(), m.data().begin());
        bs.blk.push_back(std::move(m));
    }
    std::map<std::array<int, 4>, DotOp> outops;
    for (auto& kv : blocks) {
        const std::array<int, 5>& k = kv.first;
        DotOp& O = outops[{k[0], k[1], k[2], k[3]}];
        if (O.secs.empty()) {
            O.secs = secs;
            O.M = M;
        }
        Fac f;
        f.block = std::move(kv.second);
        f.dot = dots[k[4]]; // k[4] = did
        f.coeff = 1.0;
        O.facs.push_back(std::move(f));
    }
    return outops;
}
} // namespace detail
using detail::reduce_facs_gpu;

namespace {
// Repack a 4-int-keyed family map (from reduce_facs_gpu, keyed {i,s,0,0}) into the {i,s} complementary-S
// map, creating an empty DotOp for any (external i, spin s) absent from the reduction — so the key set
// matches the CPU build (which pre-creates every {i,s}, possibly with an empty/no-op factor).
std::map<std::array<int, 2>, DotOp> comp_S_repack(std::map<std::array<int, 4>, DotOp>& raw,
                                                  const std::vector<SecRange>& secs,
                                                  int M,
                                                  const std::vector<int>& externals) {
    std::map<std::array<int, 2>, DotOp> Sout;
    for (int i : externals)
        for (int s = 0; s < 2; ++s) {
            auto it = raw.find({i, s, 0, 0});
            if (it != raw.end()) {
                Sout[{i, s}] = std::move(it->second);
            }
            else {
                DotOp O;
                O.secs = secs;
                O.M = M;
                Sout[{i, s}] = std::move(O);
            }
        }
    return Sout;
}

// Counters of the comp-S stack former for the profile's forming rows (contract in
// dotblocks.hpp): the phase times only mean something next to the volume they moved.
double g_csf_cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
double g_csf_work[4] = {0, 0, 0, 0}; // this rank's comp-S forming work by source class (comps_form_work)
} // namespace

// The device reduction of comp_S_recipe_{env,sys}, owner-filtered above one rank (declared in
// algebra/dotblocks.hpp).
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_env_gpu(const RunContext& run,
                                                              const RenormBlock& X,
                                                              int p,
                                                              const Integrals& ints,
                                                              const std::vector<int>& externals,
                                                              const GpuBondCtx* ctx) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _r("compSg/recipe");
        CProfScope _rb("compSg/recipe/build");
        comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots);
        // multi-rank: per-rank partial S from owned contributions (zero-weight non-owned → rank-uniform
        // structure for the flat merge in build_comp). No-op at 1 rank.
        filter_sh_recipe(run.dist, recipe, X, /*zero_weight=*/true);
    }
    std::map<std::array<int, 4>, DotOp> raw;
    {
        CProfScope _f("compSg/form");
        raw = reduce_facs_gpu(run, recipe, dots, bx.secs, bx.M, /*pad_facs=*/true, nullptr, nullptr, false, ctx);
    }
    return comp_S_repack(raw, bx.secs, bx.M, externals);
}
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_sys_gpu(const RunContext& run,
                                                              const RenormBlock& X,
                                                              int p,
                                                              const Integrals& ints,
                                                              const std::vector<int>& externals,
                                                              const GpuBondCtx* ctx) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _r("compSg/recipe");
        CProfScope _rb("compSg/recipe/build");
        comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots);
        // multi-rank: per-rank partial S from owned contributions (zero-weight non-owned → rank-uniform
        // structure for the flat merge in build_comp). No-op at 1 rank.
        filter_sh_recipe(run.dist, recipe, X, /*zero_weight=*/true);
    }
    std::map<std::array<int, 4>, DotOp> raw;
    {
        CProfScope _f("compSg/form");
        raw = reduce_facs_gpu(run, recipe, dots, bx.secs, bx.M, /*pad_facs=*/true, nullptr, nullptr, false, ctx);
    }
    return comp_S_repack(raw, bx.secs, bx.M, externals);
}

void comps_form_counts(double out[8]) {
    for (int i = 0; i < 8; ++i)
        out[i] = g_csf_cnt[i];
}
void comps_form_work(double out[4]) {
    for (int i = 0; i < 4; ++i)
        out[i] = g_csf_work[i];
}

// Device-region reduce of the matvec comp-S: form the S owner-partial into a rank-uniform
// device region (Δq-enumerated layout — identical on every rank, not the owner-dependent
// formed-block set), complete it slab by slab through the Distribution (NCCL/CUDA-aware, in place of the
// host compop_allreduce_bsops), then download + unpack only the (i,s) sub-regions this
// rank owns (Distribution::s_key_owner — the µ S-coupling terms are keyed by the same map, so no other
// S values are ever read here). Foreign (i,s) are returned as empty DotOps (structure-less): their
// coupling terms simply don't exist on this rank's µ list. `recipe` is consumed (owner-filtered
// zero-weight in place, then pruned to the weighted contributions).
// The region is processed in slabs of whole (i,s) keys (the run's comp-S slab budget): it grows as
// K_ext·M²·fill — tens of GB at production bond dimension — and it is a transient of every bond,
// coexisting with the resident stores, the A/B stash and the matvec pools. Slabbing bounds both the
// device scratch and the host download buffer; the slab sequence is derived from the rank-uniform
// layout, so the per-slab collectives stay aligned across ranks.
// The completion is one collective per slab: an all-reduce, or with Distribution::s_slab_directed a
// reduce to the slab's group and a hand-on inside the group. Collective: every rank calls it with the
// same recipe.
// place: the S split of the call's keys (empty: every key whole on its S-key owner); with it a rank
// downloads and returns the rows of its parts. A grid of several columns forms and completes the
// region by columns (comp_s_columns) instead of in slabs. SU(2): the keys are {i, 0} and the factors
// carry their ranks.
std::map<std::array<int, 2>, DotOp> comp_S_region_reduce(const RunContext& run,
                                                         const RenormBlock& X,
                                                         std::vector<SContrib>& recipe,
                                                         const std::vector<DenseMatrix>& dots_in,
                                                         const std::vector<SecRange>& secs,
                                                         int M,
                                                         const std::vector<int>& externals,
                                                         const GpuBondCtx* ctx_in,
                                                         const SPlacer& place) {
    const SymmetryRules& rules = run.sym;
    const Distribution& dist = run.dist;
    const Config& cfg = run.cfg;
    // SU(2): a factor is one dot with one rank pattern (source, dot, coupled), and its region slots
    // follow the source rank, so the slots are keyed by that class: one dot id per (dot, ranks), in
    // order of first appearance (the recipe is the same on every rank).
    const bool su2 = rules.spin_adapted();
    std::vector<DenseMatrix> cls_dots;
    // per class: the source, dot and coupled ranks
    std::vector<std::array<int, 3>> cls_ranks;
    if (su2) {
        std::map<std::array<int, 4>, int> cls;
        for (SContrib& c : recipe) {
            const auto [it, fresh] = cls.try_emplace(std::array<int, 4>{c.did, c.two_k_src, c.two_k_dot, c.two_k_out},
                                                     static_cast<int>(cls_dots.size()));
            if (fresh) {
                cls_dots.push_back(dots_in[static_cast<std::size_t>(c.did)]);
                cls_ranks.push_back({c.two_k_src, c.two_k_dot, c.two_k_out});
            }
            c.did = it->second;
        }
    }
    const std::vector<DenseMatrix>& dots = su2 ? cls_dots : dots_in;
    // X's S held by rows (s_rows): the term of its own S(i, s) is not formed and completed. The holders
    // of its rows send them to the ranks that apply those rows of S'(i, s), which add them as the factor
    // of the term's dot (add_carry below).
    struct Carry {
        std::array<int, 2> key;
        int did;
        double w;
        const BlockSparseOp* src;
    };
    std::vector<Carry> carry;
    if (!X.s_rows.empty() || !X.s_tiles.empty()) {
        if (su2)
            throw std::logic_error("s_rows: the S held by rows is U(1) only");
        std::vector<SContrib> rest;
        rest.reserve(recipe.size());
        for (SContrib& c : recipe) {
            const auto it = X.S.m.find({c.key[0], c.key[1]});
            if (c.family == recipe_code(Fam::S) && it != X.S.m.end() && c.src == &it->second) {
                if (c.tr || c.parBra || c.parKet)
                    throw std::logic_error("s_rows: a transposed or parity-scaled S in the comp-S recipe");
                carry.push_back({{c.key[0], c.key[1]}, c.did, c.w, c.src});
                continue;
            }
            rest.push_back(std::move(c));
        }
        recipe = std::move(rest);
    }
    // Sources the recipe references but no bond context can resolve — the block's own S(i,s) (the
    // carry-over of the frozen side's complementary operators, host-resident on the owner), the
    // parity operator of the one-body carry-over, an A/B block the device window did not keep —
    // would each take the executor's host-upload path, once per entry, and unevenly across ranks (a
    // rank owning many or large such keys forms far longer than one owning few: the arrival skew
    // the slab collectives then wait for). They are uploaded here once per call, distinct sources
    // only, within a budget; whatever exceeds it stays on the executor path. Zero-weight entries
    // (foreign keys kept for the rank-uniform structure) carry no values and are skipped, and so is a
    // stored operator of X another rank owns (SU(2) blocks hold every operator; only its owner reads
    // it).
    GpuBondCtx s_ctx;
    s_ctx.set_parent(ctx_in); // cre/des, the A/B stash and window resolve through the chain
    {
        const std::size_t kSrcBudget = cfg.comps_residual_budget_doubles > 0
                                           ? static_cast<std::size_t>(cfg.comps_residual_budget_doubles)
                                           : std::size_t{1} << 28; // doubles (2 GB)
        std::set<const BlockSparseOp*> seen;
        std::vector<OperandHandle> sb;
        std::size_t used = 0;
        for (const SContrib& c : recipe) {
            if (c.w == 0.0 || !c.src->nblocks() || c.src->shell())
                continue;
            if (su2 && dist.distributed() && c.src->id.get().blk == X.id) {
                const int ow = dist.owner(c.src->id.get());
                if (ow >= 0 && ow != dist.rank())
                    continue;
            }
            if (!seen.insert(c.src).second)
                continue;
            const OperandHandle h0 = operand_handle(*c.src, 0);
            if ((ctx_in && ctx_in->has(h0)) || compop_cd_lookup(h0) || compop_ab_lookup(h0))
                continue;
            std::size_t n = 0;
            for (int x = 0; x < c.src->nblocks(); ++x)
                n += c.src->blk[x].data().size();
            if (used + n > kSrcBudget)
                continue;
            for (int x = 0; x < c.src->nblocks(); ++x)
                sb.push_back({c.src->blk[x].data().data(),
                              static_cast<long>(c.src->blk[x].data().size()),
                              false,
                              operand_id(*c.src, x)});
            used += n;
        }
        if (!sb.empty())
            s_ctx.add(sb);
        if (prof_level() >= 3 && run.comm.rank == 0 && !sb.empty())
            std::fprintf(stderr,
                         "    [compS] residual sources made resident: %zu blocks · %.2f GB\n",
                         sb.size(),
                         used * 8 / 1e9);
    }
    const GpuBondCtx* ctx = &s_ctx;
    const int nsec = static_cast<int>(secs.size());
    using Slot = SSlot;
    SLayout layout;
    long total = 0;
    // A grid of several columns forms by columns from every contribution of the call (comp_s_columns).
    const bool columns = comp_s_by_columns(run);
    {
        CProfScope _r("compSg/recipe"); // owner filter + Δq region layout (host, replicated per rank)
        if (!columns)
            filter_sh_recipe(dist, recipe, X, /*zero_weight=*/true); // owned contributions only (no-op at 1 rank)

        // Δq of each dot (rank-uniform: the 4×4 dot's QN change). The layout below assumes every dot
        // is a pure single-Δq tensor — verified over all non-zero entries: a mixed-Δq dot would make
        // the enumeration wrong and its off-Δq blocks would sum into a wrong S. An all-zero dot
        // (algebraically vanishing site-operator products enter the recipe as a zero 4×4) has no Δq;
        // its contributions are exact no-ops (the dot multiplies the block at consume time), so they
        // are dropped from the recipe up front — identically on every rank (the dots are recipe-built,
        // not data-dependent), keeping the layout and the formed structure rank-uniform.
        // SU(2): the dot is a reduced tensor of one rank, so only its particle-number change is
        // single-valued.
        std::vector<SZ> dqDot(dots.size());
        std::vector<char> dotZero(dots.size(), 1);
        for (std::size_t d = 0; d < dots.size(); ++d) {
            for (int a = 0; a < rules.n_dot_states; ++a)
                for (int b = 0; b < rules.n_dot_states; ++b)
                    if (dots[d](a, b) != 0.0) {
                        SZ dq = rules.dot_qn(a) - rules.dot_qn(b);
                        if (su2)
                            dq = SZ(dq.n, 0);
                        if (dotZero[d]) {
                            dqDot[d] = dq;
                            dotZero[d] = 0;
                        }
                        else if (!(dq == dqDot[d]))
                            throw std::runtime_error("comp_S_region_reduce: mixed-Δq dot in the S recipe");
                    }
        }
        recipe.erase(
            std::remove_if(recipe.begin(), recipe.end(), [&](const SContrib& c) { return dotZero[c.did] != 0; }),
            recipe.end());
        // Keys and the union of dids over all keys (rank-uniform — zero-weight keeps every
        // contribution). The union — not the per-key did set — keeps every key's slot pattern
        // identical, so consecutive keys sit a constant stride apart: the stack-GEMM former writes
        // all keys of a (did, sector-pair) block with one strided GEMM column dimension. A did a
        // key never contributes to (e.g. h(i,p,s) = 0 drops its dot) just forms as zeros and is
        // dropped on unpack like any genuinely-zero pair; the region grows by a few percent.
        std::set<std::array<int, 2>> keysIn;
        std::set<int> didsAll;
        {
            int imax = -1;
            for (const SContrib& c : recipe)
                imax = std::max(imax, c.key[0]);
            // per orbital, spin
            std::vector<std::array<char, 2>> key_seen(static_cast<std::size_t>(imax + 1), {0, 0});
            std::vector<char> did_seen(dots.size(), 0);
            for (const SContrib& c : recipe) {
                key_seen[static_cast<std::size_t>(c.key[0])][static_cast<std::size_t>(c.key[1])] = 1;
                did_seen[static_cast<std::size_t>(c.did)] = 1;
            }
            for (int i = 0; i <= imax; ++i)
                for (int s = 0; s < 2; ++s)
                    if (key_seen[static_cast<std::size_t>(i)][static_cast<std::size_t>(s)])
                        keysIn.insert({i, s});
            for (std::size_t d = 0; d < did_seen.size(); ++d)
                if (did_seen[d])
                    didsAll.insert(static_cast<int>(d));
        }

        // Rank-uniform region layout: per (i,s, did), every Δq-allowed (ob,ok) sector-pair block.
        // dqS = comp-S annihilation QN (ΔN=-1, Δ2Sz=-cre); block Δq = dqS - dq(dot). Genuinely-zero
        // Δq-allowed pairs (no contribution anywhere) form as zeros and are dropped on unpack.
        // Note the s-dependence of dqS: the slot pattern is uniform only within one spin — the
        // former groups its GEMM columns per spin (the key stride within a spin stays constant).
        // SU(2): S is a rank-1/2 annihilator (ΔN = −1); the block part of a class has ΔN = −1 − ΔN(dot)
        // and the class's source rank, its blocks the pairs the triangle rule allows.
        // U(1): the ket sectors of each quantum number, ascending, so a bra sector finds its kets
        // directly (the same pairs in the same order as a scan over all pairs).
        std::map<SZ, std::vector<int>> sec_of;
        if (!su2)
            for (int ok = 0; ok < nsec; ++ok)
                sec_of[secs[ok].q].push_back(ok);
        for (const auto& key : keysIn) {
            const int s = key[1];
            const SZ dqS(-1, s == 0 ? -1 : +1); // = -dq_cre(s)
            for (int did : didsAll) {
                const SZ dqB = dqS - dqDot[did];
                const OpSym symB{-1 - dqDot[did].n, su2 ? cls_ranks[static_cast<std::size_t>(did)][0] : 0};
                // a key enters the layout with its first slot
                std::vector<Slot>* lk = nullptr;
                for (int ob = 0; ob < nsec; ++ob) {
                    const auto add = [&](int ok) {
                        if (!lk)
                            lk = &layout[key];
                        lk->push_back({did, ob, ok, total, secs[ob].len, secs[ok].len});
                        total += static_cast<long>(secs[ob].len) * secs[ok].len;
                    };
                    if (su2) {
                        for (int ok = 0; ok < nsec; ++ok)
                            if (rules.allows(symB, secs[ob].q, secs[ok].q))
                                add(ok);
                        continue;
                    }
                    const auto it = sec_of.find(secs[ob].q - dqB);
                    if (it != sec_of.end())
                        for (const int ok : it->second)
                            add(ok);
                }
            }
        }
        // The zero-weight (non-owned) contributions have served their purpose: the layout above is
        // enumerated from the full recipe, so the region is rank-uniform without executing them. Drop
        // them from the execution — a w=0 axpy adds exactly nothing to the region values, but it
        // uploads its source blocks and runs full-S-sized reductions on every rank (the form
        // bracket would not shrink with np — each rank would pay the whole structural S). What
        // remains executes ~1/np of the work from ~1/np of the sources; untouched slots stay zero
        // and the cross-rank reduce completes them.
        if (!columns)
            recipe.erase(std::remove_if(recipe.begin(), recipe.end(), [](const SContrib& c) { return c.w == 0.0; }),
                         recipe.end());
    }
    // The S split of the call's keys (none: every key whole on its S-key owner) and the rows of a
    // key this rank downloads: its parts, or the whole key when it owns it.
    const SSplit* split = place ? place(layout, dots, cls_ranks) : nullptr;
    const auto own_rows = [&](const std::array<int, 2>& k) -> std::vector<std::pair<int, int>> {
        if (split && split->parts(k[0], k[1]))
            return split->rows(k[0], k[1], dist.rank());
        if (dist.s_key_owned(k[0], k[1]))
            return {{0, nsec}};
        return {};
    };
    // With the bond's S′ panel sink on this call, a key that a rank holds whole stays on the device as the
    // windows of the rank's box (panel_on): copied out of the completed region, never downloaded, its
    // factors returned as named stubs; a key the carry alone reaches (outside the layout) holds its carried
    // windows. The same rule on every rank.
    SPanelSink* const sink = compop_residency().s_panels;
    const bool to_panels = sink && !su2 && sink->X == &X && sink->externals == externals;
    const BoxShape& box = dist.box_shape();
    const auto k_of = [&](int rank) { return box.k_of(dist.grid().col_of(rank)); };
    const auto panel_on = [&](const std::array<int, 2>& k, int rank) {
        if (!to_panels)
            return false;
        if (split && split->parts(k[0], k[1])) {
            const std::vector<std::pair<int, int>> r = split->rows(k[0], k[1], rank);
            return r.size() == 1 && r[0].first == 0 && r[0].second == nsec;
        }
        return layout.count(k) && dist.s_key_owner(k[0], k[1]) == rank;
    };

    // Slab partition: each (i,s) key's slots were appended contiguously above (in the rank-uniform
    // didsAll order), so consecutive keys form a contiguous sub-region that can be formed, completed
    // and unpacked on its own. Slab boundaries fall only between keys, and the per-slab contribution
    // buckets keep the recipe order, so every output block still sees the same contributions in the
    // same sequence — bit-identical to forming the region whole. One key's region (≈ total/(2·K_ext))
    // is the floor.
    struct RKey {
        const std::array<int, 2>* key;
        long slab_off; // this key's offset inside its slab (the region layout is per-slab rebased)
    };
    struct RSlab {
        long len = 0;
        int host = 0; // leader rank of the host that consumes this slab's keys (directed mode)
        std::vector<RKey> keys;
    };
    std::vector<RSlab> slabs;
    // The pipeline holds at least two slab buffers (its depth, below); the run's budget caps the slab
    // (RunMemory::comps_slab_budget). Every rank cuts the same slabs (one collective each).
    const long budget = run.mem.comps_slab_budget();
    // Key order of the partition. Without the directed completion the map order is kept.
    // Directed completion: only one rank ever reads a key's values (Distribution::s_key_owner — the same
    // map build_comp keys the µ S-coupling terms by), so grouping the keys by their owner's host
    // makes every slab the property of a single host. Its completion is then a reduce to that
    // host's leader plus a node-local broadcast, which moves half of what an all-reduce moves while
    // still aggregating inside every host first. Grouping by host rather than by rank keeps the
    // slabs as large as an ungrouped partition's — a per-rank grouping would cut them into a
    // handful of keys each and multiply the collective count instead. Within a host the keys are
    // ordered by (spin, external), which is what the stack former needs — it forms one GEMM column
    // per key of a spin and requires those keys at a constant stride, and keys of one spin all carry
    // the same slot pattern, hence the same length. A key cut into parts takes the slab group of its
    // parts (Distribution::s_parts_group).
    const bool directed = dist.s_slab_directed();
    std::vector<const std::array<int, 2>*> korder;
    korder.reserve(layout.size());
    for (const auto& kv : layout)
        korder.push_back(&kv.first);
    const auto host_of = [&](const std::array<int, 2>* k) {
        if (split)
            if (const std::vector<SPart>* ps = split->parts((*k)[0], (*k)[1]))
                return dist.s_parts_group(*ps);
        return dist.s_slab_group((*k)[0], (*k)[1]);
    };
    if (directed)
        std::stable_sort(korder.begin(), korder.end(), [&](const std::array<int, 2>* a, const std::array<int, 2>* b) {
            const int ha = host_of(a), hb = host_of(b);
            if (ha != hb)
                return ha < hb;
            if ((*a)[1] != (*b)[1])
                return (*a)[1] < (*b)[1];
            return (*a)[0] < (*b)[0];
        });
    for (const std::array<int, 2>* kp : korder) {
        if (columns)
            break;
        const std::vector<Slot>& sl = layout.at(*kp);
        const Slot& last = sl.back();
        const long klen = last.off + static_cast<long>(last.rows) * last.cols - sl.front().off;
        const int hst = directed ? host_of(kp) : 0;
        if (slabs.empty() || slabs.back().host != hst || (slabs.back().len > 0 && slabs.back().len + klen > budget))
            slabs.push_back({0, hst, {}});
        slabs.back().keys.push_back({kp, slabs.back().len});
        slabs.back().len += klen;
    }
    // Bucket the contributions by slab (recipe order preserved within each bucket — see above).
    std::map<std::array<int, 2>, int> keySlab;
    for (std::size_t si = 0; si < slabs.size(); ++si)
        for (const RKey& rk : slabs[si].keys)
            keySlab[*rk.key] = static_cast<int>(si);
    // This rank's share of the forming by source class (A/B, cre/des, S, replicated), each
    // contribution counted with the elements of the region slot it is formed into.
    {
        std::map<std::pair<std::array<int, 2>, int>, double> slot_el;
        for (const auto& kv : layout)
            for (const Slot& sl : kv.second)
                slot_el[{kv.first, sl.did}] += static_cast<double>(sl.rows) * sl.cols;
        std::unordered_map<const BlockSparseOp*, int> cls;
        for (const auto& kv : X.A.m)
            cls.emplace(&kv.second, 0);
        for (const auto& kv : X.B.m)
            cls.emplace(&kv.second, 0);
        for (std::size_t a = 0; a < X.e.orbs.size(); ++a)
            for (int s = 0; s < 2; ++s) {
                if (a < X.cre.size())
                    cls.emplace(&X.cre[a][s], 1);
                if (a < X.des.size())
                    cls.emplace(&X.des[a][s], 1);
            }
        for (const auto& kv : X.S.m)
            cls.emplace(&kv.second, 2);
        for (const SContrib& c : recipe) {
            if (columns && (c.w == 0.0 || sh_contrib_owner(dist, c, X) != dist.rank()))
                continue;
            const auto it = cls.find(c.src);
            const auto sz = slot_el.find({{c.key[0], c.key[1]}, c.did});
            g_csf_work[it == cls.end() ? 3 : it->second] += sz == slot_el.end() ? 0.0 : sz->second;
        }
    }
    std::vector<std::vector<SContrib>> bySlab(slabs.size());
    for (const SContrib& c : recipe) {
        if (columns)
            break;
        const auto it = keySlab.find({c.key[0], c.key[1]});
        // The layout is enumerated from the same (pruned) recipe, so a key without a region has no
        // allowed block: only a source without blocks may contribute to it. Any other miss would
        // mean forming a value with nowhere to put it.
        if (it == keySlab.end() && c.src->nblocks() == 0)
            continue;
        if (it == keySlab.end()) {
            char msg[128];
            std::snprintf(msg,
                          sizeof msg,
                          "comp_S_region_reduce: contribution key {%d,%d} outside the region layout",
                          c.key[0],
                          c.key[1]);
            throw std::runtime_error(msg);
        }
        bySlab[it->second].push_back(c);
    }
    if (!columns) {
        recipe.clear();
        recipe.shrink_to_fit(); // the buckets own the contributions now
    }
    if (prof_level() >= 3 && run.comm.rank == 0 && !columns) {
        long mx = 0;
        for (const RSlab& sb : slabs)
            mx = std::max(mx, sb.len);
        std::fprintf(stderr,
                     "    [compS] region %.2f GB in %zu slab(s), largest %.2f GB\n",
                     total * 8 / 1e9,
                     slabs.size(),
                     mx * 8 / 1e9);
    }

    std::map<std::array<int, 2>, DotOp> Sout;
    for (int i : externals)
        for (int s = 0; s < 2; ++s) {
            DotOp O;
            O.secs = secs;
            O.M = M;
            Sout[{i, s}] = std::move(O);
        }
    // Owned staging for the whole call: one compact pinned area, every downloaded run at a fixed
    // offset, so a slab's download never waits for another slab's and the host rebuild can run
    // once, after the pipeline. Per call every rank owns the same share (region/np), so that
    // deferred rebuild is uniform across ranks — the per-slab share is not, which is why it must
    // not sit between one completion's end and the next one's issue.
    // A downloaded run: the slots [s0, s1) of a key's layout, koff doubles after the key's first
    // slot, len doubles long, staged at `stage`. The slots of the key's rows form one run per dot id
    // (the layout is ordered by dot id, then row); a whole key is one run.
    using ORun = detail::SOwnRun;
    detail::SOwnRuns own_runs;
    long own_total = 0;
    // the keys in staging order
    std::vector<const std::array<int, 2>*> own_order;
    if (columns)
        for (const auto& kv : layout)
            own_order.push_back(&kv.first);
    else
        for (const RSlab& sb : slabs)
            for (const RKey& rk : sb.keys)
                own_order.push_back(rk.key);
    // The keys held as panels: per slot of the layout the offset of its windows in the sink's buffer
    // (every slot has its place, whatever the completed values) and whether the completed region holds a
    // nonzero there.
    struct PanKey {
        std::vector<long> off;
        std::vector<char> nz;
    };
    std::map<std::array<int, 2>, PanKey> pan;
    long pan_total = 0;
    const int my_k = k_of(dist.rank());
    for (const std::array<int, 2>* kp : own_order)
        if (panel_on(*kp, dist.rank())) {
            PanKey& pk = pan[*kp];
            for (const Slot& sl : layout.at(*kp)) {
                pk.off.push_back(pan_total);
                pan_total += box_windows(sl.rows, sl.cols, box, my_k).doubles();
            }
        }
    for (const Carry& c : carry)
        if (!layout.count(c.key) && panel_on(c.key, dist.rank()))
            pan[c.key]; // no slots: its carried windows only
    // The runs staged for the host first; the panel keys' runs after them, staged on the device only
    // (by columns), so the host stage holds own_host doubles.
    long own_host = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (const std::array<int, 2>* kp : own_order) {
            if ((pan.count(*kp) != 0) != (pass == 1))
                continue;
            const RKey rk{kp, 0};
            const std::vector<std::pair<int, int>> rows = own_rows(*rk.key);
            if (rows.empty())
                continue;
            const auto in_rows = [&](int ob) {
                for (const std::pair<int, int>& r : rows)
                    if (ob >= r.first && ob < r.second)
                        return true;
                return false;
            };
            const std::vector<Slot>& sl = layout.at(*rk.key);
            const int n = static_cast<int>(sl.size());
            std::vector<ORun>& runs = own_runs[rk.key];
            for (int a = 0; a < n;) {
                if (!in_rows(sl[a].ob)) {
                    ++a;
                    continue;
                }
                int b = a + 1;
                while (b < n && in_rows(sl[b].ob))
                    ++b;
                const long len = sl[b - 1].off + static_cast<long>(sl[b - 1].rows) * sl[b - 1].cols - sl[a].off;
                runs.push_back({a, b, sl[a].off - sl.front().off, len, own_total});
                own_total += len;
                a = b;
            }
        }
        if (pass == 0)
            own_host = own_total;
    }
    double* stage = gpu_pinned_stage(static_cast<std::size_t>(std::max(own_host, 1L)));
    std::unique_ptr<double[]> stage_fallback; // no pinned memory: plain host + synchronous copies
    if (!stage) {
        stage_fallback.reset(new double[static_cast<std::size_t>(std::max(own_host, 1L))]);
        stage = stage_fallback.get();
    }
    // the keys downloaded, in download order
    std::vector<const std::array<int, 2>*> own_items;
    long call_unres = 0;     // residual entries whose source had no device copy, this call
    long call_unres_val = 0; // of those, the ones whose source carries values (a host upload each)
    // The value-carrying unresolved sources by identity (the recipe's family tag names the recipe,
    // not the source): the block's own S store, its cre/des, its A/B, or anything else.
    long call_unres_kind[4] = {0, 0, 0, 0}; // S, cre/des, A/B, other
    std::set<const BlockSparseOp*> src_S, src_cd, src_AB;
    for (const auto& kv : X.S.m)
        src_S.insert(&kv.second);
    for (const auto& v : X.cre)
        for (const auto& o : v)
            src_cd.insert(&o);
    for (const auto& v : X.des)
        for (const auto& o : v)
            src_cd.insert(&o);
    for (const auto& kv : X.A.m)
        src_AB.insert(&kv.second);
    for (const auto& kv : X.B.m)
        src_AB.insert(&kv.second);
    auto finish_slab = [&](const RSlab& sb, double* base) {
        dist.s_slab_hand_on(base, static_cast<std::size_t>(sb.len), sb.host);
    };
    // The panel keys' windows: the sink's buffer (pan_total doubles of slot windows, then the carried
    // windows received), allocated before the forming.
    double* pan_base = nullptr;
    // the keys whose windows were taken, in that order, and their slots' nonzero flags (fill diagnostics)
    std::vector<const std::array<int, 2>*> pan_items;
    // Copies a completed panel key's windows into the sink's buffer: kbase is the device address of the
    // key's first slot, its slots at their layout offsets. A slot without a nonzero element is not copied
    // (its windows stay zero) and leaves the key's structure, as on the host.
    auto pan_copy = [&](const std::array<int, 2>* kp, const double* kbase) {
        CProfScope _p("compSg/panels");
        PanKey& pk = pan.at(*kp);
        const std::vector<Slot>& sls = layout.at(*kp);
        const long kbeg = sls.front().off;
        std::vector<std::array<long, 2>> nzs;
        nzs.reserve(sls.size());
        for (const Slot& sl : sls)
            nzs.push_back({sl.off - kbeg, static_cast<long>(sl.rows) * sl.cols});
        gpu_segments_nonzero(kbase, nzs, pk.nz);
        std::vector<std::array<long, 3>> segs;
        for (std::size_t x = 0; x < sls.size(); ++x) {
            if (!pk.nz[x])
                continue;
            const Slot& sl = sls[x];
            const BoxWindows w = box_windows(sl.rows, sl.cols, box, my_k);
            const long src = sl.off - kbeg, dst = pk.off[x];
            if (w.win[3] == sl.cols) // whole rows: one run
                segs.push_back(
                    {dst, src + static_cast<long>(w.win[0]) * sl.cols, static_cast<long>(w.win[2]) * sl.cols});
            else if (w.win[3] > 0)
                for (int r = 0; r < w.win[2]; ++r)
                    segs.push_back({dst + static_cast<long>(r) * w.win[3],
                                    src + static_cast<long>(w.win[0] + r) * sl.cols + w.win[1],
                                    w.win[3]});
            if (w.win2[2] > 0) // whole rows: one run
                segs.push_back({dst + static_cast<long>(w.win[2]) * w.win[3],
                                src + static_cast<long>(w.win2[0]) * sl.cols,
                                static_cast<long>(w.win2[2]) * w.win2[3]});
        }
        if (!segs.empty())
            gpu_region_copy_batched(pan_base, kbase, segs);
        pan_items.push_back(kp);
    };
    // Queue one completed slab's owned runs to the download lane. Only s_key_owner(i,s)'s rank, or
    // with the S split the ranks of its parts, ever read S(i,s) values (the µ S-coupling terms are
    // keyed by the same function in build_comp; the plan's term slice, the host-matvec fallback slice
    // and the term-sliced diagonal all follow it). Foreign (i,s) stay pre-created empty DotOps — their
    // emit produces no terms on this rank. Each run is contiguous, so it is one D2H per run.
    auto queue_download = [&](const RSlab& sb, const double* base, int slot) {
        if (!dist.s_slab_landed(sb.host))
            return; // another host's keys: nothing landed here
        for (const RKey& rk : sb.keys) {
            if (pan.count(*rk.key)) {
                pan_copy(rk.key, base + rk.slab_off);
                continue;
            }
            const auto it = own_runs.find(rk.key);
            if (it == own_runs.end() || it->second.empty())
                continue; // foreign (i,s), or none of its rows here: no download, no values
            for (const ORun& run : it->second) {
                if (rk.slab_off < 0 || rk.slab_off + run.koff + run.len > sb.len) {
                    char msg[160];
                    std::snprintf(msg,
                                  sizeof msg,
                                  "comp_S_region_reduce: key {%d,%d} span %ld+%ld outside its slab (%ld)",
                                  (*rk.key)[0],
                                  (*rk.key)[1],
                                  rk.slab_off + run.koff,
                                  run.len,
                                  sb.len);
                    throw std::runtime_error(msg);
                }
                const double* src = base + rk.slab_off + run.koff;
                if (stage_fallback)
                    gpu_region_download(stage + run.stage, src, static_cast<std::size_t>(run.len));
                else
                    gpu_region_download_async(stage + run.stage, src, static_cast<std::size_t>(run.len), slot);
            }
            own_items.push_back(rk.key);
        }
    };
    // The fill diagnostics (profiling ≥ 2 by the run's level, the same on every rank; above one rank):
    // the nonzero flags of the slots of every downloaded key.
    const bool fill_on = run.comm.size > 1 && run.prof.level() >= 2;
    std::vector<std::vector<char>> own_nz;
    // Parallel rebuild over the owned (i,s) keys of the whole call: every Sout entry is pre-created
    // above, each iteration writes only its own DotOp (no map mutation, and a key lives in one
    // slab), and the per-key slot order is sequential → bit-identical output regardless of the
    // schedule.
    auto rebuild_all = [&]() {
        gpu_region_download_drain();
        long nz_slots = 0, all_slots = 0;
        if (fill_on)
            own_nz.assign(own_items.size(), std::vector<char>());
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : nz_slots, all_slots)
        for (long li = 0; li < static_cast<long>(own_items.size()); ++li) {
            const std::array<int, 2>* key = own_items[static_cast<std::size_t>(li)];
            DotOp& O = Sout.at(*key); // key ⊂ externals×2 by construction of the recipe
            const std::vector<Slot>& sls = layout.at(*key);
            const long kbeg = sls.front().off;
            std::map<int, Fac> facByDid;
            if (fill_on)
                own_nz[static_cast<std::size_t>(li)].assign(sls.size(), 0);
            for (const ORun& run : own_runs.at(key))
                for (int k = run.s0; k < run.s1; ++k) {
                    const Slot& sl = sls[static_cast<std::size_t>(k)];
                    const long o = run.stage + (sl.off - kbeg - run.koff);
                    const long n = static_cast<long>(sl.rows) * sl.cols;
                    bool nz = false;
                    for (long e = 0; e < n && !nz; ++e)
                        nz = stage[o + e] != 0.0;
                    ++all_slots;
                    if (!nz)
                        continue;
                    ++nz_slots;
                    if (fill_on)
                        own_nz[static_cast<std::size_t>(li)][static_cast<std::size_t>(k)] = 1;
                    Fac& f = facByDid[sl.did];
                    if (f.block.nblocks() == 0) {
                        f.dot = dots[sl.did];
                        f.coeff = 1.0;
                        if (su2) {
                            const std::array<int, 3>& r = cls_ranks[static_cast<std::size_t>(sl.did)];
                            f.two_k_src = r[0];
                            f.two_k_dot = r[1];
                            f.two_k_out = r[2];
                        }
                    }
                    DenseMatrix m(sl.rows, sl.cols, 0.0);
                    std::copy(stage + o, stage + o + n, m.data().begin());
                    f.block.bra.push_back(sl.ob);
                    f.block.ket.push_back(sl.ok);
                    f.block.blk.push_back(std::move(m));
                }
            for (auto& fd : facByDid)
                O.facs.push_back(std::move(fd.second));
        }
        // The layout enumerates every Δq-allowed sector pair, which is a superset of the pairs any
        // rank actually writes: the ratio below sizes what a structure-derived enumeration would
        // save on the region and on its completion collective.
        if (prof_level() >= 3 && run.comm.rank == 0 && all_slots)
            std::fprintf(stderr,
                         "    [compS] owned slots %ld of %ld nonzero (%.0f%%)\n",
                         nz_slots,
                         all_slots,
                         100.0 * nz_slots / all_slots);
    };
    // The fill of the completed region: of the slots the layout carries (every key at every dot id and
    // allowed sector pair), the ones nonzero after the completion, and the share of the region a
    // layout of only the slot classes (spin, dot id, sector pair) with a nonzero slot would carry.
    // One line per call on rank 0 and the sweep's sums under fill/S/*.
    auto fill_report = [&]() {
        if (!fill_on)
            return;
        // per spin: the start of its classes in `sum`
        std::size_t base[3] = {0, 0, 0};
        const std::vector<Slot>* pat[2] = {nullptr, nullptr};
        double nkeys[2] = {0.0, 0.0}, all_slots = 0.0;
        for (const auto& kv : layout) {
            const int sp = kv.first[1] != 0 ? 1 : 0;
            nkeys[sp] += 1.0;
            all_slots += static_cast<double>(kv.second.size());
            if (!pat[sp] || kv.second.size() > pat[sp]->size())
                pat[sp] = &kv.second;
        }
        base[1] = pat[0] ? pat[0]->size() : 0;
        base[2] = base[1] + (pat[1] ? pat[1]->size() : 0);
        std::vector<double> sum(base[2] + 2, 0.0);
        const auto add_key = [&](const std::array<int, 2>& key, const std::vector<char>& nz) {
            const int sp = key[1] != 0 ? 1 : 0;
            const std::vector<Slot>& sls = layout.at(key);
            for (std::size_t k = 0; k < nz.size(); ++k)
                if (nz[k]) {
                    if (k < base[sp + 1] - base[sp])
                        sum[base[sp] + k] = 1.0;
                    sum[base[2]] += 1.0;
                    sum[base[2] + 1] += static_cast<double>(sls[k].rows) * sls[k].cols;
                }
        };
        for (std::size_t li = 0; li < own_items.size(); ++li)
            add_key(*own_items[li], own_nz[li]);
        for (const std::array<int, 2>* kp : pan_items)
            add_key(*kp, pan.at(*kp).nz);
        compop_allreduce_sum(sum.data(), sum.size(), run.comm);
        double cls = 0.0;
        for (int sp = 0; sp < 2; ++sp)
            for (std::size_t k = 0; k < base[sp + 1] - base[sp]; ++k)
                if (sum[base[sp] + k] > 0.0)
                    cls += nkeys[sp] * (*pat[sp])[k].rows * (*pat[sp])[k].cols;
        const double all_doubles = static_cast<double>(total);
        cprof_add("fill/S/allowed", all_doubles * 8e-9);
        cprof_add("fill/S/nonzero", sum[base[2] + 1] * 8e-9);
        cprof_add("fill/S/pairs-nz", cls * 8e-9);
        if (run.comm.rank == 0 && all_doubles > 0.0)
            std::fprintf(stderr,
                         "  [fill] S: %.0f slots %.3f GB allowed · nonzero %.0f (%.1f%%) %.3f GB (%.1f%%) · slot "
                         "classes with a nonzero slot %.1f%% of the volume\n",
                         all_slots,
                         all_doubles * 8e-9,
                         sum[base[2]],
                         100.0 * sum[base[2]] / std::max(all_slots, 1.0),
                         sum[base[2] + 1] * 8e-9,
                         100.0 * sum[base[2] + 1] / all_doubles,
                         100.0 * cls / all_doubles);
    };
    // The carried rows of S: every holder sends its blocks of each key to the ranks whose parts of S'
    // hold their row sector (the key's S-key owner without the split; parts of one key may overlap, each
    // of their ranks takes the rows); the blocks of one key are disjoint, and the receiver adds them as
    // one factor of the term's dot (a factor with the same dot takes them as values). A panel key's
    // blocks travel as the windows of the receiver's panel. Collective.
    // per carry: its blocks received (ob, ok, rows, cols, sending rank << 40 | offset), sorted
    std::vector<std::vector<std::array<std::size_t, 5>>> carry_in(carry.size());
    std::vector<std::vector<double>> carry_got;
    bool carry_done = false;
    auto exchange_carry = [&]() {
        carry_done = true;
        const auto to = [&](const std::array<int, 2>& k, int ob) {
            std::vector<int> qs;
            if (split)
                if (const std::vector<SPart>* ps = split->parts(k[0], k[1]))
                    for (const SPart& p : *ps)
                        if (ob >= p.lo && ob < p.hi && std::find(qs.begin(), qs.end(), p.rank) == qs.end())
                            qs.push_back(p.rank);
            if (qs.empty())
                qs.push_back(dist.s_key_owner(k[0], k[1]));
            return qs;
        };
        std::vector<std::vector<double>> send(static_cast<std::size_t>(dist.size()));
        double sent = 0.0;
        // S held by row tiles: every holder sends its windows (with their first row and the block's rows), the
        // receivers lay them into whole blocks
        const bool tiled = !X.s_tiles.empty();
        for (std::size_t ci = 0; ci < carry.size() && tiled; ++ci) {
            const auto hit = X.s_held.find(carry[ci].key);
            if (hit == X.s_held.end())
                continue;
            for (const HeldRows::Win& w : hit->second.win)
                for (const int q : to(carry[ci].key, w.bra)) {
                    std::vector<double>& v = send[static_cast<std::size_t>(q)];
                    v.insert(v.end(),
                             {static_cast<double>(ci),
                              static_cast<double>(w.bra),
                              static_cast<double>(w.ket),
                              static_cast<double>(w.m.rows()),
                              static_cast<double>(w.m.cols()),
                              static_cast<double>(w.r0),
                              static_cast<double>(X.secs[static_cast<std::size_t>(w.bra)].len)});
                    v.insert(v.end(), w.m.data().begin(), w.m.data().end());
                    if (q != dist.rank())
                        sent += static_cast<double>(w.m.data().size()) * sizeof(double);
                }
        }
        for (std::size_t ci = 0; ci < carry.size() && !tiled; ++ci) {
            const BlockSparseOp& op = *carry[ci].src;
            for (int x = 0; x < op.nblocks(); ++x)
                for (const int q : to(carry[ci].key, op.bra[static_cast<std::size_t>(x)])) {
                    const DenseMatrix& m = op.blk[static_cast<std::size_t>(x)];
                    std::vector<double>& v = send[static_cast<std::size_t>(q)];
                    v.insert(v.end(),
                             {static_cast<double>(ci),
                              static_cast<double>(op.bra[static_cast<std::size_t>(x)]),
                              static_cast<double>(op.ket[static_cast<std::size_t>(x)]),
                              static_cast<double>(m.rows()),
                              static_cast<double>(m.cols())});
                    const std::size_t at = v.size();
                    if (panel_on(carry[ci].key, q)) {
                        const BoxWindows w = box_windows(m.rows(), m.cols(), box, k_of(q));
                        for (int r = 0; r < w.win[2]; ++r) {
                            const double* row = m.data().data() + static_cast<std::size_t>(w.win[0] + r) * m.cols();
                            v.insert(v.end(), row + w.win[1], row + w.win[1] + w.win[3]);
                        }
                        const double* rows2 = m.data().data() + static_cast<std::size_t>(w.win2[0]) * m.cols();
                        v.insert(v.end(), rows2, rows2 + static_cast<std::size_t>(w.win2[2]) * w.win2[3]);
                    }
                    else
                        v.insert(v.end(), m.data().begin(), m.data().end());
                    if (q != dist.rank())
                        sent += static_cast<double>(v.size() - at) * sizeof(double);
                }
        }
        carry_got = exchange_doubles(send, run.comm);
        law_add("compS/carry", "B", sent);
        if (tiled) {
            // the windows into whole blocks, kept after the received buffers
            std::map<std::pair<std::size_t, std::array<int, 2>>, std::array<std::size_t, 3>> full; // → rows, cols, at
            std::vector<double> buf;
            const std::size_t nq = carry_got.size();
            for (std::size_t q = 0; q < nq; ++q)
                for (std::size_t at = 0; at < carry_got[q].size();) {
                    const std::vector<double>& v = carry_got[q];
                    const std::size_t ci = static_cast<std::size_t>(v[at]);
                    const int ob = static_cast<int>(v[at + 1]), ok = static_cast<int>(v[at + 2]);
                    const std::size_t r = static_cast<std::size_t>(v[at + 3]), c = static_cast<std::size_t>(v[at + 4]);
                    const std::size_t r0 = static_cast<std::size_t>(v[at + 5]);
                    const std::size_t len = static_cast<std::size_t>(v[at + 6]);
                    auto [it, fresh] = full.emplace(std::make_pair(ci, std::array<int, 2>{ob, ok}),
                                                    std::array<std::size_t, 3>{len, c, buf.size()});
                    if (fresh)
                        buf.resize(buf.size() + len * c, 0.0);
                    std::copy(v.begin() + static_cast<std::ptrdiff_t>(at + 7),
                              v.begin() + static_cast<std::ptrdiff_t>(at + 7 + r * c),
                              buf.begin() + static_cast<std::ptrdiff_t>(it->second[2] + r0 * c));
                    at += 7 + r * c;
                }
            carry_got.push_back(std::move(buf));
            for (const auto& [k, b] : full)
                carry_in[k.first].push_back({static_cast<std::size_t>(k.second[0]),
                                             static_cast<std::size_t>(k.second[1]),
                                             b[0],
                                             b[1],
                                             nq * (std::size_t{1} << 40) + b[2]});
            for (std::vector<std::array<std::size_t, 5>>& bl : carry_in)
                std::sort(bl.begin(), bl.end());
            return;
        }
        for (std::size_t q = 0; q < carry_got.size(); ++q)
            for (std::size_t at = 0; at < carry_got[q].size();) {
                const std::vector<double>& v = carry_got[q];
                const std::size_t ci = static_cast<std::size_t>(v[at]);
                const std::size_t r = static_cast<std::size_t>(v[at + 3]), c = static_cast<std::size_t>(v[at + 4]);
                carry_in[ci].push_back({static_cast<std::size_t>(v[at + 1]),
                                        static_cast<std::size_t>(v[at + 2]),
                                        r,
                                        c,
                                        q * (std::size_t{1} << 40) + at + 5});
                at += 5
                      + (pan.count(carry[ci].key)
                             ? static_cast<std::size_t>(
                                   box_windows(static_cast<int>(r), static_cast<int>(c), box, my_k).doubles())
                             : r * c);
            }
        for (std::vector<std::array<std::size_t, 5>>& bl : carry_in)
            std::sort(bl.begin(), bl.end());
    };
    // the values of a received carried block
    const auto carry_at = [&](const std::array<std::size_t, 5>& b) {
        return carry_got[b[4] >> 40].data() + (b[4] & ((std::size_t{1} << 40) - 1));
    };
    auto add_carry = [&]() {
        if (carry.empty())
            return;
        CProfScope _c("compSg/carry");
        if (!carry_done)
            exchange_carry();
        for (std::size_t ci = 0; ci < carry.size(); ++ci) {
            const std::vector<std::array<std::size_t, 5>>& bl = carry_in[ci];
            if (bl.empty() || pan.count(carry[ci].key))
                continue;
            BlockSparseOp op;
            for (const std::array<std::size_t, 5>& b : bl) {
                const double* v = carry_at(b);
                DenseMatrix m(static_cast<int>(b[2]), static_cast<int>(b[3]), 0.0);
                for (std::size_t e = 0; e < b[2] * b[3]; ++e)
                    m.data()[e] = carry[ci].w * v[e];
                op.bra.push_back(static_cast<int>(b[0]));
                op.ket.push_back(static_cast<int>(b[1]));
                op.blk.push_back(std::move(m));
            }
            DotOp& O = Sout.at(carry[ci].key);
            const DenseMatrix& dot = dots_in[static_cast<std::size_t>(carry[ci].did)];
            Fac* same = nullptr;
            for (Fac& f : O.facs)
                if (f.dot.rows() == dot.rows() && f.dot.cols() == dot.cols() && f.dot.data() == dot.data())
                    same = &f;
            if (same) {
                if (same->src) {
                    BlockSparseOp own;
                    bs_axpy(own, *same->src, same->coeff);
                    same->block = std::move(own);
                    same->src = nullptr;
                    same->coeff = 1.0;
                }
                bs_axpy(same->block, op, 1.0);
                continue;
            }
            Fac f;
            f.block = std::move(op);
            f.dot = dot;
            O.facs.push_back(std::move(f));
        }
    };
    // With the panel sink: the carried rows are exchanged before the forming, and the sink's buffer
    // holds the slot windows and, after them, the carried windows of the panel keys.
    long pan_carry = 0;
    if (to_panels) {
        if (!carry.empty()) {
            CProfScope _c("compSg/carry");
            exchange_carry();
        }
        for (std::size_t ci = 0; ci < carry.size(); ++ci)
            if (pan.count(carry[ci].key))
                for (const std::array<std::size_t, 5>& b : carry_in[ci])
                    pan_carry += box_windows(static_cast<int>(b[2]), static_cast<int>(b[3]), box, my_k).doubles();
        if (pan_total + pan_carry > 0) {
            sink->ctx->alloc_resident(static_cast<std::size_t>(pan_total + pan_carry));
            pan_base = sink->ctx->resident_base();
        }
    }
    // The panel keys' factors, as the host rebuild and add_carry give a downloaded key: per dot id with a
    // nonzero slot (in dot id order) a factor of those slots (in layout order), then the carried rows (a
    // factor with the same dot takes them, a block it lacks appended; else a factor of their own). Every
    // factor is a stub of its structure named (X's id, family S, view kViewExt, key (i, s, factor index));
    // its blocks' windows are listed in the sink. An S′ block changes the particle number, so it is never
    // sector-diagonal: its stub's diagonal is never read and stays zero.
    auto finish_panels = [&]() {
        if (!to_panels)
            return;
        CProfScope _p("compSg/panels");
        struct PBlk {
            int ob, ok, rows, cols;
            long loc;
        };
        struct PFac {
            int did = -1; // the dot id of a formed factor, -1 for one of carried rows
            DenseMatrix dot;
            std::vector<PBlk> blk;
        };
        std::map<std::array<int, 2>, std::vector<PFac>> facs;
        for (const auto& kv : pan) {
            std::vector<PFac>& v = facs[kv.first];
            const auto lit = layout.find(kv.first);
            if (lit == layout.end())
                continue;
            const std::vector<Slot>& sls = lit->second;
            std::map<int, PFac> by;
            for (std::size_t x = 0; x < kv.second.nz.size(); ++x)
                if (kv.second.nz[x]) {
                    PFac& f = by[sls[x].did];
                    if (f.did < 0) {
                        f.did = sls[x].did;
                        f.dot = dots[static_cast<std::size_t>(sls[x].did)];
                    }
                    f.blk.push_back({sls[x].ob, sls[x].ok, sls[x].rows, sls[x].cols, kv.second.off[x]});
                }
            for (auto& d : by)
                v.push_back(std::move(d.second));
        }
        // the carried windows, scaled, uploaded after the slot windows; a block a factor holds already
        // is added into it on the device (one launch per carry, its blocks disjoint)
        std::vector<double> up;
        std::vector<std::vector<std::array<long, 3>>> adds(carry.size()); // carried at, target, doubles
        for (std::size_t ci = 0; ci < carry.size(); ++ci) {
            if (carry_in[ci].empty() || !pan.count(carry[ci].key))
                continue;
            const std::array<int, 2>& key = carry[ci].key;
            std::vector<PFac>& v = facs.at(key);
            const DenseMatrix& dot = dots_in[static_cast<std::size_t>(carry[ci].did)];
            PFac* same = nullptr;
            for (PFac& f : v)
                if (f.dot.rows() == dot.rows() && f.dot.cols() == dot.cols() && f.dot.data() == dot.data())
                    same = &f;
            PFac fresh;
            fresh.dot = dot;
            for (const std::array<std::size_t, 5>& b : carry_in[ci]) {
                const int ob = static_cast<int>(b[0]), ok = static_cast<int>(b[1]);
                const int rows = static_cast<int>(b[2]), cols = static_cast<int>(b[3]);
                const long n = box_windows(rows, cols, box, my_k).doubles();
                const long at = pan_total + static_cast<long>(up.size());
                const double* val = carry_at(b);
                for (long e = 0; e < n; ++e)
                    up.push_back(carry[ci].w * val[e]);
                if (!same) {
                    fresh.blk.push_back({ob, ok, rows, cols, at});
                    continue;
                }
                PBlk* hit = nullptr;
                for (PBlk& pb : same->blk)
                    if (pb.ob == ob && pb.ok == ok)
                        hit = &pb;
                if (!hit && same->did < 0) { // a factor of carried rows: the block is its own
                    same->blk.push_back({ob, ok, rows, cols, at});
                    continue;
                }
                if (!hit) { // the formed factor's slot of that block holds zeros
                    const std::vector<Slot>& sls = layout.at(key);
                    std::size_t x = 0;
                    while (x < sls.size() && (sls[x].did != same->did || sls[x].ob != ob || sls[x].ok != ok))
                        ++x;
                    same->blk.push_back({ob, ok, rows, cols, pan.at(key).off.at(x)});
                    hit = &same->blk.back();
                }
                if (n > 0)
                    adds[ci].push_back({at, hit->loc, n});
            }
            if (!same)
                v.push_back(std::move(fresh));
        }
        if (!up.empty())
            gpu_region_upload(pan_base + pan_total, up.data(), up.size());
        for (const std::vector<std::array<long, 3>>& a : adds) {
            if (a.empty())
                continue;
            std::vector<long> rowoff, dstoff;
            std::vector<int> el;
            std::vector<double> alpha;
            for (const std::array<long, 3>& e : a) {
                rowoff.push_back(e[0] - a.front()[0]);
                dstoff.push_back(e[1]);
                el.push_back(static_cast<int>(e[2]));
                alpha.push_back(1.0);
            }
            gpu_stack_scatter(rowoff, el, dstoff, alpha, pan_base + a.front()[0], 0, 1, pan_base, 0);
        }
        for (auto& kv : facs) {
            DotOp& O = Sout.at(kv.first);
            for (std::size_t f = 0; f < kv.second.size(); ++f) {
                const PFac& pf = kv.second[f];
                Fac out;
                out.dot = pf.dot;
                out.coeff = 1.0;
                BlockSparseOp& op = out.block;
                op.id.set(make_op_id(X.id, Fam::S, kViewExt, kv.first[0], kv.first[1], static_cast<int>(f)));
                op.why = StubWhy::Foreign;
                for (const PBlk& pb : pf.blk) {
                    op.bra.push_back(pb.ob);
                    op.ket.push_back(pb.ok);
                    op.vrows.push_back(pb.rows);
                    op.vcols.push_back(pb.cols);
                    op.blk.emplace_back(std::min(pb.rows, pb.cols), 1, 0.0);
                    // every block of the stub, an empty window too, so that each resolves in the sink's context
                    const BoxWindows w = box_windows(pb.rows, pb.cols, box, my_k);
                    sink->held.push_back({make_operand_id(op.id.get(), pb.ob, pb.ok), w, pb.loc});
                }
                O.facs.push_back(std::move(out));
            }
        }
    };
    if (columns) {
        const double* own_dev = detail::comp_s_columns(run,
                                                       X,
                                                       recipe,
                                                       layout,
                                                       secs,
                                                       split,
                                                       own_runs,
                                                       own_total,
                                                       own_host,
                                                       stage,
                                                       !stage_fallback,
                                                       ctx);
        for (const std::array<int, 2>* kp : own_order)
            if (const auto it = own_runs.find(kp); it != own_runs.end() && !it->second.empty()) {
                if (pan.count(*kp))
                    pan_copy(kp, own_dev + it->second.front().stage); // a whole key: one run
                else
                    own_items.push_back(kp);
            }
        {
            CProfScope _u("compSg/unpack");
            rebuild_all();
            add_carry();
            finish_panels();
        }
        fill_report();
        gpu_region_scratch_trim(std::size_t(4) << 30);
        gpu_stack_scratch_release();
        return Sout;
    }
    // Deep-profile marks of the forming's device phases: each phase's scope must contain a
    // device sync (the launches are asynchronous), which itself costs time — so the marks only
    // happen at the deep level. The counters run always: they are what the phase times have to
    // be read against (a gather that dominates is a volume problem, a residual that dominates is
    // a coverage problem).
    const bool sg_prof = cprof_on() && prof_level() >= 3;
    const auto sg_mark = [sg_prof](const char* name, double t0) {
        if (!sg_prof)
            return;
        gpu_sync_for_profile();
        cprof_add(name, cprof_now() - t0);
    };
    const auto sg_t0 = [sg_prof]() { return sg_prof ? cprof_now() : 0.0; };

    // The stack-GEMM forming of S.
    // The fat S contributions are, per (dot, spin, transpose class, parity class), a weighted sum
    // of operators of one family:  S(i,s)[x] += Σ_c V[c,(i,s)] · op(src_c[x]).
    // The gather-reduce executor realizes that as one scaled read of every source block per
    // entry. Here the same recipe entries execute as DGEMMs: the bucket's operators are gathered
    // once into a uniform stack (their logical blocks are block-sparse and data-dependent, so the
    // gather unions the block structure and zero-fills what an operator does not carry, applying
    // each operator's own transpose), then per sector block x one column-major GEMM
    //     C[elems_x × nkeys] += α_x · Stack_x[elems_x × n_c] · V[n_c × nkeys]
    // covers every output key of one spin at once (the union layout gives those keys a constant
    // stride). Sources are read once; the per-output factor becomes arithmetic. Entries whose
    // source has no resident device copy, and buckets too thin for a GEMM, stay with the
    // executor; the split is per entry and the residual keeps the recipe order, so the two paths
    // together sum exactly the recipe (GEMM part first, a fixed summation order).
    const auto sec_par = [&](int sec) { return (secs[sec].q.n & 1) ? -1.0 : 1.0; };
    struct SgOp {         // one distinct source operator inside a bucket
        const double* p0; // device address of its first block
        const BlockSparseOp* src;
        bool str; // the device copy holds the transpose of the logical block
        std::vector<const SContrib*> es;
    };
    struct SgBucket {
        int did = 0, spin = 0;
        bool ctr = false, parBra = false, parKet = false;
        // the distinct operators, in id order (by address among anonymous ones)
        std::vector<SgOp> ops;
        std::map<std::array<int, 2>, int> ux; // (bra,ket) → union block index
        std::vector<std::array<int, 4>> ublk; // per union block: bra, ket, rows, cols
        std::vector<long> xoff;               // row offset of union block x inside its piece
        long stack_total = 0;
        std::vector<double> V;  // nc × nkeys(spin), column-major
        std::vector<int> piece; // gather piece of each union block (bounded stack)
        std::vector<long> psum; // rows (Σ elems) of each piece
        std::vector<int> pops;  // operators per pass of each piece (the stack's columns)
        std::vector<int> pkeys; // keys per pass of each piece (the GEMM output's columns)
    };
    // The per-entry executor uploads every source it cannot resolve on the device into one pool, so
    // a slab whose sources fell out of the device-resident sets would upload them all at once. The
    // entries go in consecutive pieces whose unresolved sources fit a quarter of the free device
    // memory; every piece accumulates into the same slab region (one piece when all fit).
    auto reduce_pieces =
        [&](const std::vector<SContrib>& es, double* base, const std::map<std::array<int, 7>, long>& region_off) {
            const std::size_t budget =
                cfg.comps_residual_budget_doubles > 0
                    ? static_cast<std::size_t>(cfg.comps_residual_budget_doubles)
                    : std::max<std::size_t>(mem_device_free() / 4, std::size_t{256} << 20) / sizeof(double);
            std::vector<SContrib> piece;
            std::unordered_set<const BlockSparseOp*> seen;
            std::size_t used = 0, total = 0;
            int npieces = 0;
            auto flush = [&] {
                if (!piece.empty())
                    ++npieces;
                if (!piece.empty())
                    reduce_facs_gpu(run,
                                    piece,
                                    dots,
                                    secs,
                                    M,
                                    /*pad_facs=*/false,
                                    base,
                                    &region_off,
                                    /*keep_only=*/true,
                                    ctx);
                piece.clear();
                seen.clear();
                used = 0;
            };
            for (const SContrib& c : es) {
                std::size_t n = 0;
                if (c.src->nblocks() && !seen.count(c.src)) {
                    const OperandHandle h0 = operand_handle(*c.src, 0);
                    if (!((ctx && ctx->has(h0)) || compop_cd_lookup(h0) || compop_ab_lookup(h0)))
                        for (int x = 0; x < c.src->nblocks(); ++x)
                            n += static_cast<std::size_t>(c.src->brows(x)) * c.src->bcols(x);
                }
                if (!piece.empty() && used + n > budget)
                    flush();
                if (c.src->nblocks())
                    seen.insert(c.src);
                used += n;
                total += n;
                piece.push_back(c);
            }
            flush();
            if (npieces > 1 && prof_level() >= 3 && run.comm.rank == 0)
                std::fprintf(stderr,
                             "    [compS] residual entries in %d pieces · %.2f GB of sources off the device\n",
                             npieces,
                             total * 8 / 1e9);
        };
    // Forms one slab's GEMM-able share into `base`; returns the residual entries (recipe order).
    const long kStackBudget = std::max(1L, cfg.stack_budget_doubles); // the scratch's doubles
    // The device copy of block x of an operator: the context chain, then the regions.
    auto resolve = [&](const BlockSparseOp& op, int x, bool* tr) -> const double* {
        const OperandHandle h = operand_handle(op, x);
        const double* p = ctx ? ctx->device(h, tr) : nullptr;
        if (!p)
            p = compop_cd_lookup(h, tr);
        if (!p)
            p = compop_ab_lookup(h, tr);
        return p;
    };
    // Per source operator of the call: its first block's device copy and orientation (null when it
    // has none), and whether its blocks were found contiguous there. The sources and their device
    // copies stay put through the call, so every slab and bucket reuses them.
    struct SrcDev {
        const double* p0 = nullptr;
        bool str = false, contiguous = false;
    };
    std::unordered_map<const BlockSparseOp*, SrcDev> src_dev;
    auto form_slab_stack =
        [&](const std::vector<SContrib>& entries, const RSlab& sb, double* base) -> std::vector<SContrib> {
        // the host planning, to the scratch
        std::unique_ptr<CProfScope> _pl(new CProfScope("compSg/form/plan"));
        std::vector<SContrib> residual;
        // per entry: formed by the stack GEMMs
        std::vector<char> taken(entries.size(), 0);
        std::size_t n_taken = 0;
        // Column geometry per spin: the slab's keys of that spin at a constant stride.
        long first_off[2] = {-1, -1}, col_stride[2] = {0, 0}, key_front[2] = {-1, -1};
        int nkeys_s[2] = {0, 0};
        std::map<std::array<int, 2>, int> keycol;
        bool uniform = true;
        for (const RKey& rk : sb.keys) {
            const int sp = (*rk.key)[1];
            if (nkeys_s[sp] == 0) {
                first_off[sp] = rk.slab_off;
                key_front[sp] = layout.at(*rk.key).front().off;
            }
            else {
                const long d = rk.slab_off - first_off[sp];
                if (nkeys_s[sp] == 1)
                    col_stride[sp] = d;
                else if (d != col_stride[sp] * nkeys_s[sp])
                    uniform = false;
            }
            keycol[*rk.key] = nkeys_s[sp]++;
        }
        if (!uniform)
            return entries;                          // fall back whole (should not happen under the union layout)
        std::map<std::array<int, 3>, long> intra[2]; // (did, ob, ok) → offset from the key front
        for (int sp = 0; sp < 2; ++sp) {
            if (nkeys_s[sp] == 0)
                continue;
            for (const RKey& rk : sb.keys)
                if ((*rk.key)[1] == sp) {
                    for (const Slot& sl : layout.at(*rk.key))
                        intra[sp][{sl.did, sl.ob, sl.ok}] = sl.off - key_front[sp];
                    break;
                }
        }
        // Buckets: (did, spin, logical transpose, parities) → distinct operators in id order (by
        // address among anonymous ones), so the stack's columns and with them the forming's sums do
        // not depend on where the operators sit on the device.
        std::map<std::array<int, 5>, std::map<std::tuple<OpId, std::uintptr_t>, SgOp>> buckets;
        long n_unres = 0;
        for (std::size_t ci = 0; ci < entries.size(); ++ci) {
            const SContrib& c = entries[ci];
            const auto [it, fresh] = src_dev.try_emplace(c.src);
            SrcDev& sd = it->second;
            if (fresh && c.src->nblocks())
                sd.p0 = resolve(*c.src, 0, &sd.str);
            const double* p0 = sd.p0;
            const bool str = sd.str;
            if (!p0) { // unresolved source: stays residual
                ++n_unres;
                // Only a source that carries values costs the executor a host upload; a foreign key's
                // shell (structure only) or an empty store contributes nothing and is counted apart,
                // or the figure would mix zero-work entries into the forming-imbalance signal.
                const bool values = c.src->nblocks() && !c.src->shell();
                if (values) {
                    ++call_unres_val;
                    const int kind = src_S.count(c.src) ? 0 : src_cd.count(c.src) ? 1 : src_AB.count(c.src) ? 2 : 3;
                    ++call_unres_kind[kind];
                }
                continue;
            }
            const OpId oid = operand_id(*c.src, 0).op;
            SgOp& op = buckets[{c.did, c.key[1], c.tr ? 1 : 0, c.parBra ? 1 : 0, c.parKet ? 1 : 0}]
                              [{oid, oid.named() ? 0 : reinterpret_cast<std::uintptr_t>(p0)}];
            if (!op.p0) {
                op.p0 = p0;
                op.src = c.src;
                op.str = str;
                // The stack reads block x at p0 plus the blocks before it: every block of the
                // operator must resolve there, in the same orientation (checked once per operator).
                long off = 0;
                for (int x = 0; !sd.contiguous && x < c.src->nblocks(); ++x) {
                    const long n = static_cast<long>(c.src->brows(x)) * c.src->bcols(x);
                    bool tx = false;
                    if (n > 0 && (resolve(*c.src, x, &tx) != p0 + off || tx != str))
                        throw std::logic_error("comp-S: the device blocks of operator "
                                               + to_string(operand_id(*c.src, x)) + " are not contiguous");
                    off += n;
                }
                sd.contiguous = true;
            }
            op.es.push_back(&c);
        }
        constexpr int kMinOps = 4; // below this the GEMM buys nothing over the executor
        std::vector<SgBucket> bks;
        long n_thin = 0, vneed = 0, stack_max = 0, piece_max = 0;
        // The scratch holds a piece's stack, its GEMM output and every bucket's weights within the
        // budget: the weights first, the pieces in what is left (half the budget at least).
        long wneed = 0;
        for (const auto& kv : buckets)
            if (static_cast<int>(kv.second.size()) >= kMinOps)
                wneed += static_cast<long>(kv.second.size()) * nkeys_s[kv.first[1]];
        const long room = std::max(kStackBudget - wneed, kStackBudget / 2);
        for (auto& kv : buckets) {
            const int sp = kv.first[1];
            if (static_cast<int>(kv.second.size()) < kMinOps || nkeys_s[sp] == 0) {
                for (const auto& o : kv.second)
                    n_thin += static_cast<long>(o.second.es.size());
                continue;
            }
            SgBucket b;
            b.did = kv.first[0];
            b.spin = sp;
            b.ctr = kv.first[2] != 0;
            b.parBra = kv.first[3] != 0;
            b.parKet = kv.first[4] != 0;
            for (auto& o : kv.second)
                b.ops.push_back(std::move(o.second));
            // Union block structure over the bucket's operators (logical sectors and dims).
            for (const SgOp& o : b.ops)
                for (int x = 0; x < o.src->nblocks(); ++x) {
                    const std::array<int, 2> k{o.src->bra[x], o.src->ket[x]};
                    if (!b.ux.count(k)) {
                        b.ux[k] = static_cast<int>(b.ublk.size());
                        b.ublk.push_back({k[0], k[1], o.src->brows(x), o.src->bcols(x)});
                    }
                }
            const int nc = static_cast<int>(b.ops.size()), nk = nkeys_s[sp];
            // The stack is gathered in pieces of union blocks whose stack [sum × nc] and GEMM
            // output T[sum × nkeys] fit the room (one union block at least). A piece is one
            // column-major matrix (block x at rows rowoff_x, every operator a column), so it forms
            // with a single GEMM into T and a scatter-add puts each block's rows into its slab
            // slot: three launches per piece instead of one GEMM per union block. A piece of one
            // block too large for that takes its operators and its keys in passes that fit.
            b.xoff.resize(b.ublk.size()); // row offset of block x inside its piece
            b.piece.assign(b.ublk.size(), 0);
            b.psum.clear();
            long piece_rows = 0;
            int npiece = 0;
            for (std::size_t x = 0; x < b.ublk.size(); ++x) {
                const long rows = static_cast<long>(b.ublk[x][2]) * b.ublk[x][3];
                if (piece_rows > 0 && (piece_rows + rows) * (nc + nk) > room) {
                    b.psum.push_back(piece_rows);
                    piece_rows = 0;
                    ++npiece;
                }
                b.xoff[x] = piece_rows;
                b.piece[x] = npiece;
                piece_rows += rows;
            }
            b.psum.push_back(piece_rows);
            for (long ps : b.psum) {
                int ops = nc, keys = nk;
                if (ps > 0 && ps * (nc + nk) > room) {
                    keys = static_cast<int>(std::clamp<long>(room / (2 * ps), 1, nk));
                    ops = static_cast<int>(std::clamp<long>((room - ps * keys) / ps, 1, nc));
                }
                b.pops.push_back(ops);
                b.pkeys.push_back(keys);
                stack_max = std::max(stack_max, ps * ops);
                piece_max = std::max(piece_max, ps * (ops + keys));
            }
            b.stack_total = piece_rows;
            b.V.assign(static_cast<std::size_t>(nc) * nkeys_s[sp], 0.0);
            for (int c = 0; c < nc; ++c)
                for (const SContrib* e : b.ops[c].es) {
                    char& t = taken[static_cast<std::size_t>(e - entries.data())];
                    n_taken += t ? 0 : 1;
                    t = 1;
                    b.V[static_cast<std::size_t>(c)
                        + static_cast<std::size_t>(nc) * keycol.at({e->key[0], e->key[1]})] += e->w;
                }
            vneed += static_cast<long>(b.V.size());
            bks.push_back(std::move(b));
        }
        for (std::size_t ci = 0; ci < entries.size(); ++ci)
            if (!taken[ci])
                residual.push_back(entries[ci]);
        g_csf_cnt[3] += static_cast<double>(entries.size() - n_taken);
        // Residual volume, so the per-entry cost can be read against device bandwidth: an entry is
        // a weighted accumulation of one source operator's blocks into one key's slot, so the
        // source's element count is what it has to move at minimum.
        for (const SContrib& c : residual) {
            long n = 0;
            for (int x = 0; x < c.src->nblocks(); ++x)
                n += static_cast<long>(c.src->brows(x)) * c.src->bcols(x);
            g_csf_cnt[5] += static_cast<double>(n);
        }
        g_csf_cnt[6] += static_cast<double>(n_thin);
        g_csf_cnt[7] += static_cast<double>(n_unres);
        if (prof_level() >= 3 && run.comm.rank == 0)
            std::fprintf(stderr,
                         "    [compS] stack-GEMM split: %zu entries · %zu taken in %zu buckets · "
                         "unresolved %ld · thin %ld · stack %.0f MB\n",
                         entries.size(),
                         n_taken,
                         bks.size(),
                         n_unres,
                         n_thin,
                         stack_max * 8 / 1048576.0);
        call_unres += n_unres;
        _pl.reset();
        if (bks.empty())
            return residual;
        // One scratch: every bucket's weights, uploaded once, then the largest piece's stack and GEMM
        // output (reused piece by piece).
        const std::size_t scr_doubles = static_cast<std::size_t>(vneed + piece_max);
        if (MemForecast* f = run.mem.bond_forecast())
            f->raise(MemTag::StackScratch, MemPhase::CompS, scr_doubles * sizeof(double));
        double* scr = gpu_stack_scratch(scr_doubles);
        double* vbase = scr;
        double* stack = scr + vneed;
        {
            const double t = sg_t0();
            std::vector<double> vpack;
            vpack.reserve(static_cast<std::size_t>(vneed));
            for (const SgBucket& b : bks)
                vpack.insert(vpack.end(), b.V.begin(), b.V.end());
            gpu_region_upload(vbase, vpack.data(), vpack.size());
            sg_mark("compSg/form/weights", t);
        }
        long voff = 0;
        for (const SgBucket& b : bks) {
            const int nc = static_cast<int>(b.ops.size());
            // Per operator: block index of each union slot (-1 = absent → zero-fill) and the
            // block's offset inside the operator's data.
            std::vector<std::vector<int>> blk_of(static_cast<std::size_t>(nc), std::vector<int>(b.ublk.size(), -1));
            std::vector<std::vector<long>> boff(static_cast<std::size_t>(nc));
            for (int c = 0; c < nc; ++c) {
                const SgOp& o = b.ops[c];
                boff[c].resize(static_cast<std::size_t>(o.src->nblocks()));
                long off = 0;
                for (int x = 0; x < o.src->nblocks(); ++x) {
                    blk_of[c][static_cast<std::size_t>(b.ux.at({o.src->bra[x], o.src->ket[x]}))] = x;
                    boff[c][x] = off;
                    off += static_cast<long>(o.src->brows(x)) * o.src->bcols(x);
                }
            }
            const int npiece = static_cast<int>(b.psum.size());
            const int nk = nkeys_s[b.spin];
            for (int pc = 0; pc < npiece; ++pc) {
                const long sum = b.psum[static_cast<std::size_t>(pc)];
                if (sum == 0)
                    continue;
                // The piece's union blocks and where their rows go.
                std::vector<std::size_t> pux;
                std::vector<long> rowoff, dstoff;
                std::vector<int> pel;
                std::vector<double> palpha;
                for (std::size_t ux = 0; ux < b.ublk.size(); ++ux) {
                    if (b.piece[ux] != pc)
                        continue;
                    const long elems = static_cast<long>(b.ublk[ux][2]) * b.ublk[ux][3];
                    if (elems == 0)
                        continue;
                    pux.push_back(ux);
                    const int bra = b.ublk[ux][0], ket = b.ublk[ux][1];
                    const int ob = b.ctr ? ket : bra, ok = b.ctr ? bra : ket;
                    const auto it = intra[b.spin].find({b.did, ob, ok});
                    if (it == intra[b.spin].end())
                        throw std::runtime_error("comp_S_region_reduce: stack-GEMM output block outside the Δq layout");
                    double alpha = 1.0;
                    if (b.parBra)
                        alpha *= sec_par(bra);
                    if (b.parKet)
                        alpha *= sec_par(ket);
                    if (su2 && b.ctr) // the adjoint tensor's per-block scale
                        alpha *= rules.c_adj(secs[ob].q.two_sz,
                                             secs[ok].q.two_sz,
                                             cls_ranks[static_cast<std::size_t>(b.did)][0]);
                    rowoff.push_back(b.xoff[ux]);
                    pel.push_back(static_cast<int>(elems));
                    dstoff.push_back(it->second);
                    palpha.push_back(alpha);
                }
                const int ops = b.pops[static_cast<std::size_t>(pc)], keys = b.pkeys[static_cast<std::size_t>(pc)];
                const long stride = col_stride[b.spin] > 0 ? col_stride[b.spin] : sum;
                double* tbuf = stack + sum * ops; // the GEMM output after this piece's stack
                for (int k0 = 0; k0 < nk; k0 += keys) {
                    const int kn = std::min(keys, nk - k0);
                    for (int c0 = 0; c0 < nc; c0 += ops) {
                        const int cn = std::min(ops, nc - c0);
                        // Gather operators c0.. of this piece: block x's op(block) of operator c at
                        // rows [xoff_x, +elems) of column c - c0; absent blocks zero.
                        std::vector<const double*> src;
                        std::vector<std::array<long, 4>> segs;
                        for (std::size_t ux : pux)
                            for (int c = c0; c < c0 + cn; ++c) {
                                const SgOp& o = b.ops[c];
                                const int x = blk_of[c][ux];
                                const long at = b.xoff[ux] + static_cast<long>(c - c0) * sum;
                                if (x < 0) {
                                    src.push_back(nullptr);
                                    segs.push_back({at, b.ublk[ux][2], b.ublk[ux][3], 0});
                                    continue;
                                }
                                const bool tr = b.ctr != o.str;
                                // Stored dims: (brows, bcols) plain, (bcols, brows) when the slot
                                // holds the transpose; the kernel reads those and writes op(block)
                                // in the output's row-major (ob × ok) layout.
                                const long R = o.str ? o.src->bcols(x) : o.src->brows(x);
                                const long C = o.str ? o.src->brows(x) : o.src->bcols(x);
                                src.push_back(o.p0 + boff[c][x]);
                                segs.push_back({at, R, C, tr ? 1 : 0});
                            }
                        double t = sg_t0();
                        gpu_stack_gather(src, stack, segs);
                        sg_mark("compSg/form/gather", t);
                        t = sg_t0();
                        gpu_stack_gemm(static_cast<int>(sum),
                                       kn,
                                       cn,
                                       1.0,
                                       stack,
                                       sum,
                                       vbase + voff + c0 + static_cast<long>(k0) * nc,
                                       tbuf,
                                       sum,
                                       c0 == 0 ? 0.0 : 1.0,
                                       nc);
                        sg_mark("compSg/form/gemm", t);
                        g_csf_cnt[1] += static_cast<double>(segs.size());
                        g_csf_cnt[2] += static_cast<double>(sum) * cn;
                    }
                    const double t = sg_t0();
                    gpu_stack_scatter(rowoff,
                                      pel,
                                      dstoff,
                                      palpha,
                                      tbuf,
                                      sum,
                                      kn,
                                      base + first_off[b.spin] + static_cast<long>(k0) * stride,
                                      stride);
                    sg_mark("compSg/form/scatter", t);
                }
                g_csf_cnt[0] += 1.0;
            }
            voff += static_cast<long>(b.V.size());
        }
        return residual;
    };

    // Pipeline over the slabs: slab k's completion (wire + per-call overhead + the wait on the
    // slowest rank's forming) runs on the collective's own stream while slab k+1 forms — the
    // ping-pong scratch slots keep the in-flight buffer untouched. The visible "reduce" time
    // below is only what the forming could not hide. The non-NCCL fallbacks complete inside
    // begin() (ticket -1), so the loop degrades to a serial order, never to a wrong sum.
    // Pipeline depth: `depth` slab buffers, up to depth-1 completions in flight while the next
    // slab forms. Deeper than the ping-pong amortises rank-to-rank jitter in the forming — one
    // slow slab on one rank does not hold every rank at the very next collective.
    const int depth = std::max(2, std::min(cfg.s_inflight, gpu_region_max_inflight()));
    std::deque<std::pair<long, int>> inflight; // (slab, ticket), oldest first
    int cur = 0;
    std::vector<double*> sbase(slabs.size(), nullptr);
    // Arrival-skew probe: when each rank issued each slab's collective (wall clock, comparable
    // across hosts to the precision of their clock agreement) and how long its forming took. The
    // cross-rank spread of the issue time is what the collective waits for beyond its wire time.
    std::vector<double> t_issue(slabs.size(), 0.0), t_form(slabs.size(), 0.0);
    const auto wall_now = [] {
        return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    };
    // Retire the oldest in-flight completion: wait, hand the result on (directed mode), queue the
    // owned keys to the download lane. Its slot is reusable once that download has passed.
    auto retire_front = [&]() {
        const long p = inflight.front().first;
        const int tk = inflight.front().second;
        inflight.pop_front();
        {
            CProfScope _rd(directed ? "compSg/reduce-dir" : "compSg/reduce");
            dist.s_slab_end(tk);
            finish_slab(slabs[static_cast<std::size_t>(p)], sbase[static_cast<std::size_t>(p)]);
        }
        CProfScope _u("compSg/unpack");
        queue_download(slabs[static_cast<std::size_t>(p)],
                       sbase[static_cast<std::size_t>(p)],
                       static_cast<int>(static_cast<std::size_t>(p) % static_cast<std::size_t>(depth)));
    };

    for (std::size_t si = 0; si < slabs.size(); ++si) {
        const RSlab& sb = slabs[si];
        // Slab-local layout: the same {i,s,0,0,did,ob,ok} keys, offsets rebased to the slab.
        std::map<std::array<int, 7>, long> off_slab;
        for (const RKey& rk : sb.keys) {
            const std::vector<Slot>& sls = layout.at(*rk.key);
            const long kbeg = sls.front().off;
            for (const Slot& sl : sls)
                off_slab[{(*rk.key)[0], (*rk.key)[1], 0, 0, sl.did, sl.ob, sl.ok}] = rk.slab_off + (sl.off - kbeg);
        }
        // Form owner-partial into the slab; the cross-rank completion is started here and
        // drained one slab later (see the pipeline note above the loop).
        double* base = nullptr;
        const double tf0 = cprof_now();
        gpu_region_slot_reuse_fence(cur); // the slot's previous slab may still be downloading
        {
            CProfScope _f("compSg/form"); // cached zeroed region + the GPU forming
            const double tz = sg_t0();
            base = gpu_region_scratch_slot(static_cast<std::size_t>(std::max(sb.len, 1L)), cur);
            sg_mark("compSg/form/zero", tz);
            std::vector<SContrib> rest = form_slab_stack(bySlab[si], sb, base);
            if (!rest.empty()) {
                const double tr = sg_t0();
                reduce_pieces(rest, base, off_slab);
                sg_mark("compSg/form/residual", tr);
                g_csf_cnt[4] += 1.0;
            }
        }
        t_form[si] = cprof_now() - tf0;
        sbase[si] = base;
        while (static_cast<int>(inflight.size()) >= depth - 1)
            retire_front();
        {
            CProfScope _rd(directed ? "compSg/reduce-dir" : "compSg/reduce");
            t_issue[si] = wall_now();
            const int tk = dist.s_slab_begin(base, static_cast<std::size_t>(sb.len), sb.host);
            inflight.push_back({static_cast<long>(si), tk});
        }
        cur = static_cast<int>((si + 1) % static_cast<std::size_t>(depth));
    }
    while (!inflight.empty())
        retire_front(); // the tail has nothing left to hide behind
    {
        CProfScope _u("compSg/unpack");
        rebuild_all();
        add_carry();
        finish_panels();
    }
    fill_report();
    if (run.comm.size > 1 && cprof_on() && !slabs.empty()) {
        // Two small vector reductions per call: the per-slab issue-time spread and the forming
        // spread across ranks, reported as sums over the call's slabs.
        std::vector<double> imax(t_issue), imin(t_issue), fmax(t_form), fmin(t_form), fsum(t_form);
        compop_allreduce_max_doubles(imax.data(), imax.size());
        compop_allreduce_min_doubles(imin.data(), imin.size());
        compop_allreduce_max_doubles(fmax.data(), fmax.size());
        compop_allreduce_min_doubles(fmin.data(), fmin.size());
        compop_allreduce_sum(fsum.data(), fsum.size());
        double skew = 0.0, worst = 0.0, f_here = 0.0, f_max = 0.0, f_min = 0.0, f_mean = 0.0;
        for (std::size_t i = 0; i < slabs.size(); ++i) {
            const double d = imax[i] - imin[i];
            skew += d;
            worst = std::max(worst, d);
            f_here += t_form[i];
            f_max += fmax[i];
            f_min += fmin[i];
            f_mean += fsum[i] / run.comm.size;
        }
        double ur[4] = {static_cast<double>(call_unres),
                        -static_cast<double>(call_unres),
                        static_cast<double>(call_unres_val),
                        -static_cast<double>(call_unres_val)};
        compop_allreduce_max_doubles(ur, 4);
        double uf[4];
        for (int f = 0; f < 4; ++f)
            uf[f] = static_cast<double>(call_unres_kind[f]);
        compop_allreduce_max_doubles(uf, 4); // the worst rank's split by source identity
        cprof_add("compSg/skew-issue", skew);
        cprof_add("compSg/form-imbalance", f_max - f_min);
        cprof_add("compSg/form-loss", f_max - f_mean); // what the slab collectives wait on average
        if (prof_level() >= 3 && run.comm.rank == 0)
            std::fprintf(stderr,
                         "    [compS-skew] %zu slabs · issue spread Σ(max−min) %.2f s · worst %.0f ms"
                         " · form Σ min/here/max %.1f/%.1f/%.1f s · unresolved entries min/max %.0f/%.0f"
                         " of which WITH VALUES min/max %.0f/%.0f [max by source S/cd/AB/other %.0f/%.0f/%.0f/%.0f]"
                         " (wall-clock issue times: host clocks must agree to ~ms)\n",
                         slabs.size(),
                         skew,
                         worst * 1e3,
                         f_min,
                         f_here,
                         f_max,
                         -ur[1],
                         ur[0],
                         -ur[3],
                         ur[2],
                         uf[0],
                         uf[1],
                         uf[2],
                         uf[3]);
    }
    // Release the S/H region back to the pool: the scratch is a grow-only cache, and this region
    // scales with M² of the freshly grown block (tens of GB at large M) — retained, it starves the
    // next bond's P/Q forming and the matvec's adaptive U/V budget.
    gpu_region_scratch_trim(std::size_t(4) << 30);
    gpu_stack_scratch_release(); // per-bond transient: nothing lingers into the solve
    return Sout;
}

std::map<std::array<int, 2>, DotOp> build_comp_S_facs_env_gpu_reduced(const RunContext& run,
                                                                      const RenormBlock& X,
                                                                      int p,
                                                                      const Integrals& ints,
                                                                      const std::vector<int>& externals,
                                                                      const GpuBondCtx* ctx,
                                                                      const SPlacer& place) {
    std::unique_ptr<CProfScope> _b(new CProfScope("compSg/bsblock")); // see the sys twin
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    _b.reset();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _r("compSg/recipe");
        CProfScope _rb("compSg/recipe/build");
        comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots);
    }
    return comp_S_region_reduce(run, X, recipe, dots, bx.secs, bx.M, externals, ctx, place);
}
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_sys_gpu_reduced(const RunContext& run,
                                                                      const RenormBlock& X,
                                                                      int p,
                                                                      const Integrals& ints,
                                                                      const std::vector<int>& externals,
                                                                      const GpuBondCtx* ctx,
                                                                      const SPlacer& place) {
    // bs_block views the stored operators as block-sparse: at large bond dimension this walk over
    // the whole store is real host work, so it gets its own profiled scope.
    std::unique_ptr<CProfScope> _b(new CProfScope("compSg/bsblock"));
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    _b.reset();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _r("compSg/recipe");
        CProfScope _rb("compSg/recipe/build");
        comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots);
    }
    return comp_S_region_reduce(run, X, recipe, dots, bx.secs, bx.M, externals, ctx, place);
}

std::map<std::array<int, 2>, DotOp> comp_S_facs_su2_gpu_reduced(const RunContext& run,
                                                                const RenormBlock& X,
                                                                int p,
                                                                const Integrals& ints,
                                                                const std::vector<int>& externals,
                                                                bool sysSide,
                                                                const GpuBondCtx* ctx,
                                                                const SPlacer& place) {
    std::unique_ptr<CProfScope> _b(new CProfScope("compSg/bsblock"));
    const BSBlock bx = bs_block(X);
    _b.reset();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _r("compSg/recipe");
        CProfScope _rb("compSg/recipe/build");
        comp_S_recipe_su2(X, p, ints, externals, bx, sysSide, recipe, dots);
    }
    return comp_S_region_reduce(run, X, recipe, dots, bx.secs, bx.M, externals, ctx, place);
}

} // namespace compop
