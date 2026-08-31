// Device-resident GPU grow: the forming recipes (comp-S / folded-H / normal cre-A-B as
// SContrib reductions over the stored qops), the reduce-only builders (test gates), and the
// fused form+project executor (form_and_project_facs_gpu) behind the unified entry points
// form_project_all_sys/env_gpu that the GPU grow (qops.cpp) calls.
#include "qops/dotblocks.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/cprof.hpp"
#include "common/site.hpp"
#include "dotblocks_internal.hpp"
#include "qops/config.hpp"     // qops_cfg — grow_res_chunk_doubles / ab_stash_doubles
#include "qops/mpi.hpp"        // qops_pair_owner — the distributed grow's A/B output split
// (qops/config.hpp arrives via dotblocks_internal/config includes below — pq_stored gate)
#include "qops/cuda_comp.hpp"  // gpu_bs_release_matvec_buffers (free the matvec pool before the grow)
#include "qops/cuda_gemm.hpp"
#include "qops/renorm_bs.hpp"  // BlockC

namespace dmrg {

namespace {
// Hash index over the shared `dots` pool. The former dot_id was a LINEAR scan × dot_eq per
// recipe entry — at large K that is millions of entries × hundreds of dots, the dominant
// grow/recipe host cost. The index hashes the dot's content (zero-normalized: matmul products
// carry -0.0 where sums carry +0.0, and dot_eq compares by VALUE) and verifies bucket hits with
// dot_eq — ids match the linear scan exactly (first equal wins; the pool never holds value
// duplicates), so the recipes stay bit-identical. Each recipe builder constructs a local index
// over the shared pool (re-indexing the prefix earlier builders appended — cheap, ~100s of dots).
struct DotIndex {
    std::vector<DenseMatrix>& dots;
    std::unordered_map<std::uint64_t, std::vector<int>> h;
    explicit DotIndex(std::vector<DenseMatrix>& d) : dots(d) {
        for (int k = 0; k < static_cast<int>(d.size()); ++k) h[hash(d[k])].push_back(k);
    }
    static std::uint64_t hash(const DenseMatrix& D) {
        std::uint64_t x = 1469598103934665603ull ^ (static_cast<std::uint64_t>(D.rows()) << 32 ^
                                                    static_cast<std::uint64_t>(D.cols()));
        for (const double v : D.data()) {
            const double z = v + 0.0;  // -0.0 → +0.0 (value hash, matching dot_eq's ==)
            std::uint64_t b;
            std::memcpy(&b, &z, sizeof b);
            x = (x ^ b) * 1099511628211ull;
        }
        return x;
    }
    int id(const DenseMatrix& D) {
        std::vector<int>& bucket = h[hash(D)];
        for (int k : bucket)
            if (dot_eq(dots[k], D)) return k;
        dots.push_back(D);
        bucket.push_back(static_cast<int>(dots.size()) - 1);
        return static_cast<int>(dots.size()) - 1;
    }
};

// Shared device-resident reduction for forming a family's factor lists (cre/A/B/S/H) on the GPU: one
// out block per (key, dot-id, out-bra, out-ket); each contribution adds its sector blocks with its
// (parity-folded) weight and optional transpose. Returns one DotOp per distinct key, each with one Fac
// (block, dot) per dot-id — the consolidated factor list (empty-block factors dropped). Keys with no
// non-empty contribution are absent; the caller fills in any its family expects (so the key set matches
// the CPU build). Integral weights live in the reduction (no integrals on the GPU).
// keep_dev != nullptr: accumulate each output block into the caller's DEVICE region at
// region_off[okey] (contiguous whole-block), for the matvec-S device-region reduce (§4.1-2). With
// keep_only, skip the per-block host download and return {} — the caller reduces + downloads the
// region itself. region_off must cover every output block (the Δq layout is a superset).
std::map<std::array<int, 4>, DotOp> reduce_facs_gpu(const std::vector<SContrib>& recipe,
                                                    const std::vector<DenseMatrix>& dots,
                                                    const std::vector<SecRange>& secs, int M,
                                                    bool pad_facs = false, double* keep_dev = nullptr,
                                                    const std::map<std::array<int, 7>, long>* region_off = nullptr,
                                                    bool keep_only = false,
                                                    const GpuBondCtx* ctx = nullptr) {
    auto parity = [&](int sec) { return (secs[sec].q.n & 1) ? -1.0 : 1.0; };
    OpPool op;
    std::vector<int> out_size, out_rows, out_cols;
    // O(1) lookup — the recipe loop hits this once per (contribution, source block), millions of
    // times per bond; the ordered std::map's log-n array compares were a dominant compS host cost.
    // Consumers below iterate a SORTED snapshot, so the emitted structures stay byte-identical to
    // the former ordered-map walk.
    std::unordered_map<std::array<int, 7>, int, ArrayHash> outmap;
    std::vector<ResidentRed> reds;
    for (const SContrib& c : recipe) {
        const BlockSparseOp& src = *c.src;
        for (int x = 0; x < src.nblocks(); ++x) {
            double w = c.w;
            if (c.parBra) w *= parity(src.bra[x]);  // sector-constant ±1 (bx.PX)
            if (c.parKet) w *= parity(src.ket[x]);
            const int ob = c.tr ? src.ket[x] : src.bra[x];  // transpose swaps bra/ket
            const int ok = c.tr ? src.bra[x] : src.ket[x];
            // VIRTUAL dims: a stub A/B source (host-offload) stores only its diagonal — shapes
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
            } else {
                oidx = oit->second;
            }
            // Zero-weight contributions exist only to make the output structure rank-uniform
            // (filter_sh_recipe keeps foreign-owned ones at w = 0): the slot above suffices — the
            // read would add exactly zero, would upload the source for nothing, and under a
            // distributed store the foreign values it reads no longer exist.
            if (c.w == 0.0) continue;
            ResidentRed r;
            // Virtual size (== data().size() for full blocks): a stub's pool entry must cover
            // the full block the ctx-resident device copy holds.
            r.res_src = op.add_ptr(src.blk[x].data().data(), rows * cols);
            r.out_idx = oidx;
            r.weight = w;
            r.src_pool = 0;
            r.transpose = c.tr;
            r.rows = rows;
            r.cols = cols;
            reds.push_back(r);
        }
    }
    // Sorted snapshot (== the former std::map iteration order) for every consumer below — the
    // keep list and the host fac assembly emit in exactly the old deterministic order.
    std::vector<std::pair<std::array<int, 7>, int>> outs(outmap.begin(), outmap.end());
    std::sort(outs.begin(), outs.end());
    std::vector<std::vector<double>> out;
    // A rank owning NO contribution of this call (every entry zero-weight) still needs its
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
            // Every output block MUST have a region slot: the caller's Δq layout enumerates every
            // allowed sector pair for every (key, did) in the recipe (zero-dot contributions are
            // pruned before it is built). A miss means a contribution whose block Δq disagrees with
            // its dot's Δq — summing it would produce a WRONG operator; dropping it silently would
            // hide that. Fail loud with the offending block's coordinates.
            if (it == region_off->end()) {
                const auto& k = kv.first;
                char msg[160];
                std::snprintf(msg, sizeof msg,
                              "reduce_facs_gpu: output block outside the Δq region layout "
                              "(key={%d,%d,%d,%d} did=%d bra-sec=%d ket-sec=%d)",
                              k[0], k[1], k[2], k[3], k[4], k[5], k[6]);
                throw std::runtime_error(msg);
            }
            keep.push_back({kv.second, it->second, 1, 0, 0});
        }
        if (!reds.empty())
            gpu_resident_batched_gemm(op.data, op.size, /*res_size=*/{}, /*gemms=*/{}, out, out_size,
                                      reds, ctx, /*pre_reds=*/{}, /*keep_dev=*/keep_dev, keep,
                                      /*keep_only=*/keep_only);
        if (keep_only) return {};  // the caller reads the reduced region, not the host outops
    } else if (!reds.empty()) {
        gpu_resident_batched_gemm(op.data, op.size, /*res_size=*/{}, /*gemms=*/{}, out, out_size, reds,
                                  ctx);
    }

    std::map<std::array<int, 5>, BlockSparseOp> blocks;  // (key0..3, did) → BlockSparseOp
    // Rank-uniform fac structure (pad_facs, multi-rank matvec-S): pre-register a fac for EVERY
    // (key, did) that appears in the recipe — even one whose sources are all empty on THIS rank
    // (owner-filtered zero-weight non-owned) so it produced no output block. The recipe is
    // identical on every rank (zero-weight KEEPS every contribution), so the resulting per-operator
    // fac LIST matches for the ORDER-ALIGNED cross-rank merge (qops_allreduce_bsops — the host
    // materialization path stays uniform the same way, via addf_struct's find-or-create fac). Empty
    // padded facs carry no blocks (harmless: no plan terms, no-op in the merge). np=1: not needed
    // (every source non-empty → every (key,did) already has output).
    if (pad_facs && qops_mpi().size > 1)
        for (const SContrib& c : recipe)
            blocks.emplace(std::array<int, 5>{c.key[0], c.key[1], c.key[2], c.key[3], c.did},
                           BlockSparseOp());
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
        if (O.secs.empty()) { O.secs = secs; O.M = M; }
        Fac f;
        f.block = std::move(kv.second);
        f.dot = dots[k[4]];  // k[4] = did
        f.coeff = 1.0;
        O.facs.push_back(std::move(f));
    }
    return outops;
}

// Repack a 4-int-keyed family map (from reduce_facs_gpu, keyed {i,s,0,0}) into the {i,s} complementary-S
// map, creating an empty DotOp for any (external i, spin s) absent from the reduction — so the key set
// matches the CPU build (which pre-creates every {i,s}, possibly with an empty/no-op factor).
std::map<std::array<int, 2>, DotOp> comp_S_repack(std::map<std::array<int, 4>, DotOp>& raw,
                                                  const std::vector<SecRange>& secs, int M,
                                                  const std::vector<int>& externals) {
    std::map<std::array<int, 2>, DotOp> Sout;
    for (int i : externals)
        for (int s = 0; s < 2; ++s) {
            auto it = raw.find({i, s, 0, 0});
            if (it != raw.end()) {
                Sout[{i, s}] = std::move(it->second);
            } else {
                DotOp O;
                O.secs = secs;
                O.M = M;
                Sout[{i, s}] = std::move(O);
            }
        }
    return Sout;
}

// FUSED form+project — the complementary-operator renormalization (Eqs 15-18) as a device-resident pass, no host
// round-trip: (1) the "step for intermediates" forms each operator's factor blocks Σ_k coeff_k·src_k
// from the stored qops via pre_reds INTO the res pool; (2) the GEMM step projects C†(fac⊗dot)C reading
// the FORMED res blocks (stage 1 fac·C_b → P1, stage 2 C_a^T·P1 → M); (3) the reduction R += dot(a,b)·M.
// Same result as reduce_facs_gpu(recipe) → trunc_dot_facs(C) but the formed facs never leave the GPU.
// recipe: SContrib with key = output operator, did = dot index; coeff folded into the forming weight (so
// the projection weight is dot(a,b)). Returns one renormalized BlockSparseOp per distinct output key.
// Operators are processed in BYTE-BOUNDED CHUNKS (the res pool — formed facs + P1 + M — stays O(CHUNK),
// VRAM ≈ operator size + bounded intermediates); DMRG_GROW_RES_CHUNK overrides the budget. Requires CUDA.
// ab_ctx / ab_layout (optional): stash the projected A,B (families 1,2) DEVICE-resident. When
// given, allocate the ctx's device buffer, D2D-accumulate each A,B output block into it during the chunk
// loop (keep), and fill ab_layout: {family,k0..3,bra,ket} → offset (doubles) in the buffer — so the caller
// can register the host A,B block ptrs and hand the ctx to the complementary P,Q forming without a
// GPU→host→GPU round-trip. A,B ALSO still download to the returned host map (they are stored operators).
// Cumulative projection GEMM FLOPs per output family (cre=0, A=1, B=2, S=3, H=4, P=5, Q=6) —
// debug-only tally printed per grow; answers how much of fap_exec each family carries.
double g_fap_family_flops[7] = {0, 0, 0, 0, 0, 0, 0};

std::map<std::array<int, 5>, BlockSparseOp> form_and_project_facs_gpu(
    const std::vector<SContrib>& recipe, const std::vector<DenseMatrix>& dots,
    const std::vector<SecRange>& secs, const BlockC& C, GpuBondCtx* ab_ctx = nullptr,
    std::map<std::array<int, 7>, std::size_t>* ab_layout = nullptr, const GpuBondCtx* src_ctx = nullptr,
    bool ab_offload = false) {
    auto parity = [&](int sec) { return (secs[sec].q.n & 1) ? -1.0 : 1.0; };
    // Group the recipe by (family, output operator key). The family tag keeps e.g. S {i,s,0,0} distinct
    // from A {i,0,0,0} in the UNIFIED call. keyList is SORTED so a chunk is a contiguous range of operators
    // and the grouping is deterministic.
    std::unordered_map<std::array<int, 5>, std::vector<const SContrib*>, ArrayHash> bykey;
    for (const SContrib& c : recipe) {
        // Multi-rank: drop the A/B (family 1/2) outputs owned by other ranks — this rank forms
        // and projects only ITS 2-index share (the K²·M³-dominant grow work). The missing keys
        // come back as empty take()s and the stores stay OWNED-SHARE (every downstream consumer
        // is ownership-aligned); cre/S/H stay replicated-compute (their inputs are all local).
        if ((c.family == 1 || c.family == 2 || c.family == 5 || c.family == 6) &&
            qops_pair_owner(c.key[0] * 2 + c.key[2], c.key[1] * 2 + c.key[3]) != qops_mpi().rank)
            continue;
        bykey[{c.family, c.key[0], c.key[1], c.key[2], c.key[3]}].push_back(&c);
    }
    std::vector<std::array<int, 5>> keyList;
    for (const auto& kv : bykey) keyList.push_back(kv.first);
    std::sort(keyList.begin(), keyList.end());
    const int nop = static_cast<int>(keyList.size());

    // Foreign-owned cre (family 0) is STRUCTURE-ONLY under distributed stores: its values are never
    // read on this rank — distribute_stores stubs them the moment the grow returns, and a consumer
    // that needs a foreign value hydrates it from the owner — so projecting them is pure waste
    // (K·M³ of GEMMs plus a K·M² download per bond, on EVERY rank, i.e. a cost that does not shrink
    // with the rank count). The plan is still built for them: their block keys and dims must stay
    // rank-uniform, because the hydration layout and the recipe/region enumerations read the
    // structure. Only the execution is dropped (see the flattening below). des follows cre — it is
    // the transpose of it, and the transpose of a stub is a stub.
    std::vector<char> structOnly(nop, 0);
    if (qops_mpi().size > 1 && (qops_dist_stores_mask() & 1))
        for (int i = 0; i < nop; ++i)
            if (keyList[i][0] == 0 &&
                qops_s_term_owner(keyList[i][1], keyList[i][2]) != qops_mpi().rank)
                structOnly[i] = 1;

    // Res-pool cap (formed facs + P1 + M) — the actual d_res device allocation. Chunks close when
    // the total res reaches RES_BUDGET, bounding the projection-intermediate pool directly (at high
    // M with heavily sector-fragmented blocks — e.g. the lossless-edge bonds where nR≈MR — the
    // combined P1+M would otherwise explode past the device memory). Chunking is math-invariant
    // (per-operator projection is self-contained) → bit-identical. DMRG_GROW_RES_CHUNK overrides
    // (raise it on a big GPU for fewer/larger chunks, lower it on a small card).
    std::size_t RES_BUDGET = 256u << 20;  // 256M doubles = 2 GB d_res — safe on large and small cards alike
    if (qops_cfg().grow_res_chunk_doubles > 0)
        RES_BUDGET = static_cast<std::size_t>(qops_cfg().grow_res_chunk_doubles);

    std::map<std::array<int, 5>, BlockSparseOp> result;
    for (const auto& k : keyList) result[k];  // ensure every operator key is present (maybe empty)

    // Per-bond device-resident operator context (paper Fig. 1c): upload the bond's stored-qop SOURCE blocks
    // (referenced by every fac's pre_reds) and the 4 C.slice blocks ONCE, resident, so each chunk's executor
    // REFERENCES them instead of re-uploading + host-copying them per chunk. Kills the per-chunk transfer
    // and the per-chunk host-staging copy. The matvec
    // pool is already freed before the grow, so the resident set ≈ operator size; reference-only ⇒
    // bit-identical to ctx=nullptr.
    GpuBondCtx ctx;
    ctx.set_parent(src_ctx);  // A,B sources resident in the predecessor's stash are referenced, not re-uploaded
    {
        CProfScope _ctx("grow/fap_ctx");  // resident-qops upload setup (dedup + ctx.add H2D)
        std::vector<const double*> cb;
        std::vector<int> cs;
        std::unordered_map<const double*, char> seen;
        auto add = [&](const DenseMatrix& m) {
            const double* p = m.data().data();
            if (seen.emplace(p, 0).second) { cb.push_back(p); cs.push_back(static_cast<int>(m.data().size())); }
        };
        for (const SContrib& c : recipe)
            for (int x = 0; x < c.src->nblocks(); ++x) add(c.src->blk[x]);
        for (int b = 0; b < 4; ++b)
            for (int j = 0; j < C.slice[b].nblocks(); ++j) add(C.slice[b].blk[j]);
        ctx.add(cb, cs);
    }

    // PHASE 1 (parallel over operators, mirrors make_gpu_comp_plan_bs): each operator key is independent
    // (every dedup map below is per-operator), so build each one's complete descriptor bundle LOCALLY —
    // op blocks as (ptr,size), res/out indices 0-based, stage-1 colors = occ, stage-2 colors stored as the
    // bare occurrence `o` (the chunk-global C1MAX offset is added at merge time). PHASE 2 (sequential) packs
    // operators into byte-bounded chunks and remaps the local indices to the global pools — producing the
    // same executor arrays as a serial build (the executor sorts GEMMs by color, so only the color
    // values and the per-block accumulation order matter, both preserved here) → bit-identical.
    struct SubPlan {
        int keyidx = 0;  // output operator = keyList[keyidx]
        std::vector<const double*> lop_ptr;
        std::vector<int> lop_size;
        std::vector<int> res_size, res_cols;  // local res pool: formed facs, then P1, then M
        std::vector<ResidentRed> pre_reds;
        std::vector<ResidentGemm> g1, g2;  // g2.color = bare occurrence (chunk C1MAX added at merge)
        std::vector<ResidentRed> reds;
        std::vector<int> out_size, out_rows, out_cols;
        std::vector<std::array<int, 2>> out_bk;  // per local out idx: (Mbra, Mket)
        int c1max = 1;
        std::size_t res_doubles = 0;
    };
    // INTRA-OPERATOR chunking: a SUB-PLAN is a res-bounded BATCH of ONE operator's facs (form + project +
    // reduce into the operator's output). cre/A/B/S need a single sub-plan; the folded Hamiltonian H — a
    // single operator whose projection intermediates reach tens of GB at high M (it folds Σ A·P + Σ B·Q + …
    // over the whole block) — is split into MANY. The output ACCUMULATES across a key's sub-plans (PHASE-2
    // unpack ADDS), so NO single operator can blow the d_res pool past the budget → VRAM ≈ operators holds
    // for ANY operator, not just the small ones. The projection is a sum over facs, so splitting it is
    // math-invariant (a reordered FP sum, within executor roundoff).
    std::vector<std::vector<SubPlan>> perKey(nop);  // ≥1 sub-plan per operator key
    // PHASE 1 (parallel descriptor build) — the paper's CPU "expansion of the equations into
    // matrix-matrix multiplications". Scope created by the master before the parallel region → wall time.
    auto _p1 = std::make_unique<CProfScope>("grow/fap_plan1");
#pragma omp parallel for schedule(dynamic, 1)
    for (int op = 0; op < nop; ++op) {
        // (1) gather the key's formed-fac descriptors — dedup contributions by (did, ob, ok).
        struct Contrib { const double* src; int src_size; double w; bool tr; };
        struct FacDesc { int did, ob, ok, rows, cols; std::size_t est; std::vector<Contrib> contribs; };
        std::vector<FacDesc> facs;
        std::unordered_map<std::array<int, 3>, int, ArrayHash> fbmap;  // (did, ob, ok) → facs idx
        for (const SContrib* cp : bykey.at(keyList[op])) {
            const SContrib& c = *cp;
            const BlockSparseOp& src = *c.src;
            for (int x = 0; x < src.nblocks(); ++x) {
                double w = c.w;
                if (c.parBra) w *= parity(src.bra[x]);
                if (c.parKet) w *= parity(src.ket[x]);
                const int ob = c.tr ? src.ket[x] : src.bra[x];
                const int ok = c.tr ? src.bra[x] : src.ket[x];
                // VIRTUAL dims (brows/bcols == blk dims for full blocks): a stub A/B source
                // (host-offload) stores only its diagonal — its real shape must come from the
                // virtual dims, and its data from the ctx-resident device copy.
                const int rows = c.tr ? src.bcols(x) : src.brows(x);
                const int cols = c.tr ? src.brows(x) : src.bcols(x);
                const std::array<int, 3> fk{c.did, ob, ok};
                auto it = fbmap.find(fk);
                int fi;
                if (it == fbmap.end()) {
                    fi = static_cast<int>(facs.size());
                    fbmap.emplace(fk, fi);
                    facs.push_back({c.did, ob, ok, rows, cols, 0, {}});
                } else {
                    fi = it->second;
                }
                facs[fi].contribs.push_back(
                    {src.blk[x].data().data(), src.brows(x) * src.bcols(x), w, c.tr});
            }
        }
        // (2) estimate each fac's projection res (fac + P1 + M) from the C block dims (size arithmetic, no
        // allocation; over-counts since it ignores P1/M dedup, so the actual res stays ≤ the estimate).
        for (FacDesc& f : facs) {
            const DenseMatrix& dot = dots[f.did];
            std::size_t e = static_cast<std::size_t>(f.rows) * f.cols;  // fac
            for (int b = 0; b < 4; ++b) {
                bool need = false;
                for (int a = 0; a < 4; ++a)
                    if (dot(a, b) != 0.0) { need = true; break; }
                if (!need) continue;
                const BlockSparseOp& Cb = C.slice[b];
                for (int j = 0; j < Cb.nblocks(); ++j)
                    if (f.ok == Cb.bra[j]) e += static_cast<std::size_t>(f.rows) * Cb.blk[j].cols();  // P1
            }
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) {
                    if (dot(a, b) == 0.0) continue;
                    const BlockSparseOp& Cb = C.slice[b];
                    const BlockSparseOp& Ca = C.slice[a];
                    for (int j = 0; j < Cb.nblocks(); ++j) {
                        if (f.ok != Cb.bra[j]) continue;
                        for (int ip = 0; ip < Ca.nblocks(); ++ip)
                            if (Ca.bra[ip] == f.ob)
                                e += static_cast<std::size_t>(Ca.blk[ip].cols()) * Cb.blk[j].cols();  // M
                    }
                }
            f.est = e;
        }
        // (3) greedily batch facs (Σ est ≤ RES_BUDGET, always ≥1 fac — one fac always fits); each batch is a
        // sub-plan built by the SAME proven 3-pass (STEP A/B/STAGE 2), restricted to the batch's facs.
        for (std::size_t flo = 0; flo < facs.size();) {
            std::size_t fhi = flo, est = 0;
            while (fhi < facs.size()) { est += facs[fhi].est; ++fhi; if (est >= RES_BUDGET) break; }
            SubPlan pl;
            pl.keyidx = op;
            std::unordered_map<const double*, int> lopmap;
            auto add_op_ptr = [&](const double* p, int sz) {
                auto it = lopmap.find(p);
                if (it != lopmap.end()) return it->second;
                const int idx = static_cast<int>(pl.lop_ptr.size());
                lopmap.emplace(p, idx);
                pl.lop_ptr.push_back(p);
                pl.lop_size.push_back(sz);
                return idx;
            };
            auto add_op = [&](const DenseMatrix& m) {
                return add_op_ptr(m.data().data(), static_cast<int>(m.data().size()));
            };
            auto add_res = [&](int rows, int cols) {
                const int idx = static_cast<int>(pl.res_size.size());
                pl.res_size.push_back(rows * cols);
                pl.res_cols.push_back(cols);
                pl.res_doubles += static_cast<std::size_t>(rows) * cols;
                return idx;
            };

            // STEP A — form this batch's facs (each contrib summed into its fac via pre_reds).
            std::map<int, std::vector<std::array<int, 4>>> opfacs;  // did → [(ob,ok,res,rows)] (drives emission)
            for (std::size_t fi = flo; fi < fhi; ++fi) {
                const FacDesc& f = facs[fi];
                const int fres = add_res(f.rows, f.cols);
                opfacs[f.did].push_back({f.ob, f.ok, fres, f.rows});
                for (const Contrib& cc : f.contribs) {
                    ResidentRed pr;
                    pr.res_src = add_op_ptr(cc.src, cc.src_size);
                    pr.out_idx = fres;
                    pr.weight = cc.w;
                    pr.src_pool = 0;
                    pr.transpose = cc.tr;
                    pr.rows = f.rows;
                    pr.cols = f.cols;
                    pl.pre_reds.push_back(pr);
                }
            }

        // STEP B — projection STAGE 1: P1(ob, C_b.ket[j]) += formed_res[ob,ok] · C_b.blk[j].
        std::unordered_map<std::array<int, 4>, int, ArrayHash> p1map;  // (did, b, ob, Cket) → res idx
        std::unordered_map<std::array<int, 2>, std::vector<std::array<int, 3>>, ArrayHash> p1_by_fb;
        std::unordered_map<int, int> occ;
        for (const auto& fkv : opfacs) {
            const int did = fkv.first;
            const DenseMatrix& dot = dots[did];
            for (int b = 0; b < 4; ++b) {
                bool need = false;
                for (int a = 0; a < 4; ++a)
                    if (dot(a, b) != 0.0) { need = true; break; }
                if (!need) continue;
                const BlockSparseOp& Cb = C.slice[b];
                for (const auto& fb : fkv.second) {
                    const int ob = fb[0], ok = fb[1], fres = fb[2], frows = fb[3];
                    const int fcols = pl.res_cols[fres];
                    for (int j = 0; j < Cb.nblocks(); ++j) {
                        if (ok != Cb.bra[j]) continue;
                        const std::array<int, 4> key{did, b, ob, Cb.ket[j]};
                        auto pit = p1map.find(key);
                        int ridx;
                        if (pit == p1map.end()) {
                            ridx = add_res(frows, Cb.blk[j].cols());
                            p1map.emplace(key, ridx);
                            p1_by_fb[{did, b}].push_back({ob, Cb.ket[j], ridx});
                        } else {
                            ridx = pit->second;
                        }
                        const int o = occ[ridx]++;
                        ResidentGemm g;
                        g.m = frows;
                        g.k = fcols;
                        g.n = Cb.blk[j].cols();
                        g.a_pool = 1; g.a_idx = fres;            // FORMED fac block (res pool, local)
                        g.b_pool = 0; g.b_idx = add_op(Cb.blk[j]);  // C.slice block (op pool, local)
                        g.c_idx = ridx;
                        g.beta = o == 0 ? 0.0 : 1.0;
                        g.color = o;
                        pl.g1.push_back(g);
                    }
                }
            }
        }
        for (const auto& kv : occ) pl.c1max = std::max(pl.c1max, kv.second);

        // STAGE 2 + REDUCTION: M(C_a.ket[ip], Pket) += C_a^T·P1 ; R(Mbra,Mket) += dot(a,b)·M.
        std::unordered_map<std::array<int, 5>, int, ArrayHash> mmap;  // (did, a, b, Mbra, Mket) → res idx
        std::unordered_map<int, int> mocc;
        std::unordered_map<std::array<int, 2>, int, ArrayHash> rmap;  // (Mbra, Mket) → local out idx
        for (const auto& fkv : opfacs) {
            const int did = fkv.first;
            const DenseMatrix& dot = dots[did];
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) {
                    const double w = dot(a, b);  // fac coeff folded into forming ⇒ just dot(a,b)
                    if (w == 0.0) continue;
                    auto pit = p1_by_fb.find({did, b});
                    if (pit == p1_by_fb.end()) continue;
                    const BlockSparseOp& Ca = C.slice[a];
                    for (const auto& p1 : pit->second) {
                        const int Pbra = p1[0], Pket = p1[1], p1res = p1[2];
                        const int Pcols = pl.res_cols[p1res];
                        for (int ip = 0; ip < Ca.nblocks(); ++ip) {
                            if (Ca.bra[ip] != Pbra) continue;
                            const int Mbra = Ca.ket[ip], Mket = Pket;
                            const std::array<int, 5> mkey{did, a, b, Mbra, Mket};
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
                                } else {
                                    outidx = rit->second;
                                }
                                ResidentRed r;
                                r.res_src = mres;       // local res idx (M); src_pool stays 1
                                r.out_idx = outidx;     // local out idx
                                r.weight = w;
                                pl.reds.push_back(r);
                            } else {
                                mres = mit->second;
                            }
                            const int o = mocc[mres]++;
                            ResidentGemm g;
                            g.transA = true;
                            g.m = Ca.blk[ip].cols();
                            g.k = Ca.blk[ip].rows();
                            g.n = Pcols;
                            g.a_pool = 0; g.a_idx = add_op(Ca.blk[ip]);  // C.slice block (op pool, local)
                            g.b_pool = 1; g.b_idx = p1res;               // P1 block (res pool, local)
                            g.c_idx = mres;
                            g.beta = o == 0 ? 0.0 : 1.0;
                            g.color = o;  // bare occurrence; PHASE 2 adds the chunk C1MAX offset
                            pl.g2.push_back(g);
                        }
                    }
                }
        }
            perKey[op].push_back(std::move(pl));
            flo = fhi;
        }  // end fac-batch loop
    }      // end per-key loop
    _p1.reset();  // close grow/fap_plan1 (PHASE 1 wall)

    // Flatten the per-key sub-plans into one list (the unit PHASE 2 chunks over). A structure-only
    // key never reaches it: its output is emitted here as a STUB (block keys + true dims from the
    // plan, zero payload). The stub's compact bytes are the diagonals of the blocks, which carry no
    // meaning for cre (ΔN = ±1 ⇒ no diagonal sector blocks at all), so zeros are exact. Block order
    // matches the executor unpack's first-seen order, keeping the structure byte-comparable to the
    // owner's.
    std::vector<SubPlan> plans;
    for (int op = 0; op < nop; ++op) {
        if (structOnly[op]) {
            BlockSparseOp& bs = result[keyList[op]];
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
        for (SubPlan& sp : perKey[op]) plans.push_back(std::move(sp));
    }
    const int nplan = static_cast<int>(plans.size());

    // Diagnostic (profile): each sub-plan's res is now bounded by ~RES_BUDGET, so max_subplan ≈ RES_BUDGET
    // confirms the intra-operator chunking holds the d_res pool to the budget regardless of which operator
    // (the folded H) is largest. total_res is the grand total over all sub-plans / chunks.
    if (prof_level() >= 3) {  // grow res-pool footprint diagnostic — deep debug only
        std::size_t tot = 0, mx = 0;
        int mxp = 0;
        for (int p = 0; p < nplan; ++p) {
            tot += plans[p].res_doubles;
            if (plans[p].res_doubles > mx) { mx = plans[p].res_doubles; mxp = p; }
        }
        if (mx * 8 > (1ull << 30) || tot * 8 > (4ull << 30)) {  // >1 GB max sub-plan or >4 GB total
            const std::array<int, 5>& k = keyList[plans[mxp].keyidx];
            std::fprintf(stderr,
                "    [debug] grow res-pool: nop=%d nsubplan=%d total_res=%.2fGB · max_subplan=%.2fGB "
                "key={fam%d,%d,%d,%d,%d} g1=%zu g2=%zu · RES_BUDGET=%.2fGB\n",
                nop, nplan, tot * 8 / 1e9, mx * 8 / 1e9, k[0], k[1], k[2], k[3], k[4],
                plans[mxp].g1.size(), plans[mxp].g2.size(), RES_BUDGET * 8 / 1e9);
        }
    }

    // PHASE 2 (sequential): pack sub-plans into byte-bounded chunks (d_res ≤ ~RES_BUDGET), remap local
    // indices to the chunk-global pools, run the executor, unpack. A key's sub-plans may span chunks, so the
    // unpack ACCUMULATES into result[key] (add to an existing (bra,ket) block, else push) — accmap tracks
    // which result block each (keyidx, bra, ket) lives in across chunks.
    // Device-resident A,B stash: pre-assign a device offset (doubles) for every A,B (family 1,2)
    // output block, so the chunk loop can D2D-accumulate them into ab_ctx's buffer instead of the wastack
    // re-uploading them from host. Offset is by cumulative out-block size; a block seen in >1 sub-plan
    // (cross-chunk accumulate) gets ONE offset (the keep gather sums the contributions, matching the
    // host unpack). ab_layout (keyed {family,k0..3,bra,ket}) lets the caller map its host A,B blocks here.
    // The A,B device stash is CONDITIONAL on a VRAM budget. If the full A,B
    // footprint ≤ budget, stash it device-resident (D2D from the fap output) so the wastack references it
    // — no round-trip. If NOT (large M, where the full A,B would be the VRAM ceiling), skip the stash: ab_off stays empty ⇒ no keep, no layout ⇒ the wastack uploads its
    // A,B slices per output-pair chunk (bounded). DMRG_AB_STASH overrides the budget (0 = never stash).
    std::map<std::array<int, 3>, std::size_t> ab_off;  // (keyidx,bra,ket) → offset (doubles) in ab_ctx
    if (ab_ctx) {
        std::map<std::array<int, 3>, std::size_t> cand;
        std::size_t ab_total = 0;
        for (int p = 0; p < nplan; ++p) {
            // Stash A,B (families 1,2): they are the P,Q forming inputs and the bulk of the
            // staging traffic; the residual staging is C.slice (the per-grow truncation matrix,
            // not resident-able), so stashing cre/S/H would gain nothing and enlarge the stash.
            // Mode A additionally stashes the recursively-grown P,Q (families 5,6) — they are
            // the next bond's comp-side matvec operands and would otherwise upload per bond.
            const int fam = keyList[plans[p].keyidx][0];
            if (fam != 1 && fam != 2 && !(qops_cfg().pq_stored && (fam == 5 || fam == 6)))
                continue;
            for (std::size_t li = 0; li < plans[p].out_bk.size(); ++li) {
                const std::array<int, 3> k{plans[p].keyidx, plans[p].out_bk[li][0], plans[p].out_bk[li][1]};
                if (cand.emplace(k, ab_total).second) ab_total += plans[p].out_size[li];
            }
        }
        std::size_t STASH_BUDGET = 1u << 30;  // doubles (8 GB) — the moderate-bond-dimension case
        // ACTIVE A/B host-offload: the stash GATES the spill (spill_ab is layout-gated), so the
        // 8-GB perf default would cut the RAM saving off exactly where the A/B get big (the
        // n16 BD=6000 OOM: stash → 0 from the bond where A/B crossed 8 GB, blocks stayed full,
        // host RAM reverted to the un-offloaded profile). Under offload only the free-VRAM-aware
        // cap below limits the stash; DMRG_AB_STASH still overrides.
        if (ab_offload) STASH_BUDGET = std::numeric_limits<std::size_t>::max();
        if (qops_cfg().ab_stash_doubles >= 0)
            STASH_BUDGET = static_cast<std::size_t>(qops_cfg().ab_stash_doubles);
        // Free-VRAM-aware cap: the stash persists into the NEXT matvec, whose adaptive U/V budget
        // self-limits to free VRAM — so the ONLY OOM risk is stash + the matvec's d_op + the U/V floor
        // exceeding TOTAL device memory. Reserve the retained max matvec d_op + a U/V floor and cap the
        // stash at the remainder. At large bond dimension the d_op dominates VRAM ⇒ the cap collapses ⇒ the
        // stash is skipped (uploads instead) ⇒ the stash NEVER crowds the matvec into an OOM. So the
        // resident stash (the only extra VRAM this adds) backs off exactly when memory is tight.
        if (const std::size_t total_d = gpu_total_vram_bytes() / sizeof(double)) {
            const std::size_t reserve_d = gpu_bs_dop_slot_doubles() + (128u << 20);  // max d_op + ~1GB U/V floor
            const std::size_t safe = total_d > reserve_d ? total_d - reserve_d : 0;
            STASH_BUDGET = std::min(STASH_BUDGET, safe);
        }
        if (ab_total <= STASH_BUDGET) {  // fits ⇒ stash device-resident
            ab_off = std::move(cand);
            ab_ctx->alloc_resident(ab_total);
            if (ab_layout)
                for (const auto& kv : ab_off) {
                    const std::array<int, 5>& fk = keyList[kv.first[0]];
                    (*ab_layout)[{fk[0], fk[1], fk[2], fk[3], fk[4], kv.first[1], kv.first[2]}] = kv.second;
                }
        }
        // else: ab_off empty ⇒ the wastack uploads A,B per chunk (bounded), no device stash.
    }

    std::map<std::array<int, 3>, int> accmap;  // (keyidx, bra, ket) → block index in result[key]
    int lo = 0;
    while (lo < nplan) {
        int hi = lo;
        std::size_t rr = 0;
        while (hi < nplan) { rr += plans[hi].res_doubles; ++hi; if (rr >= RES_BUDGET) break; }  // ≥1 sub-plan
        int C1MAX = 1;  // chunk-global stage-2 color base (= max stage-1 occurrence over the chunk)
        for (int p = lo; p < hi; ++p) C1MAX = std::max(C1MAX, plans[p].c1max);

        std::unordered_map<const double*, int> opmap;  // global op pool: distinct source + C.slice blocks
        std::vector<const double*> op_data;
        std::vector<int> op_size;
        auto add_op = [&](const double* p, int sz) {
            auto it = opmap.find(p);
            if (it != opmap.end()) return it->second;
            const int idx = static_cast<int>(op_data.size());
            opmap.emplace(p, idx);
            op_data.push_back(p);
            op_size.push_back(sz);
            return idx;
        };
        std::vector<int> res_size, res_cols;
        std::vector<ResidentRed> pre_reds, reds;
        std::vector<ResidentGemm> gemms;
        std::vector<int> out_size, out_rows, out_cols;
        struct Unp { int keyidx, outidx, bra, ket; };
        std::vector<Unp> unp;
        { CProfScope _m("grow/fap_merge");  // PHASE 2 sequential remap (local→global pool indices)
        for (int p = lo; p < hi; ++p) {
            SubPlan& pl = plans[p];
            if (qops_cfg().debug) {  // per-family GEMM work — sizes what distributing a family buys
                double fl = 0.0;
                for (const ResidentGemm& g : pl.g1) fl += 2.0 * g.m * g.n * g.k;
                for (const ResidentGemm& g : pl.g2) fl += 2.0 * g.m * g.n * g.k;
                g_fap_family_flops[keyList[pl.keyidx][0]] += fl;
            }
            const int res_base = static_cast<int>(res_size.size());
            const int out_base = static_cast<int>(out_size.size());
            std::vector<int> gop(pl.lop_ptr.size());  // local op idx → global op idx
            for (std::size_t i = 0; i < pl.lop_ptr.size(); ++i) gop[i] = add_op(pl.lop_ptr[i], pl.lop_size[i]);
            res_size.insert(res_size.end(), pl.res_size.begin(), pl.res_size.end());
            res_cols.insert(res_cols.end(), pl.res_cols.begin(), pl.res_cols.end());
            for (ResidentRed r : pl.pre_reds) { r.res_src = gop[r.res_src]; r.out_idx += res_base; pre_reds.push_back(r); }
            for (ResidentGemm g : pl.g1) { g.a_idx += res_base; g.b_idx = gop[g.b_idx]; g.c_idx += res_base; gemms.push_back(g); }
            for (ResidentGemm g : pl.g2) { g.a_idx = gop[g.a_idx]; g.b_idx += res_base; g.c_idx += res_base; g.color += C1MAX; gemms.push_back(g); }
            for (ResidentRed r : pl.reds) { r.res_src += res_base; r.out_idx += out_base; reds.push_back(r); }
            out_size.insert(out_size.end(), pl.out_size.begin(), pl.out_size.end());
            out_rows.insert(out_rows.end(), pl.out_rows.begin(), pl.out_rows.end());
            out_cols.insert(out_cols.end(), pl.out_cols.begin(), pl.out_cols.end());
            for (std::size_t li = 0; li < pl.out_bk.size(); ++li)
                unp.push_back({pl.keyidx, out_base + static_cast<int>(li), pl.out_bk[li][0], pl.out_bk[li][1]});
        }
        }  // close grow/fap_merge

        // A,B stash (only when it fit the budget ⇒ ab_off non-empty): this chunk's A,B output blocks
        // are D2D-accumulated into ab_ctx's device buffer (keep), so the just-formed A,B stay resident for
        // the complementary P,Q forming (no host round-trip). If not stashed, keep is empty and the wastack
        // uploads A,B per chunk instead.
        const bool ab_stashed = !ab_off.empty();
        std::vector<std::array<long, 5>> keep;  // {out_idx, ab_ctx offset, 1, 0, 0} (contiguous)
        if (ab_stashed)
            for (const Unp& u : unp) {
                const int fam = keyList[u.keyidx][0];
                if (fam == 1 || fam == 2 ||
                    (qops_cfg().pq_stored && (fam == 5 || fam == 6)))  // stash set: see ab_off loop
                    keep.push_back({u.outidx, static_cast<long>(ab_off.at({u.keyidx, u.bra, u.ket})),
                                    1, 0, 0});
            }

        // Executor call for this chunk: pre_reds (form facs) → GEMMs (project) → reds (R += dot·M).
        std::vector<std::vector<double>> out;
        { CProfScope _e("grow/fap_exec");
          gpu_resident_batched_gemm(op_data, op_size, res_size, gemms, out, out_size, reds, &ctx, pre_reds,
                                    ab_stashed ? ab_ctx->stash_buffer() : nullptr, keep); }
        { CProfScope _u("grow/fap_unpack");
          for (const Unp& u : unp) {
              BlockSparseOp& bs = result[keyList[u.keyidx]];
              const std::array<int, 3> ak{u.keyidx, u.bra, u.ket};
              auto it = accmap.find(ak);
              if (it == accmap.end()) {  // first contribution to this output block
                  accmap.emplace(ak, static_cast<int>(bs.blk.size()));
                  // MOVE the executor's download buffer straight into the block (it already holds exactly
                  // out_rows·out_cols doubles) — no std::copy, no zero-fill.
                  bs.bra.push_back(u.bra);
                  bs.ket.push_back(u.ket);
                  bs.blk.emplace_back(out_rows[u.outidx], out_cols[u.outidx], std::move(out[u.outidx]));
              } else {  // a later sub-plan of the same operator → accumulate into the existing block
                  std::vector<double>& dst = bs.blk[it->second].data();
                  const std::vector<double>& src = out[u.outidx];
                  for (std::size_t e = 0; e < src.size(); ++e) dst[e] += src[e];
              }
          } }
        lo = hi;
    }
    if (qops_cfg().debug && qops_mpi().rank == 0) {
        double t = 0.0;
        for (double f : g_fap_family_flops) t += f;
        if (t > 0)
            std::fprintf(stderr,
                         "[fap] cumulative GEMM TFLOP by family: cre %.2f · A %.2f · B %.2f · S "
                         "%.2f · H %.2f · P %.2f · Q %.2f\n",
                         g_fap_family_flops[0] / 1e12, g_fap_family_flops[1] / 1e12,
                         g_fap_family_flops[2] / 1e12, g_fap_family_flops[3] / 1e12,
                         g_fap_family_flops[4] / 1e12, g_fap_family_flops[5] / 1e12,
                         g_fap_family_flops[6] / 1e12);
    }
    return result;
}
}  // namespace

// Build the complementary S factor lists (ENV dot order) on the GPU (complementary-operator "form intermediates on
// the fly", Eq 24): the dot-recursion's S consolidation O.facs = Σ_k coeff_k·src_k (one factor per
// distinct dot) done as a device-resident WEIGHTED REDUCTION instead of the host bs_axpy. The sources
// are the stored qops X.S, X.B, X.A^T and the site-extended bx.cre/des/IX — all M×M block-sparse on
// X's basis; in the env dot order the Jordan-Wigner parity lives entirely in the 4×4 DOT, so S is a
// PURE reduction (one transpose flag for X.A^T) — no parity-scaled blocks (unlike the sys order), no
// matrix product, no host-materialized fac blocks. Mirrors the S loop of build_env_dotblocks (rec=true)
// term-for-term; bit-faithful up to GPU-reduction FP roundoff. The block-parts referenced are the
// stored operators (streaming model preserved). Requires a CUDA device (the reduction throws without).
// The complementary S forming recipe (ENV dot order, Eq 24): X.S extended + the dot-site integral terms.
// Env order: parity is in the 4×4 dot → pure reduction (one transpose flag for X.A^T). Mirrors the S loop
// of build_env_dotblocks term-for-term. `bx` must outlive the recipe (it holds the srcs).
void comp_S_recipe_env(const RenormBlock& X, int p, const Integrals& ints,
                       const std::vector<int>& externals, const BSBlock& bx, const SiteOperators& so,
                       std::vector<SContrib>& recipe, std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const int ne = static_cast<int>(externals.size());
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](int i, int s, const BlockSparseOp& src, const DenseMatrix& D, double w, bool tr) {
        recipe.push_back({{i, s, 0, 0}, dotid(D), &src, w, tr, false, false, /*family S*/3});  // env: parity in dot
    };
    for (int ii = 0; ii < ne; ++ii)
        for (int s = 0; s < 2; ++s) {
            const int i = externals[ii];
            rec(i, s, X.S.m.at({i, s}), oP, 1.0, false);
            const double hip = ints.h(i, p, s);
            if (hip != 0.0) rec(i, s, bx.IX, oa[s], 0.5 * hip, false);
            for (int t = 0; t < 2; ++t) {
                for (int gk : Sorb)
                    for (int gl : Sorb) {  // j=p
                        const double v = ints.v(i, p, gk, gl, s, t);
                        if (v == 0.0) continue;
                        const Fetched2 f = fetch_B(X, {gk, gl, t, t});  // base-only store (KY09 §III.A)
                        if (f.op) rec(i, s, *f.op, oa[s], v * f.sign, f.tr);
                    }
                for (int gj : Sorb)
                    for (int gl : Sorb) {  // k=p (X.A^T)
                        const double v = ints.v(i, gj, p, gl, s, t);
                        if (v == 0.0) continue;
                        const Fetched2 f = fetch_A(X, {gj, gl, s, t});
                        if (f.op) rec(i, s, *f.op, oc[t], v * f.sign, !f.tr);
                    }
                for (int gj : Sorb)
                    for (int gk : Sorb) {  // l=p
                        const double v = ints.v(i, gj, gk, p, s, t);
                        if (v == 0.0) continue;
                        const Fetched2 f = fetch_B(X, {gk, gj, t, s});
                        if (f.op) rec(i, s, *f.op, oa[t], -v * f.sign, f.tr);
                    }
                for (int gj : Sorb) {  // {k,l}=p
                    const double v = ints.v(i, gj, p, p, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.des(loc(X, gj), s), matmul(matmul(oc[t], oa[t]), oP), v, false);
                }
                for (int gl : Sorb) {  // {j,k}=p
                    const double v = ints.v(i, p, p, gl, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.des(loc(X, gl), t), matmul(matmul(oc[t], oP), oa[s]), v, false);
                }
                for (int gk : Sorb) {  // {j,l}=p
                    const double v = ints.v(i, p, gk, p, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.cre(loc(X, gk), t), matmul(matmul(oP, oa[t]), oa[s]), v, false);
                }
                const double vppp = ints.v(i, p, p, p, s, t);
                if (vppp != 0.0) rec(i, s, bx.IX, matmul(matmul(oc[t], oa[t]), oa[s]), vppp, false);
            }
        }
}

// SYS dot order counterpart: the dot folds the JW block parity via bs_diag_mul_left/right(bx.PX,·); since
// bx.PX is sector-constant ((-1)^N), that is a per-sector-block scalar ±1 folded into the WEIGHT
// (parBra/parKet) — still a pure reduction over the stored qops. Mirrors the S loop of build_sys_dotblocks.
void comp_S_recipe_sys(const RenormBlock& X, int p, const Integrals& ints,
                       const std::vector<int>& externals, const BSBlock& bx, const SiteOperators& so,
                       std::vector<SContrib>& recipe, std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Idot = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const int ne = static_cast<int>(externals.size());
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](int i, int s, const BlockSparseOp& src, const DenseMatrix& D, double w, bool tr,
                   bool parBra, bool parKet) {
        recipe.push_back({{i, s, 0, 0}, dotid(D), &src, w, tr, parBra, parKet, /*family S*/3});
    };
    for (int ii = 0; ii < ne; ++ii)
        for (int s = 0; s < 2; ++s) {
            const int i = externals[ii];
            rec(i, s, X.S.m.at({i, s}), Idot, 1.0, false, false, false);
            const double hip = ints.h(i, p, s);
            if (hip != 0.0) rec(i, s, bx.PX, oa[s], 0.5 * hip, false, false, false);
            for (int t = 0; t < 2; ++t) {
                // Base-only store (KY09 §III.A): non-canonical B reads become canonical + transpose; the
                // par flags anchor to the STORED matrix (M = op_tr(P_pb·S·P_pk)), so a fetched
                // transpose flips tr AND swaps parBra↔parKet. A partners are a pure sign.
                for (int gk : Sorb)
                    for (int gl : Sorb) {  // j=p : diag_mul_right(X.B, PX) → parKet
                        const double v = ints.v(i, p, gk, gl, s, t);
                        if (v == 0.0) continue;
                        const Fetched2 f = fetch_B(X, {gk, gl, t, t});
                        if (f.op) rec(i, s, *f.op, oa[s], v, f.tr, f.tr, !f.tr);
                    }
                for (int gj : Sorb)
                    for (int gl : Sorb) {  // k=p : diag_mul_left(PX, X.A^T) → transpose + parity(X.A.ket)
                        const double v = ints.v(i, gj, p, gl, s, t);
                        if (v == 0.0) continue;
                        const Fetched2 f = fetch_A(X, {gj, gl, s, t});
                        if (f.op) rec(i, s, *f.op, oc[t], v * f.sign, true, false, true);
                    }
                for (int gj : Sorb)
                    for (int gk : Sorb) {  // l=p : diag_mul_left(PX, X.B) → parBra
                        const double v = ints.v(i, gj, gk, p, s, t);
                        if (v == 0.0) continue;
                        const Fetched2 f = fetch_B(X, {gk, gj, t, s});
                        if (f.op) rec(i, s, *f.op, oa[t], -v, f.tr, !f.tr, f.tr);
                    }
                for (int gj : Sorb) {  // {k,l}=p : bx.des, no parity
                    const double v = ints.v(i, gj, p, p, s, t);
                    if (v != 0.0) rec(i, s, bx.des(loc(X, gj), s), matmul(oc[t], oa[t]), v, false, false, false);
                }
                for (int gl : Sorb) {  // {j,k}=p : diag_mul_right(diag_mul_left(PX, des), PX) → parBra+parKet
                    const double v = ints.v(i, p, p, gl, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.des(loc(X, gl), t), matmul(oc[t], oa[s]), v, false, true, true);
                }
                for (int gk : Sorb) {  // {j,l}=p : bx.cre, no parity
                    const double v = ints.v(i, p, gk, p, s, t);
                    if (v != 0.0) rec(i, s, bx.cre(loc(X, gk), t), matmul(oa[t], oa[s]), v, false, false, false);
                }
                const double vppp = ints.v(i, p, p, p, s, t);
                if (vppp != 0.0)
                    rec(i, s, bx.PX, matmul(matmul(oc[t], oa[t]), oa[s]), vppp, false, false, false);
            }
        }
}

namespace {
// Repack the PROJECTED map (from form_and_project_facs_gpu, keyed {family, i,s,0,0}) into the {i,s}
// renormalized-S map (family 3 = S), with an empty block for any (external i, spin s) absent.
std::map<std::array<int, 2>, BlockSparseOp> comp_S_repack_proj(
    std::map<std::array<int, 5>, BlockSparseOp>& raw, const std::vector<int>& externals) {
    std::map<std::array<int, 2>, BlockSparseOp> out;
    for (int i : externals)
        for (int s = 0; s < 2; ++s) {
            auto it = raw.find({3, i, s, 0, 0});  // family 3 = S
            out[{i, s}] = (it != raw.end()) ? std::move(it->second) : BlockSparseOp();
        }
    return out;
}
}  // namespace

// Build the complementary S factor lists (reduce-only; for the gate + non-fused path). See
// comp_S_recipe_{env,sys}. Bit-faithful to the CPU S build up to GPU-reduction roundoff.
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_env_gpu(const RenormBlock& X, int p,
                                                              const Integrals& ints,
                                                              const std::vector<int>& externals,
                                                              const GpuBondCtx* ctx) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    { CProfScope _r("compSg/recipe");
      comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots);
      // multi-rank: per-rank PARTIAL S from owned contributions (zero-weight non-owned → rank-uniform
      // structure for the flat merge in build_comp). No-op at 1 rank.
      filter_sh_recipe(recipe, X, /*zero_weight=*/true); }
    std::map<std::array<int, 4>, DotOp> raw;
    { CProfScope _f("compSg/form");
      raw = reduce_facs_gpu(recipe, dots, bx.secs, bx.M, /*pad_facs=*/true, nullptr, nullptr, false,
                            ctx); }
    return comp_S_repack(raw, bx.secs, bx.M, externals);
}
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_sys_gpu(const RenormBlock& X, int p,
                                                              const Integrals& ints,
                                                              const std::vector<int>& externals,
                                                              const GpuBondCtx* ctx) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    { CProfScope _r("compSg/recipe");
      comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots);
      // multi-rank: per-rank PARTIAL S from owned contributions (zero-weight non-owned → rank-uniform
      // structure for the flat merge in build_comp). No-op at 1 rank.
      filter_sh_recipe(recipe, X, /*zero_weight=*/true); }
    std::map<std::array<int, 4>, DotOp> raw;
    { CProfScope _f("compSg/form");
      raw = reduce_facs_gpu(recipe, dots, bx.secs, bx.M, /*pad_facs=*/true, nullptr, nullptr, false,
                            ctx); }
    return comp_S_repack(raw, bx.secs, bx.M, externals);
}

// §4.1-2 DEVICE-REGION REDUCE of the matvec comp-S: form the S owner-partial into a RANK-UNIFORM
// device region (Δq-enumerated layout — identical on every rank, NOT the owner-dependent
// formed-block set), complete it with gpu_allreduce_region (NCCL/CUDA-aware — the point of §4.1-2,
// replacing the host qops_allreduce_bsops), then download + unpack ONLY the (i,s) sub-regions this
// rank OWNS (qops_s_term_owner — the µ S-coupling terms are keyed by the same function, so no other
// S values are ever read here). Foreign (i,s) are returned as EMPTY DotOps (structure-less): their
// coupling terms simply don't exist on this rank's µ list. `recipe` is consumed (owner-filtered
// zero-weight in place, then pruned to the weighted contributions).
// The region is processed in SLABS of whole (i,s) keys (qops_forming_budget_doubles): it grows as
// K_ext·M²·fill — tens of GB at production bond dimension — and it is a transient of EVERY bond,
// coexisting with the resident stores, the A/B stash and the matvec pools. Slabbing bounds both the
// device scratch and the host download buffer; the slab sequence is derived from the rank-uniform
// layout, so the per-slab collectives stay aligned across ranks.
//
// The completion is an ALLREDUCE even though each rank keeps only the keys it owns. A reduce into
// each key's owner moves half a ring allreduce's bytes, but it needs one collective per owner
// instead of one per budget-sized slab: measured at np=64 across 16 nodes that turned ~20 calls of
// 2 GB into ~64 of 0.6 GB and the effective rate fell from ~16 to ~5 GB/s — 3× SLOWER despite the
// halved volume. Turning the volume win into a time win needs one collective for the whole slab
// that still delivers each rank only its share (a reduce-scatter), and that in turn needs a layout
// carrying one equal-sized piece per rank inside every slab — a layout redesign, not a swap of
// collective. Until then the allreduce's bandwidth beats the reduce's latency.
std::map<std::array<int, 2>, DotOp> comp_S_region_reduce(
    const RenormBlock& X, std::vector<SContrib>& recipe, const std::vector<DenseMatrix>& dots,
    const std::vector<SecRange>& secs, int M, const std::vector<int>& externals,
    const GpuBondCtx* ctx) {
    const int nsec = static_cast<int>(secs.size());
    struct Slot { int did, ob, ok; long off; int rows, cols; };
    std::map<std::array<int, 2>, std::vector<Slot>> layout;
    long total = 0;
    { CProfScope _r("compSg/recipe");  // owner filter + Δq region layout (host, replicated per rank)
      filter_sh_recipe(recipe, X, /*zero_weight=*/true);  // owned contributions only (no-op at 1 rank)

      // Δq of each dot (rank-uniform: the 4×4 dot's QN change). The layout below assumes every dot
      // is a PURE single-Δq tensor — verified over ALL non-zero entries: a mixed-Δq dot would make
      // the enumeration wrong and its off-Δq blocks would sum into a WRONG S. An ALL-ZERO dot
      // (algebraically vanishing site-operator products enter the recipe as a zero 4×4) has no Δq;
      // its contributions are exact no-ops (the dot multiplies the block at consume time), so they
      // are dropped from the recipe up front — identically on every rank (the dots are recipe-built,
      // not data-dependent), keeping the layout and the formed structure rank-uniform.
      std::vector<SZ> dqDot(dots.size());
      std::vector<char> dotZero(dots.size(), 1);
      for (std::size_t d = 0; d < dots.size(); ++d) {
          for (int a = 0; a < 4; ++a)
              for (int b = 0; b < 4; ++b)
                  if (dots[d](a, b) != 0.0) {
                      const SZ dq = kSiteQN[a] - kSiteQN[b];
                      if (dotZero[d]) { dqDot[d] = dq; dotZero[d] = 0; }
                      else if (!(dq == dqDot[d]))
                          throw std::runtime_error("comp_S_region_reduce: mixed-Δq dot in the S recipe");
                  }
      }
      recipe.erase(std::remove_if(recipe.begin(), recipe.end(),
                                  [&](const SContrib& c) { return dotZero[c.did] != 0; }),
                   recipe.end());
      // (i,s) → dids present in the recipe (rank-uniform — zero-weight keeps every contribution).
      std::map<std::array<int, 2>, std::set<int>> didsPer;
      for (const SContrib& c : recipe) didsPer[{c.key[0], c.key[1]}].insert(c.did);

      // Rank-uniform region layout: per (i,s, did), every Δq-allowed (ob,ok) sector-pair block.
      // dqS = comp-S annihilation QN (ΔN=-1, Δ2Sz=-cre); block Δq = dqS - dq(dot). Genuinely-zero
      // Δq-allowed pairs (no contribution anywhere) form as zeros and are dropped on unpack.
      for (const auto& kv : didsPer) {
          const int i = kv.first[0], s = kv.first[1];
          const SZ dqS(-1, s == 0 ? -1 : +1);  // = -dq_cre(s)
          for (int did : kv.second) {
              const SZ dqB = dqS - dqDot[did];
              for (int ob = 0; ob < nsec; ++ob)
                  for (int ok = 0; ok < nsec; ++ok)
                      if (secs[ob].q == secs[ok].q + dqB) {
                          layout[kv.first].push_back({did, ob, ok, total, secs[ob].len, secs[ok].len});
                          total += static_cast<long>(secs[ob].len) * secs[ok].len;
                      }
          }
      }
      // The zero-weight (non-owned) contributions have served their purpose: the layout above is
      // enumerated from the FULL recipe, so the region is rank-uniform WITHOUT executing them. Drop
      // them from the execution — a w=0 axpy adds exactly nothing to the region values, but it
      // uploads its source blocks and runs full-S-sized reductions on EVERY rank (measured: the
      // form bracket did not shrink with np at all — each rank paid the whole structural S). What
      // remains executes ~1/np of the work from ~1/np of the sources; untouched slots stay zero
      // and the cross-rank reduce completes them.
      recipe.erase(std::remove_if(recipe.begin(), recipe.end(),
                                  [](const SContrib& c) { return c.w == 0.0; }),
                   recipe.end());
    }

    // SLAB PARTITION: each (i,s) key's slots were appended contiguously above (in the rank-uniform
    // didsPer order), so consecutive keys form a contiguous sub-region that can be formed, completed
    // and unpacked on its own. Slab boundaries fall only BETWEEN keys, and the per-slab contribution
    // buckets keep the recipe order, so every output block still sees the same contributions in the
    // same sequence — bit-identical to forming the region whole. One key's region (≈ total/(2·K_ext))
    // is the floor.
    struct RKey {
        const std::array<int, 2>* key;
        long slab_off;  // this key's offset INSIDE its slab (the region layout is per-slab rebased)
    };
    struct RSlab {
        long len = 0;
        std::vector<RKey> keys;
    };
    std::vector<RSlab> slabs;
    const long budget = static_cast<long>(qops_comps_slab_doubles());
    for (const auto& kv : layout) {
        const Slot& last = kv.second.back();
        const long klen = last.off + static_cast<long>(last.rows) * last.cols - kv.second.front().off;
        if (slabs.empty() || (slabs.back().len > 0 && slabs.back().len + klen > budget))
            slabs.push_back({0, {}});
        slabs.back().keys.push_back({&kv.first, slabs.back().len});
        slabs.back().len += klen;
    }
    // Bucket the contributions by slab (recipe order preserved within each bucket — see above).
    std::map<std::array<int, 2>, int> keySlab;
    for (std::size_t si = 0; si < slabs.size(); ++si)
        for (const RKey& rk : slabs[si].keys) keySlab[*rk.key] = static_cast<int>(si);
    std::vector<std::vector<SContrib>> bySlab(slabs.size());
    for (const SContrib& c : recipe) {
        const auto it = keySlab.find({c.key[0], c.key[1]});
        // The layout is enumerated from the same (pruned) recipe, so every remaining contribution's
        // key has a region. A miss would mean forming a value with nowhere to put it.
        if (it == keySlab.end()) {
            char msg[128];
            std::snprintf(msg, sizeof msg,
                          "comp_S_region_reduce: contribution key {%d,%d} outside the region layout",
                          c.key[0], c.key[1]);
            throw std::runtime_error(msg);
        }
        bySlab[it->second].push_back(c);
    }
    recipe.clear();
    recipe.shrink_to_fit();  // the buckets own the contributions now
    if (prof_level() >= 3 && qops_mpi().rank == 0) {
        long mx = 0;
        for (const RSlab& sb : slabs) mx = std::max(mx, sb.len);
        std::fprintf(stderr, "    [compS] region %.2f GB in %zu slab(s), largest %.2f GB\n",
                     total * 8 / 1e9, slabs.size(), mx * 8 / 1e9);
    }

    std::map<std::array<int, 2>, DotOp> Sout;
    for (int i : externals)
        for (int s = 0; s < 2; ++s) { DotOp O; O.secs = secs; O.M = M; Sout[{i, s}] = std::move(O); }
    // One host buffer for the largest slab, reused (only owned ranges are ever touched, so it stays
    // deliberately UNINITIALIZED).
    long max_len = 1;
    for (const RSlab& sb : slabs) max_len = std::max(max_len, sb.len);
    std::unique_ptr<double[]> host(new double[static_cast<std::size_t>(max_len)]);

    for (std::size_t si = 0; si < slabs.size(); ++si) {
        const RSlab& sb = slabs[si];
        // Slab-local layout: the same {i,s,0,0,did,ob,ok} keys, offsets rebased to the slab.
        std::map<std::array<int, 7>, long> off_slab;
        for (const RKey& rk : sb.keys) {
            const std::vector<Slot>& sls = layout.at(*rk.key);
            const long kbeg = sls.front().off;
            for (const Slot& sl : sls)
                off_slab[{(*rk.key)[0], (*rk.key)[1], 0, 0, sl.did, sl.ob, sl.ok}] =
                    rk.slab_off + (sl.off - kbeg);
        }
        // Form owner-partial into the slab → cross-rank complete → download this rank's owned keys.
        double* base = nullptr;
        { CProfScope _f("compSg/form");  // cached zeroed region + the GPU forming reduction
          base = gpu_region_scratch(static_cast<std::size_t>(std::max(sb.len, 1L)));
          reduce_facs_gpu(bySlab[si], dots, secs, M, /*pad_facs=*/false, /*keep_dev=*/base, &off_slab,
                          /*keep_only=*/true, ctx); }
        { CProfScope _rd("compSg/reduce");
          gpu_allreduce_region(base, static_cast<std::size_t>(sb.len)); }
        CProfScope _u("compSg/unpack");  // owned-range D2H + host DotOp rebuild (to slab end)
        // OWNED-ONLY download + unpack: only qops_s_term_owner(i,s)'s rank ever reads S(i,s) VALUES
        // (the µ S-coupling terms are keyed by the same function in build_comp; the plan's term
        // slice, the host-matvec fallback slice and the term-sliced diagonal all follow it). Foreign
        // (i,s) stay pre-created EMPTY DotOps — their emit produces no Quads on this rank. Each
        // key's sub-region is contiguous, so the download is one D2H per owned key.
        // OWNED-ONLY download + unpack: only qops_s_term_owner(i,s)'s rank ever reads S(i,s) VALUES
        // (the µ S-coupling terms are keyed by the same function in build_comp; the plan's term
        // slice, the host-matvec fallback slice and the term-sliced diagonal all follow it). Foreign
        // (i,s) stay pre-created EMPTY DotOps — their emit produces no Quads on this rank.
        std::vector<std::pair<const std::array<int, 2>*, long>> items;
        for (const RKey& rk : sb.keys) {
            if (qops_mpi().size > 1 &&
                qops_s_term_owner((*rk.key)[0], (*rk.key)[1]) != qops_mpi().rank)
                continue;  // foreign (i,s): no download, no values
            const std::vector<Slot>& sl = layout.at(*rk.key);
            const long len = sl.back().off + static_cast<long>(sl.back().rows) * sl.back().cols -
                             sl.front().off;
            gpu_region_download(host.get() + rk.slab_off, base + rk.slab_off,
                                static_cast<std::size_t>(len));
            items.push_back({rk.key, rk.slab_off});
        }
        // Parallel rebuild over the owned (i,s) keys: every Sout entry is pre-created above, each
        // iteration writes only its OWN DotOp (no map mutation, and a key lives in ONE slab), and
        // the per-key slot order is sequential → bit-identical output regardless of the schedule.
        long nz_slots = 0, all_slots = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : nz_slots, all_slots)
        for (long li = 0; li < static_cast<long>(items.size()); ++li) {
            DotOp& O = Sout.at(*items[li].first);  // key ⊂ externals×2 by construction of the recipe
            const long kbeg = layout.at(*items[li].first).front().off;
            const long sbase = items[li].second;
            std::map<int, Fac> facByDid;
            for (const Slot& sl : layout.at(*items[li].first)) {
                const long o = sbase + (sl.off - kbeg);
                const long n = static_cast<long>(sl.rows) * sl.cols;
                bool nz = false;
                for (long e = 0; e < n && !nz; ++e) nz = host[o + e] != 0.0;
                ++all_slots;
                if (!nz) continue;
                ++nz_slots;
                Fac& f = facByDid[sl.did];
                if (f.block.nblocks() == 0) { f.dot = dots[sl.did]; f.coeff = 1.0; }
                DenseMatrix m(sl.rows, sl.cols, 0.0);
                std::copy(host.get() + o, host.get() + o + n, m.data().begin());
                f.block.bra.push_back(sl.ob);
                f.block.ket.push_back(sl.ok);
                f.block.blk.push_back(std::move(m));
            }
            for (auto& fd : facByDid) O.facs.push_back(std::move(fd.second));
        }
        // The layout enumerates every Δq-ALLOWED sector pair, which is a SUPERSET of the pairs any
        // rank actually writes: the ratio below sizes what a structure-derived enumeration would
        // save on the region — and therefore on the completion collective, the largest single cost
        // of the sweep.
        if (prof_level() >= 3 && qops_mpi().rank == 0 && all_slots)
            std::fprintf(stderr, "    [compS] owned slots %ld of %ld nonzero (%.0f%%)\n", nz_slots,
                         all_slots, 100.0 * static_cast<double>(nz_slots) / static_cast<double>(all_slots));
    }
    // Release the S/H region back to the pool: the scratch is a grow-only cache, and this region
    // scales with M² of the freshly grown block (~33 GB at M=6000) — retained, it starves the
    // NEXT bond's P/Q forming and the matvec's adaptive U/V budget (the n16 BD=6000 OOM at the
    // first CN bond: 33 GB captive + 14 GB free < the ML=6000 forming ctx).
    gpu_region_scratch_trim(std::size_t(4) << 30);
    return Sout;
}

std::map<std::array<int, 2>, DotOp> build_comp_S_facs_env_gpu_reduced(
    const RenormBlock& X, int p, const Integrals& ints, const std::vector<int>& externals,
    const GpuBondCtx* ctx) {
    std::unique_ptr<CProfScope> _b(new CProfScope("compSg/bsblock"));  // see the sys twin
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    _b.reset();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    { CProfScope _r("compSg/recipe"); comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots); }
    return comp_S_region_reduce(X, recipe, dots, bx.secs, bx.M, externals, ctx);
}
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_sys_gpu_reduced(
    const RenormBlock& X, int p, const Integrals& ints, const std::vector<int>& externals,
    const GpuBondCtx* ctx) {
    // bs_block VIEWS the stored operators as block-sparse: at large bond dimension this walk over
    // the whole store is real host work, and it used to sit outside every profiled scope.
    std::unique_ptr<CProfScope> _b(new CProfScope("compSg/bsblock"));
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    _b.reset();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    { CProfScope _r("compSg/recipe"); comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots); }
    return comp_S_region_reduce(X, recipe, dots, bx.secs, bx.M, externals, ctx);
}

namespace {
// Extract the single H DotOp (key {0,0,0,0}) from a reduce_facs_gpu result (empty if absent).
DotOp take_H(std::map<std::array<int, 4>, DotOp>& raw, const std::vector<SecRange>& secs, int M) {
    auto it = raw.find({0, 0, 0, 0});
    if (it != raw.end()) return std::move(it->second);
    DotOp O;
    O.secs = secs;
    O.M = M;
    return O;
}
}  // namespace

namespace {
// The folded block Hamiltonian H forming recipe (ENV dot order, keep_h_fold=true): the centre-site h, the
// renormalized H^Rb, and the c2<->Rb internal coupling (cre·comp_S, S_p·cre, A·comp_P, B·comp_Q + their
// h.c. transposes). Env order: parity is in the dot → pure reduction (transpose flag only). The 4×4 dots
// (block_hamiltonian / comp_S/P/Q on the centre site) carry the integrals. Mirrors the H of
// build_env_dotblocks(keep_h_fold=true) term-for-term. `bx` must outlive the recipe (it holds the srcs).
void comp_H_recipe_env(const RenormBlock& X, int p, const Integrals& ints, const BSBlock& bx,
                       const SiteOperators& so, std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots) {
    const DenseMatrix oP = so.parity.to_dense();
    const DenseMatrix oI = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const ExplicitBlock dp = build_explicit_block({p});
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](const BlockSparseOp& src, const DenseMatrix& D, double w, bool tr) {
        recipe.push_back({{0, 0, 0, 0}, dotid(D), &src, w, tr, false, false, /*family H*/4});
    };
    rec(bx.IX, block_hamiltonian(dp, ints), 1.0, false);  // h_c2 (centre-site Hamiltonian)
    rec(bx.H(), oI, 1.0, false);                            // H^Rb (renormalized matrix)
    for (int gi : Sorb)
        for (int s = 0; s < 2; ++s) {
            const DenseMatrix dotS = matmul(oP, comp_S(dp, ints, gi, s));
            rec(bx.cre(loc(X, gi), s), dotS, 1.0, false);
            rec(bx.cre(loc(X, gi), s), transpose(dotS), 1.0, true);
        }
    for (int s = 0; s < 2; ++s) {
        const DenseMatrix dotU = matmul(dp.cre[0][s], oP);
        rec(X.S.m.at({p, s}), dotU, 1.0, false);
        rec(X.S.m.at({p, s}), transpose(dotU), 1.0, true);
    }
    for (int gi : Sorb)
        for (int gj : Sorb)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    // Base-only store (KY09 §III.A): the (gi,gj)↔(gj,gi) full-pair loop still runs — only
                    // the reads redirect (A partner = sign, B partner = transpose; the B h.c. is
                    // covered by the swapped-pair iteration, as before).
                    const Fetched2 fa = fetch_A(X, {gi, gj, s, t});
                    if (fa.op) {
                        const DenseMatrix Pd = comp_P(dp, ints, gi, gj, s, t);
                        rec(*fa.op, Pd, fa.sign, false);
                        rec(*fa.op, transpose(Pd), fa.sign, true);
                    }
                    const Fetched2 fb = fetch_B(X, {gi, gj, s, t});
                    if (fb.op) rec(*fb.op, comp_Q(dp, ints, gi, gj, s, t), 1.0, fb.tr);
                }
}

// SYS dot order counterpart: the internal coupling folds the JW block parity (bs_diag_mul_right(·,PX) on
// the cre/S_p sources) → per-block ±1 in the weight (parKet), with the same transpose-h.c. terms.
void comp_H_recipe_sys(const RenormBlock& X, int p, const Integrals& ints, const BSBlock& bx,
                       const SiteOperators& so, std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots) {
    const DenseMatrix Idot = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const ExplicitBlock dp = build_explicit_block({p});
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](const BlockSparseOp& src, const DenseMatrix& D, double w, bool tr, bool parKet) {
        recipe.push_back({{0, 0, 0, 0}, dotid(D), &src, w, tr, false, parKet, /*family H*/4});
    };
    rec(bx.H(), Idot, 1.0, false, false);                            // H^Lb (renormalized matrix)
    rec(bx.IX, block_hamiltonian(dp, ints), 1.0, false, false);    // h_c1 (centre-site Hamiltonian)
    for (int gi : Sorb)
        for (int s = 0; s < 2; ++s) {
            const DenseMatrix Sd = comp_S(dp, ints, gi, s);  // Dcre = bs_diag_mul_right(cre, PX) → parKet
            rec(bx.cre(loc(X, gi), s), Sd, 1.0, false, true);
            rec(bx.cre(loc(X, gi), s), transpose(Sd), 1.0, true, true);  // transpose(Dcre)
        }
    for (int s = 0; s < 2; ++s) {
        const DenseMatrix dc = dp.cre[0][s];  // Dsp = bs_diag_mul_right(S_p, PX) → parKet
        rec(X.S.m.at({p, s}), dc, -1.0, false, true);
        rec(X.S.m.at({p, s}), transpose(dc), -1.0, true, true);
    }
    for (int gi : Sorb)
        for (int gj : Sorb)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    // Base-only store (KY09 §III.A): see comp_H_recipe_env — reads redirect, sum unchanged.
                    const Fetched2 fa = fetch_A(X, {gi, gj, s, t});
                    if (fa.op) {
                        const DenseMatrix Pd = comp_P(dp, ints, gi, gj, s, t);
                        rec(*fa.op, Pd, fa.sign, false, false);
                        rec(*fa.op, transpose(Pd), fa.sign, true, false);
                    }
                    const Fetched2 fb = fetch_B(X, {gi, gj, s, t});
                    if (fb.op) rec(*fb.op, comp_Q(dp, ints, gi, gj, s, t), 1.0, fb.tr, false);
                }
}
}  // namespace

// Build the folded H factor list on the GPU (reduce-only; for the gate + non-fused path). See
// comp_H_recipe_{env,sys}. Bit-faithful to the CPU keep_h_fold=true H up to GPU-reduction roundoff.
DotOp build_comp_H_facs_env_gpu(const RenormBlock& X, int p, const Integrals& ints) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_H_recipe_env(X, p, ints, bx, so, recipe, dots);
    std::map<std::array<int, 4>, DotOp> raw = reduce_facs_gpu(recipe, dots, bx.secs, bx.M);
    return take_H(raw, bx.secs, bx.M);
}
DotOp build_comp_H_facs_sys_gpu(const RenormBlock& X, int p, const Integrals& ints) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_H_recipe_sys(X, p, ints, bx, so, recipe, dots);
    std::map<std::array<int, 4>, DotOp> raw = reduce_facs_gpu(recipe, dots, bx.secs, bx.M);
    return take_H(raw, bx.secs, bx.M);
}

// FUSED form+project of the folded H (Eqs. 15-18, one device-resident pass — no host round-trip):
// form H's facs from the stored qops AND project Cᵀ·H·C in a single executor call. Same result as
// trunc_dot_facs(build_comp_H_facs_*_gpu(...).facs, C) but the formed H never leaves the GPU.
BlockSparseOp form_project_H_env_gpu(const RenormBlock& X, int p, const Integrals& ints,
                                     const BlockC& C) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_H_recipe_env(X, p, ints, bx, so, recipe, dots);
    std::map<std::array<int, 5>, BlockSparseOp> r = form_and_project_facs_gpu(recipe, dots, bx.secs, C);
    auto it = r.find({4, 0, 0, 0, 0});
    return it != r.end() ? std::move(it->second) : BlockSparseOp();
}
BlockSparseOp form_project_H_sys_gpu(const RenormBlock& X, int p, const Integrals& ints,
                                     const BlockC& C) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_H_recipe_sys(X, p, ints, bx, so, recipe, dots);
    std::map<std::array<int, 5>, BlockSparseOp> r = form_and_project_facs_gpu(recipe, dots, bx.secs, C);
    auto it = r.find({4, 0, 0, 0, 0});
    return it != r.end() ? std::move(it->second) : BlockSparseOp();
}

namespace {
// The NORMAL families (cre, A=a†a†, B=a†a) forming recipe — appended DIRECTLY from the stored qops of X
// (no host bs_axpy / build_*_dotblocks materialization; complementary-operator references the stored operators). Each is
// SINGLE-contribution (one source × dot per key): the dot-extension of X's operators by the new site p.
// family tags cre=0, A=1, B=2. Mirrors the cre/A/B loops of build_{env,sys}_dotblocks term-for-term.
// ENV dot order (p first): parity lives in the dot → no parity flags.
void comp_normal_recipe_env(const RenormBlock& X, int p, const BSBlock& bx, const SiteOperators& so,
                            std::vector<SContrib>& recipe, std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const DenseMatrix oI = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    std::vector<int> orbs = Sorb;
    orbs.insert(orbs.begin(), p);  // env: {p} ∪ X.orbs
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](int fam, std::array<int, 4> key, const BlockSparseOp& src, const DenseMatrix& D) {
        recipe.push_back({key, dotid(D), &src, 1.0, false, false, false, fam});  // coeff 1, no parity (env)
    };
    // --- normal a† (cre): a†_p = I_X ⊗ a†_p ; a†_i = o_P ⊗ a†_i^X ---
    for (int s = 0; s < 2; ++s) rec(0, {p, s, 0, 0}, bx.IX, oc[s]);
    for (int i : Sorb)
        for (int s = 0; s < 2; ++s) rec(0, {i, s, 0, 0}, bx.cre(loc(X, i), s), oP);
    // --- normal A=a†a†, B=a†a (i,j ∈ {p}∪X), base-only (KY09 §III.A): only the canonical half is
    // formed/projected/stored (source X.A/X.B at the SAME key is canonical too); consumers
    // regenerate partners via fetch_A/fetch_B. ---
    for (int gi : orbs)
        for (int gj : orbs)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const bool wantA = gi * 2 + s < gj * 2 + t, wantB = gi * 2 + s <= gj * 2 + t;
                    if (!wantB) continue;  // wantA ⊂ wantB
                    const bool ip = (gi == p), jp = (gj == p);
                    if (!ip && !jp) {
                        if (wantA) rec(1, {gi, gj, s, t}, X.A.m.at({gi, gj, s, t}), oI);
                        rec(2, {gi, gj, s, t}, X.B.m.at({gi, gj, s, t}), oI);
                    } else if (ip && !jp) {
                        if (wantA) rec(1, {gi, gj, s, t}, bx.cre(loc(X, gj), t), matmul(oc[s], oP));
                        rec(2, {gi, gj, s, t}, bx.des(loc(X, gj), t), matmul(oc[s], oP));
                    } else if (!ip && jp) {
                        if (wantA) rec(1, {gi, gj, s, t}, bx.cre(loc(X, gi), s), matmul(oP, oc[t]));
                        rec(2, {gi, gj, s, t}, bx.cre(loc(X, gi), s), matmul(oP, oa[t]));
                    } else {
                        if (wantA) rec(1, {gi, gj, s, t}, bx.IX, matmul(oc[s], oc[t]));
                        rec(2, {gi, gj, s, t}, bx.IX, matmul(oc[s], oa[t]));
                    }
                }
}

// SYS dot order (p last): the dot folds the JW block parity via bs_diag_mul_left/right(bx.PX,·) → a
// per-sector-block scalar ±1 in the weight (parBra/parKet). Mirrors build_sys_dotblocks' cre/A/B loops.
void comp_normal_recipe_sys(const RenormBlock& X, int p, const BSBlock& bx, const SiteOperators& so,
                            std::vector<SContrib>& recipe, std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Idot = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    std::vector<int> orbs = Sorb;
    orbs.push_back(p);  // sys: X.orbs ∪ {p}
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](int fam, std::array<int, 4> key, const BlockSparseOp& src, const DenseMatrix& D,
                   bool parBra, bool parKet) {
        recipe.push_back({key, dotid(D), &src, 1.0, false, parBra, parKet, fam});
    };
    // --- normal a† (cre): a†_i^X ⊗ I ; P^X ⊗ a†_p ---
    for (int i : Sorb)
        for (int s = 0; s < 2; ++s) rec(0, {i, s, 0, 0}, bx.cre(loc(X, i), s), Idot, false, false);
    for (int s = 0; s < 2; ++s) rec(0, {p, s, 0, 0}, bx.PX, oc[s], false, false);
    // --- normal A,B, base-only (KY09 §III.A, see the env emitter); bs_diag_mul_right(·,PX)→parKet,
    // bs_diag_mul_left(PX,·)→parBra ---
    for (int gi : orbs)
        for (int gj : orbs)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const bool wantA = gi * 2 + s < gj * 2 + t, wantB = gi * 2 + s <= gj * 2 + t;
                    if (!wantB) continue;  // wantA ⊂ wantB
                    const bool ip = (gi == p), jp = (gj == p);
                    if (!ip && !jp) {
                        if (wantA) rec(1, {gi, gj, s, t}, X.A.m.at({gi, gj, s, t}), Idot, false, false);
                        rec(2, {gi, gj, s, t}, X.B.m.at({gi, gj, s, t}), Idot, false, false);
                    } else if (!ip && jp) {  // gj=p : diag_mul_right(cre, PX) → parKet
                        if (wantA) rec(1, {gi, gj, s, t}, bx.cre(loc(X, gi), s), oc[t], false, true);
                        rec(2, {gi, gj, s, t}, bx.cre(loc(X, gi), s), oa[t], false, true);
                    } else if (ip && !jp) {  // gi=p : diag_mul_left(PX, cre/des) → parBra
                        if (wantA) rec(1, {gi, gj, s, t}, bx.cre(loc(X, gj), t), oc[s], true, false);
                        rec(2, {gi, gj, s, t}, bx.des(loc(X, gj), t), oc[s], true, false);
                    } else {  // both p
                        if (wantA) rec(1, {gi, gj, s, t}, bx.IX, matmul(oc[s], oc[t]), false, false);
                        rec(2, {gi, gj, s, t}, bx.IX, matmul(oc[s], oa[t]), false, false);
                    }
                }
}
}  // namespace

namespace {
// Mode-A (stored P/Q) grow recipes: the complementary P/Q renormalize RECURSIVELY — own
// P/Q^X_ij ⊗ I plus site-cross terms over the REPLICATED cre/des only (pair-local, so the
// owned-share store split needs no communication; the form-from-A/B shortcut would need the
// FULL A/B). Mirrors the P/Q dot-extension loops of build_{env,sys}_dotblocks term-for-term
// (env order: parity in the dot; sys order: parBra/parKet — all sys cross terms are tr=false,
// so the adds flags map 1:1). Families: P=5, Q=6.
void comp_PQ_recipe_env(const RenormBlock& X, int p, const Integrals& ints,
                        const std::vector<int>& externals, const BSBlock& bx,
                        const SiteOperators& so, std::vector<SContrib>& recipe,
                        std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const DenseMatrix oI = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](int fam, std::array<int, 4> key, const BlockSparseOp& src, const DenseMatrix& D,
                   double w) { recipe.push_back({key, dotid(D), &src, w, false, false, false, fam}); };
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const std::array<int, 4> k{i, j, s, t};
                    if (i * 2 + s < j * 2 + t) {  // canonical P
                        rec(5, k, X.P.m.at(k), oI, 1.0);
                        for (int l : Sorb) {  // k=p
                            const double v = ints.v(i, p, j, l, s, t);
                            if (v != 0.0) rec(5, k, bx.des(loc(X, l), t), matmul(oP, oa[s]), 0.5 * v);
                        }
                        for (int kk : Sorb) {  // l=p
                            const double v = ints.v(i, kk, j, p, s, t);
                            if (v != 0.0) rec(5, k, bx.des(loc(X, kk), s), matmul(oa[t], oP), 0.5 * v);
                        }
                        const double v = ints.v(i, p, j, p, s, t);
                        if (v != 0.0) rec(5, k, bx.IX, matmul(oa[t], oa[s]), 0.5 * v);
                    }
                    if (i * 2 + s <= j * 2 + t) {  // canonical Q
                        rec(6, k, X.Q.m.at(k), oI, 1.0);
                        if (s == t)
                            for (int lam = 0; lam < 2; ++lam) {
                                for (int l : Sorb) {  // k=p
                                    const double v = ints.v(i, j, p, l, s, lam);
                                    if (v != 0.0)
                                        rec(6, k, bx.des(loc(X, l), lam), matmul(oc[lam], oP), v);
                                }
                                for (int kk : Sorb) {  // l=p
                                    const double v = ints.v(i, j, kk, p, s, lam);
                                    if (v != 0.0)
                                        rec(6, k, bx.cre(loc(X, kk), lam), matmul(oP, oa[lam]), v);
                                }
                                const double vpp = ints.v(i, j, p, p, s, lam);
                                if (vpp != 0.0) rec(6, k, bx.IX, matmul(oc[lam], oa[lam]), vpp);
                            }
                        for (int l : Sorb) {  // exchange k=p
                            const double v = ints.v(i, l, p, j, s, t);
                            if (v != 0.0) rec(6, k, bx.des(loc(X, l), s), matmul(oc[t], oP), -v);
                        }
                        for (int kk : Sorb) {  // exchange l=p
                            const double v = ints.v(i, p, kk, j, s, t);
                            if (v != 0.0) rec(6, k, bx.cre(loc(X, kk), t), matmul(oP, oa[s]), -v);
                        }
                        const double v2 = ints.v(i, p, p, j, s, t);
                        if (v2 != 0.0) rec(6, k, bx.IX, matmul(oc[t], oa[s]), -v2);
                    }
                }
}

void comp_PQ_recipe_sys(const RenormBlock& X, int p, const Integrals& ints,
                        const std::vector<int>& externals, const BSBlock& bx,
                        const SiteOperators& so, std::vector<SContrib>& recipe,
                        std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Idot = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](int fam, std::array<int, 4> key, const BlockSparseOp& src, const DenseMatrix& D,
                   double w, bool parBra, bool parKet) {
        recipe.push_back({key, dotid(D), &src, w, false, parBra, parKet, fam});
    };
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const std::array<int, 4> k{i, j, s, t};
                    if (i * 2 + s < j * 2 + t) {  // canonical P
                        rec(5, k, X.P.m.at(k), Idot, 1.0, false, false);
                        for (int gk : Sorb) {  // l=p
                            const double v = ints.v(i, gk, j, p, s, t);
                            if (v != 0.0) rec(5, k, bx.des(loc(X, gk), s), oa[t], 0.5 * v, true, false);
                        }
                        for (int gl : Sorb) {  // k=p
                            const double v = ints.v(i, p, j, gl, s, t);
                            if (v != 0.0) rec(5, k, bx.des(loc(X, gl), t), oa[s], 0.5 * v, false, true);
                        }
                        const double v = ints.v(i, p, j, p, s, t);
                        if (v != 0.0) rec(5, k, bx.IX, matmul(oa[t], oa[s]), 0.5 * v, false, false);
                    }
                    if (i * 2 + s <= j * 2 + t) {  // canonical Q
                        rec(6, k, X.Q.m.at(k), Idot, 1.0, false, false);
                        if (s == t)
                            for (int lam = 0; lam < 2; ++lam) {
                                for (int gl : Sorb) {  // k=p
                                    const double v = ints.v(i, j, p, gl, s, lam);
                                    if (v != 0.0)
                                        rec(6, k, bx.des(loc(X, gl), lam), oc[lam], v, true, false);
                                }
                                for (int gk : Sorb) {  // l=p
                                    const double v = ints.v(i, j, gk, p, s, lam);
                                    if (v != 0.0)
                                        rec(6, k, bx.cre(loc(X, gk), lam), oa[lam], v, false, true);
                                }
                                const double vpp = ints.v(i, j, p, p, s, lam);
                                if (vpp != 0.0) rec(6, k, bx.IX, matmul(oc[lam], oa[lam]), vpp, false, false);
                            }
                        for (int gl : Sorb) {  // exchange k=p
                            const double v = ints.v(i, gl, p, j, s, t);
                            if (v != 0.0) rec(6, k, bx.des(loc(X, gl), s), oc[t], -v, true, false);
                        }
                        for (int gk : Sorb) {  // exchange l=p
                            const double v = ints.v(i, p, gk, j, s, t);
                            if (v != 0.0) rec(6, k, bx.cre(loc(X, gk), t), oa[s], -v, false, true);
                        }
                        const double v2 = ints.v(i, p, p, j, s, t);
                        if (v2 != 0.0) rec(6, k, bx.IX, matmul(oc[t], oa[s]), -v2, false, false);
                    }
                }
}

}  // namespace

// filter_sh_recipe (declared in dotblocks_internal.hpp — SHARED by the grow AND the matvec-S GPU
// forming): drop the S/H (family 3/4) contributions this rank does not own — an A/B (2-index)-sourced
// contribution belongs to its pair's OWNER rank, one from a replicated source (cre/des/S/H/IX/PX/site
// pieces) to rank 0 — so every contribution is counted exactly once across ranks. The projected/formed
// S/H come out PARTIAL and are completed by a rank merge / device reduce (grow: allreduce_grow_sh —
// the paper's "communication of Ŝp and Ĥ"; matvec-S: build_comp's S merge). The A/B outputs (family
// 1/2) are output-filtered in form_and_project_facs_gpu; cre stays replicated-compute. No-op at
// 1 rank. Sources are matched by ADDRESS against X's stored A/B (fetch_A/fetch_B return those).
void filter_sh_recipe(std::vector<SContrib>& recipe, const RenormBlock& X, bool zero_weight) {
    const MpiCtx& mpi = qops_mpi();
    if (mpi.size <= 1) return;
    std::unordered_map<const BlockSparseOp*, int> owner;
    for (const auto& kv : X.A.m)
        owner.emplace(&kv.second,
                      qops_pair_owner(kv.first[0] * 2 + kv.first[2], kv.first[1] * 2 + kv.first[3]));
    for (const auto& kv : X.B.m)
        owner.emplace(&kv.second,
                      qops_pair_owner(kv.first[0] * 2 + kv.first[2], kv.first[1] * 2 + kv.first[3]));
    // Single-orbital and S sources carry the store-distribution key (orbital, spin): assigning
    // their contributions to that owner means every rank reads only stores it owns — the
    // precondition for dropping the foreign replicas. (Truly replicated sources — H, IX, PX, the
    // site dots — miss this map and fall to rank 0 below; they are cheap and stay replicated.)
    for (std::size_t a = 0; a < X.e.orbs.size(); ++a)
        for (int s = 0; s < 2; ++s) {
            const int ow = qops_s_term_owner(X.e.orbs[a], s);
            if (a < X.cre.size()) owner.emplace(&X.cre[a][s], ow);
            if (a < X.des.size()) owner.emplace(&X.des[a][s], ow);
        }
    for (const auto& kv : X.S.m)
        owner.emplace(&kv.second, qops_s_term_owner(kv.first[0], kv.first[1]));
    std::vector<SContrib> kept;
    kept.reserve(recipe.size());
    for (SContrib c : recipe) {
        if (c.family == 3 || c.family == 4) {
            const auto it = owner.find(c.src);
            const int ow = it != owner.end() ? it->second : 0;  // replicated source → rank 0
            if (ow != mpi.rank) {
                if (!zero_weight) continue;  // DROP (grow: the projection uniformizes the structure)
                c.w = 0.0;  // KEEP as zero (matvec: unprojected S needs rank-uniform structure → flat merge)
            }
        }
        kept.push_back(c);
    }
    recipe.swap(kept);
}

// FULL UNIFIED fused form+project (Eqs. 15-18): ALL families (normal cre/A/B + complementary S + the
// folded H) formed DIRECTLY from X's stored qops (no host build_*_dotblocks / bs_axpy materialization —
// complementary-operator references the stored operators) and projected in ONE chunked device-resident pass that shares
// the op pool. Returns the projected ops keyed {family, k0..3}: cre=0, A=1, B=2, S=3, H=4 — the caller
// demuxes into Y. == the per-family calls / the host grow, but with the host fac construction gone.
std::map<std::array<int, 5>, BlockSparseOp> form_project_all_sys_gpu(
    const RenormBlock& X, int p, const Integrals& ints, const std::vector<int>& externals,
    const BlockC& C, GpuBondCtx* ab_ctx, std::map<std::array<int, 7>, std::size_t>* ab_layout,
    const GpuBondCtx* src_ctx, bool ab_offload) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;  // shared across families (each comp_*_recipe dedups dots into it)
    { CProfScope _r("grow/recipe");
      comp_normal_recipe_sys(X, p, bx, so, recipe, dots);             // cre/A/B (families 0/1/2)
      comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots);  // S (family 3)
      comp_H_recipe_sys(X, p, ints, bx, so, recipe, dots);             // H (family 4)
      if (qops_cfg().pq_stored)  // mode A: recursive P/Q renormalization (families 5/6)
          comp_PQ_recipe_sys(X, p, ints, externals, bx, so, recipe, dots);
      filter_sh_recipe(recipe, X); }  // multi-rank: partial S/H (owned contributions only)
    gpu_bs_release_matvec_buffers();  // matvec done for this bond → free its pool so the grow reuses the VRAM
    return form_and_project_facs_gpu(recipe, dots, bx.secs, C, ab_ctx, ab_layout, src_ctx,
                                      ab_offload);
}
std::map<std::array<int, 5>, BlockSparseOp> form_project_all_env_gpu(
    const RenormBlock& X, int p, const Integrals& ints, const std::vector<int>& externals,
    const BlockC& C, GpuBondCtx* ab_ctx, std::map<std::array<int, 7>, std::size_t>* ab_layout,
    const GpuBondCtx* src_ctx, bool ab_offload) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    { CProfScope _r("grow/recipe");
      comp_normal_recipe_env(X, p, bx, so, recipe, dots);             // cre/A/B (families 0/1/2)
      comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots);  // S (family 3)
      comp_H_recipe_env(X, p, ints, bx, so, recipe, dots);             // H (family 4)
      if (qops_cfg().pq_stored)  // mode A: recursive P/Q renormalization (families 5/6)
          comp_PQ_recipe_env(X, p, ints, externals, bx, so, recipe, dots);
      filter_sh_recipe(recipe, X); }  // multi-rank: partial S/H (owned contributions only)
    gpu_bs_release_matvec_buffers();  // matvec done for this bond → free its pool so the grow reuses the VRAM
    return form_and_project_facs_gpu(recipe, dots, bx.secs, C, ab_ctx, ab_layout, src_ctx,
                                      ab_offload);
}

}  // namespace dmrg
