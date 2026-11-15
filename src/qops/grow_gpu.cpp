// Device-resident GPU grow: the forming recipes (comp-S / folded-H / normal cre-A-B as
// SContrib reductions over the stored qops), the reduce-only builders (test gates), and the
// fused form+project executor (form_and_project_facs_gpu) behind the unified entry points
// form_project_all_sys/env_gpu that the GPU grow (qops.cpp) calls.
#include "common/symmetry.hpp"
#include "qops/coupled.hpp" // dot_pair / n_dot_states — the centre-site index space
#include "qops/dotblocks.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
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
#include "qops/config.hpp" // qops_cfg — grow_res_chunk_doubles / ab_stash_doubles
#include "qops/mpi.hpp"    // qops_pair_owner — the distributed grow's A/B output split
// (qops/config.hpp arrives via dotblocks_internal/config includes below — pq_stored gate)
#include "qops/cuda_comp.hpp" // gpu_bs_release_matvec_buffers (free the matvec pool before the grow)
#include "qops/cuda_gemm.hpp"
#include "qops/renorm_bs.hpp" // BlockC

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
        for (int k = 0; k < static_cast<int>(d.size()); ++k)
            h[hash(d[k])].push_back(k);
    }
    static std::uint64_t hash(const DenseMatrix& D) {
        std::uint64_t x = 1469598103934665603ull
                          ^ (static_cast<std::uint64_t>(D.rows()) << 32 ^ static_cast<std::uint64_t>(D.cols()));
        for (const double v : D.data()) {
            const double z = v + 0.0; // -0.0 → +0.0 (value hash, matching dot_eq's ==)
            std::uint64_t b;
            std::memcpy(&b, &z, sizeof b);
            x = (x ^ b) * 1099511628211ull;
        }
        return x;
    }
    int id(const DenseMatrix& D) {
        std::vector<int>& bucket = h[hash(D)];
        for (int k : bucket)
            if (dot_eq(dots[k], D))
                return k;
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
                                                    const std::vector<SecRange>& secs,
                                                    int M,
                                                    bool pad_facs = false,
                                                    double* keep_dev = nullptr,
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
            if (c.parBra)
                w *= parity(src.bra[x]); // sector-constant ±1 (bx.PX)
            if (c.parKet)
                w *= parity(src.ket[x]);
            const int ob = c.tr ? src.ket[x] : src.bra[x]; // transpose swaps bra/ket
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
            }
            else {
                oidx = oit->second;
            }
            // Zero-weight contributions exist only to make the output structure rank-uniform
            // (filter_sh_recipe keeps foreign-owned ones at w = 0): the slot above suffices — the
            // read would add exactly zero, would upload the source for nothing, and under a
            // distributed store the foreign values it reads no longer exist.
            if (c.w == 0.0)
                continue;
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
            gpu_resident_batched_gemm(op.data,
                                      op.size,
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
        gpu_resident_batched_gemm(op.data, op.size, /*res_size=*/{}, /*gemms=*/{}, out, out_size, reds, ctx);
    }

    std::map<std::array<int, 5>, BlockSparseOp> blocks; // (key0..3, did) → BlockSparseOp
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
    const std::vector<SContrib>& recipe,
    const std::vector<DenseMatrix>& dots,
    const std::vector<SecRange>& secs,
    const BlockC& C,
    GpuBondCtx* ab_ctx = nullptr,
    std::map<std::array<int, 7>, std::size_t>* ab_layout = nullptr,
    const GpuBondCtx* src_ctx = nullptr,
    bool ab_offload = false,
    ShDevice* shd = nullptr,
    bool distribute = true,
    const std::function<void()>& on_sources_planned = {}) {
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
        // A caller with REPLICATED stores (distribute = false) keeps every output on every rank.
        if (distribute && (c.family == 1 || c.family == 2 || c.family == 5 || c.family == 6)
            && qops_pair_owner(c.key[0] * 2 + c.key[2], c.key[1] * 2 + c.key[3]) != qops_mpi().rank)
            continue;
        bykey[{c.family, c.key[0], c.key[1], c.key[2], c.key[3]}].push_back(&c);
    }
    std::vector<std::array<int, 5>> keyList;
    for (const auto& kv : bykey)
        keyList.push_back(kv.first);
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
    if (distribute && qops_mpi().size > 1 && (qops_dist_stores_mask() & 1))
        for (int i = 0; i < nop; ++i)
            if (keyList[i][0] == 0 && qops_s_term_owner(keyList[i][1], keyList[i][2]) != qops_mpi().rank)
                structOnly[i] = 1;

    // Res-pool cap (formed facs + P1 + M) — the actual d_res device allocation. Chunks close when
    // the total res reaches RES_BUDGET, bounding the projection-intermediate pool directly (at high
    // M with heavily sector-fragmented blocks — e.g. the lossless-edge bonds where nR≈MR — the
    // combined P1+M would otherwise explode past the device memory). Chunking is math-invariant
    // (per-operator projection is self-contained) → bit-identical. DMRG_GROW_RES_CHUNK overrides
    // (raise it on a big GPU for fewer/larger chunks, lower it on a small card).
    std::size_t RES_BUDGET = 256u << 20; // 256M doubles = 2 GB d_res — safe on large and small cards alike
    if (qops_cfg().grow_res_chunk_doubles > 0)
        RES_BUDGET = static_cast<std::size_t>(qops_cfg().grow_res_chunk_doubles);

    std::map<std::array<int, 5>, BlockSparseOp> result;
    for (const auto& k : keyList)
        result[k]; // ensure every operator key is present (maybe empty)

    // ---- Device-resident S/H completion (ShDevice; see dotblocks.hpp) --------------------------
    // Rank-uniform key set (externals × spin, then H) and region layout over the OUTPUT basis:
    // S(i,s) holds every Δq-allowed sector pair (Δq = one annihilated electron of spin s), H the
    // diagonal ones. Keys pack into slabs of whole keys (H alone — it accumulates until the last
    // chunk); a slab's completion starts on the collective stream as soon as this rank's plans
    // have passed its keys (the plan list is key-sorted, so completion is monotone and every
    // rank issues the collectives in the same slab order), and it drains — owned keys down, the
    // rest as stubs — before its scratch slot is needed again. No chunk may span more than two
    // slabs (the ping-pong pair); the chunk cut below enforces that.
    const bool sh_dev = shd && qops_mpi().size > 1 && qops_cfg().sh_device != 0;
    struct ShKey {
        std::array<int, 5> key;                  // the family-3/4 output key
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
            for (int ob = 0; ob < nos; ++ob)
                for (int ok = 0; ok < nos; ++ok) {
                    bool allowed;
                    if (key[0] == 3) {
                        const SZ dq(-1, key[2] == 0 ? -1 : +1);
                        allowed = os[ob].q == os[ok].q + dq;
                    }
                    else {
                        allowed = ob == ok;
                    }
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
            for (int sp = 0; sp < 2; ++sp)
                add_key({3, i, sp, 0, 0});
        add_key({4, 0, 0, 0, 0});
        // Slab budget: the configured comp-S slab, capped so the ping-pong pair stays within half
        // the clean-free baseline (the same rule the forming slabs use).
        long budget = static_cast<long>(qops_comps_slab_doubles());
        if (const std::size_t cf = gpu_bs_clean_free_bytes())
            budget = std::min(budget, static_cast<long>(cf / sizeof(double) / 4));
        long off = 0;
        for (std::size_t q = 0; q < shk.size(); ++q) {
            const bool isH = shk[q].key[0] == 4;
            if (shs.empty() || isH || shk[shs.back().k0].key[0] == 4 || shs.back().len + shk[q].len > budget) {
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
        if (prof_level() >= 3 && qops_mpi().rank == 0)
            std::fprintf(stderr,
                         "    [growSH] device completion: %zu keys · %.0f MB in %zu slab(s)\n",
                         shk.size(),
                         off * 8 / 1048576.0,
                         shs.size());
    }
    // Owned-key staging for the whole completion: every owned S key and the H key at a fixed
    // pinned offset, so a slab's download is queued to the download lane the moment its
    // completion ends and the host rebuild runs once, after the last slab. Between one completion's
    // end and the next slab's issue nothing rank-dependent remains on the critical path.
    std::vector<long> sh_stage_off(shk.size(), -1);
    long sh_stage_total = 0;
    for (std::size_t q = 0; q < shk.size(); ++q) {
        const ShKey& k = shk[q];
        const bool owned = k.key[0] == 4 || qops_s_term_owner(k.key[1], k.key[2]) == qops_mpi().rank;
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
            const bool owned = k.key[0] == 4 || qops_s_term_owner(k.key[1], k.key[2]) == qops_mpi().rank;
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
                for (const auto& b : k.blocks) {
                    bs.bra.push_back(b[0]);
                    bs.ket.push_back(b[1]);
                    bs.vrows.push_back(b[2]);
                    bs.vcols.push_back(b[3]);
                    bs.blk.emplace_back(std::min(b[2], b[3]), 1, 0.0);
                }
            }
            if (k.key[0] == 4)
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

    // Per-bond device-resident operator context (paper Fig. 1c): upload the bond's stored-qop SOURCE blocks
    // (referenced by every fac's pre_reds) and the 4 C.slice blocks ONCE, resident, so each chunk's executor
    // REFERENCES them instead of re-uploading + host-copying them per chunk. Kills the per-chunk transfer
    // and the per-chunk host-staging copy. The matvec
    // pool is already freed before the grow, so the resident set ≈ operator size; reference-only ⇒
    // bit-identical to ctx=nullptr.
    GpuBondCtx ctx;
    ctx.set_parent(src_ctx); // A,B sources resident in the predecessor's stash are referenced, not re-uploaded
    {
        CProfScope _ctx("grow/fap_ctx"); // resident-qops upload setup (dedup + ctx.add H2D)
        std::vector<const double*> cb;
        std::vector<int> cs;
        std::unordered_map<const double*, char> seen;
        auto add = [&](const DenseMatrix& m) {
            const double* p = m.data().data();
            if (seen.emplace(p, 0).second) {
                cb.push_back(p);
                cs.push_back(static_cast<int>(m.data().size()));
            }
        };
        // A stub source (another rank's cre/des or A/B) holds no values here: it resolves through
        // the chain (stash, regions) at execution or is never executed, never by an upload.
        for (const SContrib& c : recipe) {
            if (c.src->shell())
                continue;
            for (int x = 0; x < c.src->nblocks(); ++x)
                add(c.src->blk[x]);
        }
        for (int b = 0; b < n_dot_states(); ++b)
            for (int j = 0; j < C.slice[b].nblocks(); ++j)
                add(C.slice[b].blk[j]);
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
        int keyidx = 0; // output operator = keyList[keyidx]
        std::vector<const double*> lop_ptr;
        std::vector<int> lop_size;
        std::vector<int> res_size, res_cols; // local res pool: formed facs, then P1, then M
        std::vector<ResidentRed> pre_reds;
        std::vector<ResidentGemm> g1, g2; // g2.color = bare occurrence (chunk C1MAX added at merge)
        std::vector<ResidentRed> reds;
        std::vector<int> out_size, out_rows, out_cols;
        std::vector<std::array<int, 2>> out_bk; // per local out idx: (Mbra, Mket)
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
    std::vector<std::vector<SubPlan>> perKey(nop); // ≥1 sub-plan per operator key
    // PHASE 1 (parallel descriptor build) — the paper's CPU "expansion of the equations into
    // matrix-matrix multiplications". Scope created by the master before the parallel region → wall time.
    auto _p1 = std::make_unique<CProfScope>("grow/fap_plan1");
#pragma omp parallel for schedule(dynamic, 1)
    for (int op = 0; op < nop; ++op) {
        // (1) gather the key's formed-fac descriptors — dedup contributions by (did, ob, ok).
        struct Contrib {
            const double* src;
            int src_size;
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
        const bool su2 = sym_mode() == SymMode::SU2;
        for (const SContrib* cp : bykey.at(keyList[op])) {
            const SContrib& c = *cp;
            const BlockSparseOp& src = *c.src;
            for (int x = 0; x < src.nblocks(); ++x) {
                double w = c.w;
                // the parity flags anchor to the STORED matrix's sectors (sector-constant ±1)
                if (c.parBra)
                    w *= parity(src.bra[x]);
                if (c.parKet)
                    w *= parity(src.ket[x]);
                // `tr` is the adjoint tensor of the stored operator: its transpose, in SU(2) mode
                // scaled per block by c_adj of the adjoint's (bra, ket) labels — the stored block's
                // (ket, bra). A literal-transpose partner (hc_pair) transposes the result once more.
                if (c.tr && su2)
                    w *= c_adj(secs[src.ket[x]].q.two_sz, secs[src.bra[x]].q.two_sz, c.two_k_src);
                const bool tr = c.tr != c.hc_pair;
                const int ob = tr ? src.ket[x] : src.bra[x];
                const int ok = tr ? src.bra[x] : src.ket[x];
                // VIRTUAL dims (brows/bcols == blk dims for full blocks): a stub A/B source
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
                facs[fi].contribs.push_back({src.blk[x].data().data(), src.brows(x) * src.bcols(x), w, tr});
            }
        }
        // (2) estimate each fac's projection res (fac + P1 + M) from the C block dims (size arithmetic, no
        // allocation; over-counts since it ignores P1/M dedup, so the actual res stays ≤ the estimate).
        for (FacDesc& f : facs) {
            const DenseMatrix& dot = dots[f.did];
            std::size_t e = static_cast<std::size_t>(f.rows) * f.cols; // fac
            for (int b = 0; b < n_dot_states(); ++b) {
                bool need = false;
                for (int a = 0; a < n_dot_states(); ++a)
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
            for (int a = 0; a < n_dot_states(); ++a)
                for (int b = 0; b < n_dot_states(); ++b) {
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
        // (3) greedily batch facs (Σ est ≤ RES_BUDGET, always ≥1 fac — one fac always fits); each batch is a
        // sub-plan built by the SAME proven 3-pass (STEP A/B/STAGE 2), restricted to the batch's facs.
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
            auto add_op_ptr = [&](const double* p, int sz) {
                auto it = lopmap.find(p);
                if (it != lopmap.end())
                    return it->second;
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
            std::map<int, std::vector<std::array<int, 5>>> opfacs; // did → [(ob,ok,res,rows,fac)] (drives emission)
            for (std::size_t fi = flo; fi < fhi; ++fi) {
                const FacDesc& f = facs[fi];
                const int fres = add_res(f.rows, f.cols);
                opfacs[f.did].push_back({f.ob, f.ok, fres, f.rows, static_cast<int>(fi)});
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

            // STEP B — projection STAGE 1: P1(ob, C_b.ket[j]) += formed_res[ob,ok] · C_b.blk[j]. In SU(2)
            // mode the slot is keyed by the FAC instead of its dot: the recoupling scalar applied at the
            // reduction depends on the fac's ket sector, so two block sectors coupling into the same kept
            // sector (S ± ½ through one dot) must not sum here. The Abelian slots stay keyed by the dot
            // — an Abelian basis may carry one label in several sector runs, and those DO sum here.
            std::unordered_map<std::array<int, 4>, int, ArrayHash> p1map; // (did | fac, b, ob, Cket) → res idx
            std::unordered_map<std::array<int, 2>, std::vector<std::array<int, 4>>, ArrayHash> p1_by_fb;
            std::unordered_map<int, int> occ;
            for (const auto& fkv : opfacs) {
                const int did = fkv.first;
                const DenseMatrix& dot = dots[did];
                for (int b = 0; b < n_dot_states(); ++b) {
                    bool need = false;
                    for (int a = 0; a < n_dot_states(); ++a)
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
                            g.a_idx = fres; // FORMED fac block (res pool, local)
                            g.b_pool = 0;
                            g.b_idx = add_op(Cb.blk[j]); // C.slice block (op pool, local)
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

            // STAGE 2 + REDUCTION: M(C_a.ket[ip], Pket) += C_a^T·P1 ; R(Mbra,Mket) += w·M with w =
            // dot(a,b) times, in SU(2) mode, the recoupling scalar of the chain — a function of the
            // fac's block sectors and ranks, the dot transition and the kept sector pair, all known
            // here and nowhere earlier (which is why the SU(2) M slot is keyed by the fac as well).
            std::unordered_map<std::array<int, 5>, int, ArrayHash> mmap; // (did | fac, a, b, Mbra, Mket) → res idx
            std::unordered_map<int, int> mocc;
            std::unordered_map<std::array<int, 2>, int, ArrayHash> rmap; // (Mbra, Mket) → local out idx
            for (const auto& fkv : opfacs) {
                const int did = fkv.first;
                const DenseMatrix& dot = dots[did];
                for (int a = 0; a < n_dot_states(); ++a)
                    for (int b = 0; b < n_dot_states(); ++b) {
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
                                    w *= f.hc_pair ? block_dot_factor(f.two_k_src,
                                                                      f.two_k_dot,
                                                                      f.two_k_out,
                                                                      secs[f.ok].q,
                                                                      secs[f.ob].q,
                                                                      b,
                                                                      a,
                                                                      kept[Mket].q,
                                                                      kept[Mbra].q,
                                                                      C.sysSide)
                                                   : block_dot_factor(f.two_k_src,
                                                                      f.two_k_dot,
                                                                      f.two_k_out,
                                                                      secs[f.ob].q,
                                                                      secs[f.ok].q,
                                                                      a,
                                                                      b,
                                                                      kept[Mbra].q,
                                                                      kept[Mket].q,
                                                                      C.sysSide);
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
                                g.a_idx = add_op(Ca.blk[ip]); // C.slice block (op pool, local)
                                g.b_pool = 1;
                                g.b_idx = p1res; // P1 block (res pool, local)
                                g.c_idx = mres;
                                g.beta = o == 0 ? 0.0 : 1.0;
                                g.color = o; // bare occurrence; PHASE 2 adds the chunk C1MAX offset
                                pl.g2.push_back(g);
                            }
                        }
                    }
            }
            perKey[op].push_back(std::move(pl));
            flo = fhi;
        } // end fac-batch loop
    } // end per-key loop
    _p1.reset(); // close grow/fap_plan1 (PHASE 1 wall)
    // PHASE 1 was the last reader of the sources' host structure, and the chunks below resolve them
    // on the device by key: once `ctx` holds them (its upload is otherwise deferred to the first
    // chunk), the caller may release their host copies.
    if (on_sources_planned) {
        ctx.ensure_uploaded();
        on_sources_planned();
    }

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
        for (SubPlan& sp : perKey[op])
            plans.push_back(std::move(sp));
    }
    const int nplan = static_cast<int>(plans.size());

    // Diagnostic (profile): each sub-plan's res is now bounded by ~RES_BUDGET, so max_subplan ≈ RES_BUDGET
    // confirms the intra-operator chunking holds the d_res pool to the budget regardless of which operator
    // (the folded H) is largest. total_res is the grand total over all sub-plans / chunks.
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
    // — no round-trip. If NOT (large M, where the full A,B would be the VRAM ceiling), skip the stash: ab_off stays
    // empty ⇒ no keep, no layout ⇒ the wastack uploads its A,B slices per output-pair chunk (bounded). DMRG_AB_STASH
    // overrides the budget (0 = never stash).
    std::map<std::array<int, 3>, std::size_t> ab_off; // (keyidx,bra,ket) → offset (doubles) in ab_ctx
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
                if (cand.emplace(k, ab_total).second)
                    ab_total += plans[p].out_size[li];
            }
        }
        std::size_t STASH_BUDGET = 1u << 30; // doubles (8 GB) — the moderate-bond-dimension case
        // ACTIVE A/B host-offload: the stash GATES the spill (spill_ab is layout-gated), so the
        // 8-GB perf default would cut the RAM saving off exactly where the A/B get big (the
        // n16 BD=6000 OOM: stash → 0 from the bond where A/B crossed 8 GB, blocks stayed full,
        // host RAM reverted to the un-offloaded profile). Under offload only the free-VRAM-aware
        // cap below limits the stash; DMRG_AB_STASH still overrides.
        if (ab_offload)
            STASH_BUDGET = std::numeric_limits<std::size_t>::max();
        if (qops_cfg().ab_stash_doubles >= 0)
            STASH_BUDGET = static_cast<std::size_t>(qops_cfg().ab_stash_doubles);
        // Free-VRAM-aware cap: the stash persists into the NEXT matvec, whose adaptive U/V budget
        // self-limits to free VRAM — so the ONLY OOM risk is stash + the matvec's d_op + the U/V floor
        // exceeding TOTAL device memory. Reserve the retained max matvec d_op + a U/V floor and cap the
        // stash at the remainder. At large bond dimension the d_op dominates VRAM ⇒ the cap collapses ⇒ the
        // stash is skipped (uploads instead) ⇒ the stash NEVER crowds the matvec into an OOM. So the
        // resident stash (the only extra VRAM this adds) backs off exactly when memory is tight.
        if (const std::size_t total_d = gpu_total_vram_bytes() / sizeof(double)) {
            const std::size_t reserve_d = gpu_bs_dop_slot_doubles() + (128u << 20); // max d_op + ~1GB U/V floor
            const std::size_t safe = total_d > reserve_d ? total_d - reserve_d : 0;
            STASH_BUDGET = std::min(STASH_BUDGET, safe);
        }
        if (ab_total <= STASH_BUDGET) { // fits ⇒ stash device-resident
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

    std::map<std::array<int, 3>, int> accmap; // (keyidx, bra, ket) → block index in result[key]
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
        std::vector<const double*> op_data;
        std::vector<int> op_size;
        auto add_op = [&](const double* p, int sz) {
            auto it = opmap.find(p);
            if (it != opmap.end())
                return it->second;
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
        struct Unp {
            int keyidx, outidx, bra, ket;
        };
        std::vector<Unp> unp;
        {
            CProfScope _m("grow/fap_merge"); // PHASE 2 sequential remap (local→global pool indices)
            for (int p = lo; p < hi; ++p) {
                SubPlan& pl = plans[p];
                if (qops_cfg().debug) { // per-family GEMM work — sizes what distributing a family buys
                    double fl = 0.0;
                    for (const ResidentGemm& g : pl.g1)
                        fl += 2.0 * g.m * g.n * g.k;
                    for (const ResidentGemm& g : pl.g2)
                        fl += 2.0 * g.m * g.n * g.k;
                    g_fap_family_flops[keyList[pl.keyidx][0]] += fl;
                }
                const int res_base = static_cast<int>(res_size.size());
                const int out_base = static_cast<int>(out_size.size());
                std::vector<int> gop(pl.lop_ptr.size()); // local op idx → global op idx
                for (std::size_t i = 0; i < pl.lop_ptr.size(); ++i)
                    gop[i] = add_op(pl.lop_ptr[i], pl.lop_size[i]);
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

        // A,B stash (only when it fit the budget ⇒ ab_off non-empty): this chunk's A,B output blocks
        // are D2D-accumulated into ab_ctx's device buffer (keep), so the just-formed A,B stay resident for
        // the complementary P,Q forming (no host round-trip). If not stashed, keep is empty and the wastack
        // uploads A,B per chunk instead.
        const bool ab_stashed = !ab_off.empty();
        std::vector<std::array<long, 5>> keep; // {out_idx, ab_ctx offset, 1, 0, 0} (contiguous)
        if (ab_stashed)
            for (const Unp& u : unp) {
                const int fam = keyList[u.keyidx][0];
                if (fam == 1 || fam == 2
                    || (qops_cfg().pq_stored && (fam == 5 || fam == 6))) // stash set: see ab_off loop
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
            gpu_resident_batched_gemm(op_data,
                                      op_size,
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
                    // MOVE the executor's download buffer straight into the block (it already holds exactly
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
    if (qops_cfg().debug && qops_mpi().rank == 0) {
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

std::map<std::array<int, 5>, BlockSparseOp> form_project_facs_gpu(const std::vector<SContrib>& recipe,
                                                                  const std::vector<DenseMatrix>& dots,
                                                                  const std::vector<SecRange>& secs,
                                                                  const BlockC& C,
                                                                  const std::function<void()>& on_sources_planned,
                                                                  const GpuBondCtx* src_ctx) {
    gpu_bs_release_matvec_buffers(); // the bond's matvec is done → its pool is the grow's VRAM
    // replicated stores: every rank keeps every output (the terms are distributed instead)
    return form_and_project_facs_gpu(recipe,
                                     dots,
                                     secs,
                                     C,
                                     /*ab_ctx=*/nullptr,
                                     /*ab_layout=*/nullptr,
                                     src_ctx,
                                     /*ab_offload=*/false,
                                     /*shd=*/nullptr,
                                     /*distribute=*/false,
                                     on_sources_planned);
}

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
void comp_S_recipe_env(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const std::vector<int>& externals,
                       const BSBlock& bx,
                       const SiteOperators& so,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const int ne = static_cast<int>(externals.size());
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](int i, int s, const BlockSparseOp& src, const DenseMatrix& D, double w, bool tr) {
        recipe.push_back({{i, s, 0, 0}, dotid(D), &src, w, tr, false, false, /*family S*/ 3}); // env: parity in dot
    };
    for (int ii = 0; ii < ne; ++ii)
        for (int s = 0; s < 2; ++s) {
            const int i = externals[ii];
            rec(i, s, X.S.m.at({i, s}), oP, 1.0, false);
            const double hip = ints.h(i, p, s);
            if (hip != 0.0)
                rec(i, s, bx.IX, oa[s], 0.5 * hip, false);
            for (int t = 0; t < 2; ++t) {
                for (int gk : Sorb)
                    for (int gl : Sorb) { // j=p
                        const double v = ints.v(i, p, gk, gl, s, t);
                        if (v == 0.0)
                            continue;
                        const Fetched2 f = fetch_B(X, {gk, gl, t, t}); // base-only store (KY09 §III.A)
                        if (f.op)
                            rec(i, s, *f.op, oa[s], v * f.sign, f.tr);
                    }
                for (int gj : Sorb)
                    for (int gl : Sorb) { // k=p (X.A^T)
                        const double v = ints.v(i, gj, p, gl, s, t);
                        if (v == 0.0)
                            continue;
                        const Fetched2 f = fetch_A(X, {gj, gl, s, t});
                        if (f.op)
                            rec(i, s, *f.op, oc[t], v * f.sign, !f.tr);
                    }
                for (int gj : Sorb)
                    for (int gk : Sorb) { // l=p
                        const double v = ints.v(i, gj, gk, p, s, t);
                        if (v == 0.0)
                            continue;
                        const Fetched2 f = fetch_B(X, {gk, gj, t, s});
                        if (f.op)
                            rec(i, s, *f.op, oa[t], -v * f.sign, f.tr);
                    }
                for (int gj : Sorb) { // {k,l}=p
                    const double v = ints.v(i, gj, p, p, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.des(loc(X, gj), s), matmul(matmul(oc[t], oa[t]), oP), v, false);
                }
                for (int gl : Sorb) { // {j,k}=p
                    const double v = ints.v(i, p, p, gl, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.des(loc(X, gl), t), matmul(matmul(oc[t], oP), oa[s]), v, false);
                }
                for (int gk : Sorb) { // {j,l}=p
                    const double v = ints.v(i, p, gk, p, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.cre(loc(X, gk), t), matmul(matmul(oP, oa[t]), oa[s]), v, false);
                }
                const double vppp = ints.v(i, p, p, p, s, t);
                if (vppp != 0.0)
                    rec(i, s, bx.IX, matmul(matmul(oc[t], oa[t]), oa[s]), vppp, false);
            }
        }
}

// SYS dot order counterpart: the dot folds the JW block parity via bs_diag_mul_left/right(bx.PX,·); since
// bx.PX is sector-constant ((-1)^N), that is a per-sector-block scalar ±1 folded into the WEIGHT
// (parBra/parKet) — still a pure reduction over the stored qops. Mirrors the S loop of build_sys_dotblocks.
void comp_S_recipe_sys(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const std::vector<int>& externals,
                       const BSBlock& bx,
                       const SiteOperators& so,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Idot = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const int ne = static_cast<int>(externals.size());
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec =
        [&](int i, int s, const BlockSparseOp& src, const DenseMatrix& D, double w, bool tr, bool parBra, bool parKet) {
            recipe.push_back({{i, s, 0, 0}, dotid(D), &src, w, tr, parBra, parKet, /*family S*/ 3});
        };
    for (int ii = 0; ii < ne; ++ii)
        for (int s = 0; s < 2; ++s) {
            const int i = externals[ii];
            rec(i, s, X.S.m.at({i, s}), Idot, 1.0, false, false, false);
            const double hip = ints.h(i, p, s);
            if (hip != 0.0)
                rec(i, s, bx.PX, oa[s], 0.5 * hip, false, false, false);
            for (int t = 0; t < 2; ++t) {
                // Base-only store (KY09 §III.A): non-canonical B reads become canonical + transpose; the
                // par flags anchor to the STORED matrix (M = op_tr(P_pb·S·P_pk)), so a fetched
                // transpose flips tr AND swaps parBra↔parKet. A partners are a pure sign.
                for (int gk : Sorb)
                    for (int gl : Sorb) { // j=p : diag_mul_right(X.B, PX) → parKet
                        const double v = ints.v(i, p, gk, gl, s, t);
                        if (v == 0.0)
                            continue;
                        const Fetched2 f = fetch_B(X, {gk, gl, t, t});
                        if (f.op)
                            rec(i, s, *f.op, oa[s], v, f.tr, f.tr, !f.tr);
                    }
                for (int gj : Sorb)
                    for (int gl : Sorb) { // k=p : diag_mul_left(PX, X.A^T) → transpose + parity(X.A.ket)
                        const double v = ints.v(i, gj, p, gl, s, t);
                        if (v == 0.0)
                            continue;
                        const Fetched2 f = fetch_A(X, {gj, gl, s, t});
                        if (f.op)
                            rec(i, s, *f.op, oc[t], v * f.sign, true, false, true);
                    }
                for (int gj : Sorb)
                    for (int gk : Sorb) { // l=p : diag_mul_left(PX, X.B) → parBra
                        const double v = ints.v(i, gj, gk, p, s, t);
                        if (v == 0.0)
                            continue;
                        const Fetched2 f = fetch_B(X, {gk, gj, t, s});
                        if (f.op)
                            rec(i, s, *f.op, oa[t], -v, f.tr, !f.tr, f.tr);
                    }
                for (int gj : Sorb) { // {k,l}=p : bx.des, no parity
                    const double v = ints.v(i, gj, p, p, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.des(loc(X, gj), s), matmul(oc[t], oa[t]), v, false, false, false);
                }
                for (int gl : Sorb) { // {j,k}=p : diag_mul_right(diag_mul_left(PX, des), PX) → parBra+parKet
                    const double v = ints.v(i, p, p, gl, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.des(loc(X, gl), t), matmul(oc[t], oa[s]), v, false, true, true);
                }
                for (int gk : Sorb) { // {j,l}=p : bx.cre, no parity
                    const double v = ints.v(i, p, gk, p, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.cre(loc(X, gk), t), matmul(oa[t], oa[s]), v, false, false, false);
                }
                const double vppp = ints.v(i, p, p, p, s, t);
                if (vppp != 0.0)
                    rec(i, s, bx.PX, matmul(matmul(oc[t], oa[t]), oa[s]), vppp, false, false, false);
            }
        }
}

namespace {
// Counters of the comp-S stack former for the profile's forming rows (contract in
// dotblocks.hpp): the phase times only mean something next to the volume they moved.
double g_csf_cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
double g_csf_work[4] = {0, 0, 0, 0}; // this rank's comp-S forming work by source class (comps_form_work)
// Repack the PROJECTED map (from form_and_project_facs_gpu, keyed {family, i,s,0,0}) into the {i,s}
// renormalized-S map (family 3 = S), with an empty block for any (external i, spin s) absent.
std::map<std::array<int, 2>, BlockSparseOp> comp_S_repack_proj(std::map<std::array<int, 5>, BlockSparseOp>& raw,
                                                               const std::vector<int>& externals) {
    std::map<std::array<int, 2>, BlockSparseOp> out;
    for (int i : externals)
        for (int s = 0; s < 2; ++s) {
            auto it = raw.find({3, i, s, 0, 0}); // family 3 = S
            out[{i, s}] = (it != raw.end()) ? std::move(it->second) : BlockSparseOp();
        }
    return out;
}
} // namespace

// Build the complementary S factor lists (reduce-only; for the gate + non-fused path). See
// comp_S_recipe_{env,sys}. Bit-faithful to the CPU S build up to GPU-reduction roundoff.
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_env_gpu(const RenormBlock& X,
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
        comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots);
        // multi-rank: per-rank PARTIAL S from owned contributions (zero-weight non-owned → rank-uniform
        // structure for the flat merge in build_comp). No-op at 1 rank.
        filter_sh_recipe(recipe, X, /*zero_weight=*/true);
    }
    std::map<std::array<int, 4>, DotOp> raw;
    {
        CProfScope _f("compSg/form");
        raw = reduce_facs_gpu(recipe, dots, bx.secs, bx.M, /*pad_facs=*/true, nullptr, nullptr, false, ctx);
    }
    return comp_S_repack(raw, bx.secs, bx.M, externals);
}
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_sys_gpu(const RenormBlock& X,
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
        comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots);
        // multi-rank: per-rank PARTIAL S from owned contributions (zero-weight non-owned → rank-uniform
        // structure for the flat merge in build_comp). No-op at 1 rank.
        filter_sh_recipe(recipe, X, /*zero_weight=*/true);
    }
    std::map<std::array<int, 4>, DotOp> raw;
    {
        CProfScope _f("compSg/form");
        raw = reduce_facs_gpu(recipe, dots, bx.secs, bx.M, /*pad_facs=*/true, nullptr, nullptr, false, ctx);
    }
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
void comps_form_counts(double out[8]) {
    for (int i = 0; i < 8; ++i)
        out[i] = g_csf_cnt[i];
}
void comps_form_work(double out[4]) {
    for (int i = 0; i < 4; ++i)
        out[i] = g_csf_work[i];
}

std::map<std::array<int, 2>, DotOp> comp_S_region_reduce(const RenormBlock& X,
                                                         std::vector<SContrib>& recipe,
                                                         const std::vector<DenseMatrix>& dots,
                                                         const std::vector<SecRange>& secs,
                                                         int M,
                                                         const std::vector<int>& externals,
                                                         const GpuBondCtx* ctx_in) {
    // Sources the recipe references but no bond context can resolve — the block's own S(i,s)
    // (the carry-over of the frozen side's complementary operators, host-resident on the owner),
    // the parity operator of the one-body carry-over, an A/B block the device window did not
    // keep — each took the executor's host-upload path, once per ENTRY, and unevenly across ranks
    // (a rank owning many or large such keys formed far longer than one owning few: the arrival
    // skew the slab collectives then waited for). They are uploaded here once per call, distinct
    // sources only, within a budget; whatever exceeds it stays on the executor path. Zero-weight
    // entries (foreign keys kept for the rank-uniform structure) carry no values and are skipped.
    GpuBondCtx s_ctx;
    s_ctx.set_parent(ctx_in); // cre/des, the A/B stash and window resolve through the chain
    {
        const std::size_t kSrcBudget = qops_cfg().compS_residual_budget > 0
                                           ? static_cast<std::size_t>(qops_cfg().compS_residual_budget)
                                           : std::size_t{1} << 28; // doubles (2 GB)
        std::set<const BlockSparseOp*> seen;
        std::vector<const double*> sb;
        std::vector<int> ss;
        std::size_t used = 0;
        for (const SContrib& c : recipe) {
            if (c.w == 0.0 || !c.src->nblocks() || c.src->shell())
                continue;
            if (!seen.insert(c.src).second)
                continue;
            const double* h0 = c.src->blk[0].data().data();
            if ((ctx_in && ctx_in->has(h0)) || qops_cd_lookup(h0) || qops_ab_lookup(h0))
                continue;
            std::size_t n = 0;
            for (int x = 0; x < c.src->nblocks(); ++x)
                n += c.src->blk[x].data().size();
            if (used + n > kSrcBudget)
                continue;
            for (int x = 0; x < c.src->nblocks(); ++x) {
                sb.push_back(c.src->blk[x].data().data());
                ss.push_back(static_cast<int>(c.src->blk[x].data().size()));
            }
            used += n;
        }
        if (!sb.empty())
            s_ctx.add(sb, ss);
        if (prof_level() >= 3 && qops_mpi().rank == 0 && !sb.empty())
            std::fprintf(stderr,
                         "    [compS] residual sources made resident: %zu blocks · %.2f GB\n",
                         sb.size(),
                         used * 8 / 1e9);
    }
    const GpuBondCtx* ctx = &s_ctx;
    const int nsec = static_cast<int>(secs.size());
    struct Slot {
        int did, ob, ok;
        long off;
        int rows, cols;
    };
    std::map<std::array<int, 2>, std::vector<Slot>> layout;
    long total = 0;
    {
        CProfScope _r("compSg/recipe"); // owner filter + Δq region layout (host, replicated per rank)
        filter_sh_recipe(recipe, X, /*zero_weight=*/true); // owned contributions only (no-op at 1 rank)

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
            for (int a = 0; a < n_dot_states(); ++a)
                for (int b = 0; b < n_dot_states(); ++b)
                    if (dots[d](a, b) != 0.0) {
                        const SZ dq = dot_qn(a) - dot_qn(b);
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
        // Keys and the UNION of dids over ALL keys (rank-uniform — zero-weight keeps every
        // contribution). The union — not the per-key did set — keeps every key's slot pattern
        // IDENTICAL, so consecutive keys sit a constant stride apart: the stack-GEMM former writes
        // all keys of a (did, sector-pair) block with ONE strided GEMM column dimension. A did a
        // key never contributes to (e.g. h(i,p,s) = 0 drops its dot) just forms as zeros and is
        // dropped on unpack like any genuinely-zero pair; the region grows by a few percent.
        std::set<std::array<int, 2>> keysIn;
        std::set<int> didsAll;
        for (const SContrib& c : recipe) {
            keysIn.insert({c.key[0], c.key[1]});
            didsAll.insert(c.did);
        }

        // Rank-uniform region layout: per (i,s, did), every Δq-allowed (ob,ok) sector-pair block.
        // dqS = comp-S annihilation QN (ΔN=-1, Δ2Sz=-cre); block Δq = dqS - dq(dot). Genuinely-zero
        // Δq-allowed pairs (no contribution anywhere) form as zeros and are dropped on unpack.
        // NOTE the s-dependence of dqS: the slot PATTERN is uniform only within one spin — the
        // former groups its GEMM columns per spin (the key stride within a spin stays constant).
        for (const auto& key : keysIn) {
            const int s = key[1];
            const SZ dqS(-1, s == 0 ? -1 : +1); // = -dq_cre(s)
            for (int did : didsAll) {
                const SZ dqB = dqS - dqDot[did];
                for (int ob = 0; ob < nsec; ++ob)
                    for (int ok = 0; ok < nsec; ++ok)
                        if (secs[ob].q == secs[ok].q + dqB) {
                            layout[key].push_back({did, ob, ok, total, secs[ob].len, secs[ok].len});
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
        recipe.erase(std::remove_if(recipe.begin(), recipe.end(), [](const SContrib& c) { return c.w == 0.0; }),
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
        long slab_off; // this key's offset INSIDE its slab (the region layout is per-slab rebased)
    };
    struct RSlab {
        long len = 0;
        int host = 0; // leader rank of the host that consumes this slab's keys (directed mode)
        std::vector<RKey> keys;
    };
    std::vector<RSlab> slabs;
    long budget = static_cast<long>(qops_comps_slab_doubles());
    // The pipeline holds TWO slab buffers (ping-pong): cap the slab so both together stay within
    // half the clean-free baseline -- on a large card the configured budget wins, on a small one
    // the slabs shrink instead of the two slots overrunning VRAM.
    if (const std::size_t cf = gpu_bs_clean_free_bytes())
        budget = std::min(budget, static_cast<long>(cf / sizeof(double) / 4));
    // Key order of the partition. Only ONE rank ever reads a key's values (qops_s_term_owner —
    // the same function build_comp keys the µ S-coupling terms by), so grouping the keys by owner
    // makes every slab the property of a single rank: its completion is then a DIRECTED reduce to
    // that owner instead of an all-reduce over everybody, which halves the wire volume of the
    // whole comp-S completion. Within an owner the keys stay ordered by (spin, external), which is
    // what the stack former needs — it forms one GEMM column per key of a spin and requires those
    // keys at a constant stride, and keys of one spin all carry the same slot pattern, hence the
    // same length. Serially the owner is always this rank, so the map order is kept and the
    // partition (and with it the forming's summation order) is exactly the serial one.
    // Mode 2 alternates per call, which puts both completions in the same run (and the same
    // sweep) under otherwise identical conditions — the two profile rows then compare directly.
    static long s_call = 0;
    const int s_mode = qops_cfg().s_complete;
    const bool s_directed = (s_mode == 1 || (s_mode == 2 && (s_call++ & 1) != 0)) && qops_node_directed_ok();
    // Directed completion (see config s_complete): only ONE rank ever reads a key's values
    // (qops_s_term_owner — the same map build_comp keys the µ S-coupling terms by), so grouping
    // the keys by their owner's HOST makes every slab the property of a single host. Its
    // completion is then a reduce to that host's leader plus a node-local broadcast, which moves
    // half of what an all-reduce moves while still aggregating inside every host first. Grouping
    // by host rather than by rank keeps the slabs as large as before — a per-rank grouping would
    // cut them into a handful of keys each and multiply the collective count instead.
    const bool directed = qops_mpi().size > 1 && s_directed;
    std::vector<const std::array<int, 2>*> korder;
    korder.reserve(layout.size());
    for (const auto& kv : layout)
        korder.push_back(&kv.first);
    const auto host_of = [](const std::array<int, 2>* k) {
        return qops_node_leader(qops_s_term_owner((*k)[0], (*k)[1]));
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
            const auto it = cls.find(c.src);
            const auto sz = slot_el.find({{c.key[0], c.key[1]}, c.did});
            g_csf_work[it == cls.end() ? 3 : it->second] += sz == slot_el.end() ? 0.0 : sz->second;
        }
    }
    std::vector<std::vector<SContrib>> bySlab(slabs.size());
    for (const SContrib& c : recipe) {
        const auto it = keySlab.find({c.key[0], c.key[1]});
        // The layout is enumerated from the same (pruned) recipe, so every remaining contribution's
        // key has a region. A miss would mean forming a value with nowhere to put it.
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
    recipe.clear();
    recipe.shrink_to_fit(); // the buckets own the contributions now
    if (prof_level() >= 3 && qops_mpi().rank == 0) {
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
    // Owned-key staging for the whole call: one compact pinned area, every owned key at a fixed
    // offset, so a slab's download never waits for another slab's and the host rebuild can run
    // once, after the pipeline. Per call every rank owns the same share (region/np), so that
    // deferred rebuild is uniform across ranks — the per-slab share is not, which is why it must
    // not sit between one completion's end and the next one's issue.
    std::map<const std::array<int, 2>*, long> own_off;
    long own_total = 0;
    for (const RSlab& sb : slabs)
        for (const RKey& rk : sb.keys) {
            if (qops_mpi().size > 1 && qops_s_term_owner((*rk.key)[0], (*rk.key)[1]) != qops_mpi().rank)
                continue;
            const std::vector<Slot>& sl = layout.at(*rk.key);
            const long len = sl.back().off + static_cast<long>(sl.back().rows) * sl.back().cols - sl.front().off;
            own_off[rk.key] = own_total;
            own_total += len;
        }
    double* stage = gpu_pinned_stage(static_cast<std::size_t>(std::max(own_total, 1L)));
    std::unique_ptr<double[]> stage_fallback; // no pinned memory: plain host + synchronous copies
    if (!stage) {
        stage_fallback.reset(new double[static_cast<std::size_t>(std::max(own_total, 1L))]);
        stage = stage_fallback.get();
    }
    std::vector<std::pair<const std::array<int, 2>*, long>> own_items; // (key, stage offset)
    long call_unres = 0;     // residual entries whose source had no device copy, this call
    long call_unres_val = 0; // of those, the ones whose source carries values (a host upload each)
    // The value-carrying unresolved sources by IDENTITY (the recipe's family tag names the recipe,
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
        if (directed && base && sb.host == qops_node_leader(qops_mpi().rank))
            gpu_bcast_region_node(base, static_cast<std::size_t>(sb.len));
    };
    // Queue one completed slab's OWNED keys to the download lane. Only qops_s_term_owner(i,s)'s
    // rank ever reads S(i,s) VALUES (the µ S-coupling terms are keyed by the same function in
    // build_comp; the plan's term slice, the host-matvec fallback slice and the term-sliced diagonal
    // all follow it). Foreign (i,s) stay pre-created EMPTY DotOps — their emit produces no Quads on
    // this rank. Each key's sub-region is contiguous, so it is one D2H per owned key.
    auto queue_download = [&](const RSlab& sb, const double* base, int slot) {
        if (directed && sb.host != qops_node_leader(qops_mpi().rank))
            return; // another host's keys: nothing landed here
        for (const RKey& rk : sb.keys) {
            if (qops_mpi().size > 1 && qops_s_term_owner((*rk.key)[0], (*rk.key)[1]) != qops_mpi().rank)
                continue; // foreign (i,s): no download, no values
            const std::vector<Slot>& sl = layout.at(*rk.key);
            const long len = sl.back().off + static_cast<long>(sl.back().rows) * sl.back().cols - sl.front().off;
            if (rk.slab_off < 0 || rk.slab_off + len > sb.len) {
                char msg[160];
                std::snprintf(msg,
                              sizeof msg,
                              "comp_S_region_reduce: key {%d,%d} span %ld+%ld outside its slab (%ld)",
                              (*rk.key)[0],
                              (*rk.key)[1],
                              rk.slab_off,
                              len,
                              sb.len);
                throw std::runtime_error(msg);
            }
            const long o = own_off.at(rk.key);
            if (stage_fallback)
                gpu_region_download(stage + o, base + rk.slab_off, static_cast<std::size_t>(len));
            else
                gpu_region_download_async(stage + o, base + rk.slab_off, static_cast<std::size_t>(len), slot);
            own_items.push_back({rk.key, o});
        }
    };
    // Parallel rebuild over the owned (i,s) keys of the whole call: every Sout entry is pre-created
    // above, each iteration writes only its OWN DotOp (no map mutation, and a key lives in ONE
    // slab), and the per-key slot order is sequential → bit-identical output regardless of the
    // schedule.
    auto rebuild_all = [&]() {
        gpu_region_download_drain();
        long nz_slots = 0, all_slots = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : nz_slots, all_slots)
        for (long li = 0; li < static_cast<long>(own_items.size()); ++li) {
            DotOp& O = Sout.at(*own_items[li].first); // key ⊂ externals×2 by construction of the recipe
            const long kbeg = layout.at(*own_items[li].first).front().off;
            const long sbase = own_items[li].second;
            std::map<int, Fac> facByDid;
            for (const Slot& sl : layout.at(*own_items[li].first)) {
                const long o = sbase + (sl.off - kbeg);
                const long n = static_cast<long>(sl.rows) * sl.cols;
                bool nz = false;
                for (long e = 0; e < n && !nz; ++e)
                    nz = stage[o + e] != 0.0;
                ++all_slots;
                if (!nz)
                    continue;
                ++nz_slots;
                Fac& f = facByDid[sl.did];
                if (f.block.nblocks() == 0) {
                    f.dot = dots[sl.did];
                    f.coeff = 1.0;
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
        // The layout enumerates every Δq-ALLOWED sector pair, which is a SUPERSET of the pairs any
        // rank actually writes: the ratio below sizes what a structure-derived enumeration would
        // save on the region — and therefore on the completion collective, the largest single cost
        // of the sweep.
        if (prof_level() >= 3 && qops_mpi().rank == 0 && all_slots)
            std::fprintf(stderr,
                         "    [compS] owned slots %ld of %ld nonzero (%.0f%%)\n",
                         nz_slots,
                         all_slots,
                         100.0 * nz_slots / all_slots);
    };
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

    // ---------------- Stack-GEMM S forming (DMRG_QOPS_S_STACKGEMM) ----------------------------
    // The fat S contributions are, per (dot, spin, transpose class, parity class), a weighted sum
    // of operators of ONE family:  S(i,s)[x] += Σ_c V[c,(i,s)] · op(src_c[x]).
    // The gather-reduce executor realizes that as one scaled read of every source block PER
    // ENTRY — a few percent of HBM on transpose-heavy, tile-poor access, and the dominant build
    // cost. Here the same recipe entries execute as DGEMMs: the bucket's operators are gathered
    // ONCE into a uniform stack (their logical blocks are block-sparse and data-dependent, so the
    // gather unions the block structure and zero-fills what an operator does not carry, applying
    // each operator's own transpose), then per sector block x one column-major GEMM
    //     C[elems_x × nkeys] += α_x · Stack_x[elems_x × n_c] · V[n_c × nkeys]
    // covers every output key of one spin at once (the union layout gives those keys a constant
    // stride). Sources are read once; the per-output factor becomes arithmetic. Entries whose
    // source has no resident device copy, and buckets too thin for a GEMM, stay with the
    // executor; the split is per entry and the residual keeps the recipe order, so the two paths
    // together sum exactly the recipe (GEMM part first — a fixed, but different, summation order
    // than the pure executor, hence the self-check mode). DMRG_QOPS_S_STACKGEMM: 0 = off, 2 =
    // form both per slab and report the difference.
    const int sg_mode = qops_cfg().s_stackgemm; // 0 = off, 2 = form both + compare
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
        std::vector<SgOp> ops;                // address order
        std::map<std::array<int, 2>, int> ux; // (bra,ket) → union block index
        std::vector<std::array<int, 4>> ublk; // per union block: bra, ket, rows, cols
        std::vector<long> xoff;               // stack offset of union block x (nc × elems_x each)
        long stack_total = 0;
        std::vector<double> V;  // nc × nkeys(spin), column-major
        std::vector<int> piece; // gather piece of each union block (bounded stack)
        std::vector<long> psum; // rows (Σ elems) of each piece
    };
    // The per-entry executor uploads every source it cannot resolve on the device into one pool, so
    // a slab whose sources fell out of the device-resident sets would upload them all at once. The
    // entries go in consecutive pieces whose unresolved sources fit a quarter of the free device
    // memory; every piece accumulates into the same slab region (one piece when all fit).
    auto reduce_pieces = [&](const std::vector<SContrib>& es,
                             double* base,
                             const std::map<std::array<int, 7>, long>& region_off) {
        const std::size_t budget =
            qops_cfg().compS_residual_budget > 0
                ? static_cast<std::size_t>(qops_cfg().compS_residual_budget)
                : std::max<std::size_t>(gpu_free_vram_bytes() / 4, std::size_t{256} << 20) / sizeof(double);
        std::vector<SContrib> piece;
        std::unordered_set<const BlockSparseOp*> seen;
        std::size_t used = 0, total = 0;
        int npieces = 0;
        auto flush = [&] {
            if (!piece.empty())
                ++npieces;
            if (!piece.empty())
                reduce_facs_gpu(piece, dots, secs, M, /*pad_facs=*/false, base, &region_off, /*keep_only=*/true, ctx);
            piece.clear();
            seen.clear();
            used = 0;
        };
        for (const SContrib& c : es) {
            std::size_t n = 0;
            if (c.src->nblocks() && !seen.count(c.src)) {
                const double* h0 = c.src->blk[0].data().data();
                if (!((ctx && ctx->has(h0)) || qops_cd_lookup(h0) || qops_ab_lookup(h0)))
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
        if (npieces > 1 && prof_level() >= 3 && qops_mpi().rank == 0)
            std::fprintf(stderr,
                         "    [compS] residual entries in %d pieces · %.2f GB of sources off the device\n",
                         npieces,
                         total * 8 / 1e9);
    };
    // Forms one slab's GEMM-able share into `base`; returns the residual entries (recipe order).
    const long kStackBudget = std::max(1L, qops_cfg().stack_budget_doubles); // doubles per gather piece
    auto form_slab_stack =
        [&](const std::vector<SContrib>& entries, const RSlab& sb, double* base) -> std::vector<SContrib> {
        std::vector<SContrib> residual;
        std::set<const SContrib*> taken;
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
        // Buckets: (did, spin, logical transpose, parities) → distinct operators by address.
        std::map<std::array<int, 5>, std::map<const double*, SgOp>> buckets;
        long n_unres = 0;
        for (const SContrib& c : entries) {
            const double* p0 = nullptr;
            bool str = false;
            if (c.src->nblocks()) {
                const double* h0 = c.src->blk[0].data().data();
                p0 = ctx ? ctx->device(h0, &str) : nullptr;
                if (!p0)
                    p0 = qops_cd_lookup(h0, &str);
                if (!p0)
                    p0 = qops_ab_lookup(h0, &str);
            }
            if (!p0) { // unresolved source: stays residual
                ++n_unres;
                // Only a source that carries VALUES costs the executor a host upload; a foreign key's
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
            SgOp& op = buckets[{c.did, c.key[1], c.tr ? 1 : 0, c.parBra ? 1 : 0, c.parKet ? 1 : 0}][p0];
            if (!op.p0) {
                op.p0 = p0;
                op.src = c.src;
                op.str = str;
            }
            op.es.push_back(&c);
        }
        constexpr int kMinOps = 4; // below this the GEMM buys nothing over the executor
        std::vector<SgBucket> bks;
        long n_thin = 0, vneed = 0, stack_max = 0, t_max = 0;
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
            const int nc = static_cast<int>(b.ops.size());
            // The stack is gathered in PIECES of union blocks bounded by kStackBudget (one union
            // block at least). A piece is ONE column-major matrix [sum × nc] (block x at rows
            // rowoff_x, every operator a column), so the piece forms with a single GEMM into
            // T[sum × nkeys] and a scatter-add puts each block's rows into its slab slot: three
            // launches per piece instead of one GEMM per union block.
            b.xoff.resize(b.ublk.size()); // row offset of block x inside its piece
            b.piece.assign(b.ublk.size(), 0);
            b.psum.clear();
            long piece_rows = 0;
            int npiece = 0;
            for (std::size_t x = 0; x < b.ublk.size(); ++x) {
                const long rows = static_cast<long>(b.ublk[x][2]) * b.ublk[x][3];
                if (piece_rows > 0 && (piece_rows + rows) * nc > kStackBudget) {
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
                stack_max = std::max(stack_max, ps * nc);
                t_max = std::max(t_max, ps * nkeys_s[sp]);
            }
            b.stack_total = piece_rows;
            b.V.assign(static_cast<std::size_t>(nc) * nkeys_s[sp], 0.0);
            for (int c = 0; c < nc; ++c)
                for (const SContrib* e : b.ops[c].es) {
                    taken.insert(e);
                    b.V[static_cast<std::size_t>(c)
                        + static_cast<std::size_t>(nc) * keycol.at({e->key[0], e->key[1]})] += e->w;
                }
            vneed += static_cast<long>(b.V.size());
            bks.push_back(std::move(b));
        }
        for (const SContrib& c : entries)
            if (!taken.count(&c))
                residual.push_back(c);
        g_csf_cnt[3] += static_cast<double>(entries.size() - taken.size());
        // Residual VOLUME, so the per-entry cost can be read against device bandwidth: an entry is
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
        if (prof_level() >= 3 && qops_mpi().rank == 0)
            std::fprintf(stderr,
                         "    [compS] stack-GEMM split: %zu entries · %zu taken in %zu buckets · "
                         "unresolved %ld · thin %ld · stack %.0f MB\n",
                         entries.size(),
                         taken.size(),
                         bks.size(),
                         n_unres,
                         n_thin,
                         stack_max * 8 / 1048576.0);
        call_unres += n_unres;
        if (bks.empty())
            return residual;
        // One scratch: the largest bucket's stack (reused bucket by bucket) + every V, uploaded once.
        double* scr = gpu_stack_scratch(static_cast<std::size_t>(stack_max + t_max + vneed));
        double* tbuf = scr + stack_max;
        double* vbase = tbuf + t_max;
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
            for (int pc = 0; pc < npiece; ++pc) {
                const long sum = b.psum[static_cast<std::size_t>(pc)];
                if (sum == 0)
                    continue;
                // Gather this piece: block x's op(block) of operator c at rows [xoff_x, +elems)
                // of column c; absent blocks zero.
                std::vector<const double*> src;
                std::vector<std::array<long, 4>> segs;
                std::vector<long> rowoff, dstoff;
                std::vector<int> pel;
                std::vector<double> palpha;
                for (std::size_t ux = 0; ux < b.ublk.size(); ++ux) {
                    if (b.piece[ux] != pc)
                        continue;
                    const long elems = static_cast<long>(b.ublk[ux][2]) * b.ublk[ux][3];
                    if (elems == 0)
                        continue;
                    for (int c = 0; c < nc; ++c) {
                        const SgOp& o = b.ops[c];
                        const int x = blk_of[c][ux];
                        if (x < 0) {
                            src.push_back(nullptr);
                            segs.push_back({b.xoff[ux] + static_cast<long>(c) * sum, b.ublk[ux][2], b.ublk[ux][3], 0});
                            continue;
                        }
                        const bool tr = b.ctr != o.str;
                        // Stored dims: (brows, bcols) plain, (bcols, brows) when the slot holds
                        // the transpose; the kernel reads those and writes op(block) in the
                        // output's row-major (ob × ok) layout.
                        const long R = o.str ? o.src->bcols(x) : o.src->brows(x);
                        const long C = o.str ? o.src->brows(x) : o.src->bcols(x);
                        src.push_back(o.p0 + boff[c][x]);
                        segs.push_back({b.xoff[ux] + static_cast<long>(c) * sum, R, C, tr ? 1 : 0});
                    }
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
                    rowoff.push_back(b.xoff[ux]);
                    pel.push_back(static_cast<int>(elems));
                    dstoff.push_back(it->second);
                    palpha.push_back(alpha);
                }
                double t = sg_t0();
                gpu_stack_gather(src, scr, segs);
                sg_mark("compSg/form/gather", t);
                t = sg_t0();
                gpu_stack_gemm(static_cast<int>(sum), nkeys_s[b.spin], nc, 1.0, scr, sum, vbase + voff, tbuf, sum, 0.0);
                sg_mark("compSg/form/gemm", t);
                t = sg_t0();
                gpu_stack_scatter(rowoff,
                                  pel,
                                  dstoff,
                                  palpha,
                                  tbuf,
                                  sum,
                                  nkeys_s[b.spin],
                                  base + first_off[b.spin],
                                  col_stride[b.spin] > 0 ? col_stride[b.spin] : sum);
                sg_mark("compSg/form/scatter", t);
                g_csf_cnt[0] += 1.0;
                g_csf_cnt[1] += static_cast<double>(segs.size());
                g_csf_cnt[2] += static_cast<double>(sum) * nc;
            }
            voff += static_cast<long>(b.V.size());
        }
        return residual;
    };

    // Pipeline over the slabs: slab k's completion (wire + per-call overhead + the wait on the
    // slowest rank's forming) runs on the collective's own stream WHILE slab k+1 forms — the
    // ping-pong scratch slots keep the in-flight buffer untouched. The visible "reduce" time
    // below is only what the forming could not hide. The non-NCCL fallbacks complete inside
    // begin() (ticket -1), so the loop degrades to the old serial order, never to a wrong sum.
    // Pipeline depth: `depth` slab buffers, up to depth-1 completions in flight while the next
    // slab forms. Deeper than the ping-pong amortises rank-to-rank jitter in the forming — one
    // slow slab on one rank does not hold every rank at the very next collective.
    const int depth = std::max(2, std::min(qops_cfg().s_inflight, gpu_region_max_inflight()));
    const bool serialize = qops_cfg().s_serialize != 0;
    std::deque<std::pair<long, int>> inflight; // (slab, ticket), oldest first
    int cur = 0;
    std::vector<double*> sbase(slabs.size(), nullptr);
    // Arrival-skew probe: when each rank ISSUED each slab's collective (wall clock, comparable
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
            gpu_allreduce_region_end(tk);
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
            std::vector<double> ref_vals; // self-check: the pure-executor slab
            if (sg_mode == 2) {
                reduce_facs_gpu(bySlab[si],
                                dots,
                                secs,
                                M,
                                /*pad_facs=*/false,
                                /*keep_dev=*/base,
                                &off_slab,
                                /*keep_only=*/true,
                                ctx);
                ref_vals.resize(static_cast<std::size_t>(sb.len));
                gpu_region_download(ref_vals.data(), base, ref_vals.size());
                base = gpu_region_scratch_slot(static_cast<std::size_t>(std::max(sb.len, 1L)), cur);
            }
            if (sg_mode != 0) {
                std::vector<SContrib> rest = form_slab_stack(bySlab[si], sb, base);
                if (!rest.empty()) {
                    const double tr = sg_t0();
                    reduce_pieces(rest, base, off_slab);
                    sg_mark("compSg/form/residual", tr);
                    g_csf_cnt[4] += 1.0;
                }
            }
            else {
                const double tr = sg_t0();
                reduce_pieces(bySlab[si], base, off_slab);
                sg_mark("compSg/form/residual", tr);
                g_csf_cnt[4] += 1.0;
            }
            if (sg_mode == 2) {
                std::vector<double> got(static_cast<std::size_t>(sb.len));
                gpu_region_download(got.data(), base, got.size());
                double md = 0.0, mn = 0.0;
                for (std::size_t e = 0; e < got.size(); ++e) {
                    md = std::max(md, std::fabs(got[e] - ref_vals[e]));
                    mn = std::max(mn, std::fabs(ref_vals[e]));
                }
                std::fprintf(stderr,
                             "    [compS] stack-GEMM self-check rank %d slab %zu: max|Δ| %.3e "
                             "(scale %.3e)\n",
                             qops_mpi().rank,
                             si,
                             md,
                             mn);
            }
        }
        t_form[si] = cprof_now() - tf0;
        sbase[si] = base;
        while (static_cast<int>(inflight.size()) >= depth - 1)
            retire_front();
        {
            CProfScope _rd(directed ? "compSg/reduce-dir" : "compSg/reduce");
            t_issue[si] = wall_now();
            const int tk = directed ? gpu_reduce_region_begin(base, static_cast<std::size_t>(sb.len), sb.host)
                                    : gpu_allreduce_region_begin(base, static_cast<std::size_t>(sb.len));
            inflight.push_back({static_cast<long>(si), tk});
        }
        if (serialize)
            retire_front(); // diagnostic: the completion never overlaps a forming
        cur = static_cast<int>((si + 1) % static_cast<std::size_t>(depth));
    }
    while (!inflight.empty())
        retire_front(); // the tail has nothing left to hide behind
    {
        CProfScope _u("compSg/unpack");
        rebuild_all();
    }
    if (qops_mpi().size > 1 && cprof_on() && !slabs.empty()) {
        // Two small vector reductions per call: the per-slab issue-time spread and the forming
        // spread across ranks, reported as sums over the call's slabs.
        std::vector<double> imax(t_issue), imin(t_issue), fmax(t_form), fmin(t_form), fsum(t_form);
        qops_allreduce_max_doubles(imax.data(), imax.size());
        qops_allreduce_min_doubles(imin.data(), imin.size());
        qops_allreduce_max_doubles(fmax.data(), fmax.size());
        qops_allreduce_min_doubles(fmin.data(), fmin.size());
        qops_allreduce_sum(fsum.data(), fsum.size());
        double skew = 0.0, worst = 0.0, f_here = 0.0, f_max = 0.0, f_min = 0.0, f_mean = 0.0;
        for (std::size_t i = 0; i < slabs.size(); ++i) {
            const double d = imax[i] - imin[i];
            skew += d;
            worst = std::max(worst, d);
            f_here += t_form[i];
            f_max += fmax[i];
            f_min += fmin[i];
            f_mean += fsum[i] / qops_mpi().size;
        }
        double ur[4] = {static_cast<double>(call_unres),
                        -static_cast<double>(call_unres),
                        static_cast<double>(call_unres_val),
                        -static_cast<double>(call_unres_val)};
        qops_allreduce_max_doubles(ur, 4);
        double uf[4];
        for (int f = 0; f < 4; ++f)
            uf[f] = static_cast<double>(call_unres_kind[f]);
        qops_allreduce_max_doubles(uf, 4); // the worst rank's split by source identity
        cprof_add("compSg/skew-issue", skew);
        cprof_add("compSg/form-imbalance", f_max - f_min);
        cprof_add("compSg/form-loss", f_max - f_mean); // what the slab collectives wait on average
        if (prof_level() >= 3 && qops_mpi().rank == 0)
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
    // scales with M² of the freshly grown block (~33 GB at M=6000) — retained, it starves the
    // NEXT bond's P/Q forming and the matvec's adaptive U/V budget (the n16 BD=6000 OOM at the
    // first CN bond: 33 GB captive + 14 GB free < the ML=6000 forming ctx).
    gpu_region_scratch_trim(std::size_t(4) << 30);
    gpu_stack_scratch_release(); // per-bond transient: nothing lingers into the solve
    return Sout;
}

std::map<std::array<int, 2>, DotOp> build_comp_S_facs_env_gpu_reduced(const RenormBlock& X,
                                                                      int p,
                                                                      const Integrals& ints,
                                                                      const std::vector<int>& externals,
                                                                      const GpuBondCtx* ctx) {
    std::unique_ptr<CProfScope> _b(new CProfScope("compSg/bsblock")); // see the sys twin
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    _b.reset();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _r("compSg/recipe");
        comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots);
    }
    return comp_S_region_reduce(X, recipe, dots, bx.secs, bx.M, externals, ctx);
}
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_sys_gpu_reduced(const RenormBlock& X,
                                                                      int p,
                                                                      const Integrals& ints,
                                                                      const std::vector<int>& externals,
                                                                      const GpuBondCtx* ctx) {
    // bs_block VIEWS the stored operators as block-sparse: at large bond dimension this walk over
    // the whole store is real host work, and it used to sit outside every profiled scope.
    std::unique_ptr<CProfScope> _b(new CProfScope("compSg/bsblock"));
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    _b.reset();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _r("compSg/recipe");
        comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots);
    }
    return comp_S_region_reduce(X, recipe, dots, bx.secs, bx.M, externals, ctx);
}

namespace {
// Extract the single H DotOp (key {0,0,0,0}) from a reduce_facs_gpu result (empty if absent).
DotOp take_H(std::map<std::array<int, 4>, DotOp>& raw, const std::vector<SecRange>& secs, int M) {
    auto it = raw.find({0, 0, 0, 0});
    if (it != raw.end())
        return std::move(it->second);
    DotOp O;
    O.secs = secs;
    O.M = M;
    return O;
}
} // namespace

namespace {
// The folded block Hamiltonian H forming recipe (ENV dot order, keep_h_fold=true): the centre-site h, the
// renormalized H^Rb, and the c2<->Rb internal coupling (cre·comp_S, S_p·cre, A·comp_P, B·comp_Q + their
// h.c. transposes). Env order: parity is in the dot → pure reduction (transpose flag only). The 4×4 dots
// (block_hamiltonian / comp_S/P/Q on the centre site) carry the integrals. Mirrors the H of
// build_env_dotblocks(keep_h_fold=true) term-for-term. `bx` must outlive the recipe (it holds the srcs).
void comp_H_recipe_env(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const BSBlock& bx,
                       const SiteOperators& so,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots) {
    const DenseMatrix oP = so.parity.to_dense();
    const DenseMatrix oI = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const ExplicitBlock dp = build_explicit_block({p});
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](const BlockSparseOp& src, const DenseMatrix& D, double w, bool tr) {
        recipe.push_back({{0, 0, 0, 0}, dotid(D), &src, w, tr, false, false, /*family H*/ 4});
    };
    rec(bx.IX, block_hamiltonian(dp, ints), 1.0, false); // h_c2 (centre-site Hamiltonian)
    rec(bx.H(), oI, 1.0, false);                         // H^Rb (renormalized matrix)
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
                    if (fb.op)
                        rec(*fb.op, comp_Q(dp, ints, gi, gj, s, t), 1.0, fb.tr);
                }
}

// SYS dot order counterpart: the internal coupling folds the JW block parity (bs_diag_mul_right(·,PX) on
// the cre/S_p sources) → per-block ±1 in the weight (parKet), with the same transpose-h.c. terms.
void comp_H_recipe_sys(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const BSBlock& bx,
                       const SiteOperators& so,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots) {
    const DenseMatrix Idot = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const ExplicitBlock dp = build_explicit_block({p});
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](const BlockSparseOp& src, const DenseMatrix& D, double w, bool tr, bool parKet) {
        recipe.push_back({{0, 0, 0, 0}, dotid(D), &src, w, tr, false, parKet, /*family H*/ 4});
    };
    rec(bx.H(), Idot, 1.0, false, false);                       // H^Lb (renormalized matrix)
    rec(bx.IX, block_hamiltonian(dp, ints), 1.0, false, false); // h_c1 (centre-site Hamiltonian)
    for (int gi : Sorb)
        for (int s = 0; s < 2; ++s) {
            const DenseMatrix Sd = comp_S(dp, ints, gi, s); // Dcre = bs_diag_mul_right(cre, PX) → parKet
            rec(bx.cre(loc(X, gi), s), Sd, 1.0, false, true);
            rec(bx.cre(loc(X, gi), s), transpose(Sd), 1.0, true, true); // transpose(Dcre)
        }
    for (int s = 0; s < 2; ++s) {
        const DenseMatrix dc = dp.cre[0][s]; // Dsp = bs_diag_mul_right(S_p, PX) → parKet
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
                    if (fb.op)
                        rec(*fb.op, comp_Q(dp, ints, gi, gj, s, t), 1.0, fb.tr, false);
                }
}
} // namespace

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
BlockSparseOp form_project_H_env_gpu(const RenormBlock& X, int p, const Integrals& ints, const BlockC& C) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_H_recipe_env(X, p, ints, bx, so, recipe, dots);
    std::map<std::array<int, 5>, BlockSparseOp> r = form_and_project_facs_gpu(recipe, dots, bx.secs, C);
    auto it = r.find({4, 0, 0, 0, 0});
    return it != r.end() ? std::move(it->second) : BlockSparseOp();
}
BlockSparseOp form_project_H_sys_gpu(const RenormBlock& X, int p, const Integrals& ints, const BlockC& C) {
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
// (no host bs_axpy / build_*_dotblocks materialization; complementary-operator references the stored operators). Each
// is SINGLE-contribution (one source × dot per key): the dot-extension of X's operators by the new site p. family tags
// cre=0, A=1, B=2. Mirrors the cre/A/B loops of build_{env,sys}_dotblocks term-for-term. ENV dot order (p first):
// parity lives in the dot → no parity flags.
void comp_normal_recipe_env(const RenormBlock& X,
                            int p,
                            const BSBlock& bx,
                            const SiteOperators& so,
                            std::vector<SContrib>& recipe,
                            std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const DenseMatrix oI = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    std::vector<int> orbs = Sorb;
    orbs.insert(orbs.begin(), p); // env: {p} ∪ X.orbs
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](int fam, std::array<int, 4> key, const BlockSparseOp& src, const DenseMatrix& D) {
        recipe.push_back({key, dotid(D), &src, 1.0, false, false, false, fam}); // coeff 1, no parity (env)
    };
    // --- normal a† (cre): a†_p = I_X ⊗ a†_p ; a†_i = o_P ⊗ a†_i^X ---
    for (int s = 0; s < 2; ++s)
        rec(0, {p, s, 0, 0}, bx.IX, oc[s]);
    for (int i : Sorb)
        for (int s = 0; s < 2; ++s)
            rec(0, {i, s, 0, 0}, bx.cre(loc(X, i), s), oP);
    // --- normal A=a†a†, B=a†a (i,j ∈ {p}∪X), base-only (KY09 §III.A): only the canonical half is
    // formed/projected/stored (source X.A/X.B at the SAME key is canonical too); consumers
    // regenerate partners via fetch_A/fetch_B. ---
    for (int gi : orbs)
        for (int gj : orbs)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const bool wantA = gi * 2 + s < gj * 2 + t, wantB = gi * 2 + s <= gj * 2 + t;
                    if (!wantB)
                        continue; // wantA ⊂ wantB
                    const bool ip = (gi == p), jp = (gj == p);
                    if (!ip && !jp) {
                        if (wantA)
                            rec(1, {gi, gj, s, t}, X.A.m.at({gi, gj, s, t}), oI);
                        rec(2, {gi, gj, s, t}, X.B.m.at({gi, gj, s, t}), oI);
                    }
                    else if (ip && !jp) {
                        if (wantA)
                            rec(1, {gi, gj, s, t}, bx.cre(loc(X, gj), t), matmul(oc[s], oP));
                        rec(2, {gi, gj, s, t}, bx.des(loc(X, gj), t), matmul(oc[s], oP));
                    }
                    else if (!ip && jp) {
                        if (wantA)
                            rec(1, {gi, gj, s, t}, bx.cre(loc(X, gi), s), matmul(oP, oc[t]));
                        rec(2, {gi, gj, s, t}, bx.cre(loc(X, gi), s), matmul(oP, oa[t]));
                    }
                    else {
                        if (wantA)
                            rec(1, {gi, gj, s, t}, bx.IX, matmul(oc[s], oc[t]));
                        rec(2, {gi, gj, s, t}, bx.IX, matmul(oc[s], oa[t]));
                    }
                }
}

// SYS dot order (p last): the dot folds the JW block parity via bs_diag_mul_left/right(bx.PX,·) → a
// per-sector-block scalar ±1 in the weight (parBra/parKet). Mirrors build_sys_dotblocks' cre/A/B loops.
void comp_normal_recipe_sys(const RenormBlock& X,
                            int p,
                            const BSBlock& bx,
                            const SiteOperators& so,
                            std::vector<SContrib>& recipe,
                            std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Idot = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    std::vector<int> orbs = Sorb;
    orbs.push_back(p); // sys: X.orbs ∪ {p}
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec =
        [&](int fam, std::array<int, 4> key, const BlockSparseOp& src, const DenseMatrix& D, bool parBra, bool parKet) {
            recipe.push_back({key, dotid(D), &src, 1.0, false, parBra, parKet, fam});
        };
    // --- normal a† (cre): a†_i^X ⊗ I ; P^X ⊗ a†_p ---
    for (int i : Sorb)
        for (int s = 0; s < 2; ++s)
            rec(0, {i, s, 0, 0}, bx.cre(loc(X, i), s), Idot, false, false);
    for (int s = 0; s < 2; ++s)
        rec(0, {p, s, 0, 0}, bx.PX, oc[s], false, false);
    // --- normal A,B, base-only (KY09 §III.A, see the env emitter); bs_diag_mul_right(·,PX)→parKet,
    // bs_diag_mul_left(PX,·)→parBra ---
    for (int gi : orbs)
        for (int gj : orbs)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const bool wantA = gi * 2 + s < gj * 2 + t, wantB = gi * 2 + s <= gj * 2 + t;
                    if (!wantB)
                        continue; // wantA ⊂ wantB
                    const bool ip = (gi == p), jp = (gj == p);
                    if (!ip && !jp) {
                        if (wantA)
                            rec(1, {gi, gj, s, t}, X.A.m.at({gi, gj, s, t}), Idot, false, false);
                        rec(2, {gi, gj, s, t}, X.B.m.at({gi, gj, s, t}), Idot, false, false);
                    }
                    else if (!ip && jp) { // gj=p : diag_mul_right(cre, PX) → parKet
                        if (wantA)
                            rec(1, {gi, gj, s, t}, bx.cre(loc(X, gi), s), oc[t], false, true);
                        rec(2, {gi, gj, s, t}, bx.cre(loc(X, gi), s), oa[t], false, true);
                    }
                    else if (ip && !jp) { // gi=p : diag_mul_left(PX, cre/des) → parBra
                        if (wantA)
                            rec(1, {gi, gj, s, t}, bx.cre(loc(X, gj), t), oc[s], true, false);
                        rec(2, {gi, gj, s, t}, bx.des(loc(X, gj), t), oc[s], true, false);
                    }
                    else { // both p
                        if (wantA)
                            rec(1, {gi, gj, s, t}, bx.IX, matmul(oc[s], oc[t]), false, false);
                        rec(2, {gi, gj, s, t}, bx.IX, matmul(oc[s], oa[t]), false, false);
                    }
                }
}
} // namespace

namespace {
// Mode-A (stored P/Q) grow recipes: the complementary P/Q renormalize RECURSIVELY — own
// P/Q^X_ij ⊗ I plus site-cross terms over the REPLICATED cre/des only (pair-local, so the
// owned-share store split needs no communication; the form-from-A/B shortcut would need the
// FULL A/B). Mirrors the P/Q dot-extension loops of build_{env,sys}_dotblocks term-for-term
// (env order: parity in the dot; sys order: parBra/parKet — all sys cross terms are tr=false,
// so the adds flags map 1:1). Families: P=5, Q=6.
void comp_PQ_recipe_env(const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const BSBlock& bx,
                        const SiteOperators& so,
                        std::vector<SContrib>& recipe,
                        std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const DenseMatrix oI = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](int fam, std::array<int, 4> key, const BlockSparseOp& src, const DenseMatrix& D, double w) {
        recipe.push_back({key, dotid(D), &src, w, false, false, false, fam});
    };
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const std::array<int, 4> k{i, j, s, t};
                    if (i * 2 + s < j * 2 + t) { // canonical P
                        rec(5, k, X.P.m.at(k), oI, 1.0);
                        for (int l : Sorb) { // k=p
                            const double v = ints.v(i, p, j, l, s, t);
                            if (v != 0.0)
                                rec(5, k, bx.des(loc(X, l), t), matmul(oP, oa[s]), 0.5 * v);
                        }
                        for (int kk : Sorb) { // l=p
                            const double v = ints.v(i, kk, j, p, s, t);
                            if (v != 0.0)
                                rec(5, k, bx.des(loc(X, kk), s), matmul(oa[t], oP), 0.5 * v);
                        }
                        const double v = ints.v(i, p, j, p, s, t);
                        if (v != 0.0)
                            rec(5, k, bx.IX, matmul(oa[t], oa[s]), 0.5 * v);
                    }
                    if (i * 2 + s <= j * 2 + t) { // canonical Q
                        rec(6, k, X.Q.m.at(k), oI, 1.0);
                        if (s == t)
                            for (int lam = 0; lam < 2; ++lam) {
                                for (int l : Sorb) { // k=p
                                    const double v = ints.v(i, j, p, l, s, lam);
                                    if (v != 0.0)
                                        rec(6, k, bx.des(loc(X, l), lam), matmul(oc[lam], oP), v);
                                }
                                for (int kk : Sorb) { // l=p
                                    const double v = ints.v(i, j, kk, p, s, lam);
                                    if (v != 0.0)
                                        rec(6, k, bx.cre(loc(X, kk), lam), matmul(oP, oa[lam]), v);
                                }
                                const double vpp = ints.v(i, j, p, p, s, lam);
                                if (vpp != 0.0)
                                    rec(6, k, bx.IX, matmul(oc[lam], oa[lam]), vpp);
                            }
                        for (int l : Sorb) { // exchange k=p
                            const double v = ints.v(i, l, p, j, s, t);
                            if (v != 0.0)
                                rec(6, k, bx.des(loc(X, l), s), matmul(oc[t], oP), -v);
                        }
                        for (int kk : Sorb) { // exchange l=p
                            const double v = ints.v(i, p, kk, j, s, t);
                            if (v != 0.0)
                                rec(6, k, bx.cre(loc(X, kk), t), matmul(oP, oa[s]), -v);
                        }
                        const double v2 = ints.v(i, p, p, j, s, t);
                        if (v2 != 0.0)
                            rec(6, k, bx.IX, matmul(oc[t], oa[s]), -v2);
                    }
                }
}

void comp_PQ_recipe_sys(const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const BSBlock& bx,
                        const SiteOperators& so,
                        std::vector<SContrib>& recipe,
                        std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Idot = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](int fam,
                   std::array<int, 4> key,
                   const BlockSparseOp& src,
                   const DenseMatrix& D,
                   double w,
                   bool parBra,
                   bool parKet) { recipe.push_back({key, dotid(D), &src, w, false, parBra, parKet, fam}); };
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const std::array<int, 4> k{i, j, s, t};
                    if (i * 2 + s < j * 2 + t) { // canonical P
                        rec(5, k, X.P.m.at(k), Idot, 1.0, false, false);
                        for (int gk : Sorb) { // l=p
                            const double v = ints.v(i, gk, j, p, s, t);
                            if (v != 0.0)
                                rec(5, k, bx.des(loc(X, gk), s), oa[t], 0.5 * v, true, false);
                        }
                        for (int gl : Sorb) { // k=p
                            const double v = ints.v(i, p, j, gl, s, t);
                            if (v != 0.0)
                                rec(5, k, bx.des(loc(X, gl), t), oa[s], 0.5 * v, false, true);
                        }
                        const double v = ints.v(i, p, j, p, s, t);
                        if (v != 0.0)
                            rec(5, k, bx.IX, matmul(oa[t], oa[s]), 0.5 * v, false, false);
                    }
                    if (i * 2 + s <= j * 2 + t) { // canonical Q
                        rec(6, k, X.Q.m.at(k), Idot, 1.0, false, false);
                        if (s == t)
                            for (int lam = 0; lam < 2; ++lam) {
                                for (int gl : Sorb) { // k=p
                                    const double v = ints.v(i, j, p, gl, s, lam);
                                    if (v != 0.0)
                                        rec(6, k, bx.des(loc(X, gl), lam), oc[lam], v, true, false);
                                }
                                for (int gk : Sorb) { // l=p
                                    const double v = ints.v(i, j, gk, p, s, lam);
                                    if (v != 0.0)
                                        rec(6, k, bx.cre(loc(X, gk), lam), oa[lam], v, false, true);
                                }
                                const double vpp = ints.v(i, j, p, p, s, lam);
                                if (vpp != 0.0)
                                    rec(6, k, bx.IX, matmul(oc[lam], oa[lam]), vpp, false, false);
                            }
                        for (int gl : Sorb) { // exchange k=p
                            const double v = ints.v(i, gl, p, j, s, t);
                            if (v != 0.0)
                                rec(6, k, bx.des(loc(X, gl), s), oc[t], -v, true, false);
                        }
                        for (int gk : Sorb) { // exchange l=p
                            const double v = ints.v(i, p, gk, j, s, t);
                            if (v != 0.0)
                                rec(6, k, bx.cre(loc(X, gk), t), oa[s], -v, false, true);
                        }
                        const double v2 = ints.v(i, p, p, j, s, t);
                        if (v2 != 0.0)
                            rec(6, k, bx.IX, matmul(oc[t], oa[s]), -v2, false, false);
                    }
                }
}

} // namespace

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
    if (mpi.size <= 1)
        return;
    std::unordered_map<const BlockSparseOp*, int> owner;
    for (const auto& kv : X.A.m)
        owner.emplace(&kv.second, qops_pair_owner(kv.first[0] * 2 + kv.first[2], kv.first[1] * 2 + kv.first[3]));
    for (const auto& kv : X.B.m)
        owner.emplace(&kv.second, qops_pair_owner(kv.first[0] * 2 + kv.first[2], kv.first[1] * 2 + kv.first[3]));
    // Single-orbital and S sources carry the store-distribution key (orbital, spin): assigning
    // their contributions to that owner means every rank reads only stores it owns — the
    // precondition for dropping the foreign replicas. (Truly replicated sources — H, IX, PX, the
    // site dots — miss this map and fall to rank 0 below; they are cheap and stay replicated.)
    for (std::size_t a = 0; a < X.e.orbs.size(); ++a)
        for (int s = 0; s < 2; ++s) {
            const int ow = qops_s_term_owner(X.e.orbs[a], s);
            if (a < X.cre.size())
                owner.emplace(&X.cre[a][s], ow);
            if (a < X.des.size())
                owner.emplace(&X.des[a][s], ow);
        }
    for (const auto& kv : X.S.m)
        owner.emplace(&kv.second, qops_s_term_owner(kv.first[0], kv.first[1]));
    std::vector<SContrib> kept;
    kept.reserve(recipe.size());
    for (SContrib c : recipe) {
        if (c.family == 3 || c.family == 4) {
            const auto it = owner.find(c.src);
            const int ow = it != owner.end() ? it->second : 0; // replicated source → rank 0
            if (ow != mpi.rank) {
                if (!zero_weight)
                    continue; // DROP (grow: the projection uniformizes the structure)
                c.w = 0.0;    // KEEP as zero (matvec: unprojected S needs rank-uniform structure → flat merge)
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
    const RenormBlock& X,
    int p,
    const Integrals& ints,
    const std::vector<int>& externals,
    const BlockC& C,
    GpuBondCtx* ab_ctx,
    std::map<std::array<int, 7>, std::size_t>* ab_layout,
    const GpuBondCtx* src_ctx,
    bool ab_offload,
    ShDevice* shd) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots; // shared across families (each comp_*_recipe dedups dots into it)
    {
        CProfScope _r("grow/recipe");
        comp_normal_recipe_sys(X, p, bx, so, recipe, dots);             // cre/A/B (families 0/1/2)
        comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots); // S (family 3)
        comp_H_recipe_sys(X, p, ints, bx, so, recipe, dots);            // H (family 4)
        if (qops_cfg().pq_stored) // mode A: recursive P/Q renormalization (families 5/6)
            comp_PQ_recipe_sys(X, p, ints, externals, bx, so, recipe, dots);
        filter_sh_recipe(recipe, X);
    } // multi-rank: partial S/H (owned contributions only)
    gpu_bs_release_matvec_buffers(); // matvec done for this bond → free its pool so the grow reuses the VRAM
    return form_and_project_facs_gpu(recipe, dots, bx.secs, C, ab_ctx, ab_layout, src_ctx, ab_offload, shd);
}
std::map<std::array<int, 5>, BlockSparseOp> form_project_all_env_gpu(
    const RenormBlock& X,
    int p,
    const Integrals& ints,
    const std::vector<int>& externals,
    const BlockC& C,
    GpuBondCtx* ab_ctx,
    std::map<std::array<int, 7>, std::size_t>* ab_layout,
    const GpuBondCtx* src_ctx,
    bool ab_offload,
    ShDevice* shd) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _r("grow/recipe");
        comp_normal_recipe_env(X, p, bx, so, recipe, dots);             // cre/A/B (families 0/1/2)
        comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots); // S (family 3)
        comp_H_recipe_env(X, p, ints, bx, so, recipe, dots);            // H (family 4)
        if (qops_cfg().pq_stored) // mode A: recursive P/Q renormalization (families 5/6)
            comp_PQ_recipe_env(X, p, ints, externals, bx, so, recipe, dots);
        filter_sh_recipe(recipe, X);
    } // multi-rank: partial S/H (owned contributions only)
    gpu_bs_release_matvec_buffers(); // matvec done for this bond → free its pool so the grow reuses the VRAM
    return form_and_project_facs_gpu(recipe, dots, bx.secs, C, ab_ctx, ab_layout, src_ctx, ab_offload, shd);
}

} // namespace dmrg
