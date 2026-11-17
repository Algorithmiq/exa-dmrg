// CompBatched — GPU plan build and device glue: make_gpu_comp_plan_bs (the packed
// block-sparse GEMM plan with operator dedup, U/V chunking and device-forming wiring),
// the lazy per-bond executor build (ensure_gpu_bs) and the device-Davidson entry.
// The CPU executor family (the bit-exact reference) lives in comp.cpp.
#include "qops/comp.hpp"
#include "qops/coupled.hpp" // dot_pair / n_dot_states — the centre-site index space

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <cmath>
#include "common/cprof.hpp"   // prof_level (deep-debug prints)
#include "common/rssmark.hpp" // RSS peak marks (memory attribution of the fh+plan transient)
#include "comp_internal.hpp"
#include "qops/bsprof.hpp"

#include "qops/config.hpp"    // qops_cfg — plan/chunking tuning knobs
#include "qops/cuda_gemm.hpp" // gpu_res_release_buffers (free the grow pool before the matvec build)
#include "qops/mpi.hpp"       // collective device-path vote (davidson_bs_gpu)

namespace dmrg {

namespace {
// Set while an executor that did not fit the device is planned again (davidson_bs_gpu): the plan
// forms the comp set on the fly and sizes U/V from the VRAM actually free.
bool g_plan_tight = false;
void qops_plan_tight(bool on) {
    g_plan_tight = on;
}
} // namespace

void CompBatched::set_use_gpu(bool on) {
    use_gpu_ = on;
    if (!on) {
        gpu_bs_.reset();
        bsplan_.reset();
    }
}

// Lazy per-bond device build (plan + GpuCompBs executor + fh release) — shared by apply_bs and
// the device Davidson (davidson_bs_gpu), whichever runs first.
void CompBatched::ensure_gpu_plan() const {
    if (bsplan_)
        return;
    const bool prof = bsprof_on();
    gpu_res_release_buffers(); // grow done for the prev bond → free its pool so the matvec reuses VRAM
    const double tb = prof ? bsprof_now() : 0.0;
    bsplan_ = std::make_unique<GpuCompBsPlan>(make_gpu_comp_plan_bs());
    if (prof)
        bsprof_add(BsPhase::PlanEnum, bsprof_now() - tb);
}

void CompBatched::ensure_gpu_bs() const {
    if (gpu_bs_)
        return;
    RssPhase _ph("mvplan"); // the fh + plan-descriptor + upload-staging transient, by name
    const bool prof = bsprof_on();
    ensure_gpu_plan();
    // RSS peak candidate: fh (h.sys/env, the dot-extended matvec ops) AND the just-built O(nterm)
    // plan descriptors (g1/g2/red) are BOTH live here. Mark before the upload+free so the memory
    // summary can attribute it.
    if (prof)
        rss_mark();
    gpu_bs_ = std::make_unique<GpuCompBs>(*bsplan_, op_ctx_); // ctor self-times CtorAlloc/CtorGroup;
                                                              // op_ctx_ → resident sys/env ops
    if (prof)
        rss_mark(); // + the device upload staging, still fh+plan live
    // The GpuCompBs ctor has uploaded the whole plan to the device; the heavy host descriptor
    // vectors (~O(nterm)) are now dead weight, but bsplan_ is held for the bond's Davidson
    // iterations — free everything pack_psi/unpack_sig don't need (they only read
    // total_psi/sig + psi_blk/sig_blk), so the held host footprint is O(blocks).
    bsplan_->release_build_arrays();
    // fh-streaming: the OPERATOR BLOCK DATA — h.sys/h.env DotOps, the Quad/Term lists — is the
    // tens-of-GB per-bond fh transient, and the plan's op_data only pointed INTO it. d_op now
    // holds a device copy, and the rest of this bond (Davidson loop + decimate + grow, the
    // RSS-peak phases) never touches the host operators again: pack/unpack use only
    // h.sysSecs/envSecs/target (kept). Release it now so fh doesn't sit resident through those
    // phases. (GPU path only — the CPU apply_bs branch still reads h.sys/env, but it is not
    // taken when use_gpu_ is set.)
    h.sys = SysDotOps{};
    h.env = EnvDotOps{};
    h.mu = {};
    terms = {};
    terms.shrink_to_fit();
    h.comp_forms = {}; // comp-op forming recipe + derived sources: consumed by the ctor (formed
    h.comp_src = {};
    h.comp_src.shrink_to_fit(); // into d_op) → dead weight now, free with fh
    if (prof)
        rss_mark(); // fh + plan descriptors freed → steady-state RSS
}

// Device-Davidson subspace cap (QopsConfig::dav_maxdim, floor 8). The U/V budget reserve and
// davidson_bs_gpu must agree on the same value — they do, since the config is fixed for the
// whole run. gpu_davidson_ground grows V/W lazily toward the cap, so lowering the knob shrinks
// both the reserve and the peak.
static int dav_maxdim_cfg() {
    const int m = qops_cfg().dav_maxdim;
    return m < 8 ? 8 : m;
}

// Device-resident Davidson entry: pack the diagonal + guess once, run the whole Krylov loop on
// the GPU (gpu_davidson_ground), unpack the converged vector. Returns NaN when the device path
// is unavailable (no GPU mode, kill switch, VRAM too tight, any CUDA error) — the caller falls
// back to the host davidson_ground_bs.
double CompBatched::davidson_bs_gpu(const DotBlockVec& diag,
                                    DotBlockVec& psi,
                                    int max_it,
                                    double rtol,
                                    bool diag_partial) const {
    // Collective path decision: the device loop contains per-iteration collectives, so EVERY
    // rank must take the same branch. A rank that cannot run the device path (CPU mode, kill
    // switch, setup/VRAM failure) vetoes it for all ranks — they fall back to the host loop
    // together (where each rank's apply_bs still uses its own best executor).
    int ok = (use_gpu_ && !qops_cfg().host_davidson) ? 1 : 0;
    // A streamed cre/des region is read once, by a resident forming. Every rank plans first; one
    // rolling plan anywhere turns the layout into the whole region, and the plans are made again
    // against it.
    if (qops_cd_stream_active()) {
        int full = 0;
        if (ok) {
            try {
                ensure_gpu_plan();
                full = bsplan_->form_resident ? 0 : 1;
            }
            catch (const std::exception&) {
                full = 1;
                bsplan_.reset();
            }
        }
        qops_allreduce_max(full);
        if (full) {
            bsplan_.reset();
            if (GpuBondCtx* cd = qops_cd_ctx_get())
                qops_cd_stream_full(*cd);
            else
                qops_cd_stream_end();
        }
    }
    bool build_failed = false;
    if (ok) {
        // A rank whose executor does not fit the device builds it once more with the tight plan:
        // rolling forming and U/V sized from the VRAM actually free. Plan and executor
        // construction run no collectives, so only the failing ranks repeat them.
        for (int attempt = 0; attempt < 2; ++attempt) {
            try {
                qops_plan_tight(attempt > 0);
                ensure_gpu_bs();
                qops_plan_tight(false);
                if (bsplan_->total_psi <= 0 || bsplan_->total_sig != bsplan_->total_psi)
                    ok = 0;
                break;
            }
            catch (const std::exception& ex) {
                qops_plan_tight(false);
                const bool oom = std::strstr(ex.what(), "out of memory") != nullptr;
                if (attempt == 0 && oom) {
                    std::fprintf(stderr,
                                 "[davidson-gpu] rank %d executor does not fit the device (%s), rebuilding it with "
                                 "rolling forming\n",
                                 qops_mpi().rank,
                                 ex.what());
                    gpu_bs_.reset();
                    bsplan_.reset();
                    gpu_bs_release_matvec_buffers();
                    continue;
                }
                std::fprintf(stderr, "[davidson-gpu] rank %d host fallback: %s\n", qops_mpi().rank, ex.what());
                ok = 0;
                build_failed = true;
                break;
            }
        }
    }
    // One vote carries both outcomes: 2 = device path on this rank, 1 = host path with a usable
    // executor, 0 = the executor could not be built here.
    int vote = ok ? 2 : (build_failed ? 0 : 1);
    qops_allreduce_min(vote);
    ok = vote == 2 ? 1 : 0;
    // A rank without an executor runs the host matvec, which needs host cre/des values; device-
    // hydrated cre/des have none, so every rank stops here together.
    if (vote == 0 && qops_cd_device_mode())
        throw std::runtime_error("the matvec executor does not fit the device on some rank and the cre/des live on "
                                 "the device only, so the host matvec cannot run");
    // The executors read the streamed region now, slice by slice (collective: every rank runs the
    // slices, with or without an executor).
    if (qops_cd_stream_active())
        qops_cd_stream_run(static_cast<std::size_t>(std::max(1L, qops_cfg().cd_stream_slice)),
                           [this](const double* dev, std::size_t lo, std::size_t hi) {
                               if (gpu_bs_)
                                   gpu_bs_->stream_slice(dev, lo, hi);
                           });
    if (!ok) {
        // The host loop follows on every rank. A rank whose executor could not be built still holds
        // its host operators (they are released only after a successful build), so it runs the host
        // matvec instead of retrying the build inside the loop.
        if (build_failed) {
            host_matvec_ = true;
            gpu_bs_.reset();
            bsplan_.reset();
        }
        return std::numeric_limits<double>::quiet_NaN();
    }
    try {
        const int n = bsplan_->total_psi;
        std::vector<double> pdiag = pack_psi(*bsplan_, diag);
        std::vector<double> ppsi = pack_psi(*bsplan_, psi);
        const double e =
            gpu_davidson_ground(*gpu_bs_, n, pdiag.data(), ppsi.data(), max_it, dav_maxdim_cfg(), rtol, diag_partial);
        psi = unpack_sig(*bsplan_, ppsi);
        return e;
    }
    catch (const GpuDavidsonFallback& ex) {
        // Thrown COLLECTIVELY (all ranks together, before any per-iteration collective) — a
        // synchronized fall-back to the host loop.
        // Device-hydrated cre/des have NO host values — the host loop would read stubs and
        // silently corrupt σ. Fail loud with the way out instead.
        if (qops_cd_device_mode())
            throw std::runtime_error(std::string("gpu davidson fallback with device-resident cre/des (") + ex.what()
                                     + ") — rerun with DMRG_QOPS_CD_DEVICE=0 or free VRAM");
        std::fprintf(stderr, "[davidson-gpu] rank %d host fallback: %s\n", qops_mpi().rank, ex.what());
        return std::numeric_limits<double>::quiet_NaN();
    }
    catch (const std::exception& ex) {
        std::fprintf(stderr, "[davidson-gpu] rank %d host fallback: %s\n", qops_mpi().rank, ex.what());
        // Mid-loop failure: with multiple ranks the others are inside the collective sequence —
        // a rank-local fallback would deadlock them. Propagate instead (fatal under MPI).
        if (qops_mpi().size > 1)
            throw;
        return std::numeric_limits<double>::quiet_NaN();
    }
}

namespace {

// Content hash for the operator-block dedup: FNV-1a over ~64 evenly-spaced doubles + the size —
// NOT the whole block (a full-block scan would be O(block) per operator and dominate the
// sequential plan merge). A hash collision is still fully verified by a memcmp at the caller
// (bit-identical dedup preserved); the sampling only risks a few extra memcmps (rare — distinct
// operator blocks almost always differ in the 64-point sample). Small blocks (n<64) hash in full.
std::uint64_t content_hash(const double* d, int n) {
    std::uint64_t h = 1469598103934665603ull ^ static_cast<std::uint64_t>(n);
    const auto* u = reinterpret_cast<const std::uint64_t*>(d);
    const int S = n < 64 ? n : 64;
    for (int i = 0; i < S; ++i) {
        const int idx = static_cast<int>(static_cast<long>(i) * n / S);
        h = (h ^ u[idx]) * 1099511628211ull;
    }
    return h;
}

// U/V + forming budget policy for one bond's plan. All device-memory decisions live here:
//  - form_resident: keep the FORMED comp-op set resident in d_op (one forming pass per bond,
//    in the ctor) whenever it fits the card next to everything else; ROLL through a bounded
//    window (re-formed per chunk in every apply — the paper's "form intermediates" step) only
//    when residency would not fit, which is exactly where the window buys bond dimension.
//    Rolling trades forming-kernel time for VRAM, so it must never be the default when the
//    resident set fits. DMRG_COMP_FORM_RESIDENT=1/0 forces either mode.
//  - window_budget: the rolling window cap (doubles); DMRG_COMP_FORM_CHUNK overrides.
//  - uv_budget: per-chunk cap of the REUSED U/V stage buffers (doubles per buffer), so VRAM is
//    ~budget-bound independent of nterm. Priority: (1) the caller's set_chunk_budget override —
//    explicit and deterministic, the right choice for multi-process/HPC runs; (2) the
//    DMRG_COMP_GPU_CHUNK env var; (3) the ADAPTIVE default — reserve d_op + Ψ/σ + the Davidson
//    V/W columns out of free VRAM and split the remainder between U/V, so the buffers fill the
//    card without crowding out d_op (the ctor makes the final plain-vs-managed call);
//    (4) a fixed 16M floor when no device info is available (CPU replay, no-CUDA build, tests).
struct PlanBudget {
    long uv_budget;
    bool form_resident;
    long window_budget;
    std::size_t up_doubles = 0;  // distinct UPLOADED operator doubles (for the persist budget)
    std::size_t dav_reserve = 0; // Davidson V/W reserve in doubles (for the persist budget)
};
PlanBudget choose_plan_budget(const GpuCompBsPlan& p,
                              const std::vector<CompBatched::Term>& terms,
                              int t_lo,
                              int t_hi,
                              const CompH& h,
                              bool want_device_davidson,
                              int dav_maxdim,
                              long chunk_budget_override,
                              const GpuBondCtx* op_ctx) {
    // Distinct-operator storage split into what the executor puts into its d_op pool — the
    // UPLOADED stored blocks and, above one rank, the copies of cre/des-region hits — vs the
    // FORMED comp-ops (velems: compact shells occupy their FULL block, on whichever side they
    // live). A block the executor REFERENCES in a resident device set (the bond's context chain,
    // the A/B region, the cre/des region at one rank) costs no d_op: those sets are already in the
    // driver's resident ledger (gpu_bs_external_resident_bytes) and must not count twice. Feeds both
    // the resident-vs-rolling decision and the adaptive U/V reserve. Only this rank's term slice
    // [t_lo, t_hi) counts — the plan uploads/forms only the operators its own terms reference.
    // cre/des-region hits are copied into d_op only when the region is handed to the Davidson
    // (one copy per region block — a des key shares its cre slot); cd_doubles holds them apart.
    std::size_t up_doubles = 0, formed_doubles = 0, ref_doubles = 0, cd_doubles = 0;
    bool ab_used = false; // an operand or a forming source lives in the A/B region
    {
        std::unordered_map<const BlockSparseOp*, char> seen;
        std::unordered_set<const double*> cd_seen;
        auto formed_op = [&](const BlockSparseOp* O) {
            return O->nblocks() && h.comp_forms.count(O->blk[0].data().data()) != 0;
        };
        auto count = [&](const BlockSparseOp* O) {
            if (formed_op(O)) {
                formed_doubles += O->velems();
                return;
            }
            for (int x = 0; x < O->nblocks(); ++x) {
                const double* ptr = O->blk[static_cast<std::size_t>(x)].data().data();
                const std::size_t n = static_cast<std::size_t>(O->brows(x)) * O->bcols(x);
                if (const double* slot = qops_cd_lookup(ptr)) {
                    if (cd_seen.insert(slot).second)
                        cd_doubles += n;
                    continue;
                }
                std::size_t so = 0;
                if (qops_cd_stream_slot(ptr, &so, nullptr, nullptr)) {
                    // the slot's offset in the streamed layout stands in for its device address
                    if (cd_seen.insert(reinterpret_cast<const double*>(so + 1)).second)
                        cd_doubles += n;
                    continue;
                }
                const bool in_ab = qops_ab_lookup(ptr) != nullptr;
                ab_used = ab_used || in_ab;
                const bool referenced = (op_ctx && op_ctx->has(ptr)) || in_ab;
                (referenced ? ref_doubles : up_doubles) += n;
            }
        };
        for (int t = t_lo; t < t_hi; ++t) {
            const CompBatched::Term& tm = terms[t];
            if (tm.OR && seen.emplace(tm.OR, 0).second)
                count(tm.OR);
            if (tm.OL && seen.emplace(tm.OL, 0).second)
                count(tm.OL);
        }
    }
    // Davidson reserve: the device Davidson holds V/W (2 × maxdim × n) NEXT to d_op + U/V.
    // Without it the adaptive budget hands all remaining VRAM to U/V and gpu_davidson_ground
    // falls back to the host at exactly the most expensive bonds.
    // Reserved for a WORKING subspace, not the full cap: dav_maxdim (40) at plan time put a
    // ~2*40*psi hole into the residency arithmetic and flipped form_res to rolling at exactly
    // the expensive bonds — the per-apply re-forming that dominated the matvec. The runtime
    // Davidson clamps its subspace to the real free VRAM (and releases the cre/des region first
    // when even the minimum does not fit), so the plan only needs room for the subspace it will
    // actually get.
    const int dav_rsv_dim = qops_cfg().dav_reserve_dim > 0   ? std::min(dav_maxdim, qops_cfg().dav_reserve_dim)
                            : qops_cfg().dav_reserve_dim < 0 ? std::min(dav_maxdim, kDavMinSubspace)
                                                             : dav_maxdim;
    // Exactly what gpu_davidson_ground's fit rule demands for dav_rsv_dim (one shared formula:
    // sliced V/W + work vectors + the full pair the matvec needs + the library margin).
    const std::size_t dav_reserve =
        want_device_davidson ? dav_working_bytes(dav_rsv_dim, p.total_psi, qops_mpi().size) / sizeof(double) : 0;
    // Rolling window budget (doubles).
    long fb = 128L << 20;
    if (qops_cfg().form_chunk_doubles > 0)
        fb = qops_cfg().form_chunk_doubles;
    // The A/B region's fate, as the executor will decide it (same rule): released before the
    // solve when nothing of this plan lives there — then it leaves the resident ledger now, so the
    // budget below hands its VRAM to U/V and the formed set.
    if (!ab_used)
        for (const auto& kv : h.comp_forms) {
            for (const CompFormRed& r : kv.second)
                if (qops_ab_lookup(r.src)) {
                    ab_used = true;
                    break;
                }
            if (ab_used)
                break;
        }
    if (!ab_used && qops_cfg().ab_release != 0)
        if (const std::size_t ab = qops_ab_region_bytes()) {
            const std::size_t ext = gpu_bs_external_resident_bytes();
            gpu_bs_set_external_resident_bytes(ext > ab ? ext - ab : 0);
        }
    // The grow source the executor parks for the solve when nothing of this plan lives in it and the
    // host can hold it leaves the ledger the same way; the decision is recorded for the executor.
    qops_park_plan(false);
    // The host-room test reads the node topology, whose first query is collective: query it here,
    // on every rank, before any rank-dependent condition decides who asks.
    if (qops_cfg().stash_park != 0)
        (void)qops_node_local_size();
    if (GpuBondCtx* st = qops_park_stash_get();
        st && qops_cfg().stash_park != 0 && st->resident_bytes() > 0 && qops_park_fits(st->resident_bytes())) {
        bool used = false;
        for (int t = t_lo; t < t_hi && !used; ++t)
            for (const BlockSparseOp* O : {terms[t].OL, terms[t].OR})
                if (O)
                    for (int x = 0; x < O->nblocks() && !used; ++x)
                        used = st->has_own(O->blk[static_cast<std::size_t>(x)].data().data());
        for (const auto& kv : h.comp_forms) {
            if (used)
                break;
            for (const CompFormRed& r : kv.second)
                if (st->has_own(r.src)) {
                    used = true;
                    break;
                }
        }
        if (!used) {
            const std::size_t sb = st->resident_bytes(), ext = gpu_bs_external_resident_bytes();
            gpu_bs_set_external_resident_bytes(ext > sb ? ext - sb : 0);
            qops_park_plan(true);
        }
    }
    // The cre/des region's fate, as the executor will decide it (same rule): released by policy
    // (forced, or a large slice of the card) — then its hits are d_op copies and the driver's
    // ledger already excludes the region — or kept, its hits referenced in place.
    const std::size_t cd_rb = qops_mpi().size > 1 && qops_cfg().cd_release != 0 ? qops_cd_region_bytes() : 0;
    // A streamed region gives its term operands d_op copies, like a released one.
    const bool cd_policy_release =
        (cd_rb && (qops_cfg().cd_release == 1 || cd_rb * 8 >= gpu_total_vram_bytes())) || qops_cd_stream_active();
    if (cd_policy_release)
        up_doubles += cd_doubles;
    else
        ref_doubles += cd_doubles;
    // Resident-vs-rolling decision (see the struct comment).
    bool form_res = true;
    if (!h.comp_forms.empty()) {
        const std::size_t cf = gpu_bs_clean_free_bytes();
        const std::size_t fixed_b = (up_doubles + formed_doubles + dav_reserve + static_cast<std::size_t>(p.total_psi)
                                     + p.total_sig + 2ul * (16u << 20))
                                        * sizeof(double)
                                    + gpu_bs_external_resident_bytes();
        form_res = cf == 0 || fixed_b + cf / 8 <= cf; // 12.5% margin; no device info → resident
        const bool fit_res = form_res;
        // The solve window's cre/des region is releasable (the ctor copies its few region
        // operands into d_op and the grow re-hydrates its side): when residency fails by no more
        // than the region's size, arm the release and plan RESIDENT — rolling mode re-forms the
        // whole comp set every Davidson iteration, which costs far more than one extra
        // half-hydration per bond.
        bool armed_cd = false;
        if (!form_res && cd_rb && !cd_policy_release) {
            // released, the region's hits become d_op copies
            const std::size_t rb = cd_rb, copies = cd_doubles * sizeof(double);
            if (fixed_b + copies + (cf + rb) / 8 <= cf + rb) {
                gpu_bs_cd_release_arm();
                form_res = true;
                armed_cd = true;
                up_doubles += cd_doubles;
                ref_doubles -= cd_doubles;
                // The region will be gone before U/V allocate, so drop it from the ledger the
                // budget below reads — otherwise the freed VRAM stays idle for this bond.
                const std::size_t ext = gpu_bs_external_resident_bytes();
                gpu_bs_set_external_resident_bytes(ext > rb ? ext - rb : 0);
            }
        }
        if (qops_cfg().form_resident >= 0)
            form_res = qops_cfg().form_resident != 0;
        if (g_plan_tight)
            form_res = false;
        // Reported AFTER every step that can change it — the fit, the cre/des arming and the
        // config override — so the line always names the residency the bond actually runs with.
        if (prof_level() >= 3 && qops_mpi().rank == 0)
            std::fprintf(stderr,
                         "    [plan] form_res=%d%s%s · fixed %.1f GB (up %.1f · formed %.1f · dav %.1f "
                         "· psi %.1f) vs cf %.1f GB · %.1f GB referenced in resident sets\n",
                         form_res ? 1 : 0,
                         armed_cd ? " (cd-release armed)" : "",
                         (qops_cfg().form_resident >= 0 && form_res != fit_res) ? " (forced)" : "",
                         fixed_b / 1e9,
                         up_doubles * 8 / 1e9,
                         formed_doubles * 8 / 1e9,
                         dav_reserve * 8 / 1e9,
                         (static_cast<std::size_t>(p.total_psi) + p.total_sig) * 8 / 1e9,
                         cf / 1e9,
                         ref_doubles * 8 / 1e9);
    }
    // U/V chunk budget.
    long budget = 16L << 20;
    if (chunk_budget_override > 0) {
        budget = chunk_budget_override; // (1) explicit caller override (set_chunk_budget)
    }
    else if (qops_cfg().gpu_chunk_doubles > 0) {
        budget = qops_cfg().gpu_chunk_doubles; // (2) config (env) override
    }
    else {
        // (3) adaptive default. Reserve what the ctor will put on the device — the uploaded
        // stored blocks + (resident formed set | rolling window) — so U/V fills the REST of
        // the card without crowding d_op.
        const std::size_t op_doubles = up_doubles + (form_res ? formed_doubles : static_cast<std::size_t>(fb));
        // Reserve the LARGER of this bond's d_op and the grow-only d_op pool slot (the running
        // max over bonds/sweeps): the retained pool slot holds the biggest d_op seen so far, so
        // the U/V budget must leave room for THAT, not just this bond — else a small-d_op bond
        // hands out big U/V that, together with the retained slot, overruns VRAM.
        const std::size_t op_reserve = std::max(op_doubles, gpu_bs_dop_slot_doubles());
        // Plus the resident buffers outside the pool (the driver's ledger): they hold their VRAM
        // through the solve, so the U/V budget must be carved from what is left after them.
        const std::size_t reserve = op_reserve + dav_reserve + static_cast<std::size_t>(p.total_psi) + p.total_sig
                                    + gpu_bs_external_resident_bytes() / sizeof(double);
        const std::size_t adaptive = gpu_adaptive_uv_budget_doubles(reserve);
        if (adaptive > 16UL << 20)
            budget = static_cast<long>(adaptive); // only ever RAISE above the floor
    }
    // Tight plan (an executor that did not fit): size U/V from the VRAM actually free now, after
    // the failed attempt's buffers were released, instead of from the clean-free bookkeeping.
    if (g_plan_tight) {
        const std::size_t op_doubles = up_doubles + static_cast<std::size_t>(fb);
        const std::size_t need =
            (op_doubles + dav_reserve + static_cast<std::size_t>(p.total_psi) + p.total_sig) * sizeof(double)
            + (std::size_t{2} << 30);
        const std::size_t freeB = gpu_free_vram_bytes();
        const long fit = freeB > need ? static_cast<long>((freeB - need) / 2 / sizeof(double)) : 0;
        budget = std::max(16L << 20, std::min(budget, fit));
        if (qops_mpi().rank == 0 || prof_level() >= 2)
            std::fprintf(stderr,
                         "    [plan] rank %d tight: rolling forming, U/V %.2f GB per buffer (free %.1f GB)\n",
                         qops_mpi().rank,
                         budget * 8 / 1e9,
                         freeB / 1e9);
    }
    // INT-SAFETY CLAMP (applies to all three budget sources): uoff/voff, total_U/total_V and the
    // g1/g2 u_off/v_off descriptors are all 32-bit, so one chunk's buffer must stay below 2^31
    // doubles — cap at 1<<30 doubles (8.6 GB/buffer), more than any bond needs. Full 64-bit
    // offsets would only be needed once a single op_tot exceeds INT_MAX.
    constexpr long kMaxChunkDoubles = 1L << 30;
    const bool budget_clamped = budget > kMaxChunkDoubles;
    if (budget_clamped)
        budget = kMaxChunkDoubles;
    if (prof_level() >= 3 && qops_mpi().rank == 0)
        std::fprintf(stderr,
                     "    [plan] U/V budget %.2f GB per buffer%s · psi %.2f GB\n",
                     budget * 8 / 1e9,
                     budget_clamped ? " (offset-clamped)" : "",
                     static_cast<std::size_t>(p.total_psi) * 8 / 1e9);
    // Ping-pong budgets (mv_overlap): the apply runs TWO buffer sets so chunk k's zeta
    // reduction — and in rolling mode chunk k+1's window FORMING — overlap the other chunk's
    // GEMMs; half the budget each keeps every pair at the single-buffer footprint. The floors stop tiny
    // budgets from halving into launch-bound chunks.
    if (qops_cfg().mv_overlap != 0 && budget > (32L << 20))
        budget /= 2;
    if (qops_cfg().mv_overlap != 0 && !form_res && fb > (32L << 20))
        fb /= 2;
    return {budget, form_res, fb, up_doubles, dav_reserve};
}

// Device-forming wiring: op_data blocks that are comp-op OUTPUTS (in h.comp_forms) are marked
// FORMED (GpuCompBs builds them IN d_op from the stored ops) instead of uploaded. Each forming
// input goes through the dedup state, so inputs that are ALREADY matvec operators (X.A/B) dedup
// (no re-upload) — only the comp-op-specific inputs are appended, and the comp-op OUTPUT upload
// is replaced by a device reduction. In ROLLING mode the per-chunk forming entries (cform) are
// sliced out of p.form afterwards, resolved to window offsets.
void wire_device_forming(GpuCompBsPlan& p,
                         const CompH& h,
                         std::unordered_map<const double*, int>& opidx,
                         std::unordered_map<std::uint64_t, std::vector<int>>& ophash,
                         long persist_budget_doubles,
                         const GpuBondCtx* src_ctx) {
    const int n0 = static_cast<int>(p.op_data.size());
    p.op_formed.assign(n0, 0);
    // Pass A: mark EVERY comp-op output block formed FIRST — so a forming source can never dedup
    // onto a formed block (that would make the forming read a block being formed in the same
    // kernel launch).
    for (int i = 0; i < n0; ++i)
        if (h.comp_forms.count(p.op_data[i]))
            p.op_formed[i] = 1;
    // add_src: like the plan's add_op but NEVER resolves a forming input to a FORMED block — the
    // forming must read uploaded data, not a block being written in the same forming pass. A
    // source can alias a formed block via EITHER dedup: content (same bytes) OR ptr (the source
    // is also a matvec operator that content-deduped onto a comp-op output during the plan
    // build, so opidx[src] → the formed id). Both are skipped; src_up caches the chosen uploaded
    // id per source ptr (avoids re-appending duplicates).
    std::unordered_map<const double*, int> src_up;
    auto add_src = [&](const double* ptr, int size) -> int {
        auto sit = src_up.find(ptr);
        if (sit != src_up.end())
            return sit->second;
        auto pit = opidx.find(ptr);
        if (pit != opidx.end() && !p.op_formed[pit->second]) {
            src_up.emplace(ptr, pit->second);
            return pit->second;
        }
        // CTX-RESIDENT source (A/B host-offload): a stub A/B block referenced ONLY as a forming
        // source (never a µ-term operand → not in opidx) has meaningless host bytes — reference
        // its resident device copy instead. Checked BEFORE hashing (the hash would read the stub
        // out of bounds). Mirrors add_op's ctx fast path: never a dedup candidate.
        if ((src_ctx && src_ctx->has(ptr)) || qops_cd_lookup(ptr) || qops_ab_lookup(ptr)
            || qops_cd_stream_slot(ptr, nullptr, nullptr, nullptr)) {
            const int id = static_cast<int>(p.op_data.size());
            p.op_data.push_back(ptr);
            p.op_size.push_back(size);
            p.op_formed.push_back(0);
            src_up.emplace(ptr, id);
            opidx.emplace(ptr, id);
            auto ff = h.op_family.find(ptr);
            if (ff != h.op_family.end())
                p.op_fam[ff->second] += size;
            return id;
        }
        std::vector<int>& bucket = ophash[content_hash(ptr, size)];
        for (int cand : bucket)
            if (!p.op_formed[cand] && p.op_size[cand] == size
                && std::memcmp(p.op_data[cand], ptr, static_cast<std::size_t>(size) * sizeof(double)) == 0) {
                src_up.emplace(ptr, cand);
                return cand;
            }
        const int id = static_cast<int>(p.op_data.size());
        p.op_data.push_back(ptr);
        p.op_size.push_back(size);
        p.op_formed.push_back(0); // an uploaded forming input
        bucket.push_back(id);
        src_up.emplace(ptr, id);
        auto ff = h.op_family.find(ptr);
        if (ff != h.op_family.end())
            p.op_fam[ff->second] += size;
        return id;
    };
    // Pass B: emit each formed block's reductions (sources uploaded via add_src). Record each
    // formed op's contiguous [lo,hi) range in p.form for the per-chunk slicing below.
    std::unordered_map<int, std::pair<int, int>> frange;
    for (int i = 0; i < n0; ++i) {
        if (!p.op_formed[i])
            continue;
        const int lo = static_cast<int>(p.form.size());
        for (const CompFormRed& r : h.comp_forms.at(p.op_data[i]))
            p.form.push_back({i, add_src(r.src, r.rows * r.cols), r.w, r.transpose, r.rows, r.cols});
        frange.emplace(i, std::make_pair(lo, static_cast<int>(p.form.size())));
    }
    // PARTIAL RESIDENCY (rolling mode): promote the formed blocks with the largest WINDOW
    // footprint (block size × number of chunk windows it appears in — exactly the bytes the
    // executor would otherwise re-form in every apply) to CTOR-FORMED d_op residents
    // (op_formed = 2) until the spare-VRAM budget is exhausted. A promoted block is formed ONCE
    // per bond by the executor ctor instead of once per chunk per apply — without this, the
    // rolling bonds re-form tens of GB per Davidson iteration and the forming kernel dominates
    // the matvec. The remaining blocks stay in the (correspondingly smaller) rolling window.
    // Deterministic: footprint and tie-break are functions of the plan alone.
    if (!p.form_resident && persist_budget_doubles > 0 && !p.cwin_op.empty()) {
        std::unordered_map<int, long> foot; // formed op id → Σ window doubles over all chunks
        for (int op : p.cwin_op)
            foot[op] += p.op_size[op];
        std::vector<std::pair<long, int>> cand;
        cand.reserve(foot.size());
        for (const auto& kv : foot)
            cand.push_back({kv.second, kv.first});
        std::sort(cand.begin(), cand.end(), [](const std::pair<long, int>& a, const std::pair<long, int>& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        long left = persist_budget_doubles;
        for (const auto& c : cand)
            if (p.op_size[c.second] <= left) {
                p.op_formed[c.second] = 2;
                left -= p.op_size[c.second];
            }
        // Rewrite the chunk windows without the promoted blocks (compact offsets).
        std::vector<int> nw_op;
        std::vector<long> nw_off;
        nw_op.reserve(p.cwin_op.size());
        nw_off.reserve(p.cwin_off.size());
        p.window_doubles = 0;
        for (auto& ck : p.chunks) {
            const int lo = static_cast<int>(nw_op.size());
            long w = 0;
            for (int i = ck.w_lo; i < ck.w_hi; ++i) {
                const int op = p.cwin_op[i];
                if (p.op_formed[op] == 2)
                    continue;
                nw_op.push_back(op);
                nw_off.push_back(w);
                w += p.op_size[op];
            }
            ck.w_lo = lo;
            ck.w_hi = static_cast<int>(nw_op.size());
            ck.win_doubles = w;
            p.window_doubles = std::max(p.window_doubles, w);
        }
        p.cwin_op = std::move(nw_op);
        p.cwin_off = std::move(nw_off);
    }
    // Per-chunk forming entries (ROLLING mode only) — each chunk's remaining window blocks
    // resolved to their window offsets. A block used by k chunks is re-formed k times (per apply); term
    // construction clusters a comp-op's terms, so cross-chunk repetition stays bounded.
    // Two-pass parallel build (this per-chunk×window×reduction materialization was the dominant
    // serial cost in forming(recipe) at large K — see local/plan-host-planbuild.md): pass 1 counts
    // each chunk's cform entries → prefix-sum f_lo/f_hi + total (serial, cheap); pass 2 fills each
    // chunk's DISJOINT [f_lo,f_hi) range in parallel. frange is read-only here (concurrent reads
    // safe). Bit-identical: same chunk order, same within-chunk order as the serial append.
    if (!p.form_resident) {
        const int nck = static_cast<int>(p.chunks.size());
        long tot = 0;
        for (int c = 0; c < nck; ++c) {
            GpuCompBsPlan::Chunk& ck = p.chunks[c];
            long cnt = 0;
            for (int w = ck.w_lo; w < ck.w_hi; ++w) {
                const auto it = frange.find(p.cwin_op[w]);
                if (it != frange.end())
                    cnt += it->second.second - it->second.first;
            }
            ck.f_lo = static_cast<int>(tot);
            tot += cnt;
            ck.f_hi = static_cast<int>(tot);
        }
        p.cform.resize(tot);
#pragma omp parallel for schedule(dynamic, 1)
        for (int c = 0; c < nck; ++c) {
            const GpuCompBsPlan::Chunk& ck = p.chunks[c];
            long o = ck.f_lo;
            for (int w = ck.w_lo; w < ck.w_hi; ++w) {
                const auto it = frange.find(p.cwin_op[w]);
                if (it == frange.end())
                    continue; // no contributions → the zeroed window slot IS the value
                for (int j = it->second.first; j < it->second.second; ++j) {
                    const GpuCompBsPlan::Form& f = p.form[j];
                    p.cform[o++] = {p.cwin_off[w], f.src_op, f.w, f.transpose, f.rows, f.cols};
                }
            }
        }
    }
}

} // namespace

GpuCompBsPlan CompBatched::make_gpu_comp_plan_bs() const {
    if (sym_mode() == SymMode::SU2) // same two-stage structure as build(), same reason
        throw std::runtime_error("qops: the device matvec plan " + std::string("is not available in SU(2) mode yet"));
    const std::vector<SecRange>& Ls = h.sysSecs;
    const std::vector<SecRange>& Rs = h.envSecs;
    GpuCompBsPlan p;

    // Global operator-block dedup (called in the sequential merge below). The facs feeding the
    // matvec store their block data as separate COPIES, so distinct fac.block pointers often hold
    // byte-identical operators — a pointer-only dedup would upload each copy to d_op. So dedup by
    // CONTENT too: hash the block doubles (content_hash), and on a hash hit verify with a full
    // memcmp before reusing (no false merge → bit-identical). d_op then holds each distinct
    // operator once.
    std::unordered_map<const double*, int> opidx;               // ptr → id (fast path for repeat pointers)
    std::unordered_map<std::uint64_t, std::vector<int>> ophash; // content hash → candidate ids
    // Block-data-ptr → operator family (0=a 1=A 2=B 3=S 4=P 5=Q 6=H) for the [BSMEM] breakdown.
    // Precomputed in build_comp over the dot-extended sys/env facs AND the relocated-coupling
    // Lb/Rb stored ops (which this method cannot see) — so add_op attributes a relocated block to
    // its true family even when uploaded before its content-dedup partner. See CompH::op_family.
    const std::unordered_map<const double*, signed char>& op_family = h.op_family;
    // hostsz (when the caller knows it, else -1): a SHORT host buffer reaching the hash below is
    // always a missing resident-region resolution — locally the out-of-bounds read lands in
    // mapped heap (silent UB, saved from wrong results only by the memcmp verify), at production
    // block sizes it segfaults. Fail loud instead, naming the defect class.
    auto add_op = [&](const double* ptr, int size, int hostsz) -> int {
        auto it = opidx.find(ptr);
        if (it != opidx.end())
            return it->second;
        // A comp-op OUTPUT block (in comp_forms) gets its value from its forming recipe, keyed by
        // THIS ptr — it must NEVER content-dedup (in either direction). Otherwise, when the facs
        // are built as zero shells (comp_shell), all same-dim comp-op blocks are byte-identical
        // (all zeros) and would collapse to one slot, so only one recipe would fire and every
        // other formed fac would read the wrong value. (Ptr-dedup above stays valid: the same
        // block referenced twice is the same slot.)
        // FAST PATH (checked BEFORE hashing): a formed block never joins a dedup bucket, so do
        // not hash/memcmp its host data at all — the shells are large zero fills; their host
        // bytes are never meaningful. Same for CTX-RESIDENT blocks: their device copy is
        // referenced by ptr in the ctor, so (a) content-dedup onto another block would DROP the
        // ptr from op_data and forfeit the resident reference, and (b) a diag-shell's host bytes
        // are shorter than op_size — the memcmp would read out of bounds.
        if (h.comp_forms.count(ptr) != 0 || (op_ctx_ && op_ctx_->has(ptr)) || qops_cd_lookup(ptr) || qops_ab_lookup(ptr)
            || qops_cd_stream_slot(ptr, nullptr, nullptr, nullptr)) {
            const int id = static_cast<int>(p.op_data.size());
            p.op_data.push_back(ptr);
            p.op_size.push_back(size);
            auto ff = op_family.find(ptr);
            if (ff != op_family.end())
                p.op_fam[ff->second] += size;
            if (qops_cfg().poison_foreign || qops_cfg().nan_check || std::getenv("CD_REG"))
                if (ff != op_family.end())
                    p.op_fam_dbg[ptr] = ff->second;
            opidx.emplace(ptr, id);
            return id; // intentionally NOT in any hash bucket (never a dedup candidate)
        }
        if (hostsz >= 0 && hostsz < size)
            throw std::runtime_error("plan dedup: a stub's host bytes reached the content hash — a resident-region "
                                     "resolution is missing for this operand class");
        std::vector<int>& bucket = ophash[content_hash(ptr, size)];
        for (int cand : bucket)
            if (h.comp_forms.count(p.op_data[cand]) == 0 && p.op_size[cand] == size
                && std::memcmp(p.op_data[cand], ptr, static_cast<std::size_t>(size) * sizeof(double)) == 0) {
                opidx.emplace(ptr, cand); // byte-identical to an already-uploaded op → reuse it
                return cand;
            }
        const int id = static_cast<int>(p.op_data.size());
        p.op_data.push_back(ptr);
        p.op_size.push_back(size);
        auto ff = op_family.find(ptr); // attribute this distinct block to its family
        if (ff != op_family.end())
            p.op_fam[ff->second] += size;
        if (qops_cfg().poison_foreign || qops_cfg().nan_check || std::getenv("CD_REG"))
            if (ff != op_family.end())
                p.op_fam_dbg[ptr] = ff->second;
        opidx.emplace(ptr, id);
        bucket.push_back(id);
        return id;
    };

    // Canonical Ψ/σ layout (DotBlockVec emit order): cc=c1*4+c2, then (li,rj) with allowed QN.
    // coffArr[(cc·nL+li)·nR+rj] = packed offset (−1 if not allowed) for the reduction lookup;
    // cohort[cc] = the canonical input blocks of dot pair cc, so stage 1 iterates ~S blocks per
    // term instead of nL·nR (the dominant plan-enumeration cost at large nterm).
    const int nL = static_cast<int>(Ls.size()), nR = static_cast<int>(Rs.size());
    std::vector<int> coffArr(16 * nL * nR, -1);
    struct Cb {
        int li, rj, off;
    };
    std::array<std::vector<Cb>, 16> cohort;
    int off = 0;
    long long off_wide = 0; // the same sum without wrapping, to catch the packed vector outgrowing
                            // the 32-bit offsets that the plan descriptors and the device
                            // pack/unpack kernels are built on
    for_each_canonical_block(h.target, Ls, Rs, [&](int cc, int li, int rj) {
        coffArr[(cc * nL + li) * nR + rj] = off;
        cohort[cc].push_back({li, rj, off});
        p.psi_blk.push_back({off, Ls[li].len, Rs[rj].len});
        p.sig_blk.push_back({off, Ls[li].len, Rs[rj].len});
        off += Ls[li].len * Rs[rj].len;
        off_wide += static_cast<long long>(Ls[li].len) * Rs[rj].len;
    });
    // A wrap here would corrupt every block offset silently, so it aborts instead. Reaching this
    // means the bond's variational space needs 64-bit offsets throughout the plan and the packing
    // kernels — not a bigger buffer.
    if (off_wide > static_cast<long long>(std::numeric_limits<int>::max()))
        throw std::runtime_error(
            "comp plan: the packed psi/sigma vector needs " + std::to_string(off_wide)
            + " doubles, past the 32-bit offset limit of " + std::to_string(std::numeric_limits<int>::max())
            + " — the plan descriptors and pack/unpack kernels require 64-bit offsets for this bond");
    p.total_psi = p.total_sig = off;

    // Per-term enumeration is independent (each term owns a contiguous U/V range), so it parallelizes:
    // PHASE 1 (OpenMP) builds each term's g1/g2/red with U/V offsets LOCAL to the term, per-term color
    // counting, and a per-term operator dedup (op blocks recorded as local indices). PHASE 2
    // (sequential, cheap) prefix-sums the U/V bases, remaps the local op indices to the global op
    // table, and appends in term order — producing a plan equivalent to the serial build.
    struct TP {
        std::vector<GpuCompBsPlan::G1> g1;
        std::vector<GpuCompBsPlan::G2> g2;
        std::vector<GpuCompBsPlan::Red> red;
        std::vector<const double*> ops; // per-term op blocks; g1.b_op/g2.a_op index into this
        std::vector<int> opsz;
        std::vector<int> ophost; // physical host doubles behind each op ptr (audit: OOB uploads)
        int uloc = 0, vloc = 0;
    };
    // Chunking caps the REUSED U/V device buffers at a doubles budget, so VRAM stays bounded
    // independent of nterm (a flat per-term layout would grow as nterm·M²/S). A term larger than
    // the budget forms its own chunk. All budget policy is in choose_plan_budget above.
    const PlanBudget pb = choose_plan_budget(p,
                                             terms,
                                             t_lo,
                                             t_hi,
                                             h,
                                             use_gpu_ && !qops_cfg().host_davidson,
                                             dav_maxdim_cfg(),
                                             chunk_budget_,
                                             op_ctx_);
    p.form_resident = pb.form_resident;
    const long budget = pb.uv_budget;
    // Rolling-forming window: a chunk also closes when the formed comp-op blocks it references
    // would exceed the window budget (rolling mode only — resident mode never closes on forming
    // and builds no window).
    const long form_budget = pb.form_resident ? std::numeric_limits<long>::max() : pb.window_budget;
    const bool track_window = !pb.form_resident && !h.comp_forms.empty();
    int uoff = 0, voff = 0, g1lo = 0, g2lo = 0, redlo = 0;
    // Running g1/g2/red totals (== p.g1.size() etc. AT batch boundaries). PHASE-2b writes each term's
    // entries at a PRE-COMPUTED offset, so PHASE-2a must track the running totals itself — p.g1 is only
    // grown to g1cnt AFTER 2a computes the batch's offsets — rather than reading the not-yet-grown p.g1.size().
    long g1cnt = 0, g2cnt = 0, redcnt = 0;
    // Per-chunk formed-window state (rolling mode): ptr-keyed dedup + (global op id, window offset).
    long cw = 0;
    std::unordered_set<const double*> cseen;
    std::vector<int> cw_op;
    std::vector<long> cw_off;
    auto close_chunk = [&] {
        GpuCompBsPlan::Chunk ck{g1lo,
                                static_cast<int>(g1cnt),
                                g2lo,
                                static_cast<int>(g2cnt),
                                redlo,
                                static_cast<int>(redcnt)};
        ck.u_used = uoff; // this chunk's actual U/V extents (the executor zeroes only these)
        ck.v_used = voff;
        ck.win_doubles = cw;
        ck.w_lo = static_cast<int>(p.cwin_op.size());
        p.cwin_op.insert(p.cwin_op.end(), cw_op.begin(), cw_op.end());
        p.cwin_off.insert(p.cwin_off.end(), cw_off.begin(), cw_off.end());
        ck.w_hi = static_cast<int>(p.cwin_op.size());
        p.chunks.push_back(ck);
        p.window_doubles = std::max(p.window_doubles, cw);
        g1lo = static_cast<int>(g1cnt);
        g2lo = static_cast<int>(g2cnt);
        redlo = static_cast<int>(redcnt);
        p.total_U = std::max(p.total_U, uoff);
        p.total_V = std::max(p.total_V, voff);
        uoff = voff = 0;
        cw = 0;
        cseen.clear();
        cw_op.clear();
        cw_off.clear();
    };
    // Build the per-term descriptors (TP) in BATCHES rather than all nterm at once: the full tps[]
    // is the largest host transient (O(nterm)) and in the merge it coexists with the persistent
    // p.g1/g2/red — so an all-at-once build would peak at ~tps + plan. Building BATCH terms,
    // merging+freeing them, then the next batch bounds the tps transient to O(BATCH) while leaving
    // the plan (and its chunk layout) byte-identical to the all-at-once build. Each batch is built
    // in parallel (BATCH ≫ threads), the merge is sequential (chunk/op-dedup state carries across
    // batches). The estimate-from-first-batch reserve avoids p.g1/g2/red realloc copy-transients
    // (a realloc near the final size would itself spike the peak, negating the batching win).
    int BATCH = 32768; // terms per build batch
    if (plan_batch_ > 0)
        BATCH = plan_batch_; // explicit override from the caller (set_plan_batch)
    else if (qops_cfg().plan_batch > 0)
        BATCH = qops_cfg().plan_batch; // config (env) override
    const bool dbg_plan = qops_cfg().debug;
    std::size_t tps_peak_b = 0; // peak single-batch tps bytes (the actual transient)
    bool reserved = false;
    // Plan-enumeration sub-split (deep profiling): phase1 = the parallel per-term TP build;
    // phase2a = the SEQUENTIAL merge (chunk placement, op-dedup, offsets); phase2b = the parallel
    // descriptor write; the forming recipe is timed separately below. Separates parallel work
    // that wants more cores from the sequential append that does not scale.
    const bool pprof = bsprof_on();
    double t_p1 = 0, t_p2a = 0, t_p2b = 0;
    // Enumerate ONLY this rank's term slice [t_lo, t_hi): under MPI each rank's plan (and its
    // d_op upload/forming set) covers its own µ-terms — the σ it produces is partial and the
    // driver Allreduces. Single rank ⇒ [0, nterm), byte-identical to the undistributed plan.
    for (int t0 = t_lo; t0 < t_hi; t0 += BATCH) {
        const int t1 = std::min(t0 + BATCH, t_hi);
        std::vector<TP> tps(t1 - t0);
        const double _tp1 = pprof ? bsprof_now() : 0.0;
#pragma omp parallel for schedule(dynamic, 16)
        for (int t = t0; t < t1; ++t) {
            TP& tp = tps[t - t0];
            const Term& tm = terms[t];
            const int cc = dot_pair(tm.c1, tm.c2), ccp = dot_pair(tm.c1p, tm.c2p);
            const bool negIn = tm.odd && !tm.hc;
            std::unordered_map<const double*, int> lop; // per-term op dedup → local index
            // Registers (ptr, VIRTUAL size): for a compact shell the d_op slot must be the
            // full brows×bcols block (the GPU forms the values there); the host holds only the diag.
            auto ladd = [&](const BlockSparseOp& O, int o) -> int {
                const double* ptr = O.blk[o].data().data();
                auto it = lop.find(ptr);
                if (it != lop.end())
                    return it->second;
                const int id = static_cast<int>(tp.ops.size());
                if (std::getenv("CD_REG") && O.shell() && !h.comp_forms.count(ptr)
                    && static_cast<std::size_t>(O.brows(o)) * O.bcols(o) > O.blk[o].data().size())
                    std::fprintf(stderr,
                                 "[cd-dev] rank %d plan refs SHELL block %dx%d (host %zu doubles) "
                                 "t=%d owner=%d OL=%d\n",
                                 qops_mpi().rank,
                                 O.brows(o),
                                 O.bcols(o),
                                 O.blk[o].data().size(),
                                 t,
                                 tm.owner,
                                 tm.OL == &O);
                tp.ops.push_back(ptr);
                tp.opsz.push_back(O.brows(o) * O.bcols(o));
                tp.ophost.push_back(static_cast<int>(O.blk[o].data().size()));
                lop.emplace(ptr, id);
                return id;
            };
            // Slot maps. NEGATIVE values are the identity-skip encodings (~offset): a uslot entry
            // < 0 is Ψ-BACKED (identity O^R — stage 2 reads the packed Ψ there, no stage-1 copy);
            // a vslot entry < 0 is U-BACKED (identity O^L — the reduction reads U there, no
            // stage-2 copy). At most one side of a term is the identity (build_comp emits no
            // 1⊗1 µ), so a Ψ-backed slot never reaches the reduction directly.
            std::map<std::pair<int, int>, int> uslot, vslot;
            std::set<std::pair<int, int>> upsgn; // Ψ-backed slots with a NEGATIVE input parity
            std::map<int, int> colorU, colorV;
            auto getU = [&](int li, int rj2, int rows, int cols) {
                auto it = uslot.find({li, rj2});
                if (it != uslot.end())
                    return it->second;
                const int o = tp.uloc;
                uslot[{li, rj2}] = o;
                tp.uloc += rows * cols;
                return o;
            };
            auto getV = [&](int li2, int rj2, int rows, int cols) {
                auto it = vslot.find({li2, rj2});
                if (it != vslot.end())
                    return it->second;
                const int o = tp.vloc;
                vslot[{li2, rj2}] = o;
                tp.vloc += rows * cols;
                return o;
            };
            // Stage 1: U(li, r'-sec) = sgn · Ψ(li,rj) · op(O^R).
            for (const Cb& cb : cohort[cc]) {
                const int li = cb.li, rj = cb.rj, a_off = cb.off, Ll = Ls[li].len, Rrj = Rs[rj].len;
                const double sgn = (negIn && ((Ls[li].q.n + dot_qn(tm.c1).n) & 1)) ? -1.0 : 1.0;
                if (!tm.OR) {
                    // Identity O^R: skip the stage-1 copy — stage 2 reads the packed Ψ block
                    // directly (Ψ offsets are global, so no U space is consumed); the input
                    // coupling parity folds into the stage-2 GEMM sign.
                    uslot[{li, rj}] = ~a_off;
                    if (sgn < 0)
                        upsgn.insert({li, rj});
                    continue;
                }
                const BlockSparseOp& O = *tm.OR;
                for (int o = 0; o < O.nblocks(); ++o) {
                    if (!tm.hc && O.ket[o] == rj) {
                        const int rpr = O.bra[o], Rb = Rs[rpr].len, u = getU(li, rpr, Ll, Rb);
                        tp.g1.push_back({colorU[u]++, Ll, Rb, Rrj, a_off, Rrj, sgn, ladd(O, o), O.bcols(o), true, u});
                    }
                    else if (tm.hc && O.bra[o] == rj) {
                        const int rpr = O.ket[o], Rk = Rs[rpr].len, u = getU(li, rpr, Ll, Rk);
                        tp.g1.push_back({colorU[u]++, Ll, Rk, Rrj, a_off, Rrj, sgn, ladd(O, o), O.bcols(o), false, u});
                    }
                }
            }
            // Stage 2: V(l'-sec, r'-sec) = op(O^L) · U. sOL: the odd-h.c. column parity
            // (-1)^{N_L(ket)} — constant per operand block — rides as the per-GEMM sign
            // (see CompBatched::build).
            const bool sOL = tm.hc && tm.odd && tm.OL;
            for (const auto& [key, u] : uslot) {
                const int li = key.first, rj2 = key.second, Lli = Ls[li].len, Rc = Rs[rj2].len;
                const bool upsi = u < 0; // identity-O^R term: B = packed Ψ
                const int boff = upsi ? ~u : u;
                const double us = (upsi && upsgn.count(key)) ? -1.0 : 1.0;
                if (!tm.OL) {
                    // Identity O^L: skip the stage-2 copy — the reduction reads this U slot
                    // directly (O^R is non-null here, so u is a real GEMM output, never Ψ-backed).
                    vslot[{li, rj2}] = ~u;
                    continue;
                }
                const BlockSparseOp& O = *tm.OL;
                for (int o = 0; o < O.nblocks(); ++o) {
                    if (!tm.hc && O.ket[o] == li) {
                        const int lpr = O.bra[o], Lb = Ls[lpr].len, v = getV(lpr, rj2, Lb, Rc);
                        if (std::getenv("CD_REG") && O.bcols(o) != Ls[li].len)
                            std::fprintf(stderr,
                                         "[cd-dev] STRUCT MISMATCH: blk %d (bra=%d ket=%d) phys "
                                         "%dx%d virt %dx%d vs Ls[bra].len=%d Ls[ket].len=%d "
                                         "shell=%d nv=%zu | term owner=%d hc=%d odd=%d w=%.3g "
                                         "OR=%d\n",
                                         o,
                                         O.bra[o],
                                         O.ket[o],
                                         O.blk[o].rows(),
                                         O.blk[o].cols(),
                                         O.brows(o),
                                         O.bcols(o),
                                         Ls[lpr].len,
                                         Ls[li].len,
                                         O.shell(),
                                         O.vcols.size(),
                                         tm.owner,
                                         tm.hc,
                                         tm.odd,
                                         tm.w,
                                         tm.OR != nullptr);
                        tp.g2.push_back({colorV[v]++, Lb, Rc, Lli, ladd(O, o), O.bcols(o), false, boff, v, us, upsi});
                    }
                    else if (tm.hc && O.bra[o] == li) {
                        const int lpr = O.ket[o], Lk = Ls[lpr].len, v = getV(lpr, rj2, Lk, Rc);
                        const double s2 = ((sOL && (Ls[O.ket[o]].q.n & 1)) ? -1.0 : 1.0) * us;
                        tp.g2.push_back({colorV[v]++, Lk, Rc, Lli, ladd(O, o), O.bcols(o), true, boff, v, s2, upsi});
                    }
                }
            }
            // Reduction: σ[ccp](l'-sec, r'-sec) += ζ_t · SRC (V, or U for an identity-O^L term).
            for (const auto& [key, v] : vslot) {
                const int so = coffArr[(ccp * nL + key.first) * nR + key.second];
                if (so < 0)
                    continue;
                const bool fu = v < 0;
                tp.red.push_back({fu ? ~v : v, so, Ls[key.first].len, Rs[key.second].len, tm.w, fu});
            }
        }
        if (pprof)
            t_p1 += bsprof_now() - _tp1;
        // Reserve p.g1/g2/red once, extrapolating from this first batch (+20% headroom).
        if (!reserved) {
            std::size_t b1 = 0, b2 = 0, br = 0;
            for (const TP& tp : tps) {
                b1 += tp.g1.size();
                b2 += tp.g2.size();
                br += tp.red.size();
            }
            const double scale = 1.2 * static_cast<double>(t_hi - t_lo) / static_cast<double>(t1 - t0);
            p.g1.reserve(static_cast<std::size_t>(b1 * scale));
            p.g2.reserve(static_cast<std::size_t>(b2 * scale));
            p.red.reserve(static_cast<std::size_t>(br * scale));
            reserved = true;
        }
        // PHASE 2 (this batch): 2a (sequential) computes each term's chunk placement, U/V bases, the
        // global op-index remap (gmap) and its global g1/g2/red write offsets — cheap O(nterm)/O(ops)
        // scans that carry state across terms (chunk boundaries + the shared op-dedup table). 2b
        // (parallel) then WRITES each term's remapped entries into disjoint p.g1/g2/red ranges. The
        // plan is byte-identical to a serial append: same term order, same chunks, same op indices.
        const double _tp2a = pprof ? bsprof_now() : 0.0;
        const int nb = t1 - t0;
        std::vector<int> baseU(nb), baseV(nb);
        std::vector<long> o1(nb), o2(nb), orr(nb), gmoff(nb); // per-term global write offsets + gmap slice
        std::vector<int> gflat; // flattened per-term local→global op maps (avoids nb small allocations)
        for (int t = t0; t < t1; ++t) {
            const int k = t - t0;
            TP& tp = tps[k];
            // This term's NEW formed-window bytes (formed blocks not yet in the chunk window).
            long newf = 0;
            if (track_window)
                for (std::size_t i = 0; i < tp.ops.size(); ++i)
                    if (!cseen.count(tp.ops[i]) && h.comp_forms.count(tp.ops[i]))
                        newf += tp.opsz[i];
            // A chunk is open once it holds any entry — not only once it has a U extent: a term
            // with the identity on the R block writes no U (stage 2 reads Ψ), and a run of them
            // must still close the chunk on its V extent and window, or V grows without bound.
            const bool open = g1cnt > g1lo || g2cnt > g2lo || redcnt > redlo;
            if (open && (uoff + tp.uloc > budget || voff + tp.vloc > budget || cw + newf > form_budget))
                close_chunk();
            // The chunk extents are 32-bit element offsets (descriptors and kernels): a wrap would
            // turn into out-of-bounds device writes, so it aborts naming the sizes instead.
            if (static_cast<long long>(uoff) + tp.uloc > std::numeric_limits<int>::max()
                || static_cast<long long>(voff) + tp.vloc > std::numeric_limits<int>::max())
                throw std::runtime_error("comp plan: a U/V chunk extent passes the 32-bit offset limit (U "
                                         + std::to_string(uoff) + " + " + std::to_string(tp.uloc) + ", V "
                                         + std::to_string(voff) + " + " + std::to_string(tp.vloc) + " doubles)");
            baseU[k] = uoff;
            baseV[k] = voff;
            uoff += tp.uloc;
            voff += tp.vloc;
            gmoff[k] = static_cast<long>(gflat.size());
            for (std::size_t i = 0; i < tp.ops.size(); ++i) {
                if (qops_cfg().poison_foreign) { // distribution audit: name the term, not the symptom
                    const CompBatched::Term& tm = terms[t];
                    bool bad = false;
                    for (int e = 0; e < tp.opsz[i] && !bad; ++e)
                        bad = std::isnan(tp.ops[i][e]);
                    if (bad) {
                        const auto fit = h.op_family.find(tp.ops[i]);
                        std::fprintf(stderr,
                                     "[poison] rank %d plan term t=%d owner=%d OL=%d OR=%d hc=%d "
                                     "odd=%d w=%.3g refs NaN op (size %d fam=%d ptr=%p OLp=%p "
                                     "ORp=%p)\n",
                                     qops_mpi().rank,
                                     t,
                                     tm.owner,
                                     tm.OL != nullptr,
                                     tm.OR != nullptr,
                                     tm.hc,
                                     tm.odd,
                                     tm.w,
                                     tp.opsz[i],
                                     fit != h.op_family.end() ? fit->second : -1,
                                     static_cast<const void*>(tp.ops[i]),
                                     static_cast<const void*>(tm.OL),
                                     static_cast<const void*>(tm.OR));
                    }
                }
                const int gid = add_op(tp.ops[i], tp.opsz[i], i < tp.ophost.size() ? tp.ophost[i] : -1);
                if (std::getenv("CD_REG") && static_cast<std::size_t>(gid) < p.op_data.size() && i < tp.ophost.size()
                    && tp.ophost[i] < tp.opsz[i])
                    p.op_hostsz[p.op_data[gid]] = tp.ophost[i]; // remember: this ptr's host bytes are SHORT
                gflat.push_back(gid);
                // Register formed blocks in the chunk window (first use in this chunk assigns the offset).
                if (track_window && h.comp_forms.count(tp.ops[i]) && cseen.insert(tp.ops[i]).second) {
                    cw_op.push_back(gid);
                    cw_off.push_back(cw);
                    cw += tp.opsz[i];
                }
            }
            if (qops_cfg().cost_dump) {
                double f = 0.0;
                for (const auto& g : tp.g1)
                    f += 2.0 * g.rows * g.cols * g.k;
                for (const auto& g : tp.g2)
                    f += 2.0 * g.rows * g.cols * g.k;
                if (p.key_flops.empty() || p.key_flops.back().first != terms[t].key)
                    p.key_flops.push_back({terms[t].key, 0.0});
                p.key_flops.back().second += f;
            }
            o1[k] = g1cnt;
            o2[k] = g2cnt;
            orr[k] = redcnt;
            g1cnt += static_cast<long>(tp.g1.size());
            g2cnt += static_cast<long>(tp.g2.size());
            redcnt += static_cast<long>(tp.red.size());
        }
        if (pprof)
            t_p2a += bsprof_now() - _tp2a;
        // Grow the plan vectors to this batch's running totals (the reserve above avoids a realloc here),
        // then fill in parallel. resize default-constructs the new slots — every one is overwritten in 2b.
        p.g1.resize(g1cnt);
        p.g2.resize(g2cnt);
        p.red.resize(redcnt);
        const double _tp2b = pprof ? bsprof_now() : 0.0;
#pragma omp parallel for schedule(dynamic, 16)
        for (int t = t0; t < t1; ++t) {
            const int k = t - t0;
            TP& tp = tps[k];
            const int bU = baseU[k], bV = baseV[k];
            const int* gm = gflat.data() + gmoff[k];
            long w = o1[k];
            for (GpuCompBsPlan::G1 e : tp.g1) {
                e.u_off += bU; // chunk-local
                e.b_op = gm[e.b_op];
                p.g1[w++] = e;
            }
            w = o2[k];
            for (GpuCompBsPlan::G2 e : tp.g2) {
                if (!e.b_psi)
                    e.b_off += bU; // chunk-local U (Ψ offsets are global)
                e.v_off += bV;     // chunk-local
                e.a_op = gm[e.a_op];
                p.g2[w++] = e;
            }
            w = orr[k];
            for (GpuCompBsPlan::Red e : tp.red) {
                // Chunk-local source: V, or U for an identity-O^L term. e.s_off stays global
                // (σ accumulates across chunks).
                e.v_off += e.from_u ? bU : bV;
                p.red[w++] = e;
            }
        }
        if (pprof)
            t_p2b += bsprof_now() - _tp2b;
        if (dbg_plan) {
            std::size_t b = 0;
            for (const TP& tp : tps)
                b += tp.g1.size() * sizeof(GpuCompBsPlan::G1) + tp.g2.size() * sizeof(GpuCompBsPlan::G2)
                     + tp.red.size() * sizeof(GpuCompBsPlan::Red)
                     + tp.ops.size() * (sizeof(const double*) + sizeof(int));
            tps_peak_b = std::max(tps_peak_b, b);
        }
    }
    if (g1cnt > g1lo || g2cnt > g2lo || redcnt > redlo)
        close_chunk(); // final partial chunk (it may hold no U: identity-R terms only)
    const double _ts3 = pprof ? bsprof_now() : 0.0;

    if (!h.comp_forms.empty()) {
        // Budget for the PARTIAL formed-residency of rolling mode: whatever the card has left
        // after the resident buffers outside the pool (the driver's ledger), the uploaded blocks,
        // the ACTUAL U/V buffers (known post-chunking), Ψ/σ, the rolling window and the Davidson
        // V/W reserve — under the same 12.5% margin as the resident/rolling decision. The tight
        // plan reads the VRAM actually free instead, which already excludes the ledger.
        // QopsConfig::form_persist_doubles overrides; 0 disables.
        long persist = 0;
        if (!pb.form_resident) {
            const std::size_t cf = (g_plan_tight ? gpu_free_vram_bytes() : gpu_bs_clean_free_bytes()) / sizeof(double);
            if (cf) {
                const std::size_t usable = cf - cf / 8;
                const std::size_t need = pb.up_doubles + pb.dav_reserve + static_cast<std::size_t>(p.total_psi)
                                         + p.total_sig + static_cast<std::size_t>(p.total_U) + p.total_V
                                         + static_cast<std::size_t>(p.window_doubles)
                                         + (g_plan_tight ? 0 : gpu_bs_external_resident_bytes() / sizeof(double));
                if (usable > need)
                    persist = static_cast<long>(usable - need);
            }
            if (qops_cfg().form_persist_doubles >= 0)
                persist = qops_cfg().form_persist_doubles;
        }
        // The forming-source ctx resolution is only NEEDED (and only exercised) under the A/B
        // host-offload, where stub sources must resolve to their resident device copies. Keep it
        // off otherwise so the non-offload plan stays byte-identical to the historic build.
        wire_device_forming(p, h, opidx, ophash, persist, qops_cfg().ab_offload != 0 ? op_ctx_ : nullptr);
    }

    if (prof_level() >= 3) // plan phase timings — deep debug only
        std::fprintf(stderr,
                     "    [debug] plan phase1(par) %.1f · phase2a(dedup) %.1f · phase2b(write) %.1f · "
                     "forming(recipe) %.1f s\n",
                     t_p1,
                     t_p2a,
                     t_p2b,
                     bsprof_now() - _ts3);

    if (dbg_plan) { // host-memory breakdown of the per-bond GPU plan
        auto mb = [](std::size_t n, std::size_t sz) { return n * sz / 1048576.0; };
        std::size_t op_b = 0;
        for (int s : p.op_size)
            op_b += static_cast<std::size_t>(s) * sizeof(double);
        std::fprintf(stderr,
                     "[PLAN] ML=%d MR=%d nterm=%d terms=%.0fMB | g1=%zu(%.0fMB) g2=%zu(%.0fMB) red=%zu(%.0fMB) "
                     "tps_peak=%.0fMB opdata=%.0fMB | total_U=%d total_V=%d(%.0fMB) chunks=%zu\n",
                     ML,
                     MR,
                     nterm,
                     mb(terms.size(), sizeof(Term)),
                     p.g1.size(),
                     mb(p.g1.size(), sizeof(GpuCompBsPlan::G1)),
                     p.g2.size(),
                     mb(p.g2.size(), sizeof(GpuCompBsPlan::G2)),
                     p.red.size(),
                     mb(p.red.size(), sizeof(GpuCompBsPlan::Red)),
                     tps_peak_b / 1048576.0,
                     op_b / 1048576.0,
                     p.total_U,
                     p.total_V,
                     mb(p.total_U + p.total_V, sizeof(double)),
                     p.chunks.size());
    }
    // Plan-stability probe: the matvec plan is a pure function of (terms, Ls, Rs); terms is
    // sweep-invariant (orbital partition), so plan reuse across sweeps hinges on the L/R SECTOR
    // layout. setH = hash of the sorted QN set (n,2sz); dimH = QN set + dims. Across sweeps at a
    // bond (match by ML/MR/nterm): dimH stable ⇒ full plan reuse would be possible; setH stable,
    // dimH not ⇒ structure reuse (restamp dims); both varying ⇒ no caching opportunity.
    if (prof_level() >= 3) { // plan signature (op counts + determinism hashes) — deep debug only
        auto hsec = [](const std::vector<SecRange>& S, bool withdim) -> std::uint64_t {
            std::vector<std::array<int, 3>> v;
            v.reserve(S.size());
            for (const SecRange& s : S)
                v.push_back({s.q.n, s.q.two_sz, withdim ? s.len : 0});
            std::sort(v.begin(), v.end());
            std::uint64_t h = 1469598103934665603ull;
            for (const auto& a : v)
                for (int x : a)
                    h = (h ^ static_cast<unsigned int>(x)) * 1099511628211ull;
            return h;
        };
        const std::uint64_t setH = hsec(Ls, false) * 31 + hsec(Rs, false);
        const std::uint64_t dimH = hsec(Ls, true) * 31 + hsec(Rs, true);
        std::fprintf(stderr,
                     "    [debug] plan ML=%d MR=%d nterm=%d nL=%d nR=%d g1=%zu g2=%zu red=%zu nop=%zu "
                     "setH=%016llx dimH=%016llx\n",
                     ML,
                     MR,
                     nterm,
                     nL,
                     nR,
                     p.g1.size(),
                     p.g2.size(),
                     p.red.size(),
                     p.op_data.size(),
                     static_cast<unsigned long long>(setH),
                     static_cast<unsigned long long>(dimH));
    }
    if (!h.op_tag.empty()) {
        p.op_tag.assign(p.op_data.size(), {-1, -1, -1});
        for (std::size_t i = 0; i < p.op_data.size(); ++i) {
            const auto it = h.op_tag.find(p.op_data[i]);
            if (it != h.op_tag.end())
                p.op_tag[i] = {it->second.origin, it->second.fam, it->second.owned};
        }
    }
    return p;
}

} // namespace dmrg
