// CompBatched — plan build and executor glue: the packed block-sparse GEMM plan (operator dedup,
// U/V chunking, forming wiring) under the device or the host budget, the lazy per-bond executors
// (ensure_gpu_bs, ensure_host_exec) and the device-Davidson entry. The reference matvec and the
// CPU plan replay live in comp.cpp.
#include "compop/backend/memory.hpp"
#include "compop/core/coupled.hpp" // dot_pair / n_dot_states — the centre-site index space
#include "compop/heff/comp.hpp"
#include "compop/matvec/budget.hpp"
#include "compop/matvec/compiler.hpp"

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
#include "compop/matvec/comp_internal.hpp"
#include "compop/util/bsprof.hpp"
#include "compop/util/cprof.hpp"   // prof_level (deep-debug prints)
#include "compop/util/rssmark.hpp" // RSS peak marks (memory attribution of the fh+plan transient)

#include "compop/backend/device.hpp"
#include "compop/comm/mpi.hpp" // collective device-path vote (davidson_bs_gpu)
#include "compop/solver/davidson.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/config.hpp" // compop_cfg — plan/chunking tuning knobs

namespace compop {

void CompBatched::set_use_gpu(bool on) {
    use_gpu_ = on;
    if (!on) {
        gpu_bs_.reset();
        bsplan_.reset();
    }
}

// Lazy per-bond device build (plan + GpuCompBs executor + fh release) — shared by apply_bs and
// the device Davidson (davidson_bs_gpu), whichever runs first.
void CompBatched::ensure_gpu_plan(bool tight) const {
    if (bsplan_)
        return;
    const bool prof = bsprof_on();
    gpu_res_release_buffers(); // grow done for the prev bond → free its pool so the matvec reuses VRAM
    const double tb = prof ? bsprof_now() : 0.0;
    bsplan_ = std::make_unique<GpuCompBsPlan>(make_gpu_comp_plan_bs(tight));
    if (prof)
        bsprof_add(BsPhase::PlanEnum, bsprof_now() - tb);
}

void CompBatched::ensure_gpu_bs(bool tight) const {
    if (gpu_bs_)
        return;
    RssPhase _ph("mvplan"); // the fh + plan-descriptor + upload-staging transient, by name
    const bool prof = bsprof_on();
    ensure_gpu_plan(tight);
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
    // iterations — free everything pack/unpack don't need (they only read the layout), so the
    // held host footprint is O(blocks).
    bsplan_->release_build_arrays();
    // fh-streaming: the OPERATOR BLOCK DATA — h.sys/h.env DotOps, the µ list and the units — is the
    // tens-of-GB per-bond fh transient, and the plan's ops only pointed INTO it. d_op now
    // holds a device copy, and the rest of this bond (Davidson loop + decimate + grow, the
    // RSS-peak phases) never touches the host operators again: pack/unpack use only
    // h.sysSecs/envSecs/target (kept). Release it now so fh doesn't sit resident through those
    // phases. (GPU path only — the CPU apply_bs branch still reads h.sys/env, but it is not
    // taken when use_gpu_ is set.)
    h.sys = SysDotOps{};
    h.env = EnvDotOps{};
    h.terms = {};
    ex_->release_units();
    h.comp_forms = {}; // comp-op forming recipe + its operands: consumed by the ctor (formed
    h.keep = {};       // into d_op) → dead weight now, free with fh
    if (prof)
        rss_mark(); // fh + plan descriptors freed → steady-state RSS
}

// Device-Davidson subspace cap (Config::dav_maxdim, floor 8). The U/V budget reserve and
// davidson_bs_gpu must agree on the same value — they do, since the config is fixed for the
// whole run. gpu_davidson_ground grows V/W lazily toward the cap, so lowering the knob shrinks
// both the reserve and the peak.
static int dav_maxdim_cfg() {
    const int m = compop_cfg().dav_maxdim;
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
    int ok = (use_gpu_ && !compop_cfg().host_davidson) ? 1 : 0;
    // A streamed cre/des region is read once, by a resident forming. Every rank plans first; one
    // rolling plan anywhere turns the layout into the whole region, and the plans are made again
    // against it.
    if (compop_cd_stream_active()) {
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
        dist_->agree_max(full);
        if (full) {
            bsplan_.reset();
            if (GpuBondCtx* cd = compop_cd_ctx_get())
                compop_cd_stream_full(*cd);
            else
                compop_cd_stream_end();
        }
    }
    bool build_failed = false;
    if (ok) {
        // A rank whose executor does not fit the device builds it once more with the tight plan:
        // rolling forming and U/V sized from the VRAM actually free. Plan and executor
        // construction run no collectives, so only the failing ranks repeat them.
        for (int attempt = 0; attempt < 2; ++attempt) {
            try {
                ensure_gpu_bs(/*tight=*/attempt > 0);
                if (bsplan_->total_psi <= 0 || bsplan_->total_sig != bsplan_->total_psi)
                    ok = 0;
                break;
            }
            catch (const std::exception& ex) {
                const bool oom = std::strstr(ex.what(), "out of memory") != nullptr;
                if (attempt == 0 && oom) {
                    std::fprintf(stderr,
                                 "[davidson-gpu] rank %d executor does not fit the device (%s), rebuilding it with "
                                 "rolling forming\n",
                                 dist_->rank(),
                                 ex.what());
                    gpu_bs_.reset();
                    bsplan_.reset();
                    gpu_bs_release_matvec_buffers();
                    continue;
                }
                std::fprintf(stderr, "[davidson-gpu] rank %d host fallback: %s\n", dist_->rank(), ex.what());
                ok = 0;
                build_failed = true;
                break;
            }
        }
    }
    // One vote carries both outcomes: 2 = device path on this rank, 1 = host path with a usable
    // executor, 0 = the executor could not be built here.
    int vote = ok ? 2 : (build_failed ? 0 : 1);
    dist_->agree_min(vote);
    ok = vote == 2 ? 1 : 0;
    // A rank without an executor runs the host matvec, which needs host cre/des values; device-
    // hydrated cre/des have none, so every rank stops here together.
    if (vote == 0 && compop_cd_device_mode())
        throw std::runtime_error("the matvec executor does not fit the device on some rank and the cre/des live on "
                                 "the device only, so the host matvec cannot run");
    // The executors read the streamed region now, slice by slice (collective: every rank runs the
    // slices, with or without an executor).
    if (compop_cd_stream_active())
        compop_cd_stream_run(static_cast<std::size_t>(std::max(1L, compop_cfg().cd_stream_slice)),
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
        std::vector<double> pdiag = bsplan_->psi.pack(diag);
        std::vector<double> ppsi = bsplan_->psi.pack(psi);
        mem_ledger_phase(MemPhase::Davidson);
        const double e = gpu_davidson_ground(*gpu_bs_,
                                             *dist_,
                                             n,
                                             pdiag.data(),
                                             ppsi.data(),
                                             max_it,
                                             dav_maxdim_cfg(),
                                             rtol,
                                             diag_partial);
        psi = bsplan_->psi.unpack(ppsi);
        return e;
    }
    catch (const GpuDavidsonFallback& ex) {
        // Thrown COLLECTIVELY (all ranks together, before any per-iteration collective) — a
        // synchronized fall-back to the host loop.
        // Device-hydrated cre/des have NO host values — the host loop would read stubs and
        // silently corrupt σ. Fail loud with the way out instead.
        if (compop_cd_device_mode())
            throw std::runtime_error(std::string("gpu davidson fallback with device-resident cre/des (") + ex.what()
                                     + ") — rerun with COMPOP_CD_DEVICE=0 or free VRAM");
        std::fprintf(stderr, "[davidson-gpu] rank %d host fallback: %s\n", dist_->rank(), ex.what());
        return std::numeric_limits<double>::quiet_NaN();
    }
    catch (const std::exception& ex) {
        std::fprintf(stderr, "[davidson-gpu] rank %d host fallback: %s\n", dist_->rank(), ex.what());
        // Mid-loop failure: with multiple ranks the others are inside the collective sequence —
        // a rank-local fallback would deadlock them. Propagate instead (fatal under MPI).
        if (dist_->distributed())
            throw;
        return std::numeric_limits<double>::quiet_NaN();
    }
}

namespace {

// The device footprint of the plan's operands over this rank's units: the plan uploads and forms
// only the operators its own units reference. Formed comp-ops count at their
// full size (a compact shell occupies its whole block on the device). A block read in place from a
// resident set (the bond's context chain, the A/B region, the cre/des region at one rank) costs
// no d_op: those sets are in the driver's resident ledger already. cre/des-region hits count
// apart, once per region slot (a des key shares its cre slot): the budget decides whether they
// become d_op copies. stash: the parkable grow source (nullptr: none), searched for operands.
OperandCensus operand_census(const U1ChainExpander& ex,
                             const CompH& h,
                             const GpuBondCtx* op_ctx,
                             const GpuBondCtx* stash) {
    OperandCensus c;
    c.forms = !h.comp_forms.empty();
    {
        std::unordered_map<const BlockSparseOp*, char> seen;
        std::unordered_set<const double*> cd_seen;
        auto formed_op = [&](const BlockSparseOp* O) {
            return O->nblocks() && h.comp_forms.count(O->blk[0].data().data()) != 0;
        };
        const OperandResolver resolver(op_ctx);
        auto count = [&](const BlockSparseOp* O) {
            if (formed_op(O)) {
                c.formed_doubles += O->velems();
                return;
            }
            for (int x = 0; x < O->nblocks(); ++x) {
                const OperandHandle oh = operand_handle(*O, x);
                const std::size_t n = static_cast<std::size_t>(oh.size);
                const OperandLoc loc = resolver.probe(oh);
                if (loc.site == OperandSite::CdRegion || loc.site == OperandSite::CdStream) {
                    // a streamed slot's offset in the layout stands in for its device address
                    const double* slot = loc.site == OperandSite::CdRegion
                                             ? loc.dev
                                             : reinterpret_cast<const double*>(loc.stream_off + 1);
                    if (cd_seen.insert(slot).second)
                        c.cd_doubles += n;
                    continue;
                }
                c.ab_used = c.ab_used || operand_in_ab_region(oh);
                (loc.site == OperandSite::Upload ? c.up_doubles : c.ref_doubles) += n;
            }
        };
        for (long t = 0; t < ex.size(); ++t) {
            const U1ChainExpander::Unit& tm = ex.unit(t);
            if (tm.OR && seen.emplace(tm.OR, 0).second)
                count(tm.OR);
            if (tm.OL && seen.emplace(tm.OL, 0).second)
                count(tm.OL);
        }
    }
    if (!c.ab_used)
        for (const auto& kv : h.comp_forms) {
            for (const FormEntry& r : kv.second)
                if (operand_in_ab_region(source_operand(r))) {
                    c.ab_used = true;
                    break;
                }
            if (c.ab_used)
                break;
        }
    if (stash) {
        bool used = false;
        for (long t = 0; t < ex.size() && !used; ++t)
            for (const BlockSparseOp* O : {ex.unit(t).OL, ex.unit(t).OR})
                if (O)
                    for (int x = 0; x < O->nblocks() && !used; ++x)
                        used = stash->has_own(O->blk[static_cast<std::size_t>(x)].data().data());
        for (const auto& kv : h.comp_forms) {
            if (used)
                break;
            for (const FormEntry& r : kv.second)
                if (stash->has_own(r.src)) {
                    used = true;
                    break;
                }
        }
        c.stash_used = used;
    }
    return c;
}

} // namespace

PlanBudget CompBatched::plan_budget_for(bool tight, long n) const {
    const MatvecMemory mem = matvec_memory(tight);
    const OperandCensus census = operand_census(*ex_, h, op_ctx_, mem.stash > 0 ? compop_park_stash_get() : nullptr);
    PlanRequest req;
    req.tight = tight;
    req.device_davidson = use_gpu_ && !compop_cfg().host_davidson;
    req.dav_maxdim = dav_maxdim_cfg();
    req.chunk_budget = chunk_budget_;
    req.ranks = compop_mpi().size;
    return plan_budget(census, mem, n, n, req);
}

GpuCompBsPlan CompBatched::make_gpu_comp_plan_bs(bool tight) const {
    if (!ex_)
        throw std::logic_error("CompBatched: the plan of a bond that was not built");
    ex_->prepare();
    const PlanBudget pb = plan_budget_for(tight, ex_->layout().total);
    prepare_matvec_residency(pb);
    return compile_plan(pb);
}

GpuCompBsPlan CompBatched::make_host_plan() const {
    if (!ex_)
        throw std::logic_error("CompBatched: the plan of a bond that was not built");
    ex_->prepare();
    return compile_plan(host_plan_budget(chunk_budget_));
}

void CompBatched::ensure_host_exec() const {
    if (host_exec_)
        return;
    host_plan_ = std::make_unique<GpuCompBsPlan>(make_host_plan());
    host_exec_ = std::make_unique<HostExecutor>(*host_plan_);
}

GpuCompBsPlan CompBatched::compile_plan(const PlanBudget& pb) const {
    // The units are this rank's (build): under MPI each rank's plan (and its d_op upload/forming
    // set) covers its own units — the σ it produces is partial and the driver completes it.
    // Content dedup: the factors feeding the matvec store their blocks as separate copies, so
    // distinct pointers often hold byte-identical operators that d_op holds once.
    CompilePolicy pol = compile_policy(symmetry_rules());
    if (plan_batch_ > 0)
        pol.batch = plan_batch_; // the caller's override (set_plan_batch)
    // A stub reaching the content hash would read past its diagonal-only host buffer: the resolver
    // throws for a stub that misses every resident set. The forming sources resolve against the
    // bond's context chain only under the A/B host offload, where stub sources must find their
    // resident device copies.
    const OperandResolver resolver(op_ctx_);
    const OperandResolver source_resolver(compop_cfg().ab_offload != 0 ? op_ctx_ : nullptr);
    CompileOperands operands;
    operands.resolver = &resolver;
    operands.source_resolver = &source_resolver;
    operands.family = &h.op_family;
    operands.tag = &h.op_tag;
    FormingSet forming;
    forming.entries = &h.comp_forms;
    CompileStats st;
    GpuCompBsPlan p = PlanCompiler(pol, operands, forming).compile(*ex_, pb, &st);

    if (prof_level() >= 3) // plan phase timings — deep debug only
        std::fprintf(stderr,
                     "    [debug] plan phase1(par) %.1f · phase2a(dedup) %.1f · phase2b(write) %.1f · "
                     "forming(recipe) %.1f s\n",
                     st.expand,
                     st.place,
                     st.write,
                     st.forming);

    if (compop_cfg().debug) { // host-memory breakdown of the per-bond GPU plan
        auto mb = [](std::size_t n, std::size_t sz) { return n * sz / 1048576.0; };
        std::size_t op_b = 0;
        for (const OperandHandle& o : p.ops)
            op_b += static_cast<std::size_t>(o.size) * sizeof(double);
        std::fprintf(stderr,
                     "[PLAN] ML=%d MR=%d nterm=%d terms=%.0fMB | g1=%zu(%.0fMB) g2=%zu(%.0fMB) red=%zu(%.0fMB) "
                     "tps_peak=%.0fMB opdata=%.0fMB | total_U=%ld total_V=%ld(%.0fMB) chunks=%zu\n",
                     ML,
                     MR,
                     nterm,
                     mb(static_cast<std::size_t>(ex_->total()), sizeof(U1ChainExpander::Unit)),
                     p.g1.size(),
                     mb(p.g1.size(), sizeof(GpuCompBsPlan::G1)),
                     p.g2.size(),
                     mb(p.g2.size(), sizeof(GpuCompBsPlan::G2)),
                     p.red.size(),
                     mb(p.red.size(), sizeof(GpuCompBsPlan::Red)),
                     st.pass_peak_bytes / 1048576.0,
                     op_b / 1048576.0,
                     p.total_U,
                     p.total_V,
                     mb(static_cast<std::size_t>(p.total_U + p.total_V), sizeof(double)),
                     p.chunks.size());
    }
    // Plan-stability probe: the matvec plan is a pure function of (terms, Ls, Rs); terms is
    // sweep-invariant (orbital partition), so plan reuse across sweeps hinges on the L/R SECTOR
    // layout. setH = hash of the sorted QN set (n,2sz); dimH = QN set + dims. Across sweeps at a
    // bond (match by ML/MR/nterm): dimH stable ⇒ full plan reuse would be possible; setH stable,
    // dimH not ⇒ structure reuse (restamp dims); both varying ⇒ no caching opportunity.
    if (prof_level() >= 3) { // plan signature (op counts + determinism hashes) — deep debug only
        const std::vector<SecRange>& Ls = ex_->Ls();
        const std::vector<SecRange>& Rs = ex_->Rs();
        const int nL = static_cast<int>(Ls.size()), nR = static_cast<int>(Rs.size());
        auto hsec = [](const std::vector<SecRange>& S, bool withdim) -> std::uint64_t {
            std::vector<std::array<int, 3>> v;
            v.reserve(S.size());
            for (const SecRange& s : S)
                v.push_back({s.q.n, s.q.two_sz, withdim ? s.len : 0});
            std::sort(v.begin(), v.end());
            std::uint64_t hh = 1469598103934665603ull;
            for (const auto& a : v)
                for (int x : a)
                    hh = (hh ^ static_cast<unsigned int>(x)) * 1099511628211ull;
            return hh;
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
                     p.ops.size(),
                     static_cast<unsigned long long>(setH),
                     static_cast<unsigned long long>(dimH));
    }
    return p;
}

} // namespace compop
