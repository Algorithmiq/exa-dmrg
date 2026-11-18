// CompBatched — GPU plan build and device glue: make_gpu_comp_plan_bs (the packed
// block-sparse GEMM plan with operator dedup, U/V chunking and device-forming wiring),
// the lazy per-bond executor build (ensure_gpu_bs) and the device-Davidson entry.
// The CPU executor family (the bit-exact reference) lives in comp.cpp.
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
    // fh-streaming: the OPERATOR BLOCK DATA — h.sys/h.env DotOps, the Quad/Term lists — is the
    // tens-of-GB per-bond fh transient, and the plan's ops only pointed INTO it. d_op now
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

// The device footprint of the plan's operands over this rank's term slice [t_lo, t_hi): the plan
// uploads and forms only the operators its own terms reference. Formed comp-ops count at their
// full size (a compact shell occupies its whole block on the device). A block read in place from a
// resident set (the bond's context chain, the A/B region, the cre/des region at one rank) costs
// no d_op: those sets are in the driver's resident ledger already. cre/des-region hits count
// apart, once per region slot (a des key shares its cre slot): the budget decides whether they
// become d_op copies. stash: the parkable grow source (nullptr: none), searched for operands.
OperandCensus operand_census(const std::vector<CompBatched::Term>& terms,
                             int t_lo,
                             int t_hi,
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
        for (int t = t_lo; t < t_hi; ++t) {
            const CompBatched::Term& tm = terms[t];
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
        for (int t = t_lo; t < t_hi && !used; ++t)
            for (const BlockSparseOp* O : {terms[t].OL, terms[t].OR})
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
    const OperandCensus census =
        operand_census(terms, t_lo, t_hi, h, op_ctx_, mem.stash > 0 ? compop_park_stash_get() : nullptr);
    PlanRequest req;
    req.tight = tight;
    req.device_davidson = use_gpu_ && !compop_cfg().host_davidson;
    req.dav_maxdim = dav_maxdim_cfg();
    req.chunk_budget = chunk_budget_;
    req.ranks = compop_mpi().size;
    return plan_budget(census, mem, n, n, req);
}

GpuCompBsPlan CompBatched::make_gpu_comp_plan_bs(bool tight) const {
    if (sym_mode() == SymMode::SU2) // same two-stage structure as build(), same reason
        throw std::runtime_error("compop: the device matvec plan " + std::string("is not available in SU(2) mode yet"));
    const PsiLayout layout = psi_layout_u1(h.target, h.sysSecs, h.envSecs);
    const PlanBudget pb = plan_budget_for(tight, layout.total);
    prepare_matvec_residency(pb);
    return compile_gpu_comp_plan_bs(pb, layout);
}

GpuCompBsPlan CompBatched::compile_gpu_comp_plan_bs(const PlanBudget& pb, const PsiLayout& layout) const {
    const std::vector<SecRange>& Ls = h.sysSecs;
    const std::vector<SecRange>& Rs = h.envSecs;

    // The canonical Ψ/σ layout (psi_layout_u1).
    // coffArr[(cc·nL+li)·nR+rj] = packed offset (−1 if not allowed) for the reduction lookup;
    // cohort[cc] = the canonical input blocks of dot pair cc, so stage 1 iterates ~S blocks per
    // term instead of nL·nR (the dominant plan-enumeration cost at large nterm).
    const int nL = static_cast<int>(Ls.size()), nR = static_cast<int>(Rs.size());
    std::vector<int> coffArr(16 * nL * nR, -1);
    struct Cb {
        int li, rj, off;
    };
    std::array<std::vector<Cb>, 16> cohort;
    for (const PsiLayout::Blk& b : layout.blk) {
        coffArr[(b.cc * nL + b.li) * nR + b.rj] = b.off;
        cohort[b.cc].push_back({b.li, b.rj, b.off});
    }

    // The units are this rank's term slice [t_lo, t_hi): under MPI each rank's plan (and its d_op
    // upload/forming set) covers its own µ-terms — the σ it produces is partial and the driver
    // completes it. Single rank ⇒ [0, nterm).
    UnitSource src;
    src.layout = &layout;
    src.count = t_hi - t_lo;
    // One term's chains, with U/V offsets local to the term and a per-term operator dedup.
    src.expand = [&](long u, UnitChains& tp) {
        const Term& tm = terms[static_cast<std::size_t>(t_lo + u)];
        const int cc = dot_pair(tm.c1, tm.c2), ccp = dot_pair(tm.c1p, tm.c2p);
        const bool negIn = tm.odd && !tm.hc;
        std::unordered_map<const double*, int> lop; // per-term op dedup → local index
        // Registers the VIRTUAL size: for a compact shell the d_op slot must be the full
        // brows×bcols block (the GPU forms the values there); the host holds only the diag.
        auto ladd = [&](const BlockSparseOp& O, int o) -> int {
            const OperandHandle oh = operand_handle(O, o);
            auto it = lop.find(oh.host);
            if (it != lop.end())
                return it->second;
            const int id = static_cast<int>(tp.ops.size());
            tp.ops.push_back(oh);
            lop.emplace(oh.host, id);
            return id;
        };
        // Slot maps. NEGATIVE values are the identity-skip encodings (~offset): a uslot entry
        // < 0 is Ψ-BACKED (identity O^R — stage 2 reads the packed Ψ there, no stage-1 copy);
        // a vslot entry < 0 is U-BACKED (identity O^L — the reduction reads U there, no
        // stage-2 copy). At most one side of a term is the identity (build_comp emits no
        // 1⊗1 µ), so a Ψ-backed slot never reaches the reduction directly.
        std::map<std::pair<int, int>, long> uslot, vslot;
        std::set<std::pair<int, int>> upsgn; // Ψ-backed slots with a NEGATIVE input parity
        std::map<long, int> colorU, colorV;
        auto getU = [&](int li, int rj2, int rows, int cols) {
            auto it = uslot.find({li, rj2});
            if (it != uslot.end())
                return it->second;
            const long o = tp.uloc;
            uslot[{li, rj2}] = o;
            tp.uloc += rows * cols;
            return o;
        };
        auto getV = [&](int li2, int rj2, int rows, int cols) {
            auto it = vslot.find({li2, rj2});
            if (it != vslot.end())
                return it->second;
            const long o = tp.vloc;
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
                uslot[{li, rj}] = ~static_cast<long>(a_off);
                if (sgn < 0)
                    upsgn.insert({li, rj});
                continue;
            }
            const BlockSparseOp& O = *tm.OR;
            for (int o = 0; o < O.nblocks(); ++o) {
                if (!tm.hc && O.ket[o] == rj) {
                    const int rpr = O.bra[o], Rb = Rs[rpr].len;
                    const long u_ = getU(li, rpr, Ll, Rb);
                    tp.g1.push_back({colorU[u_]++, Ll, Rb, Rrj, a_off, Rrj, sgn, ladd(O, o), O.bcols(o), true, u_});
                }
                else if (tm.hc && O.bra[o] == rj) {
                    const int rpr = O.ket[o], Rk = Rs[rpr].len;
                    const long u_ = getU(li, rpr, Ll, Rk);
                    tp.g1.push_back({colorU[u_]++, Ll, Rk, Rrj, a_off, Rrj, sgn, ladd(O, o), O.bcols(o), false, u_});
                }
            }
        }
        // Stage 2: V(l'-sec, r'-sec) = op(O^L) · U. sOL: the odd-h.c. column parity
        // (-1)^{N_L(ket)} — constant per operand block — rides as the per-GEMM sign
        // (see CompBatched::build).
        const bool sOL = tm.hc && tm.odd && tm.OL;
        for (const auto& [key, u_] : uslot) {
            const int li = key.first, rj2 = key.second, Lli = Ls[li].len, Rc = Rs[rj2].len;
            const bool upsi = u_ < 0; // identity-O^R term: B = packed Ψ
            const long boff = upsi ? ~u_ : u_;
            const double us = (upsi && upsgn.count(key)) ? -1.0 : 1.0;
            if (!tm.OL) {
                // Identity O^L: skip the stage-2 copy — the reduction reads this U slot
                // directly (O^R is non-null here, so u is a real GEMM output, never Ψ-backed).
                vslot[{li, rj2}] = ~u_;
                continue;
            }
            const BlockSparseOp& O = *tm.OL;
            for (int o = 0; o < O.nblocks(); ++o) {
                if (!tm.hc && O.ket[o] == li) {
                    const int lpr = O.bra[o], Lb = Ls[lpr].len;
                    const long v = getV(lpr, rj2, Lb, Rc);
                    tp.g2.push_back({colorV[v]++, Lb, Rc, Lli, ladd(O, o), O.bcols(o), false, boff, v, us, upsi});
                }
                else if (tm.hc && O.bra[o] == li) {
                    const int lpr = O.ket[o], Lk = Ls[lpr].len;
                    const long v = getV(lpr, rj2, Lk, Rc);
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
    };
    if (compop_cfg().cost_dump)
        src.cost_key = [&](long u) { return terms[static_cast<std::size_t>(t_lo + u)].key; };
    // distribution audit: name the term, not the symptom (a stub has no values to read)
    if (compop_cfg().poison_foreign)
        src.audit = [&](long u, const OperandHandle& oh) {
            if (oh.stub)
                return;
            bool bad = false;
            for (long e = 0; e < oh.size && !bad; ++e)
                bad = std::isnan(oh.host[e]);
            if (!bad)
                return;
            const long t = t_lo + u;
            const Term& tm = terms[static_cast<std::size_t>(t)];
            const auto fit = h.op_family.find(oh.host);
            std::fprintf(stderr,
                         "[poison] rank %d plan term t=%ld owner=%d OL=%d OR=%d hc=%d "
                         "odd=%d w=%.3g refs NaN op (size %ld fam=%d ptr=%p OLp=%p "
                         "ORp=%p)\n",
                         compop_mpi().rank,
                         t,
                         tm.owner,
                         tm.OL != nullptr,
                         tm.OR != nullptr,
                         tm.hc,
                         tm.odd,
                         tm.w,
                         oh.size,
                         fit != h.op_family.end() ? fit->second : -1,
                         static_cast<const void*>(oh.host),
                         static_cast<const void*>(tm.OL),
                         static_cast<const void*>(tm.OR));
        };

    // The units are expanded and merged in batches: the chains of a batch are the largest host
    // transient, so a batch is merged and freed before the next (the plan does not depend on the
    // batch size). Content dedup: the factors feeding the matvec store their blocks as separate
    // copies, so distinct pointers often hold byte-identical operators that d_op holds once.
    CompilePolicy pol;
    pol.dedup = CompilePolicy::Dedup::Content;
    pol.batch = 32768;
    if (plan_batch_ > 0)
        pol.batch = plan_batch_; // the caller's override (set_plan_batch)
    else if (compop_cfg().plan_batch > 0)
        pol.batch = compop_cfg().plan_batch;
    pol.reserve = 1.2;
    pol.window = true;
    pol.grain = 16;
    pol.name = "u1";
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
    GpuCompBsPlan p = PlanCompiler(pol, operands, forming).compile(src, pb, &st);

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
                     mb(terms.size(), sizeof(Term)),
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
