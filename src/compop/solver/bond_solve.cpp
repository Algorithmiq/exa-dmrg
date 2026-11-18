// The bond solve (solver/bond_solve.hpp): device attempt, vote, fallback ladder and authority.
#include "compop/solver/bond_solve.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "compop/backend/memory.hpp"
#include "compop/matvec/matvec.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/solver/davidson_host.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"

namespace compop {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// The device Davidson's subspace cap (Config::dav_maxdim, at least the minimum subspace).
int dav_maxdim() {
    return std::max(compop_cfg().dav_maxdim, kDavMinSubspace);
}

// The device attempt: NaN when the bond falls back to the host Davidson (on every rank together).
double device_attempt(Matvec& mv,
                      const DotBlockVec& diag,
                      DotBlockVec& psi,
                      const Distribution& dist,
                      const BondSolveOptions& o,
                      bool diag_partial) {
    // Collective path decision: the device loop contains per-iteration collectives, so EVERY rank
    // must take the same branch. A rank that cannot run the device path (host run, kill switch,
    // setup/VRAM failure) vetoes it for all ranks — they fall back to the host loop together
    // (where each rank's apply still uses its own best executor).
    int ok = (mv.device() && !compop_cfg().host_davidson) ? 1 : 0;
    // A streamed cre/des region is read once, by a resident forming. Every rank plans first; one
    // rolling plan anywhere turns the layout into the whole region, and the plans are made again
    // against it.
    if (compop_cd_stream_active()) {
        int full = 0;
        if (ok) {
            try {
                full = mv.device_plan().form_resident ? 0 : 1;
            }
            catch (const std::exception&) {
                full = 1;
                mv.drop_device();
            }
        }
        dist.agree_max(full);
        if (full) {
            mv.drop_device();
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
                mv.build_device(/*tight=*/attempt > 0);
                const GpuCompBsPlan& p = mv.device_plan();
                if (p.total_psi <= 0 || p.total_sig != p.total_psi)
                    ok = 0;
                break;
            }
            catch (const std::exception& ex) {
                const bool oom = std::strstr(ex.what(), "out of memory") != nullptr;
                if (attempt == 0 && oom) {
                    std::fprintf(stderr,
                                 "[davidson-gpu] rank %d executor does not fit the device (%s), rebuilding it with "
                                 "rolling forming\n",
                                 dist.rank(),
                                 ex.what());
                    mv.drop_device();
                    gpu_bs_release_matvec_buffers();
                    continue;
                }
                std::fprintf(stderr, "[davidson-gpu] rank %d host fallback: %s\n", dist.rank(), ex.what());
                ok = 0;
                build_failed = true;
                break;
            }
        }
    }
    // One vote carries both outcomes: 2 = device path on this rank, 1 = host path with a usable
    // matvec, 0 = the executor could not be built here.
    int vote = ok ? 2 : (build_failed ? 0 : 1);
    dist.agree_min(vote);
    ok = vote == 2 ? 1 : 0;
    // A rank without an executor runs the host matvec, which needs host operator values; device-
    // resident operators have none, so every rank stops here together.
    if (vote == 0 && !mv.host_capable())
        throw std::runtime_error("the matvec executor does not fit the device on some rank and the cre/des live on "
                                 "the device only, so the host matvec cannot run");
    // The executors read the streamed region now, slice by slice (collective: every rank runs the
    // slices, with or without an executor).
    if (compop_cd_stream_active())
        compop_cd_stream_run(static_cast<std::size_t>(std::max(1L, compop_cfg().cd_stream_slice)),
                             [&mv](const double* dev, std::size_t lo, std::size_t hi) {
                                 if (GpuCompBs* ex = mv.executor())
                                     ex->stream_slice(dev, lo, hi);
                             });
    if (!ok) {
        // The host loop follows on every rank. A rank whose executor could not be built still holds
        // its host operators (they are released only after a successful build), so it runs the host
        // matvec instead of retrying the build inside the loop.
        if (build_failed)
            mv.serve_on_host();
        return kNaN;
    }
    try {
        const GpuCompBsPlan& p = mv.device_plan();
        std::vector<double> pdiag = p.psi.pack(diag);
        std::vector<double> ppsi = p.psi.pack(psi);
        std::optional<CProfScope> sc;
        if (o.device_scope)
            sc.emplace(o.device_scope);
        mem_ledger_phase(MemPhase::Davidson);
        const double e = gpu_davidson_ground(*mv.executor(),
                                             dist,
                                             p.total_psi,
                                             pdiag.data(),
                                             ppsi.data(),
                                             o.max_it,
                                             dav_maxdim(),
                                             o.rtol,
                                             diag_partial);
        psi = p.psi.unpack(ppsi);
        return e;
    }
    catch (const GpuDavidsonFallback& ex) {
        // Thrown COLLECTIVELY (all ranks together, before any per-iteration collective) — a
        // synchronized fall-back to the host loop, which needs host operator values.
        if (!mv.host_capable())
            throw std::runtime_error(std::string("gpu davidson fallback with device-resident cre/des (") + ex.what()
                                     + ") — rerun with COMPOP_CD_DEVICE=0 or free VRAM");
        std::fprintf(stderr, "[davidson-gpu] rank %d host fallback: %s\n", dist.rank(), ex.what());
        return kNaN;
    }
    catch (const std::exception& ex) {
        std::fprintf(stderr, "[davidson-gpu] rank %d host fallback: %s\n", dist.rank(), ex.what());
        // Mid-loop failure: with multiple ranks the others are inside the collective sequence —
        // a rank-local fallback would deadlock them. Propagate instead (fatal under MPI).
        if (dist.distributed())
            throw;
        return kNaN;
    }
}

} // namespace

BondSolveResult bond_solve(Matvec& mv,
                           DotBlockVec& diag,
                           DotBlockVec& psi,
                           const Distribution& dist,
                           const BondSolveOptions& o) {
    // A term-share diagonal is summed before anything preconditions with it. The device Davidson
    // completes it itself, into the slice it preconditions with; every other path needs the whole
    // sum on the host, completed lazily on the path that takes it.
    bool diag_whole = !mv.diagonal_partial() || !dist.distributed();
    const auto complete_diag = [&] {
        if (diag_whole)
            return;
        CProfScope _dg("mv/diag-reduce");
        allreduce_dbv(diag, dist);
        diag_whole = true;
    };
    if (!(mv.device() && !compop_cfg().host_davidson))
        complete_diag();
    BondSolveResult r;
    r.energy = o.attempt_device ? device_attempt(mv, diag, psi, dist, o, !diag_whole) : kNaN;
    r.device = !std::isnan(r.energy);
    if (r.device) {
        r.iterations = gpu_davidson_last_iters();
    }
    else {
        if (!o.host_refusal.empty())
            throw std::runtime_error(o.host_refusal);
        complete_diag(); // the host loop preconditions with the whole sum
        mv.prepare_apply();
        std::optional<CProfScope> sc;
        if (o.host_scope)
            sc.emplace(o.host_scope);
        // Above one rank each rank's matvec covers its own units: a partial σ, summed here.
        r.energy = davidson_ground_bs(
            [&](const DotBlockVec& v) {
                DotBlockVec w = mv.apply(v);
                allreduce_dbv(w, dist);
                return w;
            },
            diag,
            psi,
            dist,
            o.max_it,
            o.rtol,
            o.trace);
        r.iterations = davidson_host_last_iters();
    }
    if (dist.distributed()) {
        // The authority's converged Ψ and energy: decimation, grow and prediction then run on
        // bit-identical data on every rank, so per-solve FP drift across ranks can never
        // accumulate across bonds. The device Davidson already returns the same bits on every
        // rank (its answer is the all-gather of the ranks' slices).
        if (!r.device || o.bcast_device_psi) {
            CProfScope _pb("mv/psi-bcast");
            bcast_dbv(psi, dist);
        }
        dist.authoritative(r.energy);
    }
    return r;
}

} // namespace compop
