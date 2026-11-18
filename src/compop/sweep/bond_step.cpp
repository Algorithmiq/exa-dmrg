#include "compop/sweep/bond_step.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "compop/backend/memory.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/matvec/executor.hpp" // gpu_comp_take_key_flops
#include "compop/util/bsprof.hpp"
#include "compop/util/config.hpp"
#include "compop/util/malloc_compat.hpp"
#include "compop/util/rssmark.hpp"

namespace compop {

namespace {

double steady_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// COMPOP_COST_DUMP: append this bond's matvec GEMM work per term key (HTerm::cost_key) to
// cost_r<rank>.tsv: sweep, direction, bond, key, flops. Keys -1 and -2 carry the rank's measured
// matvec GEMM and kernel seconds of the bond (bsprof, profiling >= 1).
void cost_dump_bond(int sweep, char dir, int b) {
    if (!compop_cfg().cost_dump)
        return;
    static double prev[kBsPhases] = {};
    double now[kBsPhases];
    bsprof_snapshot(now);
    std::vector<std::pair<int, double>> kf = gpu_comp_take_key_flops();
    std::sort(kf.begin(), kf.end());
    kf.push_back({-1, now[2] - prev[2]});
    kf.push_back({-2, now[3] - prev[3]});
    std::copy(now, now + kBsPhases, prev);
    const std::string name = "cost_r" + std::to_string(compop_mpi().rank) + ".tsv";
    if (FILE* f = std::fopen(name.c_str(), "a")) {
        for (const auto& e : kf)
            std::fprintf(f, "%d\t%c\t%d\t%d\t%.6e\n", sweep, dir, b, e.first, e.second);
        std::fclose(f);
    }
}

} // namespace

BondStep::BondStep(const BondStepConfig& cfg,
                   U1Ops& ops,
                   ChainStore& store,
                   ConvergenceMonitor& conv,
                   const Checkpointer& ckpt,
                   SweepTimers& tim,
                   RunResult& res,
                   const BondVisitor* measure)
    : cfg_(cfg),
      ops_(ops),
      store_(store),
      conv_(conv),
      ckpt_(ckpt),
      tim_(tim),
      res_(res),
      measure_(measure),
      frozen_(measure != nullptr),
      use_ooc_(store.ooc_on()),
      rss_trace_(std::getenv("COMPOP_RSS_TRACE") && cfg.root) {}

void BondStep::free_block(char side, int i) {
    if (side == 'L')
        store_.free_l(i);
    else
        store_.free_r(i);
}

void BondStep::save_block(char side, int i) {
    if (side == 'L')
        store_.save_l(i);
    else
        store_.save_r(i);
}

BlockC BondStep::load_isometry(char side, int i) {
    if (use_ooc_)
        return side == 'L' ? store_.load_cs(i) : store_.load_ce(i);
    return isometries(side)[i];
}

BondStep::Snap BondStep::snap() const {
    return {steady_now(),
            tim_.build,
            tim_.mv,
            tim_.decimate,
            tim_.grow,
            tim_.predict,
            store_.save_wait_s(),
            store_.load_wait_s(),
            tim_.measure};
}

// Per-bond timing line (profiling >= 2): a walltime-killed run's partial log still shows where the
// time went, bond by bond (the per-sweep summary never prints then).
void BondStep::bond_line(char dir, int b, const Snap& a) const {
    if (!cfg_.per_bond)
        return;
    const Snap z = snap();
    char dwbuf[24] = "";
    if (!std::isnan(bond_dw_))
        std::snprintf(dwbuf, sizeof(dwbuf), " · dw %.2e", bond_dw_);
    char ebuf[32] = ""; // solve energy (incl. ecore); a state JUMP between bonds is the
                        // wrong-root signature (frozen halves solve nothing → omitted)
    if (!std::isnan(bond_e_))
        std::snprintf(ebuf, sizeof(ebuf), " · E %.10f", bond_e_);
    char mbuf[32] = ""; // the measurement visit, when this bond is measured
    if (z.ms - a.ms > 0.0)
        std::snprintf(mbuf, sizeof(mbuf), " · measure %.1f", z.ms - a.ms);
    std::fprintf(stderr,
                 "  [bondT] %c b=%d  wall %.1f s · build %.1f · matvec %.1f (%d its) · "
                 "decimate %.1f · grow %.1f · predict %.1f · ooc-wait %.1f%s%s%s\n",
                 dir,
                 b,
                 z.w - a.w,
                 z.b - a.b,
                 z.m - a.m,
                 ops_.last_iterations(),
                 z.d - a.d,
                 z.g - a.g,
                 z.p - a.p,
                 (z.os - a.os) + (z.ol - a.ol),
                 mbuf,
                 dwbuf,
                 ebuf);
}

// The sampler's attribution of the bond's host-memory peaks, so a within-phase transient shows up
// with its name even when no mark point sees it.
void BondStep::rss_peaks_line(int b) const {
    if (!rss_trace_)
        return;
    const RssPeaks pk = rss_phase_peaks_bond();
    std::string line;
    for (std::size_t i = 0; i < pk.size() && i < 6; ++i) {
        char e[160];
        std::snprintf(e, sizeof e, "%s%s %.0f", i ? " · " : "", pk[i].first.c_str(), pk[i].second);
        line += e;
    }
    std::fprintf(stderr, "[rss] b=%d peaks(MB): %s\n", b, line.c_str());
}

void BondStep::half(const Mirror& m, int sweep, bool measuring, double lam) {
    sweep_ = sweep;
    measuring_ = measuring;
    lam_ = lam;
    sweep_dw_ = 0.0;
    pred_ = DotBlockVec();
    ops_.begin_half(); // the block chain starts fresh each half (the seed block is not GPU-grown)
    for (int b = m.first(); !m.done(b); b = m.next(b))
        bond(m, b);
    // The last grown block is a full block a following half never reads (it loads the blocks
    // before it); freeing it also avoids holding two of them across the turn. The next half's
    // first read is prefetched.
    free_block(m.side(), m.grown(m.last()));
    const Mirror back = m.reverse();
    if (use_ooc_ && sweep + 1 < cfg_.n_sweeps && back.has_other(back.first()))
        store_.ooc->prefetch(back.other_side(), back.other(back.first()));
    ckpt_.half_done(m.fwd(), store_);
}

void BondStep::bond(const Mirror& m, int b) {
    const bool fwd = m.fwd();
    const auto now = steady_now;
    const bool prof = cfg_.prof;
    bond_dw_ = std::numeric_limits<double>::quiet_NaN(); // set by this bond's decimation
    trace_bond_mark(sweep_, fwd, b);
    rss_set_bond(b);
    mem_ledger_end_bond();
    ops_.begin_bond();
    mem_ledger_phase(MemPhase::Hydrate);
    bond_e_ = std::numeric_limits<double>::quiet_NaN(); // set by this bond's solve
    const Snap bsnap = snap();
    // OOC: reload this bond's cross-sweep warm start from disk — skipped when the White prediction
    // overwrites it anyway. A frozen half seeds only its FIRST bond from the store (the retained
    // Ψ); every later bond must receive the transported state (guarded in ops.shape_of).
    if (pred_.empty() && (!frozen_ || b == m.first()))
        store_.load_warm(fwd, b);
    // Prefetch the NEXT bond's opposite block BEFORE this bond's solve — the load overlaps the full
    // bond. This bond's own opposite block was queued at the previous bond, so FIFO keeps it first.
    if (use_ooc_ && m.has_other(m.next(b)))
        store_.ooc->prefetch(m.other_side(), m.other(m.next(b)));
    // The warm start of the bond in this direction: the guess in, the converged state out.
    DotBlockVec& psi = store_.warm(fwd)[b];
    if (!pred_.empty())
        psi = pred_; // prediction beats stale guess
    if (store_.ab_off()) {
        // Hydrate the bond's A/B unless the device stash covers them: the just-grown side keeps its
        // stubs — every consumer (the matvec plan, the P/Q forming, the next grow's projection)
        // reads the resident device copies, which is the offload's RAM saving. The opposite side
        // has no live stash and is hydrated per bond (a bounded transient, freed after the solve).
        RssPhase _h("hydrate");
        const bool cov = ops_.stash_covers(m.source(b));
        store_.hydrate_ab_bond(b >= 1 ? &store_.ensure_l(b - 1) : nullptr,
                               b - 1,
                               fwd && cov,
                               b <= cfg_.K - 3 ? &store_.ensure_r(b + 2) : nullptr,
                               b + 2,
                               !fwd && cov);
    }
    BondBases bases;
    if (frozen_) {
        ops_.shape_of(b, psi, bases); // no solve — Ψ is the transported retained state
    }
    else {
        arrival_mark(kArrPre);
        ops_.build(b, m.grow_dir(b), bases);
        const double eb = ops_.solve(b, psi);
        bond_e_ = eb;
        if (cfg_.debug && cfg_.root)
            std::fprintf(stderr, "  [E] %c s=%d b=%d eb=%.10f\n", m.tag(), sweep_, b, eb);
        conv_.bond(eb);
    }
    ops_.release();
    // The opposite block was only needed by the solve. Measuring: it stays live for the visit,
    // which frees it.
    if (!measuring_ && m.has_other(b))
        free_block(m.other_side(), m.other(b));
    if (m.grows(b)) {
        double t0 = prof ? now() : 0;
        rss_phase_push("decimate");
        mem_ledger_phase(MemPhase::Decimate);
        BlockC& C = isometries(m.side())[m.grown(b)];
        C = ops_.decimate(b, fwd, psi, bases, cfg_.max_bond, &bond_dw_, lam_);
        sweep_dw_ = std::max(sweep_dw_, bond_dw_);
        res_.states_kept = std::max(res_.states_kept, C.keptDim);
        rss_phase_pop();
        if (prof) {
            tim_.decimate += now() - t0;
            t0 = now();
        }
        if (measuring_)
            ops_.measure(b, psi, &C, *measure_);
        if (prof && measuring_)
            t0 = now(); // keep the grow timer clean of the visit
        rss_phase_push("grow");
        mem_ledger_phase(MemPhase::Grow);
        ops_.grow(b, fwd, C);
        if (prof) {
            tim_.grow += now() - t0;
            rss_mark();
        }
        if (rss_trace_)
            std::fprintf(stderr,
                         "[rss] b=%d grow  rss=%.0fMB psi=%.0fMB pred=%.0fMB\n",
                         b,
                         rss_vmrss_mb(),
                         dbv_doubles(psi) * 8.0 / 1048576.0,
                         dbv_doubles(pred_) * 8.0 / 1048576.0);
        if (cfg_.deep && use_ooc_) // leak probe: growing counts over bonds = a prefetch not
                                   // ensure'd / a save not freed
            std::fprintf(stderr,
                         "    [debug] ooc b=%d ready=%zu pending-saves=%zu\n",
                         b,
                         store_.ooc->ready_count(),
                         store_.ooc->pending_saves());
        save_block(m.side(), m.grown(b));  // OOC: persist the grown block (carried into the next bond)
        free_block(m.side(), m.source(b)); // its source is done this sweep (on disk)
        rss_phase_pop();
    }
    else if (measuring_) {
        ops_.measure(b, psi, nullptr, *measure_); // no decimation at the half's first bond: edge isometry
    }
    const double tp0 = prof ? now() : 0;
    rss_phase_push("predict");
    mem_ledger_phase(MemPhase::Predict);
    // White's wavefunction transformation: project the converged Ψ into the next bond's basis as a
    // near-exact Davidson guess (harmless if wrong — the Davidson reconverges). The untruncated
    // chain ends use the identity isometry, for the optimizer too: skipping them would leave the
    // next solve to a stale cross-sweep guess whose sector layout the re-grown opposite side no
    // longer matches — match_structure then zeroes it and the Davidson starts from noise, which can
    // converge to a stable wrong fixed point that poisons the edge decimation.
    if (b == m.last()) {
        pred_ = DotBlockVec(); // the half ends here
    }
    else {
        const BlockC fresh = m.grows(b) ? isometries(m.side())[m.grown(b)] : ops_.edge_isometry(fwd);
        const BlockC far =
            m.other_untruncated(b) ? ops_.edge_isometry(!fwd) : load_isometry(m.other_side(), m.other(b));
        const BlockC& cs = fwd ? fresh : far;
        const BlockC& ce = fwd ? far : fresh;
        pred_ = ops_.predict(b, fwd, psi, cs, ce);
        if (cfg_.debug && cfg_.root && !psi.empty() && (pred_.empty() || norm(pred_) < 1e-12))
            std::fprintf(stderr,
                         "  [PRED-EMPTY] %c s=%d b=%d->%d  structural=%d cs.empty=%d "
                         "ce.empty=%d in-norm=%.3e\n",
                         m.tag(),
                         sweep_,
                         b,
                         m.next(b),
                         pred_.empty() ? 1 : 0,
                         cs.empty() ? 1 : 0,
                         ce.empty() ? 1 : 0,
                         norm(psi));
    }
    if (prof)
        tim_.predict += now() - tp0;
    rss_phase_pop();
    rss_peaks_line(b);
    if (m.grows(b)) { // OOC: persist the fresh isometry (the opposite half's prediction reloads it)
        if (fwd)
            store_.save_free_cs(m.grown(b));
        else
            store_.save_free_ce(m.grown(b));
    }
    // Half hand-off: the opposite half that follows STARTS at this bond with unchanged bases, so
    // the converged (frozen: transported) Ψ is its exact seed; its cross-sweep warm start is a full
    // sweep staler and its sector layout no longer matches after this half's re-grows.
    if (b == m.last()) {
        if (use_ooc_)
            store_.save_guess(fwd ? "Gb" : "Gf", b, psi);
        else
            store_.warm(!fwd)[b] = psi;
    }
    store_.save_free_warm(fwd, b); // OOC: persist this bond's converged warm start, free RAM
    // Per-bond trim: the bond's freed transients (OOC deserialization, downloads, plan build) would
    // otherwise be retained by the glibc arena and stack into a host peak that dwarfs the live set.
    arrival_mark(kArrSave);
    malloc_trim_if_supported();
    arrival_mark(kArrTrim);
    cost_dump_bond(sweep_, m.tag(), b);
    store_.drop(m.other_side(), m.other(b));
    if (cfg_.use_gpu && cfg_.per_bond)
        std::fprintf(stderr,
                     "  [mem-forecast] b=%d predicted/measured GiB: %s\n",
                     b,
                     mem_forecast_line(ops_.forecast(), MemPhase::Hydrate, MemPhase::Grow).c_str());
    bond_line(m.tag(), b, bsnap);
}

} // namespace compop
