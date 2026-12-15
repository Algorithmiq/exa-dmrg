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

#include "compop/sweep/bond_step.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "compop/backend/device.hpp"
#include "compop/backend/memory.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/matvec/executor.hpp" // gpu_comp_take_key_flops
#include "compop/memory/report.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/solver/psi_dist.hpp"
#include "compop/util/bsprof.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/lawcount.hpp"
#include "compop/util/malloc_compat.hpp"
#include "compop/util/rssmark.hpp"

namespace compop {

namespace {

// The bytes of an isometry's stored values.
double blockc_bytes(const BlockC& c) {
    std::size_t n = 0;
    for (const BlockSparseOp& s : c.slice)
        n += s.elems();
    return static_cast<double>(n) * sizeof(double);
}

// A frozen decimation keeps every eigenvector of ρ above this share of its largest weight, at least
// max_bond: the transported state's whole Schmidt rank. The weights of a rank-deficient ρ sit at
// roundoff (about 1e-16 of the largest), two orders below.
constexpr double kFrozenRankTol = 1e-14;

double steady_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// COMPOP_COST_DUMP: append this bond's matvec GEMM work per term key (HTerm::cost_key) to
// cost_r<rank>.tsv: sweep, direction, bond, key, flops. Keys -1 and -2 carry the rank's measured
// matvec GEMM and kernel seconds of the bond (bsprof, profiling >= 1).
void cost_dump_bond(const RunContext& ctx, int sweep, char dir, int b) {
    if (!ctx.cfg.cost_dump)
        return;
    double* prev = ctx.prof.cost_prev;
    double now[kBsPhases];
    bsprof_snapshot(now);
    std::vector<std::pair<int, double>> kf = gpu_comp_take_key_flops();
    std::sort(kf.begin(), kf.end());
    kf.push_back({-1, now[2] - prev[2]});
    kf.push_back({-2, now[3] - prev[3]});
    std::copy(now, now + kBsPhases, prev);
    const std::string name = "cost_r" + std::to_string(ctx.comm.rank) + ".tsv";
    if (FILE* f = std::fopen(name.c_str(), "a")) {
        for (const auto& e : kf)
            std::fprintf(f, "%d\t%c\t%d\t%d\t%.6e\n", sweep, dir, b, e.first, e.second);
        std::fclose(f);
    }
}

} // namespace

BondStep::BondStep(const RunContext& ctx,
                   const BondStepConfig& cfg,
                   const BondRules& rules,
                   BondOps& ops,
                   SweepRun& run,
                   ChainStore* store,
                   const Checkpointer* ckpt,
                   RunResult* res,
                   const BondVisitor* measure,
                   const BondTest& test)
    : ctx_(ctx),
      cfg_(cfg),
      rules_(rules),
      ops_(ops),
      run_(run),
      store_(store),
      ckpt_(ckpt),
      tim_(ctx.prof.tim),
      res_(res),
      measure_(measure),
      test_(test),
      frozen_(measure != nullptr),
      use_ooc_(store && store->ooc_on()),
      rss_trace_(std::getenv("COMPOP_RSS_TRACE") && ctx.comm.root()) {}

BlockC BondStep::load_isometry(bool sys, int i) {
    if (use_ooc_)
        return sys ? store_->load_cs(i) : store_->load_ce(i);
    return ops_.isometries(sys)[static_cast<std::size_t>(i)];
}

BondStep::Snap BondStep::snap() const {
    return {steady_now(),
            tim_.build,
            tim_.mv,
            tim_.decimate,
            tim_.grow,
            tim_.predict,
            store_ ? store_->save_wait_s() : 0.0,
            store_ ? store_->load_wait_s() : 0.0,
            tim_.measure};
}

// Per-bond timing line (profiling >= 2): a walltime-killed run's partial log still shows where the
// time went, bond by bond (the per-sweep summary never prints then).
void BondStep::bond_line(char dir, int b, const Snap& a) const {
    if (!ctx_.prof.per_bond())
        return;
    const Snap z = snap();
    char dwbuf[24] = "";
    if (!std::isnan(bond_dw_))
        std::snprintf(dwbuf, sizeof(dwbuf), " · dw %.2e", bond_dw_);
    char ebuf[32] = ""; // solve energy (incl. ecore); a state jump between bonds is the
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
                 ctx_.prof.bond_iterations,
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
    gap_ = std::numeric_limits<double>::infinity();
    gap_bond_ = -1;
    pred_ = StateBlock();
    ops_.begin_half(); // the block chain starts fresh each half (the seed block is not GPU-grown)
    // The isometries written in the background before this half (by the warm-up, or the half
    // before) are complete on disk for every rank before this half's predictions read them, and the
    // ones this half writes before the checkpoint below reads them.
    if (store_)
        store_->iso_saves_done();
    for (int b = m.first(); !m.done(b); b = m.next(b))
        bond(m, b);
    if (store_)
        store_->iso_saves_done();
    // The root above the solved ones lies within kRootGapWarn of the highest: the averaged state
    // depends on which of the two the solve keeps.
    if (gap_ < kRootGapWarn && ctx_.comm.root())
        std::fprintf(stderr,
                     "[compop] warning: sweep %d %s: the root above the %d solved ones lies %.2e Ha above the "
                     "highest at bond %d (near-degenerate at the cut)\n",
                     sweep,
                     m.fwd() ? "fwd" : "bwd",
                     ops_.nroots(),
                     gap_,
                     gap_bond_);
    if (store_) {
        // The last grown block is a full block a following half never reads (it loads the blocks
        // before it); freeing it also avoids holding two of them across the turn. The next half's
        // first read is prefetched.
        ops_.free_block(m.fwd(), m.grown(m.last()));
        const Mirror back = m.reverse();
        if (use_ooc_ && sweep + 1 < cfg_.n_sweeps && back.has_other(back.first()))
            store_->ooc->prefetch(back.other_side(), back.other(back.first()));
    }
    if (ckpt_) {
        ckpt_->half_done(m.fwd(), *store_, centre_);
        centre_ = StateBlock();
    }
}

void BondStep::bond(const Mirror& m, int b) {
    const bool fwd = m.fwd();
    const auto now = steady_now;
    const bool prof = ctx_.prof.on();
    bond_dw_ = std::numeric_limits<double>::quiet_NaN(); // set by this bond's decimation
    trace_bond_mark(sweep_, fwd, b);
    law_add("count/bonds", "n", 1.0);
    run_.begin_bond(m, b);
    rss_set_bond(b);
    ctx_.mem.end_bond();
    ctx_.mem.set_bond_label(sweep_, fwd, b);
    ops_.begin_bond();
    ops_.forecast_bond(b, m.grow_dir(b), fwd);
    ctx_.mem.phase(MemPhase::Hydrate);
    bond_e_ = std::numeric_limits<double>::quiet_NaN(); // set by this bond's solve
    const Snap bsnap = snap();
    // OOC: reload this bond's cross-sweep warm start from disk — skipped when the White prediction
    // overwrites it anyway. A frozen half seeds only its first bond from the store (the retained
    // Ψ); every later bond must receive the transported state (ops.shape_of refuses an empty one).
    if (store_ && pred_.empty() && (!frozen_ || b == m.first()))
        store_->load_warm(fwd, b);
    // Prefetch the next bond's opposite block before this bond's solve — the load overlaps the full
    // bond. This bond's own opposite block was queued at the previous bond, so FIFO keeps it first.
    if (use_ooc_ && m.has_other(m.next(b)))
        store_->ooc->prefetch(m.other_side(), m.other(m.next(b)));
    // The warm start of the bond in this direction: the guess in, the converged state out. Without
    // a warm-start store the guess is the prediction or nothing.
    StateBlock& psi = store_ ? store_->warm(fwd)[b] : psi_;
    if (!pred_.empty()) {
        psi = std::move(pred_); // prediction beats stale guess
        pred_ = StateBlock();
    }
    else if (!store_)
        psi = StateBlock();
    if (store_ && store_->ab_off()) {
        // Hydrate the bond's A/B unless the device stash covers them: the just-grown side keeps its
        // stubs — every consumer (the matvec plan, the P/Q forming, the next grow's projection)
        // reads the resident device copies, which is the offload's RAM saving. The opposite side
        // has no live stash and is hydrated per bond (a bounded transient, freed after the solve).
        RssPhase _h("hydrate");
        const bool cov = ops_.stash_covers(m.source(b));
        store_->hydrate_ab_bond(b >= 1 ? &store_->ensure_l(b - 1) : nullptr,
                                b - 1,
                                fwd && cov,
                                b <= cfg_.K - 3 ? &store_->ensure_r(b + 2) : nullptr,
                                b + 2,
                                !fwd && cov);
        // The next bond's opposite block is read from the spill while this bond runs; after the
        // half's last bond, the next half's first (or the root-gap check's, the same block).
        const Mirror next = b == m.last() ? m.reverse() : m;
        const int nb = b == m.last() ? next.first() : m.next(b);
        if (next.has_other(nb))
            store_->prefetch_ab(next.other_side(), next.other(nb));
    }
    BondShape shape;
    if (frozen_) {
        ops_.shape_of(b, psi, shape); // no solve — Ψ is the transported retained state
    }
    else {
        arrival_mark(ctx_, kArrPre);
        // The far isometry of this bond's prediction is read while the bond solves (after the
        // bond's own reads above, which the solve waits for).
        if (use_ooc_ && b != m.last() && rules_.predict && !m.other_untruncated(b))
            store_->prefetch_iso(!fwd, m.other(b));
        ops_.build(b, m.grow_dir(b), shape);
        const std::vector<double> eb = ops_.solve(b, psi);
        bond_e_ = weighted_sum(eb, ops_.weights());
        if (eb.size() > 1 && std::isfinite(ops_.theta_next()) && eb.back() < 1e17
            && ops_.theta_next() - eb.back() < gap_) {
            gap_ = ops_.theta_next() - eb.back();
            gap_bond_ = b;
        }
        if (ctx_.cfg.debug && ctx_.comm.root())
            std::fprintf(stderr, "  [E] %c s=%d b=%d eb=%.10f\n", m.tag(), sweep_, b, bond_e_);
        run_.bond_energy(m, b, eb, psi);
        if (law_on()) // the solved two-site vector this rank holds
            law_max("psi/host", "B", sb_doubles(psi) * 8.0);
    }
    ops_.release();
    // The opposite block was only needed by the solve. Measuring: it stays live for the visit,
    // which frees it.
    if (!measuring_ && m.has_other(b))
        ops_.free_block(!fwd, m.other(b));
    if (m.grows(b)) {
        double t0 = prof ? now() : 0;
        rss_phase_push("decimate");
        ctx_.mem.phase(MemPhase::Decimate);
        BlockC& C = ops_.isometries(fwd)[static_cast<std::size_t>(m.grown(b))];
        C = ops_.decimate(b, fwd, psi, shape, cfg_.max_bond, &bond_dw_, lam_, frozen_ ? kFrozenRankTol : 0.0);
        sweep_dw_ = std::max(sweep_dw_, bond_dw_);
        if (law_on()) { // this bond's isometry, and every isometry of the chain held in memory here
            law_max("iso/host", "B", blockc_bytes(C));
            double chain = 0.0;
            for (const bool side : {true, false})
                for (const BlockC& c : ops_.isometries(side))
                    chain += blockc_bytes(c);
            law_max("iso/chain", "B", chain);
        }
        if (res_)
            res_->states_kept = std::max(res_->states_kept, C.keptDim);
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
        ctx_.mem.phase(MemPhase::Grow);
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
                         sb_doubles(psi) * 8.0 / 1048576.0,
                         sb_doubles(pred_) * 8.0 / 1048576.0);
        if (ctx_.prof.deep() && use_ooc_) // leak probe: growing counts over bonds = a prefetch not
                                          // ensure'd / a save not freed
            std::fprintf(stderr,
                         "    [debug] ooc b=%d ready=%zu pending-saves=%zu\n",
                         b,
                         store_->ooc->ready_count(),
                         store_->ooc->pending_saves());
        ops_.save_block(fwd, m.grown(b));  // persist the grown block (carried into the next bond)
        ops_.free_block(fwd, m.source(b)); // its source is done this sweep (on disk)
        rss_phase_pop();
    }
    else if (measuring_) {
        ops_.measure(b, psi, nullptr, *measure_); // no decimation at the half's first bond: edge isometry
    }
    const double tp0 = prof ? now() : 0;
    // A prediction that builds the next bond's Hamiltonian books that time as build.
    const double build0 = tim_.build;
    rss_phase_push("predict");
    ctx_.mem.phase(MemPhase::Predict);
    // White's wavefunction transformation: project the converged Ψ into the next bond's basis as a
    // near-exact Davidson guess (harmless if wrong — the Davidson reconverges).
    if (b == m.last() || !rules_.predict) {
        pred_ = StateBlock(); // the half ends here
    }
    else {
        // The untruncated chain ends use the identity isometry, for the optimizer too: skipping them
        // would leave the next solve to a stale cross-sweep guess whose sector layout the re-grown
        // opposite side no longer matches — match_structure then zeroes it and the Davidson starts
        // from noise, which can converge to a stable wrong fixed point that poisons the edge
        // decimation.
        auto _iso = std::make_unique<CProfScope>("pred/iso");
        // The isometries this bond builds or reads; the others are referenced.
        BlockC fresh_edge, far_held;
        const BlockC& fresh = m.grows(b) ? ops_.isometries(fwd)[static_cast<std::size_t>(m.grown(b))]
                                         : (fresh_edge = ops_.edge_isometry(fwd));
        const BlockC& far = m.other_untruncated(b) ? (far_held = ops_.edge_isometry(!fwd))
                            : use_ooc_             ? (far_held = load_isometry(!fwd, m.other(b)))
                                                   : ops_.isometries(!fwd)[static_cast<std::size_t>(m.other(b))];
        _iso.reset();
        const BlockC& cs = fwd ? fresh : far;
        const BlockC& ce = fwd ? far : fresh;
        pred_ = ops_.predict(b, fwd, psi, cs, ce);
        if (law_on()) { // the isometries the prediction reads and the guess it leaves on this rank
            law_max("iso/predict", "B", blockc_bytes(cs) + blockc_bytes(ce));
            law_max("psi/pred", "B", sb_doubles(pred_) * 8.0);
        }
        // the norms over the ranks (a distributed state holds a part on each)
        const double pred_n = ctx_.cfg.debug && !pred_.empty() ? std::sqrt(psi_norms2(pred_, ctx_.dist)[0]) : 0.0;
        const double psi_n = ctx_.cfg.debug && !psi.empty() ? std::sqrt(psi_norms2(psi, ctx_.dist)[0]) : 0.0;
        if (ctx_.cfg.debug && ctx_.comm.root() && !psi.empty() && (pred_.empty() || pred_n < 1e-12))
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
                         psi_n);
    }
    if (prof)
        tim_.predict += now() - tp0 - (tim_.build - build0);
    rss_phase_pop();
    if (test_.check_prediction && !pred_.empty()) { // the guess this bond made for the next one
        const double q = ops_.guess_energy(b, fwd, pred_.root(0));
        *test_.prediction_error = std::max(*test_.prediction_error, std::fabs(q - bond_e_));
        if (cfg_.verbose)
            std::fprintf(stderr,
                         "[su2]   guess: norm² %.12f  Rayleigh %.12f  (bond E %.12f)\n",
                         dot(pred_.root(0), pred_.root(0)),
                         q,
                         bond_e_);
    }
    rss_peaks_line(b);
    if (b == m.last() && ckpt_ && ckpt_->on())
        centre_ = psi; // the state the next half starts from
    if (store_) {
        if (m.grows(b)) { // OOC: persist the fresh isometry (the opposite half's prediction reloads it)
            if (fwd)
                store_->save_free_cs(m.grown(b));
            else
                store_->save_free_ce(m.grown(b));
        }
        // Half hand-off: the opposite half that follows starts at this bond with unchanged bases,
        // so the converged (frozen: transported) Ψ is its exact seed; its cross-sweep warm start is
        // a full sweep staler and its sector layout no longer matches after this half's re-grows.
        if (b == m.last()) {
            if (use_ooc_)
                store_->save_guess(fwd ? "Gb" : "Gf", b, psi);
            else
                store_->warm(!fwd)[static_cast<std::size_t>(b)] = psi;
        }
        store_->save_free_warm(fwd, b); // OOC: persist this bond's converged warm start, free RAM
    }
    // Per-bond trim: the bond's freed transients (OOC deserialization, downloads, plan build) would
    // otherwise be retained by the glibc arena and stack into a host peak that dwarfs the live set.
    arrival_mark(ctx_, kArrSave);
    malloc_trim_if_supported();
    arrival_mark(ctx_, kArrTrim);
    cost_dump_bond(ctx_, sweep_, m.tag(), b);
    if (store_)
        store_->drop(m.other_side(), m.other(b));
    if (ctx_.dev.gpu && ctx_.prof.per_bond())
        std::fprintf(stderr,
                     "  [mem-forecast] b=%d predicted/measured GiB: %s\n",
                     b,
                     mem_forecast_line(ops_.forecast(), MemPhase::Hydrate, MemPhase::Grow).c_str());
    bond_line(m.tag(), b, bsnap);
    run_.end_bond(m, b, bond_e_, bond_dw_);
    ops_.end_bond();
}

void BondStep::root_gap_check(const Mirror& m) {
    if (frozen_ || !store_ || ops_.nroots() < 2)
        return;
    const int b = m.last();
    const bool fwd = m.fwd();
    // The final state is the copy the half handed on to the opposite one.
    if (use_ooc_)
        store_->load_warm(!fwd, b);
    StateBlock probe = store_->warm(!fwd)[static_cast<std::size_t>(b)];
    if (use_ooc_)
        store_->warm(!fwd)[static_cast<std::size_t>(b)] = StateBlock();
    if (probe.empty())
        return;
    RssPhase _p("root-gap");
    mem_report_flush(); // the last bond's record; the check is no bond of the sweeps
    ctx_.mem.end_bond();
    ops_.begin_bond();
    ctx_.mem.phase(MemPhase::Hydrate);
    if (store_->ab_off())
        store_->hydrate_ab_bond(b >= 1 ? &store_->ensure_l(b - 1) : nullptr,
                                b - 1,
                                false,
                                b <= cfg_.K - 3 ? &store_->ensure_r(b + 2) : nullptr,
                                b + 2,
                                false);
    BondShape shape;
    ops_.build(b, 0, shape);
    const int k = probe.nroots();
    probe.roots.emplace_back(); // the root above starts from the lowest diagonal
    probe.weights.push_back(0.0);
    const std::vector<double> e = ops_.solve_roots(b, probe);
    ops_.release();
    ops_.end_bond();
    if (m.has_other(b))
        ops_.free_block(!fwd, m.other(b));
    ops_.free_block(fwd, m.source(b));
    const double gap = e[static_cast<std::size_t>(k)] - e[static_cast<std::size_t>(k) - 1];
    if (res_)
        res_->root_gap = gap;
    if (!ctx_.comm.root())
        return;
    if (gap < kRootGapWarn)
        std::fprintf(stderr,
                     "[compop] warning: the root above the %d solved ones lies %.2e Ha above the highest at the "
                     "final bond %d: the state average depends on which of the two the run keeps\n",
                     k,
                     gap,
                     b);
    else if (ctx_.prof.on())
        std::fprintf(stderr, "  root gap at the final bond %d: %.6e Ha above root %d\n", b, gap, k - 1);
}

void run_sweeps(const RunContext& ctx,
                BondStep& step,
                BondOps& ops,
                SweepRun& run,
                const NoiseSchedule& noise,
                int K,
                int n_sweeps,
                int dir0,
                bool frozen,
                bool measure) {
    int last = -1; // the direction of the last half: 1 forward, 0 backward
    for (int sweep = 0; sweep < n_sweeps; ++sweep) {
        // Per-sweep Davidson threshold: the leading dav_warm_sweeps sweeps run at the looser
        // dav_rtol_warm (opt-in; 0 = off), the rest at dav_rtol.
        const Config& cfg = ctx.cfg;
        const double dav_rtol =
            (cfg.dav_rtol_warm > 0 && sweep < cfg.dav_warm_sweeps) ? cfg.dav_rtol_warm : cfg.dav_rtol;
        run.begin_sweep(sweep);
        // One half-sweep per iteration, alternating direction (even = forward for a fresh run; dir0
        // flips a resumed run) — the Block2 sweep-counting convention. Each half visits every
        // bond once; energy, discarded weight and timings are reported per half, labelled with its
        // direction. A run may end on either chain end.
        const bool fwd = ((sweep + dir0) % 2 == 0);
        // The measurement visit runs only on the run's last sweep (a forward half).
        const bool measuring = measure && fwd && sweep == n_sweeps - 1;
        // The perturbative-noise amplitude of this sweep (rank-uniform, so the noise mix in the
        // decimation stays collective); a frozen sweep transports a finished state, never perturbed.
        const double lam = noise.at(sweep, frozen);
        ops.begin_sweep(dav_rtol, lam, sweep); // the guess jitter uses the same amplitude
        step.half(Mirror(fwd, K), sweep, measuring, lam);
        last = fwd ? 1 : 0;
        if (run.end_sweep(sweep, fwd, lam, step.sweep_dw()))
            break;
    }
    if (last >= 0 && !frozen)
        step.root_gap_check(Mirror(last == 1, K));
}

} // namespace compop
