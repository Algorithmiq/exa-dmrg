#include "compop/sweep/driver.hpp"
#include "compop/backend/memory.hpp"

#include "compop/memory/query.hpp"
#include "compop/sweep/solver_internal.hpp"
#include "compop/util/malloc_compat.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "compop/algebra/dotblocks.hpp" // build_env_dotblocks / materialize_env (warm-up)
#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp" // gpu_available
#include "compop/backend/transfer.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/gpu_layout.hpp" // kGpuDeviceAuto
#include "compop/comm/mpi.hpp"        // communicator activation, σ-Allreduce, Ψ/options broadcast
#include "compop/core/coupled.hpp"    // couple/coupled_labels — the dot-extended basis of a block
#include "compop/core/linalg.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/decimate/renorm_bs.hpp" // BlockC, blockc_from_dense, predict_*_bs (block-sparse renorm)
#include "compop/heff/comp.hpp"
#include "compop/matvec/executor.hpp"    // gpu_bs_vram_peak_bytes()
#include "compop/measure/observable.hpp" // BondVisitor — the measurement sweep's observables
#include "compop/memory/forecast.hpp"
#include "compop/memory/report.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/solver/bond_solve.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/store/async_ooc.hpp"   // async write-back + prefetch (arXiv:2311.02854 §3, Fig. 1c)
#include "compop/store/block_pager.hpp" // out-of-core renorm-block paging
#include "compop/store/renorm_block.hpp"
#include "compop/store/residency.hpp"
#include "compop/sweep/bond_step.hpp"
#include "compop/sweep/caps.hpp"
#include "compop/sweep/chain_store.hpp"
#include "compop/sweep/checkpoint.hpp"
#include "compop/sweep/convergence.hpp"
#include "compop/sweep/noise.hpp"
#include "compop/sweep/ops_su2.hpp"
#include "compop/sweep/ops_u1.hpp"
#include "compop/sweep/retained.hpp"
#include "compop/sweep/run_setup.hpp"
#include "compop/sweep/start_state.hpp"
#include "compop/sweep/su2_report.hpp"
#include "compop/sweep/sweep_forecast.hpp"
#include "compop/sweep/sweep_prof.hpp"
#include "compop/sweep/warmup.hpp"
#include "compop/util/bsprof.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/rssmark.hpp"

namespace compop {

namespace {

// Steady-clock wall seconds (phase timing).
double steady_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// A run's side of its sweeps from functions.
struct SweepRunFns final : SweepRun {
    std::function<void(int)> begin;
    std::function<void(const std::vector<double> &)> energy;
    std::function<bool(int, bool, double, double)> end;
    void begin_sweep(int sweep) override { begin(sweep); }
    void bond_energy(const Mirror & /*m*/,
                     int /*b*/,
                     const std::vector<double> &e,
                     const StateBlock & /*psi*/) override {
        energy(e);
    }
    bool end_sweep(int sweep, bool fwd, double lam, double dw) override { return end(sweep, fwd, lam, dw); }
};

} // namespace

RunResult run_dmrg(const FCIDUMP &fd,
                   int n_elec,
                   int two_sz,
                   int max_bond,
                   int n_sweeps,
                   const RunOptions &opts_in,
                   RetainedState *keep,
                   BondVisitor *measure,
                   SweepTestOptions *test) {
    const int K = fd.norb;
    const Integrals ints{&fd};
    // The run's context: rank 0's options and configuration on every rank, the owner maps, the
    // symmetry mode, the device, the device collectives, the capacities and the verbosity
    // (run_setup.hpp). Collective.
    const std::unique_ptr<RunEnv> env = make_run_context(fd, n_sweeps, opts_in);
    const RunContext &ctx = *env->ctx;
    const RunOptions &opts = env->opts;
    const NoiseSchedule &noise = *env->noise;
    const bool root = ctx.comm.root();
    // The run's roots and their weights (rank 0's options, so every rank throws alike).
    const std::vector<double> weights = run_weights(opts);
    mem_report_roots(static_cast<int>(weights.size()));
    const bool use_gpu = ctx.dev.gpu;
    // The spin-adapted run: the same sweeps over the coupled-basis pieces (ops_su2.hpp), with its
    // own warm-up seed and reports (su2_report.hpp); the observables see every bond uncoupled. Its
    // bond solve and grow run on the device when asked; above one rank the terms are distributed
    // over replicated blocks. The A/B offload, the cre/des windows, the device stash and the
    // distributed stores are the Abelian run's.
    const bool su2 = ctx.sym.spin_adapted();
    if (su2 && K < 4)
        throw std::runtime_error("run_dmrg: SU(2) needs at least four orbitals");
    if (!su2 && test && (test->dense_solve || test->lossless_warmup || test->check_prediction))
        throw std::invalid_argument("run_dmrg: the test modes are available in SU(2) mode only");
    // How the run starts: from scratch, or from the retained state in `keep` (a resume or a trial
    // start, start_state.hpp), which the run hands back through the same hook at return.
    const StartState start = StartState::of(keep, ctx.sym.kind, K, n_elec, two_sz, opts.ooc, n_sweeps);
    // The run's energies and its e_conv stop (convergence.hpp).
    ConvergenceMonitor conv(opts.e_conv,
                            opts.e_conv_min_sweeps,
                            start.mixed_first,
                            n_sweeps,
                            measure != nullptr,
                            weights);
    // A trial start from a save continues the saved run when it runs on the save's integrals, roots,
    // weights and bond dimension: it then reports the lowest energy over both parts. Every rank reads
    // the same save and holds rank 0's integrals, so the ranks agree without a collective.
    if (start.trial() && keep->record.valid()) {
        if (keep->record.continued_by(integral_fingerprint(fd), weights, max_bond))
            conv.carry(keep->record.energy, keep->record.energies);
        else if (root && ctx.prof.on())
            std::fprintf(stderr,
                         "[compop] the save's energy belongs to other integrals, weights or bond dimension; "
                         "the run reports its own\n");
    }
    // Comp-op shells (comp_shell): on by default; the matvec executor forms the
    // comp-op values (the GPU in d_op, the host executor once per bond).
    // cfg.no_compshell forces the materialized build (comp-ops built on the
    // host) — same binary, so a single run toggles the forming in isolation
    // (build_comp / matvec cost + VRAM).
    const bool comp_shell = !opts.cfg.no_compshell;
    // The run's verbosity drives the matvec's and the grow's device timers, the host construction
    // buckets and the level the scattered per-bond markers ([vram]/[COMPB]/[PLAN]...) print at; the
    // spin-adapted run reports its own phase buckets.
    publish_profiling(ctx.prof, /*device_timers=*/!su2);
    const bool prof = ctx.prof.on();
    const bool deep = ctx.prof.deep();
    const auto now = steady_now;     // wall-clock helper
    SweepTimers &tim = ctx.prof.tim; // cumulative per-phase wall seconds
    const double t_all0 = prof ? now() : 0;

    auto complement = [&](int lo, int hi) { return complement_orbs(K, lo, hi); };
    // The chain's blocks (Lblk[k] = {0..k}, Rblk[k] = {k..K-1}), isometries and warm starts, out
    // of core on the pager with the A/B spill of the host offload (chain_store.hpp). A resume takes
    // over the retained pager, whose scratch holds the retained blocks, and the retained chains.
    ChainStore store(ctx, K, opts, start.retained() ? keep : nullptr, weights);
    if (start.retained())
        store.adopt_chains(*keep, start.trial(), start.trial_sys());
    bool use_ooc = store.ooc_on();
    // ---- Profiling summary (profiling>=1): a per-sweep / warm-up block with
    // mem/VRAM + a timing tree, printed by sweep_prof.cpp. The wrappers close
    // over the sweep state the printer cannot see: the ooc waits, the resident
    // block arrays and the scratch directory.
    auto take_snap = [&](ProfSnap &snap) { prof_take_snap(snap, tim, store.save_wait_s(), store.load_wait_s()); };
    // Called on every rank (prof_emit_summary runs the per-rank mem gather + the
    // aggregate-GPU throughput allreduce as collectives, then prints on rank 0
    // only). scratch_mb walks this rank's scratch subdir; the summary sums the
    // per-rank sizes to the run's total footprint.
    auto emit_summary = [&](const char *label,
                            double energy,
                            const ProfSnap &a,
                            const ProfSnap &b,
                            double dw = std::numeric_limits<double>::quiet_NaN(),
                            double de = std::numeric_limits<double>::quiet_NaN(),
                            const char *energy_note = nullptr) {
        prof_emit_summary(ctx, label, energy, a, b, store.scratch_mb(), use_ooc, dw, de, energy_note);
        // The scratch by kind of file (collective: every rank reaches the summary).
        store.scratch_by_kind(root);
    };
    // Distributed cre/des device region (cd_device mode): re-filled per bond by the bond build or
    // cd_window_open, resolved by every GpuBondCtx chain as its last resort (compop_cd_ctx_set
    // below). Cleared on exit, before the context it names goes.
    GpuBondCtx cd_ctx;
    cd_ctx.set_mem_tag(MemTag::CdRegion);
    if (!su2)
        compop_cd_ctx_set(&cd_ctx);
    struct CdCtxClear {
        ~CdCtxClear() { compop_cd_ctx_set(nullptr); }
    } cd_ctx_clear;
    // Distributed cre/des in a frozen sweep or a trial warm-up: no solve opens the per-bond device
    // region, yet the grow's new-site cross terms and the RDM pass read foreign values. Device mode
    // opens the region the solve would open (the values stay on the GPU — the grow resolves them
    // there, the pass fetches single operators from it); the host fallback hydrates the full union
    // in place.
    auto cd_window_open = [&](RenormBlock *L, RenormBlock *R) {
        if (use_gpu && cd_device_mode(ctx.cfg, ctx.comm.size)) {
            compop_hydrate_cd_device(L, R, cd_ctx);
            compop_hydrate_cd_wait();
        }
        else {
            if (L)
                compop_hydrate_cd(*L, /*force_host=*/true);
            if (R)
                compop_hydrate_cd(*R, /*force_host=*/true);
        }
    };
    // The cre/des window of a trial warm-up grow from X onto site p. In device mode it is the
    // sweep's: the full region when it is small, else (compop_cd_prepare) only the operators the grow
    // reads, streamed slice by slice, since a full region of a large block does not fit the device.
    auto cd_grow_window_open = [&](RenormBlock &X, bool sysSide, int p) {
        if (use_gpu && cd_device_mode(ctx.cfg, ctx.comm.size)) {
            if (compop_cd_prepare(sysSide ? &X : nullptr, sysSide ? nullptr : &X, &X, p, cd_ctx))
                compop_cd_stream_run(static_cast<std::size_t>(std::max(1L, ctx.cfg.cd_stream_slice)),
                                     [](const double *, std::size_t, std::size_t) {});
            else
                compop_hydrate_cd_wait();
        }
        else {
            cd_window_open(sysSide ? &X : nullptr, sysSide ? nullptr : &X);
        }
    };
    ProfSnap snap_run0; // baseline before the warm-up (all accumulators ≈ 0)
    if (prof)
        take_snap(snap_run0);

    ctx.mem.phase(MemPhase::Warmup);
    // The warm-up the start needs (warmup.hpp): a cold one derives each isometry from the block
    // Hamiltonian, capped at the seed dimension (RunOptions::warmup_bond, else max_bond), a trial
    // start takes its chain's. The spin-adapted ops do their own (Su2Ops::warmup).
    const int warmup_cap = opts.warmup_bond > 0 ? std::min(opts.warmup_bond, max_bond) : max_bond;
    const bool verbose_su2 = su2 && ((ctx.prof.on() && root) || std::getenv("COMPOP_SU2_VERBOSE"));
    const bool dense = test && test->dense_solve;
    std::unique_ptr<Su2Ops> su2_ops;
    std::unique_ptr<Su2Report> su2_report;
    if (su2) {
        const int cap = test && test->lossless_warmup ? (1 << 30) : warmup_cap;
        su2_ops = std::make_unique<Su2Ops>(ctx, ints, K, SZ{n_elec, two_sz}, fd.ecore, cap, dense, verbose_su2, store);
        su2_ops->set_rtol(opts.cfg.dav_rtol);
        su2_report = std::make_unique<Su2Report>(ctx, *su2_ops, conv, n_sweeps, verbose_su2);
        su2_report->warmup(start);
    }
    else {
        BlockHSeeder cold(ctx, ints, K, n_elec, warmup_cap);
        ChainSeeder chain;
        Warmup warmup(ctx, K, ints, store, cd_grow_window_open);
        if (warmup.run(start, start.trial() ? static_cast<WarmupSeeder &>(chain) : cold) && prof) {
            // All ranks (emit_summary runs collectives; only rank 0 prints). The warm-up is the
            // phase that runs out of memory or stalls at large M, so its summary doubles as the
            // progress marker.
            ProfSnap snap_w;
            take_snap(snap_w);
            emit_summary("Warmup", std::nan(""), snap_run0, snap_w);
        }
        warmup.finish();
    }
    // The memory forecast: the chain's shapes as the store holds them; `regrow` replaces the side a
    // sweep has not grown yet by its extrapolation to max_bond.
    bool swept[2] = {false, false}; // a sweep has grown the L / R side
    auto forecast_in = [&](int regrow) {
        SweepForecastIn fi;
        fi.cfg = &ctx.cfg;
        fi.K = K;
        fi.target = SZ(n_elec, two_sz);
        fi.nroots = static_cast<int>(weights.size());
        fi.np = ctx.comm.size;
        fi.ooc = store.ooc_on();
        fi.ab_offload = store.ab_off();
        fi.cd_device = use_gpu && cd_device_mode(ctx.cfg, ctx.comm.size);
        fi.cap = ctx.mem.capacity();
        fi.host_base = ctx.mem.host_base();
        fi.L.resize(static_cast<std::size_t>(K));
        fi.R.resize(static_cast<std::size_t>(K));
        for (int i = 0; i < K; ++i) {
            fi.L[static_cast<std::size_t>(i)] = store.shape('L', i);
            fi.R[static_cast<std::size_t>(i)] = store.shape('R', i);
        }
        if (regrow >= 0) {
            SweepForecastIn ex = fi;
            extrapolated_chain(K, fi.target, max_bond, ctx.cfg.plan_forecast, ex);
            (regrow == 0 ? fi.L : fi.R) = regrow == 0 ? ex.L : ex.R;
            fi.extrapolated = true;
        }
        return fi;
    };
    // ooc not given: the forecast before the first sweep reads extrapolated shapes, so a host peak
    // above the host room turns out of core only under plan_strict = 1 and is a warning otherwise
    if (opts.ooc_auto && !use_ooc && use_gpu && !su2 && measure == nullptr && !start.retained()
        && ctx.cfg.plan_forecast != 0 && n_sweeps > 0) {
        SweepForecastIn fi = forecast_in(-1);
        extrapolated_chain(K, fi.target, max_bond, ctx.cfg.plan_forecast, fi);
        std::size_t host = 0;
        for (const bool fwd : {true, false})
            for (const BondFit &r : forecast_sweep(fi, fwd))
                host = std::max(host, r.host);
        const std::size_t room = plan_host_room(fi.cap);
        if (room > 0 && host > room) {
            const bool turn = ctx.cfg.plan_strict == 1;
            if (root)
                std::fprintf(stderr,
                             "[mem-plan] %s: the forecast before the first sweep holds %.1f GiB of host memory "
                             "with every block in memory, %.1f GiB to plan with%s\n",
                             turn ? "out of core" : "warning",
                             host / 1073741824.0,
                             room / 1073741824.0,
                             turn ? "" : " (extrapolated shapes; ooc=True or COMPOP_PLAN_STRICT=1 runs out of core)");
            if (turn) {
                store.enable_ooc(opts.scratch_dir);
                use_ooc = true;
            }
        }
    }

    // Two centre sites at (b, b+1): system {0..b-1}, env {b+2..K-1}; superblocks
    // sysSuper={0..b}, envSuper={b+1..K-1}. SVD of Ψ splits the b|b+1 bond.
    // Vacuum boundary block: the "L block" of bond 0 and the "R block" of bond
    // K-2, so the edge bonds run through the same dot-block path as the interior
    // (no separate edge kernel). Complementary ops for every orbital (a superset
    // of what any edge bond requests).
    const RenormBlock vac = init_vacuum_block(complement(-1, -1));

    // A measuring run is a frozen canonicalization sweep: the Davidson solve is skipped entirely
    // and Ψ is only transported, bond by bond, through its own freshly decimated isometries. The
    // decimation of the transported two-site state is exact (the retained MPS already has rank ≤
    // max_bond across every cut, so the discarded weight is roundoff) and yields the state's own
    // Schmidt basis — the blocks re-grown through it are basis-consistent with Ψ at every bond. The
    // visitor therefore measures the retained MPS itself, with no re-optimization and no additional
    // truncation (and no matvec cost). Both halves of a two-half measurement run (forward-retained
    // states transport back first) are frozen.
    const bool frozen = measure != nullptr;
    // The bond work of the run's symmetry: the Abelian ops keep the cross-bond device stash of the
    // grown blocks' A,B and the per-bond forming contexts (ops_u1.hpp).
    std::unique_ptr<U1Ops> u1_ops;
    if (!su2)
        u1_ops = std::make_unique<U1Ops>(ctx,
                                         K,
                                         n_elec,
                                         two_sz,
                                         ints,
                                         fd.ecore,
                                         vac,
                                         opts,
                                         comp_shell,
                                         frozen,
                                         store,
                                         cd_ctx,
                                         cd_window_open);
    SymmetryOps &ops = su2 ? static_cast<SymmetryOps &>(*su2_ops) : *u1_ops;
    ops.set_weights(weights);
    // The memory report reads the forecast of every bond; the run's end writes the last one.
    ctx.mem.set_forecast(&ops.forecast());
    // The run's end: the report writes the last bond, the bond's plan and forecast go with the
    // ops, and the decisions checked against the plans are summed up.
    struct ReportEnd {
        const RunContext &ctx;
        ~ReportEnd() {
            mem_report_run_end();
            ctx.mem.set_bond_plan(nullptr);
            ctx.mem.clear_solve_plan();
            ctx.mem.set_bond_forecast(nullptr);
            if (ctx.mem.shadow_checks() > 0 && (ctx.comm.root() || ctx.mem.shadow_differs() > 0))
                std::fprintf(stderr,
                             "[plan-shadow] rank %d: %ld decisions checked against the bond plans, %ld differ\n",
                             ctx.comm.rank,
                             ctx.mem.shadow_checks(),
                             ctx.mem.shadow_differs());
        }
    } report_end{ctx};
    // This rank's scratch files by kind after a half sweep, into the report.
    auto report_disk = [&](int sweep, bool fwd) {
        if (!mem_report_on())
            return;
        std::size_t by[kScratchKinds];
        store.scratch_kind_bytes(by);
        mem_report_disk(sweep, fwd, by);
    };

    RunResult res;
    // Warm-start storage (store.warm): the converged two-site wavefunction at each bond, kept per
    // sweep direction (forward and backward visit a bond in different L/R bases) and reused as the
    // Davidson initial guess on the next sweep.
    // A fresh run starts forward; a resumed run continues the alternation of its state.
    const int dir0 = start.dir0;
    // Measurement-sweep contract (BondVisitor): the visitor runs on the run's last
    // sweep, which must be a forward half, and the run must not stop early — the
    // caller (the session's measurement sweep) sizes n_sweeps accordingly and
    // keeps e_conv off.
    if (measure && ((n_sweeps - 1 + dir0) % 2 != 0))
        throw std::runtime_error("run_dmrg: the measurement visitor requires the "
                                 "last sweep to be forward");
    if (measure && opts.e_conv > 0)
        throw std::runtime_error("run_dmrg: the measurement visitor requires e_conv off");
    // A retained state's warm starts and Ψ seed the first sweep.
    if (start.retained())
        start.seed(*keep, store, K);
    // Collective-throughput report (opt-in): the reference an exchange rate is
    // read against. Once per process, before the sweeps, so a killed diagnostic
    // run still has the numbers.
    if (opts.cfg.net_probe) {
        static bool probed = false;
        if (!probed) {
            probed = true;
            compop_net_probe();
        }
    }
    store.set_sweep_phase(); // from here, OOC disk I/O is the recurring (async-hidable) sweep traffic
    // The isometries of every half of a solving sweep, saved as it ends (checkpoint.hpp).
    const Checkpointer ckpt(ctx,
                            frozen ? std::string() : opts.checkpoint_dir,
                            K,
                            SZ{n_elec, two_sz},
                            opts.site_order,
                            conv,
                            fd,
                            max_bond);
    // The run around its sweeps: the convergence monitor, the profiling summaries and the trims.
    ProfSnap sw_a;
    SweepRunFns hooks;
    hooks.begin = [&](int sweep) {
        // Sweep-entry VRAM ledger (profiling>=2): what is held as the sweep begins — the figure
        // that decides whether the coming mid-chain bonds keep their formed sets resident. A
        // climb across sweeps here is a retention bug's first symptom.
        if (ctx.prof.per_bond() && use_gpu) {
            std::fprintf(stderr,
                         "  [vram3] sweep %d entry: free %.0f of %.0f MB · mv-pool %.0f · "
                         "scratch %.0f · staging %.0f · cd %.0f · ab %.0f · stash %.0f MB"
                         "\n",
                         sweep + 1,
                         mem_device_free() / 1048576.0,
                         mem_device_total() / 1048576.0,
                         gpu_bs_pool_bytes() / 1048576.0,
                         gpu_region_scratch_bytes() / 1048576.0,
                         gpu_hr_staging_bytes() / 1048576.0,
                         cd_ctx.resident_bytes() / 1048576.0,
                         store.ab_ctx().resident_bytes() / 1048576.0,
                         u1_ops->stash_mb());
        }
        // Per-sweep summary: snapshot every accumulator at the sweep top; the delta at the bottom
        // (emit_summary) is this sweep's cost. Reads are cheap (once/sweep) — no perf impact.
        if (prof)
            take_snap(sw_a);
        conv.begin_sweep(sweep);
        ctx.prof.store = StorePeaks(); // the block-store capacity figures
        rss_reset();                   // peak-RSS-phase tracker (shared, common/rssmark)
    };
    hooks.energy = [&](const std::vector<double> &e) { conv.bond(e); };
    hooks.end = [&](int sweep, bool fwd_half, double noise_lam, double sweep_dw) {
        report_disk(sweep, fwd_half);
        // The sweep's energy against its same-direction predecessor and the stop decision
        // (collective).
        const bool converged = conv.end_sweep(noise_lam, sweep_dw);
        if (prof) { // per-half summary: all ranks (collectives inside); rank 0 prints the tree
            const std::string label =
                NoiseSchedule::label(sweep, n_sweeps, fwd_half, noise_lam, opts.cfg.noise_jitter != 0);
            ProfSnap sw_b;
            take_snap(sw_b);
            // During an excluded (mixed-basis) resumed first sweep the run has no energy yet — the
            // sweep's own minimum is shown instead, and said so next to it: the two sides sit at
            // different bond dimensions there, so the effective Hamiltonian is not a projection of
            // H and its lowest eigenvalue is no upper bound. Such a sweep can print below the
            // variational energy, and nothing else in the log would explain it.
            emit_summary(label.c_str(),
                         conv.summary_energy(),
                         sw_a,
                         sw_b,
                         sweep_dw,
                         conv.last_de(),
                         conv.mixed(sweep) ? "not variational: left and right bases sit at different bond "
                                             "dimensions until the resume completes"
                                           : nullptr);
        }
        // The next sweep's memory on the shapes this one left; a side no sweep has grown yet is
        // extrapolated.
        swept[fwd_half ? 0 : 1] = true;
        if (use_gpu && !frozen && !converged && sweep + 1 < n_sweeps) {
            const int next = fwd_half ? 1 : 0; // the side the next sweep grows
            plan_forecast(forecast_in(swept[next] ? -1 : next), !fwd_half, /*both=*/false, root, ctx.prof.per_bond());
        }
        if (converged) {
            conv.note_converged(n_sweeps, root);
            // The sweep-boundary trim below still runs via the loop exit path — break
            // here would skip it for the final sweep's transients, so trim first.
            malloc_trim_if_supported();
            return true;
        }
        // Sweep-boundary trim (unconditional — outside the prof guard, so production runs benefit
        // too). Return the sweep's freed per-bond transients to the OS: without it the glibc arena
        // retains them and RSS climbs sweep-over-sweep while only a fraction is live. The sweep
        // boundary is a low point, and malloc_trim madvise-releases free pages across the whole
        // arena, so it reclaims the scattered block-sparse frees. Reclaim reported at profiling>=3.
        const double rss_before_trim = deep ? rss_vmrss_mb() : 0.0;
        malloc_trim_if_supported();
        if (deep)
            std::fprintf(stderr,
                         "    [debug] sweep-end RSS %.0f MB -> after malloc_trim %.0f MB "
                         "(drop = reclaimable per-bond churn)\n",
                         rss_before_trim,
                         rss_vmrss_mb());
        return false;
    };
    // The bond step of both directions (bond_step.hpp). The spin-adapted run's test modes: the dense
    // reference solve without a prediction, and the energy of every predicted guess.
    BondStepConfig step_cfg;
    step_cfg.K = K;
    step_cfg.max_bond = max_bond;
    step_cfg.n_sweeps = n_sweeps;
    step_cfg.verbose = verbose_su2;
    BondRules rules;
    BondTest bt;
    if (su2) {
        rules.predict = !dense;
        rules.decimate_grow_scope = "su2/decimate+grow";
        if (test && test->check_prediction) {
            bt.check_prediction = true;
            bt.prediction_error = &test->prediction_error;
        }
        su2_report->run_begin(K, n_elec, two_sz, max_bond);
    }
    // Before the first sweep: both directions on the extrapolated shapes (the scaled forecast shows
    // the conservative one's summary first).
    if (use_gpu && !su2 && !frozen && ctx.cfg.plan_forecast != 0 && n_sweeps > 0) {
        if (ctx.cfg.plan_forecast == 2 && root) {
            SweepForecastIn fc = forecast_in(-1);
            extrapolated_chain(K, fc.target, max_bond, 1, fc);
            std::vector<BondFit> rows = forecast_sweep(fc, dir0 == 0);
            const std::vector<BondFit> back = forecast_sweep(fc, dir0 != 0);
            rows.insert(rows.end(), back.begin(), back.end());
            std::fprintf(stderr, "[mem-plan] conservative:\n%s", forecast_table(rows, fc, ctx.prof.per_bond()).c_str());
        }
        SweepForecastIn fi = forecast_in(-1);
        extrapolated_chain(K, fi.target, max_bond, ctx.cfg.plan_forecast, fi);
        plan_forecast(fi, dir0 == 0, /*both=*/true, root, ctx.prof.per_bond());
    }
    SweepRun &run = su2 ? static_cast<SweepRun &>(*su2_report) : hooks;
    BondStep step(ctx, step_cfg, rules, ops, run, &store, &ckpt, &res, measure, bt);
    run_sweeps(ctx, step, ops, run, noise, K, n_sweeps, dir0, frozen, measure != nullptr);
    RssPhase _teardown("run/teardown"); // names a fault in the run's own wind-down for the crash report
    store.ab_ctx().release_buffer();    // the last bond's A/B window (idle through measurement otherwise)
    conv.fill(res);
    if (su2) // the spin-adapted run counts its bond dimension in states
        res.states_kept = su2_report->states_kept();
    // The final state sits at the end of the last executed sweep (early convergence stops before
    // n_sweeps - 1): bond K-2 after a forward half, bond 0 after a backward one.
    res.retained_fwd = res.sweeps > 0 && ((res.sweeps - 1 + dir0) % 2 == 0);
    res.retained_bond = res.retained_fwd ? K - 2 : 0;
    conv.warn_unconverged(n_sweeps, root);
    if (su2)
        su2_report->run_end();
    else if (prof && root) { // compact run total (the per-sweep summaries above carry
                             // the breakdown)
        const double T_total = now() - t_all0;
        const double t_os = store.save_wait_s();
        const double t_ol = store.load_wait_s();
        std::fprintf(stderr, "\n################## Run total ##################\n");
        std::fprintf(stderr,
                     "  %d sweep(s) + warmup: %.1f s wall · final E %.10f Ha · "
                     "VmHWM %.0f MB\n",
                     res.sweeps,
                     T_total,
                     res.energy,
                     rss_vmhwm_mb());
        if (use_ooc)
            std::fprintf(stderr,
                         "  ooc async residual wait (not hidden behind compute): "
                         "save %.1f · load %.1f s "
                         "(%.0f%% of runtime)\n",
                         t_os,
                         t_ol,
                         T_total > 0 ? 100.0 * (t_os + t_ol) / T_total : 0.0);
        std::fflush(stderr);
    }
    rss_sampler_stop(); // the memory sampler thread ends with the run (atexit
                        // covers exception exits)
    // Session keep-hook: hand the end-of-run state to the caller instead of
    // tearing it down — the retained MPS (isometry chains + final bond-0 Ψ) and
    // the stored blocks (OOC scratch or RAM) back the on-demand measurements
    // (compop/session.hpp). Without a session everything unwinds at return as
    // before (the pager removes the scratch directory).
    if (keep) {
        keep->K = K;
        keep->n_elec = n_elec;
        keep->two_sz = two_sz;
        keep->max_bond = max_bond;
        keep->use_ooc = use_ooc;
        keep->vac = vac;
        keep->isometries_only = false; // the run rebuilt the blocks — a complete state again
        keep->trial_sys = false;
        keep->record = EnergyRecord();                // consumed: a later run does not continue the save
        keep->sym = su2 ? SymMode::SU2 : SymMode::U1; // the labels; unrestricted integrals do not change them
        keep->uhf = fd.uhf;
        keep->order = opts.site_order;
        keep->psi_fwd = res.retained_fwd;
        keep->psi_bond = res.retained_bond;
        store.release(*keep, keep->psi_fwd, keep->psi_bond);
    }
    return res;
}

std::vector<double> run_weights(const RunOptions &opts) {
    const int k = opts.nroots;
    if (k < 1 || k > kMaxRoots)
        throw std::invalid_argument("run_dmrg: nroots = " + std::to_string(k) + ", the run solves for 1.."
                                    + std::to_string(kMaxRoots) + " roots");
    if (opts.weights.empty())
        return std::vector<double>(static_cast<std::size_t>(k), 1.0 / k);
    if (static_cast<int>(opts.weights.size()) != k)
        throw std::invalid_argument("run_dmrg: " + std::to_string(opts.weights.size()) + " weights for "
                                    + std::to_string(k) + " roots");
    double sum = 0.0;
    for (const double w : opts.weights) {
        if (!std::isfinite(w) || w < 0.0)
            throw std::invalid_argument("run_dmrg: the weights must be finite and not negative");
        sum += w;
    }
    if (!(sum > 0.0))
        throw std::invalid_argument("run_dmrg: the weights sum to zero");
    std::vector<double> w = opts.weights;
    for (double &x : w)
        x /= sum;
    return w;
}

RunOptions RunOptions::from_env() {
    RunOptions o; // o.cfg is already environment-initialized (default member
                  // initializer)
    if (const char *e = std::getenv("COMPOP_SYM"))
        o.sym = sym_mode_from_name(e);
    const auto on = [](const char *name) {
        const char *e = std::getenv(name);
        return e && *e && std::strcmp(e, "0") != 0;
    };
    o.gpu = on("COMPOP_GPU");
    o.ooc = on("COMPOP_OOC");
    o.ooc_auto = std::getenv("COMPOP_OOC") == nullptr;
    // profiling is a Python-kwarg-only knob (int 0-3) — intentionally not read
    // from the environment.
    if (const char *e = std::getenv("COMPOP_WARMUP_BOND"))
        o.warmup_bond = std::atoi(e);
    if (const char *e = std::getenv("COMPOP_E_CONV"))
        o.e_conv = std::atof(e);
    if (const char *e = std::getenv("COMPOP_GPU_DEVICE"))
        o.gpu_device = std::strcmp(e, "auto") == 0 ? kGpuDeviceAuto : std::atoi(e);
    // gpu_chunk_doubles / plan_batch / n_threads / scratch_dir stay at defaults
    // (0/0/0/""): the U/V and batch env overrides live in cfg
    // (COMPOP_GPU_CHUNK_DOUBLES / COMPOP_PLAN_BATCH), the thread count inherits
    // OMP_NUM_THREADS, and the pager resolves COMPOP_SCRATCH itself.
    return o;
}

RunResult run_dmrg(const FCIDUMP &fd, int n_elec, int two_sz, int max_bond, int n_sweeps) {
    return run_dmrg(fd, n_elec, two_sz, max_bond, n_sweeps, RunOptions::from_env());
}

} // namespace compop
