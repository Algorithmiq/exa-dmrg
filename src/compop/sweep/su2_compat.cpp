#include "compop/sweep/su2_compat.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/memory.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/matvec/executor.hpp" // gpu_bs_*_peak_bytes — the device peaks of the summary
#include "compop/measure/abelian_view.hpp"
#include "compop/measure/spin_entropy.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/store/block_pager.hpp"
#include "compop/sweep/sweep_prof.hpp" // renorm_doubles — the store sizes of the summary
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/rssmark.hpp"

namespace compop {
namespace {

// The phases of the resource summary: cprof buckets, indented where they nest in the one above.
struct SummaryPhase {
    const char* label;
    const char* bucket;
};
constexpr SummaryPhase kSummaryPhases[] = {
    {"warm-up", "su2/warmup"},
    {"build_heff", "su2/build_heff"},
    {"solve", "su2/solve"},
    {"  plan", "su2/solve/plan"},
    {"  upload+form", "su2/solve/upload+form"},
    {"  davidson", "su2/solve/davidson"},
    {"  davidson (host)", "su2/solve/davidson-host"},
    {"decimate+grow", "su2/decimate+grow"},
    {"  grow recipe", "su2/grow/recipe"},
    {"  grow device", "su2/grow/device"},
    {"  grow host", "su2/grow/host"},
    {"predict", "su2/predict"},
    {"measure", "su2/uncouple+measure"},
};
constexpr int kNumSummaryPhases = static_cast<int>(sizeof(kSummaryPhases) / sizeof(kSummaryPhases[0]));

// The stores of the largest bond of a section: the two blocks the bond read, per family.
struct BondStores {
    RbB L, R;
    std::size_t total() const { return L.total() + R.total(); }
};

// A section's resource accounting (the warm-up, a sweep, the measurement pass): opened with the
// section, fed every bond's blocks, closed by the summary.
struct SectionMeter {
    double t0 = 0.0;
    double phase0[kNumSummaryPhases] = {};
    BondStores peak;
    void open() {
        rss_reset();
        t0 = cprof_now();
        for (int i = 0; i < kNumSummaryPhases; ++i)
            phase0[i] = cprof_get(kSummaryPhases[i].bucket);
        peak = BondStores();
    }
    void bond(const RenormBlock& L, const RenormBlock& R) {
        BondStores b{renorm_doubles(L), renorm_doubles(R)};
        if (b.total() > peak.total())
            peak = b;
    }
    // Collective: every rank contributes its peaks, rank 0 prints.
    void summary(const Comm& mpi, const char* label) const {
        const double mb = 1.0 / 1048576.0, d2mb = 8.0 * mb;
        const RbB& L = peak.L;
        const RbB& R = peak.R;
        constexpr int kLoc = 12;
        const double loc[kLoc] = {rss_peak_mb(),
                                  rss_vmhwm_mb(),
                                  gpu_bs_op_peak_bytes() * mb,
                                  gpu_bs_vram_peak_bytes() * mb,
                                  L.total() * d2mb,
                                  R.total() * d2mb,
                                  (L.cd + R.cd) * d2mb,
                                  (L.A + R.A) * d2mb,
                                  (L.B + R.B) * d2mb,
                                  (L.P + R.P + L.Q + R.Q) * d2mb,
                                  (L.S + R.S) * d2mb,
                                  (L.H + R.H) * d2mb};
        std::vector<double> all(static_cast<std::size_t>(kLoc) * mpi.size);
        compop_gather_double(loc, kLoc, all.data());
        if (mpi.rank != 0)
            return;
        std::fprintf(stderr, "\n################## SU(2) %s summary ##################\n", label);
        for (int r = 0; r < mpi.size; ++r) {
            const double* a = &all[static_cast<std::size_t>(kLoc) * r];
            std::fprintf(stderr,
                         "  Rank %d: Host RAM peak %.0f MB · VmHWM %.0f MB   device op-pool peak %.0f MB · "
                         "total peak %.0f MB\n",
                         r,
                         a[0],
                         a[1],
                         a[2],
                         a[3]);
        }
        const RssPeaks ph = rss_phase_peaks_sweep();
        if (!ph.empty()) {
            std::string line;
            char buf[160];
            for (std::size_t i = 0; i < ph.size() && i < 6; ++i) {
                std::snprintf(buf, sizeof buf, "%s%s %.0f MB", i ? " · " : "", ph[i].first.c_str(), ph[i].second);
                line += buf;
            }
            std::fprintf(stderr, "  Host RAM peak by phase (rank 0): %s\n", line.c_str());
        }
        std::fprintf(stderr,
                     "  Block stores (largest bond, rank 0): L %.0f MB + R %.0f MB = cre/des %.0f · A %.0f · "
                     "B %.0f · P/Q %.0f · S %.0f · H %.0f MB\n",
                     all[4],
                     all[5],
                     all[6],
                     all[7],
                     all[8],
                     all[9],
                     all[10],
                     all[11]);
        std::fprintf(stderr, "  Timings (wall %.1f s)\n", cprof_now() - t0);
        for (int i = 0; i < kNumSummaryPhases; ++i) {
            const double d = cprof_get(kSummaryPhases[i].bucket) - phase0[i];
            if (d >= 0.05)
                std::fprintf(stderr, "    %-22s %8.1f s\n", kSummaryPhases[i].label, d);
        }
        std::fflush(stderr);
    }
};
} // namespace

struct Su2Compat::Meter : SectionMeter {};

namespace {
// The start a spin-adapted run takes from `keep`; a retained state of the Abelian mode is refused.
StartState start_of(const RetainedState* keep, int K, int n_elec, int two_s, bool ooc, int n_sweeps) {
    if (keep && keep->valid() && keep->sym != SymMode::SU2)
        throw std::runtime_error("run_dmrg: the retained state was built in the Abelian mode — "
                                 "a spin-adapted run cannot resume from it");
    return StartState::of(keep, K, n_elec, two_s, ooc, n_sweeps);
}
} // namespace

Su2Compat::Su2Compat(const RunContext& ctx,
                     const FCIDUMP& fd,
                     int n_elec,
                     int two_s,
                     int max_bond,
                     int n_sweeps,
                     const RunOptions& opts,
                     const NoiseSchedule& noise,
                     RetainedState* keep,
                     BondVisitor* measure,
                     SweepTestOptions* test)
    : ctx_(ctx),
      fd_(fd),
      ints_{&fd},
      K_(fd.norb),
      n_elec_(n_elec),
      two_s_(two_s),
      max_bond_(max_bond),
      n_sweeps_(n_sweeps),
      opts_(opts),
      noise_(noise),
      verbose_((ctx.prof.on() && ctx.comm.root()) || std::getenv("COMPOP_SU2_VERBOSE")),
      summary_(ctx.prof.on()),
      dense_(test && test->dense_solve),
      keep_(keep),
      measure_(measure),
      test_(test),
      start_(start_of(keep, fd.norb, n_elec, two_s, opts.ooc, n_sweeps)),
      meter_(std::make_unique<Meter>()),
      conv_(opts.e_conv, opts.e_conv_min_sweeps, start_.mixed_first, n_sweeps, /*frozen=*/false) {}

Su2Compat::~Su2Compat() = default;

BondRules Su2Compat::rules() const {
    BondRules r;
    r.predict = !dense_;
    r.decimate_grow_scope = "su2/decimate+grow";
    return r;
}

// The start of the run (start_state.hpp): a resume takes over the retained chains and skips the
// warm-up; a trial start keeps only the retained isometries of one side and rebuilds that side's
// blocks through them; a fresh run grows the environment blocks of sites K-2..1, each through the
// isometry the warm-up derives and stores for the first sweep's prediction.
void Su2Compat::start() {
    const int K = K_;
    const int cap = test_ && test_->lossless_warmup
                        ? (1 << 30)
                        : (opts_.warmup_bond > 0 ? std::min(opts_.warmup_bond, max_bond_) : max_bond_);
    store_ = std::make_unique<ChainStore>(ctx_, K, opts_, start_.retained() ? keep_ : nullptr);
    if (start_.retained())
        store_->adopt_chains(*keep_, start_.trial(), start_.trial_sys());
    ChainStore& store = *store_;
    ops_ = std::make_unique<Su2Ops>(ctx_, ints_, K, SZ{n_elec_, two_s_}, fd_.ecore, cap, dense_, verbose_, store);
    ops_->set_rtol(opts_.cfg.dav_rtol);
    Su2Ops& ops = *ops_;
    if (start_.kind == StartKind::Resume)
        return;
    const bool trial = start_.trial();
    ops.init_ends();
    if (summary_)
        meter_->open();
    if (start_.trial_sys()) {
        // The system chain's blocks, rebuilt through its isometries; the run starts backward.
        CProfScope _tw("su2/warmup");
        for (int k = 1; k <= K - 3; ++k) {
            const BlockC C = store.isometry(/*sys=*/true, k);
            if (C.empty() || !C.sysSide || C.blockDim != ops.ensure_l(k - 1).dim())
                throw std::runtime_error("run_dmrg: the trial chain's isometry at site " + std::to_string(k)
                                         + " does not fit the rebuilt block");
            ops.warm_sys(k, C);
            if (summary_)
                meter_->bond(ops.ensure_l(k - 1), store.Lblk[static_cast<std::size_t>(k)]);
            ops.save_l(k);
            ops.free_l(k - 1);
            store.save_free_cs(k); // the backward prediction reloads it
        }
        ops.free_r(K - 1); // loaded on demand at backward bond K-3
        ops.free_l(K - 3); // the last warm-up block, on disk; the sweep loads L blocks on demand
        if (summary_)
            meter_->summary(ctx_.comm, "Warm-up");
        return;
    }
    {
        CProfScope _tw("su2/warmup");
        for (int k = K - 2; k >= 1; --k) {
            if (trial) {
                // take the retained isometry at this site; the block is rebuilt through it
                const BlockC C = store.isometry(/*sys=*/false, k);
                if (C.empty() || C.sysSide || C.blockDim != ops.ensure_r(k + 1).dim())
                    throw std::runtime_error("run_dmrg: the trial chain's isometry at site " + std::to_string(k)
                                             + " does not fit the rebuilt block");
                ops.warm_env(k, &C);
            }
            else {
                ops.warm_env(k, nullptr);
            }
            if (summary_)
                meter_->bond(ops.ensure_r(k + 1), store.Rblk[static_cast<std::size_t>(k)]);
            ops.save_r(k);
            ops.free_r(k + 1);     // the sweep reloads it when it gets there
            store.save_free_ce(k); // the forward prediction reloads it
        }
    }
    ops.free_l(0); // loaded on demand at forward bond 1
    ops.free_r(1); // the last warm-up block, on disk; the sweep loads R blocks on demand
    if (summary_)
        meter_->summary(ctx_.comm, "Warm-up");
}

RunResult Su2Compat::run() {
    if (K_ < 4)
        throw std::runtime_error("run_dmrg: SU(2) needs at least four orbitals");
    start();
    if (start_.retained())
        start_.seed(*keep_, *store_, K_);
    if (verbose_)
        std::fprintf(stderr,
                     "[compop] sym=SU(2) · K=%d N=%d 2S=%d · M=%d multiplets · bond solve and grow on the %s\n",
                     K_,
                     n_elec_,
                     two_s_,
                     max_bond_,
                     ctx_.dev.gpu && gpu_available() ? "device" : "host");
    store_->set_sweep_phase();
    BondStepConfig cfg;
    cfg.K = K_;
    cfg.max_bond = max_bond_;
    cfg.n_sweeps = n_sweeps_;
    cfg.verbose = verbose_;
    BondTest bt;
    if (test_ && test_->check_prediction) {
        bt.check_prediction = true;
        bt.prediction_error = &test_->prediction_error;
    }
    // The isometries of every half of a solving run, saved as it ends (checkpoint.hpp).
    const Checkpointer ckpt(ctx_,
                            measure_ ? std::string() : opts_.checkpoint_dir,
                            K_,
                            SZ{n_elec_, two_s_},
                            opts_.site_order);
    BondStep step(ctx_, cfg, rules(), *ops_, *this, store_.get(), &ckpt, nullptr, nullptr, bt);
    run_sweeps(ctx_, step, *ops_, *this, noise_, K_, n_sweeps_, start_.dir0, /*frozen=*/false, /*measure=*/false);
    RunResult res;
    conv_.fill(res);
    conv_.warn_unconverged(n_sweeps_, ctx_.comm.root());
    res.energy = energy_;
    res.states_kept = states_kept_;
    // The final state sits at the end of the last half: bond K-2 after a forward one, bond 0 after a
    // backward one; the measurement pass leaves it at bond K-2.
    res.retained_fwd = res.sweeps > 0 && ((res.sweeps - 1 + start_.dir0) % 2 == 0);
    res.retained_bond = res.retained_fwd ? K_ - 2 : 0;
    if (measure_) {
        measurement_pass();
        res.retained_fwd = true;
        res.retained_bond = K_ - 2;
    }
    if (verbose_) {
        std::fprintf(stderr, "[compop] SU(2) run: host peak VmHWM %.0f MB\n", rss_vmhwm_mb());
        if (ctx_.prof.on())
            cprof_print(); // the phase buckets of this run, descending
    }
    if (keep_)
        retain(res.retained_fwd, res.retained_bond);
    return res;
}

void Su2Compat::begin_sweep(int sweep) {
    sweep_ = sweep;
    t_sweep_ = cprof_now();
    if (summary_)
        meter_->open();
    emin_ = 0.0;
    mult_sweep_ = states_sweep_ = 0; // the largest bond block of this sweep, in both currencies
    first_ = true;
    conv_.begin_sweep(sweep);
}

void Su2Compat::begin_bond(const Mirror& /*m*/, int b) {
    t_bond_ = cprof_now();
    const RenormBlock& Lb = ops_->left_of(b);
    const RenormBlock& Rb = ops_->right_of(b);
    if (summary_)
        meter_->bond(Lb, Rb);
    // the bond's block sizes, taken now: out of core the grow releases its source block
    l_mult_ = Lb.dim();
    l_states_ = su2_state_count(Lb);
    r_mult_ = Rb.dim();
    r_states_ = su2_state_count(Rb);
}

void Su2Compat::bond_energy(const Mirror& m, int b, double e, const DotBlockVec& psi) {
    conv_.bond(e);
    last_state_ = psi;
    last_bond_solved_ = b;
    last_forward_ = m.fwd();
    if (first_ || e < emin_)
        emin_ = e;
    first_ = false;
}

void Su2Compat::end_bond(const Mirror& /*m*/, int b, double e, double dw) {
    if (verbose_)
        std::fprintf(stderr,
                     "[su2] sweep %d bond %d: L %d (%d states)  R %d (%d states)  E = %.12f  dw %.2e  it %d  "
                     "%.1f s\n",
                     sweep_,
                     b,
                     l_mult_,
                     l_states_,
                     r_mult_,
                     r_states_,
                     e,
                     dw,
                     ctx_.prof.bond_iterations,
                     cprof_now() - t_bond_);
    states_kept_ = std::max(states_kept_, std::max(l_states_, r_states_));
    mult_sweep_ = std::max(mult_sweep_, std::max(l_mult_, r_mult_));
    states_sweep_ = std::max(states_sweep_, std::max(l_states_, r_states_));
}

bool Su2Compat::end_sweep(int sweep, bool fwd, double lam, double dw) {
    energy_ = emin_;
    if (verbose_) // the bond dimension in both currencies: multiplets kept and the states they span
        std::fprintf(stderr,
                     "[compop] Sweep %d/%d (%s): E = %.10f  dw = %.2e  M = %d multiplets (%d states)  %.1f s\n",
                     sweep + 1,
                     n_sweeps_,
                     fwd ? "forward" : "backward",
                     emin_,
                     dw,
                     mult_sweep_,
                     states_sweep_,
                     cprof_now() - t_sweep_);
    if (summary_) {
        char label[64];
        std::snprintf(label, sizeof label, "Sweep %d/%d (%s)", sweep + 1, n_sweeps_, fwd ? "forward" : "backward");
        meter_->summary(ctx_.comm, label);
        sweep_ledger_phase_report(ctx_);
    }
    // The sweep against its same-direction predecessor and the stop decision (collective).
    if (!conv_.end_sweep(lam, dw))
        return false;
    conv_.note_converged(n_sweeps_, ctx_.comm.root());
    return true;
}

// One more forward pass, a frozen canonicalization of the state: the first bond holds it (the last
// sweep's own state when that sweep ended there, solved otherwise) and every later bond receives it
// TRANSPORTED through the pass's freshly decimated isometries, without a solve, so every bond
// measures the same state. The decimation of a transported state is exact: its environment part
// lies in the span of the environment chain, which has at most max_bond multiplets across every
// cut. A bond without an isometry to transport through (a chain that never swept backward) is
// solved instead. Each bond hands its Abelian view (abelian_view.hpp) to the U(1) observables (their
// bond index is this loop's b): they read a two-site state and the blocks' stored operators, and
// both exist in the Abelian representation of the M = S component. The run measures ⟨S²⟩ and the
// entropies of its own next to the caller's observables.
void Su2Compat::measurement_pass() {
    Su2Ops& ops = *ops_;
    ops.set_rtol(opts_.cfg.dav_rtol);
    const SZ target{n_elec_, two_s_};
    const int nb = K_ - 1;
    SpinEntropy meas(K_, /*uhf=*/false);
    BondVisitor visit;
    visit.add(meas);
    visit.add(*measure_);
    ChainStore& store = *store_;
    DotBlockVec g;
    if (last_bond_solved_ == 0 && !last_forward_)
        g = last_state_;
    DotBlockVec last_psi;
    int last_bond = 0;
    if (summary_)
        meter_->open();
    for (int b = 0; b < nb; ++b) {
        trace_bond_mark(-1, /*fwd=*/true, b);
        const RenormBlock& Lb = ops.left_of(b);
        const RenormBlock& Rb = ops.right_of(b);
        if (summary_)
            meter_->bond(Lb, Rb);
        ctx_.mem.end_bond();
        ctx_.mem.phase(MemPhase::Matvec);
        BondShape shape;
        ops.build(b, 0, shape);
        const SU2Heff& h = ops.heff();
        DotBlockVec psi;
        if (g.empty())
            ops.solve(b, psi);
        else
            psi = std::move(g);
        CProfScope _tu("su2/uncouple+measure");
        const AbelianBond ab = abelian_view(psi, h.cbL, h.cbR, Lb, Rb, target);
        visit_abelian(ctx_, visit, ab, b);
        last_psi = psi;
        last_bond = b;
        g = DotBlockVec();
        if (b + 1 < nb) {
            // The single-site blocks at the chain ends stay: the identity carries the state there.
            BlockC C;
            if (b == 0) {
                C = ops.edge_isometry(/*sys=*/true);
            }
            else {
                double dw = 0.0;
                CProfScope _t("su2/decimate+grow");
                ctx_.mem.phase(MemPhase::Decimate);
                C = ops.decimate(b, true, psi, shape, max_bond_, &dw, 0.0);
                ctx_.mem.phase(MemPhase::Grow);
                ops.grow(b, true, C);
                ops.save_l(b);
            }
            const BlockC Ce = b + 2 == K_ - 1 ? ops.edge_isometry(/*sys=*/false) : store.isometry(/*sys=*/false, b + 2);
            if (!dense_)
                g = ops.predict(b, true, psi, C, Ce);
            if (b > 0)
                store.save_free_cs(b);
            ops.free_l(b - 1);
            ops.free_r(b + 2);
        }
        ops.end_bond();
    }
    if (summary_)
        meter_->summary(ctx_.comm, "Measurement pass");
    // The pass's last state is the retained one.
    if (store.ooc_on())
        store.save_guess("Gf", last_bond, last_psi);
    else
        store.warm(true)[static_cast<std::size_t>(last_bond)] = std::move(last_psi);
    finish_abelian({&meas}); // the caller's observables finish with the caller
}

// Retain the chain the measurements read, its final state at bond psi_bond after a forward
// (psi_fwd) or backward half.
void Su2Compat::retain(bool psi_fwd, int psi_bond) {
    RetainedState& st = *keep_;
    st.K = K_;
    st.n_elec = n_elec_;
    st.two_sz = two_s_;
    st.max_bond = max_bond_;
    st.use_ooc = opts_.ooc;
    st.sym = SymMode::SU2;
    st.isometries_only = false;
    st.trial_sys = false;
    st.uhf = fd_.uhf;
    st.order = opts_.site_order;
    st.psi_fwd = psi_fwd;
    st.psi_bond = psi_bond;
    store_->release(st, psi_fwd, psi_bond);
}

} // namespace compop
