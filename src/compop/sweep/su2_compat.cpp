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
      meter_(std::make_unique<Meter>()) {}

Su2Compat::~Su2Compat() = default;

BondRules Su2Compat::rules() const {
    BondRules r;
    r.decimate_at_ends = true;
    r.edge_prediction = false;
    r.predict = !dense_;
    r.decimate_grow_scope = "su2/decimate+grow";
    return r;
}

// A retained state replaces the warm-up: its environment chain IS a right-canonical MPS of this
// chain. `isometries_only` (the restart path) keeps only the isometries — the blocks were
// renormalized against different integrals — and rebuilds the blocks through them.
void Su2Compat::start() {
    const int K = K_;
    const int cap = test_ && test_->lossless_warmup
                        ? (1 << 30)
                        : (opts_.warmup_bond > 0 ? std::min(opts_.warmup_bond, max_bond_) : max_bond_);
    const bool resume = keep_ && keep_->valid() && !keep_->isometries_only;
    const bool trial = keep_ && keep_->valid() && keep_->isometries_only;
    if ((resume || trial) && keep_->sym != SymMode::SU2)
        throw std::runtime_error("run_dmrg: the retained state was built in the Abelian mode — "
                                 "a spin-adapted run cannot resume from it");
    if (resume && keep_->use_ooc != opts_.ooc)
        throw std::runtime_error("run_dmrg: the retained state was built with a different out-of-core setting");
    // Out of core every grown block is written through to the pager as it is made, so the pager
    // always holds the whole chain; a block is evicted (emptied) when the sweep moves past it and
    // reloaded on demand. A resumed run inherits the retained state's pager, whose scratch holds
    // its chain.
    std::unique_ptr<BlockPager> pager;
    if (opts_.ooc) {
        if (resume && keep_->pager)
            pager = std::move(keep_->pager);
        else
            pager = std::make_unique<BlockPager>(opts_.scratch_dir.empty() ? ooc_scratch_root() : opts_.scratch_dir);
    }
    ops_ = std::make_unique<Su2Ops>(ctx_,
                                    ints_,
                                    K,
                                    SZ{n_elec_, two_s_},
                                    fd_.ecore,
                                    cap,
                                    dense_,
                                    verbose_,
                                    std::move(pager));
    ops_->set_rtol(opts_.cfg.dav_rtol);
    Su2Ops& ops = *ops_;
    if (resume) {
        ops.R = keep_->Rblk;
        ops.CR = keep_->CenvBc;
        ops.L = keep_->Lblk;
        ops.CL = keep_->CsysBc;
        ops.R.resize(static_cast<std::size_t>(K));
        ops.L.resize(static_cast<std::size_t>(K));
        ops.CR.resize(static_cast<std::size_t>(K));
        ops.CL.resize(static_cast<std::size_t>(K));
        return;
    }
    ops.init_ends();
    if (summary_)
        meter_->open();
    {
        CProfScope _tw("su2/warmup");
        for (int k = K - 2; k >= 2; --k) {
            if (trial) {
                // take the retained isometry at this site; the block is rebuilt through it
                const BlockC& C = keep_->CenvBc[static_cast<std::size_t>(k)];
                if (C.empty() || C.blockDim != ops.ensure_r(k + 1).dim())
                    throw std::runtime_error("run_dmrg: the trial chain's isometry at site " + std::to_string(k)
                                             + " does not fit the rebuilt block");
                ops.warm_env(k, &C);
            }
            else {
                ops.warm_env(k, nullptr);
            }
            if (summary_)
                meter_->bond(ops.ensure_r(k + 1), ops.R[static_cast<std::size_t>(k)]);
            ops.save_r(k);
            ops.free_r(k + 1); // the sweep reloads it when it gets there
        }
    }
    if (summary_)
        meter_->summary(ctx_.comm, "Warm-up");
}

RunResult Su2Compat::run() {
    if (K_ < 4)
        throw std::runtime_error("run_dmrg: SU(2) needs at least four orbitals");
    start();
    if (verbose_)
        std::fprintf(stderr,
                     "[compop] sym=SU(2) · K=%d N=%d 2S=%d · M=%d multiplets · bond solve and grow on the %s\n",
                     K_,
                     n_elec_,
                     two_s_,
                     max_bond_,
                     ctx_.dev.gpu && gpu_available() ? "device" : "host");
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
    BondStep step(ctx_, cfg, rules(), *ops_, *this, nullptr, nullptr, nullptr, nullptr, bt);
    run_sweeps(ctx_, step, *ops_, *this, noise_, K_, n_sweeps_, /*dir0=*/0, /*frozen=*/false, /*measure=*/false);
    if (measure_)
        measurement_pass();
    if (verbose_) {
        std::fprintf(stderr, "[compop] SU(2) run: host peak VmHWM %.0f MB\n", rss_vmhwm_mb());
        if (ctx_.prof.on())
            cprof_print(); // the phase buckets of this run, descending
    }
    if (keep_)
        retain();
    RunResult res;
    res.energy = energy_;
    res.discarded = discarded_;
    res.sweeps = static_cast<int>(sweep_energies_.size());
    res.converged = converged_;
    if (res.sweeps >= 3)
        res.last_de = sweep_energies_.back() - sweep_energies_[static_cast<std::size_t>(res.sweeps) - 3];
    res.sweep_energies = sweep_energies_;
    res.sweep_noise.assign(sweep_energies_.size(), 0.0);
    res.last_bond_energies = bond_energies_;
    res.states_kept = states_kept_;
    if (keep_) {
        keep_->isometries_only = false;
        keep_->uhf = fd_.uhf;
        keep_->order = opts_.site_order;
        res.retained_bond = keep_->psi_bond;
        res.retained_fwd = keep_->psi_fwd;
    }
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
    bond_energies_.clear();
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
    bond_energies_.push_back(e);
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

bool Su2Compat::end_sweep(int sweep, bool fwd, double /*lam*/, double dw) {
    sweep_energies_.push_back(emin_);
    energy_ = emin_;
    discarded_ = dw;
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
    // Each direction against its own predecessor, and BOTH must have settled — consecutive halves
    // end at opposite chain ends, whose bond-energy floors differ, and one direction can stand still
    // while the other descends (see ConvergenceMonitor).
    const double e_conv = opts_.e_conv;
    auto settled = [&](int s) {
        return s >= 2
               && std::fabs(sweep_energies_[static_cast<std::size_t>(s)]
                            - sweep_energies_[static_cast<std::size_t>(s) - 2])
                      < e_conv;
    };
    if (e_conv > 0.0 && sweep + 1 >= opts_.e_conv_min_sweeps && settled(sweep) && settled(sweep - 1)) {
        converged_ = true;
        if (verbose_)
            std::fprintf(stderr,
                         "[compop] converged after sweep %d/%d (both directions settled to %.1e)\n",
                         sweep + 1,
                         n_sweeps_,
                         e_conv);
        return true;
    }
    return false;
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
            double dw = 0.0;
            BlockC C;
            {
                CProfScope _t("su2/decimate+grow");
                ctx_.mem.phase(MemPhase::Decimate);
                C = ops.decimate(b, true, psi, shape, max_bond_, &dw, 0.0);
                ctx_.mem.phase(MemPhase::Grow);
                ops.grow(b, true, C);
                ops.save_l(b);
            }
            const BlockC& Ce = ops.CR[static_cast<std::size_t>(b + 2)]; // up to the edge site's own
            if (!Ce.empty() && !dense_)
                g = ops.predict(b, true, psi, C, Ce);
            ops.free_l(b - 1);
            ops.free_r(b + 2);
        }
        ops.end_bond();
    }
    if (summary_)
        meter_->summary(ctx_.comm, "Measurement pass");
    psi_last_ = std::move(last_psi);
    psi_bond_ = last_bond;
    finish_abelian({&meas}); // the caller's observables finish with the caller
}

// Retain the chain the measurements read: the environment chain (a right-canonical MPS of this
// Hamiltonian) plus the system chain and the final state.
void Su2Compat::retain() {
    RetainedState& st = *keep_;
    Su2Ops& ops = *ops_;
    st.K = K_;
    st.n_elec = n_elec_;
    st.two_sz = two_s_;
    st.max_bond = max_bond_;
    st.use_ooc = opts_.ooc;
    st.pager = std::move(ops.pager); // with OOC the chain lives in this scratch (empty blocks below)
    st.sym = SymMode::SU2;
    st.isometries_only = false;
    st.Lblk = ops.L;
    st.Rblk = ops.R;
    st.CsysBc = ops.CL;
    st.CenvBc = ops.CR;
    st.psi0 = psi_last_.empty() ? last_state_ : psi_last_;
    st.psi_bond = psi_last_.empty() ? last_bond_solved_ : psi_bond_;
    st.psi_fwd = last_forward_;
    st.guessF.clear();
    st.guessB.clear();
}

} // namespace compop
