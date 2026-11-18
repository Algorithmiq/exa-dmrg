#include "compop/sweep/su2_report.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/matvec/executor.hpp"  // gpu_bs_*_peak_bytes — the device peaks of the summary
#include "compop/sweep/sweep_prof.hpp" // renorm_doubles — the store sizes of the summary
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

// A section's resource accounting (the warm-up, a sweep): opened with the section, fed every bond's
// blocks, closed by the summary.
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

struct Su2Report::Meter : SectionMeter {};

Su2Report::Su2Report(const RunContext& ctx, Su2Ops& ops, ConvergenceMonitor& conv, int n_sweeps, bool verbose)
    : ctx_(ctx),
      ops_(ops),
      conv_(conv),
      n_sweeps_(n_sweeps),
      verbose_(verbose),
      summary_(ctx.prof.on()),
      meter_(std::make_unique<Meter>()) {}

Su2Report::~Su2Report() = default;

void Su2Report::run_begin(int K, int n_elec, int two_s, int max_bond) const {
    if (verbose_)
        std::fprintf(stderr,
                     "[compop] sym=SU(2) · K=%d N=%d 2S=%d · M=%d multiplets · bond solve and grow on the %s\n",
                     K,
                     n_elec,
                     two_s,
                     max_bond,
                     ctx_.dev.gpu && gpu_available() ? "device" : "host");
}

void Su2Report::warmup(const StartState& start) {
    if (start.kind == StartKind::Resume)
        return;
    if (summary_)
        meter_->open();
    ops_.warmup(start, [&](const RenormBlock& from, const RenormBlock& grown) {
        if (summary_)
            meter_->bond(from, grown);
    });
    if (summary_)
        meter_->summary(ctx_.comm, "Warm-up");
}

void Su2Report::run_end() const {
    if (!verbose_)
        return;
    std::fprintf(stderr, "[compop] SU(2) run: host peak VmHWM %.0f MB\n", rss_vmhwm_mb());
    if (ctx_.prof.on())
        cprof_print(); // the phase buckets of this run, descending
}

void Su2Report::begin_sweep(int sweep) {
    sweep_ = sweep;
    t_sweep_ = cprof_now();
    if (summary_)
        meter_->open();
    emin_ = 0.0;
    mult_sweep_ = states_sweep_ = 0;
    first_ = true;
    conv_.begin_sweep(sweep);
}

void Su2Report::begin_bond(const Mirror& /*m*/, int b) {
    t_bond_ = cprof_now();
    const RenormBlock& Lb = ops_.left_of(b);
    const RenormBlock& Rb = ops_.right_of(b);
    if (summary_)
        meter_->bond(Lb, Rb);
    // the bond's block sizes, taken now: out of core the grow releases its source block
    l_mult_ = Lb.dim();
    l_states_ = su2_state_count(Lb);
    r_mult_ = Rb.dim();
    r_states_ = su2_state_count(Rb);
}

void Su2Report::bond_energy(const Mirror& /*m*/, int /*b*/, const std::vector<double>& e, const StateBlock& /*psi*/) {
    conv_.bond(e);
    const double sa = weighted_sum(e, ops_.weights());
    if (first_ || sa < emin_)
        emin_ = sa;
    first_ = false;
}

void Su2Report::end_bond(const Mirror& /*m*/, int b, double e, double dw) {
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

bool Su2Report::end_sweep(int sweep, bool fwd, double lam, double dw) {
    if (verbose_)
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

} // namespace compop
