#include "compop/sweep/sweep_su2.hpp"
#include "compop/backend/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/executor.hpp" // gpu_bs_*_peak_bytes — the device peaks of the summary
#include "compop/matvec/plan_su2.hpp"
#include "compop/measure/abelian_view.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/solver/bond_solve.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/solver/davidson_host.hpp"
#include "compop/store/block_pager.hpp"
#include "compop/sweep/ops_su2.hpp"
#include "compop/sweep/retained.hpp"
#include "compop/sweep/solver_internal.hpp"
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
    void summary(const char* label) const {
        const auto& mpi = compop_mpi();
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

SU2SweepResult run_dmrg_su2(const FCIDUMP& fd, int n_elec, int two_s, int max_bond, int n_sweeps) {
    SU2SweepOptions o;
    o.max_bond = max_bond;
    o.n_sweeps = n_sweeps;
    o.dense_solve = true;
    o.warmup_cap = 1 << 30; // lossless warm-up
    return run_dmrg_su2(fd, n_elec, two_s, o);
}

SU2SweepResult run_dmrg_su2(const FCIDUMP& fd,
                            int n_elec,
                            int two_s,
                            const SU2SweepOptions& o,
                            const Distribution& dist) {
    const SymModeScope scope(SymMode::SU2);
    const Integrals ints{&fd};
    const int K = fd.norb;
    if (K < 4)
        throw std::runtime_error("run_dmrg_su2: at least four orbitals");
    const int max_bond = o.max_bond;
    const int cap = o.warmup_cap > 0 ? o.warmup_cap : max_bond;
    const SZ target{n_elec, two_s};
    const bool verbose = o.verbose || std::getenv("COMPOP_SU2_VERBOSE");
    // Blocks: L[k] = {0..k}, R[k] = {k..K-1}; the chain edges are the vacuum block, so every bond
    // b = 0..K-2 is the regular (L[b-1] | b | b+1 | R[b+2]) two-site problem — the U(1) driver's
    // bond numbering, which the measurement passes index by.
    // A retained state replaces the warm-up: its environment chain IS a right-canonical MPS of
    // this chain. `isometries_only` (the restart path) keeps only the isometries — the blocks
    // were renormalized against different integrals — and rebuilds the blocks through them.
    const bool resume = o.keep && o.keep->valid() && !o.keep->isometries_only;
    const bool trial = o.keep && o.keep->valid() && o.keep->isometries_only;
    if ((resume || trial) && o.keep->sym != SymMode::SU2)
        throw std::runtime_error("run_dmrg_su2: the retained state was built in the Abelian mode — "
                                 "a spin-adapted run cannot resume from it");
    if (resume && o.keep->use_ooc != o.ooc)
        throw std::runtime_error("run_dmrg_su2: the retained state was built with a different out-of-core setting");
    // Out-of-core: every grown block is written through to the pager as it is made, so the pager
    // always holds the whole chain; a block is evicted (emptied) when the sweep moves past it and
    // reloaded on demand. A resumed run inherits the retained state's pager, whose scratch holds
    // its chain.
    std::unique_ptr<BlockPager> pager;
    if (o.ooc) {
        if (resume && o.keep->pager)
            pager = std::move(o.keep->pager);
        else
            pager = std::make_unique<BlockPager>(o.scratch_dir.empty() ? ooc_scratch_root() : o.scratch_dir);
    }
    Su2Ops ops(ints, K, target, fd.ecore, cap, o.gpu, o.dense_solve, verbose, dist, std::move(pager));
    ops.set_rtol(o.dav_rtol);
    SectionMeter meter; // the resource summary's accounting (o.summary)
    if (resume) {
        ops.R = o.keep->Rblk;
        ops.CR = o.keep->CenvBc;
        ops.L = o.keep->Lblk;
        ops.CL = o.keep->CsysBc;
        ops.R.resize(static_cast<std::size_t>(K));
        ops.L.resize(static_cast<std::size_t>(K));
        ops.CR.resize(static_cast<std::size_t>(K));
        ops.CL.resize(static_cast<std::size_t>(K));
    }
    else {
        ops.init_ends();
        if (o.summary)
            meter.open();
        {
            CProfScope _tw("su2/warmup");
            for (int k = K - 2; k >= 2; --k) {
                if (trial) {
                    // take the retained isometry at this site; the block is rebuilt through it
                    const BlockC& C = o.keep->CenvBc[static_cast<std::size_t>(k)];
                    if (C.empty() || C.blockDim != ops.ensure_r(k + 1).dim())
                        throw std::runtime_error("run_dmrg_su2: the trial chain's isometry at site " + std::to_string(k)
                                                 + " does not fit the rebuilt block");
                    ops.warm_env(k, &C);
                }
                else {
                    ops.warm_env(k, nullptr);
                }
                if (o.summary)
                    meter.bond(ops.ensure_r(k + 1), ops.R[static_cast<std::size_t>(k)]);
                ops.save_r(k);
                ops.free_r(k + 1); // the sweep reloads it when it gets there
            }
        }
        if (o.summary)
            meter.summary("Warm-up");
    }
    SU2SweepResult res;
    if (verbose)
        std::fprintf(stderr,
                     "[compop] sym=SU(2) · K=%d N=%d 2S=%d · M=%d multiplets · bond solve and grow on the %s\n",
                     K,
                     n_elec,
                     two_s,
                     max_bond,
                     o.gpu && gpu_available() ? "device" : "host");
    DotBlockVec guess;      // the transported guess for the next bond (empty = cold start)
    DotBlockVec last_state; // the last solved two-site state and where it sat
    int last_bond_solved = 0;
    bool last_forward = false;
    const int nb = K - 1;
    // Decimate one side of bond b and grow the next block of that side through the isometry.
    auto decimate_grow = [&](int b, bool sys, const DotBlockVec& psi, const BondBases& s, double* dw) {
        CProfScope _t("su2/decimate+grow");
        mem_ledger_phase(MemPhase::Decimate);
        const BlockC C = ops.decimate(b, sys, psi, s, max_bond, dw, 0.0);
        mem_ledger_phase(MemPhase::Grow);
        ops.grow(b, sys, C);
        return C;
    };
    for (int sweep = 0; sweep < o.n_sweeps; ++sweep) {
        const double t_sweep = cprof_now();
        if (o.summary)
            meter.open();
        double emin = 0.0, dwmax = 0.0;
        int mult_sweep = 0, states_sweep = 0; // the largest bond block of this sweep, in both currencies
        bool first = true;
        const bool forward = sweep % 2 == 0;
        res.bond_energies.clear();
        for (int step = 0; step < nb; ++step) {
            const int b = forward ? step : nb - 1 - step;
            trace_bond_mark(sweep, forward, b);
            const double t_bond = cprof_now();
            const RenormBlock& Lb = ops.left_of(b);
            const RenormBlock& Rb = ops.right_of(b);
            if (o.summary)
                meter.bond(Lb, Rb);
            // the bond's block sizes, taken now: out of core the grow below releases its source block
            const int l_mult = Lb.dim(), l_states = su2_state_count(Lb), r_mult = Rb.dim(),
                      r_states = su2_state_count(Rb);
            mem_ledger_end_bond();
            mem_ledger_phase(MemPhase::Matvec);
            BondBases bases;
            ops.build(b, 0, bases);
            DotBlockVec psi = std::move(guess); // the transported guess, consumed by this bond's solve
            guess = DotBlockVec();
            const double e = ops.solve(b, psi);
            res.bond_energies.push_back(e);
            last_state = psi;
            last_bond_solved = b;
            last_forward = forward;
            if (first || e < emin)
                emin = e;
            first = false;
            double dw = 0.0;
            const bool last_step = step == nb - 1;
            if (forward) {
                const BlockC C = decimate_grow(b, true, psi, bases, &dw);
                if (!last_step && !o.dense_solve) {
                    const BlockC& Ce = ops.CR[static_cast<std::size_t>(b + 2)]; // R[b+2] = (b+2) ⊗ R[b+3]
                    if (!Ce.empty() && b + 2 < K - 1)
                        guess = ops.predict(b, true, psi, C, Ce);
                }
            }
            else {
                const BlockC C = decimate_grow(b, false, psi, bases, &dw);
                if (!last_step && !o.dense_solve) {
                    const BlockC& Cs = ops.CL[static_cast<std::size_t>(b - 1)]; // L[b-1] = L[b-2] ⊗ (b-1)
                    if (!Cs.empty() && b - 1 > 0)
                        guess = ops.predict(b, false, psi, Cs, C);
                }
            }
            if (o.check_prediction && !guess.empty()) { // a guess produced at THIS step, for the next bond
                const double q = ops.guess_energy(b, forward, guess);
                res.prediction_error = std::max(res.prediction_error, std::fabs(q - e));
                if (verbose)
                    std::fprintf(stderr,
                                 "[su2]   guess: norm² %.12f  Rayleigh %.12f  (bond E %.12f)\n",
                                 dot(guess, guess),
                                 q,
                                 e);
            }
            if (verbose)
                std::fprintf(stderr,
                             "[su2] sweep %d bond %d: L %d (%d states)  R %d (%d states)  E = %.12f  dw %.2e  it %d  "
                             "%.1f s\n",
                             sweep,
                             b,
                             l_mult,
                             l_states,
                             r_mult,
                             r_states,
                             e,
                             dw,
                             davidson_last_iters(),
                             cprof_now() - t_bond);
            dwmax = std::max(dwmax, dw);
            res.states_kept = std::max(res.states_kept, std::max(l_states, r_states));
            mult_sweep = std::max(mult_sweep, std::max(l_mult, r_mult));
            states_sweep = std::max(states_sweep, std::max(l_states, r_states));
            // out of core: the working set moves on — this bond's blocks are reloaded on the way back
            ops.free_l(b - 1);
            ops.free_r(b + 2);
            ops.end_bond();
        }
        res.sweep_energies.push_back(emin);
        res.energy = emin;
        res.discarded = dwmax;
        if (verbose) // the bond dimension in both currencies: multiplets kept and the states they span
            std::fprintf(stderr,
                         "[compop] Sweep %d/%d (%s): E = %.10f  dw = %.2e  M = %d multiplets (%d states)  %.1f s\n",
                         sweep + 1,
                         o.n_sweeps,
                         forward ? "forward" : "backward",
                         emin,
                         dwmax,
                         mult_sweep,
                         states_sweep,
                         cprof_now() - t_sweep);
        if (o.summary) {
            char label[64];
            std::snprintf(label,
                          sizeof label,
                          "Sweep %d/%d (%s)",
                          sweep + 1,
                          o.n_sweeps,
                          forward ? "forward" : "backward");
            meter.summary(label);
            sweep_ledger_phase_report();
        }
        // Each direction against its own predecessor, and BOTH must have settled —
        // consecutive halves end at opposite chain ends, whose bond-energy floors differ, and
        // one direction can stand still while the other descends (see run_dmrg).
        auto settled = [&](int s) {
            return s >= 2
                   && std::fabs(res.sweep_energies[static_cast<std::size_t>(s)]
                                - res.sweep_energies[static_cast<std::size_t>(s) - 2])
                          < o.e_conv;
        };
        if (o.e_conv > 0.0 && sweep + 1 >= o.e_conv_min_sweeps && settled(sweep) && settled(sweep - 1)) {
            res.converged = true;
            if (verbose)
                std::fprintf(stderr,
                             "[compop] converged after sweep %d/%d (both directions settled to %.1e)\n",
                             sweep + 1,
                             o.n_sweeps,
                             o.e_conv);
            break;
        }
        guess = DotBlockVec(); // the sweep turns around: the first bond of the next sweep starts cold
        ops.drop_carry();
    }
    if (o.measure_rdm || o.measure_observables || o.measure) {
        // One more forward pass, a frozen canonicalization of the state: the first bond holds it
        // (the last sweep's own state when that sweep ended there, solved otherwise) and every
        // later bond receives it TRANSPORTED through the pass's freshly decimated isometries,
        // without a solve, so every bond measures the same state. The decimation of a transported
        // state is exact: its environment part lies in the span of the environment chain, which
        // has at most max_bond multiplets across every cut. A bond without an isometry to
        // transport through (a chain that never swept backward) is solved instead.
        // Each bond hands its Abelian view (abelian_view.hpp) to the U(1) observables (their bond
        // index is this loop's b): they read a two-site state and the blocks' stored operators,
        // and both exist in the Abelian representation of the M = S component.
        std::unique_ptr<Rdm12> rdm;
        if (o.measure_rdm) // the grouped sandwich on the device in a device run (the uncoupled blocks are plain host
                           // blocks)
            rdm = std::make_unique<Rdm12>(K, o.gpu && gpu_available());
        std::unique_ptr<SpinEntropy> meas;
        if (o.measure_observables)
            meas = std::make_unique<SpinEntropy>(K, /*uhf=*/false);
        BondVisitor visit;
        if (rdm)
            visit.add(*rdm);
        if (meas)
            visit.add(*meas);
        if (o.measure)
            visit.add(*o.measure);
        DotBlockVec g;
        if (last_bond_solved == 0 && !last_forward)
            g = last_state;
        DotBlockVec last_psi;
        int last_bond = 0;
        if (o.summary)
            meter.open();
        for (int b = 0; b < nb; ++b) {
            trace_bond_mark(-1, /*fwd=*/true, b);
            const RenormBlock& Lb = ops.left_of(b);
            const RenormBlock& Rb = ops.right_of(b);
            if (o.summary)
                meter.bond(Lb, Rb);
            mem_ledger_end_bond();
            mem_ledger_phase(MemPhase::Matvec);
            BondBases bases;
            ops.build(b, 0, bases);
            const SU2Heff& h = ops.heff();
            DotBlockVec psi;
            if (g.empty())
                ops.solve(b, psi);
            else
                psi = std::move(g);
            CProfScope _tu("su2/uncouple+measure");
            const AbelianBond ab = abelian_view(psi, h.cbL, h.cbR, Lb, Rb, target);
            visit_abelian(visit, ab, b);
            last_psi = psi;
            last_bond = b;
            g = DotBlockVec();
            if (b + 1 < nb) {
                double dw = 0.0;
                const BlockC C = decimate_grow(b, true, psi, bases, &dw);
                const BlockC& Ce = ops.CR[static_cast<std::size_t>(b + 2)]; // up to the edge site's own
                if (!Ce.empty() && !o.dense_solve)
                    g = ops.predict(b, true, psi, C, Ce);
                ops.free_l(b - 1);
                ops.free_r(b + 2);
            }
            ops.end_bond();
        }
        if (o.summary)
            meter.summary("Measurement pass");
        res.psi_last = std::move(last_psi);
        res.psi_bond = last_bond;
        std::vector<Observable*> own; // the observables of this pass; the caller's finish with the caller
        if (rdm)
            own.push_back(rdm.get());
        if (meas)
            own.push_back(meas.get());
        finish_abelian(own);
        if (rdm)
            res.rdm = std::move(rdm->result());
        if (meas) {
            const Measurements& m = meas->result();
            res.s2 = m.s2;
            res.orbital_entropy = m.orbital_entropy;
            res.spin_orbital_entropy = m.spin_orbital_entropy;
        }
    }
    if (verbose) {
        std::fprintf(stderr, "[compop] SU(2) run: host peak VmHWM %.0f MB\n", rss_vmhwm_mb());
        if (cprof_on())
            cprof_print(); // the phase buckets of this run, descending
    }
    if (o.keep) {
        // Retain the chain the measurements read: the environment chain (a right-canonical MPS of
        // this Hamiltonian) plus the system chain and the final state.
        RetainedState& st = *o.keep;
        st.K = K;
        st.n_elec = n_elec;
        st.two_sz = two_s;
        st.max_bond = max_bond;
        st.use_ooc = o.ooc;
        st.pager = std::move(ops.pager); // with OOC the chain lives in this scratch (empty blocks below)
        st.sym = SymMode::SU2;
        st.isometries_only = false;
        st.Lblk = ops.L;
        st.Rblk = ops.R;
        st.CsysBc = ops.CL;
        st.CenvBc = ops.CR;
        st.psi0 = res.psi_last.empty() ? last_state : res.psi_last;
        st.psi_bond = res.psi_last.empty() ? last_bond_solved : res.psi_bond;
        st.psi_fwd = last_forward;
        st.guessF.clear();
        st.guessB.clear();
    }
    return res;
}

bool session_is_su2(const RetainedState& st) {
    return st.sym == SymMode::SU2;
}

} // namespace compop
