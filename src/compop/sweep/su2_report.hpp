// The reports of the SU(2) run around the shared sweeps. Private to src/compop.
#pragma once

#include <memory>

#include "compop/sweep/bond_step.hpp"
#include "compop/sweep/convergence.hpp"
#include "compop/sweep/ops_su2.hpp"
#include "compop/sweep/start_state.hpp"

namespace compop {

// The spin-adapted run's side of its sweeps: it feeds the run's convergence monitor and, with the
// run's verbosity, prints a line per bond and per sweep with the bond dimension in both currencies
// (the multiplets kept and the states they span) and, from profiling 1 on, the section summaries
// of the warm-up and of every sweep (host and device memory, block stores, phase timings). It
// counts the largest block of the run in states and the lowest bond energy of every sweep.
class Su2Report final : public SweepRun {
public:
    Su2Report(const RunContext& ctx, Su2Ops& ops, ConvergenceMonitor& conv, int n_sweeps, bool verbose);
    ~Su2Report() override;

    // The run's first line, before its sweeps (verbose).
    void run_begin(int K, int n_elec, int two_s, int max_bond) const;
    // The warm-up `start` needs (Su2Ops::warmup) as a report section.
    void warmup(const StartState& start);
    // The run's host peak and its phase buckets, after its sweeps (verbose).
    void run_end() const;

    void begin_sweep(int sweep) override;
    void begin_bond(const Mirror& m, int b) override;
    void bond_energy(const Mirror& m, int b, double e, const DotBlockVec& psi) override;
    void end_bond(const Mirror& m, int b, double e, double dw) override;
    bool end_sweep(int sweep, bool fwd, double lam, double dw) override;

    // The largest block of the run, in states.
    int states_kept() const { return states_kept_; }
    // The lowest bond energy of the last sweep.
    double last_sweep_energy() const { return emin_; }

private:
    struct Meter;
    const RunContext& ctx_;
    Su2Ops& ops_;
    ConvergenceMonitor& conv_;
    int n_sweeps_;
    bool verbose_, summary_;
    std::unique_ptr<Meter> meter_;
    // The sweep in progress: its lowest bond energy and its largest block in both currencies.
    int sweep_ = 0;
    double t_sweep_ = 0.0, emin_ = 0.0;
    bool first_ = true;
    int mult_sweep_ = 0, states_sweep_ = 0;
    // The bond in progress: its blocks' sizes in multiplets and states.
    double t_bond_ = 0.0;
    int l_mult_ = 0, l_states_ = 0, r_mult_ = 0, r_states_ = 0;
    int states_kept_ = 0;
};

} // namespace compop
