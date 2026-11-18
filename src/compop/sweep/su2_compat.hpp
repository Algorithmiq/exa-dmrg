// The SU(2) run on the shared bond step. Private to src/compop.
#pragma once

#include <memory>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/measure/observable.hpp"
#include "compop/sweep/bond_step.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/noise.hpp"
#include "compop/sweep/ops_su2.hpp"
#include "compop/sweep/retained.hpp"

namespace compop {

// The spin-adapted run's own rules where they differ from the U(1) run's, around the shared sweeps
// and bond step:
//  - the start: a fresh run grows the environment blocks of sites K-2..2 (the cold seed keeps no
//    isometry); a retained state is resumed from copies of its chains, a trial chain rebuilds the
//    environment blocks through its isometries;
//  - every sweep's direction is its parity, forward first, resumed runs included;
//  - every bond decimates, the chain ends too, and predicts only through truncated blocks with an
//    isometry; each half starts cold, without warm starts or a hand-off;
//  - the stop: each direction's sweep minimum against the previous sweep of that direction, on this
//    rank (no collective);
//  - the energy: the lowest bond energy of the last sweep;
//  - the measurement: after the sweeps, a forward pass that transports the last state when it sits
//    at bond 0 (else solves the first bond) and hands every bond's Abelian view to the observables.
class Su2Compat final : public SweepRun {
public:
    // gpu: the device was voted for the run; profiling: the run's verbosity (summaries from 1, the
    // per-bond lines from 2 on rank 0); test: the test-only modes (null: none).
    Su2Compat(const FCIDUMP& fd,
              int n_elec,
              int two_s,
              int max_bond,
              int n_sweeps,
              const RunOptions& opts,
              const NoiseSchedule& noise,
              bool gpu,
              int profiling,
              bool root,
              RetainedState* keep,
              BondVisitor* measure,
              SweepTestOptions* test,
              const Distribution& dist);
    ~Su2Compat() override;

    RunResult run();

    void begin_sweep(int sweep) override;
    void begin_bond(const Mirror& m, int b) override;
    void bond_energy(const Mirror& m, int b, double e, const DotBlockVec& psi) override;
    void end_bond(const Mirror& m, int b, double e, double dw) override;
    bool end_sweep(int sweep, bool fwd, double lam, double dw) override;

private:
    struct Meter;
    BondRules rules() const;
    void start();
    void measurement_pass();
    void retain();

    const FCIDUMP& fd_;
    Integrals ints_;
    int K_, n_elec_, two_s_, max_bond_, n_sweeps_;
    const RunOptions& opts_;
    const NoiseSchedule& noise_;
    bool gpu_;
    int profiling_;
    bool root_, verbose_, summary_, dense_;
    RetainedState* keep_;
    BondVisitor* measure_;
    SweepTestOptions* test_;
    const Distribution& dist_;
    std::unique_ptr<Su2Ops> ops_;
    std::unique_ptr<Meter> meter_;
    SweepTimers tim_;
    // The sweep in progress.
    int sweep_ = 0;
    double t_sweep_ = 0.0, emin_ = 0.0;
    bool first_ = true;
    int mult_sweep_ = 0, states_sweep_ = 0;
    // The bond in progress: its blocks' sizes in multiplets and states.
    double t_bond_ = 0.0;
    int l_mult_ = 0, l_states_ = 0, r_mult_ = 0, r_states_ = 0;
    // The run.
    std::vector<double> sweep_energies_, bond_energies_;
    double energy_ = 0.0, discarded_ = 0.0;
    int states_kept_ = 0;
    bool converged_ = false;
    DotBlockVec last_state_; // the last solved two-site state and where it sat
    int last_bond_solved_ = 0;
    bool last_forward_ = false;
    DotBlockVec psi_last_; // the measurement pass's last state and its bond
    int psi_bond_ = 0;
};

} // namespace compop
