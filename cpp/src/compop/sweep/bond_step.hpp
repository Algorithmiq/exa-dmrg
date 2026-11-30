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

// One bond of a half sweep for both directions and both symmetries, and the sweeps around it.
// Private to cpp/src/compop.
#pragma once

#include <limits>

#include "compop/core/blockvec.hpp"
#include "compop/core/state_block.hpp"
#include "compop/measure/observable.hpp"
#include "compop/sweep/bond_ops.hpp"
#include "compop/sweep/chain_store.hpp"
#include "compop/sweep/checkpoint.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/mirror.hpp"
#include "compop/sweep/noise.hpp"
#include "compop/sweep/sweep_prof.hpp"

namespace compop {

// The distance (Ha) below which the root above the solved ones counts as near-degenerate with the
// highest of them: a warning per half from the Ritz value above the roots, and one at the run's end
// from a solve for one root more.
inline constexpr double kRootGapWarn = 1e-4;

// What a bond step reads of the run besides its context.
struct BondStepConfig {
    int K = 0, max_bond = 0, n_sweeps = 0;
    bool verbose = false; // the test lines of the guess energies
};

// The rules of a bond step.
struct BondRules {
    bool predict = true; // White's prediction
};

// The run's side of its sweeps: what it records of a solved bond and what it does around each bond
// and sweep.
class SweepRun {
public:
    virtual ~SweepRun() = default;
    // Before the first bond of sweep `sweep` (0-based).
    virtual void begin_sweep(int /*sweep*/) {}
    // Before bond b of the half m.
    virtual void begin_bond(const Mirror& /*m*/, int /*b*/) {}
    // A solved bond: the energies of its roots (incl. the core energy) and its state.
    virtual void bond_energy(const Mirror& m, int b, const std::vector<double>& e, const StateBlock& psi) = 0;
    // The bond is done: its state-averaged energy (NaN unsolved) and discarded weight (NaN
    // undecimated).
    virtual void end_bond(const Mirror& /*m*/, int /*b*/, double /*e*/, double /*dw*/) {}
    // Closes a sweep of direction fwd, run at noise amplitude lam with largest discarded weight dw;
    // true stops the run.
    virtual bool end_sweep(int sweep, bool fwd, double lam, double dw) = 0;
};

// Test-only modes of a bond step (SweepTestOptions).
struct BondTest {
    bool check_prediction = false;
    double* prediction_error = nullptr; // out: the largest |E(guess) - E(bond)|
};

// The steps of a bond, in order: the guess (the prediction from the previous bond, else the warm
// start), the solve (a frozen bond transports its state instead), the decimation of the grown
// side, the measurement visit of a measuring half, the grow, the prediction for the next bond and
// the persistence of the bond's isometry and warm start. A Mirror gives the direction's rules, the
// symmetry's ops do the work. `store` holds the warm starts and pages the chain asynchronously
// (null: the ops page their chain themselves and there are no warm starts); `ckpt` writes the
// isometries after every half (null: none).
class BondStep {
public:
    // res (optional) receives the largest kept dimension and the root gap. measure (optional): the
    // observables of a measurement run; with it no half solves. test: the test-only modes. The step
    // keeps references to its arguments, which must outlive it.
    BondStep(const RunContext& ctx,
             const BondStepConfig& cfg,
             const BondRules& rules,
             BondOps& ops,
             SweepRun& run,
             ChainStore* store,
             const Checkpointer* ckpt,
             RunResult* res,
             const BondVisitor* measure,
             const BondTest& test = BondTest());

    // A half sweep of direction m: every bond in order, then the half's end. measuring: the
    // measurement visit runs at every bond; lam: the sweep's noise amplitude. Collective.
    void half(const Mirror& m, int sweep, bool measuring, double lam);
    // The largest discarded weight of the last half.
    double sweep_dw() const { return sweep_dw_; }
    // Several roots, after the last half m: one solve for one root more at the bond its final state
    // sits on, and a warning when the root above the solved ones lies within kRootGapWarn of the
    // highest. The sweeps' state is left as it was.
    void root_gap_check(const Mirror& m);

private:
    // Bond b of the half m: the steps of the class comment, in that order.
    void bond(const Mirror& m, int b);
    // The opposite side's stored isometry of block i: from the pager out of core.
    BlockC load_isometry(bool sys, int i);

    // The wall clock and the cumulative phase timers at one moment (s): build, matvec, decimate,
    // grow, predict, the OOC save and load waits and the measurement.
    struct Snap {
        double w, b, m, d, g, p, os, ol, ms;
    };
    // The snapshot of this moment.
    Snap snap() const;
    // The bond's [bondT] line: the deltas of the phase timers since `a` (profiling >= 2).
    void bond_line(char dir, int b, const Snap& a) const;
    // The bond's host-memory peaks by phase (COMPOP_RSS_TRACE, rank 0).
    void rss_peaks_line(int b) const;

    const RunContext& ctx_;
    BondStepConfig cfg_;
    BondRules rules_;
    BondOps& ops_;
    SweepRun& run_;
    ChainStore* store_;
    const Checkpointer* ckpt_;
    SweepTimers& tim_;
    RunResult* res_;
    const BondVisitor* measure_;
    BondTest test_;
    bool frozen_, use_ooc_, rss_trace_;
    // The half in progress.
    int sweep_ = 0;
    bool measuring_ = false;
    double lam_ = 0.0;
    double sweep_dw_ = 0.0;
    // Several roots: the half's smallest distance from the highest root to the Ritz value above it,
    // and its bond.
    double gap_ = std::numeric_limits<double>::infinity();
    int gap_bond_ = -1;
    StateBlock pred_;   // White's prediction for the next bond
    StateBlock psi_;    // the bond's state without a warm-start store
    StateBlock centre_; // the half's final state, for the checkpoint
    // The bond in progress: its decimation's discarded weight and its solve's state-averaged energy.
    double bond_dw_ = std::numeric_limits<double>::quiet_NaN();
    double bond_e_ = std::numeric_limits<double>::quiet_NaN();
};

// The sweeps of a run: half sweeps alternating from the direction of dir0 (0: forward first),
// each through `step`, the sweep's Davidson threshold and noise amplitude handed to the ops, until
// n_sweeps or until `run` stops it. The measurement visit runs on the last sweep, a forward half.
// A solving run of several roots ends with the root-gap check. Collective.
void run_sweeps(const RunContext& ctx,
                BondStep& step,
                BondOps& ops,
                SweepRun& run,
                const NoiseSchedule& noise,
                int K,
                int n_sweeps,
                int dir0,
                bool frozen,
                bool measure);

} // namespace compop
