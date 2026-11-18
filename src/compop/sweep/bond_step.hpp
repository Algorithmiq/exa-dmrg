// One bond of a half sweep, for both directions. Private to src/compop.
#pragma once

#include <limits>

#include "compop/core/blockvec.hpp"
#include "compop/measure/observable.hpp"
#include "compop/sweep/chain_store.hpp"
#include "compop/sweep/checkpoint.hpp"
#include "compop/sweep/convergence.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/mirror.hpp"
#include "compop/sweep/ops_u1.hpp"
#include "compop/sweep/sweep_prof.hpp"

namespace compop {

// What a bond step reads of the run.
struct BondStepConfig {
    int K = 0, max_bond = 0, n_sweeps = 0;
    bool root = false;     // this rank prints
    bool prof = false;     // the phase timers
    bool per_bond = false; // the per-bond lines (rank 0)
    bool deep = false;     // the deep diagnostics (rank 0)
    bool debug = false;    // cfg.debug
    bool use_gpu = false;
};

// The steps of a bond, in order: the guess (the prediction from the previous bond, else the warm
// start), the solve (a frozen bond transports its state instead), the decimation of the grown
// side, the measurement visit of a measuring half, the grow, the prediction for the next bond and
// the persistence of the bond's isometry and warm start. A Mirror gives the direction's rules; the
// symmetry's ops do the work.
class BondStep {
public:
    BondStep(const BondStepConfig& cfg,
             U1Ops& ops,
             ChainStore& store,
             ConvergenceMonitor& conv,
             const Checkpointer& ckpt,
             SweepTimers& tim,
             RunResult& res,
             const BondVisitor* measure);

    // A half sweep of direction m: every bond in order, then the half's end. measuring: the
    // measurement visit runs at every bond; lam: the sweep's noise amplitude.
    void half(const Mirror& m, int sweep, bool measuring, double lam);
    // The largest discarded weight of the last half.
    double sweep_dw() const { return sweep_dw_; }

private:
    void bond(const Mirror& m, int b);
    void free_block(char side, int i);
    void save_block(char side, int i);
    std::vector<BlockC>& isometries(char side) { return side == 'L' ? store_.CsysBc : store_.CenvBc; }
    // The opposite side's stored isometry of block i: from the pager out of core.
    BlockC load_isometry(char side, int i);

    struct Snap {
        double w, b, m, d, g, p, os, ol, ms;
    };
    Snap snap() const;
    // The bond's [bondT] line: the deltas of the phase timers since `a` (profiling >= 2).
    void bond_line(char dir, int b, const Snap& a) const;
    // The bond's host-memory peaks by phase (COMPOP_RSS_TRACE, rank 0).
    void rss_peaks_line(int b) const;

    BondStepConfig cfg_;
    U1Ops& ops_;
    ChainStore& store_;
    ConvergenceMonitor& conv_;
    const Checkpointer& ckpt_;
    SweepTimers& tim_;
    RunResult& res_;
    const BondVisitor* measure_;
    bool frozen_, use_ooc_, rss_trace_;
    // The half in progress.
    int sweep_ = 0;
    bool measuring_ = false;
    double lam_ = 0.0;
    double sweep_dw_ = 0.0;
    DotBlockVec pred_; // White's prediction for the next bond
    // The bond in progress: its decimation's discarded weight and its solve's energy.
    double bond_dw_ = std::numeric_limits<double>::quiet_NaN();
    double bond_e_ = std::numeric_limits<double>::quiet_NaN();
};

} // namespace compop
