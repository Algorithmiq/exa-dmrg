// The work of one bond that depends on the symmetry of the run's labels. Private to src/compop.
#pragma once

#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/core/state_block.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/measure/observable.hpp"
#include "compop/memory/forecast.hpp"
#include "compop/memory/shape.hpp"
#include "compop/sweep/caps.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

// The symmetry's part of a bond step, chosen once per run. Bond b has the centre sites b and b+1,
// the blocks {0..b-1} and {b+2..K-1} (the vacuum block at the chain ends). `sys` names the side a
// decimation or a grow works on: the system block (a forward half) or the environment block. A
// bond's state is a StateBlock, the roots of the run with their weights.
class SymmetryOps {
public:
    explicit SymmetryOps(const SymmetryRules& rules) : rules_(rules) {}
    virtual ~SymmetryOps() = default;
    SymmetryOps(const SymmetryOps&) = delete;
    SymmetryOps& operator=(const SymmetryOps&) = delete;

    const SymmetryRules& rules() const { return rules_; }
    // The weights of the run's roots (one root of weight 1 unless set).
    void set_weights(std::vector<double> w) { weights_ = std::move(w); }
    const std::vector<double>& weights() const { return weights_; }
    int nroots() const { return static_cast<int>(weights_.size()); }
    // What the symmetry's sweep supports beyond the solve.
    virtual SweepCaps caps() const = 0;

    // The shape of bond b without a solve (a frozen bond holding the state psi).
    virtual void shape_of(int b, const StateBlock& psi, BondShape& s) = 0;
    // Builds bond b's effective Hamiltonian and its shape. grow_dir: the grow that follows the
    // solve (+1 the system block, -1 the environment block, 0 none).
    virtual void build(int b, int grow_dir, BondShape& s) = 0;
    // The lowest eigenpairs of the built bond, one per root: psi in = the guesses, out = the roots
    // with the run's weights; the energies include the core energy.
    virtual std::vector<double> solve(int b, StateBlock& psi) = 0;
    // The lowest eigenpairs of the built bond, one per root of `roots` whatever the run's root
    // count: the guesses in, the eigenvectors out; the energies include the core energy.
    virtual std::vector<double> solve_roots(int b, StateBlock& roots) = 0;
    // The last solve's Ritz value above its roots, with the core energy (several roots; NaN: none).
    double theta_next() const { return theta_next_; }
    // Releases what the build holds once the solve's results are taken.
    virtual void release() = 0;
    // The isometry of side sys of bond b, at most M states, from the weighted density of the roots
    // of psi; dw receives the discarded weight; lam > 0 mixes the perturbative noise of the consumed
    // block into the density; rank_tol > 0 keeps more than M where the density's numerical rank
    // needs it (decimate_sys_bs).
    virtual BlockC decimate(int b,
                            bool sys,
                            const StateBlock& psi,
                            const BondShape& s,
                            int M,
                            double* dw,
                            double lam,
                            double rank_tol) = 0;
    // Grows the next block of side sys after bond b through the isometry C into the chain: L[b]
    // from L[b-1] by site b, or R[b+1] from R[b+2] by site b+1.
    virtual void grow(int b, bool sys, const BlockC& C) = 0;
    // White's prediction of every root of psi at bond b onto the next bond of the half (fwd: b+1),
    // through the system isometry cs and the environment isometry ce.
    virtual StateBlock predict(int b, bool fwd, const StateBlock& psi, const BlockC& cs, const BlockC& ce) = 0;
    // The isometry of an untruncated chain-end block (the single-site init block).
    virtual BlockC edge_isometry(bool sys) const = 0;

    // The chain: the isometries of one side (sys: those that produced L[k], else R[k]), and the
    // write-through and the release of a block (out of core it is reloaded on demand).
    virtual std::vector<BlockC>& isometries(bool sys) = 0;
    virtual void save_block(bool sys, int k) = 0;
    virtual void free_block(bool sys, int k) = 0;

    // The run's rhythm: a sweep with its Davidson threshold and noise amplitude (the seed of the
    // guess jitter), a half, a bond and its end.
    virtual void begin_sweep(double /*dav_rtol*/, double /*lam*/, int /*seed*/) {}
    virtual void begin_half() {}
    virtual void begin_bond() {}
    // The bond's memory forecast from its blocks, before the bond allocates them (grow_dir as in
    // build, fwd: the half's direction).
    virtual void forecast_bond(int /*b*/, int /*grow_dir*/, bool /*fwd*/) {}
    virtual void end_bond() {}
    // The bond's predicted device memory.
    virtual const MemForecast& forecast() const = 0;

    // The device stash holds block `block` of the grown side.
    virtual bool stash_covers(int /*block*/) const { return false; }
    // A measurement visit of bond b holding the roots psi (frozen_measure).
    virtual void measure(int /*b*/, const StateBlock& /*psi*/, const BlockC* /*cs*/, const BondVisitor& /*visit*/) {
        throw std::logic_error("run_dmrg: no measurement visit in the sweep of this symmetry");
    }
    // The energy of a predicted guess g on the bond after b in the half's direction (a test of the
    // prediction).
    virtual double guess_energy(int /*b*/, bool /*fwd*/, const DotBlockVec& /*g*/) {
        throw std::logic_error("run_dmrg: no guess energy in the sweep of this symmetry");
    }

protected:
    double theta_next_ = std::numeric_limits<double>::quiet_NaN();

private:
    const SymmetryRules& rules_;
    std::vector<double> weights_{1.0};
};

} // namespace compop
