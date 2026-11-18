// The work of one bond that depends on the symmetry of the run's labels. Private to src/compop.
#pragma once

#include <stdexcept>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/core/coupled.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/measure/observable.hpp"
#include "compop/memory/forecast.hpp"
#include "compop/sweep/caps.hpp"

namespace compop {

// The bases of a bond's two dot-extended halves (sys = L ⊗ dot, env = dot ⊗ R): what its
// decimation and its prediction read. U(1): one label per basis state. SU(2): the coupled bases
// and the blocks' sectors, held by the bond's Hamiltonian.
struct BondBases {
    std::vector<SZ> qL, qR;
    const CoupledBasis* cbL = nullptr;
    const CoupledBasis* cbR = nullptr;
    const std::vector<SecRange>* Lsecs = nullptr;
    const std::vector<SecRange>* Rsecs = nullptr;
};

// The symmetry's part of a bond step, chosen once per run. Bond b has the centre sites b and b+1,
// the blocks {0..b-1} and {b+2..K-1} (the vacuum block at the chain ends). `sys` names the side a
// decimation or a grow works on: the system block (a forward half) or the environment block.
class SymmetryOps {
public:
    explicit SymmetryOps(const SymmetryRules& rules) : rules_(rules) {}
    virtual ~SymmetryOps() = default;
    SymmetryOps(const SymmetryOps&) = delete;
    SymmetryOps& operator=(const SymmetryOps&) = delete;

    const SymmetryRules& rules() const { return rules_; }
    // What the symmetry's sweep supports beyond the solve.
    virtual SweepCaps caps() const = 0;

    // The bases of bond b without a solve (a frozen bond holding the state psi).
    virtual void shape_of(int b, const DotBlockVec& psi, BondBases& s) = 0;
    // Builds bond b's effective Hamiltonian and its bases. grow_dir: the grow that follows the
    // solve (+1 the system block, -1 the environment block, 0 none).
    virtual void build(int b, int grow_dir, BondBases& s) = 0;
    // The lowest eigenpair of the built bond: psi in = the guess, out = the state; the energy
    // includes the core energy.
    virtual double solve(int b, DotBlockVec& psi) = 0;
    // Releases what the build holds once the solve's results are taken.
    virtual void release() = 0;
    // The isometry of side sys of bond b, at most M states, from the state psi; dw receives the
    // discarded weight; lam > 0 mixes the perturbative noise of the consumed block into the density.
    virtual BlockC
    decimate(int b, bool sys, const DotBlockVec& psi, const BondBases& s, int M, double* dw, double lam) = 0;
    // Grows the next block of side sys after bond b through the isometry C into the chain: L[b]
    // from L[b-1] by site b, or R[b+1] from R[b+2] by site b+1.
    virtual void grow(int b, bool sys, const BlockC& C) = 0;
    // White's prediction of psi at bond b onto the next bond of the half (fwd: b+1), through the
    // system isometry cs and the environment isometry ce.
    virtual DotBlockVec predict(int b, bool fwd, const DotBlockVec& psi, const BlockC& cs, const BlockC& ce) = 0;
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
    virtual void end_bond() {}
    // The last solve's Davidson iterations.
    virtual int last_iterations() const = 0;
    // The bond's predicted device memory.
    virtual const MemForecast& forecast() const = 0;

    // The device stash holds block `block` of the grown side.
    virtual bool stash_covers(int /*block*/) const { return false; }
    // A measurement visit of bond b holding psi (frozen_measure).
    virtual void measure(int /*b*/, const DotBlockVec& /*psi*/, const BlockC* /*cs*/, const BondVisitor& /*visit*/) {
        throw std::logic_error("run_dmrg: no measurement visit in the sweep of this symmetry");
    }
    // The energy of a predicted guess g on the bond after b in the half's direction (a test of the
    // prediction).
    virtual double guess_energy(int /*b*/, bool /*fwd*/, const DotBlockVec& /*g*/) {
        throw std::logic_error("run_dmrg: no guess energy in the sweep of this symmetry");
    }

private:
    const SymmetryRules& rules_;
};

} // namespace compop
