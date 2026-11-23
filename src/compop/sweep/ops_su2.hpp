// The SU(2) bond work over its chain: the spin-adapted Hamiltonian and its solve, the decimation
// over multiplets, the grow, White's prediction in the coupled basis and the warm-up's seed.
// Private to src/compop.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/sweep/chain_store.hpp"
#include "compop/sweep/start_state.hpp"
#include "compop/sweep/symmetry_ops.hpp"

namespace compop {

// White's prediction in the coupled basis: the ground state of bond b, with the sys side (env side)
// decimated by C, carried to bond b+1 (b−1), where the old env dot (sys dot) becomes the new sys
// dot (env dot). The re-coupling of that dot from one side to the other is the 6j scalar F3 per
// block; the isometries act inside their coupled sectors. Returns the guess over the canonical
// structure of the new bond's Hamiltonian `next`.
DotBlockVec predict_forward_su2(const DotBlockVec& psi,
                                const SU2Heff& cur,
                                const BlockC& Csys,
                                const BlockC& Cenv_next,
                                const SU2Heff& next);
DotBlockVec predict_backward_su2(const DotBlockVec& psi,
                                 const SU2Heff& cur,
                                 const BlockC& Cenv,
                                 const BlockC& Csys_prev,
                                 const SU2Heff& prev);

// The states a block's multiplets span: Σ (2S+1) over its basis.
int su2_state_count(const RenormBlock& X);

// The SU(2) runs' ops over the chain in `store`: the blocks L[k] = {0..k} and R[k] = {k..K-1} and
// the isometries that produced them (empty: an untruncated or seeded block); out of core a block is
// reloaded on demand. `max_bond` counts multiplets. The Hamiltonian a prediction builds for the
// next bond is carried to that bond's build.
class Su2Ops final : public SymmetryOps {
public:
    // The bond solve and the grow on the run's device (the host when none is available); dense:
    // each bond's Hamiltonian assembled and diagonalized densely (the reference); warmup_cap: the
    // multiplets a warm-up step keeps.
    Su2Ops(const RunContext& ctx,
           const Integrals& ints,
           int K,
           SZ target,
           double ecore,
           int warmup_cap,
           bool dense,
           bool verbose,
           ChainStore& store);

    // The SymmetryOps interface (symmetry_ops.hpp), with what this symmetry does differently.
    SweepCaps caps() const override;
    // A frozen bond builds its Hamiltonian too: the decimation and the prediction read its coupled
    // bases.
    void shape_of(int b, const StateBlock& psi, BondShape& s) override;
    void build(int b, int grow_dir, BondShape& s) override;
    std::vector<double> solve(int b, StateBlock& psi) override;
    std::vector<double> solve_roots(int b, StateBlock& roots) override;
    // Nothing to release: the bond's Hamiltonian goes at end_bond.
    void release() override {}
    // The reduced density over the multiplets of the coupled sectors; M counts multiplets and lam is
    // not used (no noise in this mode).
    BlockC decimate(int b, bool sys, const StateBlock& psi, const BondShape& s, int M, double* dw, double lam) override;
    void grow(int b, bool sys, const BlockC& C) override;
    // Builds the next bond's Hamiltonian, carried to its build, and predicts every root onto it.
    StateBlock predict(int b, bool fwd, const StateBlock& psi, const BlockC& cs, const BlockC& ce) override;
    BlockC edge_isometry(bool sys) const override;
    std::vector<BlockC>& isometries(bool sys) override { return sys ? store_.CsysBc : store_.CenvBc; }
    void save_block(bool sys, int k) override;
    void free_block(bool sys, int k) override;

    // The Davidson threshold of the solves.
    void begin_sweep(double dav_rtol, double /*lam*/, int /*seed*/) override { rtol_ = dav_rtol; }
    // The threshold until the first begin_sweep.
    void set_rtol(double rtol) { rtol_ = rtol; }
    // The sweep turns around: no Hamiltonian is carried over.
    void begin_half() override { next_.reset(); }
    // The bond's Hamiltonian goes once the bond is done.
    void end_bond() override { cur_.reset(); }
    // A frozen bond has no forecast; a solving bond's starts at its build.
    void begin_bond() override;
    // The bond's predicted device memory (on the device path).
    const MemForecast& forecast() const override { return forecast_; }
    // The energy of the guess g at the bond after b (fwd: b+1) with the host Hamiltonian; out of
    // core it reloads the blocks it reads.
    double guess_energy(int b, bool fwd, const DotBlockVec& g) override;
    // A measurement visit of bond b holding the roots psi: the observables read the bond's Abelian
    // view (abelian_view.hpp), the M = S component of every root, and its isometry cs uncoupled;
    // frees R[b+2] after it.
    void measure(int b, const StateBlock& psi, const BlockC* cs, const BondVisitor& visit) override;

    // The bond's Hamiltonian, from its build until the end of the bond.
    const SU2Heff& heff() const { return *cur_; }

    // The chain: its store, block L[k] / R[k] (reloaded when paged out), and the blocks of bond b
    // (the vacuum at a chain end).
    ChainStore& store() { return store_; }
    RenormBlock& ensure_l(int k) { return store_.ensure_l(k); }
    RenormBlock& ensure_r(int k) { return store_.ensure_r(k); }
    const RenormBlock& left_of(int b) { return b == 0 ? vac_ : ensure_l(b - 1); }
    const RenormBlock& right_of(int b) { return b == K_ - 2 ? vac_ : ensure_r(b + 2); }
    // The write-through and the release of block k; a release outside 0..K-1 is ignored.
    void save_l(int k) { store_.save_l(k); }
    void save_r(int k) { store_.save_r(k); }
    void free_l(int k);
    void free_r(int k);
    // The warm-up `start` needs (start_state.hpp), the blocks the first sweep reads: a fresh run
    // grows the environment blocks of sites K-2..1, each through the block Hamiltonian's
    // low-energy multiplets around the proportional filling, a trial start the blocks of its
    // chain's side through the chain's isometries; every isometry is stored as the chain's, and
    // the single-site blocks at both chain ends are made. A resume needs none. `step` sees every
    // grown block and its source. Whether a warm-up ran.
    using WarmupStep = std::function<void(const RenormBlock& from, const RenormBlock& grown)>;
    bool warmup(const StartState& start, const WarmupStep& step);

private:
    // The single-site blocks at both chain ends.
    void init_ends();
    // Warm-up step k: R[k] grown from R[k+1], through `given` (a trial chain's isometry) or else
    // through the block Hamiltonian's low-energy multiplets; the isometry is stored as the chain's.
    void warm_env(int k, const BlockC* given);
    // Warm-up step k of a system chain: L[k] grown from L[k-1] through the chain's isometry C.
    void warm_sys(int k, const BlockC& C);
    // The spin-adapted Hamiltonian of the bond with the centre sites c1 and c2 between the blocks Lb
    // and Rb; on a device run its complementary factors are shells the device forms.
    SU2Heff build_heff(const RenormBlock& Lb, int c1, const RenormBlock& Rb, int c2) const;
    // Grows the block X by site p into the block of orbitals `orbs_after` through C (lossless: the
    // identity of X's coupled basis).
    RenormBlock grow_to(const RenormBlock& X,
                        int p,
                        const std::vector<int>& orbs_after,
                        bool sys,
                        const BlockC* C,
                        const std::function<void()>& release_source = {}) const;

    const RunContext& ctx_;
    const Integrals& ints_;
    ChainStore& store_;
    int K_;
    SZ target_;
    double ecore_;
    int cap_;
    bool gpu_, dense_, verbose_, device_forming_;
    const Distribution& dist_;
    double rtol_ = 1e-7;
    int grow_dir_ = 0;
    MemForecast forecast_;
    RenormBlock vac_;
    std::unique_ptr<SU2Heff> cur_, next_;
};

} // namespace compop
