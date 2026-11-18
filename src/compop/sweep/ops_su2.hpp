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
#include "compop/store/block_pager.hpp"
#include "compop/store/renorm_block.hpp"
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

// The SU(2) runs' ops. They own the chain: the blocks L[k] = {0..k} and R[k] = {k..K-1}, the
// isometries that produced them (empty: an untruncated or seeded block) and, out of core, the
// pager every grown block is written through to; an empty block is on the pager and reloaded on
// demand. `max_bond` counts multiplets. The Hamiltonian a prediction builds for the next bond is
// carried to that bond's build.
class Su2Ops final : public SymmetryOps {
public:
    // gpu: the bond solve and the grow on the device (the host when none is available); dense:
    // each bond's Hamiltonian assembled and diagonalized densely (the reference); warmup_cap: the
    // multiplets a warm-up step keeps; pager: out of core, the chain's scratch.
    Su2Ops(const Integrals& ints,
           int K,
           SZ target,
           double ecore,
           int warmup_cap,
           bool gpu,
           bool dense,
           bool verbose,
           const Distribution& dist,
           std::unique_ptr<BlockPager> pager);

    SweepCaps caps() const override;
    void shape_of(int b, const DotBlockVec& psi, BondBases& s) override;
    void build(int b, int grow_dir, BondBases& s) override;
    double solve(int b, DotBlockVec& psi) override;
    void release() override {}
    BlockC decimate(int b, bool sys, const DotBlockVec& psi, const BondBases& s, int M, double* dw, double lam)
        override;
    void grow(int b, bool sys, const BlockC& C) override;
    // Builds the next bond's Hamiltonian, carried to its build, and predicts onto it.
    DotBlockVec predict(int b, bool fwd, const DotBlockVec& psi, const BlockC& cs, const BlockC& ce) override;
    BlockC edge_isometry(bool sys) const override;
    std::vector<BlockC>& isometries(bool sys) override { return sys ? CL : CR; }
    void save_block(bool sys, int k) override;
    void free_block(bool sys, int k) override;

    // The Davidson threshold of the solves.
    void begin_sweep(double dav_rtol, double /*lam*/, int /*seed*/) override { rtol_ = dav_rtol; }
    void set_rtol(double rtol) { rtol_ = rtol; }
    // The sweep turns around: no Hamiltonian is carried over.
    void begin_half() override { next_.reset(); }
    // The bond's Hamiltonian goes once the bond is done.
    void end_bond() override { cur_.reset(); }
    int last_iterations() const override { return iters_; }
    // No device memory is predicted.
    const MemForecast& forecast() const override { return forecast_; }
    // The energy of the guess g at the bond after b (fwd: b+1) with the host Hamiltonian; out of
    // core it reloads the blocks it reads.
    double guess_energy(int b, bool fwd, const DotBlockVec& g) override;

    // The bond's Hamiltonian, from its build until the end of the bond.
    const SU2Heff& heff() const { return *cur_; }

    // The chain.
    RenormBlock& ensure_l(int k);
    RenormBlock& ensure_r(int k);
    const RenormBlock& left_of(int b) { return b == 0 ? vac_ : ensure_l(b - 1); }
    const RenormBlock& right_of(int b) { return b == K_ - 2 ? vac_ : ensure_r(b + 2); }
    void save_l(int k);
    void save_r(int k);
    void free_l(int k);
    void free_r(int k);
    // The single-site blocks at both chain ends.
    void init_ends();
    // Warm-up step k: R[k] grown from R[k+1], through `given` (a trial chain's isometry, stored as
    // the chain's) or else through the block Hamiltonian's low-energy multiplets around the
    // proportional filling (not stored).
    void warm_env(int k, const BlockC* given);

    std::vector<RenormBlock> L, R;
    std::vector<BlockC> CL, CR;
    std::unique_ptr<BlockPager> pager;

private:
    SU2Heff build_heff(const RenormBlock& Lb, int c1, const RenormBlock& Rb, int c2) const;
    // Grows the block X by site p into the block of orbitals `orbs_after` through C (lossless: the
    // identity of X's coupled basis).
    RenormBlock grow_to(const RenormBlock& X,
                        int p,
                        const std::vector<int>& orbs_after,
                        bool sys,
                        const BlockC* C,
                        const std::function<void()>& release_source = {}) const;

    const Integrals& ints_;
    int K_;
    SZ target_;
    double ecore_;
    int cap_;
    bool gpu_, dense_, verbose_, device_forming_;
    const Distribution& dist_;
    double rtol_ = 1e-7;
    int iters_ = 0;
    MemForecast forecast_;
    RenormBlock vac_;
    std::unique_ptr<SU2Heff> cur_, next_;
};

} // namespace compop
