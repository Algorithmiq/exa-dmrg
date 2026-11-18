// The U(1) bond work: the complementary-operator build and solve, the block-sparse decimation, the
// grow with its device stash, and the White prediction. Private to src/compop.
#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/measure/observable.hpp"
#include "compop/memory/forecast.hpp"
#include "compop/store/residency.hpp"
#include "compop/sweep/chain_store.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/sweep_prof.hpp"
#include "compop/sweep/symmetry_ops.hpp"

namespace compop {

// The U(1) and UHF runs' ops over the chain in `store`. Out of core the blocks are reloaded on
// demand. On the device, each grow keeps its output block's A/B resident in one slot of a two-slot
// stash, which the next bond's forming and matvec and the next grow reference instead of uploading
// them again; the chain of stashed blocks restarts at each half. The complementary block's P/Q are
// formed on demand for the solve, on the device, and released after it.
class U1Ops final : public SymmetryOps {
public:
    // The cre/des window of a frozen bond on its blocks (null: none on that side).
    using CdWindow = std::function<void(RenormBlock* L, RenormBlock* R)>;
    // frozen: a measurement run, which transports the retained state instead of solving.
    U1Ops(int K,
          int n_elec,
          int two_sz,
          const Integrals& ints,
          double ecore,
          const RenormBlock& vac,
          const RunOptions& opts,
          const Distribution& dist,
          bool use_gpu,
          bool comp_shell,
          bool prof,
          bool per_bond,
          bool frozen,
          ChainStore& store,
          GpuBondCtx& cd_ctx,
          SweepTimers& tim,
          CdWindow cd_window);
    ~U1Ops() override;

    SweepCaps caps() const override;
    void shape_of(int b, const DotBlockVec& psi, BondShape& s) override;
    void build(int b, int grow_dir, BondShape& s) override;
    double solve(int b, DotBlockVec& psi) override;
    void release() override;
    BlockC decimate(int b, bool sys, const DotBlockVec& psi, const BondShape& s, int M, double* dw, double lam)
        override;
    DotBlockVec predict(int b, bool fwd, const DotBlockVec& psi, const BlockC& cs, const BlockC& ce) override;
    void grow(int b, bool sys, const BlockC& C) override;
    BlockC edge_isometry(bool sys) const override;
    std::vector<BlockC>& isometries(bool sys) override { return sys ? store_.CsysBc : store_.CenvBc; }
    void save_block(bool sys, int k) override;
    void free_block(bool sys, int k) override;

    // The sweep's Davidson threshold, and its noise amplitude with the jitter's seed.
    void begin_sweep(double dav_rtol, double noise_lam, int noise_seed) override;
    // The stash chain restarts: a half's first grow uploads its sources.
    void begin_half() override;
    // The bond's memory forecast starts empty.
    void begin_bond() override;
    int last_iterations() const override { return dav_iters_; }
    const MemForecast& forecast() const override { return forecast_; }
    // Whether the stash holds block `block` of the chain (the last grown one).
    bool stash_covers(int block) const override;
    double stash_mb() const;
    // A measurement visit of bond b holding psi, with its fresh isometry cs (null at b = 0), while
    // both blocks are live; frees R[b+2] after it.
    void measure(int b, const DotBlockVec& psi, const BlockC* cs, const BondVisitor& visit) override;

private:
    struct Impl;
    RenormBlock& ensure_l(int i);
    RenormBlock& ensure_r(int i);
    // The shape of bond b with its blocks Lb and Rb, without the dot-extended bases.
    void block_shapes(int b, int grow_dir, const RenormBlock& Lb, const RenormBlock& Rb, BondShape& s) const;
    void ensure_block_pq(RenormBlock& X, const std::vector<int>& ext, const GpuBondCtx* stash);
    void stash_reset();
    void stash_advance(GpuBondCtx* out, int bond);

    int K_, n_elec_, two_sz_;
    const Integrals& ints_;
    double ecore_;
    const RenormBlock& vac_;
    const RunOptions& opts_;
    const Distribution& dist_;
    bool use_gpu_, comp_shell_, use_ooc_, prof_, per_bond_, frozen_;
    ChainStore& store_;
    GpuBondCtx& cd_ctx_;
    SweepTimers& tim_;
    CdWindow cd_window_;
    double dav_rtol_ = 1e-7;
    double noise_lam_ = 0.0;
    int noise_seed_ = 0;
    int grow_dir_ = 0;
    MemForecast forecast_;
    int dav_iters_ = 0;
    int cd_window_bond_ = -100; // the bond whose measurement visit opened the cre/des window
    // The grow stash: two slots, the one holding the last grown block and its index.
    GpuBondCtx g1slot_[2];
    // The forming chain of the current bond: the comp side's A/B sources, its formed P and Q.
    GpuBondCtx formpq_ctx_, formpq_pout_, formpq_qout_;
    RenormBlock* formpq_blk_ = nullptr;
    GpuBondCtx* g1prev_ = nullptr;
    int g1prev_bond_ = -100, g1fill_ = 0;
    // The built bond between build() and solve().
    std::unique_ptr<Impl> built_;
};

} // namespace compop
