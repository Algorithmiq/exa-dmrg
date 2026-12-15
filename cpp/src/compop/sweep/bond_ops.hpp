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

// The work of one bond: the complementary-operator build and solve, the block-sparse decimation,
// the grow with its device stash, and the White prediction, for every symmetry of the run's
// labels. Private to cpp/src/compop.
#pragma once

#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "compop/core/blockvec.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/state_block.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/measure/observable.hpp"
#include "compop/memory/budget.hpp"
#include "compop/memory/forecast.hpp"
#include "compop/memory/shape.hpp"
#include "compop/store/residency.hpp"
#include "compop/sweep/caps.hpp"
#include "compop/sweep/chain_store.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/sweep_prof.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

struct KeptS;      // algebra/dotblocks.hpp
struct CompH;      // heff/comp.hpp
class BondPanels;  // sweep/bond_panels.hpp
struct SPanelSink; // algebra/dotblocks.hpp

// The bond work of a run over the chain in `store`. Bond b has the centre sites b and b+1, the
// blocks {0..b-1} and {b+2..K-1} (the vacuum block at the chain ends). `sys` names the side a
// decimation or a grow works on: the system block (a forward half) or the environment block. A
// bond's state is a StateBlock, the roots of the run with their weights. The symmetry enters
// through the run's SymmetryRules: the recipes, the chain expander and the coupled bases of the
// build, the weight rule of the decimation and the dot recoupling of the prediction. Under MPI
// every rank makes the same calls in the same order; the forecast, the build, the solve, the
// decimation, the grow and the prediction may run collectives.
//
// Out of core the blocks are reloaded on demand. On the device, each grow keeps its output block's
// A/B resident in one slot of a two-slot stash, which the next bond's forming and matvec and the
// next grow reference instead of uploading them again; the chain of stashed blocks restarts at
// each half. The complementary block's P/Q are formed on demand for the solve, on the device, and
// released after it.
class BondOps final {
public:
    // The cre/des window of a frozen bond on its blocks (null: none on that side).
    using CdWindow = std::function<void(RenormBlock* L, RenormBlock* R)>;
    // frozen: a measurement run, which transports the retained state instead of solving. dense:
    // each bond's Hamiltonian assembled and diagonalized densely on the host (an SU(2) test
    // reference). vac: the vacuum block of the chain ends; comp_shell: the complementary factors
    // are built as shells the matvec executor forms; cd_ctx: the device region of the cre/des
    // operators; cd_window opens it at a frozen bond. The ops keep references to their arguments,
    // which must outlive them.
    BondOps(const RunContext& ctx,
            int K,
            int n_elec,
            int two_sz,
            const Integrals& ints,
            double ecore,
            const RenormBlock& vac,
            const RunOptions& opts,
            bool comp_shell,
            bool frozen,
            bool dense,
            ChainStore& store,
            GpuBondCtx& cd_ctx,
            CdWindow cd_window);
    ~BondOps();
    BondOps(const BondOps&) = delete;
    BondOps& operator=(const BondOps&) = delete;

    // The rules of the run's symmetry mode.
    const SymmetryRules& rules() const { return ctx_.sym; }
    // The weights of the run's roots (one root of weight 1 unless set).
    void set_weights(std::vector<double> w) { weights_ = std::move(w); }
    const std::vector<double>& weights() const { return weights_; }
    int nroots() const { return static_cast<int>(weights_.size()); }
    // What the symmetry's sweep supports beyond the solve.
    SweepCaps caps() const;

    // The shape of bond b without a solve (a frozen bond holding the state psi).
    void shape_of(int b, const StateBlock& psi, BondShape& s);
    // Builds bond b's effective Hamiltonian and its shape. grow_dir: the grow that follows the
    // solve (+1 the system block, -1 the environment block, 0 none).
    void build(int b, int grow_dir, BondShape& s);
    // The lowest eigenpairs of the built bond, one per root: psi in = the guesses, out = the roots
    // with the run's weights; the energies include the core energy.
    std::vector<double> solve(int b, StateBlock& psi);
    // The lowest eigenpairs of the built bond, one per root of `roots` whatever the run's root
    // count: the guesses in, the eigenvectors out; the energies include the core energy.
    std::vector<double> solve_roots(int b, StateBlock& roots);
    // The last solve's Ritz value above its roots, with the core energy (several roots; NaN: none).
    double theta_next() const { return theta_next_; }
    // Whether the built bond's solve leaves its roots distributed (Config::psi_dist): U(1) above one
    // rank, not a chain-end bond, not a frozen or dense run.
    bool parts() const { return parts_; }
    // Makes a distributed state whole on every rank for `what`, within the host share
    // Config::psi_gather_share allows (above it every rank stops naming `what`), and books it in the
    // host forecast of `phase`. Collective for a part; a whole state is left as it is.
    void gather(StateBlock& psi, const char* what, MemPhase phase);
    // Releases what the build holds once the solve's results are taken.
    void release();
    // The isometry of side sys of bond b, at most M states, from the weighted density of the roots
    // of psi; dw receives the discarded weight; lam > 0 mixes the perturbative noise of the consumed
    // block into the density; rank_tol > 0 keeps more than M where the density's numerical rank
    // needs it (decimate_sys_bs).
    BlockC decimate(int b,
                    bool sys,
                    const StateBlock& psi,
                    const BondShape& s,
                    int M,
                    double* dw,
                    double lam,
                    double rank_tol);
    // White's prediction of every root of psi at bond b onto the next bond of the half (fwd: b+1),
    // through the system isometry cs and the environment isometry ce.
    StateBlock predict(int b, bool fwd, const StateBlock& psi, const BlockC& cs, const BlockC& ce);
    // Grows the next block of side sys after bond b through the isometry C into the chain: L[b]
    // from L[b-1] by site b, or R[b+1] from R[b+2] by site b+1.
    void grow(int b, bool sys, const BlockC& C);
    // The isometry of an untruncated chain-end block (the single-site init block).
    BlockC edge_isometry(bool sys) const;

    // The chain: the isometries of one side (sys: those that produced L[k], else R[k]), and the
    // write-through and the release of a block (out of core it is reloaded on demand).
    std::vector<BlockC>& isometries(bool sys) { return sys ? store_.CsysBc : store_.CenvBc; }
    void save_block(bool sys, int k);
    void free_block(bool sys, int k);
    // The blocks of bond b.
    const RenormBlock& left_of(int b) { return b == 0 ? vac_ : ensure_l(b - 1); }
    const RenormBlock& right_of(int b) { return b == K_ - 2 ? vac_ : ensure_r(b + 2); }

    // The sweep's Davidson threshold, and its noise amplitude with the jitter's seed.
    void begin_sweep(double dav_rtol, double noise_lam, int noise_seed);
    // The stash chain restarts: a half's first grow uploads its sources.
    void begin_half();
    // The bond's memory forecast starts empty; the bond's components add to it.
    void begin_bond();
    // The bond's memory forecast from its blocks, before the bond allocates them (grow_dir as in
    // build, fwd: the half's direction): the host forecast and, on a device run that solves, the
    // device forecast and the bond's plan, which the ranks agree on (collective above one rank).
    void forecast_bond(int b, int grow_dir, bool fwd);
    // The bond's end (nothing to do).
    void end_bond() {}
    // The bond's predicted device memory.
    const MemForecast& forecast() const { return forecast_; }
    // Whether the stash holds block `block` of the chain (the last grown one).
    bool stash_covers(int block) const;
    // The megabytes the stashed block holds on the device (0: none).
    double stash_mb() const;
    // A measurement visit of bond b holding the roots psi, with its fresh isometry cs (null at
    // b = 0), while both blocks are live; frees R[b+2] after it. In SU(2) the observables read the
    // bond's Abelian view (abelian_view.hpp): the M = S component of every root, and cs uncoupled.
    void measure(int b, const StateBlock& psi, const BlockC* cs, const BondVisitor& visit);
    // The energy of a predicted guess g on the bond after b in the half's direction with the host
    // Hamiltonian (a test of the SU(2) prediction; the replicated stores of a host run only).
    double guess_energy(int b, bool fwd, const DotBlockVec& g);

private:
    struct Impl;
    // Block L[i] / R[i] of the store, reloaded when it is paged out.
    RenormBlock& ensure_l(int i);
    RenormBlock& ensure_r(int i);
    // The shape of bond b with its blocks Lb and Rb, without the dot-extended bases.
    void block_shapes(int b, int grow_dir, const RenormBlock& Lb, const RenormBlock& Rb, BondShape& s) const;
    // The shape of block i of a side as the store saved it, else of the block in memory; empty for
    // a block on disk the store has no shape of.
    BlockShape known_shape(char side, int i) const;
    // Forms the P and Q of block X from its A and B for the complement orbitals `ext`, on the device
    // in a device run; X is the complementary block of the bond being built. The grow neither forms
    // nor stores them. stash: the device context that holds X's stubbed A/B (null: none). A no-op
    // when X has both families already, or is the vacuum, or `ext` is empty.
    void ensure_block_pq(RenormBlock& X, const std::vector<int>& ext, const GpuBondCtx* stash);
    // Restarts the stash chain: no block is stashed and both slots are released.
    void stash_reset();
    // The grow takes its block's complementary S from the matvec's completed S' (grow_s_mv; U(1),
    // above one rank, on the device). The same on every rank.
    bool grow_s_kept() const;
    // After a device grow that filled the slot `out` with block `bond`: keeps it as the stash and
    // releases the other slot, or restarts the chain when `out` is empty (the stash did not fit).
    void stash_advance(GpuBondCtx* out, int bond);

    const RunContext& ctx_;
    int K_, n_elec_, two_sz_;
    const Integrals& ints_;
    double ecore_;
    const RenormBlock& vac_;
    const RunOptions& opts_;
    const Distribution& dist_;
    bool use_gpu_, comp_shell_, use_ooc_, prof_, per_bond_, frozen_, dense_;
    // The cre/des are distributed over the ranks (U(1) above one rank).
    bool cd_dist_;
    ChainStore& store_;
    GpuBondCtx& cd_ctx_;
    SweepTimers& tim_;
    CdWindow cd_window_;
    std::vector<double> weights_{1.0};
    double theta_next_ = std::numeric_limits<double>::quiet_NaN();
    double dav_rtol_ = 1e-6;
    double noise_lam_ = 0.0;
    int noise_seed_ = 0;
    int grow_dir_ = 0;
    // The built bond's distributed roots (parts()): with Config::psi_split each q-group's blocks of
    // one contracted dot state (c2 for the sys density, c1 for the env one) go to a rank, the pieces
    // balanced by size, and the density pieces add on the sector owners; else each q-group goes to the
    // rank that decimates the sector of its label on the decimated side (sys: q, env: target − q).
    bool parts_ = false, part_env_ = false;
    std::map<SZ, int> part_owner_;
    std::map<std::pair<SZ, int>, int> part_piece_owner_;
    MemForecast forecast_;
    std::size_t psi_doubles_ = 0; // the bond's two-site state, for the grow's forecast
    BondBudget plan_;             // the bond's agreed plan
    int cd_window_bond_ = -100;   // the bond whose measurement visit opened the cre/des window
    // The grow stash: two slots, the one holding the last grown block and its index.
    GpuBondCtx g1slot_[2];
    // The forming chain of the current bond: the comp side's A/B sources, its formed P and Q.
    GpuBondCtx formpq_ctx_, formpq_pout_, formpq_qout_;
    // The matvec by cells: the normal side's A/B of the grid row's pairs, on every rank of the row, or
    // with ab_panels the windows of the rank's box.
    GpuBondCtx rowrep_ctx_;
    // The bond's panel store, from its build to the end of its solve (the compiled plan reads it).
    std::unique_ptr<BondPanels> panels_;
    // The bond holds the normal A/B as the device panels of its row boxes (the same on every rank).
    bool ab_panels_bond_ = false;
    // With s_panels: the windows of the normal side's S′ this rank's slot holds, from the build to the
    // end of the solve.
    GpuBondCtx s_panel_ctx_;
    // With S held by row tiles: the windows this rank holds of the S keys of the bond's dots, from the build to
    // the end of the solve (the couplings of the dots read them by tile rows).
    GpuBondCtx s_tile_ctx_;
    // The matvec by cells: per bond, the ratio of the counted matvec work per row of every sector
    // of the complementary block to its estimate at the bond's last visit, by the sector's (N, 2Sz):
    // the correction of the bond's next cut.
    std::map<int, std::map<std::pair<int, int>, double>> cell_cost_;
    // The store entries replicate_row_ab replaced on this rank (restored after the solve).
    std::vector<std::pair<BlockSparseOp*, BlockSparseOp>> rowrep_saved_;
    // Replicates the A/B of the row's pairs of the normal block N on every rank of the row: each
    // storage rank broadcasts the structure of its pairs' operators on the row (host), the other
    // ranks hold it as foreign stubs for the bond's terms, and the values go to rowrep_ctx_ (packed
    // by the storage rank from where `own` resolves them, broadcast on the row).
    void replicate_row_ab(RenormBlock& N, const GpuBondCtx* own);
    // The A/B of the row's pairs of the normal block N as the panels of the ranks' row boxes (the bond's
    // box and pair slots on the distribution): the structure as replicate_row_ab gives it; each pair's
    // storage rank sends every rank of the pair's slot the windows of its panel of every block
    // (ab_panel_windows), one exchange on the row, into rowrep_ctx_ under the blocks' ids, and panels_
    // holds the windows.
    void assemble_ab_panels(RenormBlock& N, const GpuBondCtx* own);
    // With s_panels = 2: the normal side's S′ of h (the one-index keys of this rank's slot, whole on the host
    // after build_comp) as the panels of its box: every factor block named (block N's id, family S, view
    // kViewExt, key (i, s, factor)), its windows (ab_panel_windows) uploaded to s_panel_ctx_ and held in
    // panels_, the host block a stub of its structure and diagonal.
    void assemble_s_panels(CompH& h, bool sys_normal, const RenormBlock& N);
    // With s_panels on the device: the windows the comp-S forming left in s_panel_ctx_ for the sink's named
    // blocks, registered there and held in panels_.
    void hold_s_panels(const SPanelSink& sink);
    // With S held by row tiles: the windows this rank holds of the S keys of orbital c1 in Lb (a null Lb: none)
    // and of c2 in Rb, uploaded to s_tile_ctx_ under the blocks' ids and held in panels_.
    void hold_s_tiles(const RenormBlock* Lb, int c1, const RenormBlock* Rb, int c2);
    // With the store's one-index panels (slot_keys), the S keys of the dots' orbitals held by row tiles as the
    // panels of the boxes of their slots: every rank of the slot of key (c, s) receives from the tiles' holders its
    // window of every block, the columns K (with one complementary panel also the rows K) on the normal side
    // and the rows J of its cells on the complementary side, into s_tile_ctx_ under the blocks' ids, held in
    // panels_ (bond b).
    void hold_s_dot_panels(const RenormBlock* Lb, int c1, const RenormBlock* Rb, int c2, int b);
    // The row boxes of bond b (Distribution::set_bond_box, bond_box): the planned box of the bond
    // (plan_box_) or else the run's, unless a grid row holds fewer of the bond's pair keys than it has
    // slots; with `say` and profiling a box other than the one asked for is printed.
    void choose_bond_box(int b, bool say);
    // With mv_box_plan: the box the forecast of bond `bond` chose (choose_bond_box asks for it).
    struct PlannedBox {
        int bond = -100;
        BoxShape want;
    };
    PlannedBox plan_box_;
    // Puts back the store entries replicate_row_ab replaced and releases the replicas or panels.
    void release_row_replicas();
    RenormBlock* formpq_blk_ = nullptr;
    GpuBondCtx* g1prev_ = nullptr;
    int g1prev_bond_ = -100, g1fill_ = 0;
    // The built bond between build() and solve().
    std::unique_ptr<Impl> built_;
    // The blocks (left side, index) whose owners hold their keys' cre whole for the bond (compop_cd_rows_own), by
    // rows again at release().
    std::vector<std::pair<bool, int>> cd_whole_;
    // The matvec's completed comp-S of the half this bond grows, from the solve to the grow.
    std::unique_ptr<KeptS> kept_s_;
};

} // namespace compop
