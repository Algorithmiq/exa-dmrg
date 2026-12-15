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

#pragma once

#include <array>
#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>

#include "compop/algebra/dotblocks.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/core/coupled.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/heff/term_list.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/matvec/expander.hpp"
#include "compop/matvec/matvec.hpp"
#include "compop/matvec/panels.hpp"
#include "compop/store/renorm_block.hpp"

// Four-operator effective Hamiltonian of the complementary-operator algorithm.
// Each Hamiltonian term µ is a product of four
// separate operators, one per coarse site of the two-site superblock  L | C1 | C2 | R :
//     H = Σ_µ  Ô^L_µ ⊗ Ô^{C1}_µ ⊗ Ô^{C2}_µ ⊗ Ô^R_µ
// O^L, O^R act on the renormalized blocks (dim M_L, M_R); O^{C1}, O^{C2} are the bare
// 4×4 operators on the two centre sites. The matvec applies them index-by-index with
// the fermion sign ζ_{µ l c1 c2}.
//
// The flat index of the dense form of Ψ is row = l*4 + c1, column = c2*M_R + r (DotLayout); the
// engine holds Ψ block-sparse (DotBlockVec). The layout and the sign conventions are gated
// bit-exact against the dense reference matvec (apply_heff_dense) in the test suite.

namespace compop {

struct PlanBudget;
struct BSBlock; // the identity / parity operators of a block the recipes reference (dotblocks_internal.hpp)

// Per-bond term-list container built by build_comp: owns the sys/env dot-extended
// factors, the µ-term list, the centre-site dots, and the device-forming recipes. In SU(2) mode
// (build_comp_su2, heff/matvec_su2.hpp) the labels are (N, 2S), the dots the reduced 3 × 3 site
// matrices and Ψ lives on the coupled entry pairs of cbL × cbR.
struct CompH {
    int ML = 0, MR = 0;
    SZ target;                              // target total quantum number (N, 2Sz) of Ψ/σ
    std::vector<SecRange> sysSecs, envSecs; // sector ranges of the L / R block bases
    // SU(2): the dot-extended coupled bases of sys and env
    CoupledBasis cbL, cbR;
    SysDotOps sys; // owns the sys factors (.facs) the terms point into
    EnvDotOps env; // owns the env factors
    // The µ-term list, each term a (sys = O^L ⊗ D1 | env = D2 ⊗ O^R) factored product
    // with 4 × 4 dots; its owner comes from the Distribution (build_comp).
    TermList terms;
    // Internal coupling (Lb↔c1 / c2↔Rb): the O^L/O^R blocks of these terms point at the
    // stored RenormBlock operators (Lb/Rb.{A,B,…}) — disk-streamable, exactly the
    // serialized set — so only the small 4×4 centre-site dots are built per bond and must be
    // owned here. std::deque: push_back never invalidates element addresses, and a deque move
    // (CompMatvec::build does h = std::move(src)) preserves them — the terms hold pointers in.
    std::deque<DenseMatrix> mu_dots;
    // Block-data-ptr → operator family (0=a 1=A 2=B 3=S 4=P 5=Q 6=H) for the [BSMEM] d_op breakdown.
    // Populated by build_comp over both the dot-extended sys/env facs and the stored Lb/Rb operators
    // the internal-coupling terms read, so a stored block gets its own family whichever of two
    // byte-identical blocks reaches the plan's operand table first.
    std::unordered_map<const double*, signed char> op_family;
    // Profiling ≥ 3: per block data ptr its origin (OpTag::Origin), family and whether this rank
    // owns its key — the [vram-ledger] attribution of what the bond's matvec holds on the device.
    std::unordered_map<const double*, OpTag> op_tag;
    // Device-resident comp-ops: per host comp-op output block (keyed by its data ptr) the
    // forming reductions Σ w·op(src) that reproduce it from the stored ops. make_device_plan marks
    // those plan operands formed and emits plan.form so GpuExecutor builds them in d_op (no upload). Empty
    // ⇒ every operator uploaded. `keep` holds the identity/parity operands of the two blocks the
    // reductions read besides the stored ops. release_host_operands frees both.
    std::map<const double*, std::vector<FormEntry>> comp_forms;
    std::vector<std::shared_ptr<BSBlock>> keep;
    // The comp-S of both halves came from the device region above one rank (U(1)): sys.S and env.S
    // hold owned factors (no borrowed store blocks) on the ranks that hold them. s_parts: the S split
    // of the sys (0) and env (1) keys, empty without the split.
    bool s_region = false;
    std::array<SSplit, 2> s_parts;
    // The bond's operator panels on this rank (build_comp's store when it holds any, else null): the
    // plan reads the windows of the blocks it holds (take_panels). The store outlives the matvec.
    const PanelStore* panels = nullptr;
};

// Build the four-operator term list for the bond with left block Lb (renormalized,
// {0..b-1}), centre sites c1=b and c2=b+1, right block Rb ({b+2..K-1}). sys_normal
// selects the 2-index decomposition: true = normal A,B on sys (k_sys² terms),
// false = normal A,B on env (k_env² terms). Same H either way.
// comp_shell: build the complementary-op facs as compact shells (structure and block diagonals;
// the matvec executor forms their values from comp_forms) instead of the host sums — skips the
// bulk of build_comp. The map-based apply_bs needs the values, so it needs comp_shell = false.
// Default false = full materialization.
// ab_ctx (optional, np>1 GPU): the predecessor grow's A/B device stash — the comp-S device
// forming resolves its stored sources against it instead of re-uploading them every bond.
// run: the symmetry, the configuration and the distribution (the term owners, HTerm::owner, and the
// comp-S completion).
// device: the bond runs on the device. Above one rank a shelled comp-S is formed there; on the
// host it is materialized and completed by the host merge (its partials need the merge).
// In SU(2) mode the terms come from build_comp_su2: with comp_shell on the device the S' of both
// halves is formed there from the owned sources (resolved against ab_ctx) and the complementary
// factors are shells; otherwise everything is materialized on the host. The comp half's P'/Q' are
// read from its block (formed ahead) or expanded from its A/B.
// panels: this rank's operator panels of the bond (matvec/panels.hpp). In row boxes the adjoint terms
// read the complementary side's column panels where the store holds them, and the one-index and H
// terms go on their slots (PanelStore::slot_keys); without panels every block is whole.
// Collective above one rank: the comp-S completion, the S split and the SU(2) term check run
// collectives, so every rank calls it for the same bond.
CompH build_comp(const RunContext& run,
                 const RenormBlock& Lb,
                 int c1,
                 const RenormBlock& Rb,
                 int c2,
                 const Integrals& ints,
                 int n_elec,
                 int two_sz,
                 bool sys_normal = true,
                 bool comp_shell = false,
                 const GpuBondCtx* ab_ctx = nullptr,
                 bool device = true,
                 const PanelStore& panels = NoPanels{});

// The bond matvec over a CompH, which is moved in and owned here (the term operator pointers stay
// valid); the device executor lets it go (release_host_operands). The run's chain expander
// (matvec/expander.hpp) turns the terms into units. U(1): each Hamiltonian term µ is expanded into
// its centre-site dot-state transitions (c1,c2)→(c1',c2') with a scalar weight, since with Abelian
// symmetry a site operator connects single site states; the block operators O^L/O^R stay at
// dimension M_L/M_R (no 4M_L×4M_R materialization), the L↔c1 and c2↔R Jordan-Wigner coupling is folded
// into the stored operators at build time (dot-transfer form, see dotblocks.hpp), then factored back
// into the four separate factors (O^L block, O^C1/O^C2 dots, O^R block). SU(2): the units are the
// terms, every chain weighted by its recoupling scalars over the coupled entries.
class CompMatvec final : public Matvec {
public:
    // left/right block dims, number of units (all ranks)
    int ML = 0, MR = 0, nterm = 0;
    CompH h; // owns the operators the terms point into
    // Build the per-bond units from the four-operator term list with the run's chain expander, and
    // keep this rank's owner range of them (MPI: each rank produces a partial σ / diagonal that the
    // solve completes; one rank: every unit). U(1): the units are sorted by output block; the
    // odd-h.c. output coupling parity (-1)^{N_L(ket)} is not folded into operator copies — it is
    // derived from (hc && odd && OL) + the ket sector's particle-number parity wherever a unit is
    // applied (CPU apply, plan replay, diagonal) and rides as the per-GEMM sign on the device (see
    // MatvecPlan::G2::sgn). run: the symmetry, the configuration and the distribution (the unit slice
    // and, for the device Davidson, the vector slices and completions); it must outlive this object.
    void build(const RunContext& run, CompH&& src);
    // The reference matvec straight from the units (U(1): block by block through maps, the
    // two-stage U/V intermediates kept block-sparse; SU(2): apply_su2), the oracle of the compiled
    // plan. It reads every operator's host values, so it needs materialized factors
    // (comp_shell = false).
    DotBlockVec apply_bs(const DotBlockVec& psi) const;

    // The device plan: the PlanCompiler over the expander's units under the symmetry's compile
    // policy, Ψ/σ/U/V packed per (sector,sector) block. The budget is decided first and its
    // residency changes applied (prepare_matvec_residency); tight: the request after an executor
    // that did not fit (rolling forming, U/V from the VRAM free now).
    MatvecPlan make_device_plan(bool tight = false) const;
    // The plan the host executes: the same compile under the host budget (host_plan_budget), no
    // device memory read and no residency change.
    MatvecPlan make_host_plan() const;
    // The CPU replay of a plan (replay_plan_host) on a DotBlockVec.
    DotBlockVec apply_bs_via_plan(const MatvecPlan& plan, const DotBlockVec& psi) const;
    // Override the GPU U/V chunk budget (doubles per buffer) and the units expanded per compile pass
    // from the caller (Python) instead of the COMPOP_* environment variables. <=0 keeps the env/adaptive
    // default.
    void set_chunk_budget(long doubles) { chunk_budget_ = doubles; }
    void set_plan_batch(int n) { plan_batch_ = n; }
    // Keep the completed comp-S of one half (0 = sys, 1 = env) for the grow of that half when the
    // operator data go: take_kept_s hands it over (KeptS::valid only when h.s_region).
    void keep_s(int side) { keep_side_ = side; }
    std::unique_ptr<KeptS> take_kept_s();
    // Device-resident operator context holding the sys/env block's just-grown operators
    // (cre/des/A/B/S/H). When set, the GpuExecutor ctor references these blocks instead of
    // re-uploading them (op_ctx->device(host_ptr) resolves the resident device address) — the
    // renormalized operators stay on the GPU across the bond boundary. nullptr → upload all.
    void set_op_ctx(const GpuBondCtx* c) { op_ctx_ = c; }
    // The chain expander of the bond (null before build and after the upload released it).
    const ChainExpander* expander() const { return ex_.get(); }

    // Block-sparse diagonal of H_eff: the Davidson preconditioner directly as a DotBlockVec over the
    // canonical target structure — no dense matrix is formed. This rank's units only.
    DotBlockVec diagonal() const override;
    std::unique_ptr<DiagonalPlan> diagonal_plan() const override;
    bool diagonal_partial() const override { return true; }
    // Device-hydrated cre/des have no host values.
    bool host_capable() const override;

protected:
    MatvecPlan compile_device(bool tight) override { return make_device_plan(tight); }
    MatvecPlan compile_host() override { return make_host_plan(); }
    const GpuBondCtx* op_ctx() const override { return op_ctx_; }
    // The operator block data (h.sys/h.env DotOps, the term list, the units, the forming entries —
    // the tens-of-GB per-bond transient): the device holds its copies, and pack/unpack read only
    // h.sysSecs/envSecs/target.
    void release_host_operands() override;

private:
    // The bond's plan budget (operand census, device memory, request; n = the packed Ψ length; the
    // windows of a windowed plan).
    PlanBudget plan_budget_for(bool tight, long n, const VecWindows& windows) const;
    // The plan of this rank's units under the budget pb: content dedup against the bond's operator
    // context, the operand families and tags of h and the forming entries h.comp_forms; windowed
    // when windows is set.
    MatvecPlan compile_plan(const PlanBudget& pb, const VecWindows* windows = nullptr) const;
    // The windows of the device plan (Config::mv_windows): above one rank, in U(1) with the q-group
    // order and the device Davidson; empty otherwise. The same on every rank.
    VecWindows device_windows() const;
    // Whether the device plan takes the reach form (Config::mv_reach; the same on every rank).
    bool reach_form() const;

    // Moves the kept half's S' and split out of h (at most once).
    void move_kept_s();

    std::unique_ptr<ChainExpander> ex_; // this rank's units (set by build; released after the upload)
    int keep_side_ = -1;                // the half whose comp-S the grow takes (keep_s), -1: none
    std::unique_ptr<KeptS> kept_;
    const GpuBondCtx* op_ctx_ = nullptr; // borrowed; owned by the sweep, valid for this bond's Davidson
    long chunk_budget_ = 0;              // U/V chunk budget override; <=0 → env (COMPOP_GPU_CHUNK_DOUBLES) / adaptive
    int plan_batch_ = 0;                 // units per compile pass;    <=0 → env (COMPOP_PLAN_BATCH) / 32768
};

} // namespace compop
