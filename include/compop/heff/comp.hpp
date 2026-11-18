#pragma once

#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>

#include "compop/algebra/dotblocks.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/store/renorm_block.hpp"

// Four-operator effective Hamiltonian of the complementary-operator algorithm
// (arXiv:2311.02854, Eq. 5/7/9-13). Each Hamiltonian term µ is a product of FOUR
// separate operators, one per coarse site of the two-site superblock  L | C1 | C2 | R :
//     H = Σ_µ  Ô^L_µ ⊗ Ô^{C1}_µ ⊗ Ô^{C2}_µ ⊗ Ô^R_µ        (Eq. 5)
// O^L, O^R act on the renormalized blocks (dim M_L, M_R); O^{C1}, O^{C2} are the bare
// 4×4 operators on the two centre sites. The matvec applies them index-by-index with
// the fermion sign ζ_{µ l c1 c2} (Eq. 7).
//
// Ψ is stored as a 4M_L × 4M_R matrix: row = l*4 + c1, column = c2*M_R + r. The layout
// and the sign conventions are gated bit-exact against the dense reference matvec
// (apply_heff_dense) in the test suite.

namespace compop {

struct PlanBudget;
struct BSBlock; // the identity / parity operators of a block the recipes reference (dotblocks_internal.hpp)

// Where an operand block comes from, for the device-memory attribution: a stored operator of the
// left or right block, or a dot-extended factor of the sys (L⊗c1) or env (c2⊗R) side. owned: this
// rank owns the block's key (pair / S-term owner), 0 = a foreign key, −1 = no owner (H).
struct OpTag {
    enum Origin : signed char { StoredL = 0, StoredR = 1, SysFac = 2, EnvFac = 3 };
    signed char origin = 0, fam = 0, owned = -1;
};

// One µ-term, as a (sys = O^L⊗O^C1 | env = O^C2⊗O^R) factored product. The L/C1 and
// C2/R internal Jordan-Wigner strings are already baked into the factor operators
// (the PX/oP factors), so the only remaining sign is the sys|env coupling parity on
// the N(sys) = N_L(l) + N(c1) state — applied to the input (hc=false) or output
// (hc=true) side of the contraction.
struct Quad {
    const BlockSparseOp* OL = nullptr;  // M_L × M_L block-sparse, nullptr = identity (acts on l)
    const DenseMatrix* OC1 = nullptr;   // 4 × 4,     nullptr = identity (acts on c1)
    const DenseMatrix* OC2 = nullptr;   // 4 × 4,     nullptr = identity (acts on c2)
    const BlockSparseOp* ORr = nullptr; // M_R × M_R block-sparse, nullptr = identity (acts on r)
    double coeff = 1.0;
    bool hc = false;  // hermitian-conjugate partner (sys transposed, env as-is, parity on output)
    bool odd = false; // apply the N(sys) coupling parity
    // MPI owner rank of this µ-term (0 for a 1-rank communicator). 2-index terms follow their
    // spin-orbital pair's owner (compop_pair_owner — the same map that splits the P/Q forming and
    // the grow, so a term's A/B/P/Q operands are local to its owner); terms over replicated
    // operators (a†/S/H/couplings) round-robin. Assigned in build_comp.
    int owner = 0;
    // Spin rank (doubled) of the sys and env operators this µ-term couples to a scalar; the SU(2)
    // recoupling scalar of each (l, r) → (l', r') GEMM chain is computed from it (term_factor,
    // coupled.hpp). 0 in U1 mode.
    int two_k = 0;
    // Cost key for the per-key work dump (COMPOP_COST_DUMP): 8 · the canonical pair index of the
    // key the owner is computed from (compop_pair_index; for an S term the diagonal pair of (i, s)) +
    // the class: 0 two-index term, 1 S coupling, 2 internal two-index coupling, 3 internal S
    // coupling, 4 round-robin term (the running index in place of the pair index).
    int key = -1;
};

// Per-bond term-list container built by build_comp: owns the sys/env dot-extended
// factors, the µ-term list, the centre-site 4×4 dots, and the device-forming recipes.
struct CompH {
    int ML = 0, MR = 0;
    SZ target;                              // target total quantum number (N, 2Sz) of Ψ/σ
    std::vector<SecRange> sysSecs, envSecs; // sector ranges of the L / R block bases
    SysDotOps sys;                          // owns the sys factors (.facs) the Quads point into
    EnvDotOps env;                          // owns the env factors
    std::vector<Quad> mu;                   // the µ-term list (Eq. 5)
    // Internal coupling (Lb↔c1 / c2↔Rb): the O^L/O^R blocks of these Quads point at the
    // STORED RenormBlock operators (Lb/Rb.{A,B,…}) — disk-streamable, exactly the
    // serialized set — so only the small 4×4 centre-site dots are built per bond and must be
    // OWNED here. std::deque: push_back never invalidates element addresses, and a deque move
    // (CompBatched::build does h = std::move(src)) preserves them — the Quads hold pointers in.
    std::deque<DenseMatrix> mu_dots;
    // Block-data-ptr → operator family (0=a 1=A 2=B 3=S 4=P 5=Q 6=H) for the [BSMEM] d_op breakdown.
    // Populated by build_comp (which has Lb/Rb in scope) over BOTH the dot-extended sys/env facs AND
    // the STORED Lb/Rb operators that the relocated coupling Quads reference — so make_gpu_comp_plan_bs
    // attributes a relocated block correctly even when it is uploaded before its content-dedup partner.
    std::unordered_map<const double*, signed char> op_family;
    // Profiling ≥ 3: per block data ptr its origin (OpTag::Origin), family and whether this rank
    // owns its key — the [vram-ledger] attribution of what the bond's matvec holds on the device.
    std::unordered_map<const double*, OpTag> op_tag;
    // Device-resident comp-ops: per host comp-op OUTPUT block (keyed by its data ptr) the
    // forming reductions Σ w·op(src) that reproduce it from the stored ops. make_gpu_comp_plan_bs marks
    // those plan operands FORMED and emits plan.form so GpuCompBs builds them IN d_op (no upload). Empty
    // ⇒ every operator uploaded. `keep` holds the identity/parity operands of the two blocks the
    // reductions read besides the stored ops. Both are freed with the fh transient after the upload.
    std::map<const double*, std::vector<FormEntry>> comp_forms;
    std::vector<std::shared_ptr<BSBlock>> keep;
};

// Build the four-operator term list for the bond with left block Lb (renormalized,
// {0..b-1}), centre sites c1=b and c2=b+1, right block Rb ({b+2..K-1}). sys_normal
// selects the 2-index decomposition: true = normal A,B on sys (k_sys² terms),
// false = normal A,B on env (k_env² terms). Same H either way.
// comp_shell (GPU matvec only): build the complementary-op facs as compact shells (structure and
// block diagonals; the GPU forms their values in d_op) instead of the host sums — skips the bulk of
// build_comp. Invalid for the CPU apply_bs path (the comp-op values are not on the host).
// Default false = full materialization.
// ab_ctx (optional, np>1 GPU): the predecessor grow's A/B device stash — the comp-S device
// forming resolves its stored sources against it instead of re-uploading them every bond.
// dist: the term owners (Quad::owner) and the comp-S completion.
CompH build_comp(const RenormBlock& Lb,
                 int c1,
                 const RenormBlock& Rb,
                 int c2,
                 const Integrals& ints,
                 int n_elec,
                 int two_sz,
                 bool sys_normal = true,
                 bool comp_shell = false,
                 const GpuBondCtx* ab_ctx = nullptr,
                 const Distribution& dist = dist_1d());

// Build-once / apply-many block-sparse σ kernel (arXiv:2311.02854, Eqs. 9-13). Each Hamiltonian
// term µ (Eq. 5) is expanded into its centre-site dot-state transitions (c1,c2)→(c1',c2') with a
// scalar weight — the Abelian-SZ case where "O^μ_{C₁'C₁} and O^μ_{C₂'C₂} are just numbers, and Eqs.
// (9),(10) can be omitted" (paper §2.2). The block operators O^L/O^R stay at dimension M_L/M_R (no
// 4M_L×4M_R materialization); the L↔c1 and c2↔R Jordan-Wigner coupling is folded into the stored
// operators at BUILD time (dot-transfer form, see dotblocks.hpp), then factored back into the four
// separate factors (O^L block, O^C1/O^C2 4×4 dots, O^R block). apply_bs keeps Ψ/σ and the two-stage
// U/V intermediates block-sparse; with set_use_gpu the same plan runs on the device (GpuCompBs). The
// referenced CompH is moved in and owned by the plan (the Quad operator pointers stay valid).
struct CompBatched {
    int ML = 0, MR = 0, nterm = 0; // left/right block dims, number of dot-resolved terms
    // h/terms are `mutable` so the const apply_bs can RELEASE the operator block data (h.sys/
    // h.env DotOps, the Quad/Term lists — the tens-of-GB per-bond fh transient) right after
    // the GPU plan is uploaded to the device: the GPU path never reads them again (it runs off d_op +
    // the lightweight h.sysSecs/envSecs/target that pack/unpack need). Frees fh before the long
    // Davidson loop + decimate + grow, so it doesn't sit resident through the RSS-peak phases.
    mutable CompH h; // owns the operators the terms point into
    // One dot-state-resolved term: O^L · Ψ(c1,c2) · op(O^R) → σ(c1',c2'), weight w.
    struct Term {
        int c1, c2, c1p, c2p;    // input / output centre-site states
        double w;                // q.coeff · O^C1[c1',c1] · O^C2[c2',c2]
        const BlockSparseOp* OL; // M_L×M_L block-sparse (nullptr = identity on l)
        const BlockSparseOp* OR; // M_R×M_R block-sparse (nullptr = identity on r)
        bool hc;                 // O^S,O^E transposed; coupling parity on the OUTPUT
        bool odd;                // apply the N(sys) coupling parity
        int owner;               // MPI owner rank (from the Quad; see Quad::owner)
        int two_k = 0;           // coupled spin rank of the sys/env operator pair (Quad::two_k)
        int key = -1;            // cost key (Quad::key)
    };
    mutable std::vector<Term> terms; // sorted by output block (c1'*4+c2') (see `h` above)
    // MPI term slice [t_lo, t_hi): this rank's contiguous share of `terms`. Multi-rank, build()
    // stable-sorts the terms by owner (Distribution::slice_units; the owners come from build_comp,
    // aligned with the P/Q forming and grow splits) and the slice is this rank's owner range; every rank computes
    // the same partition from the identical pre-sort list. apply_bs, the GPU plan AND
    // diagonal_bs cover ONLY the slice, so a rank produces a PARTIAL σ / diagonal and the
    // driver Allreduces them (σ per Davidson iteration, the diagonal once per bond). With a
    // 1-rank communicator the list is untouched and the slice is [0, nterm) — bit-identical to
    // a serial build.
    int t_lo = 0, t_hi = 0;
    // Build the per-bond plan from the four-operator term list (Eq. 5): expand each µ-term into
    // its dot-state transitions and sort by output block. The odd-h.c. output coupling parity
    // (-1)^{N_L(ket)} is NOT folded into operator copies — it is derived from (hc && odd && OL)
    // + the ket sector's particle-number parity wherever the term is applied (CPU apply, plan
    // replay, diagonal) and rides as the per-GEMM sign on the device (see GpuCompBsPlan::G2::sgn).
    // dist: the term slice and, for the device Davidson, the vector slices and completions; it must
    // outlive this object.
    void build(CompH&& src, const Distribution& dist = dist_1d());
    // Block-sparse matvec: σ = H·Ψ (Eqs. 9-13) with the wavefunction and the two-stage U/V
    // intermediates kept block-sparse (no dense 4M_L×4M_R matrix). Ψ/σ are DotBlockVec over
    // h.sysSecs/h.envSecs (the L/R block sectors the operators index into).
    DotBlockVec apply_bs(const DotBlockVec& psi) const;

    // Device-resident Davidson: the whole Krylov loop runs on the GPU via
    // gpu_davidson_ground (V/W device-resident; only the k×k Rayleigh matrix crosses PCIe).
    // psi = guess in / converged vector out. Returns NaN when the device path is unavailable
    // (CPU mode, COMPOP_HOST_DAVIDSON, VRAM too tight, any CUDA failure) — the caller then
    // falls back to the host davidson_ground_bs. Same convergence policy as the host loop
    // (residual-only stop at rtol — the driver's per-sweep value, default 1e-7 — and maxdim
    // clamped to VRAM).
    double davidson_bs_gpu(const DotBlockVec& diag,
                           DotBlockVec& psi,
                           int max_it = 120,
                           double rtol = 1e-7,
                           bool diag_partial = false) const;

    // Export the block-sparse matvec (apply_bs) as a GpuCompBsPlan — Ψ/σ/U/V packed
    // per (sector,sector) block (VRAM ~S× smaller than a flat per-term layout). apply_bs_via_plan
    // replays it on the CPU (validates the plan == apply_bs; also the GPU executor's reference).
    // The budget is decided first and its residency changes applied (prepare_matvec_residency);
    // tight: the request after an executor that did not fit (rolling forming, U/V from the VRAM
    // free now).
    GpuCompBsPlan make_gpu_comp_plan_bs(bool tight = false) const;
    DotBlockVec apply_bs_via_plan(const GpuCompBsPlan& plan, const DotBlockVec& psi) const;
    // Pack a DotBlockVec into the plan's canonical packed layout / unpack a packed σ back. These are
    // the host side of GpuCompBs::apply (which takes packed arrays).
    std::vector<double> pack_psi(const GpuCompBsPlan& plan, const DotBlockVec& psi) const;
    DotBlockVec unpack_sig(const GpuCompBsPlan& plan, const std::vector<double>& packed) const;
    // Route apply_bs through the device-resident GpuCompBs (built lazily on first use). The executor
    // holds operator pointers into this object's h, so it must not outlive *this.
    void set_use_gpu(bool on);
    // Override the GPU U/V chunk budget (doubles per buffer) and the tps build-batch size from the
    // caller (Python) instead of the COMPOP_* environment variables. <=0 keeps the env/adaptive default.
    void set_chunk_budget(long doubles) { chunk_budget_ = doubles; }
    void set_plan_batch(int n) { plan_batch_ = n; }
    // Device-resident operator context holding the sys/env block's just-grown operators
    // (cre/des/A/B/S/H). When set, the GpuCompBs ctor REFERENCES these blocks instead of
    // re-uploading them (op_ctx->device(host_ptr) resolves the resident device address) — the
    // renormalized operators stay on the GPU across the bond boundary. nullptr → upload all.
    void set_op_ctx(const GpuBondCtx* c) { op_ctx_ = c; }

    // Block-sparse diagonal of H_eff: the Davidson preconditioner directly as a DotBlockVec over the
    // canonical target structure — NO dense 4M_L×4M_R matrix is formed. Only N-conserving terms
    // contribute (a†/A/P/S are off-diagonal in N): cheap, parity-free.
    DotBlockVec diagonal_bs() const;

private:
    // Lazy per-bond device build (plan + executor + fh release) — shared by apply_bs and
    // davidson_bs_gpu, whichever runs first.
    void ensure_gpu_plan(bool tight = false) const; // the device plan alone (the executor reads it in ensure_gpu_bs)
    void ensure_gpu_bs(bool tight = false) const;
    // The bond's plan budget (operand census, device memory, request) and the compile under it.
    PlanBudget plan_budget_for(bool tight) const;
    GpuCompBsPlan compile_gpu_comp_plan_bs(const PlanBudget& pb) const;

    bool use_gpu_ = false;
    const Distribution* dist_ = &dist_1d(); // set by build

    mutable bool host_matvec_ = false;   // this rank's executor did not fit: the host matvec serves the bond
    const GpuBondCtx* op_ctx_ = nullptr; // borrowed; owned by the sweep, valid for this bond's Davidson
    long chunk_budget_ = 0;              // U/V chunk budget override; <=0 → env (COMPOP_GPU_CHUNK_DOUBLES) / adaptive
    int plan_batch_ = 0;                 // tps build-batch override;   <=0 → env (COMPOP_PLAN_BATCH) / 32768
    mutable std::unique_ptr<GpuCompBsPlan> bsplan_; // cached block-sparse plan (pack/unpack need it)
    mutable std::unique_ptr<GpuCompBs> gpu_bs_;     // lazy block-sparse device executor (apply_bs)
};

} // namespace compop
