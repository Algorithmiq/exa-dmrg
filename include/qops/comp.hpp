#pragma once

#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>

#include "qops/cuda_comp.hpp"
#include "common/matrix.hpp"
#include "common/quantum_number.hpp"
#include "qops/blockvec.hpp"
#include "qops/dotblocks.hpp"
#include "qops/qops.hpp"

// complementary-operator 1:1 four-operator effective Hamiltonian (arXiv:2311.02854, Eq. 5/7/9-13).
// Each Hamiltonian term µ is a product of FOUR separate operators, one per coarse
// site of the two-site superblock  L | C1 | C2 | R :
//     H = Σ_µ  Ô^L_µ ⊗ Ô^{C1}_µ ⊗ Ô^{C2}_µ ⊗ Ô^R_µ        (Eq. 5)
// O^L, O^R act on the renormalized blocks (dim M_L, M_R); O^{C1}, O^{C2} are the bare
// 4×4 operators on the two centre sites. The matvec applies them index-by-index with
// the fermion sign ζ_{µ l c1 c2} (Eq. 7). This is the 1:1 complementary-operator architecture; our
// earlier 2-block "dot-transfer" form folded L+c1 / c2+R together (a deviation).
//
// Ψ is stored as the same 4M_L × 4M_R matrix as the other kernels: row = l*4 + c1,
// column = c2*M_R + r. Verified bit-identical to apply_heff_dense.

namespace dmrg {

// One complementary-operator term, as a (sys = O^L⊗O^C1 | env = O^C2⊗O^R) factored product. The fermion
// sign reuses the validated 2-block convention: the L/C1 and C2/R internal Jordan-
// Wigner strings are already baked into the factor operators (the PX/oP factors), so
// the only remaining sign is the sys|env coupling parity on the N(sys)=N_L(l)+N(c1)
// state — applied to the input (contract) or output (contract_hc), exactly as the
// dense kernel's contract/contract_hc.
struct Quad {
    const BlockSparseOp* OL = nullptr;  // M_L × M_L block-sparse, nullptr = identity (acts on l)
    const DenseMatrix* OC1 = nullptr;   // 4 × 4,     nullptr = identity (acts on c1)
    const DenseMatrix* OC2 = nullptr;   // 4 × 4,     nullptr = identity (acts on c2)
    const BlockSparseOp* ORr = nullptr; // M_R × M_R block-sparse, nullptr = identity (acts on r)
    double coeff = 1.0;
    bool hc = false;   // contract_hc (sys transposed, env as-is, parity on output)
    bool odd = false;  // apply the N(sys) coupling parity
};

struct CompH {
    int ML = 0, MR = 0;
    SZ target;                 // target total quantum number (N, 2Sz) of Ψ/σ
    std::vector<int> NL;       // particle number N_L(l) of each left-block state
    std::vector<SecRange> sysSecs, envSecs;  // sector ranges of the L / R block bases
    SysDotOps sys;             // owns the sys factors (.facs) the Quads point into
    EnvDotOps env;             // owns the env factors
    std::vector<Quad> mu;      // the µ-term list (Eq. 5)
    // complementary-operator-faithful internal coupling (Lb↔c1 / c2↔Rb): the O^L/O^R blocks of these Quads
    // point at the STORED RenormBlock operators (Lb/Rb.{A,B,…}) — disk-streamable, exactly the
    // serialized set — so only the small 4×4 centre-site dots are built per bond and must be
    // OWNED here. std::deque: push_back never invalidates element addresses, and a deque move
    // (CompBatched::build does h = std::move(src)) preserves them — the Quads hold pointers in.
    std::deque<DenseMatrix> mu_dots;
    // Block-data-ptr → operator family (0=a 1=A 2=B 3=S 4=P 5=Q 6=H) for the [BSMEM] d_op breakdown.
    // Populated by build_comp (which has Lb/Rb in scope) over BOTH the dot-extended sys/env facs AND
    // the STORED Lb/Rb operators that the relocated coupling Quads reference — so make_gpu_comp_plan_bs
    // attributes a relocated block correctly even when it is uploaded before its content-dedup partner.
    std::unordered_map<const double*, signed char> op_family;
    // Stage 3 (device-resident comp-ops): per host comp-op OUTPUT block (keyed by its data ptr) the
    // forming reductions Σ w·op(src) that reproduce it from the stored ops. make_gpu_comp_plan_bs marks
    // those op_data blocks FORMED and emits plan.form so GpuCompBs builds them IN d_op (no upload). Empty
    // ⇒ every operator uploaded. comp_src OWNS the derived (bx.*) forming-source blocks the recipe points
    // into (stored X.A/B/S sources are referenced directly). Freed with the fh transient after the upload.
    std::map<const double*, std::vector<CompFormRed>> comp_forms;
    std::vector<DenseMatrix> comp_src;
};

// Build the four-operator term list for the bond with left block Lb (renormalized,
// {0..b-1}), centre sites c1=b and c2=b+1, right block Rb ({b+2..K-1}). sys_normal
// selects the 2-index decomposition (see apply_heff_dense): true = normal A,B on sys
// (k_sys² terms), false = normal A,B on env (k_env² terms). Same H either way.
// comp_shell (GPU matvec only): build the complementary-op facs as zero-filled shells (the GPU forms their
// values in d_op) instead of the host bs_axpy consolidation — skips the bulk of build_comp. Invalid for the
// CPU apply_bs path (the comp-op data is left zero on the host). Default false = full materialization.
CompH build_comp(const RenormBlock& Lb, int c1, const RenormBlock& Rb, int c2,
                   const Integrals& ints, int n_elec, int two_sz, bool sys_normal = true,
                   bool comp_shell = false);

// Build-once / apply-many block-sparse complementary-operator σ kernel (arXiv:2311.02854, Eqs. 9-13). Each Hamiltonian
// term µ (Eq. 5) is expanded into its centre-site dot-state transitions (c1,c2)→(c1',c2') with a
// scalar weight — the Abelian-SZ case where "O^μ_{C₁'C₁} and O^μ_{C₂'C₂} are just numbers, and Eqs.
// (9),(10) can be omitted" (paper §2.2). The block operators O^L/O^R stay at dimension M_L/M_R (no
// 4M_L×4M_R materialization); the L↔c1 and c2↔R Jordan-Wigner coupling is folded into the stored
// operators at BUILD time (dot-transfer form, see dotblocks.hpp), then factored back into the four
// separate factors (O^L block, O^C1/O^C2 4×4 dots, O^R block). apply_bs keeps Ψ/σ and the two-stage
// U/V intermediates block-sparse; with set_use_gpu the same plan runs on the device (GpuCompBs). The
// referenced CompH is moved in and owned by the plan (the Quad operator pointers stay valid).
struct CompBatched {
    int ML = 0, MR = 0, nterm = 0;  // left/right block dims, number of dot-resolved terms
    // h/terms/scaledOL are `mutable` so the const apply_bs can RELEASE the operator block data (h.sys/
    // h.env DotOps, the Quad/Term lists, scaledOL — the tens-of-GB per-bond fh transient) right after
    // the GPU plan is uploaded to the device: the GPU path never reads them again (it runs off d_op +
    // the lightweight h.sysSecs/envSecs/target that pack/unpack need). Frees fh before the long
    // Davidson loop + decimate + grow, so it doesn't sit resident through the RSS-peak phases.
    mutable CompH h;               // owns the operators the terms point into
    // One dot-state-resolved complementary-operator term: O^L · Ψ(c1,c2) · op(O^R) → σ(c1',c2'), weight w.
    struct Term {
        int c1, c2, c1p, c2p;       // input / output centre-site states
        double w;                   // q.coeff · O^C1[c1',c1] · O^C2[c2',c2]
        const BlockSparseOp* OL;    // M_L×M_L block-sparse (nullptr = identity on l)
        const BlockSparseOp* OR;    // M_R×M_R block-sparse (nullptr = identity on r)
        bool hc;                    // O^S,O^E transposed; coupling parity on the OUTPUT
        bool odd;                   // apply the N(sys) coupling parity
    };
    mutable std::vector<Term> terms;          // sorted by output block (c1'*4+c2') (see `h` above)
    mutable std::vector<BlockSparseOp> scaledOL;  // O^L column-scaled by (-1)^{N_L} for odd h.c. terms
                                              // (output coupling parity pre-folded into the operator)
    // Build the per-bond plan from the four-operator term list (Eq. 5): expand each µ-term into its
    // dot-state transitions, pre-fold the odd-h.c. output coupling parity into O^L, sort by output
    // block. The block-sparse matvec/plan run straight off `terms` + `scaledOL` + `h.sys/envSecs`.
    void build(CompH&& src);
    // Block-sparse matvec: σ = H·Ψ (Eqs. 9-13) with the wavefunction and intermediates kept
    // block-sparse (the complementary-operator form — no dense M_L×M_R). Ψ/σ are DotBlockVec over h.sysSecs/h.envSecs
    // (the L/R block sectors the operators index into).
    DotBlockVec apply_bs(const DotBlockVec& psi) const;

    // Device-resident Davidson (P5/RC4): the whole Krylov loop runs on the GPU via
    // gpu_davidson_ground (V/W device-resident; only the k×k Rayleigh matrix crosses PCIe).
    // psi = guess in / converged vector out. Returns NaN when the device path is unavailable
    // (CPU mode, DMRG_QOPS_HOST_DAVIDSON, VRAM too tight, any CUDA failure) — the caller then
    // falls back to the host davidson_ground_bs. Same convergence policy as the host loop
    // (residual-only stop, rtol 1e-7, maxdim 40 clamped to VRAM).
    double davidson_bs_gpu(const DotBlockVec& diag, DotBlockVec& psi, int max_it = 120) const;

    // Export the block-sparse matvec (apply_bs) as a GpuCompBsPlan — Ψ/σ/U/V packed
    // per (sector,sector) block (VRAM ~S× smaller than the flat plan). apply_bs_via_plan replays
    // it on the CPU (validates the plan == apply_bs; also the GPU executor's reference).
    GpuCompBsPlan make_gpu_comp_plan_bs() const;
    DotBlockVec apply_bs_via_plan(const GpuCompBsPlan& plan, const DotBlockVec& psi) const;
    // Pack a DotBlockVec into the plan's canonical packed layout / unpack a packed σ back. These are
    // the host side of GpuCompBs::apply (which takes packed arrays).
    std::vector<double> pack_psi(const GpuCompBsPlan& plan, const DotBlockVec& psi) const;
    DotBlockVec unpack_sig(const GpuCompBsPlan& plan, const std::vector<double>& packed) const;
    // Route apply_bs through the device-resident GpuCompBs (built lazily on first use). The executor
    // holds operator pointers into this object's h/scaledOL, so it must not outlive *this.
    void set_use_gpu(bool on);
    // Override the GPU U/V chunk budget (doubles per buffer) and the tps build-batch size from the
    // caller (Python) instead of the DMRG_COMP_* env vars. <=0 keeps the env/adaptive default.
    void set_chunk_budget(long doubles) { chunk_budget_ = doubles; }
    void set_plan_batch(int n) { plan_batch_ = n; }
    // G1 (no operator round-trip): a device-resident operator context holding the sys/env block's
    // just-grown operators (cre/des/A/B/S/H). When set, the GpuCompBs ctor REFERENCES these blocks
    // instead of re-uploading them (op_ctx->device(host_ptr) resolves the resident device address) —
    // complementary-operator keeps renormalized operators on the GPU across the bond boundary. nullptr → upload all.
    void set_op_ctx(const GpuBondCtx* c) { op_ctx_ = c; }

    // Lazy per-bond device build (plan + executor + fh release) — shared by apply_bs and
    // davidson_bs_gpu, whichever runs first.
    void ensure_gpu_bs() const;

    bool use_gpu_ = false;
    const GpuBondCtx* op_ctx_ = nullptr;  // borrowed; owned by the sweep, valid for this bond's Davidson
    long chunk_budget_ = 0;  // U/V chunk budget override; <=0 → env (DMRG_COMP_GPU_CHUNK) / adaptive
    int plan_batch_ = 0;     // tps build-batch override;   <=0 → env (DMRG_COMP_PLAN_BATCH) / 32768
    mutable std::unique_ptr<GpuCompBsPlan> bsplan_;  // cached block-sparse plan (pack/unpack need it)
    mutable std::unique_ptr<GpuCompBs> gpu_bs_;      // lazy block-sparse device executor (apply_bs)
    // Block-sparse diagonal of H_eff: the Davidson preconditioner directly as a DotBlockVec over the
    // canonical target structure — NO dense 4M_L×4M_R matrix is formed. Only N-conserving terms
    // contribute (a†/A/P/S are off-diagonal in N): cheap, parity-free.
    DotBlockVec diagonal_bs() const;
};

// Print + reset the CompBatched per-phase timers (DMRG_QOPS_PROF), split into the
// GPU-able GEMM phases and the CPU-bound gather/parity/scatter phases.
void compb_prof_print();

}  // namespace dmrg
