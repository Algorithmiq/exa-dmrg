// Reduced density matrices of the retained MPS — the exact element kernel and the sweep pass.
//
// Every 1-/2-RDM element is an expectation of 2 or 4 elementary operators ⟨Ψ| a^(†)_{o₁σ₁} …
// |Ψ⟩. At the bond assigned to the element (its SECOND-SMALLEST orbital, clamped to K−2 — so
// any orbital carrying more than 2 operators sits on a centre dot, where products are exact
// 4×4 matrix algebra), the operator string factorizes over (L | c1 | c2 | R) with
//   · at most ONE elementary operator on L  → the stored per-orbital cre/des of the L block,
//   · at most TWO on R, normal-ordered      → ONE stored A/B family operator (or a transpose)
//     of the R block — never a product of two renormalized operators, so no truncation error
//     beyond the state's own,
//   · anything on the dots                  → exact site-matrix products.
// Fermionic bookkeeping: the stored block operators carry their Jordan-Wigner strings INSIDE
// the block (renorm_block.hpp); the CROSS-factor strings are tracked explicitly — every elementary
// operator inserts a parity marker P on each factor left of its own, and normal-ordering the
// per-factor sequences (P moved left past odd locals) yields the exact sign and a residual
// P^k per factor, applied as a bra-sector parity at contraction time.
//
// Conventions of the returned arrays = pyscf's fci.direct_uhf.make_rdm12s (so
// pyscf.fci.spin_op.spin_square_general consumes them directly):
//   dm1a[p,q]       = ⟨a†_{qα} a_{pα}⟩                       (dm1b: β)
//   dm2ab[p,q,r,s]  = ⟨a†_{pα} a†_{rβ} a_{sβ} a_{qα}⟩        (dm2aa/dm2bb: same-spin)
// Gated element-wise against pyscf FCI (tests/test_compop_rdm.cpp).
#pragma once

#include <vector>

#include "compop/decimate/renorm_bs.hpp" // BlockC — the aux-transition recursion isometries
#include "compop/measure/observable.hpp"
#include "compop/store/renorm_block.hpp" // RenormBlock

namespace compop {

struct DotBlockVec;

// One elementary second-quantized operator: global orbital, spin (0 = α, 1 = β), dagger flag.
struct ElemOp {
    int orb;
    int spin;
    bool dag;
};

struct RdmResults {
    int K = 0;
    std::vector<double> dm1a, dm1b;          // K·K, pyscf layout (see header comment)
    std::vector<double> dm2aa, dm2ab, dm2bb; // K⁴, pyscf layout
    // Largest deviation of the grouped evaluation from the per-element reference over every
    // element and rank; -1 unless the cross-check (config rdm_verify) ran.
    double verify_max_dev = -1.0;
    bool valid() const { return K > 0; }
};

// Spin-traced RDMs in pyscf's make_rdm12 convention, written to `out` (K·K and K⁴ doubles):
//   dm1[p,q]       = dm1a[p,q] + dm1b[p,q]
//   dm2[p,q,r,s]   = dm2aa[p,q,r,s] + dm2bb[p,q,r,s] + dm2ab[p,q,r,s] + dm2ab[r,s,p,q]
// (the βα block is the αβ one with the two electrons swapped), summed in this order.
void rdm1_spin_traced(const RdmResults& r, double* out);
void rdm2_spin_traced(const RdmResults& r, double* out);

// Exact ⟨Ψ_b| ops[0]·ops[1]·… |Ψ_b⟩ at bond b (Ψ_b = the bond's two-site state; Lb/Rb the
// stored L/R blocks, vacuum blocks at the chain edges). The operator list must satisfy the
// factorization limits above (≤1 elementary op on L, ≤2 normal-ordered on R); dot operators
// are unrestricted. Returns 0 for structurally-forbidden patterns (missing sectors/blocks).
double rdm_eval(const std::vector<ElemOp>& ops,
                const DotBlockVec& psi,
                const RenormBlock& Lb,
                const RenormBlock& Rb,
                int b,
                int K);

// The shared contraction ⟨Ψ| (P^kL·O_L) ⊗ D1 ⊗ D2 ⊗ (P^kR·O_R) |Ψ⟩ over the block-sparse
// two-site state (O_L/O_R nullable = identity; P^k = bra-sector parity, the residual of the
// cross-factor Jordan-Wigner bookkeeping).
double bond_sandwich(const DotBlockVec& psi,
                     const std::vector<SecRange>& Ls,
                     const std::vector<SecRange>& Rs,
                     const BlockSparseOp* OL,
                     int kL,
                     const DenseMatrix& D1,
                     const DenseMatrix& D2,
                     const BlockSparseOp* OR2,
                     int kR);

// The bond an operator list is evaluated at: min(second-smallest orbital, K−2). Repeated
// orbitals land on the dots there; the L/R limits above hold for every 2- and 4-operator
// element (see rdm.cpp).
int rdm_bond(const std::vector<ElemOp>& ops, int K);

// The 1-/2-RDMs: enumerate() evaluates every element assigned to the bond (OpenMP over element
// groups), finish() mirrors the hermitian partners and returns the pyscf-convention arrays.
// MPI-collective: each element is evaluated on its R-pair's owner rank (elements over replicated
// data round-robin) and finish() allreduces the partial arrays, so every rank returns the full
// result.
class Rdm12 final : public Observable {
public:
    // device: evaluate the grouped sandwich on the GPU (the run's own GPU mode; the host
    // evaluator stays the reference and runs whenever this is false).
    explicit Rdm12(int K, bool device = false);
    Needs needs() const override {
        Needs n;
        n.env_pairs = true;
        return n;
    }
    void enumerate(const BondContext& bond) override;
    void finish() override;
    RdmResults& result() { return res_; }

private:
    int K_;
    // Internal accumulation in the NATURAL convention: g1[σ][p·K+q] = ⟨a†_{pσ} a_{qσ}⟩,
    // g2[c][((p·K+q)·K+r)·K+s] = ⟨a†_{pσ} a†_{qτ} a_{rτ} a_{sσ}⟩ with c ∈ {αα, αβ, ββ}.
    // Only elements with (p,q,r,s) ≤ its hermitian mirror (s,r,q,p) are evaluated; finish()
    // fills the rest (real wavefunction).
    std::vector<double> g1_[2], g2_[3];
    // Pass statistics (this rank): operators fetched out of the cre/des device region, and the
    // group and demand counts that set the grouped sandwich's cost.
    double fetch_n_ = 0.0, fetch_doubles_ = 0.0;
    double group_n_ = 0.0, demand_n_ = 0.0;
    double verify_max_ = 0.0; // cross-check: worst |grouped - reference| so far (this rank)
    bool device_ = false;
    RdmResults res_;
};

// ---- Spatial two-orbital RDMs / mutual information ------------------------------------------
// The 16×16 two-ORBITAL RDM needs up-to-4-operator single-orbital correlators on BOTH orbitals
// (⟨n_pα n_pβ · n_qα n_qβ⟩ is a 4-body element — beyond the 2-RDM). The pass therefore anchors
// orbital q on the c2 dot of bond q−1 (exact 4×4 transition matrices) and keeps, for every
// already-passed orbital p, its 16 renormalized TRANSITION operators E_xy(p) in the CURRENT
// L basis — grown bond by bond through the same Cs isometries the state transport uses
// (O_Y = Σ_ab m(a,b)·C_aᵀ·[P^|m|]·C_b, exactly the engine's own renormalization rule, so the
// aux operators are what stored families would have been). Fermionic cross-factor parities are
// tracked exactly as in rdm_eval. Must be driven in FORWARD bond order.
class PairEntropy final : public Observable {
public:
    explicit PairEntropy(int K);
    Needs needs() const override {
        Needs n;
        n.isometry = true;
        return n;
    }
    // Evaluate every pair (p, b+1) at bond b (p < b via the aux transitions, p = b on the c1
    // dot), then absorb orbital b into the aux set through the bond's isometry (the identity on
    // the dot at b = 0; none at the last bond).
    void enumerate(const BondContext& bond) override;
    void finish() override {}
    // Pair entropies S2[p·K+q] (symmetric, diagonal 0) — mutual information assembly is the
    // session's job (it owns the S1 values).
    std::vector<double>& result() { return s2_; }

private:
    int K_;
    std::vector<double> s2_;                         // pairwise two-orbital entropies
    std::vector<std::array<BlockSparseOp, 16>> aux_; // aux_[p][x*4+y] = E_xy(p) in the L basis
    std::vector<bool> have_;                         // aux_[p] valid
};

} // namespace compop
