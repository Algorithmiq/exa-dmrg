#pragma once

#include <array>
#include <vector>

#include "qops/blockvec.hpp"
#include "qops/coupled.hpp"
#include "qops/dotblocks.hpp"
#include "qops/qops.hpp"

namespace dmrg {

// The two-site effective Hamiltonian in SU(2) mode, as a term list over the dot-extended sys
// (L ⊗ c1) and env (c2 ⊗ R) blocks and its application to a wavefunction — the CPU reference of
// the spin-adapted matvec, written for correctness: one GEMM chain per (µ-term, Ψ block, operator
// block pair), every chain weighted by its own recoupling scalars.
//
// Wavefunction layout. Ψ lives on pairs of COUPLED ENTRIES (coupled.hpp): a sys entry
// (L sector, c1, S_sys) and an env entry (c2, R sector, S_env) whose total spins fuse to the
// target. DotBlockVec::blk[dot_pair(c1, c2)] holds one block per such pair, addressed by the
// entries' start offsets in the dot-extended coupled bases (r0 = sys entry start, c0 = env entry
// start) — unique per entry, so the U(1) block bookkeeping (match_structure, dot/axpy by index)
// carries over unchanged.
//
// A µ-term is a sys factor [T_L ⊗ D_1]^{k} times an env factor [D_2 ⊗ T_R]^{k} coupled to a
// scalar (every Hamiltonian scalar is folded into the complementary operators, so the term's own
// coefficient is the factor coefficients' product and a sign). Applied to a Ψ block (e1, e2) it
// produces the block (e1', e2') with the weight
//   coeff · D_1(c1', c1) · D_2(c2', c2) · f1_sys · f1_env · f2 · JW sign,
// f1_sys/f1_env the block ⊗ dot recouplings of the two factors (block_dot_factor) and f2 the
// sys·env scalar product (term_factor) — all of them functions of the entry labels, which is why
// the chain is not split into a summed intermediate here (see the note on the two-stage plan
// in coupled.hpp).

struct SU2Term {
    const BlockSparseOp* OL = nullptr; // nullptr = identity on the L block
    const DenseMatrix* D1 = nullptr;   // 3×3 reduced dot matrix on c1 (nullptr = identity)
    const DenseMatrix* D2 = nullptr;   // on c2
    const BlockSparseOp* OR = nullptr; // nullptr = identity on the R block
    double coeff = 1.0;
    // ranks: the L operator, the c1 dot, their coupled sys rank; the c2 dot, the R operator, the env rank
    int kL = 0, kC1 = 0, kSys = 0, kC2 = 0, kR = 0, kEnv = 0;
    bool trL = false, trR = false; // the factor is the adjoint tensor of the stored operator
    // hc: the literal-transpose partner of a rank-0 CROSS term — operator blocks and dots are
    // transposed, every recoupling scalar and the JW sign are those of the untransposed chain.
    bool hc = false;
    // A factor that is itself a literal-transpose partner inside its side (an H fac with
    // hc_pair): its data is already transposed, only its f1 takes the swapped labels.
    bool swapL = false, swapR = false;
    // Jordan-Wigner: an odd env-side operator (env dot + R operator) passes the sys block ⊗ c1;
    // the sign is (-1)^{N_sys} of the chain's ket (the Ψ block for a base term, the output for
    // its transpose). The parities inside a side are already in the factor blocks.
    bool env_odd = false;
};

struct SU2Heff {
    SZ target;
    CoupledBasis cbL, cbR;              // the dot-extended coupled bases of sys and env
    std::vector<SecRange> Lsecs, Rsecs; // L and R block sectors
    std::vector<SU2Term> terms;
    std::vector<DenseMatrix> dots; // owned dot matrices the terms point into
    // the operator storage the terms point into (the two dot-extended blocks' factor lists)
    std::vector<DotOp> ops;
};

// Does the pair (sys entry, env entry) belong to the target sector?
bool in_target_su2(const CoupledEntry& a, const CoupledEntry& b, const SZ& target);

// One block of a term's EFFECTIVE side operator — the stored operator with the term's adjoint
// and literal-transpose flags applied — without materializing it: the block is
// scale · (tr ? mᵀ : m) for the stored block m, and maps the block sector `ket` to `bra`. An
// identity side yields the identity block of every sector (m == nullptr, scale 1).
struct EffBlock {
    int bra = 0, ket = 0;
    const DenseMatrix* m = nullptr;
    bool tr = false;
    double scale = 1.0;
};
std::vector<EffBlock> effective_blocks_su2(const SU2Term& t, bool sysSide, const std::vector<SecRange>& secs);

// The weight of one GEMM chain of a term: the Ψ block (e1, e2) reaches the output block (o1, o2)
// through the effective operator blocks L: lk → lb and R: rk → rb (block sectors), with the weight
//   coeff · D_1(o1.dot, e1.dot) · D_2(o2.dot, e2.dot) · f1_sys · f1_env · f2 · JW,
// the recoupling scalars taken for the UNTRANSPOSED chain (see the file comment). Zero when the
// chain does not contribute.
double chain_weight_su2(const SU2Heff& h,
                        const SU2Term& t,
                        const CoupledEntry& e1,
                        const CoupledEntry& e2,
                        const CoupledEntry& o1,
                        const CoupledEntry& o2,
                        int lb,
                        int lk,
                        int rb,
                        int rk);

// Build the term list for the bond L | c1 | c2 | R in the target sector.
SU2Heff build_heff_su2(const RenormBlock& L, int c1, const RenormBlock& R, int c2, const Integrals& ints, SZ target);

// The canonical Ψ structure of the target sector (all allowed entry pairs, zero blocks).
DotBlockVec canonical_psi_su2(const SU2Heff& h);

// σ = H Ψ over the canonical structure.
DotBlockVec apply_su2(const SU2Heff& h, const DotBlockVec& psi);

// The diagonal of H over the canonical structure (Davidson preconditioner).
DotBlockVec diagonal_su2(const SU2Heff& h);

} // namespace dmrg
