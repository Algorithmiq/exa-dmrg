#pragma once

#include <array>
#include <map>
#include <memory>
#include <vector>

#include "compop/algebra/dotblocks.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/core/coupled.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {

struct BSBlock; // the identity / parity operators of a block the recipes reference (dotblocks_internal.hpp)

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
    // The rank that applies this term (round-robin over the term list; 0 at one rank): the
    // plan and apply_su2 cover only this rank's terms, so their σ is a partial the caller sums.
    int owner = 0;
};

// One weighted reduction of the device forming: out += w · op(src) over a stored source block of
// src_rows × src_cols (transpose ⇒ out[r, c] += w · src[c, r]); rows × cols are the formed block's.
struct SU2FormEntry {
    const double* src;
    double w;
    bool transpose;
    int rows, cols;
    int src_rows, src_cols;
};

// The stacked form of the device forming. Every shell block of one factor CLASS (the factors of
// one family, dot and rank pattern — e.g. the complementary P'^k of all external pairs) and one
// sector pair is a weighted sum over the same set of stored source blocks, so the class forms as
// one GEMM, out_g += Σ_s W[g, s] · op(src_s), instead of one block reduction per (g, s) pair.
// op(src) is the source block brought into the output's rows × cols layout (its transpose when
// `tr`); every weight already carries the sector parities and the adjoint's per-block scale.
struct SU2StackForm {
    int rows = 0, cols = 0;
    std::vector<const double*> out; // shell blocks, by their data pointer (as SU2Heff::forms)
    std::vector<const double*> src; // stored source blocks
    std::vector<char> tr;           // per source: op(src) = srcᵀ
    std::vector<double> W;          // out.size() × src.size(), row-major
};

struct SU2Heff {
    SZ target;
    CoupledBasis cbL, cbR;              // the dot-extended coupled bases of sys and env
    std::vector<SecRange> Lsecs, Rsecs; // L and R block sectors
    std::vector<SU2Term> terms;
    std::vector<DenseMatrix> dots; // owned dot matrices the terms point into
    // the operator storage the terms point into (the two dot-extended blocks' factor lists)
    std::vector<DotOp> ops;
    // Device forming (built with device_forming): a factor that is a weighted sum of stored
    // operators is a compact SHELL — its block structure and the block diagonals (for the
    // preconditioner), no values — and `forms` holds, per shell block (keyed by its data pointer),
    // the reductions that produce it from the stored operators; the device plan forms those blocks
    // in place of uploading them. A factor that IS one stored operator borrows it. Such a
    // Hamiltonian cannot be applied on the host (apply_su2 refuses it).
    std::map<const double*, std::vector<SU2FormEntry>> forms;
    // The same forming as stacked GEMMs (Config::su2_form_stack); `forms` stays empty then.
    std::vector<SU2StackForm> stacks;
    std::vector<std::shared_ptr<BSBlock>> keep; // the identity/parity operands the recipes point into
    bool shells = false;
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
    int rows = 0, cols = 0; // the STORED block's dimensions (a shell stores only its diagonal)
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

// Build the term list for the bond L | c1 | c2 | R in the target sector. device_forming: the
// complementary factors as shells with a forming recipe (see SU2Heff::forms) for the device plan.
SU2Heff build_heff_su2(const RenormBlock& L,
                       int c1,
                       const RenormBlock& R,
                       int c2,
                       const Integrals& ints,
                       SZ target,
                       bool device_forming = false);

// The canonical Ψ structure of the target sector (all allowed entry pairs, zero blocks).
DotBlockVec canonical_psi_su2(const SU2Heff& h);

// σ = H Ψ over the canonical structure — this rank's terms (a partial σ above one rank).
DotBlockVec apply_su2(const SU2Heff& h, const DotBlockVec& psi);

// The diagonal of H over the canonical structure (Davidson preconditioner).
DotBlockVec diagonal_su2(const SU2Heff& h);

} // namespace compop
