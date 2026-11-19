#pragma once

#include <array>
#include <map>
#include <memory>
#include <vector>

#include "compop/algebra/dotblocks.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/core/coupled.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/heff/term_list.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {

struct BSBlock; // the identity / parity operators of a block the recipes reference (dotblocks_internal.hpp)

// The two-site effective Hamiltonian in SU(2) mode, as a term list over the dot-extended sys
// (L ⊗ c1) and env (c2 ⊗ R) blocks and its application to a wavefunction — the CPU reference of
// the spin-adapted matvec, written for correctness: one GEMM chain per (µ-term, Ψ block, operator
// block pair), every chain weighted by its own recoupling scalars.
//
// Wavefunction layout. Ψ lives on pairs of coupled entries (coupled.hpp): a sys entry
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

// The terms are HTerms (heff/term_list.hpp) with the 3 × 3 reduced dot matrices and the SU(2)
// payload: the ranks of the two factors, the adjoint and swap flags. hc is the literal-transpose
// partner of a rank-0 cross term — operator blocks and dots are transposed, every recoupling scalar
// and the JW sign are those of the untransposed chain. sys_jw: an odd env-side operator (env dot +
// R operator) passes the sys block ⊗ c1; the sign is (-1)^{N_sys} of the chain's ket (the Ψ block
// for a base term, the output for its transpose); the parities inside a side are already in the
// factor blocks. owner: the rank that applies the term (0 at one rank), so the plan's and
// apply_su2's σ is a partial the caller sums.

struct SU2Heff {
    SZ target;
    CoupledBasis cbL, cbR;              // the dot-extended coupled bases of sys and env
    std::vector<SecRange> Lsecs, Rsecs; // L and R block sectors
    TermList terms;
    std::vector<DenseMatrix> dots; // owned dot matrices the terms point into
    // the operator storage the terms point into (the two dot-extended blocks' factor lists)
    std::vector<DotOp> ops;
    // The forming of every formed factor block, keyed by its data pointer: the weighted stored
    // source blocks it is the sum of (FormEntry). Built with device_forming, a formed factor is a
    // compact shell — its block structure and the block diagonals (for the preconditioner), no
    // values — and the device plan forms its blocks from these entries in place of uploading them;
    // such a Hamiltonian cannot be applied on the host (apply_su2 refuses it). A factor that is one
    // stored operator borrows it.
    std::map<const double*, std::vector<FormEntry>> forms;
    std::vector<std::shared_ptr<BSBlock>> keep; // the identity/parity operands the recipes point into
    bool shells = false;
};

// The complementary operators formed ahead of the build: the S' of both halves
// (comp_S_facs_su2_gpu_reduced: the keys {i, 0} this rank owns with their factors, every other key
// empty) and the block-level P'^k/Q'^k of the complementary half's block (form_comp_P/Q_gpu), which
// must outlive the Hamiltonian.
struct SU2Formed {
    bool s = false; // s_sys / s_env hold the S'
    std::map<std::array<int, 2>, DotOp> s_sys, s_env;
    const OpStore<std::array<int, 4>>* P = nullptr;
    const OpStore<std::array<int, 4>>* Q = nullptr;
};

// Does the pair (sys entry, env entry) belong to the target sector?
bool in_target_su2(const CoupledEntry& a, const CoupledEntry& b, const SZ& target);

// One block of a term's effective side operator — the stored operator with the term's adjoint
// and literal-transpose flags applied — without materializing it: the block is
// scale · (tr ? mᵀ : m) for the stored block m, and maps the block sector `ket` to `bra`. An
// identity side yields the identity block of every sector (m == nullptr, scale 1).
struct EffBlock {
    int bra = 0, ket = 0;
    const DenseMatrix* m = nullptr;
    bool tr = false;
    double scale = 1.0;
    int rows = 0, cols = 0; // the stored block's dimensions (a shell stores only its diagonal)
    bool stub = false;      // the host block holds only the diagonal
    OperandId id{};         // the stored block
};
// rules: the adjoint scale (c_adj).
std::vector<EffBlock> effective_blocks_su2(const SymmetryRules& rules,
                                           const HTerm& t,
                                           bool sysSide,
                                           const std::vector<SecRange>& secs);

// The weight of one GEMM chain of a term: the Ψ block (e1, e2) reaches the output block (o1, o2)
// through the effective operator blocks L: lk → lb and R: rk → rb (block sectors), with the weight
//   coeff · D_1(o1.dot, e1.dot) · D_2(o2.dot, e2.dot) · f1_sys · f1_env · f2 · JW,
// the recoupling scalars taken for the untransposed chain (see the file comment) from the rules.
// Zero when the chain does not contribute.
double chain_weight_su2(const SymmetryRules& rules,
                        const SU2Heff& h,
                        const HTerm& t,
                        const CoupledEntry& e1,
                        const CoupledEntry& e2,
                        const CoupledEntry& o1,
                        const CoupledEntry& o2,
                        int lb,
                        int lk,
                        int rb,
                        int rk);

// Build the term list for the bond L | c1 | c2 | R in the target sector. sys_normal: the normal
// pairs A^k/B^k on sys and the complementary P'^k/Q'^k on env, the two-index terms over the sys
// orbitals; otherwise the mirror over the env orbitals (the engine takes the shorter half,
// sys_normal_at). The complementary half reads the block-level P'^k/Q'^k of its block formed ahead
// (SU2Formed) or stored on the block, else it expands them from A^k/B^k; only the dot extensions are
// formed per entry. device_forming: the formed factors as shells with their forming entries
// (SU2Heff::forms) for the device plan. formed: the S' of both halves formed ahead (taken over) and
// the P'/Q' (SU2Formed), else the S' recipes are reduced here. The term owners: a pair term its key's pair
// owner, an S coupling its S-key owner, a one-side H term the owner of the stored operator it reads
// (round robin over the replicated ones), so every rank's terms read only the sources it owns.
// The terms other than the S couplings are the same on every rank (checked); with formed S' a rank
// holds the S couplings of its own keys only.
SU2Heff build_heff_su2(const RenormBlock& L,
                       int c1,
                       const RenormBlock& R,
                       int c2,
                       const Integrals& ints,
                       SZ target,
                       bool sys_normal = true,
                       bool device_forming = false,
                       const Distribution& dist = dist_1d(),
                       SU2Formed* formed = nullptr);

// The canonical Ψ structure of the target sector (all allowed entry pairs, zero blocks).
DotBlockVec canonical_psi_su2(const SU2Heff& h);

// σ = H Ψ over the canonical structure — this rank's terms (a partial σ above one rank).
DotBlockVec apply_su2(const SU2Heff& h, const DotBlockVec& psi, const Distribution& dist = dist_1d());

// The diagonal of H over the canonical structure, every term of the bond (the Davidson
// preconditioner of one rank): the diagonal of the run's SU2ChainExpander (matvec/expander.hpp).
DotBlockVec diagonal_su2(const SU2Heff& h);

} // namespace compop
