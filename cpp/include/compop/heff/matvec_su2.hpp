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
#include <functional>
#include <map>
#include <memory>
#include <vector>

#include "compop/algebra/dotblocks.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/core/coupled.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/heff/comp.hpp"
#include "compop/heff/term_list.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {

// The two-site effective Hamiltonian in SU(2) mode is a CompH (heff/comp.hpp): a term list over the
// dot-extended sys (L ⊗ c1) and env (c2 ⊗ R) blocks with the coupled bases of both (cbL, cbR).
//
// Wavefunction layout. Ψ lives on pairs of coupled entries (coupled.hpp): a sys entry
// (L sector, c1, S_sys) and an env entry (c2, R sector, S_env) whose total spins fuse to the
// target. DotBlockVec::blk[dot_pair(c1, c2)] holds one block per such pair, addressed by the
// entries' start offsets in the dot-extended coupled bases (r0 = sys entry start, c0 = env entry
// start), unique per entry, so the U(1) block bookkeeping (match_structure, dot/axpy by index)
// carries over unchanged.
//
// A µ-term is a sys factor [T_L ⊗ D_1]^{k} times an env factor [D_2 ⊗ T_R]^{k} coupled to a
// scalar (every Hamiltonian scalar is folded into the complementary operators, so the term's own
// coefficient is the factor coefficients' product and a sign). Applied to a Ψ block (e1, e2) it
// produces the block (e1', e2') with the weight
//   coeff · D_1(c1', c1) · D_2(c2', c2) · f1_sys · f1_env · f2 · JW sign,
// f1_sys/f1_env the block ⊗ dot recouplings of the two factors (SymmetryRules::block_dot) and f2 the
// sys·env scalar product (SymmetryRules::term), all of them functions of the entry labels, so the chain
// is not split into a summed intermediate.
//
// The terms are HTerms (heff/term_list.hpp) with the 3 × 3 reduced dot matrices and the SU(2)
// payload: the ranks of the two factors, the adjoint and swap flags. hc is the literal-transpose
// partner of a rank-0 cross term: operator blocks and dots are transposed, every recoupling scalar
// and the JW sign are those of the untransposed chain. sys_jw: an odd env-side operator (env dot +
// R operator) passes the sys block ⊗ c1; the sign is (-1)^{N_sys} of the chain's ket (the Ψ block
// for a base term, the output for its transpose); the parities inside a side are already in the
// factor blocks. owner: the rank that applies the term (0 at one rank), so the plan's and
// apply_su2's σ is a partial the caller sums. The factor lists sit in the CompH's sys/env family
// maps (cre and S' keyed {i, 0}, the pairs {i, j, 2k, 0}); a device-formed factor is a compact
// shell with its forming entries in comp_forms.

class GpuBondCtx;

// The complementary operators formed ahead of the build: the S' of both halves
// (comp_S_facs_su2_gpu_reduced: the keys {i, 0} this rank owns with their factors, every other key
// empty) and the block-level P'^k/Q'^k of the complementary half's block (form_comp_P/Q_gpu), which
// must outlive the Hamiltonian.
struct SU2Formed {
    // s_sys / s_env hold the S'
    bool s = false;
    std::map<std::array<int, 2>, DotOp> s_sys, s_env;
    const OpStore<std::array<int, 4>>* P = nullptr;
    const OpStore<std::array<int, 4>>* Q = nullptr;
    // the context of the stacked A/B classes: the pair sums of H are formed from them in place
    const GpuBondCtx* ab_ctx = nullptr;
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
// The effective blocks of the term's operator on one side (sysSide: L, else R) over the block sectors
// secs, in the order of the stored blocks; an identity side gives one identity block per sector.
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
                        const CompH& h,
                        const HTerm& t,
                        const CoupledEntry& e1,
                        const CoupledEntry& e2,
                        const CoupledEntry& o1,
                        const CoupledEntry& o2,
                        int lb,
                        int lk,
                        int rb,
                        int rk);

// The parts of chain_weight_su2: the dot elements the chain reads, D_1(d1a, d1b) and D_2(d2a, d2b) (−1: no dot),
// and s = f1_sys · f1_env · f2 · JW; zero (s = 0) when the chain does not contribute for any coefficient and dot
// values of the same pattern.
struct ChainParts {
    double s = 0.0;
    int d1a = -1, d1b = -1, d2a = -1, d2b = -1;
};
ChainParts chain_parts_su2(const SymmetryRules& rules,
                           const CompH& h,
                           const HTerm& t,
                           const CoupledEntry& e1,
                           const CoupledEntry& e2,
                           const CoupledEntry& o1,
                           const CoupledEntry& o2,
                           int lb,
                           int lk,
                           int rb,
                           int rk);

// The cross term of a sys factor s and an env factor e coupled to a scalar: coefficient sign times
// both factor coefficients, the ranks and swap flags of the factors; env_odd: the sys|env coupling
// parity (HTerm::sys_jw). Its transpose partner is the same term with hc set.
HTerm su2_cross_term(const Fac& s, const Fac& e, double sign, bool env_odd, int owner);

// The S split of a bond (build_comp_su2): called once the other terms are emitted, with them (the
// one-side terms in h.terms, the pair terms in post), it gives the S' of both halves only the rows
// of this rank's parts (in h.sys.S and h.env.S, keys {i, 0}; a key without parts here has no
// factors).
using SU2SplitS = std::function<void(CompH& h, const TermList& post)>;

// The term list of the bond L | c1 | c2 | R in the target sector (build_comp's SU(2) builder).
// sys_normal: the normal pairs A^k/B^k on sys and the complementary P'^k/Q'^k on env, the two-index
// terms over the sys orbitals; otherwise the mirror over the env orbitals (the engine takes the
// shorter half, sys_normal_at). The complementary half reads the block-level P'^k/Q'^k of its block
// formed ahead (SU2Formed) or stored on the block, else it expands them from A^k/B^k; only the dot
// extensions are formed per entry. device_forming: the formed factors as shells with their forming
// entries (CompH::comp_forms) for the device plan; otherwise they are materialized and comp_forms
// stays empty. formed: the S' of both halves formed ahead (taken over) and the P'/Q' (SU2Formed),
// else the S' recipes are reduced here. The term owners: a pair term its key's pair owner, an S
// coupling its S-key owner, a one-side H term the owner of the stored operator it reads (round robin
// over the replicated ones), so every rank's terms read only the sources it owns. The terms other
// than the S couplings are the same on every rank; with formed S' a rank holds the S couplings of
// its own keys only. split: the S split (formed->s then names the S' formed by it, not ahead); every
// rank applies the S couplings of the rows it holds. Collective above one rank: the ranks check
// that they built the same terms, and the split runs collectives. one_leg: the pair coupling's
// one-leg parts as pair sums on the normal half (-1 where that applies fewer products, 0 never, 1
// always).
CompH build_comp_su2(const Distribution& dist,
                     const RenormBlock& L,
                     int c1,
                     const RenormBlock& R,
                     int c2,
                     const Integrals& ints,
                     SZ target,
                     bool sys_normal = true,
                     bool device_forming = false,
                     SU2Formed* formed = nullptr,
                     const SU2SplitS& split = {},
                     int one_leg = -1);

// The canonical Ψ structure of the target sector (all allowed entry pairs, zero blocks).
DotBlockVec canonical_psi_su2(const CompH& h);

// σ = H Ψ over the canonical structure, this rank's terms (a partial σ above one rank): the reference
// of the compiled plan, which needs host values (no device-formed shells).
DotBlockVec apply_su2(const CompH& h, const DotBlockVec& psi, const Distribution& dist);

// The diagonal of H over the canonical structure, every term of the bond (the Davidson
// preconditioner of one rank): the diagonal of the run's SU2ChainExpander (matvec/expander.hpp).
DotBlockVec diagonal_su2(const CompH& h);

} // namespace compop
