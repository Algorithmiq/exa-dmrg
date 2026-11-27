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
#include <map>
#include <vector>

#include "compop/algebra/dotblocks.hpp"
#include "compop/core/coupled.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {

// The SU(2) growth step X ⊗ p (system side) / p ⊗ X (environment side): the operators of the
// grown block as reduced matrix elements over the coupled sectors, built from X's stored reduced
// operators and the centre site's reduced matrices. The algebra is written once, as a recipe of
// (block operator, dot matrix, weight, ranks) contributions — the same SContrib the device forming
// consumes — and every contribution is placed into the grown operator with the recoupling scalar
// f1 of its (block sector pair, dot transition, coupled sector pair) as the GEMM weight of the
// projection stage that knows all of those labels.
//
// Conventions: coupled products in spatial order — block ⊗ dot on the system side, dot ⊗ block
// on the environment side; an operator pair whose operator order is the reverse of the spatial
// order picks up (-1)^k (A^k_ji = (-1)^k A^k_ij,
// B^k_ji = (-1)^k [~a_i ⊗ a†_j]^k); the Jordan-Wigner parity of the first factor multiplies odd
// operators of the second, as in the U(1) recipes; ~a = adj(a†) block by block (bs_adjoint).

// The projection Cᵀ O C of a factor list onto the kept coupled basis, with f1 per
// (source block, dot transition, kept sector pair) as the weight: R(S', S) += f1 · coeff · D(a,b) ·
// C_a(bsec' → S')ᵀ · B(bsec', bsec) · C_b(bsec → S). CPU, small blocks; the executable
// specification of the SU(2) renormalization.
BlockSparseOp trunc_dot_facs_su2(const SymmetryRules& rules,
                                 const std::vector<Fac>& facs,
                                 const BlockC& C,
                                 const std::vector<SecRange>& blockSecs);

// The lossless isometry of a dot-extended basis: every coupled entry kept, C = 1 over the entries,
// so the kept sectors are the coupled sectors (in label order, chunks in (block sector, dot) order).
BlockC blockc_identity_su2(const CoupledBasis& cb, const std::vector<SecRange>& blockSecs);

// The complementary P'^k_ij / Q'^k_ij of a block for external i, j, formed from its stored A^k / B^k
// (linear, scalars folded): P'^k_ij = c_A[k] · ½ Σ_kl (ik|jl) (ã_l ⊗ ã_k)^k with (ã_l ⊗ ã_k)^k =
// −adj(A^k_lk); Q'^0_ij = c_QC Σ_kl (ij|kl) n_kl + c_QX0 Σ_kl (il|kj) B⁰_kl with n_kl = −√2 B⁰_kl;
// Q'^1_ij = c_QX1 Σ_kl (il|kj) B¹_kl. Stored base-only (i <= j); the P^1 diagonal vanishes.
void form_PQ_su2(RenormBlock& Y, const Integrals& ints, const std::vector<int>& externals);

// Grow X by orbital p (sys: X ⊗ p, p > every orbital of X; env: p ⊗ X, p < every orbital of X)
// and project with C (blockc_identity_su2 for the lossless case) on the host: the reduction of the
// SU(2) recipe and trunc_dot_facs_su2, every operator on every rank. Fills the normal operators
// cre/des/A/B of the grown block; the complementary and Hamiltonian families follow. The oracle of
// the shared grow (grow_renorm_bs and its device and left forms), which the engine runs.
// pq_recursive: renormalize P'/Q' recursively from X's stored ones (mode A, comp_PQ_recipe_su2);
// otherwise form them from the grown block's A/B (mode B, form_PQ_su2).
// form_pq (only without pq_recursive): false leaves the P'/Q' stores empty — the consumers then
// form them from the block's A^k/B^k on demand (comp_PQ_recipe_su2 expands them).
// h_only: the grown block's basis and Hamiltonian only, every other store empty (the oracle of
// grow_h_only).
RenormBlock grow_su2(const RenormBlock& X,
                     int p,
                     const Integrals& ints,
                     const std::vector<int>& externals,
                     const BlockC& C,
                     bool sysSide,
                     bool pq_recursive = false,
                     bool form_pq = true,
                     bool h_only = false);

} // namespace compop
