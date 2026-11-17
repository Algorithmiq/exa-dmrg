#pragma once

#include "compop/core/matrix.hpp"
#include "compop/store/renorm_block.hpp"

// Dense per-µ effective-Hamiltonian matvec — the TEST ORACLE: clear, materialized, validated
// against FCI. The production engine uses the block-sparse matvec (CompBatched, comp.hpp);
// apply_heff_dense is the bit-exact reference the tests compare that kernel against. Compiled
// only into the test binaries (not the library).

namespace compop {

// Effective Hamiltonian: σ = H^L Ψ + Ψ H^Rᵀ + Σ a†_i^L·S_i^R + Σ S_i^L·a†_i^R + (2-index).
// The 2-index (A·P + B·Q) family can range over either block: sys_normal=true keeps the
// normal A,B on L and complementary P,Q on R (indexed by L, k_L² terms); sys_normal=false
// flips it (normal A,B on R, complementary P,Q on L, indexed by R, k_R² terms). Both give
// the same H; choosing the shorter block (dynamic NC/CN) makes the cost min(k_L,k_R)².
DenseMatrix apply_heff_dense(const RenormBlock& L,
                             const RenormBlock& R,
                             const DenseMatrix& Psi,
                             bool sys_normal = true);

} // namespace compop
