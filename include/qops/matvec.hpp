#pragma once

#include "common/matrix.hpp"
#include "qops/qops.hpp"

// Dense per-µ effective-Hamiltonian matvec for the qops engine. This is the REFERENCE
// (oracle) kernel: clear, materialized, validated against FCI. The production engine uses
// the block-sparse complementary-operator matvec (CompBatched, see comp.hpp); apply_heff_dense is kept as
// the bit-exact gate the tests compare that kernel against.

namespace dmrg {

// Effective Hamiltonian: σ = H^L Ψ + Ψ H^Rᵀ + Σ a†_i^L·S_i^R + Σ S_i^L·a†_i^R + (2-index).
// The 2-index (A·P + B·Q) family can range over either block: sys_normal=true keeps the
// normal A,B on L and complementary P,Q on R (indexed by L, k_L² terms); sys_normal=false
// flips it (normal A,B on R, complementary P,Q on L, indexed by R, k_R² terms). Both give
// the same H; choosing the shorter block (dynamic NC/CN) makes the cost min(k_L,k_R)².
DenseMatrix apply_heff_dense(const RenormBlock& L, const RenormBlock& R,
                             const DenseMatrix& Psi, bool sys_normal = true);

}  // namespace dmrg
