// Engine internals shared by the sweep drivers (driver.cpp, sweep_su2.cpp). Private to src/compop.
#pragma once

#include <functional>
#include <vector>

#include "compop/core/blockvec.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/quantum_number.hpp"

namespace compop {

// Block-sparse Davidson eigensolver on the canonical DotBlockVec structure of `diag`; Psi is the
// warm-start guess (zero → seeded from the lowest diagonal entry) and receives the converged
// vector. Returns the lowest eigenvalue.
double davidson_ground_bs(const std::function<DotBlockVec(const DotBlockVec&)>& matvec,
                          const DotBlockVec& diag,
                          DotBlockVec& Psi,
                          int max_it = 120,
                          double rtol = 1e-7,
                          bool trace = false);

// Multi-rank: sum a rank-partial σ across the ranks in place (the terms are rank-distributed),
// and broadcast rank 0's vector so its converged Ψ is authoritative. No-ops at one rank.
void allreduce_dbv(DotBlockVec& v);
void bcast_dbv(DotBlockVec& v);

// The warm-up's kept basis: the M lowest (E − μN) eigenvectors of a block Hamiltonian, chosen
// round-robin over the particle numbers around n_target so the seed spans the whole N range.
// H is block-diagonal in `qn` (one label per row); the result's columns are sector-pure and
// sector-contiguous.
// two_s_cap (SU(2) mode, −1 = none): multiplets with 2S above it are not candidates — the spins the
// rest of the chain cannot balance to the target.
DenseMatrix lowest_h_eigvecs(const DenseMatrix& H, int M, const std::vector<SZ>& qn, int n_target, int two_s_cap = -1);

} // namespace compop
