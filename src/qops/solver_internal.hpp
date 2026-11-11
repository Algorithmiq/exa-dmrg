// Engine internals shared by the sweep drivers (dmrg_qops.cpp, sweep_su2.cpp). Private to src/qops.
#pragma once

#include <functional>
#include <vector>

#include "common/matrix.hpp"
#include "common/quantum_number.hpp"
#include "qops/blockvec.hpp"

namespace dmrg {

// Block-sparse Davidson eigensolver on the canonical DotBlockVec structure of `diag`; Psi is the
// warm-start guess (zero → seeded from the lowest diagonal entry) and receives the converged
// vector. Returns the lowest eigenvalue.
double davidson_ground_bs(const std::function<DotBlockVec(const DotBlockVec&)>& matvec,
                          const DotBlockVec& diag,
                          DotBlockVec& Psi,
                          int max_it = 120,
                          double rtol = 1e-7,
                          bool trace = false);

// The warm-up's kept basis: the M lowest (E − μN) eigenvectors of a block Hamiltonian, chosen
// round-robin over the particle numbers around n_target so the seed spans the whole N range.
// H is block-diagonal in `qn` (one label per row); the result's columns are sector-pure and
// sector-contiguous.
DenseMatrix lowest_h_eigvecs(const DenseMatrix& H, int M, const std::vector<SZ>& qn, int n_target);

} // namespace dmrg
