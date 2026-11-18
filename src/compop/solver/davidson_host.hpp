// The host Davidson and the multi-rank DotBlockVec collectives of the host solve. Private to src/compop.
#pragma once

#include <functional>

#include "compop/core/blockvec.hpp"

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
// Iteration count of the most recent davidson_ground_bs solve.
int davidson_host_last_iters();

// Multi-rank: sum a rank-partial σ across the ranks in place (the terms are rank-distributed),
// and broadcast rank 0's vector so its converged Ψ is authoritative. No-ops at one rank.
void allreduce_dbv(DotBlockVec& v);
void bcast_dbv(DotBlockVec& v);

} // namespace compop
