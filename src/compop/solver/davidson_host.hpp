// The multi-rank DotBlockVec collectives of the bond solve. Private to src/compop.
#pragma once

#include "compop/core/blockvec.hpp"
#include "compop/dist/distribution.hpp"

namespace compop {

// Multi-rank: sum a rank-partial σ across the ranks in place (the terms are rank-distributed),
// and make the authority's vector everyone's (its converged Ψ). No-ops at one rank.
void allreduce_dbv(DotBlockVec& v, const Distribution& dist);
void bcast_dbv(DotBlockVec& v, const Distribution& dist);

} // namespace compop
