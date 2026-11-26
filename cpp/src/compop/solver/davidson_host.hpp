// The multi-rank DotBlockVec collective of the bond solve. Private to cpp/src/compop.
#pragma once

#include "compop/core/blockvec.hpp"
#include "compop/dist/distribution.hpp"

namespace compop {

// Multi-rank: sum a rank-partial σ across the ranks in place (the terms are rank-distributed).
// No-op at one rank.
void allreduce_dbv(DotBlockVec& v, const Distribution& dist);

} // namespace compop
