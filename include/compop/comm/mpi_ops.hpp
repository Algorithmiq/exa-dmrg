// Multi-rank merge of block-sparse partials (the distributed P/Q forming and the S/H grow
// contributions produce per-rank partial operators whose block sets can differ per rank).
#pragma once

#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/core/blocksparse.hpp"

namespace compop {

// On the active communicator unless `comm` names another.
void compop_allreduce_bsops(const std::vector<BlockSparseOp*>& ops, const Comm& comm = compop_mpi());

} // namespace compop
