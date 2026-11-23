// Multi-rank merge of block-sparse partials (the distributed P/Q forming and the S/H grow
// contributions produce per-rank partial operators whose block sets can differ per rank).
#pragma once

#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/core/blocksparse.hpp"

namespace compop {

// Sum rank-partial block-sparse operators across the ranks of `comm` (the active communicator unless
// it names another), in place. Every rank passes a list of the same length in the same order. When
// all ranks hold the same block structure, the values are packed and summed in one collective
// (through the device when NCCL is up). Otherwise every operator is first padded with zero blocks to
// the union of the ranks' block keys, with its blocks ordered by (bra, ket), and then summed the same
// way; if the structures still differ, the operators are merged rank by rank from their serialized
// form. Collective. No-op with a 1-rank communicator or an empty list.
void compop_allreduce_bsops(const std::vector<BlockSparseOp*>& ops, const Comm& comm = compop_mpi());

} // namespace compop
