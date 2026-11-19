// Multi-rank merge of block-sparse partials (the distributed P/Q forming and the S/H grow
// contributions produce per-rank partial operators whose block sets differ per rank — a flat
// elementwise Allreduce cannot align them). Every rank passes the same-length list in the same
// deterministic order; each op is replaced by the rank-ordered union sum Σ_r partial_r
// (serialize → allgather → bs_axpy merge from zero, ranks 0..np−1) — bit-identical on every
// rank and run-to-run deterministic for a fixed rank count. No-op with a 1-rank communicator.
#pragma once

#include <vector>

#include "compop/core/blocksparse.hpp"

namespace compop {

void compop_allreduce_bsops(const std::vector<BlockSparseOp*>& ops);

} // namespace compop
