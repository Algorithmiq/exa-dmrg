#pragma once

#include <cstdint>
#include <functional>
#include <iosfwd>
#include <string>

#include "qops/blocksparse.hpp"
#include "qops/blockvec.hpp"
#include "qops/qops.hpp"
#include "qops/renorm_bs.hpp"

namespace dmrg {

// Binary (machine-local) serialization of a block-sparse renormalized block, for out-of-core
// qops: stream blocks to disk so peak RAM is O(1-2 bonds) instead of O(K bonds). Only the
// block-sparse data is written — qn, e.orbs/e.dim, the site operators cre/des/H and the operator
// stores A/B/P/Q/S. The dense ExplicitBlock ops (e.cre/e.des) are empty for renormalized blocks
// (bs_block reads the block-sparse cre/des), and `secs` is recomputed from qn via setbasis() on
// read. The format is a same-host scratch cache (NOT portable across endianness); it carries a
// magic header so a stale/foreign file is rejected rather than misread.
void write_renorm_block(std::ostream& os, const RenormBlock& rb);
RenormBlock read_renorm_block(std::istream& is);

// Lower-level block-sparse operator I/O (the building block; also used for BlockC slices).
// Compact-shell operators (vrows/vcols set) are NOT serializable and are rejected with a throw —
// shells exist only in per-bond transients, never in paged blocks.
void write_bsop(std::ostream& os, const BlockSparseOp& op);
BlockSparseOp read_bsop(std::istream& is);
// Streams one operator written by write_bsop without building it: for each block x,
// `take(x, rows, cols, is)` consumes exactly rows·cols doubles from `is`, wherever it wants them.
// Returns the block count.
std::int64_t stream_bsop_values(std::istream& is,
                                const std::function<void(std::int64_t, int, int, std::istream&)>& take);

// The MPS/renormalization side of out-of-core: the truncation matrices (BlockC) and the
// warm-start wavefunctions (DotBlockVec) so the sweep holds only an O(1-bond) window of them
// in RAM (alongside the renormalized blocks).
void write_blockc(std::ostream& os, const BlockC& c);
BlockC read_blockc(std::istream& is);
// One saved isometry: a header (magic, format version, symmetry mode) and the BlockC. The reader also
// takes the earlier headerless files, which are U(1) saves.
void write_isometry_file(std::ostream& os, const BlockC& c);
BlockC read_isometry_file(std::istream& is);
// The isometries of sites 1..K-2 of one side as one isometry file per site under `dir`
// (Ce_k.bin for the environment, Cs_k.bin for the system side), with a chain.txt
// (K, N, 2Sz or 2S, side, symmetry) written last; the directory is replaced as a whole. at(k)
// gives site k.
void write_isometry_dir(const std::string& dir,
                        int K,
                        int n_elec,
                        int two_sz,
                        bool sys,
                        const std::function<BlockC(int)>& at);
void write_dotblockvec(std::ostream& os, const DotBlockVec& v);
DotBlockVec read_dotblockvec(std::istream& is);

} // namespace dmrg
