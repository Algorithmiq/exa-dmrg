#pragma once

#include <cstdint>
#include <functional>
#include <iosfwd>
#include <string>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {

// Binary (machine-local) serialization of a block-sparse renormalized block, for out-of-core
// compop: stream blocks to disk so peak RAM is O(1-2 bonds) instead of O(K bonds). Only the
// block-sparse data is written — qn, e.orbs/e.dim, the site operators cre/des/H and the operator
// stores A/B/P/Q/S. The dense ExplicitBlock ops (e.cre/e.des) are empty for renormalized blocks
// (bs_block reads the block-sparse cre/des), and `secs` is recomputed from qn via setbasis() on
// read. The format is a same-host scratch cache (not portable across endianness); it carries a
// magic header so a stale/foreign file is rejected rather than misread.
void write_renorm_block(std::ostream& os, const RenormBlock& rb);
RenormBlock read_renorm_block(std::istream& is);

// Lower-level block-sparse operator I/O (the building block; also used for BlockC slices).
// A compact-shell operator (vrows/vcols set) is written with its row and column extents.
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

// A saved isometry chain: a directory with one file per site 1..K-2 (Ce_k.bin for the environment
// chain, Cs_k.bin for the system chain) and a text manifest written last, so a directory without
// one is an interrupted save:
//     compop-isometries 2
//     sym u1|su2
//     norb K
//     target N 2Sz|2S
//     side env|sys
//     order o_0 ... o_{K-1}         (site k holds orbital o_k; the identity when not reordered)
// Each site file carries a header (magic, version, symmetry, side, site) before the BlockC.
struct ChainManifest {
    SymMode sym = SymMode::U1; // U1 or SU2
    int norb = 0;
    SZ target;
    bool sys = false;       // the system chain instead of the environment one
    std::vector<int> order; // empty = the orbital order
};
// Writes the directory as a whole (through dir.new, replacing dir). at(k) gives site k.
void write_isometry_dir(const std::string& dir, const ChainManifest& m, const std::function<BlockC(int)>& at);
// The manifest of a save. Throws on a missing one, a foreign file and another format version.
ChainManifest read_chain_manifest(const std::string& dir);
// Sites 1..K-2 of a save (norb entries, the others empty). Throws on a missing, foreign or
// mismatching site file.
std::vector<BlockC> read_isometry_dir(const std::string& dir, const ChainManifest& m);
void write_isometry_file(std::ostream& os, const BlockC& c, SymMode sym, int site);
BlockC read_isometry_file(std::istream& is, SymMode sym, bool sys, int site);

// A two-site wavefunction: a header (magic, version, symmetry mode, dot-pair count) and the
// mode's dot-pair slots. The reader refuses another mode or slot count.
void write_dotblockvec(std::ostream& os, const DotBlockVec& v);
DotBlockVec read_dotblockvec(std::istream& is);

} // namespace compop
