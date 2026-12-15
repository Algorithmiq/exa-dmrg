// Copyright 2026 Algorithmiq
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cmath>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <limits>
#include <string>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/core/state_block.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {

// Binary (machine-local) serialization of a block-sparse renormalized block, for the out-of-core
// scratch files. Only the block-sparse data is written: qn, e.orbs/e.dim, the operator stores
// A/B/P/Q/S, the site operators cre, H and the A/B stub marker. des is not written: the reader forms
// it as the adjoint of cre. The dense ExplicitBlock ops (e.cre/e.des) and the block identity are not
// written, and `secs` is recomputed from qn via setbasis() on read. The format is a same-host scratch
// cache (not portable across endianness); its header carries a magic number and the symmetry mode, so
// a stale/foreign file or one of another mode is rejected rather than misread. `sym` is the mode the
// block's labels are in: the writer records it, the reader checks it and forms des in it.
void write_renorm_block(std::ostream& os, const RenormBlock& rb, SymMode sym);
RenormBlock read_renorm_block(std::istream& is, SymMode sym);

// Lower-level block-sparse operator I/O (the building block; also used for BlockC slices).
// A compact-shell operator (vrows/vcols set) is written with its row and column extents.
void write_bsop(std::ostream& os, const BlockSparseOp& op);
BlockSparseOp read_bsop(std::istream& is);
// The same layout with every value rounded to float (the A/B spill under Config::ab_spill_fp32);
// the reader widens the values back to double.
void write_bsop_f32(std::ostream& os, const BlockSparseOp& op);
BlockSparseOp read_bsop_f32(std::istream& is);
// Streams one operator written by write_bsop or write_bsop_f32 without building it: for each block
// x, `take(x, rows, cols, is)` consumes exactly rows·cols values from `is` (doubles, or floats for
// write_bsop_f32), wherever it wants them. Returns the block count.
std::int64_t stream_bsop_values(std::istream& is,
                                const std::function<void(std::int64_t, int, int, std::istream&)>& take);

// The MPS/renormalization side of out-of-core: the truncation matrices (BlockC) and the
// warm-start wavefunctions (DotBlockVec) so the sweep holds only an O(1-bond) window of them
// in RAM (alongside the renormalized blocks).
void write_blockc(std::ostream& os, const BlockC& c);
BlockC read_blockc(std::istream& is);
// The same with the kept sectors' owners of an isometry kept by its owners (BlockC::keptOwner): this
// rank's part, the other ranks' blocks with their dimensions only.
void write_blockc_part(std::ostream& os, const BlockC& c);
BlockC read_blockc_part(std::istream& is);

// The lowest energy of a run so far. A save carries it, so that the run continued from the save
// reports the lowest over both parts. It belongs to one Hamiltonian (integral_fingerprint), one set
// of roots and weights and one bond dimension; a continuation that differs in any of them does not
// take it.
struct EnergyRecord {
    double energy = std::numeric_limits<double>::quiet_NaN(); // Σ_i w_i E_i, incl. ecore
    std::vector<double> energies;                             // the roots' energies at that bond
    std::vector<double> weights;                              // the roots' weights
    int max_bond = 0;
    std::uint64_t integrals = 0; // integral_fingerprint() of the run's integrals

    bool valid() const { return std::isfinite(energy) && !energies.empty() && energies.size() == weights.size(); }
    // Whether a run on integrals of this fingerprint, with these weights and this bond dimension,
    // continues the recorded one.
    bool continued_by(std::uint64_t ints, const std::vector<double>& w, int bond) const {
        return valid() && integrals == ints && weights == w && max_bond == bond;
    }
};

// A saved isometry chain: a directory with one file per site 1..K-2 (Ce_k.bin for the environment
// chain, Cs_k.bin for the system chain), optionally the two-site state at the chain's end
// (centre.bin), and a text manifest written last, so a directory without one is an interrupted
// save:
//     compop-isometries 3
//     sym u1|su2
//     norb K
//     target N 2Sz|2S
//     side env|sys
//     centre R                      (the roots in centre.bin; 0 = no centre)
//     energy E|none                 (EnergyRecord; values with 17 significant digits)
//     energies e_1 ... e_R
//     weights w_1 ... w_R
//     max_bond M
//     integrals h                   (16 hex digits)
//     order o_0 ... o_{K-1}         (site k holds orbital o_k; the identity when not reordered)
// Each site file carries a header (magic, version, symmetry, side, site) before the BlockC. The
// centre sits at bond 0 of an environment chain and at bond K-2 of a system chain, where the other
// side's block is a single site; its file carries a header (magic, version, symmetry, side, bond,
// roots, weights) before the roots.
struct ChainManifest {
    SymMode sym = SymMode::U1; // U1 or SU2
    int norb = 0;
    SZ target;
    bool sys = false;       // the system chain instead of the environment one
    std::vector<int> order; // empty = the orbital order
    int centre_roots = 0;   // the roots of the saved centre (0: none); set by write_isometry_dir
    EnergyRecord best;      // the run's lowest energy when it saved (invalid: none)
};
// Writes the directory as a whole (through dir.new, replacing dir). at(k) gives site k; centre
// (null or empty: none) is the state at the chain's end, written in the current symmetry mode.
void write_isometry_dir(const std::string& dir,
                        const ChainManifest& m,
                        const std::function<BlockC(int)>& at,
                        const StateBlock* centre = nullptr);
// The same in pieces, so that several writers share the sites: begin_isometry_dir makes the empty
// dir.new and returns it, write_isometry_site writes site k into it, finish_isometry_dir writes the
// centre and the manifest last and replaces dir with it.
std::string begin_isometry_dir(const std::string& dir);
void write_isometry_site(const std::string& tmp, const ChainManifest& m, int k, const BlockC& bc);
void finish_isometry_dir(const std::string& dir, const ChainManifest& m, const StateBlock* centre);
// The manifest of a save. Throws on a missing one, a foreign file and another format version.
ChainManifest read_chain_manifest(const std::string& dir);
// The centre of a save, read in the current symmetry mode; empty when it holds none. Throws on a
// missing, foreign or mismatching file.
StateBlock read_centre(const std::string& dir, const ChainManifest& m);
// Sites 1..K-2 of a save (norb entries, the others empty). Throws on a missing, foreign or
// mismatching site file.
std::vector<BlockC> read_isometry_dir(const std::string& dir, const ChainManifest& m);
// One site's isometry with its header (magic, version, symmetry, side, site). The reader throws on a
// foreign file, another version, another symmetry mode, the other side, another site and a truncated
// file.
void write_isometry_file(std::ostream& os, const BlockC& c, SymMode sym, int site);
BlockC read_isometry_file(std::istream& is, SymMode sym, bool sys, int site);

// A two-site wavefunction: a header (magic, version, symmetry mode, dot-pair count) and the
// mode's dot-pair slots. The reader refuses another mode or slot count.
void write_dotblockvec(std::ostream& os, const DotBlockVec& v, SymMode sym);
DotBlockVec read_dotblockvec(std::istream& is, SymMode sym);

} // namespace compop
