#pragma once

#include <string>

#include "qops/blockvec.hpp"
#include "qops/qops.hpp"
#include "qops/renorm_bs.hpp"

namespace dmrg {

// Disk-backed store for renormalized blocks (out-of-core qops): pages RenormBlocks to a scratch
// directory so the sweep holds only O(1-2) blocks in RAM instead of all K. One file per
// (side, bond index); side is 'L' (system, {0..b}) or 'R' (environment, {b..K-1}). The scratch
// subdirectory is pid-suffixed — unique per NODE only: two processes on different nodes sharing
// a scratch root can collide (and remove_all each other's files on teardown); give each process
// its own DMRG_QOPS_SCRATCH in that case. The directory is removed on destruction. Block
// (de)serialization is write_renorm_block / read_renorm_block.
class BlockPager {
  public:
    // Creates "<scratch_root>/qops_ooc_<pid>/". Throws if the directory cannot be created.
    explicit BlockPager(const std::string& scratch_root);
    ~BlockPager();
    BlockPager(const BlockPager&) = delete;
    BlockPager& operator=(const BlockPager&) = delete;

    void save(char side, int idx, const RenormBlock& b) const;  // side 'L' or 'R'
    RenormBlock load(char side, int idx) const;

    // The MPS/renormalization side: truncation matrices (BlockC) and warm-start wavefunctions
    // (DotBlockVec), keyed by a string tag (e.g. "Cs"/"Ce"/"Gf"/"Gb") + index. has() tests
    // whether an entry was written (e.g. a warm-start from a previous sweep).
    void save_blockc(const std::string& tag, int idx, const BlockC& c) const;
    BlockC load_blockc(const std::string& tag, int idx) const;
    void save_dotvec(const std::string& tag, int idx, const DotBlockVec& v) const;
    DotBlockVec load_dotvec(const std::string& tag, int idx) const;
    bool has(const std::string& tag, int idx) const;

    const std::string& dir() const { return dir_; }

  private:
    std::string dir_;
    std::string path(char side, int idx) const;
    std::string path(const std::string& tag, int idx) const;
};

// Scratch root for out-of-core paging: DMRG_QOPS_SCRATCH, else TMPDIR, else ".".
std::string ooc_scratch_root();

}  // namespace dmrg
