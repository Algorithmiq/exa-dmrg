#pragma once

#include <string>

#include "qops/blockvec.hpp"
#include "qops/cuda_gemm.hpp"
#include "qops/qops.hpp"
#include "qops/renorm_bs.hpp"

namespace dmrg {

// Disk-backed store for renormalized blocks (out-of-core qops): pages RenormBlocks to a scratch
// directory so the sweep holds only O(1-2) blocks in RAM instead of all K. One file per
// (side, bond index); side is 'L' (system, {0..b}) or 'R' (environment, {b..K-1}). The scratch
// subdirectory name folds in hostname, pid and a random per-instance token, so concurrent
// processes are safe even when they share a scratch root across nodes (e.g. MPI ranks on a
// shared filesystem), and a crashed run's leftovers are never mistaken for this run's files.
// The directory is removed on destruction (a crashed run leaves its directory behind — clean
// the scratch root externally). Block (de)serialization is write_renorm_block /
// read_renorm_block; the format is same-host scratch, NOT a cross-process wire format.
class BlockPager {
public:
    // Creates "<scratch_root>/qops_ooc_<host>_<pid>_<token>/". Throws if the directory cannot
    // be created.
    explicit BlockPager(const std::string& scratch_root);
    ~BlockPager();
    BlockPager(const BlockPager&) = delete;
    BlockPager& operator=(const BlockPager&) = delete;

    void save(char side, int idx, const RenormBlock& b) const; // side 'L' or 'R'
    RenormBlock load(char side, int idx) const;

    // The MPS/renormalization side: truncation matrices (BlockC) and warm-start wavefunctions
    // (DotBlockVec), keyed by a string tag (e.g. "Cs"/"Ce"/"Gf"/"Gb") + index. has() tests
    // whether an entry was written (e.g. a warm-start from a previous sweep).
    void save_blockc(const std::string& tag, int idx, const BlockC& c) const;
    BlockC load_blockc(const std::string& tag, int idx) const;
    void save_dotvec(const std::string& tag, int idx, const DotBlockVec& v) const;
    DotBlockVec load_dotvec(const std::string& tag, int idx) const;
    bool has(const std::string& tag, int idx) const;

    // ---- A/B host-offload (RenormBlock::ab_stub): the per-block A/B DATA file. save_ab writes
    // the spilled full operators (key + shell-capable bsop stream); load_ab replaces the block's
    // A/B stubs with the real operators (hydration). One file per (side, bond); owned-share ops
    // only under MPI (each rank spills what it grew).
    void save_ab(char side, int idx, const std::vector<std::pair<std::array<int, 5>, BlockSparseOp>>& ops) const;
    void load_ab(char side, int idx, RenormBlock& b) const;
    // Device hydration (A/B host-offload + GPU): stream the spill file straight into the
    // process-wide A/B device region -- the host store KEEPS its stubs. Each full operator is
    // a bounded transient (read -> pinned upload -> freed); its blocks land at `cursor`
    // (doubles) in `dev` and are registered on the stub's block pointers, so every GPU
    // consumer resolves them through the region fallback (qops_ab_ctx_set). Returns the
    // advanced cursor.
    std::size_t load_ab_device(char side, int idx, RenormBlock& b, GpuBondCtx& reg, double* dev, std::size_t cursor)
        const;
    bool has_ab(char side, int idx) const;
    // Delete a block's files (the block and its A/B spill) once nothing reads them any more.
    void remove(char side, int idx) const;

    const std::string& dir() const { return dir_; }

    // Truncation matrices ("Cs"/"Ce") are the same on every rank. When every rank can read rank 0's
    // scratch directory (a shared file system), only rank 0 writes them and every rank reads rank 0's
    // files; otherwise every rank keeps its own copy. Collective: every rank calls it once, before
    // the first truncation matrix is saved.
    void share_root_entries();

private:
    std::string dir_;
    std::string root_dir_; // rank 0's directory once the truncation matrices are shared, else empty
    bool root_writer_ = true;
    std::string path(char side, int idx) const;
    std::string path(const std::string& tag, int idx) const;
    static bool shared_tag(const std::string& tag) { return tag == "Cs" || tag == "Ce"; }
};

// Scratch root for out-of-core paging: DMRG_QOPS_SCRATCH, else TMPDIR, else ".".
std::string ooc_scratch_root();

// Background writer for the A/B spill (one job per grow: the block's full A/B operators, MOVED
// out of the grow — the host keeps only stubs). Bounded to ONE job in flight: submit() blocks
// until the previous job is on disk, so the transient host copy never stacks across bonds.
// wait(side, idx) must precede any load_ab of that entry (hydration of a still-pending spill).
class AbWriter {
public:
    explicit AbWriter(const BlockPager& pager);
    ~AbWriter(); // drains the in-flight job
    void submit(char side, int idx, std::vector<std::pair<std::array<int, 5>, BlockSparseOp>>&& ops);
    void wait(char side, int idx); // no-op unless (side, idx) is the in-flight job
    void drain();                  // wait for any in-flight job

private:
    struct Impl;
    Impl* impl_;
};

} // namespace dmrg
