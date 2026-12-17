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

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include "compop/core/blockvec.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/store/residency.hpp"

namespace compop {

// The first bytes of one A/B spill file, read ahead of its hydration (AbPrefetch), with the stamp of
// the file they were read from. A hydration uses them only while the file still carries that stamp,
// and reads what lies beyond them from the file.
struct AbPrefix {
    char side = 0;
    int idx = -1;
    std::unique_ptr<char[]> bytes;
    // The bytes held.
    std::size_t n = 0;
    // The stamp: device, inode, size and modification time of the file.
    std::uint64_t dev = 0, ino = 0, size = 0;
    std::int64_t mtime_s = 0, mtime_ns = 0;
};

// Disk-backed store for renormalized blocks (out-of-core compop): pages RenormBlocks to a scratch
// directory so the sweep holds only O(1-2) blocks in RAM instead of all K. One file per
// (side, block index b); side is 'L' (system, {0..b}) or 'R' (environment, {b..K-1}). The scratch
// subdirectory name folds in hostname, pid and a random per-instance token, so concurrent
// processes are safe even when they share a scratch root across nodes (e.g. MPI ranks on a
// shared filesystem), and a crashed run's leftovers are never mistaken for this run's files.
// The directory is removed on destruction (a crashed run leaves its directory behind — clean
// the scratch root externally). Block (de)serialization is write_renorm_block /
// read_renorm_block; the format is native-endian, for the host that wrote it.
class BlockPager {
public:
    // Creates "<scratch_root>/compop_ooc_<host>_<pid>_<token>/". Throws if the directory cannot
    // be created. `sym` is the run's mode, the one its blocks are written and read in. Under
    // Config::sync_io (read here) the files go through plain file streams, load_ab_device reads one
    // operator at a time and uploads its blocks with synchronous copies, and every rank keeps its
    // own truncation matrices.
    BlockPager(const std::string& scratch_root, SymMode sym);
    ~BlockPager();
    BlockPager(const BlockPager&) = delete;
    BlockPager& operator=(const BlockPager&) = delete;

    // side 'L' or 'R'. The block's identity stays with the pager, so a loaded block is the instance
    // that was saved.
    void save(char side, int idx, const RenormBlock& b) const;
    RenormBlock load(char side, int idx) const;

    // The MPS/renormalization side: truncation matrices (BlockC) and warm-start wavefunctions
    // (DotBlockVec), keyed by a string tag (e.g. "Cs"/"Ce"/"Gf"/"Gb") + index. has() tests
    // whether an entry was written (e.g. a warm-start from a previous sweep).
    void save_blockc(const std::string& tag, int idx, const BlockC& c) const;
    BlockC load_blockc(const std::string& tag, int idx) const;
    void save_dotvec(const std::string& tag, int idx, const DotBlockVec& v) const;
    DotBlockVec load_dotvec(const std::string& tag, int idx) const;
    bool has(const std::string& tag, int idx) const;
    // Delete an entry if it exists.
    void remove(const std::string& tag, int idx) const;

    // ---- A/B host-offload (RenormBlock::ab_stub): the per-block A/B data file. save_ab writes
    // the spilled full operators (key + shell-capable bsop stream); load_ab replaces the block's
    // A/B stubs with the real operators (hydration). One file per (side, bond); owned-share ops
    // only under MPI (each rank spills what it grew). `append` adds the operators to the file as
    // one more segment (a grow that streams its A/B); the first save of a block starts the file.
    // The pager keeps the identity of the block a spill belongs to; reading it into another
    // instance throws.
    // `pre` (load_ab, load_ab_device): the file's first bytes, read ahead by AbPrefetch; ignored when
    // the file changed since.
    void save_ab(char side, int idx, const AbOps& ops, bool append = false) const;
    // Whether save_ab writes the values as float (Config::ab_spill_fp32). Each segment records its
    // value type, so a file read back needs no setting.
    void set_ab_fp32(bool on) { ab_fp32_.store(on, std::memory_order_relaxed); }
    void load_ab(char side, int idx, RenormBlock& b, const AbPrefix* pre = nullptr) const;
    // Device hydration (A/B host-offload + GPU): stream the spill file straight into the
    // run's A/B device region -- the host store keeps its stubs. Each full operator is
    // a bounded transient (read -> pinned upload -> freed); its blocks land at `cursor`
    // (doubles) in `dev` and are registered under the block's operand ids, so every GPU
    // consumer resolves them through the region fallback (compop_ab_ctx_set). Returns the
    // advanced cursor.
    std::size_t load_ab_device(char side,
                               int idx,
                               RenormBlock& b,
                               GpuBondCtx& reg,
                               double* dev,
                               std::size_t cursor,
                               const AbPrefix* pre = nullptr) const;
    // The first `cap` bytes of a block's A/B spill (all of it when it is shorter). Null when the
    // file is missing, a read fails or `cancel` is set. Safe on any thread.
    std::unique_ptr<AbPrefix> read_ab_prefix(char side,
                                             int idx,
                                             std::size_t cap,
                                             const std::atomic<bool>& cancel) const;
    // Whether block (side, idx) has an A/B spill file.
    bool has_ab(char side, int idx) const;
    // Delete a block's files (the block and its A/B spill) once nothing reads them any more.
    void remove(char side, int idx) const;

    // The scratch directory of this instance.
    const std::string& dir() const { return dir_; }

    // Truncation matrices ("Cs"/"Ce") are the same on every rank. When every rank can read rank 0's
    // scratch directory (a shared file system), only rank 0 writes them and every rank reads rank 0's
    // files; otherwise every rank keeps its own copy. Collective: every rank calls it once, before
    // the first truncation matrix is saved.
    void share_root_entries();

private:
    std::string dir_;
    SymMode sym_;
    std::string root_dir_; // rank 0's directory once the truncation matrices are shared, else empty
    bool root_writer_ = true;
    bool sync_io_ = false;                                   // Config::sync_io
    std::atomic<bool> ab_fp32_{false};                       // the A/B spill's values as float
    mutable std::mutex ids_mu_;                              // the asynchronous front-end saves on its own thread
    mutable std::map<std::pair<char, int>, BlockId> ids_;    // the identity of each saved block
    mutable std::map<std::pair<char, int>, BlockId> ab_ids_; // the block each A/B spill belongs to
    void check_ab_owner(char side, int idx, const RenormBlock& b) const;
    // load_ab_device under sync_io.
    std::size_t load_ab_device_sync(char side,
                                    int idx,
                                    RenormBlock& b,
                                    GpuBondCtx& reg,
                                    double* dev,
                                    std::size_t cursor) const;
    std::string path(char side, int idx) const;
    std::string path(const std::string& tag, int idx) const;
    static bool shared_tag(const std::string& tag) { return tag == "Cs" || tag == "Ce"; }
};

// Scratch root for out-of-core paging: COMPOP_SCRATCH, else TMPDIR, else ".".
std::string ooc_scratch_root();

// Background writer for the A/B spill (one job per grow, or one per streamed part: the block's full
// A/B operators, moved out of the grow — the host keeps only stubs). Bounded to one job in flight:
// submit() blocks until the previous job is on disk, so the transient host copy never stacks.
// wait(side, idx) must precede any load_ab of that entry (hydration of a still-pending spill).
class AbWriter {
public:
    explicit AbWriter(const BlockPager& pager);
    ~AbWriter();                                                       // drains the in-flight job
    void submit(char side, int idx, AbOps&& ops, bool append = false); // append: see BlockPager::save_ab
    void wait(char side, int idx);                                     // no-op unless (side, idx) is the in-flight job
    void drain();                                                      // wait for any in-flight job

private:
    struct Impl;
    Impl* impl_;
};

// Background reader of the A/B spill: one file at a time is read into host memory while the bond
// before its hydration runs, after its spill write has landed. start() replaces the read before it
// (cancelled or dropped first, so two buffers never coexist), take() hands the read of one block
// over once it is done. A failed read leaves nothing behind: the hydration then reads the file.
class AbPrefetch {
public:
    AbPrefetch(const BlockPager& pager, AbWriter& writer);
    // Cancels the read in flight.
    ~AbPrefetch();
    AbPrefetch(const AbPrefetch&) = delete;
    AbPrefetch& operator=(const AbPrefetch&) = delete;
    // Read at most `cap` bytes of the A/B spill of (side, idx).
    void start(char side, int idx, std::size_t cap);
    // The read of (side, idx) once it finished; null when the current read is another block's
    // (left alone) or failed.
    std::unique_ptr<AbPrefix> take(char side, int idx);
    // Stop the read in flight and drop what is held.
    void cancel();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace compop
