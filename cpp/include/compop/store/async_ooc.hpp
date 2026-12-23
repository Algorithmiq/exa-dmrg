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

#include <array>
#include <condition_variable>
#include <deque>
#include <exception>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include "compop/store/block_pager.hpp"
#include "compop/store/renorm_block.hpp" // RenormBlock
#include "compop/util/export.hpp"

namespace compop {

// Async out-of-core engine: blocks are read from disk while the Davidson and the renormalization run,
// and renormalized blocks are copied to the host and written to disk in the background. A save worker and a
// load worker each serve their own FIFO queue — with a single shared queue a multi-GB write-back queued
// ahead of the next prefetch would delay the load past its hide window. So the sweep's blocking waits
// overlap the compute instead of serializing after it, and writes never delay reads.
//
//  - save(side, idx, block): enqueue a write-back. The block is read by-reference by the worker, so the
//    caller must keep it resident (unmodified) until wait_saved() — the sweep frees it (free_l/free_r) only after
//    wait_saved(), which blocks just for the residual not already hidden behind the next bond's compute.
//  - prefetch(side, idx): enqueue a load into an internal staging slot (fire-and-forget).
//  - ensure(side, idx): return the block — moved out of the staging slot if it was prefetched (waiting only
//    for the residual), else a synchronous pager load (fallback when no prefetch was issued).
//
// Only the big L/R renorm blocks route through here; the small BlockC/warm-start tags stay synchronous.
// Bit-faithful: async I/O moves the same bytes, only the timing changes; correctness rests on the caller's
// keep-until-wait_saved contract and the take-on-ensure hand-off (no block is read while being written).
// Unmodified includes the cre/des windows: opening one (compop_hydrate_cd) or closing it
// (compop_localize_stores) rewrites the block's operators in place, so it waits for wait_saved too.
class COMPOP_API AsyncOoc {
public:
    explicit AsyncOoc(BlockPager& pager);
    ~AsyncOoc();
    AsyncOoc(const AsyncOoc&) = delete;
    AsyncOoc& operator=(const AsyncOoc&) = delete;

    void save(char side, int idx, const RenormBlock& b); // enqueue async write-back (b must outlive wait_saved)
    void wait_saved(char side, int idx);                 // block until (side,idx)'s write finished
    void prefetch(char side, int idx);                   // enqueue async load into staging
    RenormBlock ensure(char side, int idx);              // prefetched block (moved out) or a sync load

    double save_wait_s() const { return save_wait_s_; } // residual save wait not hidden (profiling)
    double load_wait_s() const { return load_wait_s_; } // residual load wait not hidden (profiling)
    // Leak diagnostics: how many prefetched-but-unconsumed blocks / pending-but-unfreed saves are held —
    // a growing count over bonds pinpoints the accumulation (a prefetch not ensure'd / a save not freed).
    std::size_t ready_count();   // prefetched blocks awaiting ensure()
    std::size_t pending_saves(); // enqueued-or-in-flight writes not yet wait_saved

private:
    using Key = std::array<int, 2>; // {side, idx}
    static Key key(char side, int idx) { return {static_cast<int>(side), idx}; }

    // One queued save or load.
    struct Task {
        enum Kind { kSave, kLoad } kind;
        char side;
        int idx;
        const RenormBlock* src; // kSave only (borrowed; alive until wait_saved)
    };

    void worker_loop(bool saves); // saves=true → the save queue, else the load queue
    // Move `k`'s still-queued save to the queue front (caller holds m_): waiters on a specific
    // key must not sit behind every unrelated write in the FIFO. No-op if absent or running.
    void bump_save(const Key& k);

    BlockPager& pager_;
    std::thread w_save_, w_load_; // dedicated save / load workers (writes never delay reads)
    std::mutex m_;
    std::condition_variable cv_save_;  // signals the save worker there is work / stop
    std::condition_variable cv_load_;  // signals the load worker there is work / stop
    std::condition_variable done_cv_;  // signals the main thread a save/load finished
    std::deque<Task> qs_, ql_;         // save / load FIFO queues
    std::set<Key> saving_;             // enqueued-or-in-flight writes
    std::set<Key> loading_;            // enqueued-or-in-flight prefetch reads
    std::map<Key, RenormBlock> ready_; // completed prefetch loads awaiting ensure()
    std::exception_ptr error_;         // the first failed save or load; rethrown to every later waiter
    bool stop_ = false;
    double save_wait_s_ = 0.0, load_wait_s_ = 0.0;
};

} // namespace compop
