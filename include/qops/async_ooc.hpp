#pragma once

#include <array>
#include <condition_variable>
#include <deque>
#include <exception>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include "qops/block_pager.hpp"
#include "qops/qops.hpp" // RenormBlock

namespace dmrg {

// Async out-of-core engine (arXiv:2311.02854 §3, Fig. 1c: "loading qops from disk to CPU ... can be
// hidden by the Davidson diagonalization and renormalization steps ... after the renormalized operators
// are formed, they are copied back to CPU and then stored on disk asynchronously"). A SAVE worker and a
// LOAD worker each serve their own FIFO queue — with a single shared queue a multi-GB write-back queued
// ahead of the next prefetch would delay the load past its hide window. So the sweep's blocking waits
// overlap the compute instead of serializing after it, and writes never delay reads.
//
//  - save(side, idx, block): enqueue a WRITE-BACK. The block is read by-reference by the worker, so the
//    caller MUST keep it resident (unmodified) until wait_saved() — the sweep frees it (freeL/R) only after
//    wait_saved(), which blocks just for the residual not already hidden behind the next bond's compute.
//  - prefetch(side, idx): enqueue a LOAD into an internal staging slot (fire-and-forget).
//  - ensure(side, idx): return the block — moved out of the staging slot if it was prefetched (waiting only
//    for the residual), else a synchronous pager load (fallback when no prefetch was issued).
//
// Only the big L/R renorm blocks route through here; the small BlockC/warm-start tags stay synchronous.
// Bit-faithful: async I/O moves the SAME bytes, only the timing changes; correctness rests on the caller's
// keep-until-wait_saved contract and the take-on-ensure hand-off (no block is read while being written).
class AsyncOoc {
public:
    // async=false → fully SYNCHRONOUS fallback (no worker thread; save/ensure call the pager inline,
    // prefetch/wait_saved are no-ops). The sweep selects the mode via DMRG_QOPS_ASYNC_OOC.
    explicit AsyncOoc(BlockPager& pager, bool async = true);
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

    struct Task {
        enum Kind { kSave, kLoad } kind;
        char side;
        int idx;
        const RenormBlock* src; // kSave only (borrowed; alive until wait_saved)
    };

    void worker_loop(bool saves); // saves=true → the save queue, else the load queue
    // Move `k`'s still-queued save to the queue front (caller holds m_): waiters on a SPECIFIC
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
    bool async_ = true; // false ⇒ synchronous fallback (no worker; pager calls inline)
    double save_wait_s_ = 0.0, load_wait_s_ = 0.0;
};

} // namespace dmrg
