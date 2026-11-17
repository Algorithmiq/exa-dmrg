#include "qops/async_ooc.hpp"
#include "common/rssmark.hpp" // RssPhase — a per-thread phase name for the crash report

#include <chrono>
#include <exception>
#include <utility>

namespace dmrg {

AsyncOoc::AsyncOoc(BlockPager& pager, bool async) : pager_(pager), async_(async) {
    if (async_) {
        w_save_ = std::thread([this] { worker_loop(true); });
        w_load_ = std::thread([this] { worker_loop(false); });
    }
}

AsyncOoc::~AsyncOoc() {
    if (!async_)
        return;
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = true;
    }
    cv_save_.notify_all();
    cv_load_.notify_all();
    if (w_save_.joinable())
        w_save_.join(); // drains its queue first (pending saves reach disk)
    if (w_load_.joinable())
        w_load_.join();
}

// Workers: pop a task under the lock, then do the (slow) disk I/O WITHOUT the lock so it overlaps the
// main thread's compute + enqueues, then re-lock to publish completion. SEPARATE save and load
// workers — with one shared FIFO a multi-GB write-back queued ahead of the next prefetch would delay
// the load past its hide window. Each queue stays FIFO; on stop a worker drains its remaining tasks
// (saves must reach disk) before exiting.
void AsyncOoc::worker_loop(bool saves) {
    // The phase stack is per thread: a fault in this worker would otherwise be reported with no
    // phase at all. The name says which worker, the thread id in the report says it was not main.
    RssPhase _w(saves ? "ooc/save-worker" : "ooc/load-worker");
    std::deque<Task>& q = saves ? qs_ : ql_;
    std::condition_variable& cv = saves ? cv_save_ : cv_load_;
    for (;;) {
        Task t;
        {
            std::unique_lock<std::mutex> lk(m_);
            cv.wait(lk, [&] { return stop_ || !q.empty(); });
            if (q.empty())
                return; // stop requested and the queue is drained
            t = q.front();
            q.pop_front();
        }
        // A failed save or load is kept and rethrown to the main thread by the next wait.
        const auto fail = [&] {
            std::lock_guard<std::mutex> lk(m_);
            if (!error_)
                error_ = std::current_exception();
            saving_.erase(key(t.side, t.idx));
            loading_.erase(key(t.side, t.idx));
        };
        if (t.kind == Task::kSave) {
            try {
                pager_.save(t.side, t.idx, *t.src); // read the borrowed block → disk (no lock held)
                std::lock_guard<std::mutex> lk(m_);
                saving_.erase(key(t.side, t.idx));
            }
            catch (...) {
                fail();
            }
            done_cv_.notify_all();
        }
        else { // kLoad
            {
                // Cross-queue ordering: a pending save of the SAME key must reach disk before the
                // load reads the file (the old single FIFO serialized this implicitly; two workers
                // would race a half-written file). Saves never wait on loads → no cycle. The bump
                // keeps this wait from spanning unrelated queued writes (see wait_saved).
                std::unique_lock<std::mutex> lk(m_);
                bump_save(key(t.side, t.idx));
                done_cv_.wait(lk, [&] { return error_ || saving_.find(key(t.side, t.idx)) == saving_.end(); });
                if (error_) {
                    loading_.erase(key(t.side, t.idx));
                    lk.unlock();
                    done_cv_.notify_all();
                    continue;
                }
            }
            try {
                RenormBlock b = pager_.load(t.side, t.idx); // disk → block (no lock held)
                std::lock_guard<std::mutex> lk(m_);
                ready_[key(t.side, t.idx)] = std::move(b);
                loading_.erase(key(t.side, t.idx));
            }
            catch (...) {
                fail();
            }
            done_cv_.notify_all();
        }
    }
}

void AsyncOoc::save(char side, int idx, const RenormBlock& b) {
    if (!async_) {
        pager_.save(side, idx, b);
        return;
    } // synchronous fallback
    {
        std::lock_guard<std::mutex> lk(m_);
        // A save writes a NEW version → drop any completed prefetch of this key (defensive: in the sweep a
        // prefetch is always consumed by ensure() within its half, before the other half re-saves that key,
        // so this is a no-op in practice — but it guarantees ensure() can never hand back a stale version).
        ready_.erase(key(side, idx));
        saving_.insert(key(side, idx));
        qs_.push_back({Task::kSave, side, idx, &b});
    }
    cv_save_.notify_all();
}

void AsyncOoc::wait_saved(char side, int idx) {
    if (!async_)
        return; // synchronous fallback: save() already wrote it inline
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lk(m_);
    bump_save(key(side, idx));
    done_cv_.wait(lk, [&] { return error_ || saving_.find(key(side, idx)) == saving_.end(); });
    save_wait_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (error_)
        std::rethrow_exception(error_);
}

// Priority bump (caller holds m_): a waiter blocks until THIS key's write reaches disk, but the
// save queue is FIFO — so the wait would span every unrelated write queued ahead of it (measured
// 30 s/sweep hiding in build/formPQ behind multi-GB write-backs, and the whole warm-up save tail
// at the first bond). Moving the key's still-queued task to the front bounds any wait by the
// currently-running write plus this block's own. Reordering INDEPENDENT keys' writes is free
// (separate files); the FIRST match moves, so two pending writes of the same key (never happens
// in the sweep, defensively handled) keep their relative order.
void AsyncOoc::bump_save(const Key& k) {
    if (!saving_.count(k))
        return;
    for (auto it = qs_.begin(); it != qs_.end(); ++it)
        if (it->kind == Task::kSave && key(it->side, it->idx) == k) {
            if (it == qs_.begin())
                return;
            const Task t = *it;
            qs_.erase(it);
            qs_.push_front(t);
            return;
        }
}

void AsyncOoc::prefetch(char side, int idx) {
    if (!async_)
        return; // synchronous fallback: ensure() will sync-load on demand
    std::lock_guard<std::mutex> lk(m_);
    const Key k = key(side, idx);
    if (loading_.count(k) || ready_.count(k))
        return; // already prefetched (in flight or done)
    loading_.insert(k);
    ql_.push_back({Task::kLoad, side, idx, nullptr});
    cv_load_.notify_all();
}

RenormBlock AsyncOoc::ensure(char side, int idx) {
    if (!async_)
        return pager_.load(side, idx); // synchronous fallback
    const Key k = key(side, idx);
    std::unique_lock<std::mutex> lk(m_);
    if (loading_.count(k) || ready_.count(k)) { // prefetch was issued → wait for it (residual only)
        const auto t0 = std::chrono::steady_clock::now();
        done_cv_.wait(lk, [&] { return error_ || ready_.count(k) != 0; });
        load_wait_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (error_)
            std::rethrow_exception(error_);
        RenormBlock b = std::move(ready_[k]);
        ready_.erase(k);
        return b;
    }
    // Not prefetched → synchronous load (fallback; still off the worker so a concurrent prefetch is unaffected).
    lk.unlock();
    const auto t0 = std::chrono::steady_clock::now();
    RenormBlock b = pager_.load(side, idx);
    load_wait_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return b;
}

std::size_t AsyncOoc::ready_count() {
    if (!async_)
        return 0;
    std::lock_guard<std::mutex> lk(m_);
    return ready_.size();
}

std::size_t AsyncOoc::pending_saves() {
    if (!async_)
        return 0;
    std::lock_guard<std::mutex> lk(m_);
    return saving_.size();
}

} // namespace dmrg
