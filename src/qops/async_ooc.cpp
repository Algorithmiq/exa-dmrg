#include "qops/async_ooc.hpp"

#include <chrono>
#include <utility>

namespace dmrg {

AsyncOoc::AsyncOoc(BlockPager& pager, bool async) : pager_(pager), async_(async) {
    if (async_) worker_ = std::thread([this] { worker_loop(); });
}

AsyncOoc::~AsyncOoc() {
    if (!async_) return;
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = true;
        q_.push_back({Task::kStop, 0, 0, nullptr});
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

// Worker: pop a task under the lock, then do the (slow) disk I/O WITHOUT the lock so it overlaps the main
// thread's compute + enqueues, then re-lock to publish completion. Serial FIFO — I/O is disk-bound, so the
// win is overlapping I/O with COMPUTE, not I/O with I/O.
void AsyncOoc::worker_loop() {
    for (;;) {
        Task t;
        {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [this] { return !q_.empty(); });
            t = q_.front();
            q_.pop_front();
        }
        if (t.kind == Task::kStop) return;
        if (t.kind == Task::kSave) {
            pager_.save(t.side, t.idx, *t.src);  // read the borrowed block → disk (no lock held)
            {
                std::lock_guard<std::mutex> lk(m_);
                saving_.erase(key(t.side, t.idx));
            }
            done_cv_.notify_all();
        } else {  // kLoad
            RenormBlock b = pager_.load(t.side, t.idx);  // disk → block (no lock held)
            {
                std::lock_guard<std::mutex> lk(m_);
                ready_[key(t.side, t.idx)] = std::move(b);
                loading_.erase(key(t.side, t.idx));
            }
            done_cv_.notify_all();
        }
    }
}

void AsyncOoc::save(char side, int idx, const RenormBlock& b) {
    if (!async_) { pager_.save(side, idx, b); return; }  // synchronous fallback
    {
        std::lock_guard<std::mutex> lk(m_);
        // A save writes a NEW version → drop any completed prefetch of this key (defensive: in the sweep a
        // prefetch is always consumed by ensure() within its half, before the other half re-saves that key,
        // so this is a no-op in practice — but it guarantees ensure() can never hand back a stale version).
        ready_.erase(key(side, idx));
        saving_.insert(key(side, idx));
        q_.push_back({Task::kSave, side, idx, &b});
    }
    cv_.notify_all();
}

void AsyncOoc::wait_saved(char side, int idx) {
    if (!async_) return;  // synchronous fallback: save() already wrote it inline
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lk(m_);
    done_cv_.wait(lk, [&] { return saving_.find(key(side, idx)) == saving_.end(); });
    save_wait_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void AsyncOoc::prefetch(char side, int idx) {
    if (!async_) return;  // synchronous fallback: ensure() will sync-load on demand
    std::lock_guard<std::mutex> lk(m_);
    const Key k = key(side, idx);
    if (loading_.count(k) || ready_.count(k)) return;  // already prefetched (in flight or done)
    loading_.insert(k);
    q_.push_back({Task::kLoad, side, idx, nullptr});
    cv_.notify_all();
}

RenormBlock AsyncOoc::ensure(char side, int idx) {
    if (!async_) return pager_.load(side, idx);  // synchronous fallback
    const Key k = key(side, idx);
    std::unique_lock<std::mutex> lk(m_);
    if (loading_.count(k) || ready_.count(k)) {  // prefetch was issued → wait for it (residual only)
        const auto t0 = std::chrono::steady_clock::now();
        done_cv_.wait(lk, [&] { return ready_.count(k) != 0; });
        load_wait_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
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
    if (!async_) return 0;
    std::lock_guard<std::mutex> lk(m_);
    return ready_.size();
}

std::size_t AsyncOoc::pending_saves() {
    if (!async_) return 0;
    std::lock_guard<std::mutex> lk(m_);
    return saving_.size();
}

}  // namespace dmrg
