#include "compop/backend/memory.hpp"

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <string>

namespace compop {

namespace {

constexpr int kTags = static_cast<int>(MemTag::Count);
constexpr int kKinds = static_cast<int>(MemKind::Count);

const char* const kTagNames[kTags] = {
    "op",
    "win",
    "matvec",
    "exec",
    "scratch",
    "stack",
    "stash",
    "cd",
    "ab",
    "pq",
    "ctx",
    "dav",
    "dense",
    "overlap",
    "stage",
    "fcache",
    "probe",
};
const char* const kKindNames[kKinds] = {"device", "pinned", "managed"};

std::mutex g_mtx;
MemLedgerCell g_cell[kKinds][kTags];
MemLedgerCell g_total[kKinds];

} // namespace

const char* mem_tag_name(MemTag tag) {
    return kTagNames[static_cast<int>(tag)];
}

const char* mem_kind_name(MemKind kind) {
    return kKindNames[static_cast<int>(kind)];
}

void mem_ledger_add(MemTag tag, MemKind kind, std::size_t bytes) {
    const std::lock_guard<std::mutex> lock(g_mtx);
    MemLedgerCell& c = g_cell[static_cast<int>(kind)][static_cast<int>(tag)];
    MemLedgerCell& t = g_total[static_cast<int>(kind)];
    c.now += bytes;
    c.peak = std::max(c.peak, c.now);
    t.now += bytes;
    t.peak = std::max(t.peak, t.now);
}

void mem_ledger_sub(MemTag tag, MemKind kind, std::size_t bytes) {
    const std::lock_guard<std::mutex> lock(g_mtx);
    MemLedgerCell& c = g_cell[static_cast<int>(kind)][static_cast<int>(tag)];
    MemLedgerCell& t = g_total[static_cast<int>(kind)];
    c.now -= std::min(c.now, bytes);
    t.now -= std::min(t.now, bytes);
}

MemLedgerCell mem_ledger_get(MemTag tag, MemKind kind) {
    const std::lock_guard<std::mutex> lock(g_mtx);
    return g_cell[static_cast<int>(kind)][static_cast<int>(tag)];
}

MemLedgerCell mem_ledger_total(MemKind kind) {
    const std::lock_guard<std::mutex> lock(g_mtx);
    return g_total[static_cast<int>(kind)];
}

void mem_ledger_reset_peaks() {
    const std::lock_guard<std::mutex> lock(g_mtx);
    for (int k = 0; k < kKinds; ++k) {
        for (int t = 0; t < kTags; ++t)
            g_cell[k][t].peak = g_cell[k][t].now;
        g_total[k].peak = g_total[k].now;
    }
}

std::string mem_ledger_summary(MemKind kind) {
    const std::lock_guard<std::mutex> lock(g_mtx);
    std::string s;
    char buf[64];
    for (int t = 0; t < kTags; ++t) {
        const MemLedgerCell& c = g_cell[static_cast<int>(kind)][t];
        if (c.peak == 0)
            continue;
        std::snprintf(buf,
                      sizeof buf,
                      "%s%s %.2f/%.2f",
                      s.empty() ? "" : " ",
                      kTagNames[t],
                      c.now / 1073741824.0,
                      c.peak / 1073741824.0);
        s += buf;
    }
    return s;
}

} // namespace compop
