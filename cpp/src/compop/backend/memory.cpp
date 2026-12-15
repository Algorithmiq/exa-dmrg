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
    "op",  "win", "matvec", "exec",    "scratch", "stack",  "stash", "cd",         "ab",         "pq",
    "ctx", "dav", "dense",  "overlap", "stage",   "fcache", "probe", "src-slices", "col-region",
};
const char* const kKindNames[kKinds] = {"device", "pinned", "managed"};
constexpr int kPhases = static_cast<int>(MemPhase::Count);
const char* const kPhaseNames[kPhases] = {
    "hydrate",
    "formpq",
    "comps",
    "matvec",
    "davidson",
    "decimate",
    "measure",
    "grow",
    "predict",
    "warmup",
};

std::mutex g_mtx;
MemLedgerCell g_cell[kKinds][kTags];
MemLedgerCell g_total[kKinds];
int g_phase = static_cast<int>(MemPhase::Hydrate);
std::size_t g_phase_peak[kPhases][kKinds]; // this bond
std::size_t g_phase_tag_peak[kPhases][kKinds][kTags];
std::size_t g_sweep_peak[kPhases][kKinds]; // maxima over the sweep's closed bonds
std::size_t g_sweep_tag_peak[kPhases][kKinds][kTags];
std::size_t g_interval_peak[kKinds][kTags]; // since the last interval reset
std::size_t g_interval_total[kKinds];

// The bond's phase peaks into the sweep's maxima (caller holds the lock).
void fold_bond() {
    for (int ph = 0; ph < kPhases; ++ph)
        for (int k = 0; k < kKinds; ++k) {
            g_sweep_peak[ph][k] = std::max(g_sweep_peak[ph][k], g_phase_peak[ph][k]);
            for (int t = 0; t < kTags; ++t)
                g_sweep_tag_peak[ph][k][t] = std::max(g_sweep_tag_peak[ph][k][t], g_phase_tag_peak[ph][k][t]);
        }
}

// Raise the current phase's peaks to what is held now (caller holds the lock).
void note_phase(int kind, int tag) {
    std::size_t& p = g_phase_peak[g_phase][kind];
    p = std::max(p, g_total[kind].now);
    std::size_t& q = g_phase_tag_peak[g_phase][kind][tag];
    q = std::max(q, g_cell[kind][tag].now);
}

} // namespace

const char* mem_tag_name(MemTag tag) {
    return kTagNames[static_cast<int>(tag)];
}

const char* mem_kind_name(MemKind kind) {
    return kKindNames[static_cast<int>(kind)];
}

const char* mem_phase_name(MemPhase phase) {
    return kPhaseNames[static_cast<int>(phase)];
}

void mem_ledger_add(MemTag tag, MemKind kind, std::size_t bytes) {
    const std::lock_guard<std::mutex> lock(g_mtx);
    MemLedgerCell& c = g_cell[static_cast<int>(kind)][static_cast<int>(tag)];
    MemLedgerCell& t = g_total[static_cast<int>(kind)];
    c.now += bytes;
    c.peak = std::max(c.peak, c.now);
    t.now += bytes;
    t.peak = std::max(t.peak, t.now);
    note_phase(static_cast<int>(kind), static_cast<int>(tag));
    std::size_t& ip = g_interval_peak[static_cast<int>(kind)][static_cast<int>(tag)];
    ip = std::max(ip, c.now);
    std::size_t& it = g_interval_total[static_cast<int>(kind)];
    it = std::max(it, t.now);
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

void mem_ledger_phase(MemPhase phase) {
    const std::lock_guard<std::mutex> lock(g_mtx);
    g_phase = static_cast<int>(phase);
    for (int k = 0; k < kKinds; ++k)
        for (int t = 0; t < kTags; ++t)
            note_phase(k, t);
}

std::size_t mem_ledger_phase_peak(MemPhase phase, MemKind kind) {
    const std::lock_guard<std::mutex> lock(g_mtx);
    return g_phase_peak[static_cast<int>(phase)][static_cast<int>(kind)];
}

std::size_t mem_ledger_phase_tag_peak(MemPhase phase, MemTag tag, MemKind kind) {
    const std::lock_guard<std::mutex> lock(g_mtx);
    return g_phase_tag_peak[static_cast<int>(phase)][static_cast<int>(kind)][static_cast<int>(tag)];
}

namespace {
// Clear the bond's phase peaks and, when `sweep`, the sweep's; the current phase starts from what
// is held (caller holds the lock).
void clear_peaks(bool sweep) {
    for (int ph = 0; ph < kPhases; ++ph)
        for (int k = 0; k < kKinds; ++k) {
            g_phase_peak[ph][k] = 0;
            if (sweep)
                g_sweep_peak[ph][k] = 0;
            for (int t = 0; t < kTags; ++t) {
                g_phase_tag_peak[ph][k][t] = 0;
                if (sweep)
                    g_sweep_tag_peak[ph][k][t] = 0;
            }
        }
    for (int k = 0; k < kKinds; ++k)
        for (int t = 0; t < kTags; ++t)
            note_phase(k, t);
}
} // namespace

void mem_ledger_end_bond(MemPhase next) {
    const std::lock_guard<std::mutex> lock(g_mtx);
    fold_bond();
    // what the next bond finds at its top belongs to its first phase
    g_phase = static_cast<int>(next);
    clear_peaks(false);
}

void mem_ledger_reset_phase_peaks() {
    const std::lock_guard<std::mutex> lock(g_mtx);
    clear_peaks(true);
}

std::size_t mem_ledger_interval_peak(MemTag tag, MemKind kind) {
    const std::lock_guard<std::mutex> lock(g_mtx);
    return g_interval_peak[static_cast<int>(kind)][static_cast<int>(tag)];
}

std::size_t mem_ledger_interval_total_peak(MemKind kind) {
    const std::lock_guard<std::mutex> lock(g_mtx);
    return g_interval_total[static_cast<int>(kind)];
}

void mem_ledger_reset_interval_peaks() {
    const std::lock_guard<std::mutex> lock(g_mtx);
    for (int k = 0; k < kKinds; ++k) {
        for (int t = 0; t < kTags; ++t)
            g_interval_peak[k][t] = g_cell[k][t].now;
        g_interval_total[k] = g_total[k].now;
    }
}

std::string mem_ledger_phase_table(MemKind kind) {
    const std::lock_guard<std::mutex> lock(g_mtx);
    fold_bond();
    const int k = static_cast<int>(kind);
    std::string s;
    char buf[64];
    for (int ph = 0; ph < kPhases; ++ph) {
        if (g_sweep_peak[ph][k] == 0)
            continue;
        std::snprintf(buf, sizeof buf, "%-9s %6.2f |", kPhaseNames[ph], g_sweep_peak[ph][k] / 1073741824.0);
        s += buf;
        for (int t = 0; t < kTags; ++t)
            if (g_sweep_tag_peak[ph][k][t]) {
                std::snprintf(buf, sizeof buf, " %s %.2f", kTagNames[t], g_sweep_tag_peak[ph][k][t] / 1073741824.0);
                s += buf;
            }
        s += "\n";
    }
    return s;
}

} // namespace compop
