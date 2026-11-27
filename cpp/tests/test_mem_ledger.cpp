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

// The memory ledger: bookkeeping of adds, subtractions and peaks per tag and kind, and, on a GPU,
// that the backend books its allocations under the right tag and that the booked bytes match
// what the device reports as taken.
//
// Usage: test_mem_ledger   (no args)

#include <cstdio>
#include <cstdlib>

#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/memory.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/store/residency.hpp"

using namespace compop;

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
} // namespace

int main() {
    // Bookkeeping, no device needed.
    const MemLedgerCell t0 = mem_ledger_total(MemKind::Pinned);
    mem_ledger_add(MemTag::Probe, MemKind::Pinned, 1000);
    mem_ledger_add(MemTag::Staging, MemKind::Pinned, 500);
    mem_ledger_sub(MemTag::Probe, MemKind::Pinned, 1000);
    mem_ledger_add(MemTag::Probe, MemKind::Pinned, 200);
    expect(mem_ledger_get(MemTag::Probe, MemKind::Pinned).now == 200, "probe now");
    expect(mem_ledger_get(MemTag::Probe, MemKind::Pinned).peak >= 1000, "probe peak");
    expect(mem_ledger_total(MemKind::Pinned).now == t0.now + 700, "pinned total now");
    expect(mem_ledger_total(MemKind::Pinned).peak >= t0.now + 1500, "total peak is the simultaneous total");
    mem_ledger_sub(MemTag::Probe, MemKind::Pinned, 200);
    mem_ledger_sub(MemTag::Staging, MemKind::Pinned, 500);
    mem_ledger_reset_peaks();
    expect(mem_ledger_get(MemTag::Probe, MemKind::Pinned).peak == 0, "peak reset");
    expect(mem_ledger_summary(MemKind::Pinned).find("probe") == std::string::npos, "reset tag left the summary");

    if (gpu_available()) {
        // A slab scratch slot and a tagged resident context: booked under their tags, and the
        // device's free memory drops by the booked bytes (allowing the allocation granularity).
        // Another process on the same device can move the free memory in between, so the device
        // comparison gets three attempts.
        constexpr std::size_t n = std::size_t{32} << 20; // doubles, 256 MiB
        constexpr long long slack = 8ll << 20;
        bool matched = false;
        for (int attempt = 0; attempt < 3 && !matched; ++attempt) {
            gpu_region_scratch_trim(0);
            const long long free0 = static_cast<long long>(gpu_free_vram_bytes());
            const std::size_t book0 = mem_ledger_total(MemKind::Device).now;
            gpu_region_scratch_slot(n, 0);
            expect(mem_ledger_get(MemTag::RegionScratch, MemKind::Device).now >= n * sizeof(double), "scratch booked");
            GpuBondCtx ctx;
            ctx.set_mem_tag(MemTag::Stash);
            ctx.alloc_resident(n);
            expect(mem_ledger_get(MemTag::Stash, MemKind::Device).now == n * sizeof(double), "stash booked");
            const long long booked = static_cast<long long>(mem_ledger_total(MemKind::Device).now - book0);
            const long long taken = free0 - static_cast<long long>(gpu_free_vram_bytes());
            std::printf("booked %lld MiB, device reports %lld MiB taken\n", booked >> 20, taken >> 20);
            matched = taken + slack >= booked && taken <= booked + slack;
            ctx.release_buffer();
            gpu_region_scratch_trim(0);
            expect(mem_ledger_get(MemTag::Stash, MemKind::Device).now == 0, "stash released");
            expect(mem_ledger_get(MemTag::RegionScratch, MemKind::Device).now == 0, "scratch released");
            expect(mem_ledger_total(MemKind::Device).now == book0, "device total back");
        }
        expect(matched, "booked bytes match the device");
    }
    else {
        std::printf("no GPU: bookkeeping only\n");
    }
    if (failures)
        return EXIT_FAILURE;
    std::printf("test_mem_ledger: OK\n");
    return 0;
}
