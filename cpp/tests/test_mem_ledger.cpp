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

#include <cstddef>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/memory.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/store/residency.hpp"
#include "test_support.hpp"

using namespace compop;

TEST_CASE("the ledger books adds and subtractions and peaks per tag and kind") {
    const MemLedgerCell t0 = mem_ledger_total(MemKind::Pinned);
    mem_ledger_add(MemTag::Probe, MemKind::Pinned, 1000);
    mem_ledger_add(MemTag::Staging, MemKind::Pinned, 500);
    mem_ledger_sub(MemTag::Probe, MemKind::Pinned, 1000);
    mem_ledger_add(MemTag::Probe, MemKind::Pinned, 200);
    CHECK(mem_ledger_get(MemTag::Probe, MemKind::Pinned).now == 200);
    CHECK(mem_ledger_get(MemTag::Probe, MemKind::Pinned).peak >= 1000);
    CHECK(mem_ledger_total(MemKind::Pinned).now == t0.now + 700);
    // the total's peak is the simultaneous total
    CHECK(mem_ledger_total(MemKind::Pinned).peak >= t0.now + 1500);
    mem_ledger_sub(MemTag::Probe, MemKind::Pinned, 200);
    mem_ledger_sub(MemTag::Staging, MemKind::Pinned, 500);
    mem_ledger_reset_peaks();
    CHECK(mem_ledger_get(MemTag::Probe, MemKind::Pinned).peak == 0);
    // a reset tag leaves the summary
    CHECK(mem_ledger_summary(MemKind::Pinned).find("probe") == std::string::npos);
}

TEST_CASE("the backend books its device allocations as the device takes them", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    // A slab scratch slot and a tagged resident context: booked under their tags, and the device's
    // free memory drops by the booked bytes (allowing the allocation granularity). Another process
    // on the same device can move the free memory in between, so the device comparison gets three
    // attempts.
    constexpr std::size_t n = std::size_t{32} << 20; // doubles, 256 MiB
    constexpr long long slack = 8ll << 20;
    bool matched = false;
    long long booked = 0, taken = 0;
    for (int attempt = 0; attempt < 3 && !matched; ++attempt) {
        CAPTURE(attempt);
        gpu_region_scratch_trim(0);
        const long long free0 = static_cast<long long>(gpu_free_vram_bytes());
        const std::size_t book0 = mem_ledger_total(MemKind::Device).now;
        gpu_region_scratch_slot(n, 0);
        CHECK(mem_ledger_get(MemTag::RegionScratch, MemKind::Device).now >= n * sizeof(double));
        GpuBondCtx ctx;
        ctx.set_mem_tag(MemTag::Stash);
        ctx.alloc_resident(n);
        CHECK(mem_ledger_get(MemTag::Stash, MemKind::Device).now == n * sizeof(double));
        booked = static_cast<long long>(mem_ledger_total(MemKind::Device).now - book0);
        taken = free0 - static_cast<long long>(gpu_free_vram_bytes());
        matched = taken + slack >= booked && taken <= booked + slack;
        ctx.release_buffer();
        gpu_region_scratch_trim(0);
        CHECK(mem_ledger_get(MemTag::Stash, MemKind::Device).now == 0);
        CHECK(mem_ledger_get(MemTag::RegionScratch, MemKind::Device).now == 0);
        CHECK(mem_ledger_total(MemKind::Device).now == book0);
    }
    INFO("booked " << (booked >> 20) << " MiB, the device reports " << (taken >> 20) << " MiB taken");
    CHECK(matched);
}
