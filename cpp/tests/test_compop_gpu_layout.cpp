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

// One GPU per rank (comm/gpu_layout.hpp): the device a rank takes when the caller chose none, and
// the classification behind the check that every rank holds its own card. Every fault below is a
// launch that runs and hangs, so a fault missed here costs an allocation with no diagnosis.
<<<<<<< HEAD
// Needs no device and no second rank.
// Usage: test_compop_gpu_layout
#include <cstdio>
#include <string>
#include <vector>

=======
// Needs no device and no second rank: tests/no_gpu_mpi.py runs the setup above one rank.

#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "compop/backend/gpu_runtime.hpp"
>>>>>>> 8ec42c0 (fix(compop): 🐛 multi-rank runs on nodes without GPUs fall back to the CPU instead of stopping (#188))
#include "compop/comm/gpu_layout.hpp"
#include "compop/comm/mpi.hpp"

using namespace compop;

namespace {
int failures = 0;
void gate(bool ok, const std::string& what) {
    std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok)
        ++failures;
}
bool has(const std::string& s, const std::string& part) {
    return s.find(part) != std::string::npos;
}
} // namespace

int main() {
    std::printf("[gpu_layout] the device a rank takes\n");
    gate(local_gpu_device(1, 0, 4) == -1, "one rank: the runtime default");
    gate(local_gpu_device(4, 3, 4) == 3, "the whole node visible: the rank's index on its node");
    gate(local_gpu_device(8, 1, 4) == 1, "the second node: its own index there, not the global rank");
    gate(local_gpu_device(2, 1, 1) == 0, "one visible card (a launcher mask): ordinal 0");
    gate(local_gpu_device(2, 0, 1) == 0, "one visible card, first rank on the node");
    gate(local_gpu_device(2, 1, 0) == 1, "no visible device: the index, which the check then names");

    std::printf("[gpu_layout] faults\n");
    const std::string a = "0000:1a:00.0", b = "0000:1b:00.0";
    gate(gpu_layout_fault({{0, 0, 2, a}, {1, 1, 2, b}}).empty(), "a clean two-rank node");
    {
        const std::string f = gpu_layout_fault({{0, 0, 1, a}, {1, 1, 1, ""}});
        gate(f == "rank 1 resolved gpu_device=1 with 1 device(s) visible", "an ordinal past the visible set: " + f);
    }
    {
        const std::string f = gpu_layout_fault({{0, 0, 2, a}, {1, 0, 2, a}});
        gate(f == "GPU " + a + " is held by ranks [0, 1]", "two ranks on one card: " + f);
    }
    {
        // Ordinal 0 on both ranks, as under a mask, and still one card.
        const std::string f = gpu_layout_fault({{4, 0, 1, a}, {5, 0, 1, a}, {6, 0, 1, b}});
        gate(f == "GPU " + a + " is held by ranks [4, 5]", "a shared card among masked ranks: " + f);
    }
    {
        const std::string f = gpu_layout_fault({{0, -1, 2, ""}, {1, -1, 2, ""}});
        gate(has(f, "rank 0 could not name its card (gpu_device=-1, 2 device(s) visible)")
                 && has(f, "rank 1 could not name its card"),
             "unresolved devices are a fault, not a clean node: " + f);
    }
    {
        const std::string f = gpu_layout_fault({{0, 0, 0, ""}, {1, 1, 0, ""}});
        gate(has(f, "rank 0 could not name its card") && has(f, "rank 1 could not name its card"),
             "a driver reporting no devices: " + f);
    }
    gate(gpu_layout_fault({{0, -1, 0, ""}}).empty(), "a lone rank cannot share a card");

    std::printf("[gpu_layout] the message\n");
    const std::string m = gpu_layout_message("GPU " + a + " is held by ranks [0, 1]", 2);
    gate(has(m, "one GPU per rank is required, and this launch does not provide it: GPU " + a)
             && has(m, "with 2 rank(s) on this node.") && has(m, "hang rather than merely run slowly")
             && has(m, "set gpu_device explicitly"),
         "names the fault, the node and the remedy");
    gate(has(gpu_layout_message("", 4), "another node in this launch shares a card"),
         "a clean node in a broken launch points to the other node");

<<<<<<< HEAD
    std::printf("[gpu_layout] one rank\n");
    if (compop_mpi().size == 1) {
        gate(compop_local_gpu_device() == -1, "compop_local_gpu_device at one rank: the runtime default");
        compop_check_one_gpu_per_rank(0, true); // no-op at one rank
        gate(true, "compop_check_one_gpu_per_rank at one rank is a no-op");
    }

    std::printf(failures ? "FAIL (%d)\n" : "OK\n", failures);
    return failures ? 1 : 0;
=======
TEST_CASE("the setup of a run without a card") {
    if (compop_mpi().size != 1)
        EXA_DMRG_SKIP("needs one rank");
    if (gpu_available())
        EXA_DMRG_SKIP("a card is visible");
    CHECK(compop_gpu_setup(3, false, true) == -1); // a run on the host does not select the index it was given
    CHECK(compop_gpu_setup(3, true, true) == -1);  // a run on the GPU does not select the index it was given
}

TEST_CASE("at one rank the local device is the runtime default and the check is a no-op") {
    if (compop_mpi().size != 1)
        EXA_DMRG_SKIP("needs one rank");
    CHECK(compop_local_gpu_device() == -1);
    CHECK_NOTHROW(compop_check_one_gpu_per_rank(0, true));
>>>>>>> 8ec42c0 (fix(compop): 🐛 multi-rank runs on nodes without GPUs fall back to the CPU instead of stopping (#188))
}
