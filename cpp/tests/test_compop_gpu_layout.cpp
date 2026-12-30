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
// Needs no device and no second rank: tests/no_gpu_mpi.py runs the setup above one rank.

#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/comm/gpu_layout.hpp"
#include "compop/comm/mpi.hpp"
#include "test_support.hpp"

using namespace compop;

namespace {
bool has(const std::string& s, const std::string& part) {
    return s.find(part) != std::string::npos;
}
const std::string a = "0000:1a:00.0", b = "0000:1b:00.0";
} // namespace

TEST_CASE("a rank takes its index on its node when the caller chose no device") {
    // one rank: the runtime default
    CHECK(local_gpu_device(1, 0, 4) == -1);
    // the whole node visible: the rank's index on its node
    CHECK(local_gpu_device(4, 3, 4) == 3);
    // the second node: its own index there, not the global rank
    CHECK(local_gpu_device(8, 1, 4) == 1);
    // one visible card (a launcher mask): ordinal 0
    CHECK(local_gpu_device(2, 1, 1) == 0);
    // one visible card, first rank on the node
    CHECK(local_gpu_device(2, 0, 1) == 0);
    // no visible device: the index, which the check then names
    CHECK(local_gpu_device(2, 1, 0) == 1);
}

TEST_CASE("the layout faults name the ranks that share or cannot name a card") {
    // a clean two-rank node
    CHECK(gpu_layout_fault({{0, 0, 2, a}, {1, 1, 2, b}}).empty());
    // an ordinal past the visible set
    CHECK(gpu_layout_fault({{0, 0, 1, a}, {1, 1, 1, ""}}) == "rank 1 resolved gpu_device=1 with 1 device(s) visible");
    // two ranks on one card
    CHECK(gpu_layout_fault({{0, 0, 2, a}, {1, 0, 2, a}}) == "GPU " + a + " is held by ranks [0, 1]");
    // a shared card among masked ranks: ordinal 0 on both ranks, as under a mask, and still one card
    CHECK(gpu_layout_fault({{4, 0, 1, a}, {5, 0, 1, a}, {6, 0, 1, b}}) == "GPU " + a + " is held by ranks [4, 5]");
    {
        // unresolved devices are a fault, not a clean node
        const std::string f = gpu_layout_fault({{0, -1, 2, ""}, {1, -1, 2, ""}});
        CAPTURE(f);
        CHECK(has(f, "rank 0 could not name its card (gpu_device=-1, 2 device(s) visible)"));
        CHECK(has(f, "rank 1 could not name its card"));
    }
    {
        // a driver reporting no devices
        const std::string f = gpu_layout_fault({{0, 0, 0, ""}, {1, 1, 0, ""}});
        CAPTURE(f);
        CHECK(has(f, "rank 0 could not name its card"));
        CHECK(has(f, "rank 1 could not name its card"));
    }
    // a lone rank cannot share a card
    CHECK(gpu_layout_fault({{0, -1, 0, ""}}).empty());
}

TEST_CASE("the layout message names the fault and the node and the remedy") {
    const std::string m = gpu_layout_message("GPU " + a + " is held by ranks [0, 1]", 2);
    CAPTURE(m);
    CHECK(has(m, "one GPU per rank is required, and this launch does not provide it: GPU " + a));
    CHECK(has(m, "with 2 rank(s) on this node."));
    CHECK(has(m, "hang rather than merely run slowly"));
    CHECK(has(m, "set gpu_device explicitly"));
    // a clean node in a broken launch points to the other node
    CHECK(has(gpu_layout_message("", 4), "another node in this launch shares a card"));
}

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
}
