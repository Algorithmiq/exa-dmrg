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

// MPI_Finalize frees the engine's communicators that are left (comm/mpi.hpp): the duplicate of one
// that the caller never frees, and those split from it or from MPI_COMM_WORLD. On any number of
// ranks. Each case ends MPI, so it needs a process of its own: ctest gives it one, and the multi-rank
// gates run one case by its name.

#include <initializer_list>
#include <optional>
#include <stdexcept>

#include <catch2/catch_test_macros.hpp>

#include "compop/comm/mpi.hpp"
#include "compop/comm/mpi_layer.hpp"

using namespace compop;

namespace {

// A communicator of the caller that nobody frees. Open MPI loses its attributes at MPI_Finalize:
// lsan.supp names this function.
MpiComm dup_never_freed(const MpiLayer& mpi) {
    return mpi.dup(mpi.world());
}

// The sum of 1 over the ranks of c.
double ranks_of(const Comm& c) {
    double one = 1.0;
    compop_allreduce_sum(&one, 1, c);
    return one;
}

// Ends MPI, which must free these communicators of the engine.
void check_freed_at_finalize(std::initializer_list<Comm> comms) {
    compop_linked_mpi_layer().finalize();
    for (const Comm& c : comms) {
        CAPTURE(c.id);
        CHECK_THROWS_AS(CommScope(c), std::runtime_error);
    }
}

} // namespace

TEST_CASE("MPI_Finalize frees the duplicate of a communicator left to it") {
    const Comm& world = compop_mpi_open(std::nullopt);
    const MpiComm left = dup_never_freed(compop_linked_mpi_layer());
    const Comm kept = compop_mpi_open(left);
    const Comm child = kept.split(world.rank % 2, world.rank);
    CHECK(ranks_of(child) == child.size);
    check_freed_at_finalize({kept, child});
}

TEST_CASE("MPI_Finalize frees a split of MPI_COMM_WORLD") {
    // the process opens no other communicator
    const Comm& world = compop_mpi_open(std::nullopt);
    const Comm half = world.split(world.rank % 2, world.rank);
    CHECK(ranks_of(half) == half.size);
    check_freed_at_finalize({half});
}
