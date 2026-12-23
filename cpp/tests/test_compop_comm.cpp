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

// The engine's communicators (comm/mpi.hpp): MPI_COMM_WORLD and MPI_COMM_SELF are used as they are;
// a communicator the caller makes is duplicated, and the duplicate, the communicators split from it
// and their state live until the caller frees theirs. A communicator that MPI then gives the freed
// one's handle gets a state of its own. On any number of ranks: every rank runs the cases in the
// order of the source, so that they reach the same collectives. test_compop_comm_finalize.cpp has
// the communicators left to MPI_Finalize.

#include <optional>
#include <stdexcept>

#include <catch2/catch_test_macros.hpp>

#include "compop/comm/mpi.hpp"
#include "compop/comm/mpi_layer.hpp"

using namespace compop;

namespace {

// The sum of 1 over the ranks of c.
double ranks_of(const Comm& c) {
    double one = 1.0;
    compop_allreduce_sum(&one, 1, c);
    return one;
}

} // namespace

TEST_CASE("MPI_COMM_WORLD and MPI_COMM_SELF are used as they are") {
    const MpiLayer& mpi = compop_linked_mpi_layer();
    const Comm& world = compop_mpi_open(std::nullopt);
    CHECK(world.handle == mpi.world());
    CHECK(compop_mpi_open(mpi.world()).id == world.id);
    const Comm& self = compop_mpi_open(mpi.self());
    CHECK(self.handle == mpi.self());
    CHECK(self.size == 1);
    CHECK(self.id == compop_mpi_self().id);
}

TEST_CASE("a communicator of the caller runs on a duplicate that is freed with it") {
    const MpiLayer& mpi = compop_linked_mpi_layer();
    const Comm& world = compop_mpi_open(std::nullopt);
    const MpiComm user = mpi.dup(mpi.world());
    const Comm a = compop_mpi_open(user);
    CHECK(a.handle != user);
    CHECK(a.rank == world.rank);
    CHECK(a.size == world.size);
    CHECK(a.id != world.id);
    // the caller's communicator opens the same duplicate again, and the duplicate stands for itself
    CHECK(compop_mpi_open(user).id == a.id);
    CHECK(compop_mpi_open(a.handle).id == a.id);
    CHECK(ranks_of(a) == a.size);
    const Comm child = a.split(0, a.rank);
    CHECK(child.size == a.size);
    CHECK(ranks_of(child) == child.size);
    compop_mpi_set(user);
    CHECK(compop_mpi().id == a.id);

    // The caller frees theirs: the engine frees its own, collectively, on every rank alike, and the
    // process's communicator is MPI_COMM_WORLD again.
    mpi.comm_free(user);
    CHECK_THROWS_AS(CommScope(a), std::runtime_error);
    CHECK_THROWS_AS(CommScope(child), std::runtime_error);
    CHECK_THROWS_AS(compop_mpi_open(a.id), std::runtime_error);
    CHECK(compop_mpi().id == world.id);
}

TEST_CASE("a new communicator has a state of its own on a freed handle too") {
    const MpiLayer& mpi = compop_linked_mpi_layer();
    const Comm& world = compop_mpi_open(std::nullopt);
    const MpiComm user = mpi.dup(mpi.world());
    const Comm a = compop_mpi_open(user);
    const Comm child = a.split(0, a.rank);
    mpi.comm_free(user);

    for (int i = 0; i < 4; ++i) {
        const MpiComm again = mpi.dup(mpi.world());
        const bool reused = again == user || again == a.handle; // up to MPI
        CAPTURE(i, reused);
        const Comm& b = compop_mpi_open(again);
        CHECK(b.id != a.id);
        CHECK(b.id != child.id);
        CHECK(b.handle != again);
        CHECK(b.rank == world.rank);
        CHECK(b.size == world.size);
        CHECK(ranks_of(b) == b.size);
        {
            const CommScope scope(b);
            CHECK(compop_mpi().id == b.id);
        }
        CHECK(compop_mpi_open(b.id).id == b.id);
        CHECK_THROWS_AS(compop_mpi_open(a.id), std::runtime_error);
        mpi.comm_free(again);
    }
}
