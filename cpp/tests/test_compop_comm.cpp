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
// one's handle gets a state of its own. MPI_Finalize frees those that are left; with the argument
// `finalize`, in a process that only splits MPI_COMM_WORLD. On any number of ranks.

#include <cstdio>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "compop/comm/mpi.hpp"
#include "compop/comm/mpi_layer.hpp"

using namespace compop;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  FAIL: %s\n", what.c_str());
        ++g_failures;
    }
}

template <class F>
bool throws(F f) {
    try {
        f();
    }
    catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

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

// Ends the test: the failures of every rank before MPI_Finalize, then this rank's after it, on
// the communicators the engine must have freed by then.
int finish(const Comm& world, std::initializer_list<Comm> freed_at_finalize) {
    int failures = g_failures;
    compop_allreduce_max(failures, world);
    compop_linked_mpi_layer().finalize();
    for (const Comm& c : freed_at_finalize)
        check(throws([&] { const CommScope scope(c); }), "MPI_Finalize freed a communicator of the engine");
    if (g_failures > failures)
        failures = g_failures;
    if (world.root())
        std::printf("comm: %s\n", failures == 0 ? "passed" : "FAILED");
    return failures == 0 ? 0 : 1;
}

// A process that only splits MPI_COMM_WORLD: MPI_Finalize frees the split.
int world_split_only() {
    const Comm& world = compop_mpi_open(std::nullopt);
    const Comm half = world.split(world.rank % 2, world.rank);
    check(ranks_of(half) >= 1.0, "a split of MPI_COMM_WORLD");
    return finish(world, {half});
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string_view(argv[1]) == "finalize")
        return world_split_only();
    const MpiLayer& mpi = compop_linked_mpi_layer();
    const Comm& world = compop_mpi_open(std::nullopt);
    check(world.handle == mpi.world(), "MPI_COMM_WORLD is used as it is");
    check(compop_mpi_open(mpi.world()).id == world.id, "MPI_COMM_WORLD by its handle is the same communicator");
    const Comm& self = compop_mpi_open(mpi.self());
    check(self.handle == mpi.self() && self.size == 1 && self.id == compop_mpi_self().id,
          "MPI_COMM_SELF is used as it is");

    // A communicator of the caller: the engine runs on a duplicate.
    const MpiComm user = mpi.dup(mpi.world());
    const Comm a = compop_mpi_open(user);
    check(a.handle != user, "the engine duplicates the caller's communicator");
    check(a.rank == world.rank && a.size == world.size, "the duplicate has the caller's ranks");
    check(a.id != world.id, "the duplicate has an id of its own");
    check(compop_mpi_open(user).id == a.id, "the caller's communicator opens the same duplicate again");
    check(compop_mpi_open(a.handle).id == a.id, "the engine's communicator stands for itself");
    check(ranks_of(a) == a.size, "a collective on the duplicate");
    const Comm child = a.split(0, a.rank);
    check(child.size == a.size && ranks_of(child) == child.size, "a communicator split from the duplicate");
    compop_mpi_set(user);
    check(compop_mpi().id == a.id, "compop_mpi_set makes the duplicate the process's communicator");

    // The caller frees theirs: the engine frees its own, collectively, on every rank alike.
    mpi.comm_free(user);
    check(throws([&] { const CommScope scope(a); }), "a freed communicator opens no scope");
    check(throws([&] { const CommScope scope(child); }), "nor one split from it");
    check(throws([&] { compop_mpi_open(a.id); }), "nor opens for a run by its id");
    check(compop_mpi().id == world.id, "the process's communicator is MPI_COMM_WORLD again");

    // New communicators of the caller, which MPI may give the freed handles: each gets its own state.
    bool reused = false;
    for (int i = 0; i < 4; ++i) {
        const MpiComm again = mpi.dup(mpi.world());
        reused = reused || again == user || again == a.handle;
        const Comm& b = compop_mpi_open(again);
        check(b.id != a.id && b.id != child.id, "a new communicator gets a new id");
        check(b.handle != again, "and a duplicate of its own");
        check(b.rank == world.rank && b.size == world.size && ranks_of(b) == b.size,
              "and runs collectives on its ranks");
        {
            const CommScope scope(b);
            check(compop_mpi().id == b.id, "a scope on it");
        }
        check(compop_mpi_open(b.id).id == b.id, "it opens for a run by its id");
        check(throws([&] { compop_mpi_open(a.id); }), "the freed one's id stays freed");
        mpi.comm_free(again);
    }
    if (world.root())
        std::printf("MPI %s the freed handle\n", reused ? "reused" : "did not reuse");

    // One left to MPI_Finalize, which frees the engine's duplicate and its split.
    const MpiComm left = dup_never_freed(mpi);
    const Comm kept = compop_mpi_open(left);
    const Comm kept_child = kept.split(world.rank % 2, world.rank);
    check(ranks_of(kept_child) >= 1.0, "a split left to MPI_Finalize");
    return finish(world, {kept, kept_child});
}
