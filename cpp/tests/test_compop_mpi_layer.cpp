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

// The MPI layer of a source build (compop/comm/mpi_layer.hpp) on any number of ranks: allreduce,
// and reduce at the root, run in place on a buffer passed as both send and receive buffer;
// reduce_scatter_block and allgather refuse one.

#include "compop/comm/mpi.hpp"
#include "compop/comm/mpi_layer.hpp"

#include <stdexcept>
#include <vector>

#include "test_util.hpp"

namespace {

using compop::MpiOp;
using compop::MpiType;

template <typename Call>
bool refuses(Call call) {
    try {
        call();
    }
    catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

} // namespace

int main() {
    const compop::Comm& comm = compop::compop_mpi();
    const compop::MpiLayer& mpi = compop::compop_linked_mpi_layer();
    const int n = comm.size;
    const int r = comm.rank;
    const int total = n * (n + 1) / 2;

    std::vector<double> v{r + 1.0, 2.0 * (r + 1)};
    mpi.allreduce(v.data(), v.data(), 2, MpiType::Double, MpiOp::Sum, comm.handle);
    CHECK(v[0] == total);
    CHECK(v[1] == 2.0 * total);

    const int mine = r + 1;
    int sum = 0;
    mpi.allreduce(&mine, &sum, 1, MpiType::Int, MpiOp::Sum, comm.handle);
    CHECK(sum == total);
    CHECK(mine == r + 1);

    // in place at the root; the other ranks only send
    double w = r + 1.0;
    mpi.reduce(&w, comm.root() ? &w : nullptr, 1, MpiType::Double, MpiOp::Sum, 0, comm.handle);
    if (comm.root())
        CHECK(w == total);

    // one buffer passed as both on every rank: in place at the root, only sent by the others
    double x = r + 1.0;
    mpi.reduce(&x, &x, 1, MpiType::Double, MpiOp::Sum, 0, comm.handle);
    CHECK(x == (comm.root() ? total : r + 1.0));

    std::vector<int> all(static_cast<std::size_t>(n), -1);
    const int tag = 10 + r;
    mpi.allgather(&tag, all.data(), 1, MpiType::Int, comm.handle);
    for (int i = 0; i < n; ++i)
        CHECK(all[static_cast<std::size_t>(i)] == 10 + i);

    // rank i's block is i + 1 on every rank, so its sum is n (i + 1)
    std::vector<double> blocks(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        blocks[static_cast<std::size_t>(i)] = i + 1.0;
    double got = 0.0;
    mpi.reduce_scatter_block(blocks.data(), &got, 1, MpiType::Double, MpiOp::Sum, comm.handle);
    CHECK(got == n * (r + 1.0));

    // refused on every rank alike, before any MPI call, so no rank is left waiting
    CHECK(refuses([&] { mpi.allgather(all.data(), all.data(), 1, MpiType::Int, comm.handle); }));
    CHECK(refuses(
        [&] { mpi.reduce_scatter_block(blocks.data(), blocks.data(), 1, MpiType::Double, MpiOp::Sum, comm.handle); }));

    return dmrg_test::summary();
}
