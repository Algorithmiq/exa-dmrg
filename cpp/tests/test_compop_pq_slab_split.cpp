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

// The split of a P/Q forming group's outputs over the slabs of an entry too large for one slab: every
// output in exactly one slab, a rank's outputs one run per slab and spread over the slabs, and no slab
// above ⌈nout/nj⌉ outputs or its memory budget, also when the ranks own fewer outputs than there are slabs.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "compop/algebra/pq_slab_split.hpp"

using namespace compop;

namespace {
using Split = std::vector<std::vector<int>>;

std::vector<int> owner_offsets(const std::vector<int>& counts) {
    std::vector<int> olo(1, 0);
    for (const int n : counts)
        olo.push_back(olo.back() + n);
    return olo;
}

std::vector<int> equal_shares(int np, int n) {
    return owner_offsets(std::vector<int>(static_cast<std::size_t>(np), n));
}

// 0 to 12 outputs per rank.
std::vector<int> unequal_shares(int np) {
    std::uint32_t r = 12345;
    std::vector<int> counts(static_cast<std::size_t>(np));
    for (int& c : counts) {
        r = (r * 1103515245U) + 12345U;
        c = static_cast<int>((r >> 16U) % 13U);
    }
    return owner_offsets(counts);
}

long ceil_div(long a, long b) {
    return (a + b - 1) / b;
}

long largest(const Split& outs) {
    long most = 0;
    for (const std::vector<int>& s : outs)
        most = std::max<long>(most, std::ssize(s));
    return most;
}

// Every output in exactly one slab, ascending within it.
void check_partition(const Split& outs, int nout) {
    std::vector<int> seen(static_cast<std::size_t>(nout), 0);
    bool ascending = true;
    for (const std::vector<int>& s : outs) {
        ascending = ascending && std::ranges::is_sorted(s);
        for (const int k : s)
            ++seen.at(static_cast<std::size_t>(k));
    }
    CHECK(ascending);
    CHECK(std::ranges::all_of(seen, [](int c) { return c == 1; }));
}

// Rank [lo, hi)'s outputs: consecutive in every slab, and its counts per slab at most 2 apart.
// One check per rank, not per slab: a CHECK of Catch2 costs much more than the comparison.
void check_rank(const Split& outs, int lo, int hi) {
    long least = hi - lo;
    long most = 0;
    bool consecutive = true;
    for (const std::vector<int>& s : outs) {
        const auto a = std::ranges::lower_bound(s, lo);
        const auto b = std::ranges::lower_bound(s, hi);
        const long n = b - a;
        consecutive = consecutive && (n == 0 || *(b - 1) - *a == n - 1);
        least = std::min(least, n);
        most = std::max(most, n);
    }
    CAPTURE(lo, hi);
    CHECK(consecutive);
    CHECK(most - least <= 2);
}

void check_split(const std::vector<int>& olo, long nj) {
    const Split outs = pq_slab_outputs(olo, nj);
    CHECK(std::ssize(outs) == nj);
    CHECK(largest(outs) <= ceil_div(olo.back(), nj));
    check_partition(outs, olo.back());
    for (std::size_t q = 0; q + 1 < olo.size(); ++q)
        check_rank(outs, olo[q], olo[q + 1]);
}

// The slabs of an entry of `size` doubles per output under a budget: none empty, none over the budget
// by a whole output.
void check_budget(const std::vector<int>& olo, long size, long b_out) {
    const long nout = olo.back();
    const long nj = pq_slab_count(nout, size, b_out);
    CAPTURE(nout, size, b_out);
    CHECK(nj >= 1);
    CHECK(nj <= nout);
    const Split outs = pq_slab_outputs(olo, nj);
    CHECK(largest(outs) * size < b_out + size);
    CHECK(std::ranges::none_of(outs, [](const std::vector<int>& s) { return s.empty(); }));
}
} // namespace

// more slabs than outputs leave slabs empty
TEST_CASE("equal shares of the ranks spread evenly over the slabs") {
    const int np = GENERATE(1, 4, 64, 128, 256, 512);
    const int n = GENERATE(1, 5, 10, 42);
    const long nj = GENERATE(1L, 3L, 20L, 100L, 1000L);
    CAPTURE(np, n, nj);
    check_split(equal_shares(np, n), nj);
}

TEST_CASE("unequal shares of the ranks spread evenly over the slabs") {
    const long nj = GENERATE(1L, 3L, 20L, 100L, 1000L);
    CAPTURE(nj);
    check_split(unequal_shares(512), nj);
}

TEST_CASE("the slabs of an entry stay within the memory budget") {
    // 512 ranks of 5 outputs: the entry needs 1 to 100 times the budget of a slab, then more than the
    // budget for a single output
    const long size = 1000;
    const bool equal = GENERATE(true, false);
    CAPTURE(equal);
    const std::vector<int> olo = equal ? equal_shares(512, 5) : unequal_shares(512);
    const long all = olo.back() * size;
    for (const long times : {1, 2, 20, 100})
        check_budget(olo, size, all / times);
    check_budget(olo, size, size);
    check_budget(olo, size, size / 3);
    CHECK(pq_slab_count(olo.back(), size, size / 3) == olo.back());
}
