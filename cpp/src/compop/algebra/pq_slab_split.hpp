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

// The split of a P/Q forming group's outputs over the slabs of one source entry that does not fit one
// slab. Not installed — private to src/compop.
#pragma once

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

namespace compop {

// The slabs of an entry of `size` doubles per output, for nout outputs and a budget of b_out doubles per
// slab: as many as the budget asks for, at most one per output. Split evenly, a slab stays below
// b_out + size doubles.
inline long pq_slab_count(long nout, long size, long b_out) {
    return std::min(nout, (nout * size + b_out - 1) / b_out);
}

// The outputs of each of nj slabs, ascending. Rank q owns the owner-ordered outputs [olo[q], olo[q + 1]).
// Every output is placed at the middle of its share of its rank, (i + 1/2)/n for the i-th of n, the
// outputs are ordered by that place (ties by output) and the order is cut into nj equal runs: a slab
// holds at most ⌈nout/nj⌉ outputs, every rank's outputs are spread over the slabs, and its outputs in a
// slab are consecutive. A cut of the owner order itself would keep the same bound, but give each slab
// to a few owners, which would then receive all of it.
inline std::vector<std::vector<int>> pq_slab_outputs(const std::vector<int>& olo, long nj) {
    const long nout = olo.back();
    std::vector<double> place(static_cast<std::size_t>(nout));
    for (std::size_t q = 0; q + 1 < olo.size(); ++q) {
        const long a = olo[q];
        const long n = olo[q + 1] - a;
        for (long i = 0; i < n; ++i)
            place[static_cast<std::size_t>(a + i)] = (static_cast<double>(i) + 0.5) / static_cast<double>(n);
    }
    std::vector<int> order(static_cast<std::size_t>(nout));
    std::iota(order.begin(), order.end(), 0);
    std::ranges::stable_sort(order, {}, [&](int k) { return place[static_cast<std::size_t>(k)]; });
    std::vector<std::vector<int>> outs(static_cast<std::size_t>(nj));
    for (long j = 0; j < nj; ++j) {
        std::vector<int>& s = outs[static_cast<std::size_t>(j)];
        s.assign(order.begin() + nout * j / nj, order.begin() + nout * (j + 1) / nj);
        std::ranges::sort(s);
    }
    return outs;
}

} // namespace compop
