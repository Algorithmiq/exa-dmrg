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
// output in exactly one slab, a rank's outputs one run per slab, and no slab above ⌈nout/nj⌉ also when
// the ranks own fewer outputs than there are slabs.
#include <algorithm>
#include <cstdint>
#include <vector>

#include "compop/algebra/pq_slab_split.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {
std::vector<int> owner_offsets(const std::vector<int>& counts) {
    std::vector<int> olo(1, 0);
    for (int n : counts)
        olo.push_back(olo.back() + n);
    return olo;
}

// The largest slab, after checking the split: a partition of [0, nout), ascending per slab, every
// rank's outputs in a slab consecutive.
long checked_max(const std::vector<int>& olo, long nj) {
    const std::vector<std::vector<int>> outs = pq_slab_outputs(olo, nj);
    CHECK(static_cast<long>(outs.size()) == nj);
    const int nout = olo.back();
    std::vector<int> seen(static_cast<std::size_t>(nout), 0);
    long most = 0;
    for (const std::vector<int>& s : outs) {
        most = std::max<long>(most, static_cast<long>(s.size()));
        CHECK(std::is_sorted(s.begin(), s.end()));
        for (std::size_t k = 0; k < s.size(); ++k) {
            CHECK(s[k] >= 0 && s[k] < nout);
            ++seen[static_cast<std::size_t>(s[k])];
            if (k > 0) { // same owner as the previous output: the next key
                const auto own = [&](int key) { return std::upper_bound(olo.begin(), olo.end(), key) - olo.begin(); };
                if (own(s[k]) == own(s[k - 1]))
                    CHECK(s[k] == s[k - 1] + 1);
            }
        }
    }
    CHECK(std::all_of(seen.begin(), seen.end(), [](int c) { return c == 1; }));
    return most;
}

long ceil_div(long a, long b) {
    return (a + b - 1) / b;
}
} // namespace

int main() {
    // equal shares: every slab holds ⌈nout/nj⌉ outputs at most, also with fewer outputs per rank than
    // slabs (512 ranks of 5 or 1 outputs, the case where all ranks used to fill the same slabs)
    for (const int np : {1, 4, 64, 128, 256, 512})
        for (const int n : {1, 5, 10, 42})
            for (const long nj : {1L, 3L, 20L, 100L, 1000L}) {
                const std::vector<int> olo = owner_offsets(std::vector<int>(static_cast<std::size_t>(np), n));
                const long nout = olo.back();
                if (nj > nout)
                    continue;
                CHECK(checked_max(olo, nj) <= ceil_div(nout, nj));
            }

    // unequal shares, ranks without outputs among them: the same bound
    std::uint32_t r = 12345;
    std::vector<int> counts(512);
    for (int& c : counts) {
        r = r * 1103515245u + 12345u;
        c = static_cast<int>((r >> 16) % 13); // 0..12
    }
    const std::vector<int> olo = owner_offsets(counts);
    for (const long nj : {1L, 3L, 20L, 100L, 1000L})
        CHECK(checked_max(olo, nj) <= ceil_div(olo.back(), nj));

    // one slab per output at most: each slab one output
    const std::vector<int> one = owner_offsets(std::vector<int>(512, 1));
    CHECK(checked_max(one, 512) == 1);

    return dmrg_test::summary();
}
