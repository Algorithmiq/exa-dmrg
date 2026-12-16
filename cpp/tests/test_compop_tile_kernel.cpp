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

// Gate: the tile kernel of the fused matvec stages on random blocks reproduces the host's sums (sides past 64,
// either orientation of either operand, several products and additions, overwriting and adding), and two runs give
// the same bits. Skips itself without a CUDA device.

#include "compop/backend/tile_check.hpp"

#include <cstdio>

int main() {
    int failures = 0;
    const unsigned seeds[] = {1u, 2u, 3u};
    for (const unsigned seed : seeds) {
        const compop::TileCheck r = compop::tile_kernel_check(seed);
        if (!r.ran) {
            std::printf("SKIP: test_compop_tile_kernel (no CUDA device)\n");
            return 0;
        }
        const bool ok = r.max_rel < 1e-13 && r.same_bits && r.tiles > 0;
        std::printf("  %s  seed %u: %d tiles, largest relative error %.2e, two runs the same bits %s\n",
                    ok ? "ok  " : "FAIL",
                    seed,
                    r.tiles,
                    r.max_rel,
                    r.same_bits ? "yes" : "no");
        failures += ok ? 0 : 1;
    }
    return failures ? 1 : 0;
}
