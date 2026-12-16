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

// The tile kernel of the fused matvec stages checked on random blocks against the host's sums, for the tests
// (cpp/tests/test_compop_tile_kernel.cpp). Private to the engine.
#pragma once

namespace compop {

// The check's result: whether it ran (false without a device), the largest error of an element against the host's
// sum relative to the sum of the magnitudes of its terms, whether two runs give the same bits, and the tiles.
struct TileCheck {
    bool ran = false;
    double max_rel = 0.0;
    bool same_bits = false;
    int tiles = 0;
};

// Random blocks (sides 1 to 300, depths 1 to 40, either orientation of either operand, up to four products and two
// additions, overwriting or adding) through the tile kernel, twice.
TileCheck tile_kernel_check(unsigned seed);

} // namespace compop
