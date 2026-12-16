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

#include "compop/backend/tile_check.hpp"

#include "compop/backend/gpu/port.hpp"
#include "compop/backend/gpu/tile_kernel.cuh"
#include "compop/backend/gpu_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace compop {

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("tile_kernel_check: ") + what + ": " + cudaGetErrorString(e));
}

// A product or an addition with its operands as offsets into the operand pool.
struct HostProd {
    long a = 0, b = 0;
    double alpha = 0.0;
    int lda = 0, ldb = 0, ta = 0, tb = 0, k = 0;
};
struct HostBlock {
    long c = 0;
    int m = 0, n = 0, ldc = 0, beta = 0;
    std::vector<HostProd> prods, adds;
};

} // namespace

TileCheck tile_kernel_check(unsigned seed) {
    TileCheck out;
    if (!gpu_available())
        return out;
    std::mt19937_64 rng(seed);
    const auto uni = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    std::uniform_real_distribution<double> val(-1.0, 1.0);
    const int sides[] = {1, 7, 31, 33, 64, 65, 96, 97, 100, 128, 129, 160, 200, 300};
    std::vector<double> pool;
    const auto alloc = [&](long n) {
        const long off = static_cast<long>(pool.size());
        for (long i = 0; i < n; ++i)
            pool.push_back(val(rng));
        return off;
    };
    std::vector<HostBlock> blocks(48);
    long csize = 0;
    for (HostBlock& b : blocks) {
        b.m = sides[uni(0, 13)];
        b.n = sides[uni(0, 13)];
        b.ldc = b.n + uni(0, 3);
        b.beta = uni(0, 1);
        b.c = csize;
        csize += static_cast<long>(b.m) * b.ldc;
        for (int p = uni(1, 4); p > 0; --p) {
            HostProd x;
            x.k = uni(1, 40);
            x.ta = uni(0, 1);
            x.tb = uni(0, 1);
            const int ar = x.ta ? x.k : b.m, ac = x.ta ? b.m : x.k; // A stored ar × ac
            const int br = x.tb ? b.n : x.k, bc = x.tb ? x.k : b.n; // B stored br × bc
            x.lda = ac + uni(0, 2);
            x.ldb = bc + uni(0, 2);
            x.a = alloc(static_cast<long>(ar) * x.lda);
            x.b = alloc(static_cast<long>(br) * x.ldb);
            x.alpha = val(rng);
            b.prods.push_back(x);
        }
        for (int p = uni(0, 2); p > 0; --p) {
            HostProd x;
            x.ldb = b.n + uni(0, 2);
            x.b = alloc(static_cast<long>(b.m) * x.ldb);
            x.alpha = val(rng);
            b.adds.push_back(x);
        }
    }
    std::vector<double> c0(static_cast<std::size_t>(csize));
    for (double& v : c0)
        v = val(rng);

    // the host's sums and the magnitudes of their terms
    std::vector<double> ref(c0.size(), 0.0), mag(c0.size(), 0.0);
    for (const HostBlock& b : blocks)
        for (int i = 0; i < b.m; ++i)
            for (int j = 0; j < b.n; ++j) {
                const std::size_t o = static_cast<std::size_t>(b.c + static_cast<long>(i) * b.ldc + j);
                double s = b.beta ? c0[o] : 0.0, m = std::abs(s);
                for (const HostProd& x : b.prods)
                    for (int k = 0; k < x.k; ++k) {
                        const double a = pool[static_cast<std::size_t>(
                            x.a + (x.ta ? static_cast<long>(k) * x.lda + i : static_cast<long>(i) * x.lda + k))];
                        const double v = pool[static_cast<std::size_t>(
                            x.b + (x.tb ? static_cast<long>(j) * x.ldb + k : static_cast<long>(k) * x.ldb + j))];
                        s += x.alpha * a * v;
                        m += std::abs(x.alpha * a * v);
                    }
                for (const HostProd& x : b.adds) {
                    const double v = pool[static_cast<std::size_t>(x.b + static_cast<long>(i) * x.ldb + j)];
                    s += x.alpha * v;
                    m += std::abs(x.alpha * v);
                }
                ref[o] = s;
                mag[o] = m;
            }

    double *d_pool = nullptr, *d_c = nullptr;
    ck(cudaMalloc(&d_pool, pool.size() * sizeof(double)), "malloc operands");
    ck(cudaMalloc(&d_c, c0.size() * sizeof(double)), "malloc C");
    ck(cudaMemcpy(d_pool, pool.data(), pool.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D operands");
    std::vector<tile::Tile> tiles;
    std::vector<tile::Prod> prods;
    for (const HostBlock& b : blocks) {
        std::vector<tile::Prod> p, a;
        for (const HostProd& x : b.prods)
            p.push_back({d_pool + x.a, d_pool + x.b, x.alpha, x.lda, x.ldb, x.ta, x.tb, x.k});
        for (const HostProd& x : b.adds)
            a.push_back({nullptr, d_pool + x.b, x.alpha, 0, x.ldb, 0, 0, 0});
        tile::add_block(tiles, prods, d_c + b.c, b.m, b.n, b.ldc, b.beta, p, a);
    }
    tile::order_tiles(tiles);
    out.tiles = static_cast<int>(tiles.size());
    tile::Tile* d_tiles = nullptr;
    tile::Prod* d_prods = nullptr;
    ck(cudaMalloc(&d_tiles, tiles.size() * sizeof(tile::Tile)), "malloc tiles");
    ck(cudaMalloc(&d_prods, prods.size() * sizeof(tile::Prod)), "malloc products");
    ck(cudaMemcpy(d_tiles, tiles.data(), tiles.size() * sizeof(tile::Tile), cudaMemcpyHostToDevice), "H2D tiles");
    ck(cudaMemcpy(d_prods, prods.data(), prods.size() * sizeof(tile::Prod), cudaMemcpyHostToDevice), "H2D products");
    std::vector<double> got[2];
    for (std::vector<double>& g : got) {
        ck(cudaMemcpy(d_c, c0.data(), c0.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D C");
        tile::launch(d_tiles, out.tiles, d_prods, cudaStream_t{0});
        ck(cudaGetLastError(), "tile kernel");
        ck(cudaDeviceSynchronize(), "tile kernel run");
        g.resize(c0.size());
        ck(cudaMemcpy(g.data(), d_c, g.size() * sizeof(double), cudaMemcpyDeviceToHost), "D2H C");
        for (const HostBlock& b : blocks)
            for (int i = 0; i < b.m; ++i)
                for (int j = 0; j < b.n; ++j) {
                    const std::size_t o = static_cast<std::size_t>(b.c + static_cast<long>(i) * b.ldc + j);
                    out.max_rel = std::max(out.max_rel, std::abs(g[o] - ref[o]) / std::max(mag[o], 1e-300));
                }
    }
    cudaFree(d_tiles);
    cudaFree(d_prods);
    out.same_bits = std::memcmp(got[0].data(), got[1].data(), got[0].size() * sizeof(double)) == 0;
    cudaFree(d_pool);
    cudaFree(d_c);
    out.ran = true;
    return out;
}

} // namespace compop
