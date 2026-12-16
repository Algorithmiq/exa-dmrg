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

// The tile kernel of the fused matvec stages (the device executor's fused path and the replay's
// Fused issue). A stage is a list of output blocks, each the sum of its products alpha · op(A) ·
// op(B) (row-major) and of its weighted additions alpha · X. Every block is cut into tiles of 64 or
// 32 rows by 64 or 32 columns (32 where the rest of the block fits), and one thread block per tile
// sums the block's products in order, in registers, on FP64 tensor cores, adds the additions, and
// writes the tile once (overwriting or adding to it). A block's
// elements are summed in a fixed order whatever the launch order of the tiles, so the stage is
// reproducible bit for bit. Private to cpp/src/compop/backend/gpu.
#pragma once

#include "compop/backend/gpu/port.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace compop::tile {

// One tile: its place in C (ldc, the first row and column, its rows and columns), whether it adds to
// C (beta 1) or overwrites it, its products [lo, hi) and additions [ilo, ihi) of the product list,
// its work (Σ k over the products) for the launch order, and its shape: 0 for 64 × 64, 1 for
// 64 × 32, 2 for 32 × 64, 3 for 32 × 32.
struct Tile {
    double* c;
    long work;
    int ldc, m0, n0, mt, nt, beta, lo, hi, ilo, ihi, shape;
};

// A product alpha · op(A) · op(B) with A row-major (m × k, or k × m when ta) and B (k × n, or n × k
// when tb); an addition alpha · X with X = b, row-major with leading dimension ldb (a and k unused).
struct Prod {
    const double* a;
    const double* b;
    double alpha;
    int lda, ldb, ta, tb, k;
};

constexpr int kM = 64, kN = 64, kK = 16, kPad = 4, kLd = kM + kPad;

// The tiles of an m × n block: along each side 64 wide while more than 32 remain, then 32.
template <class F>
inline void for_each_tile(int m, int n, F&& f) {
    for (int m0 = 0; m0 < m; m0 += m - m0 > 32 ? 64 : 32)
        for (int n0 = 0; n0 < n; n0 += n - n0 > 32 ? 64 : 32) {
            const int tm = m - m0 > 32 ? 64 : 32, tn = n - n0 > 32 ? 64 : 32;
            f(m0, n0, std::min(tm, m - m0), std::min(tn, n - n0), (tm == 32 ? 2 : 0) + (tn == 32 ? 1 : 0));
        }
}

// D += A · B on FP64 tensor cores (m8n8k4): lane l holds A(l/4, l%4), B(l%4, l/4) and D(l/4, 2(l%4)+q).
__device__ inline void dmma(double (&d)[2], double a, double b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+d"(d[0]), "+d"(d[1])
                 : "d"(a), "d"(b));
#else
    // the same product without tensor cores: the fragments gathered through the warp
    const int lane = threadIdx.x & 31, r = lane >> 2, c0 = 2 * (lane & 3);
    for (int q = 0; q < 2; ++q)
        for (int k = 0; k < 4; ++k)
            d[q] += __shfl_sync(0xffffffffu, a, r * 4 + k) * __shfl_sync(0xffffffffu, b, (c0 + q) * 4 + k);
#endif
}

// 8 bytes from global to shared memory, asynchronously; zeros when !valid.
__device__ inline void cp_async8(double* dst, const double* src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(d), "l"(src), "r"(valid ? 8 : 0));
#else
    *dst = valid ? *src : 0.0;
#endif
}
__device__ inline void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ inline void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

// A thread's copies of one product's panel (R rows by BK of depth, 128 threads): R · BK / 128
// elements, j = 0.., from p + j · sj + step · sk, valid where its row bit j is set and its depth
// k0 + kof + kj · j lies inside the product; they land in shared memory at d + j · dj.
struct PanelPtr {
    const double* p;
    long sj, sk;
    unsigned mask;
    int kof, kj, d, dj;
};

// The copies of a row-major panel stored along the depth (rows × depth, ld) or across it (depth × rows).
template <int BK, int R>
__device__ inline PanelPtr panel_ptr(const double* base, int ld, bool depth_major, int r0, int rows, int tid) {
    PanelPtr q;
    if (!depth_major) {              // element (r, k) at base + (r0 + r) · ld + k: BK threads along k
        constexpr int rs = 128 / BK; // rows per pass
        const int kl = tid % BK, r = tid / BK;
        q.p = base + static_cast<long>(r0 + r) * ld + kl;
        q.sj = static_cast<long>(rs) * ld;
        q.sk = BK;
        q.mask = 0;
        for (int j = 0; j < R / rs; ++j)
            q.mask |= (r + rs * j < rows ? 1u : 0u) << j;
        q.kof = kl;
        q.kj = 0;
        q.d = kl * kLd + r;
        q.dj = rs;
    }
    else {                          // element (r, k) at base + k · ld + r0 + r: R threads along r
        constexpr int ks = 128 / R; // depth rows per pass
        const int rl = tid % R, kq = tid / R;
        q.p = base + static_cast<long>(kq) * ld + r0 + rl;
        q.sj = static_cast<long>(ks) * ld;
        q.sk = static_cast<long>(BK) * ld;
        q.mask = rl < rows ? 0xffffu : 0u;
        q.kof = kq;
        q.kj = ks;
        q.d = kq * kLd + rl;
        q.dj = ks * kLd;
    }
    return q;
}

// One thread block of 4 warps (2 × 2 of TM/2 × TN/2) per TM × TN tile: the tile's products as one
// sequence of BK-deep steps, the A and B panels of each step copied asynchronously into one of two
// shared buffers while the step before multiplies out of the other; a product's alpha scales its A
// fragments. Then the additions, and C = acc or C += acc.
template <int TM, int TN, int BK>
__device__ inline void tile_body(const Tile& t, const Prod* prods, double* smem, double* s_alpha, int* s_kmax) {
    constexpr int kSt = 2, kCa = TM * BK / 128, kCb = TN * BK / 128, kFi = TM / 16, kFj = TN / 16;
    double* As = smem;                  // [kSt][BK][kLd]: op(A)(m, k) at [k][m]
    double* Bs = smem + kSt * BK * kLd; // [kSt][BK][kLd]: op(B)(k, n) at [k][n]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp >> 1) * (TM / 2), wn = (warp & 1) * (TN / 2);
    double acc[kFi][kFj][2];
    for (int i = 0; i < kFi; ++i)
        for (int j = 0; j < kFj; ++j)
            acc[i][j][0] = acc[i][j][1] = 0.0;
    int steps = 0;
    for (int p = t.lo; p < t.hi; ++p)
        steps += (prods[p].k + BK - 1) / BK;
    if (steps > 0) {
        int lp = t.lo, lstep = 0, lk = 0;
        Prod lx = prods[lp];
        PanelPtr pa = panel_ptr<BK, TM>(lx.a, lx.lda, lx.ta != 0, t.m0, t.mt, tid);
        PanelPtr pb = panel_ptr<BK, TN>(lx.b, lx.ldb, lx.tb == 0, t.n0, t.nt, tid); // op(B)ᵀ is n × k
        auto load_next = [&](int slot) {
            if (lp < t.hi) {
                double* A = As + slot * BK * kLd;
                double* B = Bs + slot * BK * kLd;
                const double* a = pa.p + lstep * pa.sk;
                const double* b = pb.p + lstep * pb.sk;
#pragma unroll
                for (int j = 0; j < kCa; ++j) {
                    const bool va = ((pa.mask >> j) & 1u) && lk + pa.kof + pa.kj * j < lx.k;
                    cp_async8(A + pa.d + pa.dj * j, va ? a + pa.sj * j : lx.a, va);
                }
#pragma unroll
                for (int j = 0; j < kCb; ++j) {
                    const bool vb = ((pb.mask >> j) & 1u) && lk + pb.kof + pb.kj * j < lx.k;
                    cp_async8(B + pb.d + pb.dj * j, vb ? b + pb.sj * j : lx.b, vb);
                }
                if (tid == 0) {
                    s_alpha[slot] = lx.alpha;
                    s_kmax[slot] = min(BK, lx.k - lk);
                }
                lk += BK;
                ++lstep;
                if (lk >= lx.k) {
                    lk = 0;
                    lstep = 0;
                    // a product of no depth has no steps: skip it
                    while (++lp < t.hi && prods[lp].k <= 0) {
                    }
                    if (lp < t.hi) {
                        lx = prods[lp];
                        pa = panel_ptr<BK, TM>(lx.a, lx.lda, lx.ta != 0, t.m0, t.mt, tid);
                        pb = panel_ptr<BK, TN>(lx.b, lx.ldb, lx.tb == 0, t.n0, t.nt, tid);
                    }
                }
            }
            cp_async_commit(); // an empty group past the end keeps the count
        };
        while (lx.k <= 0 && lp + 1 < t.hi) { // the first product with depth
            lx = prods[++lp];
            pa = panel_ptr<BK, TM>(lx.a, lx.lda, lx.ta != 0, t.m0, t.mt, tid);
            pb = panel_ptr<BK, TN>(lx.b, lx.ldb, lx.tb == 0, t.n0, t.nt, tid);
        }
        load_next(0);
        for (int s = 0; s < steps; ++s) {
            load_next((s + 1) % kSt);
            cp_async_wait<1>();
            __syncthreads();
            const int slot = s % kSt;
            const double* A = As + slot * BK * kLd;
            const double* B = Bs + slot * BK * kLd;
            const double alpha = s_alpha[slot];
            const int kmax = s_kmax[slot];
            for (int kk = 0; kk < kmax; kk += 4) {
                const double* Ar = A + (kk + (lane & 3)) * kLd + wm + (lane >> 2);
                const double* Br = B + (kk + (lane & 3)) * kLd + wn + (lane >> 2);
                double af[kFi], bf[kFj];
#pragma unroll
                for (int i = 0; i < kFi; ++i)
                    af[i] = alpha * Ar[8 * i];
#pragma unroll
                for (int j = 0; j < kFj; ++j)
                    bf[j] = Br[8 * j];
#pragma unroll
                for (int i = 0; i < kFi; ++i)
                    if (wm + i * 8 < t.mt)
#pragma unroll
                        for (int j = 0; j < kFj; ++j)
                            if (wn + j * 8 < t.nt)
                                dmma(acc[i][j], af[i], bf[j]);
            }
            __syncthreads();
        }
    }
    for (int p = t.ilo; p < t.ihi; ++p) { // the additions, in order
        const Prod x = prods[p];
        for (int i = 0; i < kFi; ++i)
            for (int j = 0; j < kFj; ++j)
                for (int q = 0; q < 2; ++q) {
                    const int r = wm + i * 8 + (lane >> 2), c = wn + j * 8 + 2 * (lane & 3) + q;
                    if (r < t.mt && c < t.nt)
                        acc[i][j][q] += x.alpha * x.b[static_cast<long>(t.m0 + r) * x.ldb + t.n0 + c];
                }
    }
    for (int i = 0; i < kFi; ++i)
        for (int j = 0; j < kFj; ++j)
            for (int q = 0; q < 2; ++q) {
                const int r = wm + i * 8 + (lane >> 2), c = wn + j * 8 + 2 * (lane & 3) + q;
                if (r < t.mt && c < t.nt) {
                    double* o = t.c + static_cast<long>(t.m0 + r) * t.ldc + t.n0 + c;
                    *o = t.beta ? *o + acc[i][j][q] : acc[i][j][q];
                }
            }
}

// One thread block per tile, in the tile's shape.
template <int BK, int MinBlocks = 1>
__global__ void __launch_bounds__(128, MinBlocks) tile_kernel(const Tile* tiles, const Prod* prods) {
    extern __shared__ double smem[];
    __shared__ double s_alpha[2];
    __shared__ int s_kmax[2];
    const Tile t = tiles[blockIdx.x];
    switch (t.shape) {
        case 0:
            tile_body<64, 64, BK>(t, prods, smem, s_alpha, s_kmax);
            break;
        case 1:
            tile_body<64, 32, BK>(t, prods, smem, s_alpha, s_kmax);
            break;
        case 2:
            tile_body<32, 64, BK>(t, prods, smem, s_alpha, s_kmax);
            break;
        default:
            tile_body<32, 32, BK>(t, prods, smem, s_alpha, s_kmax);
    }
}

// Launches the tiles [0, n) of a tile program on stream st; min_blocks: the thread blocks per SM the
// register allocation must allow (0: the compiler's choice); carveout: the shared-memory share of the
// SM's L1 in percent (-1: the driver's choice). Four blocks per SM cap the registers where the latency
// of the tile's copies is hidden best: on FeMoco's bonds 1.3-1.4 times the compiler's choice, five and
// more spill.
template <int MinBlocks>
inline void launch_with(const Tile* tiles, int n, const Prod* prods, cudaStream_t st, int carveout) {
    constexpr std::size_t bytes = 2 * 2 * kK * kLd * sizeof(double);
    static const bool opted = [] {
        cudaFuncSetAttribute(tile_kernel<kK, MinBlocks>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(bytes));
        return true;
    }();
    (void)opted;
    if (carveout >= 0)
        cudaFuncSetAttribute(tile_kernel<kK, MinBlocks>, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
    tile_kernel<kK, MinBlocks><<<static_cast<unsigned>(n), 128, bytes, st>>>(tiles, prods);
}
inline void launch(const Tile* tiles,
                   int n,
                   const Prod* prods,
                   cudaStream_t st,
                   int min_blocks = 4,
                   int carveout = -1) {
    if (n <= 0)
        return;
    switch (min_blocks) {
        case 4:
            launch_with<4>(tiles, n, prods, st, carveout);
            break;
        case 5:
            launch_with<5>(tiles, n, prods, st, carveout);
            break;
        default:
            launch_with<1>(tiles, n, prods, st, carveout);
    }
}

// Appends one output block (m × n at c, leading dimension ldc) to a tile program: its products and
// additions in their order, cut into tiles. beta 0 overwrites the block.
inline void add_block(std::vector<Tile>& tiles,
                      std::vector<Prod>& prods,
                      double* c,
                      int m,
                      int n,
                      int ldc,
                      int beta,
                      const std::vector<Prod>& products,
                      const std::vector<Prod>& additions) {
    const int lo = static_cast<int>(prods.size());
    long work = 0;
    for (const Prod& x : products) {
        prods.push_back(x);
        work += x.k;
    }
    const int hi = static_cast<int>(prods.size());
    prods.insert(prods.end(), additions.begin(), additions.end());
    const int ihi = static_cast<int>(prods.size());
    work += static_cast<long>(additions.size());
    for_each_tile(m, n, [&](int m0, int n0, int mt, int nt, int shape) {
        tiles.push_back({c, work, ldc, m0, n0, mt, nt, beta, lo, hi, hi, ihi, shape});
    });
}

// The heaviest tiles first, so the long ones start early.
inline void order_tiles(std::vector<Tile>& tiles) {
    std::stable_sort(tiles.begin(), tiles.end(), [](const Tile& x, const Tile& y) { return x.work > y.work; });
}

} // namespace compop::tile
