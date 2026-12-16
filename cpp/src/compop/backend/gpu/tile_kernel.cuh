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
#include <array>
#include <cstddef>
#include <type_traits>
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
    int steps; // the BK-deep steps of its products (every product has depth)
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
// The row stride of a finished tile in shared memory: 16-byte stores of a fragment's value pairs fall into distinct
// banks. The kernel's shared memory holds the two stages of panels or one finished tile.
constexpr int kLdC = kN + 8;
constexpr std::size_t kSmemBytes = (2 * 2 * kK * kLd > kM * kLdC ? 2 * 2 * kK * kLd : kM * kLdC) * sizeof(double);

// A shared panel holds depth row k from k · kLd + k / 4 on: the copies of 16 depths of one row then fall into 16
// different banks, and the fragment loads (4 depths × 8 rows) stay free of conflicts.
__host__ __device__ constexpr int row_start(int k) {
    return k * kLd + (k >> 2);
}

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

// D += A · B on the FP64 tensor cores of sm_90 in m16n8k4 (KS 4) or m16n8k8 (KS 8): with g = lane / 4 and
// q = lane % 4, a[x] holds A(g + 8 (x % 2), q + 4 (x / 2)), b[x] holds B(q + 4 x, g) and d[e] holds
// D(g + 8 (e / 2), 2 q + e % 2). Per FLOP they take a quarter (k8) of the instructions of m8n8k4.
template <int KS>
__device__ inline void dmma16(double (&d)[4], const double (&a)[KS / 2], const double (&b)[KS / 4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (KS == 4)
        asm volatile("mma.sync.aligned.m16n8k4.row.col.f64.f64.f64.f64 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                     : "+d"(d[0]), "+d"(d[1]), "+d"(d[2]), "+d"(d[3])
                     : "d"(a[0]), "d"(a[1]), "d"(b[0]));
    else
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+d"(d[0]), "+d"(d[1]), "+d"(d[2]), "+d"(d[3])
                     : "d"(a[0]), "d"(a[1]), "d"(a[2]), "d"(a[3]), "d"(b[0]), "d"(b[1]));
#else
    (void)d;
    (void)a;
    (void)b;
#endif
}

// The tensor-core fragments of the tile kernel: on sm_90 16 × 8 (m16n8k8, four values per lane), before it 8 × 8
// (m8n8k4, two values per lane). A warp's TM/2 × TN/2 part holds kFrags<TM> × TN/16 of them.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
constexpr int kFragRows = 16, kFragVals = 4;
#else
constexpr int kFragRows = 8, kFragVals = 2;
#endif

// One step of a warp's TM/2 × TN/2 part: acc += alpha · A[0, kmax) · B[0, kmax) out of the shared panels A ([k][m],
// from row wm) and B ([k][n], from column wn); fragments outside the tile's mt × nt are skipped. A full step runs in
// m16n8k8 instructions on sm_90 (the rows past kmax of a partial one are zeros, run in m16n8k4), m8n8k4 before it.
template <int kFi, int kFj, int BK>
__device__ inline void mma_step(double (&acc)[kFi][kFj][kFragVals],
                                const double* A,
                                const double* B,
                                double alpha,
                                int kmax,
                                int wm,
                                int wn,
                                int mt,
                                int nt,
                                int lane) {
    const int g = lane >> 2, q = lane & 3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const auto run = [&](auto ks, int kk) {
        constexpr int K = decltype(ks)::value;
        double af[kFi][K / 2], bf[kFj][K / 4];
#pragma unroll
        for (int i = 0; i < kFi; ++i)
#pragma unroll
            for (int x = 0; x < K / 2; ++x)
                af[i][x] = alpha * A[(kk + q + 4 * (x / 2)) * kLd + (kk >> 2) + x / 2 + wm + 16 * i + g + 8 * (x % 2)];
#pragma unroll
        for (int j = 0; j < kFj; ++j)
#pragma unroll
            for (int x = 0; x < K / 4; ++x)
                bf[j][x] = B[(kk + q + 4 * x) * kLd + (kk >> 2) + x + wn + 8 * j + g];
#pragma unroll
        for (int i = 0; i < kFi; ++i)
            if (wm + 16 * i < mt)
#pragma unroll
                for (int j = 0; j < kFj; ++j)
                    if (wn + 8 * j < nt)
                        dmma16<K>(acc[i][j], af[i], bf[j]);
    };
    if (kmax == BK) {
#pragma unroll
        for (int kk = 0; kk < BK; kk += 8)
            run(std::integral_constant<int, 8>{}, kk);
    }
    else
        for (int kk = 0; kk < kmax; kk += 4)
            run(std::integral_constant<int, 4>{}, kk);
#else
    for (int kk = 0; kk < kmax; kk += 4) {
        const double* Ar = A + (kk + q) * kLd + (kk >> 2) + wm + g;
        const double* Br = B + (kk + q) * kLd + (kk >> 2) + wn + g;
        double af[kFi], bf[kFj];
#pragma unroll
        for (int i = 0; i < kFi; ++i)
            af[i] = alpha * Ar[8 * i];
#pragma unroll
        for (int j = 0; j < kFj; ++j)
            bf[j] = Br[8 * j];
#pragma unroll
        for (int i = 0; i < kFi; ++i)
            if (wm + i * 8 < mt)
#pragma unroll
                for (int j = 0; j < kFj; ++j)
                    if (wn + j * 8 < nt)
                        dmma(acc[i][j], af[i], bf[j]);
    }
#endif
}

// A hint to bring p's cache line into L1.
__device__ inline void prefetch_l1(const void* p) {
#if defined(__CUDA_ARCH__)
    asm volatile("prefetch.global.L1 [%0];\n" ::"l"(p));
#else
    (void)p;
#endif
}

// 8 bytes from global memory to shared base[off], asynchronously; zeros when !valid.
__device__ inline void cp_async8(double* base, int off, const double* src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(base)) + 8u * static_cast<unsigned>(off);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(d), "l"(src), "r"(valid ? 8 : 0));
#else
    base[off] = valid ? *src : 0.0;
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

// A thread's copies of one product's panel (R rows by BK of depth, 128 threads): R · BK / 128 elements, j = 0..,
// from p + j · sj + step · sk, where its row bit j is set and its depth lies inside the product: depth kof of the step
// for every j along the depth (dm false), kof + (128 / R) · j across it (dm true). They land in the shared panel at
// d + j · dj, plus (128 / R) · j / 4 across the depth (row_start).
struct PanelPtr {
    const double* p;
    long sj, sk;
    unsigned mask;
    int kof, d, dj;
    bool dm;
};

// The copies of a row-major panel stored along the depth (rows × depth, ld) or across it (depth × rows).
template <int BK, int R>
__device__ inline PanelPtr panel_ptr(const double* base, int ld, bool depth_major, int r0, int rows, int tid) {
    PanelPtr q;
    q.dm = depth_major;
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
        q.d = row_start(kl) + r;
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
        q.d = kq * kLd + rl; // kq < ks ≤ 4: its row_start adds nothing
        q.dj = ks * kLd;
    }
    return q;
}

// The copies of a panel for the step at depth lk of a product of depth k into the shared panel S: the depths past k
// read as zeros (src stands in for the source of a copy that reads nothing).
template <int BK, int R>
__device__ inline void copy_panel(const PanelPtr& pp, int lstep, int lk, int k, const double* src, double* S) {
    constexpr int ks = 128 / R, n = R * BK / 128;
    const int rem = k - lk - pp.kof; // the depths of this thread's first copy that are left
    unsigned km;
    if (!pp.dm)
        km = rem > 0 ? ~0u : 0u;
    else
        km = rem <= 0 ? 0u : rem >= ks * n ? ~0u : (1u << ((rem + ks - 1) / ks)) - 1u;
    const unsigned vm = pp.mask & km;
    const double* sp = pp.p + lstep * pp.sk;
#pragma unroll
    for (int j = 0; j < n; ++j) {
        const bool v = (vm >> j) & 1u;
        cp_async8(S, pp.d + pp.dj * j + (pp.dm ? (ks * j) >> 2 : 0), v ? sp : src, v);
        sp += pp.sj;
    }
}

// One thread block of 4 warps (2 × 2 of TM/2 × TN/2) per TM × TN tile: the tile's products as one
// sequence of BK-deep steps, the A and B panels of each step copied asynchronously into one of two
// shared buffers while the step before multiplies out of the other; a product's alpha scales its A
// fragments. Then the additions, and C = acc or C += acc.
template <int TM, int TN, int BK>
__device__ inline void tile_body(const Tile& t, const Prod* prods, double* smem, double* s_alpha, int* s_kmax) {
    constexpr int kSt = 2, kFi = TM / 2 / kFragRows, kFj = TN / 16;
    double* As = smem;                  // [kSt][BK][kLd]: op(A)(m, k) at [k][m]
    double* Bs = smem + kSt * BK * kLd; // [kSt][BK][kLd]: op(B)(k, n) at [k][n]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp >> 1) * (TM / 2), wn = (warp & 1) * (TN / 2);
    double acc[kFi][kFj][kFragVals];
#pragma unroll
    for (int i = 0; i < kFi; ++i)
#pragma unroll
        for (int j = 0; j < kFj; ++j)
#pragma unroll
            for (int e = 0; e < kFragVals; ++e)
                acc[i][j][e] = 0.0;
    const int steps = t.steps;
    if (steps > 0) {
        // the product being copied; the next one is fetched into L1 a product ahead
        int lp = t.lo, lstep = 0, lk = 0;
        Prod lx = prods[lp];
        if (lp + 1 < t.hi)
            prefetch_l1(prods + lp + 1);
        PanelPtr pa = panel_ptr<BK, TM>(lx.a, lx.lda, lx.ta != 0, t.m0, t.mt, tid);
        PanelPtr pb = panel_ptr<BK, TN>(lx.b, lx.ldb, lx.tb == 0, t.n0, t.nt, tid); // op(B)ᵀ is n × k
        auto load_next = [&](int slot) {
            if (lp < t.hi) {
                copy_panel<BK, TM>(pa, lstep, lk, lx.k, lx.a, As + slot * BK * kLd);
                copy_panel<BK, TN>(pb, lstep, lk, lx.k, lx.b, Bs + slot * BK * kLd);
                if (tid == 0) {
                    s_alpha[slot] = lx.alpha;
                    s_kmax[slot] = min(BK, lx.k - lk);
                }
                lk += BK;
                ++lstep;
                if (lk >= lx.k) {
                    lk = 0;
                    lstep = 0;
                    if (++lp < t.hi) {
                        lx = prods[lp];
                        pa = panel_ptr<BK, TM>(lx.a, lx.lda, lx.ta != 0, t.m0, t.mt, tid);
                        pb = panel_ptr<BK, TN>(lx.b, lx.ldb, lx.tb == 0, t.n0, t.nt, tid);
                        if (lp + 1 < t.hi)
                            prefetch_l1(prods + lp + 1);
                    }
                }
            }
            cp_async_commit(); // an empty group past the end keeps the count
        };
        load_next(0);
        for (int s = 0; s < steps; ++s) {
            load_next((s + 1) % kSt);
            cp_async_wait<1>();
            __syncthreads();
            const int slot = s % kSt;
            const double* A = As + slot * BK * kLd;
            const double* B = Bs + slot * BK * kLd;
            mma_step<kFi, kFj, BK>(acc, A, B, s_alpha[slot], s_kmax[slot], wm, wn, t.mt, t.nt, lane);
            __syncthreads();
        }
    }
    // The tile through shared memory (the panels are free now): the fragments in, value e of fragment (i, j) at row
    // wm + kFragRows i + lane / 4 + 8 (e / 2), column wn + 8 j + 2 (lane % 4) + e % 2; then each element, its
    // additions in order and the store, a warp's elements consecutive along the row.
    cp_async_wait<0>();
    __syncthreads();
    double* Cs = smem;
#pragma unroll
    for (int i = 0; i < kFi; ++i)
#pragma unroll
        for (int j = 0; j < kFj; ++j)
#pragma unroll
            for (int h = 0; h < kFragVals / 2; ++h) {
                const int r = wm + kFragRows * i + (lane >> 2) + 8 * h, c = wn + j * 8 + 2 * (lane & 3);
                *reinterpret_cast<double2*>(Cs + r * kLdC + c) = make_double2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
            }
    __syncthreads();
    constexpr int kRows = 128 / TN; // rows per pass
    const int col = tid % TN, row0 = tid / TN;
    const bool in_col = col < t.nt;
    for (int p = t.ilo; p < t.ihi; ++p) { // the additions, in order
        const Prod x = prods[p];
        for (int r = row0; r < t.mt; r += kRows)
            if (in_col)
                Cs[r * kLdC + col] += x.alpha * x.b[static_cast<long>(t.m0 + r) * x.ldb + t.n0 + col];
    }
    for (int r = row0; r < t.mt; r += kRows)
        if (in_col) {
            double* o = t.c + static_cast<long>(t.m0 + r) * t.ldc + t.n0 + col;
            const double v = Cs[r * kLdC + col];
            *o = t.beta ? *o + v : v;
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
    constexpr std::size_t bytes = kSmemBytes;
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
    int steps = 0;
    for (const Prod& x : products)
        if (x.k > 0) { // a product of no depth adds nothing
            prods.push_back(x);
            work += x.k;
            steps += (x.k + kK - 1) / kK;
        }
    const int hi = static_cast<int>(prods.size());
    prods.insert(prods.end(), additions.begin(), additions.end());
    const int ihi = static_cast<int>(prods.size());
    work += static_cast<long>(additions.size());
    for_each_tile(m, n, [&](int m0, int n0, int mt, int nt, int shape) {
        tiles.push_back({c, work, ldc, m0, n0, mt, nt, beta, lo, hi, hi, ihi, shape, steps});
    });
}

// Runs of blocks that continue one another, merged into the run's first block: the next block's C rows right
// below (the same columns, leading dimension and beta), no additions in either, and the same products with their A
// rows right below. The merged block spans the run's rows with its own products, so every element sums the same
// products in the same order, in fewer and fuller tiles. Blocks b: C at c[b], mnl[b] = (rows, columns, ldc), its
// products prods[lo[b], lo[b + 1]) and additions [alo[b], alo[b + 1]); a merged run's first block gets the run's
// rows, keep[b] = 0 for the others.
inline void merge_runs(const std::vector<double*>& c,
                       std::vector<std::array<int, 3>>& mnl,
                       const std::vector<int>& beta,
                       const std::vector<Prod>& prods,
                       const std::vector<int>& lo,
                       const std::vector<int>& alo,
                       std::vector<char>& keep) {
    const std::size_t nb = c.size();
    keep.assign(nb, 1);
    std::vector<int> m(nb);
    for (std::size_t b = 0; b < nb; ++b)
        m[b] = mnl[b][0];
    std::size_t head = 0;
    for (std::size_t y = 1; y < nb; ++y) {
        const std::size_t x = y - 1;
        const int np = lo[x + 1] - lo[x];
        bool join = np > 0 && lo[y + 1] - lo[y] == np && alo[x + 1] == alo[x] && alo[y + 1] == alo[y]
                    && mnl[x][1] == mnl[y][1] && mnl[x][2] == mnl[y][2] && beta[x] == beta[y]
                    && c[y] == c[x] + static_cast<long>(m[x]) * mnl[x][2];
        for (int p = 0; p < np && join; ++p) {
            const Prod& u = prods[static_cast<std::size_t>(lo[x] + p)];
            const Prod& v = prods[static_cast<std::size_t>(lo[y] + p)];
            join = v.b == u.b && v.alpha == u.alpha && v.lda == u.lda && v.ldb == u.ldb && v.ta == u.ta && v.tb == u.tb
                   && v.k == u.k && v.a == u.a + (u.ta ? static_cast<long>(m[x]) : static_cast<long>(m[x]) * u.lda);
        }
        if (join) {
            keep[y] = 0;
            mnl[head][0] += m[y];
        }
        else
            head = y;
    }
}

// The heaviest tiles first, so the long ones start early.
inline void order_tiles(std::vector<Tile>& tiles) {
    std::stable_sort(tiles.begin(), tiles.end(), [](const Tile& x, const Tile& y) { return x.work > y.work; });
}

} // namespace compop::tile
