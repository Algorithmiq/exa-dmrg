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

constexpr int kM = 64, kN = 64, kK = 16, kLd = kM + 8;
// A shared panel holds depth row k from row_start(k) on. In units of 8 bytes modulo 16 (the banks), the rows start at
// 8 k + 4 · bit 1 of k + k / 4: the 16 depths of one row a copy along the depth writes fall into 16 different banks;
// two depths 2h and 2h + 1, 8 rows each, of a copy across the depth too; and the fragment loads (4 depths × 4 rows
// per half warp) stay free of conflicts.
__host__ __device__ constexpr int row_start(int k) {
    return k * kLd + 4 * ((k >> 1) & 1) + (k >> 2);
}
// The doubles of one panel (16 depths), and the row stride of a finished tile in shared memory: 16-byte stores of a
// fragment's value pairs fall into distinct banks. The kernel's shared memory holds the two stages of panels or one
// finished tile.
constexpr int kPanel = (row_start(kK - 1) + kM + 15) / 16 * 16;
constexpr int kLdC = kN + 8;
constexpr std::size_t kSmemBytes = (2 * 2 * kPanel > kM * kLdC ? 2 * 2 * kPanel : kM * kLdC) * sizeof(double);

// The tiles of an m × n block: along each side 64 wide while more than 32 remain, then 32.
template <class F>
inline void for_each_tile(int m, int n, F&& f) {
    for (int m0 = 0; m0 < m; m0 += m - m0 > 32 ? 64 : 32)
        for (int n0 = 0; n0 < n; n0 += n - n0 > 32 ? 64 : 32) {
            const int tm = m - m0 > 32 ? 64 : 32, tn = n - n0 > 32 ? 64 : 32;
            f(m0, n0, std::min(tm, m - m0), std::min(tn, n - n0), (tm == 32 ? 2 : 0) + (tn == 32 ? 1 : 0));
        }
}

// The number of tiles for_each_tile cuts an m × n block into: a side of length l takes ceil(l / 64).
constexpr long tile_count(int m, int n) {
    return static_cast<long>((m + 63) / 64) * ((n + 63) / 64);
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
// from row wm) and B ([k][n], from column wn). Every fragment runs, also those past the tile's rows and columns: the
// copies leave zeros there, so they add zeros to elements that are never stored, and the warp runs no branches. A
// full step runs in m16n8k8 instructions on sm_90 (the rows past kmax of a partial one are zeros, run in m16n8k4),
// m8n8k4 before it.
template <int kFi, int kFj, int BK>
__device__ inline void mma_step(double (&acc)[kFi][kFj][kFragVals],
                                const double* A,
                                const double* B,
                                double alpha,
                                int kmax,
                                int wm,
                                int wn,
                                int lane) {
    const int g = lane >> 2, q = lane & 3;
    const int rq = row_start(q); // depth b + q starts at row_start(b) + rq for b a multiple of 4
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const auto run = [&](auto ks, int kk) {
        constexpr int K = decltype(ks)::value;
        double af[kFi][K / 2], bf[kFj][K / 4];
#pragma unroll
        for (int i = 0; i < kFi; ++i)
#pragma unroll
            for (int x = 0; x < K / 2; ++x)
                af[i][x] = alpha * A[row_start(kk + 4 * (x / 2)) + rq + wm + 16 * i + g + 8 * (x % 2)];
#pragma unroll
        for (int j = 0; j < kFj; ++j)
#pragma unroll
            for (int x = 0; x < K / 4; ++x)
                bf[j][x] = B[row_start(kk + 4 * x) + rq + wn + 8 * j + g];
#pragma unroll
        for (int i = 0; i < kFi; ++i)
#pragma unroll
            for (int j = 0; j < kFj; ++j)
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
        const double* Ar = A + row_start(kk) + rq + wm + g;
        const double* Br = B + row_start(kk) + rq + wn + g;
        double af[kFi], bf[kFj];
#pragma unroll
        for (int i = 0; i < kFi; ++i)
            af[i] = alpha * Ar[8 * i];
#pragma unroll
        for (int j = 0; j < kFj; ++j)
            bf[j] = Br[8 * j];
#pragma unroll
        for (int i = 0; i < kFi; ++i)
#pragma unroll
            for (int j = 0; j < kFj; ++j)
                dmma(acc[i][j], af[i], bf[j]);
    }
#endif
}

// 8 bytes from global memory to the shared address dst, asynchronously; zeros when !valid (src is not read then).
__device__ inline void cp_async8(unsigned dst, const double* src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 8 : 0));
#else
    *static_cast<double*>(__cvta_shared_to_generic(dst)) = valid ? *src : 0.0;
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

// A thread's copies of one product's panel (R rows by 16 of depth, 128 threads): R / 8 elements j = 0.., all at
// depth kof of the step, from p + j · sj + step · sk, where its row bit j is set. Along the depth (a row-major panel of
// rows × depth) 16 threads share a row, rows r + 8 j; across it (depth × rows) 8 threads share a depth, rows
// r + 8 j too. Either way copy j lands in the shared panel at d + 8 j.
struct PanelPtr {
    const double* p;
    unsigned sj, sk, mask;
    int kof, d;
};

// The copies of a row-major panel stored along the depth (rows × depth, ld) or across it (depth × rows).
template <int BK, int R>
__device__ inline PanelPtr panel_ptr(const double* base, int ld, bool depth_major, int r0, int rows, int tid) {
    static_assert(BK == 16, "the copies take 16 depths and 8 rows per pass");
    PanelPtr q;
    int r;
    if (!depth_major) { // element (r, k) at base + (r0 + r) · ld + k
        r = tid / BK;
        q.kof = tid % BK;
        q.p = base + static_cast<long>(r0 + r) * ld + q.kof;
        q.sj = 8u * static_cast<unsigned>(ld);
        q.sk = BK;
    }
    else { // element (r, k) at base + k · ld + r0 + r
        r = tid % 8;
        q.kof = tid / 8;
        q.p = base + static_cast<long>(q.kof) * ld + r0 + r;
        q.sj = 8;
        q.sk = static_cast<unsigned>(BK) * static_cast<unsigned>(ld);
    }
    q.mask = 0;
#pragma unroll
    for (int j = 0; j < R / 8; ++j)
        q.mask |= (r + 8 * j < rows ? 1u : 0u) << j;
    q.d = row_start(q.kof) + r;
    return q;
}

// The copies of a panel for the step at depth lk of a product of depth k into the shared panel S: the depths past k
// read as zeros.
template <int BK, int R>
__device__ inline void copy_panel(const PanelPtr& pp, unsigned lstep, int lk, int k, double* S) {
    const unsigned vm = lk + pp.kof < k ? pp.mask : 0u;
    const double* sp = pp.p + static_cast<std::size_t>(lstep) * pp.sk;
#if defined(__CUDA_ARCH__)
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(S + pp.d));
#else
    const unsigned d = 0;
#endif
#pragma unroll
    for (int j = 0; j < R / 8; ++j) {
        cp_async8(d + 64u * j, sp, (vm >> j) & 1u);
        sp += pp.sj;
    }
}

// The descriptor of product p (6 doubles) into the shared slot d, asynchronously, by threads 0 to 5.
__device__ inline void fetch_prod(Prod* d, const Prod* p, int tid) {
    static_assert(sizeof(Prod) == 6 * sizeof(double), "a product descriptor is six doubles");
    if (tid < 6) {
#if defined(__CUDA_ARCH__)
        const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(reinterpret_cast<double*>(d) + tid));
#else
        const unsigned dst = 0;
#endif
        cp_async8(dst, reinterpret_cast<const double*>(p) + tid, true);
    }
}

// One thread block of 4 warps (2 × 2 of TM/2 × TN/2) per TM × TN tile: the tile's products as one
// sequence of BK-deep steps, the A and B panels of each step copied asynchronously into one of two
// shared buffers while the step before multiplies out of the other; a product's alpha scales its A
// fragments. Then the additions, and C = acc or C += acc. A step waits for its panels, syncs once
// (the other buffer is free then), starts the copies of the next step and multiplies. The product
// descriptors travel with the copies, a product ahead, through two shared slots (s_prod[p % 2]); the
// switch to the next product happens when its first step is copied, after the wait. The fields only
// the epilogue reads stay in global memory until then.
// The fields of a tile its steps read (loaded with its shape, before the switch).
struct TileHead {
    int m0, n0, mt, nt, lo, hi, steps;
};

template <int TM, int TN, int BK>
__device__ inline void tile_body(const Tile* tp,
                                 const TileHead& h,
                                 const Prod* prods,
                                 double* smem,
                                 Prod* s_prod,
                                 double* s_alpha,
                                 int* s_kmax) {
    constexpr int kSt = 2, kFi = TM / 2 / kFragRows, kFj = TN / 16;
    double* As = smem;                // [kSt][kPanel]: op(A)(m, k) at row_start(k) + m
    double* Bs = smem + kSt * kPanel; // [kSt][kPanel]: op(B)(k, n) at row_start(k) + n
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp >> 1) * (TM / 2), wn = (warp & 1) * (TN / 2);
    const int lo = h.lo, hi = h.hi, steps = h.steps, m0 = h.m0, n0 = h.n0, mt = h.mt, nt = h.nt;
    double acc[kFi][kFj][kFragVals];
#pragma unroll
    for (int i = 0; i < kFi; ++i)
#pragma unroll
        for (int j = 0; j < kFj; ++j)
#pragma unroll
            for (int e = 0; e < kFragVals; ++e)
                acc[i][j][e] = 0.0;
    if (steps > 0) {
        // the product being copied, its depth, the step and depth inside it
        int lp = lo, k, lk = 0;
        unsigned lstep = 0;
        PanelPtr pa, pb;
        {
            const Prod x = prods[lo];
            k = x.k;
            pa = panel_ptr<BK, TM>(x.a, x.lda, x.ta != 0, m0, mt, tid);
            pb = panel_ptr<BK, TN>(x.b, x.ldb, x.tb == 0, n0, nt, tid); // op(B)ᵀ is n × k
            fetch_prod(s_prod + lo % 2, prods + lo, tid);
            if (lo + 1 < hi)
                fetch_prod(s_prod + (lo + 1) % 2, prods + lo + 1, tid);
            copy_panel<BK, TM>(pa, 0, 0, k, As);
            copy_panel<BK, TN>(pb, 0, 0, k, Bs);
            if (tid == 0) {
                s_alpha[0] = x.alpha;
                s_kmax[0] = min(BK, k);
            }
            lk = BK;
            lstep = 1;
            cp_async_commit();
        }
        // the copies of the next step into buffer slot (after the wait: the next descriptor is in place)
        const auto load_next = [&](int slot) {
            if (lk >= k && lp < hi) { // the product is done: the next one
                lk = 0;
                lstep = 0;
                if (++lp < hi) {
                    const Prod& x = s_prod[lp % 2];
                    k = x.k;
                    pa = panel_ptr<BK, TM>(x.a, x.lda, x.ta != 0, m0, mt, tid);
                    pb = panel_ptr<BK, TN>(x.b, x.ldb, x.tb == 0, n0, nt, tid);
                    if (lp + 1 < hi)
                        fetch_prod(s_prod + (lp + 1) % 2, prods + lp + 1, tid);
                }
            }
            if (lp < hi) {
                copy_panel<BK, TM>(pa, lstep, lk, k, As + slot * kPanel);
                copy_panel<BK, TN>(pb, lstep, lk, k, Bs + slot * kPanel);
                if (tid == 0) {
                    s_alpha[slot] = s_prod[lp % 2].alpha;
                    s_kmax[slot] = min(BK, k - lk);
                }
                lk += BK;
                ++lstep;
            }
            cp_async_commit();
        };
        for (int s = 0; s < steps; ++s) {
            cp_async_wait<0>();
            __syncthreads();
            const int slot = s % kSt;
            const double alpha = s_alpha[slot];
            const int kmax = s_kmax[slot];
            load_next((s + 1) % kSt);
            mma_step<kFi, kFj, BK>(acc, As + slot * kPanel, Bs + slot * kPanel, alpha, kmax, wm, wn, lane);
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
            for (int e = 0; e < kFragVals / 2; ++e) {
                const int r = wm + kFragRows * i + (lane >> 2) + 8 * e, c = wn + j * 8 + 2 * (lane & 3);
                *reinterpret_cast<double2*>(Cs + r * kLdC + c) = make_double2(acc[i][j][2 * e], acc[i][j][2 * e + 1]);
            }
    __syncthreads();
    constexpr int kRows = 128 / TN; // rows per pass
    const int col = tid % TN, row0 = tid / TN;
    if (col >= nt)
        return;
    double* const cs0 = Cs + row0 * kLdC + col;
    const int ilo = tp->ilo, ihi = tp->ihi;
    for (int p = ilo; p < ihi; ++p) { // the additions, in order
        const Prod x = prods[p];
        const double* b = x.b + static_cast<long>(m0 + row0) * x.ldb + n0 + col;
        const long bstep = static_cast<long>(kRows) * x.ldb;
        double* cs = cs0;
#pragma unroll 4
        for (int r = row0; r < mt; r += kRows, b += bstep, cs += kRows * kLdC)
            *cs += x.alpha * *b;
    }
    const int ldc = tp->ldc;
    double* o = tp->c + static_cast<long>(m0 + row0) * ldc + n0 + col;
    const long ostep = static_cast<long>(kRows) * ldc;
    const double* cs = cs0;
    if (tp->beta) {
#pragma unroll 4
        for (int r = row0; r < mt; r += kRows, o += ostep, cs += kRows * kLdC)
            *o += *cs;
    }
    else {
#pragma unroll 4
        for (int r = row0; r < mt; r += kRows, o += ostep, cs += kRows * kLdC)
            *o = *cs;
    }
}

// One thread block per tile, in the tile's shape.
template <int BK, int MinBlocks = 1>
__global__ void __launch_bounds__(128, MinBlocks) tile_kernel(const Tile* tiles, const Prod* prods) {
    extern __shared__ double smem[];
    __shared__ Prod s_prod[2];
    __shared__ double s_alpha[2];
    __shared__ int s_kmax[2];
    const Tile* t = tiles + blockIdx.x;
    const TileHead h{t->m0, t->n0, t->mt, t->nt, t->lo, t->hi, t->steps};
    switch (t->shape) {
        case 0:
            tile_body<64, 64, BK>(t, h, prods, smem, s_prod, s_alpha, s_kmax);
            break;
        case 1:
            tile_body<64, 32, BK>(t, h, prods, smem, s_prod, s_alpha, s_kmax);
            break;
        case 2:
            tile_body<32, 64, BK>(t, h, prods, smem, s_prod, s_alpha, s_kmax);
            break;
        default:
            tile_body<32, 32, BK>(t, h, prods, smem, s_prod, s_alpha, s_kmax);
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

// The launch order: the heaviest tiles first, so the long ones start early, and tiles of equal work in the order of
// their outputs (the blocks' order, which keeps tiles that read the same operands together). A total order: the same
// launch order whatever the sort.
inline bool tile_before(const Tile& x, const Tile& y) {
    if (x.work != y.work)
        return x.work > y.work;
    if (x.c != y.c)
        return x.c < y.c;
    return x.m0 != y.m0 ? x.m0 < y.m0 : x.n0 < y.n0;
}
inline void order_tiles(std::vector<Tile>& tiles) {
    std::sort(tiles.begin(), tiles.end(), tile_before);
}

} // namespace compop::tile
