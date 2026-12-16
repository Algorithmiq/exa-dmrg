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

// The replay device (backend/gemm_replay.hpp): buffers, batched GEMMs on lanes as the matvec
// executor issues them, grouped GEMMs and cuTENSOR block-sparse contractions.
#include "compop/backend/gemm_replay.hpp"

#include "compop/backend/gpu/gather_kernel.cuh"
#include "compop/backend/gpu/port.hpp"
#include "compop/backend/gpu/tile_kernel.cuh"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace compop::replay {

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
}
void ckb(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuBLAS error in ") + what + " (" + std::to_string(static_cast<int>(s))
                                 + ")");
}

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Values in [-1, 1] from a hash of the element index: no NaN or denormal reaches the GEMMs.
__global__ void fill_kernel(double* p, long n, unsigned seed) {
    for (long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long>(gridDim.x) * blockDim.x) {
        unsigned long long x = static_cast<unsigned long long>(i) * 0x9E3779B97F4A7C15ull + seed;
        x ^= x >> 31;
        x *= 0xBF58476D1CE4E5B9ull;
        x ^= x >> 29;
        p[i] = static_cast<double>(x >> 11) * (2.0 / 9007199254740992.0) - 1.0;
    }
}

cublasOperation_t op(int t) {
    return t ? CUBLAS_OP_T : CUBLAS_OP_N;
}

void ckl(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuBLASLt error in ") + what + " (" + std::to_string(static_cast<int>(s))
                                 + ")");
}

// The cuBLASLt key of a run: transposes, shape, leading dimensions, the batch count's power of two,
// the address alignment the algorithm may assume and the batch mode (0 pointer array, 1 strided).
struct LtKey {
    int ta, tb, m, n, k, lda, ldb, ldc, cnt_bucket, align, strided;
    bool operator<(const LtKey& o) const {
        return std::tie(ta, tb, m, n, k, lda, ldb, ldc, cnt_bucket, align, strided)
               < std::tie(o.ta, o.tb, o.m, o.n, o.k, o.lda, o.ldb, o.ldc, o.cnt_bucket, o.align, o.strided);
    }
};

// Whether the n addresses step by one stride (in doubles; 0 only when allowed), and the stride.
template <class T>
bool fixed_stride(const T* v, int n, long& st, bool allow0) {
    st = 0;
    if (n == 1)
        return true;
    const long d = static_cast<long>(v[1] - v[0]);
    if (d < 0 || (!allow0 && d == 0))
        return false;
    for (int e = 2; e < n; ++e)
        if (static_cast<long>(v[e] - v[e - 1]) != d)
            return false;
    st = d;
    return true;
}

// The heuristic's candidates of one key (a plain array: nvcc cannot instantiate standard
// containers of the unnamed cuBLASLt result type).
struct LtCands {
    static constexpr int kMax = 64;
    cublasLtMatmulHeuristicResult_t r[kMax];
    int n = 0;
};

int pow2_bucket(int x) {
    int b = 0;
    while ((2 << b) <= x)
        ++b;
    return b;
}

// Copies count blocks (rows × cols, row length ld) from the pointer array into a packed buffer.
__global__ void gather_kernel(const double* const* src, double* dst, int rows, int cols, int ld) {
    const double* s = src[blockIdx.y];
    double* d = dst + static_cast<long>(blockIdx.y) * rows * cols;
    const int n = rows * cols;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x)
        d[e] = s[(e / cols) * static_cast<long>(ld) + e % cols];
}
// Adds count packed blocks onto the blocks of the pointer array.
__global__ void scatter_add_kernel(const double* src, double* const* dst, int rows, int cols, int ld) {
    const double* s = src + static_cast<long>(blockIdx.y) * rows * cols;
    double* d = dst[blockIdx.y];
    const int n = rows * cols;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x)
        d[(e / cols) * static_cast<long>(ld) + e % cols] += s[e];
}

} // namespace

struct Device::Impl {
    std::vector<double*> buf;
    std::vector<long> len;
    int lanes = 1;
    std::vector<cudaStream_t> str;
    std::vector<cublasHandle_t> hb;
    std::vector<cudaEvent_t> ev;
    cudaEvent_t fork_ev = nullptr, t0 = nullptr, t1 = nullptr;
    // The handle on the main stream.
    cublasHandle_t h0 = nullptr;
    // The main stream: the default one, or the capture stream of a graph.
    cudaStream_t s0 = 0;
    std::string name;
    // The bound pointer arrays of the last program (rebound when another program runs).
    const Program* bound = nullptr;
    std::size_t bound_n = 0;
    const double** dA = nullptr;
    const double** dB = nullptr;
    double** dC = nullptr;
    std::size_t cap = 0;
    // Per step: its first entry.
    std::vector<std::size_t> base;
    // The same pointers on the host (single GEMMs).
    std::vector<const double*> ha, hbp;
    std::vector<double*> hc;
    double single_flops = 2e9;

    // cuBLASLt: one handle, a workspace per lane and one for the default stream (index lanes), the
    // matmul descriptor and the chosen algorithms per key.
    cublasLtHandle_t lt = nullptr;
    std::vector<void*> lt_ws;
    std::size_t lt_ws_bytes = std::size_t(64) << 20;
    struct LtPlan {
        bool ok = false;
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatmulAlgo_t first{}, best{};
        // One run of the key alone: at the fastest algorithm and with cublasDgemmBatched.
        double t_best = 0, t_batched = 0;
    };
    std::map<LtKey, LtPlan> lt_plans;
    int lt_tuned = 1;
    // Per step and run of the bound program: the strides (in doubles) and the cuBLASLt layouts.
    struct Aux {
        bool strided = false, oka = false, okb = false, okc = false;
        long sa = 0, sb = 0, sc = 0;
        int align = 8;
        // The layouts of the pointer-array matmul.
        cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
        // The layouts of the strided matmul.
        cublasLtMatrixLayout_t sla = nullptr, slb = nullptr, slc = nullptr;
    };
    std::vector<std::vector<Aux>> aux;
    const Program* aux_of = nullptr;
    // Issue::Gather: per lane a scratch of gather_cap doubles.
    std::vector<double*> gscr;
    long gather_cap = 0;
    // Issue::Fused: per step of the bound program its tiles (heaviest first) and products on the
    // device.
    struct FusedStep {
        tile::Tile* tiles = nullptr;
        tile::Prod* prods = nullptr;
        int n = 0;
    };
    std::vector<FusedStep> fused;
    const Program* fused_of = nullptr;
    int tile_min_blocks = 4, tile_carveout = -1;

    double* at(const Ref& r) const {
        if (r.buf < 0 || static_cast<std::size_t>(r.buf) >= buf.size())
            throw std::runtime_error("replay: bad buffer id");
        return buf[static_cast<std::size_t>(r.buf)] + r.off;
    }

    void drop_fused() {
        for (FusedStep& f : fused) {
            cudaFree(f.tiles);
            cudaFree(f.prods);
        }
        fused.clear();
        fused_of = nullptr;
    }

    // The tile programs of the bound program: per step its output blocks (the entries with one C, in
    // entry order, so the colours of a block add in their order), each its first entry's shape.
    void prepare_fused(const Program& p) {
        if (fused_of == &p)
            return;
        drop_fused();
        fused.resize(p.size());
        for (std::size_t si = 0; si < p.size(); ++si) {
            const Step& st = p[si];
            std::map<double*, std::size_t> seg_of;
            std::vector<std::vector<tile::Prod>> segs;
            std::vector<const Run*> seg_run; // the first entry's run
            for (const Run& r : st.runs)
                for (int e = r.lo; e < r.hi; ++e) {
                    const std::size_t i = base[si] + static_cast<std::size_t>(e);
                    const auto [it, fresh] = seg_of.try_emplace(hc[i], segs.size());
                    if (fresh) {
                        segs.emplace_back();
                        seg_run.push_back(&r);
                    }
                    segs[it->second].push_back({ha[i], hbp[i], r.alpha, r.lda, r.ldb, r.ta, r.tb, r.k});
                }
            // the blocks in address order, runs that continue one another merged (as the executor)
            std::vector<double*> bc;
            std::vector<std::array<int, 3>> mnl;
            std::vector<int> beta, lo(1, 0), alo;
            std::vector<tile::Prod> flat;
            for (const auto& [c, g] : seg_of) {
                const Run& r0 = *seg_run[g];
                bc.push_back(c);
                mnl.push_back({r0.m, r0.n, r0.ldc});
                beta.push_back(r0.overwrite ? 0 : 1);
                flat.insert(flat.end(), segs[g].begin(), segs[g].end());
                lo.push_back(static_cast<int>(flat.size()));
            }
            alo.assign(bc.size() + 1, 0);
            std::vector<char> keep;
            tile::merge_runs(bc, mnl, beta, flat, lo, alo, keep);
            std::vector<tile::Tile> tiles;
            std::vector<tile::Prod> prods;
            for (std::size_t g = 0; g < bc.size(); ++g)
                if (keep[g])
                    tile::add_block(tiles,
                                    prods,
                                    bc[g],
                                    mnl[g][0],
                                    mnl[g][1],
                                    mnl[g][2],
                                    beta[g],
                                    std::vector<tile::Prod>(flat.begin() + lo[g], flat.begin() + lo[g + 1]),
                                    {});
            tile::order_tiles(tiles);
            if (std::getenv("COMPOP_REPLAY_TILE_STATS")) {
                // the balance of the launch: the tiles (work = steps) in launch order onto 528 block slots, each
                // to the slot that frees first, against the even share
                std::priority_queue<double, std::vector<double>, std::greater<double>> slot;
                for (int i = 0; i < 528; ++i)
                    slot.push(0.0);
                double sum = 0, mx = 0, span = 0;
                for (const tile::Tile& t : tiles) {
                    const double w = t.steps + 0.25 * (t.ihi - t.ilo);
                    sum += w;
                    mx = std::max(mx, w);
                    const double end = slot.top() + w;
                    slot.pop();
                    slot.push(end);
                    span = std::max(span, end);
                }
                std::printf(
                    "   tile program %zu: %zu tiles, %.0f steps (longest %.0f), on 528 slots: span %.0f = %.2f x "
                    "the even share\n",
                    si,
                    tiles.size(),
                    sum,
                    mx,
                    span,
                    sum > 0 ? span / (sum / 528.0) : 0.0);
            }
            FusedStep& f = fused[si];
            f.n = static_cast<int>(tiles.size());
            if (!tiles.empty()) {
                ck(cudaMalloc(&f.tiles, tiles.size() * sizeof(tile::Tile)), "malloc fused tiles");
                ck(cudaMalloc(&f.prods, prods.size() * sizeof(tile::Prod)), "malloc fused products");
                ck(cudaMemcpy(f.tiles, tiles.data(), tiles.size() * sizeof(tile::Tile), cudaMemcpyHostToDevice),
                   "H2D fused tiles");
                ck(cudaMemcpy(f.prods, prods.data(), prods.size() * sizeof(tile::Prod), cudaMemcpyHostToDevice),
                   "H2D fused products");
            }
        }
        fused_of = &p;
    }

    void bind(const Program& p) {
        std::size_t n = 0;
        for (const Step& s : p)
            n += s.a.size();
        if (bound == &p && bound_n == n)
            return;
        drop_aux();
        drop_fused();
        if (n > cap) {
            cudaFree(dA);
            cudaFree(dB);
            cudaFree(dC);
            ck(cudaMalloc(&dA, std::max<std::size_t>(n, 1) * sizeof(double*)), "malloc ptr A");
            ck(cudaMalloc(&dB, std::max<std::size_t>(n, 1) * sizeof(double*)), "malloc ptr B");
            ck(cudaMalloc(&dC, std::max<std::size_t>(n, 1) * sizeof(double*)), "malloc ptr C");
            cap = n;
        }
        ha.clear();
        hbp.clear();
        hc.clear();
        ha.reserve(n);
        hbp.reserve(n);
        hc.reserve(n);
        base.clear();
        for (const Step& s : p) {
            base.push_back(ha.size());
            for (std::size_t e = 0; e < s.a.size(); ++e) {
                ha.push_back(at(s.a[e]));
                hbp.push_back(at(s.b[e]));
                hc.push_back(at(s.c[e]));
            }
        }
        if (n) {
            ck(cudaMemcpy(dA, ha.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "H2D ptr A");
            ck(cudaMemcpy(dB, hbp.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "H2D ptr B");
            ck(cudaMemcpy(dC, hc.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "H2D ptr C");
        }
        bound = &p;
        bound_n = n;
    }

    cublasStatus_t batched_st(cublasHandle_t h, const Run& r, std::size_t b) {
        const double one = 1.0, zero = 0.0;
        return cublasDgemmBatched(h,
                                  op(r.tb),
                                  op(r.ta),
                                  r.n,
                                  r.m,
                                  r.k,
                                  &r.alpha,
                                  dB + b + r.lo,
                                  r.ldb,
                                  dA + b + r.lo,
                                  r.lda,
                                  r.overwrite ? &zero : &one,
                                  dC + b + r.lo,
                                  r.ldc,
                                  r.hi - r.lo);
    }
    void batched(cublasHandle_t h, const Run& r, std::size_t b) { ckb(batched_st(h, r, b), "batched gemm"); }

    // The run as one strided batched GEMM over its first entry's addresses and the strides of a.
    cublasStatus_t strided_st(cublasHandle_t h, const Run& r, std::size_t b, const Aux& a) {
        const double one = 1.0;
        const std::size_t i0 = b + static_cast<std::size_t>(r.lo);
        return cublasDgemmStridedBatched(h,
                                         op(r.tb),
                                         op(r.ta),
                                         r.n,
                                         r.m,
                                         r.k,
                                         &r.alpha,
                                         hbp[i0],
                                         r.ldb,
                                         a.sb,
                                         ha[i0],
                                         r.lda,
                                         a.sa,
                                         &one,
                                         hc[i0],
                                         r.ldc,
                                         a.sc,
                                         r.hi - r.lo);
    }

    void single(cublasHandle_t h, const Run& r, std::size_t b) {
        const double one = 1.0;
        for (int e = r.lo; e < r.hi; ++e) {
            const std::size_t i = b + static_cast<std::size_t>(e);
            ckb(cublasDgemm(h,
                            op(r.tb),
                            op(r.ta),
                            r.n,
                            r.m,
                            r.k,
                            &r.alpha,
                            hbp[i],
                            r.ldb,
                            ha[i],
                            r.lda,
                            &one,
                            hc[i],
                            r.ldc),
                "single gemm");
        }
    }

    // ---- cuBLASLt ----------------------------------------------------------------------------
    // Row-major C (m × n) = op(A) · op(B) is the column-major Cᵀ = op(B)ᵀ · op(A)ᵀ: cuBLASLt's A is
    // the run's B (n × k, or k × n stored transposed), its B the run's A (k × m, or m × k).
    static cublasLtMatrixLayout_t layout(int rows, int cols, int ld, int cnt, bool strided, long stride) {
        cublasLtMatrixLayout_t l = nullptr;
        ckl(cublasLtMatrixLayoutCreate(&l,
                                       CUDA_R_64F,
                                       static_cast<std::uint64_t>(rows),
                                       static_cast<std::uint64_t>(cols),
                                       ld),
            "layout");
        const std::int32_t c = cnt;
        ckl(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &c, sizeof c), "layout count");
        if (strided) {
            const std::int64_t st = stride;
            ckl(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &st, sizeof st),
                "layout stride");
        }
        else {
#if CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 9)
            const std::uint32_t mode = CUBLASLT_BATCH_MODE_POINTER_ARRAY;
            ckl(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_MODE, &mode, sizeof mode),
                "layout mode");
#else
            cublasLtMatrixLayoutDestroy(l);
            throw std::runtime_error("the cuBLASLt variants need pointer-array batches (cuBLAS 12.9 or later)");
#endif
        }
        return l;
    }

    void drop_aux() {
        for (std::vector<Aux>& v : aux)
            for (Aux& x : v) {
                cublasLtMatrixLayout_t ls[6] = {x.la, x.lb, x.lc, x.sla, x.slb, x.slc};
                for (int i = 0; i < 6; ++i)
                    if (ls[i])
                        cublasLtMatrixLayoutDestroy(ls[i]);
            }
        aux.clear();
        aux_of = nullptr;
    }

    // Per run of the bound program: the operand strides, the address alignment and the layouts.
    void prepare_aux(const Program& p) {
        bind(p);
        if (aux_of == &p)
            return;
        drop_aux();
        aux.resize(p.size());
        for (std::size_t s = 0; s < p.size(); ++s) {
            aux[s].resize(p[s].runs.size());
            for (std::size_t r = 0; r < p[s].runs.size(); ++r) {
                const Run& x = p[s].runs[r];
                Aux& a = aux[s][r];
                const std::size_t i0 = base[s] + static_cast<std::size_t>(x.lo);
                const int cnt = x.hi - x.lo;
                a.oka = fixed_stride(ha.data() + i0, cnt, a.sa, true);
                a.okb = fixed_stride(hbp.data() + i0, cnt, a.sb, true);
                a.okc = fixed_stride(hc.data() + i0, cnt, a.sc, false);
                a.strided = a.oka && a.okb && a.okc;
                std::uintptr_t bits = 0;
                for (int e = 0; e < cnt; ++e) {
                    const std::size_t i = i0 + static_cast<std::size_t>(e);
                    bits |= reinterpret_cast<std::uintptr_t>(ha[i]) | reinterpret_cast<std::uintptr_t>(hbp[i])
                            | reinterpret_cast<std::uintptr_t>(hc[i]);
                }
                a.align = 256;
                while (a.align > 8 && (bits & static_cast<std::uintptr_t>(a.align - 1)))
                    a.align >>= 1;
                const int ra = x.tb ? x.k : x.n, ca = x.tb ? x.n : x.k; // cuBLASLt A = the run's B
                const int rb = x.ta ? x.m : x.k, cb = x.ta ? x.k : x.m; // cuBLASLt B = the run's A
                a.la = layout(ra, ca, x.ldb, cnt, false, 0);
                a.lb = layout(rb, cb, x.lda, cnt, false, 0);
                a.lc = layout(x.n, x.m, x.ldc, cnt, false, 0);
                if (a.strided) {
                    a.sla = layout(ra, ca, x.ldb, cnt, true, a.sb);
                    a.slb = layout(rb, cb, x.lda, cnt, true, a.sa);
                    a.slc = layout(x.n, x.m, x.ldc, cnt, true, a.sc);
                }
            }
        }
        aux_of = &p;
    }

    LtKey key_of(const Run& x, const Aux& a, bool strided) const {
        return {x.ta, x.tb, x.m, x.n, x.k, x.lda, x.ldb, x.ldc, pow2_bucket(x.hi - x.lo), a.align, strided ? 1 : 0};
    }

    // The key's plan; a fresh one gets its descriptor and the heuristic's candidates (cand).
    LtPlan& plan_for(const LtKey& key, const Aux& a, bool strided, int top_n, LtCands& cand) {
        cand.n = 0;
        const bool fresh = lt_plans.find(key) == lt_plans.end();
        LtPlan& pl = lt_plans[key];
        if (!fresh)
            return pl;
        ckl(cublasLtMatmulDescCreate(&pl.desc, CUBLAS_COMPUTE_64F, CUDA_R_64F), "desc");
        const cublasOperation_t ta = op(key.tb), tb = op(key.ta);
        ckl(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta), "transa");
        ckl(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb), "transb");
        cublasLtMatmulPreference_t pref = nullptr;
        ckl(cublasLtMatmulPreferenceCreate(&pref), "preference");
        const std::uint64_t ws = lt_ws_bytes;
        ckl(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws), "ws");
        const std::uint32_t al = static_cast<std::uint32_t>(a.align);
        const cublasLtMatmulPreferenceAttributes_t align_attr[4] = {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                                                                    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                                                                    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                                                                    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES};
        for (int i = 0; i < 4; ++i)
            ckl(cublasLtMatmulPreferenceSetAttribute(pref, align_attr[i], &al, sizeof al), "alignment");
        int got = 0;
        const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt,
                                                                 pl.desc,
                                                                 strided ? a.sla : a.la,
                                                                 strided ? a.slb : a.lb,
                                                                 strided ? a.slc : a.lc,
                                                                 strided ? a.slc : a.lc,
                                                                 pref,
                                                                 std::min(LtCands::kMax, std::max(1, top_n)),
                                                                 cand.r,
                                                                 &got);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st == CUBLAS_STATUS_SUCCESS)
            for (int i = 0; i < got; ++i)
                if (cand.r[i].state == CUBLAS_STATUS_SUCCESS)
                    cand.r[cand.n++] = cand.r[i];
        pl.ok = cand.n > 0;
        if (pl.ok)
            pl.first = pl.best = cand.r[0].algo;
        return pl;
    }

    cublasStatus_t lt_call(cudaStream_t st,
                           void* ws,
                           const Run& r,
                           std::size_t b,
                           const Aux& a,
                           bool strided,
                           const LtPlan& pl,
                           const cublasLtMatmulAlgo_t& algo) {
        const double one = 1.0;
        const std::size_t i0 = b + static_cast<std::size_t>(r.lo);
        if (strided)
            return cublasLtMatmul(lt,
                                  pl.desc,
                                  &r.alpha,
                                  hbp[i0],
                                  a.sla,
                                  ha[i0],
                                  a.slb,
                                  &one,
                                  hc[i0],
                                  a.slc,
                                  hc[i0],
                                  a.slc,
                                  &algo,
                                  ws,
                                  lt_ws_bytes,
                                  st);
        return cublasLtMatmul(lt,
                              pl.desc,
                              &r.alpha,
                              dB + i0,
                              a.la,
                              dA + i0,
                              a.lb,
                              &one,
                              dC + i0,
                              a.lc,
                              dC + i0,
                              a.lc,
                              &algo,
                              ws,
                              lt_ws_bytes,
                              st);
    }

    // The best of reps timings of one run on the default stream after one warm-up (lt: with that
    // cuBLASLt plan and algorithm, else cublasDgemmBatched); infinity when the call fails.
    double time_run(const Run& r,
                    std::size_t b,
                    const Aux& a,
                    bool strided,
                    const LtPlan* pl,
                    const cublasLtMatmulAlgo_t* algo,
                    int reps) {
        float best = std::numeric_limits<float>::infinity();
        for (int rep = -1; rep < std::max(1, reps); ++rep) {
            ck(cudaEventRecord(t0, 0), "t0");
            const cublasStatus_t st =
                pl ? lt_call(0, lt_ws.back(), r, b, a, strided, *pl, *algo) : batched_st(h0, r, b);
            if (st != CUBLAS_STATUS_SUCCESS) {
                cudaGetLastError();
                cudaDeviceSynchronize();
                return std::numeric_limits<double>::infinity();
            }
            ck(cudaEventRecord(t1, 0), "t1");
            ck(cudaEventSynchronize(t1), "sync t1");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
            if (rep >= 0)
                best = std::min(best, ms);
        }
        return best * 1e-3;
    }

    // The same for the legacy strided batched GEMM of a strided run.
    double time_run_strided(const Run& r, std::size_t b, const Aux& a, int reps) {
        float best = std::numeric_limits<float>::infinity();
        for (int rep = -1; rep < std::max(1, reps); ++rep) {
            ck(cudaEventRecord(t0, 0), "t0");
            if (strided_st(h0, r, b, a) != CUBLAS_STATUS_SUCCESS) {
                cudaGetLastError();
                return std::numeric_limits<double>::infinity();
            }
            ck(cudaEventRecord(t1, 0), "t1");
            ck(cudaEventSynchronize(t1), "sync t1");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
            if (rep >= 0)
                best = std::min(best, ms);
        }
        return best * 1e-3;
    }

    // Issue::Gather: the run as strided batched GEMMs, the operands without a fixed stride gathered
    // into the lane's scratch (C written there with beta 0 and then added onto its blocks), in
    // pieces that fit the scratch.
    void gather_run(cublasHandle_t h, cudaStream_t st, int slot, const Run& r, std::size_t b, const Aux& a) {
        if (a.strided) {
            ckb(strided_st(h, r, b, a), "strided gemm");
            return;
        }
        const int ra = r.ta ? r.k : r.m, ca = r.ta ? r.m : r.k; // A as stored, row-major
        const int rb = r.tb ? r.n : r.k, cb = r.tb ? r.k : r.n;
        const bool ga = !a.oka, gb = !a.okb, gc = !a.okc;
        const long na = ga ? static_cast<long>(ra) * ca : 0, nb = gb ? static_cast<long>(rb) * cb : 0,
                   nc = gc ? static_cast<long>(r.m) * r.n : 0;
        const long per = std::max(1L, na + nb + nc);
        double*& scr = gscr[static_cast<std::size_t>(slot)];
        if (!scr)
            ck(cudaMalloc(&scr, static_cast<std::size_t>(gather_cap) * sizeof(double)), "gather scratch");
        const int piece = static_cast<int>(std::max(1L, std::min(65535L, gather_cap / per)));
        if (per > gather_cap)
            throw std::runtime_error("replay: a GEMM larger than the gather scratch");
        auto blocks = [](long n) { return static_cast<unsigned>(std::min(1024L, (n + 255) / 256)); };
        const double one = 1.0, zero = 0.0;
        for (int e0 = r.lo; e0 < r.hi; e0 += piece) {
            const int cnt = std::min(piece, r.hi - e0);
            const std::size_t i0 = b + static_cast<std::size_t>(e0);
            double* pa = scr;
            double* pb = pa + na * cnt;
            double* pc = pb + nb * cnt;
            if (ga)
                gather_kernel<<<dim3(blocks(na), static_cast<unsigned>(cnt)), 256, 0, st>>>(dA + i0, pa, ra, ca, r.lda);
            if (gb)
                gather_kernel<<<dim3(blocks(nb), static_cast<unsigned>(cnt)), 256, 0, st>>>(dB + i0, pb, rb, cb, r.ldb);
            ckb(cublasDgemmStridedBatched(h,
                                          op(r.tb),
                                          op(r.ta),
                                          r.n,
                                          r.m,
                                          r.k,
                                          &r.alpha,
                                          gb ? pb : hbp[i0],
                                          gb ? cb : r.ldb,
                                          gb ? nb : a.sb,
                                          ga ? pa : ha[i0],
                                          ga ? ca : r.lda,
                                          ga ? na : a.sa,
                                          gc ? &zero : &one,
                                          gc ? pc : hc[i0],
                                          gc ? r.n : r.ldc,
                                          gc ? nc : a.sc,
                                          cnt),
                "gather strided gemm");
            if (gc)
                scatter_add_kernel<<<dim3(blocks(nc), static_cast<unsigned>(cnt)), 256, 0, st>>>(pc,
                                                                                                 dC + i0,
                                                                                                 r.m,
                                                                                                 r.n,
                                                                                                 r.ldc);
        }
    }

    // Issue::Twins: a run and its partner (the entries right after its own) as two groups of one
    // grouped GEMM.
    void twin_grouped(cublasHandle_t h, const Run& r, const Run& q, std::size_t b) {
        if (q.lo != r.hi)
            throw std::runtime_error("replay: a twin run must follow its partner");
        cublasOperation_t ta[2] = {op(r.tb), op(q.tb)}, tb[2] = {op(r.ta), op(q.ta)};
        int m[2] = {r.n, q.n}, n[2] = {r.m, q.m}, k[2] = {r.k, q.k};
        int lda[2] = {r.ldb, q.ldb}, ldb[2] = {r.lda, q.lda}, ldc[2] = {r.ldc, q.ldc};
        int sz[2] = {r.hi - r.lo, q.hi - q.lo};
        double al[2] = {r.alpha, q.alpha}, be[2] = {1.0, 1.0};
        ckb(cublasDgemmGroupedBatched(h,
                                      ta,
                                      tb,
                                      m,
                                      n,
                                      k,
                                      al,
                                      dB + b + r.lo,
                                      lda,
                                      dA + b + r.lo,
                                      ldb,
                                      be,
                                      dC + b + r.lo,
                                      ldc,
                                      2,
                                      sz),
            "twin grouped gemm");
    }

    // One run on lane `lane` (−1: the default stream) the way `is` issues it.
    void issue_run(int lane, const Step& s, std::size_t si, std::size_t ri, std::size_t b, Issue is) {
        const Run& r = s.runs[ri];
        cublasHandle_t h = lane < 0 ? h0 : hb[static_cast<std::size_t>(lane)];
        cudaStream_t st = lane < 0 ? s0 : str[static_cast<std::size_t>(lane)];
        const int slot = lane < 0 ? lanes : lane;
        switch (is) {
            case Issue::Hybrid:
                if (2.0 * r.m * r.n * r.k >= single_flops)
                    single(h, r, b);
                else
                    batched(h, r, b);
                return;
            case Issue::Strided:
                if (aux[si][ri].strided)
                    ckb(strided_st(h, r, b, aux[si][ri]), "strided gemm");
                else
                    batched(h, r, b);
                return;
            case Issue::Lt:
            case Issue::LtStrided: {
                const Aux& a = aux[si][ri];
                const bool sd = is == Issue::LtStrided && a.strided;
                const auto it = lt_plans.find(key_of(r, a, sd));
                if (it == lt_plans.end() || !it->second.ok) {
                    if (sd)
                        ckb(strided_st(h, r, b, a), "strided gemm");
                    else
                        batched(h, r, b);
                    return;
                }
                const LtPlan& pl = it->second;
                if (lt_tuned == 2 && !(pl.t_best < pl.t_batched)) {
                    if (sd)
                        ckb(strided_st(h, r, b, a), "strided gemm");
                    else
                        batched(h, r, b);
                    return;
                }
                ckl(lt_call(st, lt_ws[static_cast<std::size_t>(slot)], r, b, a, sd, pl, lt_tuned ? pl.best : pl.first),
                    "matmul");
                return;
            }
            case Issue::Gather:
                gather_run(h, st, slot, r, b, aux[si][ri]);
                return;
            case Issue::Twins:
                if (r.pair == -2)
                    return;
                if (r.pair >= 0)
                    twin_grouped(h, r, s.runs[static_cast<std::size_t>(r.pair)], b);
                else
                    batched(h, r, b);
                return;
            default:
                batched(h, r, b);
        }
    }

    void fork() {
        ck(cudaEventRecord(fork_ev, s0), "fork");
        for (int s = 0; s < lanes; ++s)
            ck(cudaStreamWaitEvent(str[static_cast<std::size_t>(s)], fork_ev, 0), "fork wait");
    }
    void join() {
        for (int s = 0; s < lanes; ++s) {
            ck(cudaEventRecord(ev[static_cast<std::size_t>(s)], str[static_cast<std::size_t>(s)]), "join");
            ck(cudaStreamWaitEvent(s0, ev[static_cast<std::size_t>(s)], 0), "join wait");
        }
    }

    // A step's runs as the executor issues them: one call per run on its lane, the lanes joined at
    // colour boundaries; a single run goes to the default stream.
    void issue_lanes(const Step& s, std::size_t si, std::size_t b, Issue is) {
        if (s.runs.empty())
            return;
        if (s.runs.size() == 1) {
            issue_run(-1, s, si, 0, b, is);
            return;
        }
        fork();
        for (std::size_t ri = 0; ri < s.runs.size(); ++ri) {
            const Run& r = s.runs[ri];
            if (r.join) {
                join();
                fork();
            }
            issue_run(r.lane % lanes, s, si, ri, b, is);
        }
        join();
    }
    void issue(const Step& s, std::size_t si, std::size_t b, Issue is) {
        if (is == Issue::Grouped)
            issue_grouped(s, b);
        else if (is == Issue::Fused) {
            tile::launch(fused[si].tiles, fused[si].n, fused[si].prods, s0, tile_min_blocks, tile_carveout);
            ck(cudaGetLastError(), "fused tile kernel");
        }
        else
            issue_lanes(s, si, b, is);
    }

    // One grouped GEMM per colour segment of the step, on the default stream: every run a group.
    void issue_grouped(const Step& s, std::size_t b) {
        std::size_t r0 = 0;
        while (r0 < s.runs.size()) {
            std::size_t r1 = r0 + 1;
            while (r1 < s.runs.size() && !s.runs[r1].join)
                ++r1;
            const int g = static_cast<int>(r1 - r0);
            std::vector<cublasOperation_t> ta(g), tb(g);
            std::vector<int> m(g), n(g), k(g), lda(g), ldb(g), ldc(g), sz(g);
            std::vector<double> al(g), be(g, 1.0);
            for (int i = 0; i < g; ++i) {
                const Run& r = s.runs[r0 + static_cast<std::size_t>(i)];
                ta[i] = op(r.tb); // column-major: A is our B
                tb[i] = op(r.ta);
                m[i] = r.n;
                n[i] = r.m;
                k[i] = r.k;
                lda[i] = r.ldb;
                ldb[i] = r.lda;
                ldc[i] = r.ldc;
                al[i] = r.alpha;
                sz[i] = r.hi - r.lo;
            }
            const std::size_t lo = b + static_cast<std::size_t>(s.runs[r0].lo);
            ckb(cublasDgemmGroupedBatched(h0,
                                          ta.data(),
                                          tb.data(),
                                          m.data(),
                                          n.data(),
                                          k.data(),
                                          al.data(),
                                          dB + lo,
                                          lda.data(),
                                          dA + lo,
                                          ldb.data(),
                                          be.data(),
                                          dC + lo,
                                          ldc.data(),
                                          g,
                                          sz.data()),
                "grouped gemm");
            r0 = r1;
        }
    }

    void zero(const Ref& r, long n) {
        if (n > 0)
            ck(cudaMemsetAsync(at(r), 0, static_cast<std::size_t>(n) * sizeof(double), s0), "zero");
    }
};

Device::Device(const std::vector<long>& buf_len, int device, int max_lanes) : impl_(new Impl) {
    Impl& im = *impl_;
    ck(cudaSetDevice(device), "set device");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, device), "device properties");
    im.name = prop.name;
    im.lanes = std::max(1, max_lanes);
    im.str.resize(static_cast<std::size_t>(im.lanes));
    im.hb.resize(static_cast<std::size_t>(im.lanes));
    im.ev.resize(static_cast<std::size_t>(im.lanes));
    for (int i = 0; i < im.lanes; ++i) {
        ck(cudaStreamCreateWithFlags(&im.str[static_cast<std::size_t>(i)], cudaStreamNonBlocking), "stream");
        ck(cudaEventCreateWithFlags(&im.ev[static_cast<std::size_t>(i)], cudaEventDisableTiming), "event");
        ckb(cublasCreate(&im.hb[static_cast<std::size_t>(i)]), "cublasCreate");
        ckb(cublasSetStream(im.hb[static_cast<std::size_t>(i)], im.str[static_cast<std::size_t>(i)]), "set stream");
    }
    ck(cudaEventCreateWithFlags(&im.fork_ev, cudaEventDisableTiming), "event");
    ckl(cublasLtCreate(&im.lt), "cublasLtCreate");
    im.lt_ws.assign(static_cast<std::size_t>(im.lanes) + 1, nullptr);
    for (void*& w : im.lt_ws)
        ck(cudaMalloc(&w, im.lt_ws_bytes), "malloc lt workspace");
    im.gscr.assign(static_cast<std::size_t>(im.lanes) + 1, nullptr);
    ck(cudaEventCreate(&im.t0), "event");
    ck(cudaEventCreate(&im.t1), "event");
    ckb(cublasCreate(&im.h0), "cublasCreate");
    im.len = buf_len;
    for (std::size_t b = 0; b < buf_len.size(); ++b) {
        double* p = nullptr;
        const long n = std::max(1L, buf_len[b]);
        ck(cudaMalloc(&p, static_cast<std::size_t>(n) * sizeof(double)), "malloc buffer");
        fill_kernel<<<1024, 256>>>(p, n, static_cast<unsigned>(b * 7919 + 1));
        im.buf.push_back(p);
    }
    ck(cudaDeviceSynchronize(), "fill");
}

Device::~Device() {
    Impl& im = *impl_;
    for (double* p : im.buf)
        cudaFree(p);
    im.drop_aux();
    im.drop_fused();
    for (std::map<LtKey, Impl::LtPlan>::iterator it = im.lt_plans.begin(); it != im.lt_plans.end(); ++it)
        if (it->second.desc)
            cublasLtMatmulDescDestroy(it->second.desc);
    for (void* w : im.lt_ws)
        cudaFree(w);
    for (double* g : im.gscr)
        cudaFree(g);
    if (im.lt)
        cublasLtDestroy(im.lt);
    cudaFree(im.dA);
    cudaFree(im.dB);
    cudaFree(im.dC);
    delete impl_;
}

std::string Device::describe() const {
    int rt = 0;
    cudaRuntimeGetVersion(&rt);
    int bl = 0;
    cublasGetVersion(impl_->h0, &bl);
    return impl_->name + " · CUDA runtime " + std::to_string(rt) + " · cuBLAS " + std::to_string(bl) + " · cuTENSOR "
           + std::to_string(cutensor_version());
}

Timing Device::run(const Program& p, const Options& o) {
    Impl& im = *impl_;
    im.bind(p);
    if (o.issue == Issue::Lt || o.issue == Issue::LtStrided || o.issue == Issue::Strided || o.issue == Issue::Gather)
        im.prepare_aux(p);
    if (o.issue == Issue::Fused)
        im.prepare_fused(p);
    im.tile_min_blocks = o.tile_min_blocks;
    im.tile_carveout = o.tile_carveout;
    im.single_flops = o.single_flops;
    im.lt_tuned = o.lt_tuned;
    if (o.gather_cap != im.gather_cap) {
        for (double*& g : im.gscr) {
            cudaFree(g);
            g = nullptr;
        }
        im.gather_cap = o.gather_cap;
    }
    Timing t;
    t.best_s = std::numeric_limits<double>::infinity();
    double sum = 0;
    const int reps = std::max(1, o.reps);
    if (o.issue == Issue::Graph) {
        cudaStream_t cs = nullptr;
        ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "capture stream");
        im.s0 = cs;
        ckb(cublasSetStream(im.h0, cs), "set stream");
        std::vector<cudaGraphExec_t> ge;
        const auto capture = [&](std::size_t s0, std::size_t s1) {
            cudaGraph_t g = nullptr;
            ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "begin capture");
            for (std::size_t s = s0; s < s1; ++s) {
                im.zero(p[s].zero, p[s].zero_len);
                im.issue(p[s], s, im.base[s], Issue::Batched);
            }
            ck(cudaStreamEndCapture(cs, &g), "end capture");
            cudaGraphExec_t x = nullptr;
            ck(cudaGraphInstantiate(&x, g, 0), "instantiate graph");
            ck(cudaGraphDestroy(g), "destroy graph");
            ge.push_back(x);
        };
        const double c0 = now();
        if (o.sync_steps)
            for (std::size_t s = 0; s < p.size(); ++s)
                capture(s, s + 1);
        else
            capture(0, p.size());
        ck(cudaDeviceSynchronize(), "capture");
        t.capture_s = now() - c0;
        for (int rep = -1; rep < reps; ++rep) {
            std::vector<double> st(p.size(), 0.0);
            double pass = 0, gemm = 0;
            if (o.sync_steps) {
                const double a0 = now();
                for (std::size_t s = 0; s < p.size(); ++s) {
                    const double q0 = now();
                    ck(cudaGraphLaunch(ge[s], cs), "launch graph");
                    ck(cudaStreamSynchronize(cs), "sync");
                    st[s] = now() - q0;
                    gemm += st[s];
                }
                pass = now() - a0;
            }
            else {
                ck(cudaEventRecord(im.t0, cs), "t0");
                ck(cudaGraphLaunch(ge[0], cs), "launch graph");
                ck(cudaEventRecord(im.t1, cs), "t1");
                ck(cudaEventSynchronize(im.t1), "sync t1");
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, im.t0, im.t1), "elapsed");
                pass = ms * 1e-3;
            }
            ck(cudaGetLastError(), "replay pass");
            if (rep < 0)
                continue;
            sum += pass;
            if (pass < t.best_s) {
                t.best_s = pass;
                t.gemm_s = gemm;
                t.step_s = st;
            }
        }
        for (cudaGraphExec_t x : ge)
            cudaGraphExecDestroy(x);
        ck(cudaStreamSynchronize(cs), "sync");
        im.s0 = 0;
        ckb(cublasSetStream(im.h0, 0), "set stream");
        ck(cudaStreamDestroy(cs), "destroy stream");
        t.mean_s = sum / reps;
        return t;
    }
    for (int rep = -1; rep < reps; ++rep) { // rep −1: warm-up
        std::vector<double> st(p.size(), 0.0);
        double pass = 0, gemm = 0;
        if (o.sync_steps) {
            const double a0 = now();
            for (std::size_t s = 0; s < p.size(); ++s) {
                im.zero(p[s].zero, p[s].zero_len);
                ck(cudaStreamSynchronize(0), "sync");
                const double s0 = now();
                im.issue(p[s], s, im.base[s], o.issue);
                ck(cudaStreamSynchronize(0), "sync");
                st[s] = now() - s0;
                gemm += st[s];
            }
            pass = now() - a0;
        }
        else {
            ck(cudaEventRecord(im.t0, 0), "t0");
            for (std::size_t s = 0; s < p.size(); ++s) {
                im.zero(p[s].zero, p[s].zero_len);
                im.issue(p[s], s, im.base[s], o.issue);
            }
            ck(cudaEventRecord(im.t1, 0), "t1");
            ck(cudaEventSynchronize(im.t1), "sync t1");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, im.t0, im.t1), "elapsed");
            pass = ms * 1e-3;
        }
        ck(cudaGetLastError(), "replay pass");
        if (rep < 0)
            continue;
        sum += pass;
        if (pass < t.best_s) {
            t.best_s = pass;
            t.gemm_s = gemm;
            t.step_s = st;
        }
    }
    t.mean_s = sum / reps;
    return t;
}

std::vector<std::vector<double>> Device::per_run(const Program& p, int reps) {
    Impl& im = *impl_;
    im.bind(p);
    std::size_t most = 0;
    for (const Step& s : p)
        most = std::max(most, s.runs.size());
    std::vector<cudaEvent_t> ev(most + 1);
    for (cudaEvent_t& e : ev)
        ck(cudaEventCreate(&e), "event");
    std::vector<std::vector<double>> out(p.size());
    for (std::size_t s = 0; s < p.size(); ++s) {
        const Step& st = p[s];
        out[s].assign(st.runs.size(), std::numeric_limits<double>::infinity());
        for (int rep = -1; rep < std::max(1, reps); ++rep) {
            im.zero(st.zero, st.zero_len);
            for (std::size_t r = 0; r < st.runs.size(); ++r) {
                ck(cudaEventRecord(ev[r], 0), "event");
                im.batched(im.h0, st.runs[r], im.base[s]);
            }
            ck(cudaEventRecord(ev[st.runs.size()], 0), "event");
            ck(cudaEventSynchronize(ev[st.runs.size()]), "sync");
            if (rep < 0)
                continue;
            for (std::size_t r = 0; r < st.runs.size(); ++r) {
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, ev[r], ev[r + 1]), "elapsed");
                out[s][r] = std::min(out[s][r], ms * 1e-3);
            }
        }
    }
    for (cudaEvent_t& e : ev)
        cudaEventDestroy(e);
    return out;
}

double Device::dense_tf(int n) {
    Impl& im = *impl_;
    double *a = nullptr, *b = nullptr, *c = nullptr;
    const std::size_t sz = static_cast<std::size_t>(n) * n;
    ck(cudaMalloc(&a, sz * sizeof(double)), "malloc dense");
    ck(cudaMalloc(&b, sz * sizeof(double)), "malloc dense");
    ck(cudaMalloc(&c, sz * sizeof(double)), "malloc dense");
    fill_kernel<<<1024, 256>>>(a, static_cast<long>(sz), 11);
    fill_kernel<<<1024, 256>>>(b, static_cast<long>(sz), 13);
    const double one = 1.0, zero = 0.0;
    float best = std::numeric_limits<float>::infinity();
    for (int rep = 0; rep < 4; ++rep) {
        ck(cudaEventRecord(im.t0, 0), "t0");
        ckb(cublasDgemm(im.h0, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, a, n, b, n, &zero, c, n), "dense gemm");
        ck(cudaEventRecord(im.t1, 0), "t1");
        ck(cudaEventSynchronize(im.t1), "sync");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, im.t0, im.t1), "elapsed");
        if (rep)
            best = std::min(best, ms);
    }
    cudaFree(a);
    cudaFree(b);
    cudaFree(c);
    return 2.0 * n * double(n) * n / (best * 1e-3) / 1e12;
}

double Device::batch_tf(int m, int n, int k, int count, int mode) {
    Impl& im = *impl_;
    const std::size_t sa = static_cast<std::size_t>(m) * k, sb = static_cast<std::size_t>(k) * n,
                      sc = static_cast<std::size_t>(m) * n;
    double *a = nullptr, *b = nullptr, *c = nullptr;
    ck(cudaMalloc(&a, sa * count * sizeof(double)), "malloc batch");
    ck(cudaMalloc(&b, sb * count * sizeof(double)), "malloc batch");
    ck(cudaMalloc(&c, sc * count * sizeof(double)), "malloc batch");
    fill_kernel<<<1024, 256>>>(a, static_cast<long>(sa * count), 17);
    fill_kernel<<<1024, 256>>>(b, static_cast<long>(sb * count), 19);
    std::vector<const double*> ha(static_cast<std::size_t>(count)), hb(static_cast<std::size_t>(count));
    std::vector<double*> hc(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        ha[static_cast<std::size_t>(i)] = a + sa * i;
        hb[static_cast<std::size_t>(i)] = b + sb * i;
        hc[static_cast<std::size_t>(i)] = c + sc * i;
    }
    const double** da = nullptr;
    const double** db = nullptr;
    double** dc = nullptr;
    ck(cudaMalloc(&da, count * sizeof(double*)), "malloc ptr");
    ck(cudaMalloc(&db, count * sizeof(double*)), "malloc ptr");
    ck(cudaMalloc(&dc, count * sizeof(double*)), "malloc ptr");
    ck(cudaMemcpy(da, ha.data(), count * sizeof(double*), cudaMemcpyHostToDevice), "H2D");
    ck(cudaMemcpy(db, hb.data(), count * sizeof(double*), cudaMemcpyHostToDevice), "H2D");
    ck(cudaMemcpy(dc, hc.data(), count * sizeof(double*), cudaMemcpyHostToDevice), "H2D");
    const double one = 1.0;
    float best = std::numeric_limits<float>::infinity();
    for (int rep = 0; rep < 4; ++rep) {
        ck(cudaEventRecord(im.t0, 0), "t0");
        if (mode == 0)
            ckb(cublasDgemmBatched(im.h0, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, db, n, da, k, &one, dc, n, count),
                "batch");
        else if (mode == 1)
            for (int i = 0; i < count; ++i)
                ckb(cublasDgemm(im.h0,
                                CUBLAS_OP_N,
                                CUBLAS_OP_N,
                                n,
                                m,
                                k,
                                &one,
                                hb[static_cast<std::size_t>(i)],
                                n,
                                ha[static_cast<std::size_t>(i)],
                                k,
                                &one,
                                hc[static_cast<std::size_t>(i)],
                                n),
                    "single");
        else {
            const cublasOperation_t t = CUBLAS_OP_N;
            ckb(cublasDgemmGroupedBatched(im.h0, &t, &t, &n, &m, &k, &one, db, &n, da, &k, &one, dc, &n, 1, &count),
                "grouped");
        }
        ck(cudaEventRecord(im.t1, 0), "t1");
        ck(cudaEventSynchronize(im.t1), "sync");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, im.t0, im.t1), "elapsed");
        if (rep)
            best = std::min(best, ms);
    }
    for (void* p : {static_cast<void*>(a),
                    static_cast<void*>(b),
                    static_cast<void*>(c),
                    static_cast<void*>(da),
                    static_cast<void*>(db),
                    static_cast<void*>(dc)})
        cudaFree(p);
    return 2.0 * m * double(n) * k * count / (best * 1e-3) / 1e12;
}

LtTuning Device::tune_lt(const Program& p, int top_n, int reps) {
    Impl& im = *impl_;
    im.prepare_aux(p);
    LtTuning t;
    const double w0 = now();
    std::map<LtKey, int> seen;
    for (std::size_t s = 0; s < p.size(); ++s)
        for (std::size_t r = 0; r < p[s].runs.size(); ++r)
            for (int sd = 0; sd < 2; ++sd) {
                const Run& run = p[s].runs[r];
                const Impl::Aux& a = im.aux[s][r];
                if (sd && !a.strided)
                    continue;
                const LtKey key = im.key_of(run, a, sd != 0);
                if (!seen.emplace(key, 1).second)
                    continue;
                if (!sd)
                    ++t.keys;
                LtCands cand;
                Impl::LtPlan& pl = im.plan_for(key, a, sd != 0, top_n, cand);
                if (!pl.ok) {
                    if (!sd)
                        ++t.unsupported;
                    continue;
                }
                const std::size_t b = im.base[s];
                if (cand.n > 0) {
                    double best = std::numeric_limits<double>::infinity();
                    int bi = 0;
                    for (int c = 0; c < cand.n; ++c) {
                        const double x = im.time_run(run, b, a, sd != 0, &pl, &cand.r[c].algo, reps);
                        ++t.candidates;
                        if (x < best) {
                            best = x;
                            bi = c;
                        }
                    }
                    if (best == std::numeric_limits<double>::infinity()) {
                        pl.ok = false;
                        if (!sd)
                            ++t.unsupported;
                        continue;
                    }
                    pl.best = cand.r[bi].algo;
                    if (bi && !sd)
                        ++t.not_first;
                }
                pl.t_best = im.time_run(run, b, a, sd != 0, &pl, &pl.best, reps);
                pl.t_batched =
                    sd ? im.time_run_strided(run, b, a, reps) : im.time_run(run, b, a, false, nullptr, nullptr, reps);
                if (sd)
                    continue;
                t.best_s += pl.t_best;
                t.first_s += im.time_run(run, b, a, false, &pl, &pl.first, reps);
                t.batched_s += pl.t_batched;
            }
    t.search_s = now() - w0;
    return t;
}

StrideStats Device::strides(const Program& p) {
    Impl& im = *impl_;
    im.prepare_aux(p);
    StrideStats st;
    for (std::size_t s = 0; s < p.size(); ++s)
        for (std::size_t r = 0; r < p[s].runs.size(); ++r) {
            const Run& x = p[s].runs[r];
            const Impl::Aux& a = im.aux[s][r];
            const long cnt = x.hi - x.lo;
            const double f = 2.0 * x.m * x.n * x.k * cnt;
            ++st.runs;
            st.entries += cnt;
            st.flops += f;
            st.a_ok += a.oka;
            st.b_ok += a.okb;
            st.c_ok += a.okc;
            if (a.strided) {
                ++st.strided_runs;
                st.strided_entries += cnt;
                st.strided_flops += f;
            }
        }
    return st;
}

void Device::exec_step(const Program& p, std::size_t s, Issue issue, int lt_tuned) {
    const Program one{p.at(s)};
    Options o;
    o.reps = 1;
    o.issue = issue;
    o.lt_tuned = lt_tuned;
    run(one, o);
    impl_->bound = nullptr;
    impl_->drop_aux();
    impl_->drop_fused();
}

void Device::exec_cutensor_step(const std::vector<BsStep>& steps, std::size_t s, bool reproducible) {
    const std::vector<BsStep> one{steps.at(s)};
    Options o;
    o.reps = 1;
    const BsTiming t = run_cutensor(one, o, reproducible);
    if (t.failed)
        throw std::runtime_error("cuTENSOR refused a contraction: " + t.error);
}

double Device::run_gather(const Gather& g, int reps) {
    Impl& im = *impl_;
    const std::size_t ng = g.soff.size();
    if (ng == 0 || g.chunk_lo.size() < 2)
        return 0.0;
    // the executor's descriptor layout: soff, len, elo, ehi, the work-chunk prefix (+ its total), nt
    std::vector<int> gi(6 * ng + 1);
    long acc = 0;
    for (std::size_t i = 0; i < ng; ++i) {
        gi[i] = g.soff[i];
        gi[ng + i] = g.len[i];
        gi[2 * ng + i] = g.elo[i];
        gi[3 * ng + i] = g.ehi[i];
        gi[4 * ng + i] = static_cast<int>(acc);
        acc += (g.len[i] + gather::kRedChunk - 1) / gather::kRedChunk;
    }
    gi[5 * ng] = static_cast<int>(acc);
    std::copy(g.nt.begin(), g.nt.end(), gi.begin() + 5 * static_cast<long>(ng) + 1);
    int *d = nullptr, *dv = nullptr;
    double* dz = nullptr;
    ck(cudaMalloc(&d, gi.size() * sizeof(int)), "malloc gather groups");
    ck(cudaMalloc(&dv, g.voff.size() * sizeof(int)), "malloc gather sources");
    ck(cudaMalloc(&dz, g.zeta.size() * sizeof(double)), "malloc gather weights");
    ck(cudaMemcpy(d, gi.data(), gi.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D gather groups");
    ck(cudaMemcpy(dv, g.voff.data(), g.voff.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D gather sources");
    ck(cudaMemcpy(dz, g.zeta.data(), g.zeta.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D gather weights");
    const double* psi = im.buf[static_cast<std::size_t>(g.psi_buf)];
    const double* u = im.buf[static_cast<std::size_t>(g.u_buf)];
    double* v = im.buf[static_cast<std::size_t>(g.v_buf)];
    const auto pass = [&] {
        for (std::size_t c = 0; c + 1 < g.chunk_lo.size(); ++c) {
            const int lo = g.chunk_lo[c], hi = g.chunk_lo[c + 1];
            if (hi <= lo)
                continue;
            const long nchunk = static_cast<long>(gi[4 * ng + static_cast<std::size_t>(hi)]) - gi[4 * ng + lo];
            const int blocks = static_cast<int>(std::min<long>(nchunk > 0 ? nchunk : 1, 131072));
            gather::red_gather_kernel<<<blocks, 128>>>(psi,
                                                       u,
                                                       v,
                                                       d + lo,
                                                       d + ng + lo,
                                                       d + 2 * ng + lo,
                                                       d + 3 * ng + lo,
                                                       d + 4 * ng + lo,
                                                       dv,
                                                       dz,
                                                       nullptr,
                                                       nullptr,
                                                       d + 5 * ng + 1 + lo,
                                                       hi - lo,
                                                       nchunk,
                                                       1,
                                                       /*assign=*/1);
        }
    };
    pass();
    ck(cudaDeviceSynchronize(), "gather warm-up");
    float best = std::numeric_limits<float>::infinity();
    for (int rep = 0; rep < std::max(1, reps); ++rep) {
        ck(cudaEventRecord(im.t0, 0), "t0");
        pass();
        ck(cudaEventRecord(im.t1, 0), "t1");
        ck(cudaEventSynchronize(im.t1), "sync");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, im.t0, im.t1), "elapsed");
        best = std::min(best, ms);
    }
    ck(cudaGetLastError(), "gather kernel");
    cudaFree(d);
    cudaFree(dv);
    cudaFree(dz);
    return best * 1e-3;
}

std::vector<double> Device::read(const Ref& r, long n) const {
    std::vector<double> h(static_cast<std::size_t>(std::max(0L, n)));
    if (n > 0)
        ck(cudaMemcpy(h.data(), impl_->at(r), h.size() * sizeof(double), cudaMemcpyDeviceToHost), "read");
    return h;
}

#ifdef COMPOP_HAVE_CUTENSOR

std::size_t Device::cutensor_version() {
    return cutensorGetVersion();
}

BsTiming Device::run_cutensor(const std::vector<BsStep>& steps, const Options& o, bool reproducible) {
    Impl& im = *impl_;
    BsTiming out;
    cutensorHandle_t th = nullptr;
    if (cutensorCreate(&th) != CUTENSOR_STATUS_SUCCESS)
        throw std::runtime_error("cutensorCreate failed");
    struct Ready {
        cutensorPlan_t plan = nullptr;
        cutensorOperationDescriptor_t op = nullptr;
        cutensorBlockSparseTensorDescriptor_t da = nullptr, db = nullptr, dc = nullptr;
        std::vector<const void*> a, b, c;
        std::vector<void*> d;
        double alpha = 1.0;
    };
    std::vector<std::vector<Ready>> ready(steps.size());
    const double s0 = now();
    auto desc = [&](const BsTensor& t, cutensorBlockSparseTensorDescriptor_t* d) {
        return cutensorCreateBlockSparseTensorDescriptor(th,
                                                         d,
                                                         static_cast<std::uint32_t>(t.sections.size()),
                                                         static_cast<std::uint64_t>(t.block.size()),
                                                         t.sections.data(),
                                                         t.extent.data(),
                                                         t.coord.data(),
                                                         t.stride.data(),
                                                         CUDA_R_64F);
    };
    for (std::size_t s = 0; s < steps.size(); ++s) {
        for (const BsContraction& c : steps[s].list) {
            Ready r;
            r.alpha = c.alpha;
            cutensorStatus_t st = desc(c.a, &r.da);
            if (st == CUTENSOR_STATUS_SUCCESS)
                st = desc(c.b, &r.db);
            if (st == CUTENSOR_STATUS_SUCCESS)
                st = desc(c.c, &r.dc);
            if (st == CUTENSOR_STATUS_SUCCESS)
                st = cutensorCreateBlockSparseContraction(th,
                                                          &r.op,
                                                          r.da,
                                                          c.mode_a.data(),
                                                          CUTENSOR_OP_IDENTITY,
                                                          r.db,
                                                          c.mode_b.data(),
                                                          CUTENSOR_OP_IDENTITY,
                                                          r.dc,
                                                          c.mode_c.data(),
                                                          CUTENSOR_OP_IDENTITY,
                                                          r.dc,
                                                          c.mode_c.data(),
                                                          CUTENSOR_COMPUTE_DESC_64F);
            if (st == CUTENSOR_STATUS_SUCCESS && reproducible) {
                const std::int32_t on = 1;
                st = cutensorOperationDescriptorSetAttribute(th,
                                                             r.op,
                                                             CUTENSOR_OPERATION_DESCRIPTOR_BLOCKSPARSE_REPRODUCIBLE,
                                                             &on,
                                                             sizeof on);
            }
            cutensorPlanPreference_t pref = nullptr;
            std::uint64_t ws = 0;
            if (st == CUTENSOR_STATUS_SUCCESS)
                st = cutensorCreatePlanPreference(th, &pref, CUTENSOR_ALGO_DEFAULT, CUTENSOR_JIT_MODE_NONE);
            if (st == CUTENSOR_STATUS_SUCCESS)
                st = cutensorEstimateWorkspaceSize(th, r.op, pref, CUTENSOR_WORKSPACE_DEFAULT, &ws);
            if (st == CUTENSOR_STATUS_SUCCESS)
                st = cutensorCreatePlan(th, &r.plan, r.op, pref, ws);
            if (pref)
                cutensorDestroyPlanPreference(pref);
            if (st != CUTENSOR_STATUS_SUCCESS) {
                if (!out.failed++)
                    out.error = cutensorGetErrorString(st);
                continue;
            }
            out.workspace = std::max(out.workspace, ws);
            for (const Ref& x : c.a.block)
                r.a.push_back(im.at(x));
            for (const Ref& x : c.b.block)
                r.b.push_back(im.at(x));
            for (const Ref& x : c.c.block) {
                r.c.push_back(im.at(x));
                r.d.push_back(im.at(x));
            }
            ready[s].push_back(std::move(r));
        }
    }
    out.setup_s = now() - s0;
    void* ws = nullptr;
    if (out.workspace)
        ck(cudaMalloc(&ws, out.workspace), "cutensor workspace");
    const double beta = 1.0;
    auto issue = [&](std::size_t s) {
        for (const Ready& r : ready[s]) {
            const cutensorStatus_t st = cutensorBlockSparseContract(th,
                                                                    r.plan,
                                                                    &r.alpha,
                                                                    r.a.data(),
                                                                    r.b.data(),
                                                                    &beta,
                                                                    r.c.data(),
                                                                    r.d.data(),
                                                                    ws,
                                                                    out.workspace,
                                                                    0);
            if (st != CUTENSOR_STATUS_SUCCESS)
                throw std::runtime_error(std::string("cutensorBlockSparseContract: ") + cutensorGetErrorString(st));
        }
    };
    Timing& t = out.t;
    t.best_s = std::numeric_limits<double>::infinity();
    double sum = 0;
    const int reps = std::max(1, o.reps);
    for (int rep = -1; rep < reps; ++rep) {
        std::vector<double> st(steps.size(), 0.0);
        double pass = 0, gemm = 0;
        if (o.sync_steps) {
            const double a0 = now();
            for (std::size_t s = 0; s < steps.size(); ++s) {
                im.zero(steps[s].zero, steps[s].zero_len);
                ck(cudaStreamSynchronize(0), "sync");
                const double q0 = now();
                issue(s);
                ck(cudaStreamSynchronize(0), "sync");
                st[s] = now() - q0;
                gemm += st[s];
            }
            pass = now() - a0;
        }
        else {
            ck(cudaEventRecord(im.t0, 0), "t0");
            for (std::size_t s = 0; s < steps.size(); ++s) {
                im.zero(steps[s].zero, steps[s].zero_len);
                issue(s);
            }
            ck(cudaEventRecord(im.t1, 0), "t1");
            ck(cudaEventSynchronize(im.t1), "sync t1");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, im.t0, im.t1), "elapsed");
            pass = ms * 1e-3;
        }
        if (rep < 0)
            continue;
        sum += pass;
        if (pass < t.best_s) {
            t.best_s = pass;
            t.gemm_s = gemm;
            t.step_s = st;
        }
    }
    t.mean_s = sum / reps;
    cudaFree(ws);
    for (auto& v : ready)
        for (Ready& r : v) {
            cutensorDestroyPlan(r.plan);
            cutensorDestroyOperationDescriptor(r.op);
            cutensorDestroyBlockSparseTensorDescriptor(r.da);
            cutensorDestroyBlockSparseTensorDescriptor(r.db);
            cutensorDestroyBlockSparseTensorDescriptor(r.dc);
        }
    cutensorDestroy(th);
    return out;
}

std::string Device::cutensor_probe() {
    // C(m, n) += A(m, k) B(k, n) over 2 x 2 sections of extent 2, blocks (0,0) and (1,1) of each;
    // then C(t, m, n) += A(t, m, k) B(t, k, n) with a batch mode t of 2 sections of extent 1.
    std::string out;
    cutensorHandle_t th = nullptr;
    if (cutensorCreate(&th) != CUTENSOR_STATUS_SUCCESS)
        return "cutensorCreate failed";
    for (int batch = 0; batch < 2; ++batch) {
        const std::uint32_t nm = batch ? 3 : 2;
        std::vector<std::uint32_t> sec(nm, 2);
        std::vector<std::int64_t> ext;
        for (std::uint32_t m = 0; m < nm; ++m) {
            const std::int64_t e = batch && m == 0 ? 1 : 2;
            ext.push_back(e);
            ext.push_back(e);
        }
        std::vector<std::int32_t> coord;
        std::vector<std::int64_t> stride;
        for (int b = 0; b < 2; ++b) {
            for (std::uint32_t m = 0; m < nm; ++m)
                coord.push_back(b);
            if (batch)
                stride.push_back(4);
            stride.push_back(2);
            stride.push_back(1);
        }
        cutensorBlockSparseTensorDescriptor_t da = nullptr, db = nullptr, dc = nullptr;
        cutensorStatus_t st = cutensorCreateBlockSparseTensorDescriptor(th,
                                                                        &da,
                                                                        nm,
                                                                        2,
                                                                        sec.data(),
                                                                        ext.data(),
                                                                        coord.data(),
                                                                        stride.data(),
                                                                        CUDA_R_64F);
        if (st == CUTENSOR_STATUS_SUCCESS)
            st = cutensorCreateBlockSparseTensorDescriptor(th,
                                                           &db,
                                                           nm,
                                                           2,
                                                           sec.data(),
                                                           ext.data(),
                                                           coord.data(),
                                                           stride.data(),
                                                           CUDA_R_64F);
        if (st == CUTENSOR_STATUS_SUCCESS)
            st = cutensorCreateBlockSparseTensorDescriptor(th,
                                                           &dc,
                                                           nm,
                                                           2,
                                                           sec.data(),
                                                           ext.data(),
                                                           coord.data(),
                                                           stride.data(),
                                                           CUDA_R_64F);
        const std::string where = st == CUTENSOR_STATUS_SUCCESS ? "contraction" : "descriptor";
        cutensorOperationDescriptor_t op = nullptr;
        // modes: t = 0, m = 1, k = 2, n = 3
        const std::vector<std::int32_t> ma =
            batch ? std::vector<std::int32_t>{0, 1, 2} : std::vector<std::int32_t>{1, 2};
        const std::vector<std::int32_t> mb =
            batch ? std::vector<std::int32_t>{0, 2, 3} : std::vector<std::int32_t>{2, 3};
        const std::vector<std::int32_t> mc =
            batch ? std::vector<std::int32_t>{0, 1, 3} : std::vector<std::int32_t>{1, 3};
        if (st == CUTENSOR_STATUS_SUCCESS)
            st = cutensorCreateBlockSparseContraction(th,
                                                      &op,
                                                      da,
                                                      ma.data(),
                                                      CUTENSOR_OP_IDENTITY,
                                                      db,
                                                      mb.data(),
                                                      CUTENSOR_OP_IDENTITY,
                                                      dc,
                                                      mc.data(),
                                                      CUTENSOR_OP_IDENTITY,
                                                      dc,
                                                      mc.data(),
                                                      CUTENSOR_COMPUTE_DESC_64F);
        out += std::string(batch ? "batch mode t in A, B and C: " : "block-sparse GEMM: ") + where + " "
               + cutensorGetErrorString(st) + "\n";
        if (op)
            cutensorDestroyOperationDescriptor(op);
        for (auto d : {da, db, dc})
            if (d)
                cutensorDestroyBlockSparseTensorDescriptor(d);
    }
    cutensorDestroy(th);
    return out;
}

#else

std::string Device::cutensor_probe() {
    return "built without cuTENSOR\n";
}

std::size_t Device::cutensor_version() {
    return 0;
}

BsTiming Device::run_cutensor(const std::vector<BsStep>&, const Options&, bool) {
    BsTiming out;
    out.error = "built without cuTENSOR";
    return out;
}

#endif

} // namespace compop::replay
