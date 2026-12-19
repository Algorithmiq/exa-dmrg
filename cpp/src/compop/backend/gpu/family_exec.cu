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

// The family programs of the grow (gpu_family_run_batch): per stage the tile program of one member is built
// once, with the member operands as offsets, and a kernel stamps it for a chunk of members (their source
// and output slots, their scratch) before the fused tile kernel runs it. The factor products before the
// stages are one tile program per chunk over all its members.

#include "compop/algebra/resident_exec.hpp"
#include "compop/backend/gpu/internal.cuh"
#include "compop/backend/gpu/port.hpp"
#include "compop/backend/gpu/tile_kernel.cuh"
#include "compop/backend/gpu/util.hpp"
#include "compop/backend/kernels.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <vector>

namespace compop {

using detail::res_get;

namespace {

// The member bases of a chunk: source and output slots, the scratch of member 0 and the scratch stride.
struct Bases {
    const double* const* src;
    double* const* out;
    double* scratch;
    long scratch_per;
};

// A template operand (a member pool's offset carried as an address, a shared one absolute) for member m.
__device__ inline double* rebase(const double* p, std::uint8_t pool, int m, const Bases& b) {
    const std::uintptr_t off = reinterpret_cast<std::uintptr_t>(p) / sizeof(double);
    switch (static_cast<FamPool>(pool)) {
        case FamPool::Src:
            return const_cast<double*>(b.src[m]) + off;
        case FamPool::Scratch:
            return b.scratch + static_cast<long>(m) * b.scratch_per + off;
        case FamPool::Out:
            return b.out[m] + off;
        default:
            return const_cast<double*>(p);
    }
}

__global__ void
stamp_tiles_kernel(const tile::Tile* t, const std::uint8_t* pool, int nt, int np, int M, Bases b, tile::Tile* out) {
    const long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
    if (i >= static_cast<long>(nt) * M)
        return;
    const int ti = static_cast<int>(i % nt), m = static_cast<int>(i / nt);
    tile::Tile x = t[ti];
    x.c = rebase(x.c, pool[ti], m, b);
    const int o = m * np;
    x.lo += o;
    x.hi += o;
    x.ilo += o;
    x.ihi += o;
    out[i] = x;
}

__global__ void stamp_prods_kernel(const tile::Prod* p,
                                   const std::uint8_t* pool,
                                   int np,
                                   int M,
                                   Bases b,
                                   tile::Prod* out) {
    const long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
    if (i >= static_cast<long>(np) * M)
        return;
    const int pi = static_cast<int>(i % np), m = static_cast<int>(i / np);
    tile::Prod x = p[pi];
    x.a = rebase(x.a, pool[2 * pi], m, b);
    x.b = rebase(x.b, pool[2 * pi + 1], m, b);
    out[i] = x;
}

// The tile program of one stage for one member: its blocks in first-write order, each the sum of its products.
struct Stage {
    std::vector<tile::Tile> tiles;
    std::vector<tile::Prod> prods;
    std::vector<std::uint8_t> tpool, ppool; // per tile its C pool, per product its A and B pools
};

Stage build_stage(const std::vector<FamGemm>& gemms, const std::vector<const double*>& shared, int beta) {
    const auto addr = [&](FamPool pool, long off) -> double* {
        if (pool == FamPool::Shared)
            return const_cast<double*>(shared[static_cast<std::size_t>(off)]);
        return reinterpret_cast<double*>(static_cast<std::uintptr_t>(off) * sizeof(double));
    };
    std::map<std::pair<int, long>, std::vector<int>> blocks;
    std::vector<std::pair<int, long>> order;
    for (int i = 0; i < static_cast<int>(gemms.size()); ++i) {
        const FamGemm& g = gemms[static_cast<std::size_t>(i)];
        const std::pair<int, long> key{static_cast<int>(g.pc), g.oc};
        auto [it, fresh] = blocks.try_emplace(key);
        if (fresh)
            order.push_back(key);
        it->second.push_back(i);
    }
    Stage s;
    for (const auto& key : order) {
        const std::vector<int>& calls = blocks.at(key);
        const FamGemm& g0 = gemms[static_cast<std::size_t>(calls.front())];
        std::vector<tile::Prod> pr;
        for (const int i : calls) {
            const FamGemm& g = gemms[static_cast<std::size_t>(i)];
            if (g.k <= 0)
                continue; // add_block keeps only products with depth
            pr.push_back({addr(g.pa, g.oa),
                          addr(g.pb, g.ob),
                          g.alpha,
                          g.ta ? g.m : g.k,
                          g.tb ? g.k : g.n,
                          g.ta ? 1 : 0,
                          g.tb ? 1 : 0,
                          g.k});
            s.ppool.push_back(static_cast<std::uint8_t>(g.pa));
            s.ppool.push_back(static_cast<std::uint8_t>(g.pb));
        }
        tile::add_block(s.tiles, s.prods, addr(g0.pc, g0.oc), g0.m, g0.n, g0.n, beta, pr, {});
        s.tpool.resize(s.tiles.size(), static_cast<std::uint8_t>(g0.pc));
    }
    return s;
}

} // namespace

namespace {

// Pinned staging of the batch tables: two pieces of fixed size, so the pinned memory stays the same
// whatever the batch. A batch whose tables fit one piece writes them there; a larger one writes them
// to pageable memory and passes them through the pieces in turn. A piece is refilled once its copy
// has landed.
constexpr std::size_t kFamPiece = std::size_t{32} << 20; // bytes
char* g_fam_pin = nullptr;                               // the two pieces
cudaEvent_t g_fam_copied[2] = {};
int g_fam_next = 0;
std::vector<char> g_fam_host;

// The next piece, once the copy out of it has landed.
char* fam_piece(int& i) {
    if (!g_fam_pin) {
        void* q = nullptr;
        check_gpu(gpu_malloc_host(&q, 2 * kFamPiece, MemTag::Staging), "family staging");
        g_fam_pin = static_cast<char*>(q);
        for (cudaEvent_t& e : g_fam_copied)
            check_gpu(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "family copy event");
    }
    i = g_fam_next;
    g_fam_next ^= 1;
    check_gpu(cudaEventSynchronize(g_fam_copied[i]), "family staging reuse");
    return g_fam_pin + static_cast<std::size_t>(i) * kFamPiece;
}

// Queues the copy of `bytes` from pageable `host` to `dev` on the default stream, piece by piece.
void fam_upload(char* dev, const char* host, std::size_t bytes) {
    for (std::size_t off = 0; off < bytes; off += kFamPiece) {
        int i = 0;
        char* q = fam_piece(i);
        const std::size_t n = std::min(kFamPiece, bytes - off);
        std::memcpy(q, host + off, n);
        check_gpu(cudaMemcpyAsync(dev + off, q, n, cudaMemcpyHostToDevice, 0), "family tables");
        check_gpu(cudaEventRecord(g_fam_copied[i], 0), "family copy queued");
    }
}

std::size_t align_up(std::size_t n) {
    return (n + 255) & ~std::size_t{255};
}

// The host side of one call: its stage templates, member chunk and offsets in the batch's tables.
struct CallPlan {
    Stage st[2];
    int M = 0, Mc = 0;
    std::size_t nt = 0, np = 0;
    std::size_t w_off = 0, t_off = 0, p_off = 0, pool_off = 0, base_off = 0;
    std::vector<std::array<std::size_t, 2>> fac; // per chunk: first factor tile, first factor product
    std::vector<int> nfac;                       // per chunk: factor tiles
};

} // namespace

void gpu_family_run_batch(const std::vector<FamCall>& calls, std::size_t scratch_cap) {
    std::vector<CallPlan> plan(calls.size());
    std::size_t blob = 0, scratch_max = 1, te_max = 1, pe_max = 1, pack_max = 1;
    const auto put = [&](std::size_t bytes) {
        const std::size_t o = align_up(blob);
        blob = o + bytes;
        return o;
    };
    for (std::size_t c = 0; c < calls.size(); ++c) {
        const FamCall& call = calls[c];
        const FamProgram& p = *call.p;
        CallPlan& cp = plan[c];
        cp.M = static_cast<int>(call.src.size());
        if (cp.M == 0)
            continue;
        bool wide = p.scratch > INT_MAX;
        for (const FamFac& x : p.fac)
            wide = wide || x.ldt > INT_MAX;
        if (wide)
            throw std::runtime_error("gpu_family_run_batch: a leading dimension exceeds the tile kernel's range");
        cp.st[0] = build_stage(p.stage1, p.shared, 0);
        cp.st[1] = build_stage(p.stage2, p.shared, p.accumulate ? 1 : 0);
        // Members per chunk: the scratch within its cap and the stamped program within 512 MB.
        std::size_t per_member = 0, ntmax = 0, npmax = 0;
        for (const Stage& x : cp.st) {
            per_member += x.tiles.size() * sizeof(tile::Tile) + x.prods.size() * sizeof(tile::Prod);
            cp.nt += x.tiles.size();
            cp.np += x.prods.size();
            ntmax = std::max(ntmax, x.tiles.size());
            npmax = std::max(npmax, x.prods.size());
        }
        const std::size_t M = static_cast<std::size_t>(cp.M);
        const std::size_t by_scratch = p.scratch > 0 ? scratch_cap / static_cast<std::size_t>(p.scratch) : M;
        const std::size_t by_prog = per_member > 0 ? (std::size_t{512} << 20) / per_member : M;
        cp.Mc = static_cast<int>(std::max<std::size_t>(1, std::min<std::size_t>({M, by_scratch, by_prog})));
        scratch_max = std::max(scratch_max, static_cast<std::size_t>(cp.Mc) * static_cast<std::size_t>(p.scratch));
        te_max = std::max(te_max, ntmax * static_cast<std::size_t>(cp.Mc));
        pe_max = std::max(pe_max, npmax * static_cast<std::size_t>(cp.Mc));
        if (!p.pack.empty())
            pack_max = std::max(pack_max, static_cast<std::size_t>(std::max(p.pack_doubles, 1L)));
        const std::size_t nchunk = (M + static_cast<std::size_t>(cp.Mc) - 1) / static_cast<std::size_t>(cp.Mc);
        cp.w_off = put(p.w.size() * sizeof(double));
        cp.t_off = put(cp.nt * sizeof(tile::Tile));
        cp.p_off = put(cp.np * sizeof(tile::Prod));
        cp.pool_off = put(cp.nt + 2 * cp.np);
        cp.base_off = put(nchunk * 2 * static_cast<std::size_t>(cp.Mc) * sizeof(double*));
    }
    if (blob == 0)
        return;
    // Device buffers, once for the batch: every chunk runs on the default stream in order, so the
    // scratch, the stamped programs and the packed sources are reused from call to call.
    char* d_blob = static_cast<char*>(res_get(29, blob));
    double* scratch = static_cast<double*>(res_get(1, scratch_max * sizeof(double)));
    auto* d_te = static_cast<tile::Tile*>(res_get(22, te_max * sizeof(tile::Tile)));
    auto* d_pe = static_cast<tile::Prod*>(res_get(23, pe_max * sizeof(tile::Prod)));
    double* d_pack = static_cast<double*>(res_get(26, pack_max * sizeof(double)));
    // The factor programs, which point into the weights, the sources and the scratch.
    std::vector<tile::Tile> ftiles;
    std::vector<tile::Prod> fprods;
    for (std::size_t c = 0; c < calls.size(); ++c) {
        const FamCall& call = calls[c];
        const FamProgram& p = *call.p;
        CallPlan& cp = plan[c];
        if (cp.M == 0)
            continue;
        const double* d_w = reinterpret_cast<const double*>(d_blob + cp.w_off);
        for (int m0 = 0; m0 < cp.M; m0 += cp.Mc) {
            const int nm = std::min(cp.Mc, cp.M - m0);
            cp.fac.push_back({ftiles.size(), fprods.size()});
            const std::size_t t0 = ftiles.size();
            for (const FamFac& x : p.fac) {
                const double* t = x.t ? x.t : d_pack + x.ot;
                const tile::Prod pr{d_w + x.ow + call.col0 + m0, t, x.alpha, x.ldw, static_cast<int>(x.ldt), 1, 0, x.k};
                tile::add_block(ftiles, fprods, scratch + x.oc, nm, x.n, static_cast<int>(p.scratch), 0, {pr}, {});
            }
            cp.nfac.push_back(static_cast<int>(ftiles.size() - t0));
        }
    }
    auto* d_ft = static_cast<tile::Tile*>(res_get(27, std::max<std::size_t>(ftiles.size(), 1) * sizeof(tile::Tile)));
    auto* d_fp = static_cast<tile::Prod*>(res_get(28, std::max<std::size_t>(fprods.size(), 1) * sizeof(tile::Prod)));
    // The host tables, then three copies queued ahead of the programs.
    const std::size_t ft_off = align_up(blob), fp_off = align_up(ft_off + ftiles.size() * sizeof(tile::Tile));
    const std::size_t total = fp_off + fprods.size() * sizeof(tile::Prod);
    int piece = -1;
    if (total > kFamPiece && g_fam_host.size() < total)
        g_fam_host.resize(total);
    char* h = total <= kFamPiece ? fam_piece(piece) : g_fam_host.data();
    for (std::size_t c = 0; c < calls.size(); ++c) {
        const FamCall& call = calls[c];
        const FamProgram& p = *call.p;
        const CallPlan& cp = plan[c];
        if (cp.M == 0)
            continue;
        std::memcpy(h + cp.w_off, p.w.data(), p.w.size() * sizeof(double));
        std::size_t to = 0, po = 0;
        for (const Stage& x : cp.st) {
            std::memcpy(h + cp.t_off + to * sizeof(tile::Tile), x.tiles.data(), x.tiles.size() * sizeof(tile::Tile));
            std::memcpy(h + cp.p_off + po * sizeof(tile::Prod), x.prods.data(), x.prods.size() * sizeof(tile::Prod));
            std::memcpy(h + cp.pool_off + to, x.tpool.data(), x.tpool.size());
            std::memcpy(h + cp.pool_off + cp.nt + 2 * po, x.ppool.data(), x.ppool.size());
            to += x.tiles.size();
            po += x.prods.size();
        }
        auto* hb = reinterpret_cast<const double**>(h + cp.base_off);
        for (int m0 = 0, k = 0; m0 < cp.M; m0 += cp.Mc, ++k) {
            const int nm = std::min(cp.Mc, cp.M - m0);
            const double** b = hb + static_cast<std::size_t>(k) * 2 * static_cast<std::size_t>(cp.Mc);
            for (int m = 0; m < nm; ++m) {
                b[m] = call.src[static_cast<std::size_t>(m0 + m)];
                b[cp.Mc + m] = call.out[static_cast<std::size_t>(m0 + m)];
            }
        }
    }
    std::memcpy(h + ft_off, ftiles.data(), ftiles.size() * sizeof(tile::Tile));
    std::memcpy(h + fp_off, fprods.data(), fprods.size() * sizeof(tile::Prod));
    const auto upload = [&](void* dev, std::size_t off, std::size_t bytes) {
        if (piece >= 0)
            check_gpu(cudaMemcpyAsync(dev, h + off, bytes, cudaMemcpyHostToDevice, 0), "family tables");
        else
            fam_upload(static_cast<char*>(dev), h + off, bytes);
    };
    upload(d_blob, 0, blob);
    if (!ftiles.empty()) {
        upload(d_ft, ft_off, ftiles.size() * sizeof(tile::Tile));
        upload(d_fp, fp_off, fprods.size() * sizeof(tile::Prod));
    }
    if (piece >= 0)
        check_gpu(cudaEventRecord(g_fam_copied[piece], 0), "family copies queued");
    for (std::size_t c = 0; c < calls.size(); ++c) {
        const FamProgram& p = *calls[c].p;
        const CallPlan& cp = plan[c];
        if (cp.M == 0)
            continue;
        if (!p.pack.empty()) {
            std::vector<const double*> ps;
            std::vector<std::array<long, 4>> segs;
            ps.reserve(p.pack.size());
            segs.reserve(p.pack.size());
            for (const FamPack& x : p.pack) {
                ps.push_back(x.src);
                segs.push_back({x.dst, x.rows, x.cols, 0});
            }
            gpu_stack_gather(ps, d_pack, segs);
        }
        const auto* d_t = reinterpret_cast<const tile::Tile*>(d_blob + cp.t_off);
        const auto* d_p = reinterpret_cast<const tile::Prod*>(d_blob + cp.p_off);
        const auto* d_pool = reinterpret_cast<const std::uint8_t*>(d_blob + cp.pool_off);
        for (int m0 = 0, k = 0; m0 < cp.M; m0 += cp.Mc, ++k) {
            const int nm = std::min(cp.Mc, cp.M - m0);
            char* bk = d_blob + cp.base_off
                       + static_cast<std::size_t>(k) * 2 * static_cast<std::size_t>(cp.Mc) * sizeof(double*);
            const Bases b{reinterpret_cast<const double* const*>(bk),
                          reinterpret_cast<double* const*>(bk + static_cast<std::size_t>(cp.Mc) * sizeof(double*)),
                          scratch,
                          p.scratch};
            const std::size_t kk = static_cast<std::size_t>(k);
            if (cp.nfac[kk] > 0) {
                tile::launch(d_ft + cp.fac[kk][0], cp.nfac[kk], d_fp, cudaStream_t{0});
                check_gpu(cudaGetLastError(), "factor program");
            }
            std::size_t to = 0, po = 0;
            for (const Stage& x : cp.st) {
                const int snt = static_cast<int>(x.tiles.size()), snp = static_cast<int>(x.prods.size());
                const long ntm = static_cast<long>(snt) * nm, npm = static_cast<long>(snp) * nm;
                if (ntm > 0)
                    stamp_tiles_kernel<<<static_cast<unsigned>((ntm + 255) / 256), 256, 0, 0>>>(d_t + to,
                                                                                                d_pool + to,
                                                                                                snt,
                                                                                                snp,
                                                                                                nm,
                                                                                                b,
                                                                                                d_te);
                if (npm > 0)
                    stamp_prods_kernel<<<static_cast<unsigned>((npm + 255) / 256), 256, 0, 0>>>(d_p + po,
                                                                                                d_pool + cp.nt + 2 * po,
                                                                                                snp,
                                                                                                nm,
                                                                                                b,
                                                                                                d_pe);
                tile::launch(d_te, static_cast<int>(ntm), d_pe, cudaStream_t{0});
                check_gpu(cudaGetLastError(), "family program");
                to += x.tiles.size();
                po += x.prods.size();
            }
        }
    }
}

} // namespace compop
