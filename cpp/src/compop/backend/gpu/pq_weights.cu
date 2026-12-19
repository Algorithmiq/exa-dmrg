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

// The weights of the in-place P/Q forming on the device: the two-electron integrals live on the device
// for the run, and one thread per (member, output) sums the member's weight columns in their order, with
// the products and sums rounded one by one as on the host.

#include "compop/backend/gpu/internal.cuh"
#include "compop/backend/gpu/port.hpp"
#include "compop/backend/gpu/util.hpp"
#include "compop/backend/kernels.hpp"
#include "compop/core/fcidump.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace compop {

namespace {

// The run's integrals on the device: αα (or restricted), ββ and αβ (UHF).
struct DevInts {
    const FCIDUMP* fd = nullptr;
    std::uint64_t sample = 0;
    int n = 0;
    bool uhf = false;
    double* h2[3] = {nullptr, nullptr, nullptr};
};
DevInts g_ints;

// A cheap check that the device copy holds these integrals: 64 entries spread over every block.
std::uint64_t sample_of(const FCIDUMP& fd) {
    std::uint64_t h = static_cast<std::uint64_t>(fd.norb) * 1000003u + (fd.uhf ? 1u : 0u);
    for (const std::vector<double>* v : {&fd.h2e, &fd.h2bb, &fd.h2ab}) {
        if (v->empty())
            continue;
        const std::size_t step = std::max<std::size_t>(1, v->size() / 64);
        for (std::size_t i = 0; i < v->size(); i += step) {
            std::uint64_t b = 0;
            std::memcpy(&b, &(*v)[i], sizeof b);
            h = (h ^ b) * 1099511628211ull;
        }
    }
    return h;
}

struct Ints {
    const double* h2e;
    const double* h2bb;
    const double* h2ab;
    int n;
    bool uhf;
};

__device__ inline double ints_v(const Ints& g, int p, int q, int r, int s, int s1, int s2) {
    const auto at = [&](int a, int b, int c, int d) {
        return ((static_cast<std::size_t>(a) * g.n + b) * g.n + c) * g.n + d;
    };
    if (!g.uhf || (s1 == 0 && s2 == 0))
        return g.h2e[at(p, q, r, s)];
    if (s1 == 1 && s2 == 1)
        return g.h2bb[at(p, q, r, s)];
    if (s1 == 0 && s2 == 1)
        return g.h2ab[at(p, q, r, s)];
    return g.h2ab[at(r, s, p, q)];
}

__global__ void
pq_weights_kernel(double* W, int nm, long total, const int* first, const PQWCol* cols, const int* outs, Ints g) {
    const long t = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
    if (t >= total)
        return;
    const int m = static_cast<int>(t % nm);
    const long o = t / nm;
    const int i = outs[2 * o], j = outs[2 * o + 1];
    double acc = 0.0;
    for (int c = first[m]; c < first[m + 1]; ++c) {
        const PQWCol x = cols[c];
        double w = 0.0;
        for (int u = 0; u < x.nt; ++u) {
            double v;
            switch (x.order[u]) {
                case 0:
                    v = ints_v(g, i, x.k, j, x.l, x.s1[u], x.s2[u]);
                    break;
                case 1:
                    v = ints_v(g, i, x.l, x.k, j, x.s1[u], x.s2[u]);
                    break;
                default:
                    v = ints_v(g, i, j, x.k, x.l, x.s1[u], x.s2[u]);
            }
            const double tv = __dmul_rn(x.c[u], v);
            w = u == 0 ? tv : __dadd_rn(w, tv);
        }
        acc = __dadd_rn(acc, __dmul_rn(w, x.sign));
    }
    W[t] = acc;
}

} // namespace

void gpu_ints_upload(const FCIDUMP& fd) {
    const std::uint64_t sample = sample_of(fd);
    if (g_ints.fd == &fd && g_ints.sample == sample && g_ints.n == fd.norb && g_ints.uhf == fd.uhf)
        return;
    for (double*& p : g_ints.h2) {
        if (p)
            check_gpu(gpu_free(p), "free device integrals");
        p = nullptr;
    }
    const std::vector<double>* blocks[3] = {&fd.h2e, &fd.h2bb, &fd.h2ab};
    for (int b = 0; b < (fd.uhf ? 3 : 1); ++b) {
        const std::vector<double>& v = *blocks[b];
        check_gpu(gpu_malloc(&g_ints.h2[b], std::max<std::size_t>(v.size(), 1) * sizeof(double), MemTag::Dense),
                  "alloc device integrals");
        check_gpu(cudaMemcpy(g_ints.h2[b], v.data(), v.size() * sizeof(double), cudaMemcpyHostToDevice),
                  "upload device integrals");
    }
    g_ints.fd = &fd;
    g_ints.sample = sample;
    g_ints.n = fd.norb;
    g_ints.uhf = fd.uhf;
}

void gpu_pq_weights(double* W,
                    int nm,
                    const std::vector<int>& first,
                    const std::vector<PQWCol>& cols,
                    const std::vector<std::array<int, 2>>& outs,
                    const FCIDUMP& fd) {
    const long total = static_cast<long>(nm) * static_cast<long>(outs.size());
    if (total == 0)
        return;
    gpu_ints_upload(fd);
    // one table: the member starts, the outputs' orbital pairs, then the columns
    const std::size_t ib = first.size() * sizeof(int), ob = outs.size() * 2 * sizeof(int);
    const std::size_t co = (ib + ob + 15) & ~std::size_t{15};
    std::vector<char> h(co + std::max<std::size_t>(cols.size(), 1) * sizeof(PQWCol));
    std::memcpy(h.data(), first.data(), ib);
    std::memcpy(h.data() + ib, outs.data(), ob);
    std::memcpy(h.data() + co, cols.data(), cols.size() * sizeof(PQWCol));
    char* d = static_cast<char*>(detail::res_get(13, h.size()));
    check_gpu(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice), "P/Q weight columns");
    const Ints g{g_ints.h2[0], g_ints.h2[1], g_ints.h2[2], g_ints.n, g_ints.uhf};
    pq_weights_kernel<<<static_cast<unsigned>((total + 255) / 256), 256>>>(W,
                                                                           nm,
                                                                           total,
                                                                           reinterpret_cast<const int*>(d),
                                                                           reinterpret_cast<const PQWCol*>(d + co),
                                                                           reinterpret_cast<const int*>(d + ib),
                                                                           g);
    check_gpu(cudaGetLastError(), "P/Q weights");
}

} // namespace compop
