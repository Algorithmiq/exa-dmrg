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

// The gather kernel of the matvec reductions and pre-sums (the device executor and the replay's pre-sum timing).
// Private to cpp/src/compop/backend/gpu.
#pragma once

#include "compop/backend/gpu/port.hpp"

namespace compop::gather {

// ζ-reduction, grouped per output σ block: σ[soff+e] += Σ_j ζ_j·V[voff_j+e]. One group = all of a
// chunk's reduction entries targeting the same σ block; each element is read-modified-written by
// exactly one thread and the ζ-sum runs in the fixed entry order (the CPU replay's per-element
// order) → the σ sum is deterministic run-to-run. A per-entry atomic add would make the order of the sum
// depend on the scheduler. σ accumulates across chunks through the sequential same-stream launches.
// voff entries < 0 are U-backed (~offset — an identity-O^L term reduces its stage-1 output
// directly, no stage-2 copy).
// σ block lengths span orders of magnitude (a dominant sector against an edge one), so blocks
// claim fixed-size chunks of the total work and binary-search the per-group chunk prefix for their
// group — a fixed grid per group would give the longest block the same threads as the shortest and
// leave the device idle on it. All threads of a block stay in one group (coalesced), and each
// element keeps exactly one owner, so the accumulation order is unchanged (deterministic).
constexpr int kRedChunk = 1024;
// With a columns every offset and length scales by a (the wide layout), in 64-bit arithmetic, and a
// work chunk covers a times the elements. assign: the groups overwrite their blocks (the pre-sums).
// With windows (one column per apply) a group of g_rect[4g] > 0 is a rectangle of its σ block
// (ReduceRun: the block's columns, the rectangle's first row and column and its width, or −1 for the
// whole block, where each entry adds only inside its window); win holds every entry's window (first
// row, first column, rows, columns). g_nt (assign only, nullptr: one each): a group of g_nt[g] ≤ 4
// slots side by side in sig, each with the group's sources in the same order, their weights one slot
// after the other: every source is read once for all of them.
// static: every source file that includes it has its own copy.
static __global__ void red_gather_kernel(const double* V,
                                         const double* U,
                                         double* sig,
                                         const int* g_soff,
                                         const int* g_len,
                                         const int* g_elo,
                                         const int* g_ehi,
                                         const int* g_cpre,
                                         const int* voff,
                                         const double* zeta,
                                         const int* g_rect,
                                         const int* win,
                                         const int* g_nt,
                                         int ng,
                                         long nchunk,
                                         long a,
                                         int assign) {
    const int cbase = g_cpre[0]; // the descriptors are a slice of the run's global arrays
    for (long ch = blockIdx.x; ch < nchunk; ch += gridDim.x) {
        int blo = 0, bhi = ng - 1;
        while (blo < bhi) {
            const int mid = (blo + bhi + 1) / 2;
            if (g_cpre[mid] - cbase <= ch)
                blo = mid;
            else
                bhi = mid - 1;
        }
        const int g = blo;
        const long len = a * g_len[g];
        const int lo = g_elo[g], hi = g_ehi[g];
        const long e0 = (ch - (g_cpre[g] - cbase)) * kRedChunk * a;
        const long e1 = e0 + kRedChunk * a < len ? e0 + kRedChunk * a : len;
        double* s = sig + a * g_soff[g];
        const int* gr = g_rect ? g_rect + 4l * g : nullptr;
        if (gr && gr[0] > 0) {
            const int ld = gr[0], every = gr[3] < 0, w = every ? ld : gr[3];
            for (long e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
                const int ei = static_cast<int>(e), r = gr[1] + ei / w, c = gr[2] + ei % w;
                double* p = s + static_cast<long>(r) * ld + c;
                double acc = *p;
                for (int j = lo; j < hi; ++j) {
                    const int* wj = win + 4l * j;
                    if (every && (r < wj[0] || r >= wj[0] + wj[2] || c < wj[1] || c >= wj[1] + wj[3]))
                        continue;
                    const long x = static_cast<long>(r - wj[0]) * wj[3] + (c - wj[1]);
                    const int o = voff[j];
                    acc += zeta[j] * (o >= 0 ? V[o + x] : U[static_cast<long>(~o) + x]);
                }
                *p = acc;
            }
            continue;
        }
        const int nt = g_nt ? g_nt[g] : 1;
        if (nt > 1) {
            for (long e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
                double acc[4] = {0.0, 0.0, 0.0, 0.0};
                for (int j = lo; j < hi; ++j) {
                    const int o = voff[j];
                    const double x = o >= 0 ? V[a * o + e] : U[a * static_cast<long>(~o) + e];
#pragma unroll
                    for (int t = 0; t < 4; ++t)
                        if (t < nt)
                            acc[t] += zeta[j + t * (hi - lo)] * x;
                }
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    if (t < nt)
                        s[t * len + e] = acc[t];
            }
            continue;
        }
        for (long e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
            double acc = assign ? 0.0 : s[e];
            for (int j = lo; j < hi; ++j) {
                const int o = voff[j];
                acc += zeta[j] * (o >= 0 ? V[a * o + e] : U[a * static_cast<long>(~o) + e]);
            }
            s[e] = acc;
        }
    }
}

} // namespace compop::gather
