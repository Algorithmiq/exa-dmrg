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

#include "compop/backend/device.hpp"

#include "compop/backend/gpu/internal.cuh"
#include "compop/backend/gpu/util.hpp"

#include "compop/backend/gpu/port.hpp"

#include <cstddef>
#include <cstdio>

namespace compop {
namespace detail {

// Seconds of the resident executor, cumulative over the process while gpu_res_prof_set_enabled is
// on: [0] uploads, [1] cuBLAS GEMMs, [2] forming and reduction kernels with their memsets, [3]
// downloads, [4] the executor's wall time minus the four.
bool g_res_prof = false;
double g_res_t[5] = {0.0, 0.0, 0.0, 0.0, 0.0};

// exec-kern decomposition [res-zero, source gather, output reduce, region accumulate]: the kernel
// bracket is the executor's largest device cost at scale, and the four parts have entirely
// different fixes (allocation size vs read pattern vs write pattern).
double g_kern_split[4] = {0.0, 0.0, 0.0, 0.0};
long g_res_calls = 0; // executor invocations — the per-call fixed cost × this is the
                      // fragmentation overhead (formPQ at large M: calls ≈ res-volume/budget)
// Parts of g_res_t[4], printed as "[debug] grow host-prep" at profiling level 3: [1] staging
// concatenation, [2] GEMM sort, [3] pointer arrays, [4] pre_reds arrays, [5] reds arrays.
double g_hp[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

// Cumulative FP64 GEMM work of the resident executor (grow forming/projection; TFLOPS counter).
double g_res_flops = 0.0;

struct BgSlot {
    void* p = nullptr;
    std::size_t cap = 0;
};
// Resident-executor pool, grow-only and reused across calls: 0 = d_op (uploaded-once distinct
// operator blocks), 1 = d_res (GEMM results), 2/3/4 = A/B/C pointer arrays, 5 = d_out (reduction
// outputs), 6 = reduction descriptors / keep source pointers, 7-8 = keep metadata, 9 unused,
// 10-12 = stack-gather descriptors, 13-18 = descriptors shared by the transposed reduction, the
// keep prefix, block dots, stack_add and the stack scatter, 19-28 = the family programs (template
// tiles, products, pools, stamped tiles and products, member bases, factor weights, packed sources,
// factor tiles and products; slot 1 holds their scratch), 29 = the tables of a family batch. The shared slots are safe
// because every user works on the default stream, in order.
BgSlot g_res[30];

void* res_get(int slot, std::size_t bytes) {
    BgSlot& s = g_res[slot];
    if (bytes > s.cap) {
        gpu_free(s.p);
        // Report slot + requested size: slot 1 = d_res (facs+P1+M), 5 = d_out (renorm output),
        // 2/3/4 = device-pointer arrays — so an OOM says which pool overflowed and how big.
        const cudaError_t e = gpu_malloc(&s.p, bytes ? bytes : 1, MemTag::ExecPool);
        if (e != cudaSuccess) {
            std::size_t fr = 0, tt = 0;
            cudaMemGetInfo(&fr, &tt);
            char msg[160];
            std::snprintf(msg,
                          sizeof(msg),
                          "res pool cudaMalloc (slot=%d req=%.2fGB free=%.2fGB/%.2fGB)",
                          slot,
                          bytes / 1073741824.0,
                          fr / 1073741824.0,
                          tt / 1073741824.0);
            check_gpu(e, msg);
        }
        s.cap = bytes;
    }
    return s.p;
}

} // namespace detail

using namespace detail;

// Free the resident-executor device pool (g_res: op/res/pointer/reduction buffers). Called at the start
// of the matvec GPU plan build: the grow (which uses this pool — trunc_dot_facs / form_and_project) is
// done for the previous bond, and the matvec's pool needs the VRAM. So matvec and grow share device
// memory (peak ≈ max of the two ≈ operators+U/V, not their sum). Slots re-alloc lazily (res_get reallocs
// when bytes>cap, cap now 0). No-op without CUDA.
void gpu_res_release_buffers() {
    for (BgSlot& s : g_res) {
        if (s.p)
            gpu_free(s.p);
        s.p = nullptr;
        s.cap = 0;
    }
}

// Resident-executor (grow GPU) device-time profiling: enable accumulation, then read the cumulative
// [h2d, gemm, kern, d2h, host-prep] seconds (gemm+kern = GPU compute, h2d+d2h = transfer). Pure getter
// (no side print) so the caller can snapshot/diff it per sweep. Mirrors the matvec's bsprof_snapshot.
void gpu_res_prof_set_enabled(bool on) {
    g_res_prof = on;
}
void gpu_res_prof_seconds(double out[5]) {
    for (int i = 0; i < 5; ++i)
        out[i] = g_res_t[i];
}

double gpu_res_gemm_flops() {
    return g_res_flops;
}
long gpu_res_call_count() {
    return g_res_calls;
}

void gpu_res_kern_split(double out[4]) {
    for (int i = 0; i < 4; ++i)
        out[i] = g_kern_split[i];
}
// Host-prep decomposition (cumulative): [op_dptr, staging-concat, sort, ptr-build, pre_reds-arrays,
// reds-arrays, out-split] — the breakdown of g_res_t[4]. For the profiling=3 deep dump.
void gpu_res_prof_hpsplit(double out[7]) {
    for (int i = 0; i < 7; ++i)
        out[i] = g_hp[i];
}

} // namespace compop
