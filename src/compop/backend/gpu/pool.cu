#include "compop/backend/device.hpp"

#include "compop/backend/gpu/internal.cuh"
#include "compop/backend/gpu/util.hpp"

#include "compop/backend/gpu/port.hpp"

#include <cstddef>
#include <cstdio>

namespace compop {
namespace detail {

// Resident-executor (gpu_resident_batched_gemm) device-time split — the grow's GPU work, the analogue of
// the matvec's [BSGPU]. Accumulated (cumulative over the run) when enabled by gpu_res_prof_set_enabled
// (driven by COMPOP_PROFILING). [0]=h2d uploads, [1]=cuBLAS GEMMs, [2]=forming+reduction kernels (+memset),
// [3]=d2h download, [4]=host prep (op-pool dedup, staging copy, GEMM ordering, pointer-array build) — the
// executor's own wall minus the four device brackets, so the grow's GPU-vs-host split (and where the host
// time goes inside the executor) is directly visible. The executor is synchronous, so each bracket ≈ its
// real cost.
bool g_res_prof = false;
double g_res_t[5] = {0.0, 0.0, 0.0, 0.0, 0.0};

// exec-kern decomposition [res-zero, source gather, output reduce, region accumulate]: the kernel
// bracket is the executor's largest device cost at scale, and the four parts have entirely
// different fixes (allocation size vs read pattern vs write pattern).
double g_kern_split[4] = {0.0, 0.0, 0.0, 0.0};
long g_res_calls = 0; // executor invocations — the per-call fixed cost × this is the
                      // fragmentation overhead (formPQ at large M: calls ≈ res-volume/budget)
// Host-prep sub-brackets (diagnostic, printed as [HPSPLIT] under COMPOP_PROFILING): decompose g_res_t[4].
// [0]=op_dptr dedup loop  [1]=staging concat (RAM→RAM for the bulk H2D)  [2]=GEMM sort  [3]=pointer-array
// build  [4]=pre_reds host arrays  [5]=reds host arrays  [6]=output split (D2H buffer → per-block out).
// Localizes which marshalling step dominates the grow host-prep at scale.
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
// keep prefix, block dots, stack_add and the stack scatter. The shared slots are safe because every
// user uploads synchronously on the default stream.
BgSlot g_res[19];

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
