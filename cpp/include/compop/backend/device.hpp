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

#pragma once

#include <cstddef>

// GPU device runtime: device selection and memory, the dense device eigh, and the executor pool
// with its profile counters. Every function is a safe no-op or returns 0 without a device.

namespace compop {

// The device of a run, chosen once at its start: the kind is the same on every rank.
struct Device {
    bool gpu = false; // the device-resident path, else the host executor
    int index = -1;   // this rank's card (-1: the runtime's default)
};

// Select the CUDA device for this process (cudaSetDevice). Must run before the first CUDA call:
// the shared cuBLAS handle is a first-use static that pins the then-current device, and all
// device pools are per-process singletons on that device. Under MPI this is the local-rank →
// device mapping hook (one call per rank, before the engine touches the GPU). Returns false
// (and leaves the default device active) on error or without CUDA.
bool gpu_set_device(int device);
// Diagnostic sibling: nullptr on success, else the CUDA error string (identifies broken nodes).
const char* gpu_set_device_error(int device);
// nullptr when the build can run on the current device, else why not: the GPU, its compute
// capability, the build's architectures and the one to build for, or, when only the build's PTX
// covers the GPU, a driver older than the CUDA the build was compiled with. nullptr too without a
// device, and when the build's list has an entry the check doesn't read (cuda_arch.hpp).
const char* gpu_capability_error();
int gpu_device_count();   // visible CUDA devices; -1 = the runtime itself failed (cuInit-level)
int gpu_current_device(); // cudaGetDevice (-1 without CUDA)

// PCI bus id of the current device ("0000:65:00.0"), NUL-terminated into `out`; false (and "")
// without CUDA or on error. This -- not the ordinal -- is the key the NCCL 1-rank-per-GPU check
// compares: CUDA_VISIBLE_DEVICES, the standard way to bind one card per rank, renumbers every
// rank's card to ordinal 0, so ordinals cannot tell a correct 1:1 binding from a shared card.
constexpr int kGpuPciBusIdBytes = 16; // CUDA's format is 12 chars + NUL
bool gpu_device_pci_bus_id(char* out, int len);
// The same for visible device `ordinal`. Selects no device, so it may run before gpu_set_device;
// false (and "") for an ordinal outside the visible set or without a device.
bool gpu_device_pci_bus_id(int ordinal, char* out, int len);

// Current free device memory in bytes (0 without CUDA) — resident-forming backoff gate.
std::size_t gpu_free_vram_bytes();
std::size_t gpu_total_vram_bytes(); // total device memory (bytes), 0 without CUDA (stash-gate bound)
// The device shares its memory with the host (an integrated or unified-memory device).
bool gpu_integrated();
// The baseline free device memory, measured at the first call of the process (0 without a
// device), and the same once a first call has measured it, else 0 (measures nothing).
std::size_t gpu_bs_clean_free_bytes();
std::size_t gpu_bs_clean_free_known();
// Whether `bytes` of a parked device buffer fit the host memory free now (half of MemAvailable over
// the ranks of the host).
bool compop_park_fits(std::size_t bytes);

// Dense symmetric eigensolve on the device (cuSOLVER's 64-bit syevd): ascending eigenvalues in w[n],
// eigenvectors as columns of the column-major v[n*n] (the CPU eigh's LAPACK convention). `a` is
// read as column-major, which equals the row-major bytes for a symmetric matrix. Needs the matrix
// plus the solver's workspace (about 4 n² doubles) on the device, and throws, naming n and the bytes,
// when the device lacks them. Returns false without a device, for n = 0, when the cuSOLVER refuses
// dimension n (older versions stop below the dimensions the memory allows), or when the solver
// reports a failure (info != 0). Deterministic per device model.
bool gpu_eigh(int n, const double* a, double* w, double* v);
// Free the device memory gpu_eigh holds between calls. No-op without CUDA.
void gpu_eigh_release();

// Block until the work queued on the default stream is done. Device launches are asynchronous, so
// a wall-clock scope around them measures only the launch unless the scope also waits — call this
// at the end of a scope that is meant to time GPU work. Deliberately not a device-wide sync: the
// region collectives run on their own stream so a phase's timing must not absorb — nor serialize —
// a collective that is meant to overlap it. No-op without CUDA.
void gpu_sync_for_profile();

// Measured host-to-device rate over a pinned staging buffer, in GB/s (0 when it cannot be
// measured). One probe per process, cached. This is the rate that decides whether an operator set
// held in host memory can be streamed to the device per solve iteration instead of being resident.
double gpu_pinned_h2d_gbs();

// Free the resident-executor device pool (gpu_resident_batched_gemm's g_res buffers) so the grow phase
// (which uses it) and the matvec phase share VRAM. Call at the start of the matvec GPU plan build. No-op
// without CUDA. (Peak VRAM ≈ max(matvec, grow), not their sum.)
void gpu_res_release_buffers();

// Profile of the resident executor. While enabled it accumulates the seconds of [upload, GEMM,
// kernels, download, host preparation] over the process.
void gpu_res_prof_set_enabled(bool on);
void gpu_res_prof_seconds(double out[5]); // [h2d, gemm, kern, d2h, host-prep] cumulative seconds
double gpu_res_gemm_flops();              // cumulative 2mnk of the resident executor (TFLOPS)
long gpu_res_call_count();                // cumulative executor calls
// exec-kern decomposition (cumulative seconds): [res-zero, source gather, output reduce, region
// accumulate]. The four parts have different fixes, so the summary reports them separately.
void gpu_res_kern_split(double out[4]);
void gpu_res_prof_hpsplit(double out[7]); // host-prep breakdown (op_dptr..out-split), profiling=3 detail

} // namespace compop
