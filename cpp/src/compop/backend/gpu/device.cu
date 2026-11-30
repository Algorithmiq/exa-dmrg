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
#include "compop/backend/gpu_runtime.hpp"

#include "compop/backend/gpu/port.hpp"

#include <cstddef>
#include <cstring>

namespace compop {

using namespace detail;

// Contract in device.hpp: must precede the first CUDA call (the cuBLAS handle static and the
// device pools pin the then-current device).
bool gpu_set_device(int device) {
    return gpu_available() && cudaSetDevice(device) == cudaSuccess;
}

// gpu_set_device that reports: nullptr on success, else the CUDA error string, so the failing node
// can be named.
const char* gpu_set_device_error(int device) {
    if (!gpu_available())
        return "no CUDA runtime/device visible (gpu_available() = false)";
    const cudaError_t e = cudaSetDevice(device);
    return e == cudaSuccess ? nullptr : cudaGetErrorString(e);
}

int gpu_device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess)
        return -1; // cuInit-level failure
    return n;
}

int gpu_current_device() {
    int d = -1;
    if (gpu_available() && cudaGetDevice(&d) != cudaSuccess)
        d = -1;
    return d;
}

bool gpu_device_pci_bus_id(char* out, int len) {
    if (len <= 0)
        return false;
    out[0] = '\0';
    const int d = gpu_current_device();
    return d >= 0 && cudaDeviceGetPCIBusId(out, len, d) == cudaSuccess;
}

bool gpu_device_pci_bus_id(int ordinal, char* out, int len) {
    if (len <= 0)
        return false;
    out[0] = '\0';
    if (ordinal < 0)
        return false;
    if (cudaDeviceGetPCIBusId(out, len, ordinal) == cudaSuccess)
        return true;
    cudaGetLastError(); // an ordinal past the visible set is an answer, not a sticky error
    out[0] = '\0';
    return false;
}

// Current free device memory (bytes), 0 if no CUDA — the resident-forming backoff gate.
std::size_t gpu_free_vram_bytes() {
    std::size_t fr = 0, tt = 0;
    if (!gpu_available() || cudaMemGetInfo(&fr, &tt) != cudaSuccess)
        return 0;
    return fr;
}

// Total device memory (bytes), 0 if no CUDA. Bounds the resident A,B stash (leaving room for the
// following matvec's d_op + U/V) so it auto-backs-off where VRAM is tight.

std::size_t gpu_total_vram_bytes() {
    std::size_t fr = 0, tt = 0;
    if (!gpu_available() || cudaMemGetInfo(&fr, &tt) != cudaSuccess)
        return 0;
    return tt;
}

bool gpu_integrated() {
    int dev = 0, v = 0;
    if (!gpu_available() || cudaGetDevice(&dev) != cudaSuccess
        || cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, dev) != cudaSuccess)
        return false;
    return v != 0;
}

double gpu_pinned_h2d_gbs() {
    static double rate = -1.0;
    if (rate >= 0.0)
        return rate;
    rate = 0.0;
    if (!gpu_available())
        return rate;
    constexpr std::size_t kProbe = std::size_t{64} << 20; // bytes
    void* h = nullptr;
    double* d = nullptr;
    if (gpu_malloc_host(&h, kProbe, MemTag::Probe) != cudaSuccess) {
        cudaGetLastError();
        return rate;
    }
    if (gpu_malloc(&d, kProbe, MemTag::Probe) != cudaSuccess) {
        cudaGetLastError();
        gpu_free_host(h);
        return rate;
    }
    std::memset(h, 0, kProbe);
    cudaMemcpy(d, h, kProbe, cudaMemcpyHostToDevice); // warm the path
    cudaStreamSynchronize(0);
    const double t0 = gemm_now();
    constexpr int kReps = 4;
    for (int i = 0; i < kReps; ++i)
        cudaMemcpy(d, h, kProbe, cudaMemcpyHostToDevice);
    cudaStreamSynchronize(0);
    const double dt = gemm_now() - t0;
    cudaGetLastError();
    gpu_free(d);
    gpu_free_host(h);
    if (dt > 0)
        rate = kReps * static_cast<double>(kProbe) / dt / 1e9;
    return rate;
}

void gpu_sync_for_profile() {
    if (gpu_available())
        check_gpu(cudaStreamSynchronize(0), "profile sync");
}

// Contract in device.hpp. One lazily created handle + grow-only device buffers (the
// decimation calls this once per large sector, sequentially): upload rho, syevd in place,
// download w and the eigenvector columns. devInfo != 0 falls back to the host eigh.
namespace {
cusolverDnHandle_t g_eig_handle = nullptr;
double* g_eig_a = nullptr;
double* g_eig_w = nullptr;
int* g_eig_info = nullptr;
double* g_eig_work = nullptr;
std::size_t g_eig_cap = 0;  // doubles of g_eig_a
std::size_t g_eig_wcap = 0; // doubles of g_eig_work
} // namespace

bool gpu_eigh(int n, const double* a, double* w, double* v) {
    if (n <= 0)
        return false;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        cudaGetLastError();
        return false;
    }
    if (!g_eig_handle && cusolverDnCreate(&g_eig_handle) != CUSOLVER_STATUS_SUCCESS) {
        g_eig_handle = nullptr;
        return false;
    }
    const std::size_t nn = static_cast<std::size_t>(n) * n;
    if (nn > g_eig_cap) {
        if (g_eig_a)
            check_gpu(gpu_free(g_eig_a), "free eig a");
        if (g_eig_w)
            check_gpu(gpu_free(g_eig_w), "free eig w");
        if (g_eig_info)
            check_gpu(gpu_free(g_eig_info), "free eig info");
        g_eig_a = nullptr;
        g_eig_cap = 0;
        check_gpu(gpu_malloc(&g_eig_a, nn * sizeof(double), MemTag::Dense), "alloc eig a");
        check_gpu(gpu_malloc(&g_eig_w, static_cast<std::size_t>(n) * sizeof(double), MemTag::Dense), "alloc eig w");
        check_gpu(gpu_malloc(&g_eig_info, sizeof(int), MemTag::Dense), "alloc eig info");
        g_eig_cap = nn;
    }
    check_gpu(cudaMemcpy(g_eig_a, a, nn * sizeof(double), cudaMemcpyHostToDevice), "eig upload");
    int lwork = 0;
    if (cusolverDnDsyevd_bufferSize(g_eig_handle,
                                    CUSOLVER_EIG_MODE_VECTOR,
                                    CUBLAS_FILL_MODE_UPPER,
                                    n,
                                    g_eig_a,
                                    n,
                                    g_eig_w,
                                    &lwork)
        != CUSOLVER_STATUS_SUCCESS)
        return false;
    if (static_cast<std::size_t>(lwork) > g_eig_wcap) {
        if (g_eig_work)
            check_gpu(gpu_free(g_eig_work), "free eig work");
        g_eig_work = nullptr;
        g_eig_wcap = 0;
        check_gpu(gpu_malloc(&g_eig_work, static_cast<std::size_t>(lwork) * sizeof(double), MemTag::Dense),
                  "alloc eig work");
        g_eig_wcap = static_cast<std::size_t>(lwork);
    }
    if (cusolverDnDsyevd(g_eig_handle,
                         CUSOLVER_EIG_MODE_VECTOR,
                         CUBLAS_FILL_MODE_UPPER,
                         n,
                         g_eig_a,
                         n,
                         g_eig_w,
                         g_eig_work,
                         lwork,
                         g_eig_info)
        != CUSOLVER_STATUS_SUCCESS)
        return false;
    int info = -1;
    check_gpu(cudaMemcpy(&info, g_eig_info, sizeof(int), cudaMemcpyDeviceToHost), "eig info");
    if (info != 0)
        return false; // host eigh fallback decides the failure handling
    check_gpu(cudaMemcpy(w, g_eig_w, static_cast<std::size_t>(n) * sizeof(double), cudaMemcpyDeviceToHost),
              "eig w download");
    check_gpu(cudaMemcpy(v, g_eig_a, nn * sizeof(double), cudaMemcpyDeviceToHost), "eig v download");
    return true;
}

} // namespace compop
