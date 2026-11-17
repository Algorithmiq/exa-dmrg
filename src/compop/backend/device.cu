#include "compop/backend/device.hpp"

#include "compop/backend/cuda_runtime.hpp"
#include "compop/backend/cuda_util.cuh"
#include "compop/backend/gpu_internal.cuh"

#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <cstddef>
#include <cstring>

namespace compop {

using namespace detail;

// Contract in device.hpp: must precede the first CUDA call (the cuBLAS handle static and the
// device pools pin the then-current device).
bool gpu_set_device(int device) {
    return cuda_available() && cudaSetDevice(device) == cudaSuccess;
}

// Diagnostic sibling of gpu_set_device: nullptr on success, else the CUDA error string — so a
// failing node can be IDENTIFIED (a broken driver/cgroup on one node of a large allocation
// looks like a plain "failed" on 4 anonymous ranks otherwise).
const char* gpu_set_device_error(int device) {
    if (!cuda_available())
        return "no CUDA runtime/device visible (cuda_available() = false)";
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
    if (cuda_available() && cudaGetDevice(&d) != cudaSuccess)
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

// Current FREE device memory (bytes), 0 if no CUDA — the resident-forming backoff gate.
std::size_t gpu_free_vram_bytes() {
    std::size_t fr = 0, tt = 0;
    if (!cuda_available() || cudaMemGetInfo(&fr, &tt) != cudaSuccess)
        return 0;
    return fr;
}

// TOTAL device memory (bytes), 0 if no CUDA. Bounds the resident A,B stash (leaving room for the
// following matvec's d_op + U/V) so it auto-backs-off where VRAM is tight.

std::size_t gpu_total_vram_bytes() {
    std::size_t fr = 0, tt = 0;
    if (!cuda_available() || cudaMemGetInfo(&fr, &tt) != cudaSuccess)
        return 0;
    return tt;
}

double gpu_pinned_h2d_gbs() {
    static double rate = -1.0;
    if (rate >= 0.0)
        return rate;
    rate = 0.0;
    if (!cuda_available())
        return rate;
    constexpr std::size_t kProbe = std::size_t{64} << 20; // bytes
    void* h = nullptr;
    double* d = nullptr;
    if (cudaMallocHost(&h, kProbe) != cudaSuccess) {
        cudaGetLastError();
        return rate;
    }
    if (cudaMalloc(&d, kProbe) != cudaSuccess) {
        cudaGetLastError();
        cudaFreeHost(h);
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
    cudaFree(d);
    cudaFreeHost(h);
    if (dt > 0)
        rate = kReps * static_cast<double>(kProbe) / dt / 1e9;
    return rate;
}

void gpu_sync_for_profile() {
    if (cuda_available())
        check_cuda(cudaStreamSynchronize(0), "profile sync");
}

// Contract in device.hpp. One lazily created handle + grow-only device buffers (the
// decimation calls this once per LARGE sector, sequentially): upload rho, syevd in place,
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
            check_cuda(cudaFree(g_eig_a), "free eig a");
        if (g_eig_w)
            check_cuda(cudaFree(g_eig_w), "free eig w");
        if (g_eig_info)
            check_cuda(cudaFree(g_eig_info), "free eig info");
        g_eig_a = nullptr;
        g_eig_cap = 0;
        check_cuda(cudaMalloc(&g_eig_a, nn * sizeof(double)), "alloc eig a");
        check_cuda(cudaMalloc(&g_eig_w, static_cast<std::size_t>(n) * sizeof(double)), "alloc eig w");
        check_cuda(cudaMalloc(&g_eig_info, sizeof(int)), "alloc eig info");
        g_eig_cap = nn;
    }
    check_cuda(cudaMemcpy(g_eig_a, a, nn * sizeof(double), cudaMemcpyHostToDevice), "eig upload");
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
            check_cuda(cudaFree(g_eig_work), "free eig work");
        g_eig_work = nullptr;
        g_eig_wcap = 0;
        check_cuda(cudaMalloc(&g_eig_work, static_cast<std::size_t>(lwork) * sizeof(double)), "alloc eig work");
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
    check_cuda(cudaMemcpy(&info, g_eig_info, sizeof(int), cudaMemcpyDeviceToHost), "eig info");
    if (info != 0)
        return false; // host eigh fallback decides the failure handling
    check_cuda(cudaMemcpy(w, g_eig_w, static_cast<std::size_t>(n) * sizeof(double), cudaMemcpyDeviceToHost),
               "eig w download");
    check_cuda(cudaMemcpy(v, g_eig_a, nn * sizeof(double), cudaMemcpyDeviceToHost), "eig v download");
    return true;
}

} // namespace compop
