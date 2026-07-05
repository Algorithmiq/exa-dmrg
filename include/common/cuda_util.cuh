#pragma once

// Internal CUDA helpers shared by the common/ device kernels (cuda_gemm.cu, cuda_comp.cu):
// error checks, the process-wide cuBLAS handle, and RAII device buffers. Header-only with
// inline definitions so both translation units share ONE cuBLAS handle (the inline function's
// local static is merged across TUs). Not a public API — included relatively from src/common/.

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace dmrg {

inline void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " +
                                 cudaGetErrorString(e));
}
inline void check_cublas(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuBLAS error in ") + what + " (" +
                                 std::to_string(static_cast<int>(s)) + ")");
}

// Process-wide cuBLAS handle, created on first use (shared across all common/ .cu).
inline cublasHandle_t cublas_handle() {
    static cublasHandle_t h = [] {
        cublasHandle_t hh;
        check_cublas(cublasCreate(&hh), "cublasCreate");
        return hh;
    }();
    return h;
}

// RAII device buffers.
struct DevBuf {
    double* p = nullptr;
    explicit DevBuf(std::size_t n) {
        if (n) check_cuda(cudaMalloc(&p, n * sizeof(double)), "cudaMalloc");
    }
    ~DevBuf() {
        if (p) cudaFree(p);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};
struct DevPtrBuf {
    double** p = nullptr;
    explicit DevPtrBuf(std::size_t n) {
        if (n) check_cuda(cudaMalloc(&p, n * sizeof(double*)), "cudaMalloc ptr");
    }
    ~DevPtrBuf() {
        if (p) cudaFree(p);
    }
    DevPtrBuf(const DevPtrBuf&) = delete;
    DevPtrBuf& operator=(const DevPtrBuf&) = delete;
};

}  // namespace dmrg
