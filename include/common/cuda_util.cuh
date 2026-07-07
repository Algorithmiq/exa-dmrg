#pragma once

// Internal CUDA helpers shared by the engine .cu files (qops: cuda_gemm/cuda_comp_bs/
// cuda_davidson; mpo: cuda_matvec): error checks and the process-wide cuBLAS handle.
// Header-only with inline definitions so all translation units share ONE cuBLAS handle
// (the inline function's local static is merged across TUs). Not a public API.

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


}  // namespace dmrg
