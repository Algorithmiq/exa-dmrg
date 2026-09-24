#pragma once

// Internal GPU helpers shared by the engine .cu/.hip files (qops: cuda_gemm/cuda_comp_bs/
// cuda_davidson; mpo: cuda_matvec): error checks and the process-wide BLAS handle.
// Header-only with inline definitions so all translation units share ONE handle
// (the inline function's local static is merged across TUs). Not a public API.

#if defined(DMRG_USE_HIP)
#include <hip/hip_runtime.h>
#include <hipblas.h>
#else
#include <cublas_v2.h>
#include <cuda_runtime.h>
#endif

#include <cstddef>
#include <stdexcept>
#include <string>

namespace dmrg {

namespace detail {

#if defined(DMRG_USE_HIP)
using gpu_error_t = hipError_t;
using gpu_blas_handle_t = hipblasHandle_t;
using gpu_blas_status_t = hipblasStatus_t;
constexpr gpu_error_t gpu_success = hipSuccess;
constexpr gpu_blas_status_t gpu_blas_success = HIPBLAS_STATUS_SUCCESS;
inline const char* gpu_get_error_string(gpu_error_t e) {
    return hipGetErrorString(e);
}
inline gpu_blas_status_t gpu_blas_create(gpu_blas_handle_t* h) {
    return hipblasCreate(h);
}
#else
using gpu_error_t = cudaError_t;
using gpu_blas_handle_t = cublasHandle_t;
using gpu_blas_status_t = cublasStatus_t;
constexpr gpu_error_t gpu_success = cudaSuccess;
constexpr gpu_blas_status_t gpu_blas_success = CUBLAS_STATUS_SUCCESS;
inline const char* gpu_get_error_string(gpu_error_t e) {
    return cudaGetErrorString(e);
}
inline gpu_blas_status_t gpu_blas_create(gpu_blas_handle_t* h) {
    return cublasCreate(h);
}
#endif

} // namespace detail

inline void check_cuda(detail::gpu_error_t e, const char* what) {
    if (e != detail::gpu_success)
        throw std::runtime_error(std::string("GPU runtime error in ") + what + ": " + detail::gpu_get_error_string(e));
}
inline void check_cublas(detail::gpu_blas_status_t s, const char* what) {
    if (s != detail::gpu_blas_success)
        throw std::runtime_error(std::string("GPU BLAS error in ") + what + " (" + std::to_string(static_cast<int>(s))
                                 + ")");
}

// Process-wide cuBLAS handle, created on first use (shared across all common/ .cu).
inline detail::gpu_blas_handle_t cublas_handle() {
    static detail::gpu_blas_handle_t h = [] {
        detail::gpu_blas_handle_t hh;
        check_cublas(detail::gpu_blas_create(&hh), "cublasCreate");
        return hh;
    }();
    return h;
}

} // namespace dmrg
