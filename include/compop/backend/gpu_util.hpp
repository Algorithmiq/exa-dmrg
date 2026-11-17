#pragma once

// Internal helpers shared by the GPU sources (backend, comm, store, algebra, matvec, solver and
// state): error checks and the process-wide BLAS handle. Header-only with inline definitions so
// all translation units share ONE handle (the inline function's local static is merged across
// TUs). Not a public API.

#include "compop/backend/gpu_port.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace compop {

inline void check_gpu(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
}
inline void check_blas(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuBLAS error in ") + what + " (" + std::to_string(static_cast<int>(s))
                                 + ")");
}

// Process-wide BLAS handle, created on first use.
inline cublasHandle_t blas_handle() {
    static cublasHandle_t h = [] {
        cublasHandle_t hh;
        check_blas(cublasCreate(&hh), "cublasCreate");
        return hh;
    }();
    return h;
}

} // namespace compop
