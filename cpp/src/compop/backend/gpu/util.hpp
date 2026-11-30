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

// Internal helpers shared by the GPU sources: error checks, the process-wide BLAS handle and the
// ledger-booked allocations. The handle is an inline function's local static, so all translation
// units share one. Not a public API.

#include "compop/backend/gpu/port.hpp"
#include "compop/backend/memory.hpp"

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

// The vendor allocation plus its booking in the memory ledger under `tag`. The frees find size
// and tag by pointer; like the vendor calls, they accept a null pointer.
cudaError_t gpu_malloc(void** p, std::size_t bytes, MemTag tag);
cudaError_t gpu_malloc_host(void** p, std::size_t bytes, MemTag tag);
cudaError_t gpu_malloc_managed(void** p, std::size_t bytes, MemTag tag);
cudaError_t gpu_free(void* p);
cudaError_t gpu_free_host(void* p);

template <class T>
cudaError_t gpu_malloc(T** p, std::size_t bytes, MemTag tag) {
    return gpu_malloc(reinterpret_cast<void**>(p), bytes, tag);
}
template <class T>
cudaError_t gpu_malloc_host(T** p, std::size_t bytes, MemTag tag) {
    return gpu_malloc_host(reinterpret_cast<void**>(p), bytes, tag);
}
template <class T>
cudaError_t gpu_malloc_managed(T** p, std::size_t bytes, MemTag tag) {
    return gpu_malloc_managed(reinterpret_cast<void**>(p), bytes, tag);
}

} // namespace compop
