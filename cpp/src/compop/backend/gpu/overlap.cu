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

// GpuOverlap — see compop/gpu_overlap.hpp. Plain cuBLAS on the handle's own stream, one GEMM pair
// per task, in order: tasks that add into the same F block run one after the other on one stream.
#include "compop/state/gpu_overlap.hpp"

#include <algorithm>
#include <utility>

#include "compop/backend/gpu/util.hpp"

namespace compop {

namespace {
struct DevBuf {
    double* p = nullptr;
    std::size_t n = 0;
    void ensure(std::size_t want) {
        if (want <= n)
            return;
        if (p)
            gpu_free(p);
        p = nullptr;
        n = 0;
        check_gpu(gpu_malloc(&p, std::max<std::size_t>(want, 1) * sizeof(double), MemTag::Overlap),
                  "cudaMalloc (overlap)");
        n = want;
    }
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() {
        if (p)
            gpu_free(p);
    }
};

// Row-major C(m×n) = op(A)·op(B) + beta·C through column-major cuBLAS: the same call with the
// operands swapped.
void gemm_rm(cublasHandle_t h,
             bool ta,
             bool tb,
             int m,
             int n,
             int k,
             const double* A,
             int lda,
             const double* B,
             int ldb,
             double beta,
             double* C,
             int ldc) {
    const double one = 1.0;
    check_blas(cublasDgemm(h,
                           tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                           ta ? CUBLAS_OP_T : CUBLAS_OP_N,
                           n,
                           m,
                           k,
                           &one,
                           B,
                           ldb,
                           A,
                           lda,
                           &beta,
                           C,
                           ldc),
               "cublasDgemm (overlap)");
}
} // namespace

struct GpuOverlap::Impl {
    DevBuf env, next, blocks, x;
    std::size_t env_n = 0;
    cudaStream_t s = nullptr;
};

GpuOverlap::GpuOverlap(const std::vector<double>& e0) : impl_(new Impl) {
    Impl& I = *impl_;
    check_blas(cublasGetStream(blas_handle(), &I.s), "cublasGetStream (overlap)");
    I.env.ensure(e0.size());
    check_gpu(cudaMemcpyAsync(I.env.p, e0.data(), e0.size() * sizeof(double), cudaMemcpyHostToDevice, I.s),
              "upload (overlap)");
    I.env_n = e0.size();
    check_gpu(cudaStreamSynchronize(I.s), "sync (overlap)");
}

GpuOverlap::~GpuOverlap() {
    delete impl_;
}

void GpuOverlap::site(const std::vector<double>& blocks,
                      std::size_t next,
                      std::size_t scratch,
                      const std::vector<OverlapTask>& tasks) {
    Impl& I = *impl_;
    const cublasHandle_t h = blas_handle();
    I.blocks.ensure(blocks.size());
    I.next.ensure(next);
    I.x.ensure(scratch);
    if (!blocks.empty())
        check_gpu(
            cudaMemcpyAsync(I.blocks.p, blocks.data(), blocks.size() * sizeof(double), cudaMemcpyHostToDevice, I.s),
            "upload (overlap)");
    if (next > 0)
        check_gpu(cudaMemsetAsync(I.next.p, 0, next * sizeof(double), I.s), "memset (overlap)");
    for (const OverlapTask& t : tasks) {
        const double* A = I.blocks.p + t.a;
        const double* B = I.blocks.p + t.b;
        const double* E = I.env.p + t.e;
        double* F = I.next.p + t.f;
        const int lda = t.at ? t.ar : t.ac; // A stored ar × ac, or ac × ar
        const int ldb = t.bt ? t.br : t.bc; // B stored br × bc, or bc × br
        if (t.left) {
            // X = E·B (ar × bc), then F += Aᵀ·X
            gemm_rm(h, false, t.bt, t.ar, t.bc, t.br, E, t.br, B, ldb, 0.0, I.x.p, t.bc);
            gemm_rm(h, !t.at, false, t.ac, t.bc, t.ar, A, lda, I.x.p, t.bc, 1.0, F, t.bc);
        }
        else {
            // Y = Aᵀ·E (ac × br), then F += Y·B
            gemm_rm(h, !t.at, false, t.ac, t.br, t.ar, A, lda, E, t.br, 0.0, I.x.p, t.br);
            gemm_rm(h, false, t.bt, t.ac, t.bc, t.br, I.x.p, t.br, B, ldb, 1.0, F, t.bc);
        }
    }
    std::swap(I.env.p, I.next.p); // the buffers, not the DevBufs: those would be copied and freed
    std::swap(I.env.n, I.next.n);
    I.env_n = next;
    // The host reuses `blocks` for the next site.
    check_gpu(cudaStreamSynchronize(I.s), "sync (overlap)");
}

std::vector<double> GpuOverlap::env() const {
    const Impl& I = *impl_;
    std::vector<double> out(I.env_n);
    if (!out.empty())
        check_gpu(cudaMemcpyAsync(out.data(), I.env.p, out.size() * sizeof(double), cudaMemcpyDeviceToHost, I.s),
                  "download (overlap)");
    check_gpu(cudaStreamSynchronize(I.s), "sync (overlap)");
    return out;
}

} // namespace compop
