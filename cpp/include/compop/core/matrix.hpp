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

#include <cassert>
#include <cstddef>
#include <vector>

namespace compop {

// Minimal dense, row-major matrix of doubles. Naive arithmetic is fine for the
// small cases it serves; performance-critical paths use BLAS or the GPU.
class DenseMatrix {
public:
    DenseMatrix() = default;
    // A rows × cols matrix with every element init.
    DenseMatrix(int rows, int cols, double init = 0.0)
        : rows_(rows),
          cols_(cols),
          data_(static_cast<std::size_t>(rows) * cols, init) {}
    // Adopt an existing row-major buffer (must hold exactly rows*cols doubles) by move — no copy, no
    // zero-fill. Used to hand a GPU download straight into a block without the intermediate std::copy.
    DenseMatrix(int rows, int cols, std::vector<double>&& data) : rows_(rows), cols_(cols), data_(std::move(data)) {}

    int rows() const { return rows_; }
    int cols() const { return cols_; }
    // Whether the matrix has no element.
    bool empty() const { return rows_ == 0 || cols_ == 0; }

    // Element (i, j), unchecked.
    double operator()(int i, int j) const { return data_[idx(i, j)]; }
    double& operator()(int i, int j) { return data_[idx(i, j)]; }

    // The elements, row-major.
    const std::vector<double>& data() const { return data_; }
    std::vector<double>& data() { return data_; }

private:
    std::size_t idx(int i, int j) const { return static_cast<std::size_t>(i) * cols_ + j; }
    int rows_ = 0;
    int cols_ = 0;
    std::vector<double> data_;
};

// C = beta*C + alpha*A*B  (A: m x k, B: k x n, C: m x n). Backed by BLAS dgemm.
void gemm(double alpha, const DenseMatrix& A, const DenseMatrix& B, double beta, DenseMatrix& C);

// C = beta*C + alpha*op(A)*op(B), op(X)=X^T if the trans flag is set. Row-major,
// backed by cblas_dgemm. Shapes implied by C and the trans flags.
void gemm(double alpha,
          const DenseMatrix& A,
          bool transA,
          const DenseMatrix& B,
          bool transB,
          double beta,
          DenseMatrix& C);

// Row-major GEMM on raw strided sub-blocks: C(m x n) = beta*C + alpha*op(A)*op(B),
// op(X)=X^T if the trans flag is set. lda/ldb/ldc are the row strides (number of
// columns of the storage each sub-block lives in), so A/B/C may point at an offset
// inside a larger matrix. Backed by cblas_dgemm.
void gemm_raw(bool transA,
              bool transB,
              int m,
              int n,
              int k,
              double alpha,
              const double* A,
              int lda,
              const double* B,
              int ldb,
              double beta,
              double* C,
              int ldc);

// One row-major GEMM in a batch: C(m x n) = alpha*op(A)*op(B) + beta*C, where
// op(A)=A^T if transA (A then k x m), op(B)=B^T if transB (B then n x k). lda/
// ldb/ldc are the row strides (number of columns) of the stored matrices.
struct BatchGemm {
    bool transA = false, transB = false;
    int m = 0, n = 0, k = 0;
    double alpha = 1.0, beta = 0.0;
    const double* A = nullptr;
    int lda = 0;
    const double* B = nullptr;
    int ldb = 0;
    double* C = nullptr;
    int ldc = 0;
};

// Execute a batch of independent GEMMs in one call: grouped by shape and scalars
// through cblas_dgemm_batch where the BLAS has it, else one cblas_dgemm per
// entry. With single-thread BLAS
// the group members run sequentially, so accumulating (beta=1) into a shared C
// across tasks in one batch is safe.
void batched_gemm(const std::vector<BatchGemm>& batch);

// Precomputed grouping for a batch whose shapes are fixed across many executions
// (only the A/B/C pointers change). Build once with plan_batched_gemm, then call
// run_batched_gemm with pointer arrays in plan order each time -- avoids
// re-grouping per call. order[p] = index into the original spec list.
struct BatchedPlan {
    std::vector<int> transA, transB, m, n, k, lda, ldb, ldc, gsize;
    std::vector<double> alpha, beta;
    std::vector<int> order;
    int total = 0;
};
// The plan of a batch: its entries grouped by shape and scalars, order listing them group by group.
BatchedPlan plan_batched_gemm(const std::vector<BatchGemm>& batch);
// A/B/C are flattened pointer arrays of length plan.total, in plan order.
void run_batched_gemm(const BatchedPlan& plan, const double** A, const double** B, double** C);

// A · B as a new matrix.
inline DenseMatrix matmul(const DenseMatrix& A, const DenseMatrix& B) {
    DenseMatrix C(A.rows(), B.cols(), 0.0);
    gemm(1.0, A, B, 0.0, C);
    return C;
}

// Aᵀ as a new matrix.
inline DenseMatrix transpose(const DenseMatrix& A) {
    DenseMatrix T(A.cols(), A.rows(), 0.0);
    for (int i = 0; i < A.rows(); ++i)
        for (int j = 0; j < A.cols(); ++j)
            T(j, i) = A(i, j);
    return T;
}

// Kronecker product: (A x B)(ia*B.rows+ib, ja*B.cols+jb) = A(ia,ja)*B(ib,jb).
inline DenseMatrix kron(const DenseMatrix& A, const DenseMatrix& B) {
    DenseMatrix C(A.rows() * B.rows(), A.cols() * B.cols(), 0.0);
    for (int ia = 0; ia < A.rows(); ++ia)
        for (int ja = 0; ja < A.cols(); ++ja) {
            const double av = A(ia, ja);
            if (av == 0.0)
                continue;
            for (int ib = 0; ib < B.rows(); ++ib)
                for (int jb = 0; jb < B.cols(); ++jb)
                    C(ia * B.rows() + ib, ja * B.cols() + jb) = av * B(ib, jb);
        }
    return C;
}

} // namespace compop
