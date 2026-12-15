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

#include <vector>

#include "compop/core/matrix.hpp"

namespace compop {

// Eigen-decomposition of a real symmetric matrix (LAPACK dsyevd, divide & conquer — several times
// faster than QR with eigenvectors at large n, and it threads). Eigenvalues are returned in
// ascending order. If evecs != nullptr, its columns are the corresponding (orthonormal)
// eigenvectors. With eigenvectors, throws above eigh_host_max_dim().
void eigh(const DenseMatrix& A, std::vector<double>& evals, DenseMatrix* evecs = nullptr);

// The largest dimension eigh solves with eigenvectors: dsyevd's workspace of 1 + 6n + 2n² doubles has
// to fit the 32-bit integers of the LAPACK interface (n = 32 766).
int eigh_host_max_dim();

// Set the BLAS backend's thread count (OpenBLAS; no-op on other backends). The process pins BLAS
// to 1 thread at load (matrix.cpp) and parallelizes at the task level; raise this only around a
// single large LAPACK call on otherwise idle cores (the dominant decimation eigh) and restore 1
// right after. Deterministic for a fixed count.
void blas_set_threads(int n);

// Convenience: the smallest eigenvalue of a real symmetric matrix.
double smallest_eigenvalue(const DenseMatrix& A);

// Thin SVD of a real matrix A (m x n): A = U * diag(s) * Vt, with k = min(m,n),
// U (m x k), s (k, descending), Vt (k x n). Uses LAPACK dgesdd.
void svd(const DenseMatrix& A, DenseMatrix& U, std::vector<double>& s, DenseMatrix& Vt);

} // namespace compop
