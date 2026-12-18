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
// eigenvectors.
void eigh(const DenseMatrix& A, std::vector<double>& evals, DenseMatrix* evecs = nullptr);

// Set the BLAS backend's thread count (OpenBLAS; no-op on other backends). The process pins BLAS
<<<<<<< HEAD
// to 1 thread at load (matrix.cpp) and parallelizes at the task level; raise this only around a
// single large LAPACK call on otherwise idle cores (the dominant decimation eigh) and restore 1
// right after. Deterministic for a fixed count.
=======
// to 1 thread at load (matrix.cpp), or keeps the count of OPENBLAS_NUM_THREADS when it is set and
// OpenBLAS is not an OpenMP build (which ignores it), and
// parallelizes at the task level; raise this only around a single large LAPACK call on otherwise
// idle cores (the dominant decimation eigh), through BlasThreadsScope. Deterministic for a fixed
// count. This call keeps the OpenMP thread count, also with an OpenMP build of OpenBLAS whose
// openblas_set_num_threads changes it. OpenBLAS 0.3.15's OpenMP build (AlmaLinux 8's) overrides
// both outside parallel regions: each BLAS call there sets its count to OpenMP's, so the pin holds
// only inside the regions, and an OpenMP count above its MAX_THREADS (128) is lowered to it. The
// Linux wheels bundle 0.3.34, which keeps both counts.
>>>>>>> 57fb632 (build(wheels): 📦 build OpenBLAS 0.3.34 with the kernels of current CPUs for the Linux wheels (#211))
void blas_set_threads(int n);

// Convenience: the smallest eigenvalue of a real symmetric matrix.
double smallest_eigenvalue(const DenseMatrix& A);

// Thin SVD of a real matrix A (m x n): A = U * diag(s) * Vt, with k = min(m,n),
// U (m x k), s (k, descending), Vt (k x n). Uses LAPACK dgesdd.
void svd(const DenseMatrix& A, DenseMatrix& U, std::vector<double>& s, DenseMatrix& Vt);

} // namespace compop
