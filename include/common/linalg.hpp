#pragma once

#include <vector>

#include "common/matrix.hpp"

namespace dmrg {

// Eigen-decomposition of a real symmetric matrix (LAPACK dsyevd, divide & conquer — several times
// faster than QR with eigenvectors at large n, and it threads). Eigenvalues are returned in
// ascending order. If evecs != nullptr, its columns are the corresponding (orthonormal)
// eigenvectors.
void eigh(const DenseMatrix& A, std::vector<double>& evals,
          DenseMatrix* evecs = nullptr);

// Set the BLAS backend's thread count (OpenBLAS; no-op on other backends). The process pins BLAS
// to 1 thread at load (matrix.cpp) and parallelizes at the task level; raise this ONLY around a
// single large LAPACK call on otherwise idle cores (the dominant decimation eigh) and restore 1
// right after. Deterministic for a fixed count.
void blas_set_threads(int n);

// Convenience: the smallest eigenvalue of a real symmetric matrix.
double smallest_eigenvalue(const DenseMatrix& A);

// Thin SVD of a real matrix A (m x n): A = U * diag(s) * Vt, with k = min(m,n),
// U (m x k), s (k, descending), Vt (k x n). Uses LAPACK dgesdd.
void svd(const DenseMatrix& A, DenseMatrix& U, std::vector<double>& s,
         DenseMatrix& Vt);

}  // namespace dmrg
