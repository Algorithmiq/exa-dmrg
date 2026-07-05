#pragma once

#include <vector>

#include "common/matrix.hpp"

namespace dmrg {

// Eigen-decomposition of a real symmetric matrix (LAPACK dsyev). Eigenvalues are
// returned in ascending order. If evecs != nullptr, its columns are the
// corresponding (orthonormal) eigenvectors.
void eigh(const DenseMatrix& A, std::vector<double>& evals,
          DenseMatrix* evecs = nullptr);

// Convenience: the smallest eigenvalue of a real symmetric matrix.
double smallest_eigenvalue(const DenseMatrix& A);

// Thin SVD of a real matrix A (m x n): A = U * diag(s) * Vt, with k = min(m,n),
// U (m x k), s (k, descending), Vt (k x n). Uses LAPACK dgesdd.
void svd(const DenseMatrix& A, DenseMatrix& U, std::vector<double>& s,
         DenseMatrix& Vt);

}  // namespace dmrg
