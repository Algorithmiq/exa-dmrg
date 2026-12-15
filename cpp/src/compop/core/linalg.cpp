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

#include "compop/core/linalg.hpp"
#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <cassert>
#include <climits>
#include <stdexcept>
#include <string>

// LAPACK (Fortran) symmetric eigensolver and SVD.
extern "C" void dsyevd_(const char* jobz,
                        const char* uplo,
                        const int* n,
                        double* a,
                        const int* lda,
                        double* w,
                        double* work,
                        const int* lwork,
                        int* iwork,
                        const int* liwork,
                        int* info);
extern "C" void dgesdd_(const char* jobz,
                        const int* m,
                        const int* n,
                        double* a,
                        const int* lda,
                        double* s,
                        double* u,
                        const int* ldu,
                        double* vt,
                        const int* ldvt,
                        double* work,
                        const int* lwork,
                        int* iwork,
                        int* info);

namespace compop {

namespace {
// dsyevd's smallest workspace with eigenvectors, in doubles.
constexpr long long dsyevd_lwork(long long n) {
    return 1 + 6 * n + 2 * n * n;
}
// The largest n whose workspace a 32-bit LAPACK integer holds, by bisection: the workspace of lo
// fits, the one of hi does not.
constexpr int host_max_dim() {
    long long lo = 0, hi = 1 << 16;
    while (hi - lo > 1) {
        const long long mid = (lo + hi) / 2;
        (dsyevd_lwork(mid) <= INT_MAX ? lo : hi) = mid;
    }
    return static_cast<int>(lo);
}
constexpr int kHostMaxDim = host_max_dim();
} // namespace

int eigh_host_max_dim() {
    return kHostMaxDim;
}

void eigh(const DenseMatrix& A, std::vector<double>& evals, DenseMatrix* evecs) {
    assert(A.rows() == A.cols());
    const int n = A.rows();
    if (evecs && n > kHostMaxDim)
        throw std::runtime_error("the host eigensolve of dimension " + std::to_string(n) + " needs "
                                 + std::to_string(dsyevd_lwork(n))
                                 + " doubles of LAPACK workspace, more than a 32-bit LAPACK integer holds: the host "
                                   "solves dimensions up to "
                                 + std::to_string(kHostMaxDim));
    evals.assign(n, 0.0);
    if (n == 0) {
        if (evecs)
            *evecs = DenseMatrix();
        return;
    }

    // A is symmetric, so its row-major storage equals the column-major storage
    // LAPACK expects. dsyevd overwrites the buffer with eigenvectors (columns).
    // Divide & conquer (dsyevd), not QR (dsyev): for the large decimation sectors D&C is several
    // times faster with eigenvectors and its GEMM-heavy merge phase threads (the tridiagonal QR
    // iteration is inherently sequential, so a threaded dsyev gains little over 1 thread).
    // Costs the larger 1+6n+2n² workspace, which bounds n with a 32-bit LAPACK (eigh_host_max_dim);
    // deterministic for a fixed thread count.
    std::vector<double> a(A.data().begin(), A.data().end());
    const char jobz = evecs ? 'V' : 'N';
    const char uplo = 'U';
    int info = 0;

    // Workspace query (work + iwork).
    int lwork = -1, liwork = -1, iwq = 0;
    double wq = 0.0;
    dsyevd_(&jobz, &uplo, &n, a.data(), &n, evals.data(), &wq, &lwork, &iwq, &liwork, &info);
    if (info != 0)
        throw std::runtime_error("dsyevd workspace query failed");

    lwork = static_cast<int>(std::min(wq, static_cast<double>(INT_MAX)));
    liwork = iwq;
    std::vector<double> work(lwork > 0 ? lwork : 1);
    std::vector<int> iwork(liwork > 0 ? liwork : 1);
    dsyevd_(&jobz, &uplo, &n, a.data(), &n, evals.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0) {
        throw std::runtime_error("dsyevd failed");
    }

    if (evecs) {
        DenseMatrix V(n, n, 0.0);
        // Column-major output: eigenvector j has component i at a[i + j*n].
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                V(i, j) = a[static_cast<std::size_t>(j) * n + i];
        *evecs = V;
    }
}

double smallest_eigenvalue(const DenseMatrix& A) {
    std::vector<double> ev;
    eigh(A, ev, nullptr);
    return ev.front();
}

void svd(const DenseMatrix& A, DenseMatrix& U, std::vector<double>& s, DenseMatrix& Vt) {
    const int m = A.rows();
    const int n = A.cols();
    const int k = m < n ? m : n;
    if (m == 0 || n == 0) {
        U = DenseMatrix(m, 0);
        s.clear();
        Vt = DenseMatrix(0, n);
        return;
    }

    // LAPACK is column-major; build a column-major copy a[i + j*m] = A(i,j).
    std::vector<double> a(static_cast<std::size_t>(m) * n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            a[static_cast<std::size_t>(j) * m + i] = A(i, j);

    s.assign(k, 0.0);
    std::vector<double> u(static_cast<std::size_t>(m) * k);  // col-major m x k
    std::vector<double> vt(static_cast<std::size_t>(k) * n); // col-major k x n
    std::vector<int> iwork(8 * static_cast<std::size_t>(k));
    const char jobz = 'S';
    const int lda = m, ldu = m, ldvt = k;
    int info = 0;

    int lwork = -1;
    double wq = 0.0;
    dgesdd_(&jobz,
            &m,
            &n,
            a.data(),
            &lda,
            s.data(),
            u.data(),
            &ldu,
            vt.data(),
            &ldvt,
            &wq,
            &lwork,
            iwork.data(),
            &info);
    if (info != 0)
        throw std::runtime_error("dgesdd workspace query failed");

    lwork = static_cast<int>(wq);
    std::vector<double> work(lwork > 0 ? lwork : 1);
    dgesdd_(&jobz,
            &m,
            &n,
            a.data(),
            &lda,
            s.data(),
            u.data(),
            &ldu,
            vt.data(),
            &ldvt,
            work.data(),
            &lwork,
            iwork.data(),
            &info);
    if (info != 0)
        throw std::runtime_error("dgesdd failed");

    U = DenseMatrix(m, k, 0.0);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < k; ++j)
            U(i, j) = u[static_cast<std::size_t>(j) * m + i];
    Vt = DenseMatrix(k, n, 0.0);
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < n; ++j)
            Vt(i, j) = vt[static_cast<std::size_t>(j) * k + i];
}

} // namespace compop
