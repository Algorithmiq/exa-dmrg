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

#include "compop/core/matrix.hpp"

#include <omp.h>
#include <cassert>
#include <cstdlib>
#include <map>
#include <tuple>
#include <vector>

namespace {
// BLAS backend init, run at load: pins OpenBLAS to one thread unless OPENBLAS_NUM_THREADS is set, because
// the engine parallelizes with OpenMP above the BLAS calls and nested threading would oversubscribe the
// cores. MKL_THREADING_LAYER=GNU, set unless the environment has a value, makes an MKL build use the GNU
// OpenMP runtime.
extern "C" void openblas_set_num_threads(int) __attribute__((weak));
extern "C" int openblas_get_num_threads(void) __attribute__((weak));
extern "C" int openblas_get_parallel(void) __attribute__((weak));

// The OpenMP build of OpenBLAS (0.3.15 at least) sets the OpenMP thread count too: keep the engine's.
// OpenBLAS 0.3.15 then resets its own count to OpenMP's at its next call outside a parallel region,
// so the pin holds only inside them, where OpenBLAS runs one thread anyway; 0.3.34 keeps the count.
void set_openblas_threads(int n) {
    if (&openblas_set_num_threads == nullptr)
        return;
    const int omp_threads = omp_get_max_threads();
    openblas_set_num_threads(n);
    omp_set_num_threads(omp_threads);
}

// The BLAS thread count of the load, which blas_restore_threads sets back: 1, or the count that a
// pthreads OpenBLAS read from OPENBLAS_NUM_THREADS. An OpenMP build ignores the variable and reports
// OpenMP's count, and once set that count holds also inside parallel regions, where its serialized
// team never runs the other threads' share and the call spins forever: it gets 1.
const int kBlasThreadsAtLoad = [] {
    setenv("MKL_THREADING_LAYER", "GNU", 0);
    const bool openmp_build = &openblas_get_parallel != nullptr && openblas_get_parallel() == 2;
    if (!std::getenv("OPENBLAS_NUM_THREADS") || openmp_build) {
        set_openblas_threads(1);
        return 1;
    }
    return &openblas_get_num_threads != nullptr ? openblas_get_num_threads() : 1;
}();
} // namespace

namespace compop {
// Scoped BLAS-thread override (contract in linalg.hpp): the single-thread pin above is right for
// the sweep's own OpenMP parallelism, but a single large LAPACK call on otherwise idle cores (the
// dominant decimation-sector eigh) wants them all. BlasThreadsScope restores the count of the load
// afterwards. No-op when the weak symbol is absent (a non-OpenBLAS build keeps its own threading).
void blas_set_threads(int n) {
    set_openblas_threads(n > 0 ? n : 1);
}

void blas_restore_threads() {
    set_openblas_threads(kBlasThreadsAtLoad);
}
} // namespace compop

// BLAS (Fortran, column-major) general matrix multiply.
extern "C" void dgemm_(const char* transa,
                       const char* transb,
                       const int* m,
                       const int* n,
                       const int* k,
                       const double* alpha,
                       const double* a,
                       const int* lda,
                       const double* b,
                       const int* ldb,
                       const double* beta,
                       double* c,
                       const int* ldc);

// CBLAS (row-major) GEMM and batched GEMM (MKL). Declared here (the CBLAS ABI is
// stable; enums are ints) to avoid a hard dependency on the MKL headers. Weak so
// the build links even if the BLAS lacks them.
extern "C" void cblas_dgemm(int Layout,
                            int TransA,
                            int TransB,
                            int M,
                            int N,
                            int K,
                            double alpha,
                            const double* A,
                            int lda,
                            const double* B,
                            int ldb,
                            double beta,
                            double* C,
                            int ldc) __attribute__((weak));
extern "C" void cblas_dgemm_batch(int Layout,
                                  const int* TransA,
                                  const int* TransB,
                                  const int* M,
                                  const int* N,
                                  const int* K,
                                  const double* alpha,
                                  const double** A,
                                  const int* lda,
                                  const double** B,
                                  const int* ldb,
                                  const double* beta,
                                  double** C,
                                  const int* ldc,
                                  int group_count,
                                  const int* group_size) __attribute__((weak));

namespace {
constexpr int kRowMajor = 101, kNoTrans = 111, kTrans = 112;
}

namespace compop {

void gemm(double alpha, const DenseMatrix& A, const DenseMatrix& B, double beta, DenseMatrix& C) {
    assert(A.cols() == B.rows());
    assert(C.rows() == A.rows() && C.cols() == B.cols());
    const int m = A.rows();
    const int k = A.cols();
    const int n = B.cols();
    if (m == 0 || n == 0)
        return;
    if (k == 0) {
        for (double& x : C.data())
            x *= beta;
        return;
    }
    // Row-major C(m,n) = alpha*A(m,k)*B(k,n) + beta*C via column-major dgemm:
    // compute it as C^T = B^T * A^T by swapping the operands and dimensions.
    const char nt = 'N';
    dgemm_(&nt, &nt, &n, &m, &k, &alpha, B.data().data(), &n, A.data().data(), &k, &beta, C.data().data(), &n);
}

void gemm(double alpha,
          const DenseMatrix& A,
          bool transA,
          const DenseMatrix& B,
          bool transB,
          double beta,
          DenseMatrix& C) {
    const int m = C.rows(), n = C.cols();
    const int k = transA ? A.rows() : A.cols();
    if (m == 0 || n == 0)
        return;
    if (k == 0) {
        for (double& x : C.data())
            x *= beta;
        return;
    }
    cblas_dgemm(kRowMajor,
                transA ? kTrans : kNoTrans,
                transB ? kTrans : kNoTrans,
                m,
                n,
                k,
                alpha,
                A.data().data(),
                A.cols(),
                B.data().data(),
                B.cols(),
                beta,
                C.data().data(),
                C.cols());
}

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
              int ldc) {
    if (m == 0 || n == 0)
        return;
    if (k == 0) {
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                C[i * ldc + j] *= beta;
        return;
    }
    cblas_dgemm(kRowMajor,
                transA ? kTrans : kNoTrans,
                transB ? kTrans : kNoTrans,
                m,
                n,
                k,
                alpha,
                A,
                lda,
                B,
                ldb,
                beta,
                C,
                ldc);
}

void batched_gemm(const std::vector<BatchGemm>& batch) {
    if (batch.empty())
        return;

    // cblas_dgemm_batch groups GEMMs that share all shape/scalar parameters; the
    // A/B/C pointer arrays are flattened in group order.
    struct Key {
        int ta, tb, m, n, k, lda, ldb, ldc;
        double alpha, beta;
        bool operator<(const Key& o) const {
            return std::tie(ta, tb, m, n, k, lda, ldb, ldc, alpha, beta)
                   < std::tie(o.ta, o.tb, o.m, o.n, o.k, o.lda, o.ldb, o.ldc, o.alpha, o.beta);
        }
    };
    std::map<Key, std::vector<int>> groups;
    for (int i = 0; i < static_cast<int>(batch.size()); ++i) {
        const BatchGemm& b = batch[i];
        groups[{b.transA ? kTrans : kNoTrans,
                b.transB ? kTrans : kNoTrans,
                b.m,
                b.n,
                b.k,
                b.lda,
                b.ldb,
                b.ldc,
                b.alpha,
                b.beta}]
            .push_back(i);
    }

    const int gc = static_cast<int>(groups.size());
    std::vector<int> ta(gc), tb(gc), m(gc), n(gc), k(gc), lda(gc), ldb(gc), ldc(gc), gsize(gc);
    std::vector<double> alpha(gc), beta(gc);
    std::vector<const double*> A, B;
    std::vector<double*> C;
    A.reserve(batch.size());
    B.reserve(batch.size());
    C.reserve(batch.size());
    int g = 0;
    for (const auto& [key, idxs] : groups) {
        ta[g] = key.ta;
        tb[g] = key.tb;
        m[g] = key.m;
        n[g] = key.n;
        k[g] = key.k;
        lda[g] = key.lda;
        ldb[g] = key.ldb;
        ldc[g] = key.ldc;
        alpha[g] = key.alpha;
        beta[g] = key.beta;
        gsize[g] = static_cast<int>(idxs.size());
        for (int i : idxs) {
            A.push_back(batch[i].A);
            B.push_back(batch[i].B);
            C.push_back(batch[i].C);
        }
        ++g;
    }

    if (cblas_dgemm_batch) {
        cblas_dgemm_batch(kRowMajor,
                          ta.data(),
                          tb.data(),
                          m.data(),
                          n.data(),
                          k.data(),
                          alpha.data(),
                          A.data(),
                          lda.data(),
                          B.data(),
                          ldb.data(),
                          beta.data(),
                          C.data(),
                          ldc.data(),
                          gc,
                          gsize.data());
        return;
    }
    // Fallback (no batched BLAS): a row-major cblas_dgemm per task.
    for (const BatchGemm& b : batch)
        cblas_dgemm(kRowMajor,
                    b.transA ? kTrans : kNoTrans,
                    b.transB ? kTrans : kNoTrans,
                    b.m,
                    b.n,
                    b.k,
                    b.alpha,
                    b.A,
                    b.lda,
                    b.B,
                    b.ldb,
                    b.beta,
                    b.C,
                    b.ldc);
}

BatchedPlan plan_batched_gemm(const std::vector<BatchGemm>& batch) {
    constexpr int kNoTrans = 111, kTrans = 112;
    struct Key {
        int ta, tb, m, n, k, lda, ldb, ldc;
        double alpha, beta;
        bool operator<(const Key& o) const {
            return std::tie(ta, tb, m, n, k, lda, ldb, ldc, alpha, beta)
                   < std::tie(o.ta, o.tb, o.m, o.n, o.k, o.lda, o.ldb, o.ldc, o.alpha, o.beta);
        }
    };
    std::map<Key, std::vector<int>> groups;
    for (int i = 0; i < static_cast<int>(batch.size()); ++i) {
        const BatchGemm& b = batch[i];
        groups[{b.transA ? kTrans : kNoTrans,
                b.transB ? kTrans : kNoTrans,
                b.m,
                b.n,
                b.k,
                b.lda,
                b.ldb,
                b.ldc,
                b.alpha,
                b.beta}]
            .push_back(i);
    }
    BatchedPlan p;
    p.total = static_cast<int>(batch.size());
    for (const auto& [key, idxs] : groups) {
        p.transA.push_back(key.ta);
        p.transB.push_back(key.tb);
        p.m.push_back(key.m);
        p.n.push_back(key.n);
        p.k.push_back(key.k);
        p.lda.push_back(key.lda);
        p.ldb.push_back(key.ldb);
        p.ldc.push_back(key.ldc);
        p.alpha.push_back(key.alpha);
        p.beta.push_back(key.beta);
        p.gsize.push_back(static_cast<int>(idxs.size()));
        for (int i : idxs)
            p.order.push_back(i);
    }
    return p;
}

void run_batched_gemm(const BatchedPlan& p, const double** A, const double** B, double** C) {
    if (p.total == 0)
        return;
    const int gc = static_cast<int>(p.gsize.size());
    if (cblas_dgemm_batch) {
        cblas_dgemm_batch(101,
                          p.transA.data(),
                          p.transB.data(),
                          p.m.data(),
                          p.n.data(),
                          p.k.data(),
                          p.alpha.data(),
                          A,
                          p.lda.data(),
                          B,
                          p.ldb.data(),
                          p.beta.data(),
                          C,
                          p.ldc.data(),
                          gc,
                          p.gsize.data());
        return;
    }
    int pos = 0; // fallback: per-GEMM cblas_dgemm walking the groups
    for (int g = 0; g < gc; ++g)
        for (int j = 0; j < p.gsize[g]; ++j, ++pos)
            cblas_dgemm(101,
                        p.transA[g],
                        p.transB[g],
                        p.m[g],
                        p.n[g],
                        p.k[g],
                        p.alpha[g],
                        A[pos],
                        p.lda[g],
                        B[pos],
                        p.ldb[g],
                        p.beta[g],
                        C[pos],
                        p.ldc[g]);
}

} // namespace compop
