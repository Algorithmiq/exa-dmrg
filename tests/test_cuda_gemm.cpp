// Smoke test for the GPU batched-GEMM backend: run a batch of GEMMs (several
// shape groups, with/without transpose, many per group) on the GPU and verify the
// results match the CPU cblas_dgemm_batch path bit-for-bit within tolerance.
// Skips (passes) when no CUDA device is available, so CPU-only CI stays green.

#include <cmath>
#include <cstdio>
#include <vector>

#include "common/cuda_runtime.hpp" // cuda_available
#include "common/matrix.hpp"
#include "qops/cuda_gemm.hpp"

using namespace dmrg;

namespace {

// Cheap deterministic PRNG (no <random> dependency, reproducible).
struct Rng {
    unsigned long s = 88172645463325252ULL;
    double next() { // xorshift -> (-1, 1)
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<double>(s % 20001) / 10000.0 - 1.0;
    }
};

int failures = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++failures;
    }
}

} // namespace

int main() {
    if (!cuda_available()) {
        std::printf("SKIP: test_cuda_gemm (no CUDA device)\n");
        return 0;
    }

    Rng rng;
    // A mix of shapes; each appears multiple times so groups have batchCount > 1.
    // {m, n, k, transA, transB}
    struct Shape {
        int m, n, k;
        bool ta, tb;
        int reps;
    };
    const std::vector<Shape> shapes = {
        {4, 5, 3, false, false, 6},
        {4, 5, 3, false, true, 4}, // same m,n,k but transB -> different group
        {7, 2, 6, true, false, 5},
        {3, 3, 3, true, true, 3},
        {1, 8, 4, false, false, 2},
    };

    // Backing storage: per task its own A, B, C buffers (packed, lda = #cols).
    std::vector<std::vector<double>> Abuf, Bbuf, Cref, Cgpu;
    std::vector<BatchGemm> ref_batch, gpu_batch;

    for (const Shape& sh : shapes) {
        for (int r = 0; r < sh.reps; ++r) {
            const int Ar = sh.ta ? sh.k : sh.m, Ac = sh.ta ? sh.m : sh.k;
            const int Br = sh.tb ? sh.n : sh.k, Bc = sh.tb ? sh.k : sh.n;
            std::vector<double> A(static_cast<std::size_t>(Ar) * Ac);
            std::vector<double> B(static_cast<std::size_t>(Br) * Bc);
            for (double& x : A)
                x = rng.next();
            for (double& x : B)
                x = rng.next();
            std::vector<double> c0(static_cast<std::size_t>(sh.m) * sh.n);
            for (double& x : c0)
                x = rng.next(); // nonzero start; beta below

            Abuf.push_back(std::move(A));
            Bbuf.push_back(std::move(B));
            Cref.push_back(c0);
            Cgpu.push_back(c0);
            const double alpha = 1.0, beta = 0.5; // beta!=0 exercises C upload
            const int idx = static_cast<int>(Abuf.size()) - 1;
            BatchGemm g{sh.ta,
                        sh.tb,
                        sh.m,
                        sh.n,
                        sh.k,
                        alpha,
                        beta,
                        Abuf[idx].data(),
                        Ac,
                        Bbuf[idx].data(),
                        Bc,
                        nullptr,
                        sh.n};
            BatchGemm gref = g, ggpu = g;
            gref.C = Cref[idx].data();
            ggpu.C = Cgpu[idx].data();
            ref_batch.push_back(gref);
            gpu_batch.push_back(ggpu);
        }
    }

    batched_gemm(ref_batch);     // CPU reference (MKL cblas_dgemm_batch)
    gpu_batched_gemm(gpu_batch); // GPU (cublasDgemmBatched)

    double max_abs = 0.0;
    for (std::size_t t = 0; t < Cref.size(); ++t)
        for (std::size_t i = 0; i < Cref[t].size(); ++i)
            max_abs = std::max(max_abs, std::fabs(Cref[t][i] - Cgpu[t][i]));

    std::printf("GPU vs CPU batched GEMM: %zu tasks, max abs diff = %.3e\n", Cref.size(), max_abs);
    check(max_abs < 1e-10, "GPU batched GEMM matches CPU within 1e-10");

    if (failures == 0)
        std::printf("test_cuda_gemm: OK\n");
    return failures == 0 ? 0 : 1;
}
