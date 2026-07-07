// Device-resident Davidson ground-state solver. Mirrors the host davidson_ground_bs
// (dmrg_qops.cpp) with the Krylov subspace on the GPU: V, W = H·V as n×k column-major device
// matrices; Hss = VᵀW via one Dgemm per iteration (only k² doubles cross PCIe); the k×k eigh on
// the host; the preconditioner as an elementwise kernel. Differences from the host loop, both
// tolerance-safe: cuBLAS reductions (dot/nrm2 orders) and CGS2 orthogonalization instead of MGS2.
#include "qops/cuda_comp.hpp"

#include "common/cuda_runtime.hpp"  // cuda_available()
#include "common/cuda_util.cuh"
#include "common/linalg.hpp"  // eigh (the k×k Rayleigh problem stays on the host)

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <vector>

namespace dmrg {

namespace {
__global__ void precond_kernel(double* t, const double* r, const double* diag, double lam, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double den = diag[i] - lam;
    if (fabs(den) < 1e-6) den = den < 0 ? -1e-6 : 1e-6;
    t[i] = r[i] / den;
}
// RAII device buffer for the Davidson working set (dedicated cudaMalloc — freed before the grow).
struct DevBufD {
    double* p = nullptr;
    explicit DevBufD(std::size_t n) {
        if (cudaMalloc(&p, n * sizeof(double)) != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error("gpu_davidson: cudaMalloc failed (VRAM)");
        }
    }
    ~DevBufD() { if (p) cudaFree(p); }
    DevBufD(const DevBufD&) = delete;
    DevBufD& operator=(const DevBufD&) = delete;
};
// Growable column-major (n rows) device matrix for the Krylov basis V/W. A warm-started solve
// converges in far fewer than maxdim iterations, so committing 2·maxdim·n upfront wastes the
// peak; instead start at a few columns and double on demand (D2D move). A failed grow is NOT
// fatal — the caller restarts the subspace from the current Ritz vector and keeps iterating.
struct DevGrowBufD {
    double* p = nullptr;
    std::size_t rows = 0, cap = 0;  // capacity in columns
    DevGrowBufD(std::size_t n, std::size_t cols0) : rows(n) {
        if (cudaMalloc(&p, rows * cols0 * sizeof(double)) != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error("gpu_davidson: cudaMalloc failed (VRAM)");
        }
        cap = cols0;
    }
    ~DevGrowBufD() { if (p) cudaFree(p); }
    DevGrowBufD(const DevGrowBufD&) = delete;
    DevGrowBufD& operator=(const DevGrowBufD&) = delete;
    // Make room for `cols` columns preserving the first `live`; false on VRAM exhaustion
    // (the old buffer stays valid so the caller can restart instead of dying).
    bool ensure(std::size_t cols, std::size_t live) {
        if (cols <= cap) return true;
        std::size_t want = cap * 2 > cols ? cap * 2 : cols;
        double* np = nullptr;
        while (cudaMalloc(&np, rows * want * sizeof(double)) != cudaSuccess) {
            cudaGetLastError();
            if (want == cols) return false;
            want = want / 2 > cols ? want / 2 : cols;
        }
        if (live && cudaMemcpy(np, p, rows * live * sizeof(double), cudaMemcpyDeviceToDevice) !=
                        cudaSuccess) {
            cudaGetLastError();
            cudaFree(np);
            return false;
        }
        cudaFree(p);
        p = np;
        cap = want;
        return true;
    }
};
}  // namespace

double gpu_davidson_ground(GpuCompBs& hx, int n, const double* h_diag, double* h_psi,
                           int max_it, int maxdim, double rtol) {
    if (!cuda_available() || n <= 0) throw std::runtime_error("gpu_davidson: no device / empty");
    cublasHandle_t h = cublas_handle();
    // Clamp the subspace to the free VRAM: V+W (2·maxdim·n) + diag/x/Hx/r/Hss (~6n) must fit in
    // half of what is currently free (the other half stays for apply_dev's own U/V traffic).
    std::size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    cudaGetLastError();
    const std::size_t nb = static_cast<std::size_t>(n) * sizeof(double);
    const long fit = static_cast<long>(((free_b / 2) > 6 * nb ? (free_b / 2) - 6 * nb : 0) / (2 * nb));
    if (fit < 8) throw std::runtime_error("gpu_davidson: VRAM too tight for the subspace");
    if (maxdim > fit) maxdim = static_cast<int>(fit);

    // Lazy Krylov basis: commit 8 columns, grow on demand (a VRAM-exhausted grow restarts the
    // subspace below instead of falling back to the host).
    const std::size_t cols0 = static_cast<std::size_t>(maxdim < 8 ? maxdim : 8);
    DevGrowBufD dV(static_cast<std::size_t>(n), cols0), dW(static_cast<std::size_t>(n), cols0);
    DevBufD dDiag(n), dX(n), dHx(n), dR(n), dC(maxdim);
    DevBufD dHss(static_cast<std::size_t>(maxdim) * maxdim);
    check_cuda(cudaMemcpy(dDiag.p, h_diag, nb, cudaMemcpyHostToDevice), "H2D diag");
    check_cuda(cudaMemcpy(dV.p, h_psi, nb, cudaMemcpyHostToDevice), "H2D guess");

    const double one = 1.0, zero = 0.0, mone = -1.0;
    auto nrm2 = [&](const double* v) {
        double r = 0.0;
        check_cublas(cublasDnrm2(h, n, v, 1, &r), "dnrm2");
        return r;
    };
    double nr = nrm2(dV.p);
    if (nr < 1e-300) {  // stale/empty guess → the host path's xorshift randomize, then upload
        std::vector<double> tmp(n);
        unsigned long sd = 12345;
        for (double& x : tmp) {
            sd ^= sd << 13; sd ^= sd >> 7; sd ^= sd << 17;
            x = (sd % 20001) / 10000.0 - 1.0;
        }
        check_cuda(cudaMemcpy(dV.p, tmp.data(), nb, cudaMemcpyHostToDevice), "H2D rand");
        nr = nrm2(dV.p);
    }
    if (nr < 1e-300) return 1e18;  // empty in-sector (no blocks) — mirror the host path
    { const double s = 1.0 / nr; check_cublas(cublasDscal(h, n, &s, dV.p, 1), "dscal v0"); }

    double lam = 0.0;
    int k = 0;
    bool have_x = false;
    for (int it = 0; it < max_it; ++it) {
        // W_k = H · V_k (device-resident matvec; the pack layout is shared: total_psi == total_sig).
        hx.apply_dev(dV.p + static_cast<std::size_t>(k) * n, dW.p + static_cast<std::size_t>(k) * n);
        ++k;
        // Hss = Vᵀ·W (k×k, column-major) — one GEMM; only k² doubles cross PCIe. Same matrix the
        // host loop builds from k² block-sparse dots (dot(V_i, W_j)).
        check_cublas(cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, k, k, n, &one, dV.p, n, dW.p, n, &zero,
                                 dHss.p, k), "hss gemm");
        std::vector<double> hss(static_cast<std::size_t>(k) * k);
        check_cuda(cudaMemcpy(hss.data(), dHss.p, hss.size() * sizeof(double), cudaMemcpyDeviceToHost),
                   "D2H hss");
        DenseMatrix A(k, k, 0.0);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j) A(i, j) = hss[static_cast<std::size_t>(j) * k + i];
        std::vector<double> ev;
        DenseMatrix S;
        eigh(A, ev, &S);
        lam = ev[0];
        std::vector<double> s0(k);
        for (int i = 0; i < k; ++i) s0[i] = S(i, 0);
        check_cuda(cudaMemcpy(dC.p, s0.data(), k * sizeof(double), cudaMemcpyHostToDevice), "H2D s0");
        // x = V·s0 ; Hx = W·s0 ; r = Hx − λ·x
        check_cublas(cublasDgemv(h, CUBLAS_OP_N, n, k, &one, dV.p, n, dC.p, 1, &zero, dX.p, 1), "x=Vs");
        check_cublas(cublasDgemv(h, CUBLAS_OP_N, n, k, &one, dW.p, n, dC.p, 1, &zero, dHx.p, 1), "Hx=Ws");
        have_x = true;
        check_cublas(cublasDcopy(h, n, dHx.p, 1, dR.p, 1), "r=Hx");
        { const double nl = -lam; check_cublas(cublasDaxpy(h, n, &nl, dX.p, 1, dR.p, 1), "r-=lx"); }
        const double rn = nrm2(dR.p);
        // Converge on the true residual only (see davidson_ground_bs — |Δλ| early-stop false-plateaus).
        if (rn < rtol) break;
        // Diagonal preconditioner t = r / (diag − λ), in place on dR.
        precond_kernel<<<(n + 255) / 256, 256>>>(dR.p, dR.p, dDiag.p, lam, n);
        check_cuda(cudaGetLastError(), "precond");
        // Restart when the subspace hits maxdim OR the lazy basis cannot grow (VRAM exhausted
        // mid-solve — degrade to a restart, never die): V = {x}, W = {Hx}.
        const std::size_t knext = static_cast<std::size_t>(k) + 1;
        if (k >= maxdim || !dV.ensure(knext, k) || !dW.ensure(knext, k)) {
            check_cublas(cublasDcopy(h, n, dX.p, 1, dV.p, 1), "restart V");
            check_cublas(cublasDcopy(h, n, dHx.p, 1, dW.p, 1), "restart W");
            k = 1;
        }
        // Orthogonalize t against V: classical Gram-Schmidt, twice (CGS2) — two GEMVs per pass.
        for (int pass = 0; pass < 2; ++pass) {
            check_cublas(cublasDgemv(h, CUBLAS_OP_T, n, k, &one, dV.p, n, dR.p, 1, &zero, dC.p, 1),
                         "gs c=V't");
            check_cublas(cublasDgemv(h, CUBLAS_OP_N, n, k, &mone, dV.p, n, dC.p, 1, &one, dR.p, 1),
                         "gs t-=Vc");
        }
        const double tn = nrm2(dR.p);
        if (tn < 1e-12) break;
        { const double s = 1.0 / tn; check_cublas(cublasDscal(h, n, &s, dR.p, 1), "dscal t"); }
        check_cublas(cublasDcopy(h, n, dR.p, 1, dV.p + static_cast<std::size_t>(k) * n, 1), "append v");
    }
    if (!have_x) throw std::runtime_error("gpu_davidson: no iteration completed");
    check_cuda(cudaMemcpy(h_psi, dX.p, nb, cudaMemcpyDeviceToHost), "D2H x");
    return lam;
}

}  // namespace dmrg
