// Device-resident Davidson ground-state solver. Mirrors the host davidson_ground_bs
// (driver.cpp) with the Krylov subspace on the GPU: V, W = H·V as column-major device
// matrices; Hss = VᵀW via one Dgemm per iteration (only k² doubles cross PCIe); the k×k eigh on
// the host; the preconditioner as an elementwise kernel. Differences from the host loop, both
// tolerance-safe: cuBLAS reductions (dot/nrm2 orders) and CGS2 orthogonalization instead of MGS2.
//
// Above one rank the subspace is DISTRIBUTED BY ROWS: each rank stores one contiguous slice of
// every vector, so the subspace VRAM per rank falls with the rank count instead of being
// replicated. Everything the algorithm needs from a whole vector is a sum over the rows —
// norms, the k×k projection, the Gram-Schmidt coefficients — so each becomes one small
// all-reduce. The matvec is the exception: it reads a whole input and produces a whole partial
// output, so a reduce-scatter completes σ straight into this rank's slice and an all-gather
// reassembles the next Krylov vector. Those two carry the same wire volume as the σ all-reduce
// and Krylov broadcast they replace, and the all-gather also guarantees the lockstep the
// broadcast would provide: every rank contributes its own slice and receives the identical
// concatenation.
#include "compop/backend/transfer.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp" // CProfScope — attribute the two per-iteration device collectives

#include "compop/backend/gpu/util.hpp"
#include "compop/backend/gpu_runtime.hpp" // gpu_available()
#include "compop/comm/mpi.hpp"            // slice-reduction completions + rank-synchronized stop/restart decisions
#include "compop/core/linalg.hpp"         // eigh (the k×k Rayleigh problem stays on the host)

#include "compop/backend/gpu/port.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace compop {

namespace {
__global__ void precond_kernel(double* t, const double* r, const double* diag, double lam, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    double den = diag[i] - lam;
    if (fabs(den) < 1e-6)
        den = den < 0 ? -1e-6 : 1e-6;
    t[i] = r[i] / den;
}
// RAII device buffer for the Davidson working set (dedicated cudaMalloc — freed before the grow).
struct DevBufD {
    double* p = nullptr;
    explicit DevBufD(std::size_t n) {
        if (gpu_malloc(&p, n * sizeof(double), MemTag::Davidson) != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error("gpu_davidson: cudaMalloc failed (VRAM)");
        }
    }
    ~DevBufD() {
        if (p)
            gpu_free(p);
    }
    DevBufD(const DevBufD&) = delete;
    DevBufD& operator=(const DevBufD&) = delete;
};
// Growable column-major (n rows) device matrix for the Krylov basis V/W. A warm-started solve
// converges in far fewer than maxdim iterations, so committing 2·maxdim·n upfront wastes the
// peak; instead start at a few columns and double on demand (D2D move). A failed grow is NOT
// fatal — the caller restarts the subspace from the current Ritz vector and keeps iterating.
struct DevGrowBufD {
    double* p = nullptr;
    std::size_t rows = 0, cap = 0;                      // capacity in columns
    std::size_t maxcols = static_cast<std::size_t>(-1); // growth never allocates beyond this
    DevGrowBufD(std::size_t n, std::size_t cols0) : rows(n) {
        if (gpu_malloc(&p, rows * cols0 * sizeof(double), MemTag::Davidson) != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error("gpu_davidson: cudaMalloc failed (VRAM)");
        }
        cap = cols0;
    }
    ~DevGrowBufD() {
        if (p)
            gpu_free(p);
    }
    DevGrowBufD(const DevGrowBufD&) = delete;
    DevGrowBufD& operator=(const DevGrowBufD&) = delete;
    // Make room for `cols` columns preserving the first `live`; false on VRAM exhaustion
    // (the old buffer stays valid so the caller can restart instead of dying).
    bool ensure(std::size_t cols, std::size_t live) {
        if (cols <= cap)
            return true;
        std::size_t want = cap * 2 > cols ? cap * 2 : cols;
        if (want > maxcols)
            want = cols > maxcols ? cols : maxcols;
        double* np = nullptr;
        while (gpu_malloc(&np, rows * want * sizeof(double), MemTag::Davidson) != cudaSuccess) {
            cudaGetLastError();
            if (want == cols)
                return false;
            want = want / 2 > cols ? want / 2 : cols;
        }
        if (live && cudaMemcpy(np, p, rows * live * sizeof(double), cudaMemcpyDeviceToDevice) != cudaSuccess) {
            cudaGetLastError();
            gpu_free(np);
            return false;
        }
        gpu_free(p);
        p = np;
        cap = want;
        return true;
    }
};
} // namespace

namespace {
int g_last_iters = 0;
} // namespace
int gpu_davidson_last_iters() {
    return g_last_iters;
}

double gpu_davidson_ground(GpuCompBs& hx,
                           int n,
                           const double* h_diag,
                           double* h_psi,
                           int max_it,
                           int maxdim,
                           double rtol,
                           bool diag_partial) {
    if (!gpu_available() || n <= 0)
        throw std::runtime_error("gpu_davidson: no device / empty");
    const int nranks = compop_mpi().size;
    cublasHandle_t h = blas_handle();
    // The subspace is distributed by rows across the ranks (see dav_slice_len / dav_working_bytes
    // in gpu_comp.hpp): this rank owns nl entries of every vector, and above one rank two full
    // vectors carry the matvec's input and partial output. Clamp the dimension to what the free
    // VRAM holds — the matvec's U/V and pools are already allocated by the ctor and V/W growth is
    // capped at maxdim, so nothing else claims VRAM during the solve, and the plan reserved the
    // same quantity for the minimum subspace.
    // COLLECTIVE: per-rank free VRAM differs (e.g. ranks sharing a device), so all ranks agree
    // on the MINIMUM fit — restart points stay in lockstep, and a too-tight rank bails out ALL
    // ranks together (GpuDavidsonFallback → synchronized host fallback).
    const std::size_t nl = dav_slice_len(n, nranks);                 // rows this rank owns
    const std::size_t nfull = nl * static_cast<std::size_t>(nranks); // padded packed length
    const int nli = static_cast<int>(nl);
    const std::size_t nb = static_cast<std::size_t>(n) * sizeof(double);
    const std::size_t nlb = nl * sizeof(double);
    const std::size_t lo = nl * static_cast<std::size_t>(compop_mpi().rank); // this slice's start
    const std::size_t own = lo < static_cast<std::size_t>(n) ? std::min(nl, static_cast<std::size_t>(n) - lo)
                                                             : 0; // real (unpadded) entries in this slice
    std::size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    cudaGetLastError();
    const auto fit_of = [n, nranks](std::size_t fb) { return dav_fit_dim(fb, n, nranks); };
    const long fit = fit_of(free_b);
    int fitI = static_cast<int>(fit > INT_MAX ? INT_MAX : fit);
    if (fitI < kDavMinSubspace && compop_mpi().size > 1 && compop_cfg().cd_release != 0 && compop_cd_region_bytes()
        && !gpu_bs_cd_region_referenced() && !compop_cd_stream_served()) {
        // Last-resort VRAM: the solve window's cre/des region is releasable here when the matvec
        // reads nothing from it, and the grow re-hydrates collectively (rank-local releases are
        // safe). Hand it to the subspace before giving up. A streamed region's need set is not:
        // the grow reads it without rebuilding.
        compop_cd_region_release();
        cudaMemGetInfo(&free_b, &tot_b);
        cudaGetLastError();
        const long f2 = fit_of(free_b);
        fitI = static_cast<int>(f2 > INT_MAX ? INT_MAX : f2);
        std::fprintf(stderr,
                     "[dav] rank %d released the cre/des region for the subspace (free now %.2f GB, "
                     "fit %d)\n",
                     compop_mpi().rank,
                     free_b / 1e9,
                     fitI);
    }
    if (fitI < kDavMinSubspace) // name the tight rank BEFORE the collective decides
        std::fprintf(stderr,
                     "[dav] rank %d subspace does not fit: free %.2f GB / total %.2f GB, n=%d "
                     "(one subspace vector = %.2f GB on this rank's %zu of %d rows)\n",
                     compop_mpi().rank,
                     free_b / 1e9,
                     tot_b / 1e9,
                     n,
                     nlb / 1e9,
                     nl,
                     n);
    compop_allreduce_min(fitI);
    if (fitI < kDavMinSubspace)
        throw GpuDavidsonFallback("gpu_davidson: VRAM too tight for the subspace");
    if (maxdim > fitI)
        maxdim = fitI;
    if (compop_cfg().poison_foreign) { // audit: name the NaN input
        bool dnan = false, pnan = false;
        for (int i = 0; i < n && !dnan; ++i)
            dnan = std::isnan(h_diag[i]);
        for (int i = 0; i < n && !pnan; ++i)
            pnan = std::isnan(h_psi[i]);
        if (dnan || pnan)
            std::fprintf(stderr,
                         "[poison] rank %d davidson ENTRY: diag_nan=%d psi_nan=%d\n",
                         compop_mpi().rank,
                         dnan,
                         pnan);
        double pn = 0.0, sn = 0.0;
        std::vector<double> sig(static_cast<std::size_t>(n), 0.0);
        hx.apply(h_psi, sig.data()); // one probe apply
        bool snan = false;
        for (int i = 0; i < n; ++i) {
            if (std::isnan(sig[i]))
                snan = true;
            pn += h_psi[i] * h_psi[i];
            sn += sig[i] * sig[i];
        }
        std::fprintf(stderr,
                     "[cd-dev] rank %d probe: n=%d |psi|=%.3e |sigma|=%.3e sigma_nan=%d\n",
                     compop_mpi().rank,
                     n,
                     std::sqrt(pn),
                     std::sqrt(sn),
                     snan);
    }

    // Lazy Krylov basis: commit 8 columns, grow on demand (a VRAM-exhausted grow restarts the
    // subspace below instead of falling back to the host). Allocation failures are VOTED: if any
    // rank cannot allocate, every rank throws GpuDavidsonFallback — never one rank alone.
    const std::size_t cols0 = static_cast<std::size_t>(maxdim < 8 ? maxdim : 8);
    std::unique_ptr<DevGrowBufD> dVp, dWp;
    std::unique_ptr<DevBufD> dDiagp, dXp, dHxp, dRp, dCp, dHssp, dInp, dOutp;
    int alloc_ok = 1;
    try {
        dVp = std::make_unique<DevGrowBufD>(nl, cols0);
        dWp = std::make_unique<DevGrowBufD>(nl, cols0);
        dDiagp = std::make_unique<DevBufD>(nl);
        dXp = std::make_unique<DevBufD>(nl);
        dHxp = std::make_unique<DevBufD>(nl);
        dRp = std::make_unique<DevBufD>(nl);
        dCp = std::make_unique<DevBufD>(static_cast<std::size_t>(maxdim));
        dHssp = std::make_unique<DevBufD>(static_cast<std::size_t>(maxdim) * maxdim);
        if (nranks > 1) { // the matvec needs a whole input and writes a whole partial output
            dInp = std::make_unique<DevBufD>(nfull);
            dOutp = std::make_unique<DevBufD>(nfull);
        }
    }
    catch (const std::exception&) {
        alloc_ok = 0;
    }
    compop_allreduce_min(alloc_ok);
    if (!alloc_ok)
        throw GpuDavidsonFallback("gpu_davidson: subspace allocation failed (VRAM)");
    DevGrowBufD& dV = *dVp;
    DevGrowBufD& dW = *dWp;
    dV.maxcols = static_cast<std::size_t>(maxdim); // growth stops at the fitted subspace
    dW.maxcols = static_cast<std::size_t>(maxdim);
    DevBufD& dDiag = *dDiagp;
    DevBufD& dX = *dXp;
    DevBufD& dHx = *dHxp;
    DevBufD& dR = *dRp;
    DevBufD& dC = *dCp;
    DevBufD& dHss = *dHssp;
    double* const d_in = nranks > 1 ? dInp->p : nullptr;   // full Krylov vector for the matvec
    double* const d_out = nranks > 1 ? dOutp->p : nullptr; // full partial σ from the matvec
    // Slice upload with a zeroed pad tail: the padding entries stay zero in V, W and diag for the
    // whole solve, so they contribute nothing to any dot product, norm or preconditioned step.
    const auto upload_slice = [&](double* dst, const double* host) {
        check_gpu(cudaMemset(dst, 0, nlb), "zero slice");
        if (own)
            check_gpu(cudaMemcpy(dst, host + lo, own * sizeof(double), cudaMemcpyHostToDevice), "H2D slice");
    };
    upload_slice(dV.p, h_psi);
    if (nranks > 1) { // the matvec writes only the first n entries; the pad tail must read zero
        check_gpu(cudaMemset(d_out, 0, nfull * sizeof(double)), "zero sigma pad");
        check_gpu(cudaMemset(d_in, 0, nfull * sizeof(double)), "zero input pad");
        check_gpu(cudaMemcpy(d_in, h_psi, nb, cudaMemcpyHostToDevice), "H2D guess (full)");
    }
    if (diag_partial && nranks > 1) {
        // Term-shared diagonal: upload the whole partial and let the completion land exactly in
        // the slice this rank preconditions with. The full-length staging buffer is already there.
        CProfScope _dg("mv/diag-reduce");
        check_gpu(cudaMemcpy(d_out, h_diag, nb, cudaMemcpyHostToDevice), "H2D diag (partial)");
        gpu_reduce_scatter_region(d_out, dDiag.p, nl);
        check_gpu(cudaMemset(d_out, 0, nfull * sizeof(double)), "re-zero sigma pad");
    }
    else {
        upload_slice(dDiag.p, h_diag);
    }
    // Per-iteration vector collectives go through the unified device-region helpers
    // (gpu_reduce_scatter_region completes σ into this rank's slice, gpu_allgather_region
    // reassembles the next Krylov vector): NCCL over NVLink when bootstrapped, else CUDA-aware MPI
    // device-direct, else host-staged — same routing as comp-S/P/Q.
    const double one = 1.0, zero = 0.0, mone = -1.0;
    // Norms and subspace projections are sums over the WHOLE vector, so every slice reduction
    // needs one small all-reduce. Rank 0's value then decides for everyone (identical in exact
    // lockstep; the broadcast guards against last-digit cross-rank drift desynchronizing the loop).
    auto nrm2 = [&](const double* v) {
        double r = 0.0;
        check_blas(cublasDnrm2(h, nli, v, 1, &r), "dnrm2");
        if (nranks > 1) {
            double sq = r * r;
            compop_allreduce_sum(&sq, 1);
            compop_bcast_double(sq);
            r = std::sqrt(sq);
        }
        return r;
    };
    double nr = nrm2(dV.p);
    if (nr < 1e-300) {
        // Cold start — mirror of the host path's seeding (see davidson_ground_bs): the
        // lowest-diagonal basis state (the target's dominant determinant, O(1) ground-state
        // overlap) plus a small xorshift admixture. A plain fixed-pattern random start can
        // converge onto an excited root (residual < rtol) and poison the whole run.
        std::vector<double> tmp(static_cast<std::size_t>(n));
        unsigned long sd = 12345;
        for (double& x : tmp) { // the same stream on every rank, so the slices agree
            sd ^= sd << 13;
            sd ^= sd >> 7;
            sd ^= sd << 17;
            x = ((sd % 20001) / 10000.0 - 1.0) * 1e-3;
        }
        // Seed index = the lowest-diagonal basis state. The caller may hand over only this
        // rank's TERM SHARE of the diagonal, whose minimum is rank-dependent — and a seed that
        // differs between ranks makes their slices belong to DIFFERENT vectors, which the
        // completions then mix into nonsense. Agree on it: the completed slice is on the device,
        // so take the global minimum value and, among the ranks attaining it, the smallest index.
        int mi = 0;
        if (nranks > 1) {
            std::vector<double> dloc(nl);
            gpu_region_download(dloc.data(), dDiag.p, nl);
            double best = std::numeric_limits<double>::infinity();
            long bi = -1;
            for (std::size_t i = 0; i < own; ++i)
                if (dloc[i] < best) {
                    best = dloc[i];
                    bi = static_cast<long>(lo + i);
                }
            double gbest = best;
            compop_allreduce_min(gbest);
            int idx = (bi >= 0 && best == gbest) ? static_cast<int>(bi) : INT_MAX;
            compop_allreduce_min(idx);
            if (idx != INT_MAX)
                mi = idx;
        }
        else {
            for (int i = 1; i < n; ++i)
                if (h_diag[i] < h_diag[mi])
                    mi = i;
        }
        tmp[static_cast<std::size_t>(mi)] += 1.0;
        upload_slice(dV.p, tmp.data());
        if (nranks > 1)
            check_gpu(cudaMemcpy(d_in, tmp.data(), nb, cudaMemcpyHostToDevice), "H2D rand (full)");
        nr = nrm2(dV.p);
    }
    if (nr < 1e-300)
        return 1e18; // empty in-sector (no blocks) — mirror the host path
    {
        const double s = 1.0 / nr;
        check_blas(cublasDscal(h, nli, &s, dV.p, 1), "dscal v0");
        if (nranks > 1)
            check_blas(cublasDscal(h, static_cast<int>(nfull), &s, d_in, 1), "dscal in0");
    }

    double lam = 0.0;
    int k = 0;
    bool have_x = false;
    g_last_iters = 0;
    for (int it = 0; it < max_it; ++it) {
        g_last_iters = it + 1;
        // W_k = H · V_k (device-resident matvec; the pack layout is shared: total_psi == total_sig).
        // Distributed: the matvec reads the assembled input and writes a full PARTIAL σ (the
        // µ-terms are rank-distributed), and the reduce-scatter completes it directly into this
        // rank's slice of W — the only part of σ this rank ever needs.
        if (nranks > 1) {
            hx.apply_dev(d_in, d_out);
            CProfScope _sr("mv/sigma-reduce");
            gpu_reduce_scatter_region(d_out, dW.p + static_cast<std::size_t>(k) * nl, nl);
        }
        else {
            hx.apply_dev(dV.p + static_cast<std::size_t>(k) * nl, dW.p + static_cast<std::size_t>(k) * nl);
        }
        ++k;
        // Hss = Vᵀ·W (k×k, column-major) — one GEMM over the local rows; only k² doubles cross
        // PCIe, and one k² all-reduce completes the projection. Same matrix the host loop builds
        // from k² block-sparse dots (dot(V_i, W_j)).
        check_blas(cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, k, k, nli, &one, dV.p, nli, dW.p, nli, &zero, dHss.p, k),
                   "hss gemm");
        std::vector<double> hss(static_cast<std::size_t>(k) * k);
        check_gpu(cudaMemcpy(hss.data(), dHss.p, hss.size() * sizeof(double), cudaMemcpyDeviceToHost), "D2H hss");
        if (nranks > 1) { // every rank must run the Rayleigh problem on the SAME matrix
            compop_allreduce_sum(hss.data(), hss.size());
            compop_bcast_bytes(hss.data(), hss.size() * sizeof(double));
        }
        // A non-finite projection means a non-finite σ: no restart can recover from it, and a
        // NaN energy handed back would read as "device unavailable" to the caller. Stop and say so
        // (every rank holds the same completed matrix, so every rank stops together).
        for (const double x : hss)
            if (!std::isfinite(x))
                throw std::runtime_error("gpu_davidson: non-finite projected Hamiltonian at iteration "
                                         + std::to_string(it + 1)
                                         + " (a non-finite σ from the matvec; COMPOP_NAN_CHECK=1 locates it)");
        DenseMatrix A(k, k, 0.0);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j)
                A(i, j) = hss[static_cast<std::size_t>(j) * k + i];
        std::vector<double> ev;
        DenseMatrix S;
        eigh(A, ev, &S);
        lam = ev[0];
        std::vector<double> s0(k);
        for (int i = 0; i < k; ++i)
            s0[i] = S(i, 0);
        check_gpu(cudaMemcpy(dC.p, s0.data(), k * sizeof(double), cudaMemcpyHostToDevice), "H2D s0");
        // x = V·s0 ; Hx = W·s0 ; r = Hx − λ·x
        check_blas(cublasDgemv(h, CUBLAS_OP_N, nli, k, &one, dV.p, nli, dC.p, 1, &zero, dX.p, 1), "x=Vs");
        check_blas(cublasDgemv(h, CUBLAS_OP_N, nli, k, &one, dW.p, nli, dC.p, 1, &zero, dHx.p, 1), "Hx=Ws");
        have_x = true;
        check_blas(cublasDcopy(h, nli, dHx.p, 1, dR.p, 1), "r=Hx");
        {
            const double ml = -lam;
            check_blas(cublasDaxpy(h, nli, &ml, dX.p, 1, dR.p, 1), "r-=lx");
        }
        double rn = nrm2(dR.p); // slice norms are completed inside nrm2
        // Converge on the true residual only (see davidson_ground_bs — |Δλ| early-stop
        // false-plateaus). Rank 0's value decides for everyone (identical in exact lockstep;
        // the broadcast guards against last-digit cross-rank drift desynchronizing the loop).
        compop_bcast_double(rn);
        if (rn < rtol)
            break;
        // Diagonal preconditioner t = r / (diag − λ), in place on dR. The pad tail has r = 0, so
        // it stays zero whatever its diagonal reads.
        precond_kernel<<<(nli + 255) / 256, 256>>>(dR.p, dR.p, dDiag.p, lam, nli);
        check_gpu(cudaGetLastError(), "precond");
        // Restart when the subspace hits maxdim OR the lazy basis cannot grow (VRAM exhausted
        // mid-solve — degrade to a restart, never die): V = {x}, W = {Hx}. VOTED across ranks:
        // one rank's exhausted grow restarts everyone, keeping k identical on all ranks.
        const std::size_t knext = static_cast<std::size_t>(k) + 1;
        int restart = (k >= maxdim || !dV.ensure(knext, k) || !dW.ensure(knext, k)) ? 1 : 0;
        compop_allreduce_max(restart);
        if (restart) {
            check_blas(cublasDcopy(h, nli, dX.p, 1, dV.p, 1), "restart V");
            check_blas(cublasDcopy(h, nli, dHx.p, 1, dW.p, 1), "restart W");
            k = 1;
        }
        // Orthogonalize t against V: classical Gram-Schmidt, twice (CGS2) — two GEMVs per pass,
        // with the k projection coefficients completed across the slices.
        for (int pass = 0; pass < 2; ++pass) {
            check_blas(cublasDgemv(h, CUBLAS_OP_T, nli, k, &one, dV.p, nli, dR.p, 1, &zero, dC.p, 1), "gs c=V't");
            if (nranks > 1) {
                std::vector<double> c(static_cast<std::size_t>(k));
                check_gpu(cudaMemcpy(c.data(), dC.p, c.size() * sizeof(double), cudaMemcpyDeviceToHost), "D2H gs c");
                compop_allreduce_sum(c.data(), c.size());
                compop_bcast_bytes(c.data(), c.size() * sizeof(double));
                check_gpu(cudaMemcpy(dC.p, c.data(), c.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D gs c");
            }
            check_blas(cublasDgemv(h, CUBLAS_OP_N, nli, k, &mone, dV.p, nli, dC.p, 1, &one, dR.p, 1), "gs t-=Vc");
        }
        double tn = nrm2(dR.p);
        compop_bcast_double(tn); // rank-synchronized breakdown decision (see rn above)
        if (tn < 1e-12)
            break;
        {
            const double s = 1.0 / tn;
            check_blas(cublasDscal(h, nli, &s, dR.p, 1), "dscal t");
        }
        // Multi-rank: assemble the new Krylov vector for the next matvec. The all-gather IS the
        // lockstep — every rank contributes its own slice and receives the identical
        // concatenation, so the subspaces cannot drift apart (a drift would make the completed σ
        // mix matvecs of DIFFERENT vectors, a feedback that runs away until the Rayleigh problem
        // is garbage).
        if (nranks > 1) {
            CProfScope _kb("mv/krylov-gather");
            gpu_allgather_region(dR.p, d_in, nl);
        }
        check_blas(cublasDcopy(h, nli, dR.p, 1, dV.p + static_cast<std::size_t>(k) * nl, 1), "append v");
    }
    if (!have_x)
        throw std::runtime_error("gpu_davidson: no iteration completed");
    if (nranks > 1) { // the answer is a slice; the caller's guess buffer is the whole vector
        gpu_allgather_region(dX.p, d_out, nl);
        check_gpu(cudaMemcpy(h_psi, d_out, nb, cudaMemcpyDeviceToHost), "D2H x");
    }
    else {
        check_gpu(cudaMemcpy(h_psi, dX.p, nb, cudaMemcpyDeviceToHost), "D2H x");
    }
    return lam;
}

} // namespace compop
