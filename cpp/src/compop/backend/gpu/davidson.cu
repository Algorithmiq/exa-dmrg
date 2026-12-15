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

// The device vector space of the Davidson solver (solver/vector_space.hpp): the Krylov subspace on
// the GPU, V, W = H·V as column-major device matrices; Hss = VᵀW via one Dgemm per iteration (only
// k² doubles cross PCIe; the k×k eigh stays on the host); the preconditioner as an elementwise
// kernel.
//
// Above one rank the subspace is distributed by rows: each rank stores one contiguous slice of
// every vector, so the subspace VRAM per rank falls with the rank count instead of being
// replicated. Everything the algorithm needs from a whole vector is a sum over the rows —
// norms, the k×k projection, the Gram-Schmidt coefficients — so each becomes one small
// all-reduce. The matvec is the exception: it reads a whole input and produces a whole partial
// output, so a reduce-scatter completes σ straight into this rank's slice and an all-gather
// reassembles the next Krylov vector. Every rank contributes its own slice and receives the
// identical concatenation, which keeps the subspaces in lockstep.
#include "compop/backend/transfer.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/matvec/windows.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/solver/linear_operator.hpp"
#include "compop/solver/vec_parts.hpp"
#include "compop/solver/vector_space.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/bsprof.hpp" // the apply's wall time
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp" // CProfScope — attribute the two per-iteration device collectives

#include "compop/backend/gpu/util.hpp"
#include "compop/backend/gpu_runtime.hpp" // gpu_available()
#include "compop/store/renorm_block.hpp"  // the cre/des region release

#include "compop/backend/gpu/port.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <functional>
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
// peak; instead start at a few columns and double on demand (D2D move). A failed grow is not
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

// The device space: V, W and the work vectors as device slices, the algebra by cuBLAS.
//
// Over the windows of a windowed matvec (parts mode) every vector is held as this rank's parts of
// the windows and the operator gathers and completes the windows itself, so the space holds no
// whole-length vector. Its interface keeps the row slices of the packed order (rows()): the
// guesses, the solutions and the diagonal move between the slices and the parts by one host
// all-to-all.
class DeviceSpace final : public VectorSpace {
public:
    DeviceSpace(long n, const Distribution& dist, const VecWindows* w = nullptr)
        : dist_(dist),
          comm_(dist.axis_comm(Distribution::Axis::All)),
          n_(n),
          nranks_(dist.size()),
          parts_(w && !w->empty()),
          win_(parts_ ? *w : VecWindows{}),
          nflat_(dist.vector_slice_len(n)),
          nl_(parts_ ? static_cast<std::size_t>(win_.rows) : nflat_),
          nfull_(nl_ * static_cast<std::size_t>(nranks_)),
          nli_(static_cast<int>(std::min<std::size_t>(nl_, INT_MAX))),
          lo_(nl_ * static_cast<std::size_t>(dist.rank())),
          own_(lo_ < static_cast<std::size_t>(n) ? std::min(nl_, static_cast<std::size_t>(n) - lo_) : 0) {
        if (!gpu_available() || n <= 0)
            throw std::runtime_error("gpu_davidson: no device / empty");
        // cuBLAS takes the slice length as an int (the same on every rank, so every rank throws)
        if (nl_ > static_cast<std::size_t>(INT_MAX))
            throw std::runtime_error("gpu_davidson: a slice of " + std::to_string(nl_)
                                     + " rows passes the 32-bit BLAS lengths; run on more ranks");
        h_ = blas_handle();
    }

    std::size_t rows() const override { return nflat_; }
    void set_roots(int k, int kcap) override {
        k_ = static_cast<std::size_t>(std::max(k, 1));
        kcap_ = static_cast<std::size_t>(std::max(kcap, 1));
    }

    // Clamp the dimension to what the free VRAM holds — the matvec's U/V and pools are already
    // allocated by the executor and V/W growth is capped at maxdim, so nothing else claims VRAM
    // during the solve, and the plan reserved the same quantity for the minimum subspace.
    // Collective: per-rank free VRAM differs (e.g. ranks sharing a device), so all ranks agree on
    // the minimum fit — restart points stay in lockstep, and a too-tight rank bails out all ranks
    // together (GpuDavidsonFallback → synchronized host fallback).
    int fit(int maxdim) override {
        std::size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        cudaGetLastError();
        const long n = n_;
        const int nranks = nranks_, k = static_cast<int>(k_), kcap = static_cast<int>(kcap_);
        const std::size_t parts = parts_ ? nl_ : 0;
        const auto fit_of = [n, nranks, k, kcap, parts](std::size_t fb) {
            return dav_fit_dim(fb, n, nranks, k, kcap, parts);
        };
        const long fit = fit_of(free_b);
        int fitI = static_cast<int>(fit > INT_MAX ? INT_MAX : fit);
        const int min_dim = dav_min_subspace(k);
        if (fitI < min_dim && dist_.distributed() && compop_cfg().cd_release != 0 && compop_cd_region_bytes()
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
                         dist_.rank(),
                         free_b / 1e9,
                         fitI);
        }
        if (fitI < min_dim) // name the tight rank before the collective decides
            std::fprintf(stderr,
                         "[dav] rank %d subspace does not fit: free %.2f GB / total %.2f GB, n=%ld "
                         "(one subspace vector = %.2f GB on this rank's %zu of %ld rows)\n",
                         dist_.rank(),
                         free_b / 1e9,
                         tot_b / 1e9,
                         n_,
                         nl_ * sizeof(double) / 1e9,
                         nl_,
                         n_);
        dist_.agree_min(fitI);
        if (fitI < min_dim)
            throw GpuDavidsonFallback("gpu_davidson: VRAM too tight for the subspace");
        return maxdim > fitI ? fitI : maxdim;
    }

    // The agreed fit: every rank takes the same figure, so a too-small subspace bails out all ranks
    // together without a vote. The region release is rank-local; the ranks agreed the grow
    // re-hydrates it.
    int fit_agreed(int maxdim, int agreed, bool release_cd) override {
        if (release_cd && compop_cd_region_bytes() && !gpu_bs_cd_region_referenced() && !compop_cd_stream_served()) {
            compop_cd_region_release();
            std::fprintf(stderr, "[dav] rank %d released the cre/des region for the subspace\n", dist_.rank());
        }
        if (agreed < dav_min_subspace(static_cast<int>(k_))) {
            if (dist_.rank() == 0)
                std::fprintf(stderr,
                             "[dav] the subspace does not fit: %d vectors of n=%ld on the tightest rank\n",
                             agreed,
                             n_);
            throw GpuDavidsonFallback("gpu_davidson: VRAM too tight for the subspace");
        }
        return maxdim > agreed ? agreed : maxdim;
    }

    void audit(LinearOperator& op, const double* h_diag, const double* h_psi) override {
        if (!compop_cfg().poison_foreign) // audit: name the NaN input
            return;
        const long n = n_;
        bool dnan = false, pnan = false;
        for (long i = 0; i < n && !dnan; ++i)
            dnan = std::isnan(h_diag[i]);
        for (long i = 0; i < n && !pnan; ++i)
            pnan = std::isnan(h_psi[i]);
        if (dnan || pnan)
            std::fprintf(stderr, "[poison] rank %d davidson ENTRY: diag_nan=%d psi_nan=%d\n", dist_.rank(), dnan, pnan);
        double pn = 0.0, sn = 0.0;
        std::vector<double> sig(static_cast<std::size_t>(n), 0.0);
        op.apply_host(h_psi, sig.data()); // one probe apply
        bool snan = false;
        for (long i = 0; i < n; ++i) {
            if (std::isnan(sig[i]))
                snan = true;
            pn += h_psi[i] * h_psi[i];
            sn += sig[i] * sig[i];
        }
        std::fprintf(stderr,
                     "[cd-dev] rank %d probe: n=%ld |psi|=%.3e |sigma|=%.3e sigma_nan=%d\n",
                     dist_.rank(),
                     n,
                     std::sqrt(pn),
                     std::sqrt(sn),
                     snan);
    }

    // Lazy Krylov basis: commit 8 columns, grow on demand (a VRAM-exhausted grow restarts the
    // subspace instead of falling back to the host). Allocation failures are voted: if any rank
    // cannot allocate, every rank throws GpuDavidsonFallback — never one rank alone.
    void allocate(int maxdim) override {
        const std::size_t cols0 = static_cast<std::size_t>(dav_first_cols(maxdim, static_cast<int>(k_)));
        int alloc_ok = 1;
        try {
            V_ = std::make_unique<DevGrowBufD>(nl_, cols0);
            W_ = std::make_unique<DevGrowBufD>(nl_, cols0);
            diag_ = std::make_unique<DevBufD>(nl_);
            x_ = std::make_unique<DevBufD>(nl_ * k_);
            hx_ = std::make_unique<DevBufD>(nl_ * k_);
            r_ = std::make_unique<DevBufD>(nl_ * k_);
            c_ = std::make_unique<DevBufD>(static_cast<std::size_t>(maxdim) * k_);
            hss_ = std::make_unique<DevBufD>(static_cast<std::size_t>(maxdim) * maxdim);
            if (nranks_ > 1 && !parts_) { // the matvec needs a whole input and writes a whole partial output
                in_ = std::make_unique<DevBufD>(nfull_ * kcap_);
                out_ = std::make_unique<DevBufD>(nfull_ * kcap_);
            }
        }
        catch (const std::exception&) {
            alloc_ok = 0;
        }
        dist_.agree_min(alloc_ok);
        if (!alloc_ok)
            throw GpuDavidsonFallback("gpu_davidson: subspace allocation failed (VRAM)");
        V_->maxcols = static_cast<std::size_t>(maxdim); // growth stops at the fitted subspace
        W_->maxcols = static_cast<std::size_t>(maxdim);
        if (nranks_ > 1 && !parts_) { // the matvec writes only the first n entries; the pad tail must read zero
            check_gpu(cudaMemset(out_->p, 0, nfull_ * kcap_ * sizeof(double)), "zero sigma pad");
            check_gpu(cudaMemset(in_->p, 0, nfull_ * kcap_ * sizeof(double)), "zero input pad");
        }
    }

    void load_guess(const double* full) override {
        if (parts_) {
            upload_parts(V_->p, full);
            return;
        }
        upload_slice(V_->p, full);
        if (nranks_ > 1)
            check_gpu(cudaMemcpy(in_->p, full, nb(), cudaMemcpyHostToDevice), "H2D guess (full)");
    }

    void load_diag(const double* full, bool partial) override {
        if (parts_) {
            diag_windows([full](const VecWindows::Win& x, std::vector<double>&) { return full + x.lo; }, partial);
        }
        else if (partial && nranks_ > 1) {
            // Term-shared diagonal: upload the whole partial and let the completion land exactly in
            // the slice this rank preconditions with. The full-length staging buffer is already there.
            CProfScope _dg("mv/diag-reduce");
            check_gpu(cudaMemcpy(out_->p, full, nb(), cudaMemcpyHostToDevice), "H2D diag (partial)");
            dist_.reduce_scatter_device(out_->p, diag_->p, nl_);
            check_gpu(cudaMemset(out_->p, 0, nfull_ * sizeof(double)), "re-zero sigma pad");
        }
        else {
            upload_slice(diag_->p, full);
        }
    }

    // In parts mode the diagonal window by window, no whole vector on the host.
    void load_diag_by(const std::function<void(long, long, double*)>& range, long n, bool partial) override {
        if (!parts_) {
            VectorSpace::load_diag_by(range, n, partial);
            return;
        }
        diag_windows(
            [&range](const VecWindows::Win& x, std::vector<double>& buf) {
                buf.resize(static_cast<std::size_t>(x.hi - x.lo));
                range(x.lo, x.hi, buf.data());
                return buf.data();
            },
            partial);
    }

    // In parts mode a term-sliced diagonal that the operator delivers itself.
    void load_diag_with(LinearOperator& op,
                        const std::function<void(long, long, double*)>& range,
                        long n,
                        bool partial) override {
        if (parts_ && partial && nranks_ > 1) {
            CProfScope _dg("mv/diag-deliver");
            if (op.deliver_parts(range, diag_->p, comm_))
                return;
        }
        load_diag_by(range, n, partial);
    }

    void read_diag(double* rows) const override {
        if (!parts_) {
            gpu_region_download(rows, diag_->p, nl_);
            return;
        }
        std::vector<double> p(nl_);
        gpu_region_download(p.data(), diag_->p, nl_);
        parts_to_rows(win_, n_, p.data(), rows, nflat_, 1, comm_);
    }

    double nrm2(Vec v) const override {
        double r = 0.0;
        check_blas(cublasDnrm2(h_, nli_, vec(v), 1, &r), "dnrm2");
        return r;
    }

    void scale_guess(double s) override {
        check_blas(cublasDscal(h_, nli_, &s, V_->p, 1), "dscal v0");
        if (nranks_ > 1 && !parts_)
            for (std::size_t o = 0; o < nfull_; o += static_cast<std::size_t>(INT_MAX)) // 32-bit BLAS lengths
                check_blas(
                    cublasDscal(h_, static_cast<int>(std::min<std::size_t>(INT_MAX, nfull_ - o)), &s, in_->p + o, 1),
                    "dscal in0");
    }

    void scale(Vec v, double s) override { check_blas(cublasDscal(h_, nli_, &s, vec(v), 1), "dscal t"); }

    // Distributed: the matvec reads the assembled input and writes a full partial σ (the µ-terms
    // are rank-distributed), and the reduce-scatter completes it directly into this rank's slice of
    // W — the only part of σ this rank ever needs.
    void apply(LinearOperator& op, int k) override {
        double* w = W_->p + static_cast<std::size_t>(k) * nl_;
        const double t0 = bsprof_on() ? bsprof_now() : 0.0;
        if (parts_) { // the operator gathers and completes the windows; its waits are booked apart
            const double wait = op.apply_parts_device(V_->p + static_cast<std::size_t>(k) * nl_, w, 1, nl_, comm_);
            if (bsprof_on())
                bsprof_add(BsPhase::Apply, bsprof_now() - t0 - wait);
        }
        else if (nranks_ > 1) {
            op.apply_device(in_->p, out_->p);
            if (bsprof_on())
                bsprof_add(BsPhase::Apply, bsprof_now() - t0);
            CProfScope _sr("mv/sigma-reduce");
            dist_.reduce_scatter_device(out_->p, w, nl_);
        }
        else {
            op.apply_device(V_->p + static_cast<std::size_t>(k) * nl_, w);
            if (bsprof_on())
                bsprof_add(BsPhase::Apply, bsprof_now() - t0);
        }
    }

    void gram(int k, double* hss) const override {
        const double one = 1.0, zero = 0.0;
        check_blas(
            cublasDgemm(h_, CUBLAS_OP_T, CUBLAS_OP_N, k, k, nli_, &one, V_->p, nli_, W_->p, nli_, &zero, hss_->p, k),
            "hss gemm");
        check_gpu(cudaMemcpy(hss, hss_->p, static_cast<std::size_t>(k) * k * sizeof(double), cudaMemcpyDeviceToHost),
                  "D2H hss");
    }

    void ritz(int k, const double* s, double lam) override {
        const double one = 1.0, zero = 0.0;
        check_gpu(cudaMemcpy(c_->p, s, k * sizeof(double), cudaMemcpyHostToDevice), "H2D s0");
        // x = V·s0 ; Hx = W·s0 ; r = Hx − λ·x
        check_blas(cublasDgemv(h_, CUBLAS_OP_N, nli_, k, &one, V_->p, nli_, c_->p, 1, &zero, x_->p, 1), "x=Vs");
        check_blas(cublasDgemv(h_, CUBLAS_OP_N, nli_, k, &one, W_->p, nli_, c_->p, 1, &zero, hx_->p, 1), "Hx=Ws");
        check_blas(cublasDcopy(h_, nli_, hx_->p, 1, r_->p, 1), "r=Hx");
        const double ml = -lam;
        check_blas(cublasDaxpy(h_, nli_, &ml, x_->p, 1, r_->p, 1), "r-=lx");
    }

    // The pad tail has r = 0, so it stays zero whatever its diagonal reads.
    void precondition(double lam) override {
        precond_kernel<<<(nli_ + 255) / 256, 256>>>(r_->p, r_->p, diag_->p, lam, nli_);
        check_gpu(cudaGetLastError(), "precond");
    }

    bool grow(int cols, int live) override {
        const std::size_t c = static_cast<std::size_t>(cols), l = static_cast<std::size_t>(live);
        return V_->ensure(c, l) && W_->ensure(c, l);
    }

    void restart() override {
        check_blas(cublasDcopy(h_, nli_, x_->p, 1, V_->p, 1), "restart V");
        check_blas(cublasDcopy(h_, nli_, hx_->p, 1, W_->p, 1), "restart W");
    }

    void project(int k) override {
        const double one = 1.0, zero = 0.0;
        check_blas(cublasDgemv(h_, CUBLAS_OP_T, nli_, k, &one, V_->p, nli_, r_->p, 1, &zero, c_->p, 1), "gs c=V't");
    }

    void read_coeffs(int k, double* c) const override {
        check_gpu(cudaMemcpy(c, c_->p, k * sizeof(double), cudaMemcpyDeviceToHost), "D2H gs c");
    }

    void write_coeffs(int k, const double* c) override {
        check_gpu(cudaMemcpy(c_->p, c, k * sizeof(double), cudaMemcpyHostToDevice), "H2D gs c");
    }

    void subtract(int k) override {
        const double one = 1.0, mone = -1.0;
        check_blas(cublasDgemv(h_, CUBLAS_OP_N, nli_, k, &mone, V_->p, nli_, c_->p, 1, &one, r_->p, 1), "gs t-=Vc");
    }

    void append(int k) override {
        if (nranks_ > 1 && !parts_) {
            CProfScope _kb("mv/krylov-gather");
            dist_.allgather_device(r_->p, in_->p, nl_);
        }
        check_blas(cublasDcopy(h_, nli_, r_->p, 1, V_->p + static_cast<std::size_t>(k) * nl_, 1), "append v");
    }

    void store_x(double* full) override {
        if (parts_) {
            gather_parts(x_->p, full);
            return;
        }
        if (nranks_ > 1) { // the answer is a slice; the caller's guess buffer is the whole vector
            dist_.allgather_device(x_->p, out_->p, nl_);
            check_gpu(cudaMemcpy(full, out_->p, nb(), cudaMemcpyDeviceToHost), "D2H x");
        }
        else {
            check_gpu(cudaMemcpy(full, x_->p, nb(), cudaMemcpyDeviceToHost), "D2H x");
        }
    }

    void load_guess_rows(const double* rows) override {
        if (parts_) {
            std::vector<double> p(nl_);
            rows_to_parts(win_, n_, rows, nflat_, p.data(), 1, comm_);
            check_gpu(cudaMemcpy(V_->p, p.data(), nl_ * sizeof(double), cudaMemcpyHostToDevice), "H2D guess parts");
            return;
        }
        check_gpu(cudaMemcpy(V_->p, rows, nl_ * sizeof(double), cudaMemcpyHostToDevice), "H2D guess rows");
        if (nranks_ > 1) {
            CProfScope _g("psi/guess-gather");
            dist_.allgather_device(V_->p, in_->p, nl_);
        }
    }

    void store_x_rows(double* rows) const override {
        if (parts_) {
            std::vector<double> p(nl_);
            check_gpu(cudaMemcpy(p.data(), x_->p, nl_ * sizeof(double), cudaMemcpyDeviceToHost), "D2H x parts");
            parts_to_rows(win_, n_, p.data(), rows, nflat_, 1, comm_);
            return;
        }
        check_gpu(cudaMemcpy(rows, x_->p, nl_ * sizeof(double), cudaMemcpyDeviceToHost), "D2H x rows");
    }

    void load_block_rows(const double* rows, int i0, int a) override {
        if (parts_) {
            std::vector<double> p(col(a));
            rows_to_parts(win_, n_, rows, nflat_, p.data(), a, comm_);
            check_gpu(cudaMemcpy(r_->p + col(i0), p.data(), col(a) * sizeof(double), cudaMemcpyHostToDevice),
                      "H2D R parts");
            return;
        }
        check_gpu(cudaMemcpy(r_->p + col(i0), rows, col(a) * sizeof(double), cudaMemcpyHostToDevice), "H2D R rows");
    }

    void store_block_rows(double* rows, int k) const override {
        if (parts_) {
            std::vector<double> p(col(k));
            check_gpu(cudaMemcpy(p.data(), x_->p, col(k) * sizeof(double), cudaMemcpyDeviceToHost), "D2H X parts");
            parts_to_rows(win_, n_, p.data(), rows, nflat_, k, comm_);
            return;
        }
        check_gpu(cudaMemcpy(rows, x_->p, col(k) * sizeof(double), cudaMemcpyDeviceToHost), "D2H X rows");
    }

    void load_block(const double* full, int i0, int a) override {
        if (parts_) {
            for (int q = 0; q < a; ++q)
                upload_parts(r_->p + col(i0 + q), full + static_cast<std::size_t>(q) * static_cast<std::size_t>(n_));
            return;
        }
        for (int q = 0; q < a; ++q)
            upload_slice(r_->p + col(i0 + q), full + static_cast<std::size_t>(q) * static_cast<std::size_t>(n_));
    }

    double nrm2_col(Vec v, int i) const override {
        double r = 0.0;
        check_blas(cublasDnrm2(h_, nli_, (v == Vec::V0 ? V_->p : vec(v)) + col(i), 1, &r), "dnrm2 col");
        return r;
    }

    // Above one rank the slices of the c columns of one apply gather slice-major (ranks, c, rows)
    // into the input, and the partial output, zeroed first, reduce-scatters back into W.
    void apply_block(LinearOperator& op, int m, int a) override {
        for (int lo = 0; lo < a; lo += static_cast<int>(kcap_)) {
            const int c = std::min(a - lo, static_cast<int>(kcap_));
            const double* v = V_->p + col(m + lo);
            double* w = W_->p + col(m + lo);
            const std::size_t cn = static_cast<std::size_t>(c) * nl_;
            if (parts_) {
                const double t0 = bsprof_on() ? bsprof_now() : 0.0;
                const double wait = op.apply_parts_device(v, w, c, nl_, comm_);
                if (bsprof_on())
                    bsprof_add(BsPhase::Apply, bsprof_now() - t0 - wait);
            }
            else if (nranks_ > 1) {
                {
                    CProfScope _kb("mv/krylov-gather");
                    dist_.allgather_device(v, in_->p, cn);
                }
                check_gpu(cudaMemset(out_->p, 0, cn * static_cast<std::size_t>(nranks_) * sizeof(double)),
                          "zero sigma");
                const double t0 = bsprof_on() ? bsprof_now() : 0.0;
                op.apply_block_device(in_->p, out_->p, BlockLayout{c, nl_});
                if (bsprof_on())
                    bsprof_add(BsPhase::Apply, bsprof_now() - t0);
                CProfScope _sr("mv/sigma-reduce");
                dist_.reduce_scatter_device(out_->p, w, cn);
            }
            else {
                const double t0 = bsprof_on() ? bsprof_now() : 0.0;
                op.apply_block_device(v, w, BlockLayout{c, nl_});
                if (bsprof_on())
                    bsprof_add(BsPhase::Apply, bsprof_now() - t0);
            }
        }
    }

    void ritz_block(int m, const double* S, const double* theta) override {
        const double one = 1.0, zero = 0.0;
        const int k = static_cast<int>(k_);
        check_gpu(cudaMemcpy(c_->p, S, static_cast<std::size_t>(m) * k_ * sizeof(double), cudaMemcpyHostToDevice),
                  "H2D S");
        check_blas(
            cublasDgemm(h_, CUBLAS_OP_N, CUBLAS_OP_N, nli_, k, m, &one, V_->p, nli_, c_->p, m, &zero, x_->p, nli_),
            "X=VS");
        check_blas(
            cublasDgemm(h_, CUBLAS_OP_N, CUBLAS_OP_N, nli_, k, m, &one, W_->p, nli_, c_->p, m, &zero, hx_->p, nli_),
            "AX=WS");
        residuals(theta);
    }

    void residuals(const double* theta) override {
        check_gpu(cudaMemcpy(r_->p, hx_->p, nl_ * k_ * sizeof(double), cudaMemcpyDeviceToDevice), "R=AX");
        for (std::size_t i = 0; i < k_; ++i) {
            const double ml = -theta[i];
            check_blas(
                cublasDaxpy(h_, nli_, &ml, x_->p + col(static_cast<int>(i)), 1, r_->p + col(static_cast<int>(i)), 1),
                "R-=tX");
        }
    }

    void compact(const int* act, int a) override {
        for (int j = 0; j < a; ++j)
            if (act[j] != j)
                check_gpu(
                    cudaMemcpy(r_->p + col(j), r_->p + col(act[j]), nl_ * sizeof(double), cudaMemcpyDeviceToDevice),
                    "compact R");
    }

    void precondition_block(const double* theta, int a) override {
        for (int j = 0; j < a; ++j)
            precond_kernel<<<(nli_ + 255) / 256, 256>>>(r_->p + col(j), r_->p + col(j), diag_->p, theta[j], nli_);
        check_gpu(cudaGetLastError(), "precond block");
    }

    void project_block(int m, int a) override {
        const double one = 1.0, zero = 0.0;
        check_blas(
            cublasDgemm(h_, CUBLAS_OP_T, CUBLAS_OP_N, m, a, nli_, &one, V_->p, nli_, r_->p, nli_, &zero, c_->p, m),
            "C=VtR");
    }

    void subtract_block(int m, int a) override {
        const double one = 1.0, mone = -1.0;
        check_blas(
            cublasDgemm(h_, CUBLAS_OP_N, CUBLAS_OP_N, nli_, a, m, &mone, V_->p, nli_, c_->p, m, &one, r_->p, nli_),
            "R-=VC");
    }

    void gram_block(Vec v, int m, int a, double* g) const override {
        const double one = 1.0, zero = 0.0;
        const double* y = v == Vec::R ? r_->p : V_->p + col(m);
        check_blas(cublasDgemm(h_, CUBLAS_OP_T, CUBLAS_OP_N, a, a, nli_, &one, y, nli_, y, nli_, &zero, hss_->p, a),
                   "G=YtY");
        check_gpu(cudaMemcpy(g, hss_->p, static_cast<std::size_t>(a) * a * sizeof(double), cudaMemcpyDeviceToHost),
                  "D2H G");
    }

    void r_to_v(int m, int a, const double* T, int b) override { times(r_->p, a, T, b, V_->p + col(m)); }

    void v_to_v(int m, int a, const double* T, int b) override {
        times(V_->p + col(m), a, T, b, r_->p);
        check_gpu(cudaMemcpy(V_->p + col(m), r_->p, col(b) * sizeof(double), cudaMemcpyDeviceToDevice), "V=R");
    }

    void restart_block(int m, const double* Q, int p) override {
        const std::size_t kb = col(static_cast<int>(k_)) * sizeof(double);
        if (p > 0)
            times(V_->p, m, Q, p, r_->p, m);
        check_gpu(cudaMemcpy(V_->p, x_->p, kb, cudaMemcpyDeviceToDevice), "restart V=X");
        if (p > 0)
            check_gpu(
                cudaMemcpy(V_->p + col(static_cast<int>(k_)), r_->p, col(p) * sizeof(double), cudaMemcpyDeviceToDevice),
                "restart V+=VQ");
        if (p > 0)
            times(W_->p, m, Q, p, r_->p, m);
        check_gpu(cudaMemcpy(W_->p, hx_->p, kb, cudaMemcpyDeviceToDevice), "restart W=AX");
        if (p > 0)
            check_gpu(
                cudaMemcpy(W_->p + col(static_cast<int>(k_)), r_->p, col(p) * sizeof(double), cudaMemcpyDeviceToDevice),
                "restart W+=WQ");
    }

    void store_block(double* full, int k) override {
        for (int i = 0; i < k; ++i) {
            double* out = full + static_cast<std::size_t>(i) * static_cast<std::size_t>(n_);
            if (parts_) {
                gather_parts(x_->p + col(i), out);
                continue;
            }
            if (nranks_ > 1) {
                dist_.allgather_device(x_->p + col(i), out_->p, nl_);
                check_gpu(cudaMemcpy(out, out_->p, nb(), cudaMemcpyDeviceToHost), "D2H X");
            }
            else {
                check_gpu(cudaMemcpy(out, x_->p + col(i), nb(), cudaMemcpyDeviceToHost), "D2H X");
            }
        }
    }

private:
    std::size_t col(int i) const { return static_cast<std::size_t>(i) * nl_; }
    // dst = src · T over the slice rows (src: a columns, T: a × b column-major with leading
    // dimension ldt, uploaded into the coefficient buffer)
    void times(const double* src, int a, const double* T, int b, double* dst, int ldt = 0) {
        const double one = 1.0, zero = 0.0;
        const int ld = ldt > 0 ? ldt : a;
        check_gpu(cudaMemcpy(c_->p, T, static_cast<std::size_t>(ld) * b * sizeof(double), cudaMemcpyHostToDevice),
                  "H2D T");
        check_blas(cublasDgemm(h_, CUBLAS_OP_N, CUBLAS_OP_N, nli_, b, a, &one, src, nli_, c_->p, ld, &zero, dst, nli_),
                   "Y=XT");
    }
    std::size_t nb() const { return static_cast<std::size_t>(n_) * sizeof(double); }
    double* vec(Vec v) const {
        switch (v) {
            case Vec::V0:
                return V_->p;
            case Vec::X:
                return x_->p;
            case Vec::HX:
                return hx_->p;
            case Vec::R:
                return r_->p;
            default:
                return diag_->p;
        }
    }
    // The diagonal in parts mode, window by window: src(window, buffer) gives the window's packed
    // values (the first at the returned pointer).
    // partial: the term share, each part of a window staged rank after rank and reduce-scattered
    // into this rank's part; the staging is one window buffer when every rank can allocate it, else
    // the columns of W in pieces of every part. Else this rank's parts are taken as they are.
    void diag_windows(const std::function<const double*(const VecWindows::Win&, std::vector<double>&)>& src,
                      bool partial) {
        std::vector<double> buf;
        if (!partial) {
            std::vector<double> p(nl_, 0.0);
            for (const VecWindows::Win& x : win_.win) {
                const double* v = src(x, buf);
                const long a = x.lo + dist_.rank() * x.part, b = std::min(x.hi, a + x.part);
                if (a < b)
                    std::copy(v + (a - x.lo), v + (b - x.lo), p.begin() + x.off);
            }
            check_gpu(cudaMemcpy(diag_->p, p.data(), nl_ * sizeof(double), cudaMemcpyHostToDevice), "H2D diag parts");
            return;
        }
        CProfScope _dg("mv/diag-reduce");
        const std::size_t np = static_cast<std::size_t>(nranks_);
        const std::size_t want = std::max<std::size_t>(static_cast<std::size_t>(win_.sig_doubles), np);
        std::unique_ptr<DevBufD> own;
        int ok = 1;
        try {
            own = std::make_unique<DevBufD>(want);
        }
        catch (const std::exception&) {
            ok = 0;
        }
        dist_.agree_min(ok);
        if (!ok && W_->cap * nl_ < np)
            throw GpuDavidsonFallback("gpu_davidson: no room to stage the diagonal");
        double* st = ok ? own->p : W_->p;
        const std::size_t cap = ok ? want : W_->cap * nl_;
        std::vector<double> h;
        for (const VecWindows::Win& x : win_.win) {
            const double* v = src(x, buf);
            const std::size_t part = static_cast<std::size_t>(x.part), piece = std::min(part, cap / np);
            for (std::size_t c0 = 0; c0 < part; c0 += piece) {
                const std::size_t cc = std::min(piece, part - c0);
                h.assign(cc * np, 0.0);
                for (std::size_t r = 0; r < np; ++r) {
                    const long a = x.lo + static_cast<long>(r * part + c0);
                    const long b = std::min(x.hi, a + static_cast<long>(cc));
                    if (a < b)
                        std::copy(v + (a - x.lo), v + (b - x.lo), h.begin() + static_cast<std::ptrdiff_t>(r * cc));
                }
                check_gpu(cudaMemcpy(st, h.data(), h.size() * sizeof(double), cudaMemcpyHostToDevice),
                          "H2D diag piece");
                dist_.reduce_scatter_device(st, diag_->p + x.off + c0, cc);
            }
        }
    }
    // This rank's parts of a whole host vector into dst (parts mode).
    void upload_parts(double* dst, const double* full) const {
        std::vector<double> p(nl_);
        parts_of_whole(win_, full, dist_.rank(), p.data());
        check_gpu(cudaMemcpy(dst, p.data(), nl_ * sizeof(double), cudaMemcpyHostToDevice), "H2D parts");
    }
    // The whole vector of n doubles from every rank's parts of a device vector (parts mode).
    void gather_parts(const double* src, double* full) const {
        std::vector<double> p(nl_), all(nl_ * static_cast<std::size_t>(nranks_));
        check_gpu(cudaMemcpy(p.data(), src, nl_ * sizeof(double), cudaMemcpyDeviceToHost), "D2H parts");
        compop_allgather_doubles(p.data(), all.data(), nl_, comm_);
        whole_of_parts(win_, all.data(), full);
    }
    // Slice upload with a zeroed pad tail: the padding entries stay zero in V, W and diag for the
    // whole solve, so they contribute nothing to any dot product, norm or preconditioned step.
    void upload_slice(double* dst, const double* host) const {
        check_gpu(cudaMemset(dst, 0, nl_ * sizeof(double)), "zero slice");
        if (own_)
            check_gpu(cudaMemcpy(dst, host + lo_, own_ * sizeof(double), cudaMemcpyHostToDevice), "H2D slice");
    }

    const Distribution& dist_;
    const Comm& comm_;
    long n_;
    int nranks_;
    bool parts_;             // the vectors are held as parts of the operator's windows
    VecWindows win_;         // the windows (parts mode)
    std::size_t nflat_;      // the rows of this rank's slice (the interface's rows)
    std::size_t nl_, nfull_; // rows this rank owns (the slice, or the parts); the padded packed length
    int nli_;
    std::size_t lo_, own_;         // this slice's start; its real (unpadded) entries
    std::size_t k_ = 1, kcap_ = 1; // the roots; the columns per operator apply
    cublasHandle_t h_ = nullptr;
    std::unique_ptr<DevGrowBufD> V_, W_;
    std::unique_ptr<DevBufD> diag_, x_, hx_, r_, c_, hss_, in_, out_;
};

} // namespace

std::unique_ptr<VectorSpace> make_device_space(long n, const Distribution& dist) {
    return std::make_unique<DeviceSpace>(n, dist);
}

std::unique_ptr<VectorSpace> make_device_space(long n, const Distribution& dist, const VecWindows& windows) {
    // every rank must hold the same windows: the collectives of an apply follow them
    if (dist.size() > 1 && !dist.all_agree(windows.hash()))
        throw std::logic_error("gpu_davidson: the ranks planned different matvec windows");
    return std::make_unique<DeviceSpace>(n, dist, &windows);
}

} // namespace compop
