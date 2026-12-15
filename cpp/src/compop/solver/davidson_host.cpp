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

// The host vector space of the Davidson solver and the multi-rank DotBlockVec collective of the
// bond solve.
#include "compop/solver/davidson_host.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "compop/core/matrix.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/solver/linear_operator.hpp"
#include "compop/solver/vector_space.hpp"
#include "compop/util/cprof.hpp"

namespace compop {

namespace {

// Flatten-pack a DotBlockVec's block data (the canonical structure is identical
// on every rank), run `op` on the contiguous buffer, and scatter back. Carrier
// of the multi-rank vector collective below.
template <class Op>
void pack_apply_unpack(DotBlockVec& v, Op&& op) {
    std::size_t n = 0;
    for (const BlockVec& bv : v.blk)
        for (const BlockVec::Blk& b : bv.blocks)
            n += b.m.data().size();
    if (!n)
        return;
    std::vector<double> buf(n);
    std::size_t off = 0;
    for (BlockVec& bv : v.blk)
        for (BlockVec::Blk& b : bv.blocks) {
            std::copy(b.m.data().begin(), b.m.data().end(), buf.begin() + off);
            off += b.m.data().size();
        }
    op(buf);
    off = 0;
    for (BlockVec& bv : v.blk)
        for (BlockVec::Blk& b : bv.blocks) {
            std::copy(buf.begin() + off, buf.begin() + off + b.m.data().size(), b.m.data().begin());
            off += b.m.data().size();
        }
}

} // namespace

// Sum a rank-partial σ across ranks, in place (the µ-terms are
// rank-distributed, so each rank's matvec yields a partial σ). No-op with a
// 1-rank communicator.
void allreduce_dbv(DotBlockVec& v, const Distribution& dist) {
    if (dist.size() <= 1)
        return;
    pack_apply_unpack(v, [&](std::vector<double>& b) { dist.sum_host(b.data(), b.size()); });
}

namespace {

// The host space: V, W and the work vectors as host slices (column-major, nl rows per column).
class HostSpace final : public VectorSpace {
public:
    HostSpace(long n, const Distribution& dist)
        : dist_(dist),
          n_(n),
          nranks_(dist.size()),
          nl_(dist.vector_slice_len(n)),
          nfull_(nl_ * static_cast<std::size_t>(nranks_)),
          lo_(nl_ * static_cast<std::size_t>(dist.rank())),
          own_(lo_ < static_cast<std::size_t>(n) ? std::min(nl_, static_cast<std::size_t>(n) - lo_) : 0) {
        // the BLAS takes the slice length as an int (the same on every rank, so every rank throws)
        if (nl_ > static_cast<std::size_t>(INT_MAX))
            throw std::runtime_error("host davidson: a slice of " + std::to_string(nl_)
                                     + " rows passes the 32-bit BLAS lengths; run on more ranks");
    }

    std::size_t rows() const override { return nl_; }
    void set_roots(int k, int kcap) override {
        k_ = static_cast<std::size_t>(std::max(k, 1));
        kcap_ = static_cast<std::size_t>(std::max(kcap, 1));
    }
    int fit(int maxdim) override { return maxdim; }

    void allocate(int maxdim) override {
        maxcols_ = static_cast<std::size_t>(maxdim);
        cap_ = static_cast<std::size_t>(dav_first_cols(maxdim, static_cast<int>(k_)));
        V_.assign(nl_ * cap_, 0.0);
        W_.assign(nl_ * cap_, 0.0);
        diag_.assign(nl_, 0.0);
        x_.assign(nl_ * k_, 0.0);
        hx_.assign(nl_ * k_, 0.0);
        r_.assign(nl_ * k_, 0.0);
        c_.assign(maxcols_ * k_, 0.0);
        if (nranks_ > 1) { // the matvec reads a whole input and writes a whole partial output
            in_.assign(nfull_ * kcap_, 0.0);
            out_.assign(nfull_ * kcap_, 0.0);
        }
    }

    void load_guess(const double* full) override {
        load_slice(V_.data(), full);
        if (nranks_ > 1)
            std::copy(full, full + n_, in_.begin());
    }

    void load_diag(const double* full, bool partial) override {
        if (partial && nranks_ > 1) {
            CProfScope _dg("mv/diag-reduce");
            std::copy(full, full + n_, out_.begin());
            dist_.reduce_scatter_host(out_.data(), diag_.data(), nl_);
            std::fill(out_.begin(), out_.end(), 0.0);
        }
        else {
            load_slice(diag_.data(), full);
        }
    }

    void read_diag(double* rows) const override { std::copy(diag_.begin(), diag_.end(), rows); }

    double nrm2(Vec v) const override {
        const double* p = vec(v);
        double s = 0.0;
        for (std::size_t i = 0; i < nl_; ++i)
            s += p[i] * p[i];
        return std::sqrt(s);
    }

    void scale_guess(double s) override {
        scale(Vec::V0, s);
        if (nranks_ > 1)
            for (double& v : in_)
                v *= s;
    }

    void scale(Vec v, double s) override {
        double* p = vec(v);
        for (std::size_t i = 0; i < nl_; ++i)
            p[i] *= s;
    }

    void apply(LinearOperator& op, int k) override {
        double* w = W_.data() + static_cast<std::size_t>(k) * nl_;
        if (nranks_ > 1) {
            op.apply_host(in_.data(), out_.data());
            CProfScope _sr("mv/sigma-reduce");
            dist_.reduce_scatter_host(out_.data(), w, nl_);
        }
        else {
            op.apply_host(V_.data() + static_cast<std::size_t>(k) * nl_, w);
        }
    }

    // hss[j·k + i] = Σ_r V(r, i)·W(r, j): with the columns as rows of a row-major k × nl matrix,
    // hss (row-major in j) = W · Vᵀ
    void gram(int k, double* hss) const override {
        gemm_raw(false, true, k, k, li(), 1.0, W_.data(), li(), V_.data(), li(), 0.0, hss, k);
    }

    void ritz(int k, const double* s, double lam) override {
        combine(V_.data(), k, s, x_.data());
        combine(W_.data(), k, s, hx_.data());
        for (std::size_t i = 0; i < nl_; ++i)
            r_[i] = hx_[i] - lam * x_[i];
    }

    void precondition(double lam) override {
        for (std::size_t i = 0; i < nl_; ++i) {
            double den = diag_[i] - lam;
            if (std::fabs(den) < 1e-6)
                den = den < 0 ? -1e-6 : 1e-6;
            r_[i] /= den;
        }
    }

    bool grow(int cols, int) override {
        const std::size_t c = static_cast<std::size_t>(cols);
        if (c <= cap_)
            return true;
        std::size_t want = std::min(std::max(cap_ * 2, c), std::max(c, maxcols_));
        try {
            V_.resize(nl_ * want, 0.0);
            W_.resize(nl_ * want, 0.0);
        }
        catch (const std::bad_alloc&) {
            return false;
        }
        cap_ = want;
        return true;
    }

    void restart() override {
        std::copy(x_.begin(), x_.end(), V_.begin());
        std::copy(hx_.begin(), hx_.end(), W_.begin());
    }

    // c = Vᵀ·r: the columns as rows of a row-major k × nl matrix times r
    void project(int k) override {
        gemm_raw(false, false, k, 1, li(), 1.0, V_.data(), li(), r_.data(), 1, 0.0, c_.data(), 1);
    }

    void read_coeffs(int k, double* c) const override { std::copy(c_.begin(), c_.begin() + k, c); }
    void write_coeffs(int k, const double* c) override { std::copy(c, c + k, c_.begin()); }

    void subtract(int k) override {
        gemm_raw(true, false, li(), 1, k, -1.0, V_.data(), li(), c_.data(), 1, 1.0, r_.data(), 1);
    }

    void append(int k) override {
        if (nranks_ > 1) {
            CProfScope _kb("mv/krylov-gather");
            dist_.allgather_host(r_.data(), in_.data(), nl_);
        }
        std::copy(r_.begin(), r_.end(), V_.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(k) * nl_));
    }

    void store_x(double* full) override {
        if (nranks_ > 1) {
            dist_.allgather_host(x_.data(), out_.data(), nl_);
            std::copy(out_.begin(), out_.begin() + n_, full);
        }
        else {
            std::copy(x_.begin(), x_.begin() + n_, full);
        }
    }

    void load_guess_rows(const double* rows) override {
        std::copy(rows, rows + nl_, V_.begin());
        if (nranks_ > 1) {
            CProfScope _g("psi/guess-gather");
            dist_.allgather_host(V_.data(), in_.data(), nl_);
        }
    }

    void store_x_rows(double* rows) const override {
        std::copy(x_.begin(), x_.begin() + static_cast<std::ptrdiff_t>(nl_), rows);
    }

    void load_block_rows(const double* rows, int i0, int a) override {
        std::copy(rows, rows + col(a), r_.begin() + static_cast<std::ptrdiff_t>(col(i0)));
    }

    void store_block_rows(double* rows, int k) const override {
        std::copy(x_.begin(), x_.begin() + static_cast<std::ptrdiff_t>(col(k)), rows);
    }

    void load_block(const double* full, int i0, int a) override {
        for (int q = 0; q < a; ++q)
            load_slice(r_.data() + col(i0 + q), full + static_cast<std::size_t>(q) * static_cast<std::size_t>(n_));
    }

    double nrm2_col(Vec v, int i) const override {
        const double* p = (v == Vec::V0 ? V_.data() : vec(v)) + col(i);
        double s = 0.0;
        for (std::size_t r = 0; r < nl_; ++r)
            s += p[r] * p[r];
        return std::sqrt(s);
    }

    void apply_block(LinearOperator& op, int m, int a) override {
        for (int lo = 0; lo < a; lo += static_cast<int>(kcap_)) {
            const int c = std::min(a - lo, static_cast<int>(kcap_));
            const double* v = V_.data() + col(m + lo);
            double* w = W_.data() + col(m + lo);
            const std::size_t cn = static_cast<std::size_t>(c) * nl_;
            if (nranks_ > 1) {
                {
                    CProfScope _kb("mv/krylov-gather");
                    dist_.allgather_host(v, in_.data(), cn);
                }
                std::fill(out_.begin(), out_.begin() + static_cast<std::ptrdiff_t>(cn * nranks_), 0.0);
                op.apply_block_host(in_.data(), out_.data(), BlockLayout{c, nl_});
                CProfScope _sr("mv/sigma-reduce");
                dist_.reduce_scatter_host(out_.data(), w, cn);
            }
            else {
                op.apply_block_host(v, w, BlockLayout{c, nl_});
            }
        }
    }

    // X = V·S: with the columns as rows, X (k × nl) = Sᵀ (k × m, S's storage) · V (m × nl)
    void ritz_block(int m, const double* S, const double* theta) override {
        const int k = static_cast<int>(k_);
        gemm_raw(false, false, k, li(), m, 1.0, S, m, V_.data(), li(), 0.0, x_.data(), li());
        gemm_raw(false, false, k, li(), m, 1.0, S, m, W_.data(), li(), 0.0, hx_.data(), li());
        residuals(theta);
    }

    void residuals(const double* theta) override {
        for (std::size_t i = 0; i < k_; ++i) {
            const double* x = x_.data() + i * nl_;
            const double* hx = hx_.data() + i * nl_;
            double* r = r_.data() + i * nl_;
            for (std::size_t q = 0; q < nl_; ++q)
                r[q] = hx[q] - theta[i] * x[q];
        }
    }

    void compact(const int* act, int a) override {
        for (int j = 0; j < a; ++j)
            if (act[j] != j)
                std::copy(r_.begin() + static_cast<std::ptrdiff_t>(col(act[j])),
                          r_.begin() + static_cast<std::ptrdiff_t>(col(act[j]) + nl_),
                          r_.begin() + static_cast<std::ptrdiff_t>(col(j)));
    }

    void precondition_block(const double* theta, int a) override {
        for (int j = 0; j < a; ++j) {
            double* r = r_.data() + col(j);
            for (std::size_t i = 0; i < nl_; ++i) {
                double den = diag_[i] - theta[j];
                if (std::fabs(den) < 1e-6)
                    den = den < 0 ? -1e-6 : 1e-6;
                r[i] /= den;
            }
        }
    }

    // C (m × a column-major) = Vᵀ·R: as rows, Cᵀ (a × m) = R (a × nl) · Vᵀ
    void project_block(int m, int a) override {
        gemm_raw(false, true, a, m, li(), 1.0, r_.data(), li(), V_.data(), li(), 0.0, c_.data(), m);
    }

    void subtract_block(int m, int a) override {
        gemm_raw(false, false, a, li(), m, -1.0, c_.data(), m, V_.data(), li(), 1.0, r_.data(), li());
    }

    void gram_block(Vec v, int m, int a, double* g) const override {
        const double* y = v == Vec::R ? r_.data() : V_.data() + col(m);
        gemm_raw(false, true, a, a, li(), 1.0, y, li(), y, li(), 0.0, g, a);
    }

    void r_to_v(int m, int a, const double* T, int b) override {
        gemm_raw(false, false, b, li(), a, 1.0, T, a, r_.data(), li(), 0.0, V_.data() + col(m), li());
    }

    void v_to_v(int m, int a, const double* T, int b) override {
        gemm_raw(false, false, b, li(), a, 1.0, T, a, V_.data() + col(m), li(), 0.0, r_.data(), li());
        std::copy(r_.begin(),
                  r_.begin() + static_cast<std::ptrdiff_t>(col(b)),
                  V_.begin() + static_cast<std::ptrdiff_t>(col(m)));
    }

    void restart_block(int m, const double* Q, int p) override {
        const std::ptrdiff_t k = static_cast<std::ptrdiff_t>(col(static_cast<int>(k_)));
        if (p > 0)
            gemm_raw(false, false, p, li(), m, 1.0, Q, m, V_.data(), li(), 0.0, r_.data(), li());
        std::copy(x_.begin(), x_.end(), V_.begin());
        std::copy(r_.begin(), r_.begin() + static_cast<std::ptrdiff_t>(col(p)), V_.begin() + k);
        if (p > 0)
            gemm_raw(false, false, p, li(), m, 1.0, Q, m, W_.data(), li(), 0.0, r_.data(), li());
        std::copy(hx_.begin(), hx_.end(), W_.begin());
        std::copy(r_.begin(), r_.begin() + static_cast<std::ptrdiff_t>(col(p)), W_.begin() + k);
    }

    void store_block(double* full, int k) override {
        for (int i = 0; i < k; ++i) {
            const double* x = x_.data() + col(i);
            double* out = full + static_cast<std::size_t>(i) * static_cast<std::size_t>(n_);
            if (nranks_ > 1) {
                dist_.allgather_host(x, out_.data(), nl_);
                std::copy(out_.begin(), out_.begin() + n_, out);
            }
            else {
                std::copy(x, x + n_, out);
            }
        }
    }

private:
    int li() const { return static_cast<int>(nl_); }
    std::size_t col(int i) const { return static_cast<std::size_t>(i) * nl_; }
    // out = M·s over the first k columns of the column-major M (nl rows)
    void combine(const double* M, int k, const double* s, double* out) const {
        gemm_raw(true, false, li(), 1, k, 1.0, M, li(), s, 1, 0.0, out, 1);
    }
    double* vec(Vec v) const {
        switch (v) {
            case Vec::V0:
                return const_cast<double*>(V_.data());
            case Vec::X:
                return const_cast<double*>(x_.data());
            case Vec::HX:
                return const_cast<double*>(hx_.data());
            case Vec::R:
                return const_cast<double*>(r_.data());
            default:
                return const_cast<double*>(diag_.data());
        }
    }
    // this rank's rows of a whole vector, the padding zero
    void load_slice(double* dst, const double* full) const {
        std::fill(dst, dst + nl_, 0.0);
        std::copy(full + lo_, full + lo_ + own_, dst);
    }

    const Distribution& dist_;
    long n_;
    int nranks_;
    std::size_t nl_, nfull_, lo_, own_;
    std::size_t cap_ = 0, maxcols_ = 0; // V/W columns held; the growth cap
    std::size_t k_ = 1, kcap_ = 1;      // the roots; the columns per operator apply
    std::vector<double> V_, W_, diag_, x_, hx_, r_, c_, in_, out_;
};

} // namespace

std::unique_ptr<VectorSpace> make_host_space(long n, const Distribution& dist) {
    return std::make_unique<HostSpace>(n, dist);
}

} // namespace compop
