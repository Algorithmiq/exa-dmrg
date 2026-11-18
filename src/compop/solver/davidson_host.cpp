// The host vector space of the Davidson solver and the two multi-rank DotBlockVec collectives of the
// bond solve.
#include "compop/solver/davidson_host.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <new>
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
// of the two multi-rank vector collectives below.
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

// Make the authority's vector everyone's, in place (its converged Ψ).
void bcast_dbv(DotBlockVec& v, const Distribution& dist) {
    if (dist.size() <= 1)
        return;
    pack_apply_unpack(v, [&](std::vector<double>& b) { dist.authoritative(b.data(), b.size() * sizeof(double)); });
}

namespace {

// The host space: V, W and the work vectors as host slices (column-major, nl rows per column).
class HostSpace final : public VectorSpace {
public:
    HostSpace(int n, const Distribution& dist)
        : dist_(dist),
          n_(n),
          nranks_(dist.size()),
          nl_(dist.vector_slice_len(n)),
          nfull_(nl_ * static_cast<std::size_t>(nranks_)),
          lo_(nl_ * static_cast<std::size_t>(dist.rank())),
          own_(lo_ < static_cast<std::size_t>(n) ? std::min(nl_, static_cast<std::size_t>(n) - lo_) : 0) {}

    std::size_t rows() const override { return nl_; }
    int fit(int maxdim) override { return maxdim; }

    void allocate(int maxdim) override {
        maxcols_ = static_cast<std::size_t>(maxdim);
        cap_ = std::min<std::size_t>(maxcols_, 8);
        V_.assign(nl_ * cap_, 0.0);
        W_.assign(nl_ * cap_, 0.0);
        diag_.assign(nl_, 0.0);
        x_.assign(nl_, 0.0);
        hx_.assign(nl_, 0.0);
        r_.assign(nl_, 0.0);
        c_.assign(maxcols_, 0.0);
        if (nranks_ > 1) { // the matvec reads a whole input and writes a whole partial output
            in_.assign(nfull_, 0.0);
            out_.assign(nfull_, 0.0);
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

private:
    int li() const { return static_cast<int>(nl_); }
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
    int n_, nranks_;
    std::size_t nl_, nfull_, lo_, own_;
    std::size_t cap_ = 0, maxcols_ = 0; // V/W columns held; the growth cap
    std::vector<double> V_, W_, diag_, x_, hx_, r_, c_, in_, out_;
};

} // namespace

std::unique_ptr<VectorSpace> make_host_space(int n, const Distribution& dist) {
    return std::make_unique<HostSpace>(n, dist);
}

} // namespace compop
