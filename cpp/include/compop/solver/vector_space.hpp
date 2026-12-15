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

#pragma once

#include <cstddef>
#include <functional>
#include <vector>

namespace compop {

class LinearOperator;

// The storage and the vector algebra of the Davidson solver. Every vector of the packed length n
// is distributed by rows: this rank holds rows() entries of each, the slice
// [rank · rows(), (rank + 1) · rows()) of the length padded to a multiple of the rank count, the
// padding zero. It holds the subspace V and W = A·V (column-major, grown on demand) and the work
// vectors, and above one rank the operator's whole input and output. Sums over the rows (norms,
// projections) are this rank's part; the solver completes them. The vector collectives of the
// matvec (σ into the slices, the next input from the slices) are the space's.
//
// The block solve of k roots (davidson_block) holds the Ritz vectors X, A·X and the residuals R as
// blocks of k columns, and applies the operator to at most kcap columns at once; set_roots comes
// before fit and allocate. The single-root methods read column 0 of each block.
class VectorSpace {
public:
    // The work vectors: column 0 of V, the Ritz vector x, A·x, the residual r, the diagonal. In the
    // column methods V0 names the columns of V.
    enum class Vec : signed char { V0, X, HX, R, Diag };
    virtual ~VectorSpace() = default;
    // The rows this rank holds of each vector.
    virtual std::size_t rows() const = 0;
    // The roots of the block solve and the most columns per operator apply (1, 1 unless set).
    virtual void set_roots(int k, int kcap) = 0;
    // The subspace dimension the space can hold, at most maxdim (rank-uniform). Throws
    // GpuDavidsonFallback on every rank together when it is below the minimum subspace.
    virtual int fit(int maxdim) = 0;
    // The subspace dimension the ranks agreed on, at most maxdim, without a collective; with
    // `release_cd` the device space first takes the cre/des region where nothing reads it. Throws
    // GpuDavidsonFallback (on every rank, the figure being the same everywhere) below the minimum
    // subspace.
    virtual int fit_agreed(int maxdim, int agreed, bool /*release_cd*/) { return agreed < maxdim ? agreed : maxdim; }
    // A probe of the guess and the operator (the poison audit of the configuration).
    virtual void audit(LinearOperator&, const double*, const double*) {}
    // Holds the work vectors and a subspace of up to maxdim columns. Throws GpuDavidsonFallback on
    // every rank together when one rank cannot.
    virtual void allocate(int maxdim) = 0;
    // Column 0 of V and the operator input from a whole host vector.
    virtual void load_guess(const double* full) = 0;
    // The diagonal from a whole host vector; partial: this rank's term share, completed here.
    virtual void load_diag(const double* full, bool partial) = 0;
    // The same from a function that writes the n-vector's packed range [lo, hi) into out, called
    // over ranges of whole blocks. The default makes the whole vector first.
    virtual void load_diag_by(const std::function<void(long, long, double*)>& range, long n, bool partial) {
        std::vector<double> full(static_cast<std::size_t>(n));
        range(0, n, full.data());
        load_diag(full.data(), partial);
    }
    // The same, where the operator may deliver the partial diagonal into the space's parts itself
    // (LinearOperator::deliver_parts); the default ignores it.
    virtual void load_diag_with(LinearOperator&,
                                const std::function<void(long, long, double*)>& range,
                                long n,
                                bool partial) {
        load_diag_by(range, n, partial);
    }
    // This rank's rows of the diagonal into a host array.
    virtual void read_diag(double* rows) const = 0;
    // ‖v‖ over this rank's rows.
    virtual double nrm2(Vec v) const = 0;
    // V0 and the operator input times s.
    virtual void scale_guess(double s) = 0;
    // v times s over this rank's rows (column 0 of a block).
    virtual void scale(Vec v, double s) = 0;
    // W_k = A·V_k; above one rank A reads the whole input and its output is completed into W_k.
    virtual void apply(LinearOperator& op, int k) = 0;
    // This rank's part of Vᵀ·W over the first k columns, k × k column-major into a host array.
    virtual void gram(int k, double* hss) const = 0;
    // x = V·s, A·x = W·s and r = A·x − λ·x over the first k columns.
    virtual void ritz(int k, const double* s, double lam) = 0;
    // r ← r / (diag − λ), the denominators kept off zero.
    virtual void precondition(double lam) = 0;
    // Room for cols columns, keeping the first live; false when the memory runs out.
    virtual bool grow(int cols, int live) = 0;
    // V = {x}, W = {A·x}.
    virtual void restart() = 0;
    // The coefficients c = Vᵀ·r over the first k columns (this rank's part), kept in the space,
    // read and written back by the host for the completion.
    virtual void project(int k) = 0;
    virtual void read_coeffs(int k, double* c) const = 0;
    virtual void write_coeffs(int k, const double* c) = 0;
    // r ← r − V·c.
    virtual void subtract(int k) = 0;
    // V_k = r, and above one rank the whole r becomes the operator input.
    virtual void append(int k) = 0;
    // The whole x into a host vector of length n.
    virtual void store_x(double* full) = 0;
    // The sliced forms (DavidsonOptions::sliced): column 0 of V from this rank's rows of the guess
    // and, above one rank, the operator input as the all-gather of the ranks' rows; this rank's rows
    // of x.
    virtual void load_guess_rows(const double* rows) = 0;
    virtual void store_x_rows(double* rows) const = 0;

    // The block solve. Column j of R from a whole host vector each: R_{i0 + q} = full + q · n.
    virtual void load_block(const double* full, int i0, int a) = 0;
    // ‖column i of v‖ over this rank's rows (v: V0, X, HX or R).
    virtual double nrm2_col(Vec v, int i) const = 0;
    // W_j = A·V_j for j in [m, m + a), at most kcap columns per apply. Above one rank each apply
    // assembles its input from the slices (one all-gather) and completes its output into W (one
    // reduce-scatter).
    virtual void apply_block(LinearOperator& op, int m, int a) = 0;
    // X = V·S and A·X = W·S over the first m columns (S: m × k column-major), R_i = A·X_i − θ_i·X_i.
    virtual void ritz_block(int m, const double* S, const double* theta) = 0;
    // R_i = A·X_i − θ_i·X_i for every root.
    virtual void residuals(const double* theta) = 0;
    // R_j = R_{act[j]} for j < a (act ascending).
    virtual void compact(const int* act, int a) = 0;
    // R_j ← R_j / (diag − θ_j) for j < a, the denominators kept off zero.
    virtual void precondition_block(const double* theta, int a) = 0;
    // The coefficients C = Vᵀ·R over the first m columns of V and a of R (this rank's part, m × a
    // column-major), kept in the space; read_coeffs / write_coeffs move m · a of them.
    virtual void project_block(int m, int a) = 0;
    // R ← R − V·C over the first m columns of V and a of R.
    virtual void subtract_block(int m, int a) = 0;
    // This rank's part of Yᵀ·Y (a × a), Y = the first a columns of R (v = R) or V_m … V_{m+a−1}
    // (v = V0).
    virtual void gram_block(Vec v, int m, int a, double* g) const = 0;
    // V_{m+j} = Σ_i R_i·T(i, j) for j < b (T: a × b column-major).
    virtual void r_to_v(int m, int a, const double* T, int b) = 0;
    // R_j = Σ_i V_{m+i}·T(i, j) for j < b, then V_{m+j} = R_j.
    virtual void v_to_v(int m, int a, const double* T, int b) = 0;
    // The restart: V = [X, V·Q], W = [A·X, W·Q] over the first m columns (Q: m × p column-major,
    // p at most k). R is overwritten.
    virtual void restart_block(int m, const double* Q, int p) = 0;
    // The whole X_i into host vectors of length n, X_i at full + i · n.
    virtual void store_block(double* full, int k) = 0;
    // The sliced forms: R_{i0 + q} from this rank's rows at rows + q · rows(); this rank's rows of
    // X_i at rows + i · rows().
    virtual void load_block_rows(const double* rows, int i0, int a) = 0;
    virtual void store_block_rows(double* rows, int k) const = 0;
};

} // namespace compop
