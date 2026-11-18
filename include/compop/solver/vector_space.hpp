#pragma once

#include <cstddef>

namespace compop {

class LinearOperator;

// The storage and the vector algebra of the Davidson solver. Every vector of the packed length n
// is distributed by rows: this rank holds rows() entries of each, the slice
// [rank · rows(), (rank + 1) · rows()) of the length padded to a multiple of the rank count, the
// padding zero. It holds the subspace V and W = A·V (column-major, grown on demand) and the work
// vectors, and above one rank the operator's whole input and output. Sums over the rows (norms,
// projections) are this rank's part; the solver completes them. The vector collectives of the
// matvec (σ into the slices, the next input from the slices) are the space's.
class VectorSpace {
public:
    // The work vectors: column 0 of V, the Ritz vector x, A·x, the residual r, the diagonal.
    enum class Vec : signed char { V0, X, HX, R, Diag };
    virtual ~VectorSpace() = default;
    virtual std::size_t rows() const = 0;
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
    // This rank's rows of the diagonal into a host array.
    virtual void read_diag(double* rows) const = 0;
    // ‖v‖ over this rank's rows.
    virtual double nrm2(Vec v) const = 0;
    // V0 and the operator input times s.
    virtual void scale_guess(double s) = 0;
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
};

} // namespace compop
