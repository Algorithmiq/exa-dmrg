#pragma once

#include <cstddef>
#include <stdexcept>

namespace compop {

// A linear operator on packed vectors of length size(): y = A·x, with x and y in host memory, or
// in device memory for an operator that runs on the device.
//
// The block apply takes a columns at once, the roots of one target sector. The solver space keeps
// every root as one column in the packed layout, each distributed by rows over the ranks like a
// single vector; the operator reads and writes whole packed columns, column i of X and Y at
// offset i · size().
class LinearOperator {
public:
    virtual ~LinearOperator() = default;
    virtual int size() const = 0;
    virtual void apply_host(const double* x, double* y) = 0;
    // Device vectors; an operator without a device form throws.
    virtual void apply_device(const double*, double*) { throw std::logic_error("the operator has no device form"); }

    // The most columns the operator applies together; the block apply takes any count.
    virtual int max_cols() const { return 1; }
    // Y = A·X over a columns. The default applies one column at a time.
    virtual void apply_block_host(const double* X, double* Y, int a) {
        const std::size_t n = static_cast<std::size_t>(size());
        for (int i = 0; i < a; ++i)
            apply_host(X + static_cast<std::size_t>(i) * n, Y + static_cast<std::size_t>(i) * n);
    }
    virtual void apply_block_device(const double* X, double* Y, int a) {
        const std::size_t n = static_cast<std::size_t>(size());
        for (int i = 0; i < a; ++i)
            apply_device(X + static_cast<std::size_t>(i) * n, Y + static_cast<std::size_t>(i) * n);
    }
};

} // namespace compop
