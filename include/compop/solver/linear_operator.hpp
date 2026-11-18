#pragma once

#include <stdexcept>

namespace compop {

// A linear operator on packed vectors of length size(): y = A·x, with x and y in host memory, or
// in device memory for an operator that runs on the device.
class LinearOperator {
public:
    virtual ~LinearOperator() = default;
    virtual int size() const = 0;
    virtual void apply_host(const double* x, double* y) = 0;
    // Device vectors; an operator without a device form throws.
    virtual void apply_device(const double*, double*) { throw std::logic_error("the operator has no device form"); }
};

} // namespace compop
