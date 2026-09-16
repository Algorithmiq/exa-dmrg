#include "mpo/cuda_matvec.hpp"

#include <stdexcept>

// Compiled instead of cuda_matvec.cu when the project is configured without CUDA. Keeps the MPO
// GpuMatvec symbols defined so a CPU-only build links; the throwing entry points are never reached
// because the MPO engine only routes to the GPU when cuda_available() is true.

namespace dmrg {

struct GpuMatvec::Impl {};

GpuMatvec::GpuMatvec(const GpuMatvecPlan&) : impl_(nullptr) {
    throw std::runtime_error("GpuMatvec: built without CUDA support (configure with USE_CUDA)");
}
GpuMatvec::~GpuMatvec() = default;
int GpuMatvec::packed_size() const {
    return 0;
}
void GpuMatvec::apply(const double*, double*) {
    throw std::runtime_error("GpuMatvec: built without CUDA support");
}

} // namespace dmrg
