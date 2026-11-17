#include "compop/backend/cuda_runtime.hpp"

// Compiled instead of cuda_runtime.cpp when the project is configured without CUDA (USE_CUDA=OFF or no
// CUDA compiler), so callers of cuda_available() link in a CPU-only build.

namespace compop {

bool cuda_available() {
    return false;
}

} // namespace compop
