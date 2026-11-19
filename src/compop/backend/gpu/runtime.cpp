#include "compop/backend/gpu_runtime.hpp"

#include "compop/backend/gpu/port.hpp"

// The one CUDA symbol shared by both engines: a runtime device-presence check. Plain host C++ (the CUDA
// runtime API cudaGetDeviceCount is callable without the CUDA language), so the engine only needs to
// link CUDA::cudart — no device code. The CPU-only build replaces this TU with gpu_stub.cpp.

namespace compop {

bool gpu_available() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess)
        return false;
    return n > 0;
}

} // namespace compop
