#include "compop/backend/gpu_runtime.hpp"

#include "compop/backend/gpu/port.hpp"

// Whether a CUDA device is usable. Plain host C++ on the runtime API, so this file needs no device
// compiler. A build without a GPU links gpu_stub.cpp instead.

namespace compop {

bool gpu_available() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess)
        return false;
    return n > 0;
}

} // namespace compop
