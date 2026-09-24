#include "common/cuda_runtime.hpp"

#if defined(DMRG_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

// The one runtime device-probe symbol shared by both engines. The CPU-only build replaces this TU with
// cuda_runtime_stub.cpp.

namespace dmrg {

bool cuda_available() {
    int n = 0;
#if defined(DMRG_USE_HIP)
    if (hipGetDeviceCount(&n) != hipSuccess)
        return false;
#else
    if (cudaGetDeviceCount(&n) != cudaSuccess)
        return false;
#endif
    return n > 0;
}

} // namespace dmrg
