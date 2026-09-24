#pragma once

namespace dmrg {

// True if the binary was built with CUDA/HIP support and at least one usable device is present at
// runtime. Always false in a CPU-only build, so callers can branch on it to pick the GPU or CPU
// path. This is the only shared runtime device-probe symbol, hence it lives in common (the qops
// batched-GEMM/complementary-operator executors are in qops/, the MPO GpuMatvec is in mpo/).
bool cuda_available();

} // namespace dmrg
