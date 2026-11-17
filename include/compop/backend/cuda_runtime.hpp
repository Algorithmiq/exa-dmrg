#pragma once

namespace compop {

// True if the binary was built with CUDA support (DMRG_USE_CUDA) and at least one usable CUDA device
// is present at runtime. Always false in a CPU-only build, so callers can branch on it to pick the GPU
// or CPU path.
bool cuda_available();

} // namespace compop
