#pragma once

namespace compop {

// True if the binary was built with the GPU backend and at least one usable device is present at
// runtime. Always false in a CPU-only build, so callers can branch on it to pick the GPU or CPU path.
bool gpu_available();

} // namespace compop
