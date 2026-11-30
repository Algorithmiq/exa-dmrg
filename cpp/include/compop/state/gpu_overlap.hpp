// The device side of mps_overlap (compop/state/overlap.hpp): the environment stays on the device, one
// site's blocks are uploaded at a time. Row-major throughout, like the host side.
#pragma once

#include <cstddef>
#include <vector>

namespace compop {

// One block pair of a site: F[qr] += Aᵀ·E[ql]·B. Offsets are in doubles: a, b into the site's
// upload, e into the current environment, f into the next. A is ar × ac and B br × bc, each
// stored transposed when its flag is set; E[ql] is ar × br and F[qr] ac × bc. `left` picks
// (E·B) first, else (Aᵀ·E) first, whichever is cheaper.
struct OverlapTask {
    std::size_t a = 0, b = 0, e = 0, f = 0;
    int ar = 0, ac = 0, br = 0, bc = 0;
    bool at = false, bt = false;
    bool left = true;
};

// The overlap's environment on the device. In a build without the GPU backend the constructor throws;
// mps_overlap takes the host path there.
class GpuOverlap {
public:
    // Starts from the environment e0, uploaded.
    explicit GpuOverlap(const std::vector<double>& e0);
    ~GpuOverlap();
    GpuOverlap(const GpuOverlap&) = delete;
    GpuOverlap& operator=(const GpuOverlap&) = delete;

    // Upload `blocks`, zero a next environment of `next` doubles, run `tasks` with a scratch of
    // `scratch` doubles, and make the next environment the current one.
    void site(const std::vector<double>& blocks,
              std::size_t next,
              std::size_t scratch,
              const std::vector<OverlapTask>& tasks);
    std::vector<double> env() const; // the current environment, downloaded

private:
    struct Impl;
    Impl* impl_;
};

} // namespace compop
