#pragma once

#include <algorithm>

#include <cstddef>
#include <memory>
#include <stdexcept>

#include "compop/dist/distribution.hpp"

namespace compop {

class LinearOperator;
class VectorSpace;

// Collective-safe device-Davidson bail-out: the device space throws THIS type only at points where
// all MPI ranks throw together (the resource votes at subspace setup), so the caller can fall back
// to the host loop in lockstep. Any other exception from the device loop is
// rank-local and must not be swallowed under MPI (the other ranks sit in collectives).
struct GpuDavidsonFallback : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct DavidsonOptions {
    int max_it = 120;
    int maxdim = 8;            // the subspace cap (the space may hold fewer columns)
    double rtol = 1e-7;        // stop when the residual norm drops below
    bool diag_partial = false; // the diagonal is this rank's term share; the space completes it
    bool trace = false;        // one line per iteration on stderr
    int fit = -1;              // the subspace the ranks agreed on (< 0: the space fits itself)
    bool release_cd = false;   // with `fit`: the device space takes the cre/des region first
};

// The lowest eigenpair of op by Davidson iteration in the space: diag and psi are whole packed host
// vectors (the preconditioner diagonal, and the guess in and the converged vector out; a zero
// guess is seeded from the lowest diagonal entry). Per iteration one application of op, the k × k
// projection Vᵀ·W by one GEMM whose eigenproblem is solved on the host, the residual, the
// diagonal preconditioner and classical Gram-Schmidt twice (CGS2). Above one rank the space holds
// row slices: the sums over the rows are completed by small all-reduces and the authority's
// values decide (norms, the projection, the coefficients), and every restart is voted. Converges
// on the residual norm only. Returns the eigenvalue (1e18 for an empty problem); `iterations`
// (optional) receives the iterations run.
double davidson(LinearOperator& op,
                VectorSpace& space,
                const Distribution& dist,
                const DavidsonOptions& o,
                const double* diag,
                double* psi,
                int* iterations = nullptr);

// The device space of an n-vector problem: the subspace in device memory, its algebra by cuBLAS,
// the matvec's σ completed by a device reduce-scatter and the next input assembled by a device
// all-gather. Its fit clamps the subspace to the free device memory (all ranks agree on the
// minimum). Throws without a device.
std::unique_ptr<VectorSpace> make_device_space(int n, const Distribution& dist);
// The host space of an n-vector problem: the same row slices in host memory, the projection and
// the combinations by BLAS GEMMs, σ completed by a host reduce-scatter and the next input
// assembled by a host all-gather. It holds any subspace it is asked for.
std::unique_ptr<VectorSpace> make_host_space(int n, const Distribution& dist);

// The device Davidson's hard minimum subspace: below this it falls back to the host (see the
// fit of the device space). The PLAN reserves VRAM for exactly this many Krylov
// vectors — the runtime clamp then grows the subspace opportunistically into whatever is
// really free, so the reserve needs no per-system tuning.
inline constexpr int kDavMinSubspace = 8;
// VRAM the device Davidson leaves untouched next to its subspace: library workspaces (cuBLAS,
// NCCL) and allocator granularity. The plan reserves it together with the minimum subspace, and
// the runtime fit subtracts it from the free VRAM — the two must agree, or the plan hands U/V a
// budget that the solve cannot live in.
constexpr std::size_t kDavVramMarginBytes = std::size_t{1} << 30;
// The device Davidson distributes its subspace by ROWS: every rank owns one contiguous slice of
// each vector, so the replicated V/W cost (2·dim·n per rank) becomes 2·dim·n/np. The packed
// length is padded up to a multiple of np — the tail entries are zero everywhere and drop out of
// every dot product — so all slices have equal length and the collectives take equal counts.
// Above one rank the solver additionally holds two FULL vectors: the matvec reads a whole input
// and writes a whole partial output. At one rank there is no slicing and no full pair (the
// Krylov columns are passed to the matvec directly).
inline std::size_t dav_slice_len(int n, int np) {
    return row_slice_len(n, np);
}
// Working-set bytes of a `dim`-vector subspace: V+W slices, the six work vectors on the slice,
// the full pair above one rank, and the library margin. The plan reserves this for the minimum
// subspace and the solver's fit rule inverts it — one formula, so a plan that promises residency
// always leaves the solve room to live in.
inline std::size_t dav_working_bytes(int dim, int n, int np) {
    const std::size_t nl = dav_slice_len(n, np);
    const std::size_t full = np <= 1 ? std::size_t{0} : 2 * nl * static_cast<std::size_t>(np);
    return ((2 * static_cast<std::size_t>(dim) + 6) * nl + full) * sizeof(double) + kDavVramMarginBytes;
}
// What the device Davidson allocates at most for a subspace of `maxdim` columns: V and W slices,
// four work vectors, the coefficients and the projected matrix, and the full pair above one rank.
inline std::size_t dav_device_bytes(int maxdim, int n, int np) {
    const std::size_t nl = dav_slice_len(n, np), d = static_cast<std::size_t>(maxdim);
    const std::size_t full = np <= 1 ? std::size_t{0} : 2 * nl * static_cast<std::size_t>(np);
    return ((2 * d + 4) * nl + d + d * d + full) * sizeof(double);
}
// The most the device Davidson holds at once for a subspace of up to `maxdim` columns: the work
// vectors, the coefficients and the projected matrix, the full pair above one rank, and V and W
// while the last of their doublings from 8 columns copies W into a buffer twice as large.
inline std::size_t dav_peak_bytes(int maxdim, int n, int np) {
    const std::size_t nl = dav_slice_len(n, np), d = static_cast<std::size_t>(maxdim);
    const std::size_t full = np <= 1 ? std::size_t{0} : 2 * nl * static_cast<std::size_t>(np);
    std::size_t cap = d < 8 ? d : 8, vw = 2 * cap;
    while (cap < d) {
        const std::size_t next = cap * 2 < d ? cap * 2 : d;
        vw = std::max(vw, 2 * next + cap); // V grown, W old and new
        cap = next;
    }
    return (vw * nl + 4 * nl + d + d * d + full) * sizeof(double);
}
// Largest subspace dimension whose working set fits `free_bytes` (0 when even one does not).
inline long dav_fit_dim(std::size_t free_bytes, int n, int np) {
    const std::size_t base = dav_working_bytes(0, n, np);
    if (free_bytes <= base)
        return 0;
    return static_cast<long>((free_bytes - base) / (2 * dav_slice_len(n, np) * sizeof(double)));
}

} // namespace compop
