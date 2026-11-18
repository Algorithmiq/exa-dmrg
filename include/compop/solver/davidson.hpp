#pragma once

#include <cstddef>
#include <stdexcept>

#include "compop/dist/distribution.hpp"

namespace compop {

class GpuCompBs; // the device matvec executor (matvec/executor.hpp)

// Collective-safe device-Davidson bail-out: gpu_davidson_ground throws THIS type only at points
// where all MPI ranks throw together (the resource votes at subspace setup), so the caller can
// fall back to the host loop in lockstep. Any other exception from the device loop is
// rank-local and must not be swallowed under MPI (the other ranks sit in collectives).
struct GpuDavidsonFallback : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Device-resident Davidson: the Krylov subspace (V and W = H·V, up to maxdim columns) lives on
// the GPU; per iteration only the k×k Rayleigh matrix and scalars cross PCIe — the σ-vector
// round-trips to the host only for the multi-rank Allreduce (the µ-terms are rank-distributed,
// so each rank's matvec yields a partial σ that is summed before the subspace update). The k×k
// eigh stays on the host. h_diag/h_psi are the PACKED preconditioner diagonal and guess (h_psi
// receives the converged vector). maxdim is clamped to the free VRAM (collectively — all ranks
// agree on the minimum); resource exhaustion at setup throws GpuDavidsonFallback on ALL ranks
// (the caller falls back to the host Davidson in lockstep). Convergence/restart decisions are
// rank-synchronized (rank 0's residual norms, restart by all-rank vote). Gram-Schmidt is
// classical-twice (CGS2) vs the host's modified-twice — equally robust, last-digit numeric
// differences (the GPU path is tolerance-gated anyway).
// diag_partial: h_diag holds only this rank's TERM SHARE of the preconditioner diagonal, and the
// solver completes it across the ranks itself — into the slice it actually preconditions with, so
// the completion costs a reduce-scatter instead of an all-reduce plus a host pack round-trip. Pass
// false when the caller already summed it.
// dist: the row slices of the subspace, the completions of σ and the diagonal, the Krylov
// assembly and the rank-uniform decisions.
double gpu_davidson_ground(GpuCompBs& hx,
                           const Distribution& dist,
                           int n,
                           const double* h_diag,
                           double* h_psi,
                           int max_it,
                           int maxdim,
                           double rtol,
                           bool diag_partial = false);
// Iteration count of the most recent gpu_davidson_ground solve (the driver's [bondT] line).
int gpu_davidson_last_iters();

// The device Davidson's hard minimum subspace: below this it falls back to the host (see the
// fit check in gpu_davidson_ground). The PLAN reserves VRAM for exactly this many Krylov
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
// Largest subspace dimension whose working set fits `free_bytes` (0 when even one does not).
inline long dav_fit_dim(std::size_t free_bytes, int n, int np) {
    const std::size_t base = dav_working_bytes(0, n, np);
    if (free_bytes <= base)
        return 0;
    return static_cast<long>((free_bytes - base) / (2 * dav_slice_len(n, np) * sizeof(double)));
}

} // namespace compop
