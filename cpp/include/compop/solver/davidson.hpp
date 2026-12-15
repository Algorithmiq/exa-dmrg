// Copyright 2026 Algorithmiq
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <algorithm>

#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "compop/dist/distribution.hpp"

namespace compop {

class LinearOperator;
class VectorSpace;
struct VecWindows;

// Collective-safe device-Davidson bail-out: the device space throws this type only at points where
// all MPI ranks throw together (the resource votes at subspace setup), so the caller can fall back
// to the host loop in lockstep. Any other exception from the device loop is
// rank-local and must not be swallowed under MPI (the other ranks sit in collectives).
struct GpuDavidsonFallback : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The options of davidson and davidson_block.
struct DavidsonOptions {
    int max_it = 120;
    int maxdim = 8;            // the subspace cap (the space may hold fewer columns)
    double rtol = 1e-7;        // stop when the residual norm drops below
    bool diag_partial = false; // the diagonal is this rank's term share; the space completes it
    bool trace = false;        // one line per iteration on stderr
    int fit = -1;              // the subspace the ranks agreed on (< 0: the space fits itself)
    bool release_cd = false;   // with `fit`: the device space takes the cre/des region first
    int kcap = 0;              // the block solve's columns per operator apply (<= 0: the operator's max_cols)
    // The guess in and the solution out are this rank's row slices (the space's rows() per vector)
    // instead of whole vectors; the diagonal stays whole.
    bool sliced = false;
    // The diagonal by ranges (VectorSpace::load_diag_by) instead of a whole host vector, which is
    // then null.
    std::function<void(long, long, double*)> diag_range;
};

// The lowest eigenpair of op by Davidson iteration in the space: diag and psi are whole packed host
// vectors (the preconditioner diagonal, and the guess in and the converged vector out; a zero
// guess is seeded from the lowest diagonal entry); diag is null when the options give it by ranges. Per iteration one
// application of op, the k × k projection Vᵀ·W by one GEMM whose eigenproblem is solved on the host, the residual, the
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

// The k lowest eigenpairs of a block solve, in energy order.
struct DavidsonRoots {
    std::vector<double> energies;  // 1e18 for a root the problem does not hold
    std::vector<double> residuals; // the residual norms at the end
    // The Ritz value above the k lowest at the end (NaN when the subspace held only k vectors): an
    // upper bound of the next eigenvalue.
    double theta_next = std::numeric_limits<double>::quiet_NaN();
    int iterations = 0;
};

// The k lowest eigenpairs of op by block Davidson-Liu iteration in the space. diag: the whole
// packed diagonal; psi: k whole packed vectors back to back, the guesses in (a zero guess is
// seeded from the k lowest diagonal entries, root i from the i-th, each with its own small
// admixture) and the Ritz vectors out. Per iteration one block apply on the new columns, the
// projection Vᵀ·W by one GEMM and its eigenproblem on the host, the k Ritz vectors and residuals,
// the diagonal preconditioner per root, block classical Gram-Schmidt twice against V and the new
// block orthonormalized twice from the eigenvectors of its Gram matrix (SVQB; a dependent direction
// dropped on every rank alike). A root below rtol adds no new column but stays in the Rayleigh-Ritz problem; all
// below rtol stop. A full subspace restarts from the k Ritz vectors and the previous iteration's
// (orthogonalized), so the subspace needs at least 3k columns. Above one rank the sums over the
// rows are completed by small all-reduces whose authority decides, and every restart is voted.
DavidsonRoots davidson_block(LinearOperator& op,
                             VectorSpace& space,
                             const Distribution& dist,
                             const DavidsonOptions& o,
                             int k,
                             const double* diag,
                             double* psi);

// The device space of an n-vector problem: the subspace in device memory, its algebra by cuBLAS,
// the matvec's σ completed by a device reduce-scatter and the next input assembled by a device
// all-gather. Its fit clamps the subspace to the free device memory (all ranks agree on the
// minimum). Throws without a device.
std::unique_ptr<VectorSpace> make_device_space(long n, const Distribution& dist);
// The device space over the windows of a windowed matvec (VecWindows, above one rank): every vector
// is held as this rank's parts of the windows, and the operator gathers and completes the windows
// itself (LinearOperator::apply_parts_device), so the space holds no whole-length vector. Its
// interface keeps the row slices: guesses, solutions and the diagonal move between the slices and
// the parts by one all-to-all.
std::unique_ptr<VectorSpace> make_device_space(long n, const Distribution& dist, const VecWindows& windows);
// The host space of an n-vector problem: the same row slices in host memory, the projection and
// the combinations by BLAS GEMMs, σ completed by a host reduce-scatter and the next input
// assembled by a host all-gather. It holds any subspace it is asked for.
std::unique_ptr<VectorSpace> make_host_space(long n, const Distribution& dist);

// The device Davidson's hard minimum subspace: below this it falls back to the host (see the
// fit of the device space). The plan reserves VRAM for exactly this many Krylov
// vectors — the runtime clamp then grows the subspace opportunistically into whatever is
// really free, so the reserve needs no per-system tuning.
inline constexpr int kDavMinSubspace = 8;
// The minimum subspace of k roots: the restart keeps 2k columns and adds up to k.
inline int dav_min_subspace(int k) {
    return k <= 1 ? kDavMinSubspace : std::max(kDavMinSubspace, 3 * k);
}
// The columns V and W hold first: 8, or the minimum subspace of several roots.
inline int dav_first_cols(int maxdim, int k) {
    return std::min(maxdim, k <= 1 ? 8 : std::max(8, 3 * k));
}
// VRAM the device Davidson leaves untouched next to its subspace: library workspaces (cuBLAS,
// NCCL) and allocator granularity. The plan reserves it together with the minimum subspace, and
// the runtime fit subtracts it from the free VRAM — the two must agree, or the plan hands U/V a
// budget that the solve cannot live in.
constexpr std::size_t kDavVramMarginBytes = std::size_t{1} << 30;
// The device Davidson distributes its subspace by rows: every rank owns one contiguous slice of
// each vector, so the replicated V/W cost (2·dim·n per rank) becomes 2·dim·n/np. The packed
// length is padded up to a multiple of np — the tail entries are zero everywhere and drop out of
// every dot product — so all slices have equal length and the collectives take equal counts.
// Above one rank the solver additionally holds two full vectors: the matvec reads a whole input
// and writes a whole partial output. At one rank there is no slicing and no full pair (the
// Krylov columns are passed to the matvec directly).
inline std::size_t dav_slice_len(long n, int np) {
    return row_slice_len(n, np);
}
// With a windowed matvec (VecWindows) the rows of a rank are its parts of the windows (`parts`, the
// same on every rank) and the executor holds the windows instead of the whole-length pair. These
// are the rows of each vector, and the doubles of the whole-length pair of kcap columns.
inline std::size_t dav_rows(long n, int np, std::size_t parts) {
    return parts > 0 ? parts : dav_slice_len(n, np);
}
inline std::size_t dav_full(long n, int np, int kcap, std::size_t parts) {
    return np <= 1 || parts > 0
               ? std::size_t{0}
               : 2 * static_cast<std::size_t>(kcap) * dav_slice_len(n, np) * static_cast<std::size_t>(np);
}
// Working-set bytes of a `dim`-vector subspace of k roots: V+W slices, the 3k + 3 work vectors on
// the slice, the operator's whole input and output of kcap columns above one rank, and the library
// margin. The plan reserves this for the minimum subspace and the solver's fit rule inverts it —
// one formula, so a plan that promises residency always leaves the solve room to live in.
inline std::size_t dav_working_bytes(int dim, long n, int np, int k = 1, int kcap = 1, std::size_t parts = 0) {
    const std::size_t nl = dav_rows(n, np, parts);
    const std::size_t full = dav_full(n, np, kcap, parts);
    return ((2 * static_cast<std::size_t>(dim) + 3 * static_cast<std::size_t>(k) + 3) * nl + full) * sizeof(double)
           + kDavVramMarginBytes;
}
// What the device Davidson allocates at most for a subspace of `maxdim` columns and k roots: V and
// W slices, X, A·X and R of k columns and the diagonal, the coefficients and the projected matrix,
// and the operator's whole input and output of kcap columns above one rank.
inline std::size_t dav_device_bytes(int maxdim, long n, int np, int k = 1, int kcap = 1, std::size_t parts = 0) {
    const std::size_t nl = dav_rows(n, np, parts), d = static_cast<std::size_t>(maxdim);
    const std::size_t kk = static_cast<std::size_t>(k);
    const std::size_t full = dav_full(n, np, kcap, parts);
    return ((2 * d + 3 * kk + 1) * nl + d * kk + d * d + full) * sizeof(double);
}
// The most the device Davidson holds at once for a subspace of up to `maxdim` columns and k roots:
// the work vectors, the coefficients and the projected matrix, the whole input and output above one
// rank, and V and W while the last of their doublings from the first columns copies W into a
// buffer twice as large.
inline std::size_t dav_peak_bytes(int maxdim, long n, int np, int k = 1, int kcap = 1, std::size_t parts = 0) {
    const std::size_t nl = dav_rows(n, np, parts), d = static_cast<std::size_t>(maxdim);
    const std::size_t kk = static_cast<std::size_t>(k);
    const std::size_t full = dav_full(n, np, kcap, parts);
    std::size_t cap = static_cast<std::size_t>(dav_first_cols(maxdim, k)), vw = 2 * cap;
    while (cap < d) {
        const std::size_t next = cap * 2 < d ? cap * 2 : d;
        vw = std::max(vw, 2 * next + cap); // V grown, W old and new
        cap = next;
    }
    return (vw * nl + (3 * kk + 1) * nl + d * kk + d * d + full) * sizeof(double);
}
// Largest subspace dimension whose working set fits `free_bytes` (0 when even one does not).
inline long dav_fit_dim(std::size_t free_bytes, long n, int np, int k = 1, int kcap = 1, std::size_t parts = 0) {
    const std::size_t base = dav_working_bytes(0, n, np, k, kcap, parts);
    if (free_bytes <= base)
        return 0;
    return static_cast<long>((free_bytes - base) / (2 * dav_rows(n, np, parts) * sizeof(double)));
}

} // namespace compop
