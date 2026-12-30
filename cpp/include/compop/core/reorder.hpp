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

// Orbital reordering: the chain order a run uses, and moving orbital-indexed data between the
// caller's orbital order and the chain's site order. Chain site k holds orbital order[k].
#pragma once

#include <string>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/util/export.hpp"

namespace compop {

// How the chain order is chosen:
//   Off        the integrals' own order
//   Fiedler    the Fiedler order of the exchange interaction matrix of the integrals
//   FiedlerMi  the Fiedler order of the mutual information of a probe solve
//   Explicit   a given permutation
enum class ReorderMode { Off, Fiedler, FiedlerMi, Explicit };

// "off", "fiedler" or "fiedler-mi"; anything else throws std::invalid_argument.
COMPOP_API ReorderMode reorder_mode_from_name(const std::string& name);
// "off", "fiedler", "fiedler-mi" or "explicit".
COMPOP_API const char* reorder_mode_name(ReorderMode m);

// The chain order a session is asked for, and the probe of FiedlerMi.
struct ReorderOptions {
    ReorderMode mode = ReorderMode::Off;
    std::vector<int> order; // Explicit: site k holds orbital order[k]
    // The FiedlerMi probe: its bond dimension (0 = max(16, max_bond / 8); never above the run's
    // max_bond), sweep budget and e_conv. Warm-up and noise are the run's.
    int probe_bond = 0;
    int probe_sweeps = 8;
    double probe_e_conv = 1e-5;
};

// The probe bond dimension for a run at max_bond.
int reorder_probe_bond(const ReorderOptions& r, int max_bond);

// K_pq = |h_pq|·1e-7 + |(pq|qp)|, norb×norb row-major. Unrestricted integrals are reduced to
// h_a + h_b and g_aa + 2·g_ab + g_bb first. The 1e-7 term separates pairs whose exchange vanishes.
COMPOP_API std::vector<double> exchange_interaction_matrix(const FCIDUMP& fd);

// Relative tolerance of the sign choice in canonical_fiedler_sign.
inline constexpr double kFiedlerSignTol = 1e-10;

// Fixes the sign of a Fiedler vector f so the chain runs along the input order: f is negated when
// s = Σ_i (i − (n−1)/2)·f_i < 0. When |s| ≤ kFiedlerSignTol·Σ_i |i − (n−1)/2|·|f_i|, the
// largest-magnitude component is made positive instead (the lowest index among those within
// kFiedlerSignTol of the largest).
void canonical_fiedler_sign(std::vector<double>& f);

// Relative tolerance under which two Fiedler components are tied, as a fraction of max_i |f_i|.
inline constexpr double kFiedlerTieTol = 1e-10;

// The indices 0..n-1 sorted by f, with ties broken by index. After the sort, a group starts at
// its first component a and takes the next ones while f_i − a ≤ kFiedlerTieTol·max_j |f_j|; each
// group is in ascending index. Measuring from a, not from the previous component, keeps a group
// narrower than the tolerance. A zero f gives the identity. f must be finite, which fiedler_order
// guarantees.
std::vector<int> order_by_fiedler_vector(const std::vector<double>& f);

// Relative spectral gap, as a fraction of ||L||, under which fiedler_order warns that the Fiedler
// vector is degenerate.
inline constexpr double kFiedlerGapTol = 1e-4;

// The indices 0..n-1 sorted by the Fiedler vector, the eigenvector of the second-smallest
// eigenvalue of the Laplacian L = diag(Σ_q I_pq) − I of the n×n interaction matrix I (row-major),
// with its sign fixed by canonical_fiedler_sign and its ties broken by order_by_fiedler_vector.
// The vector is numpy.linalg.eigh(L)[1][:, 1]: the same row sums, LAPACK dsyevd on the lower
// triangle. Components that two LAPACK builds tell apart only by roundoff are tied, so the order
// does not depend on the build. When (λ2 − λ1)/||L|| or, for n ≥ 3, (λ3 − λ2)/||L|| is below
// kFiedlerGapTol, with ||L|| = max(|λ1|, |λn|), the Fiedler vector is degenerate and LAPACK picks
// it: a warning goes to stderr and the order is computed all the same. A zero matrix gives no
// warning. On `fiedler-mi`, the mutual information of the probe separates equivalent orbitals by
// about 1e-10 to 1e-8 (N₂/6-31G CAS(10,8) at 2.4 Å), above the tie tolerance, so the order can
// still differ from build to build; see #177.
COMPOP_API std::vector<int> fiedler_order(const std::vector<double>& interaction, int n);

// Throws std::invalid_argument unless `order` is a permutation of 0..n-1.
void check_order(const std::vector<int>& order, int n);

// The integrals with orbital order[k] moved to index k, on every block and axis.
void permute_orbitals(FCIDUMP& fd, const std::vector<int>& order);

// An array indexed by chain site, with `ndim` orbital axes of `width` entries per orbital (2 for
// spin orbitals, index p·2+s), moved in place to the orbital order. An empty order is the
// identity.
void to_orbital_order(std::vector<double>& x, const std::vector<int>& order, int ndim, int width = 1);

} // namespace compop
