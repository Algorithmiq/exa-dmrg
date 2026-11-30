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

#include <map>
#include <utility>
#include <vector>

#include "mpo/core/fcidump.hpp"
#include "mpo/core/matrix.hpp"
#include "mpo/core/quantum_number.hpp"

namespace mpo {

// One MPO site tensor: a (dl x dr) grid of physical operators, each a 4x4
// matrix (physical bra x ket, in site-basis order), stored sparsely by the
// (left bond, right bond) index pair. Zero blocks are simply absent.
struct MPOTensor {
    int dl = 1;
    int dr = 1;
    std::map<std::pair<int, int>, DenseMatrix> ops;
    // Optional quantum number per MPO bond index (sizes dl / dr when present).
    // Set for the QC/operator MPOs; enables block-sparse contraction (M3a).
    std::vector<SZ> left_q;
    std::vector<SZ> right_q;
};

struct MPO {
    std::vector<MPOTensor> tensors;
    int size() const { return static_cast<int>(tensors.size()); }
};

// MPO for a pure product operator: locals[s] is the 4x4 operator on site s.
// Result has all bond dimensions equal to 1.
MPO product_operator_mpo(const std::vector<DenseMatrix>& locals);

// Operator composition C = A * B (apply B, then A) as MPOs; bond dims multiply.
MPO mpo_multiply(const MPO& a, const MPO& b);

// Operator sum C = A + B as MPOs (direct sum on the bonds).
MPO mpo_add(const MPO& a, const MPO& b);

// Scale the whole operator by s.
void mpo_scale(MPO& m, double s);

// Contract the MPO to the full (4^K x 4^K) dense operator. Tiny systems only.
DenseMatrix mpo_to_dense(const MPO& m);

// Quantum-chemistry Hamiltonian MPO (electronic part; ecore NOT included), in
// SZ symmetry, built from the FCIDUMP integrals. Compact build via symbolic
// Fork/Merge bond labels (Keller-Reiher, arXiv:1510.02026, Sec. III.B): each
// elementary operator string is routed through the MPO and shared substrings
// are deduplicated exactly by label (no SVD), giving an O(K^2) bond dimension
// directly. QN-labeled bonds. Optionally followed by compress_mpo() to reach
// the minimal bond.
MPO build_qc_mpo(const FCIDUMP& fd);

// Largest bond dimension across the MPO.
int mpo_max_bond(const MPO& m);

// Lossless SVD compression of an MPO (left-to-right then right-to-left sweep,
// keeping all singular values above a relative cutoff). Reduces the bond
// dimension of build_qc_mpo() from ~K^4 to O(K^2) without changing the operator.
MPO compress_mpo(const MPO& m, double rel_cutoff = 1e-12);

// One-electron part of the QC Hamiltonian, sum_{pq,s} h_pq a^dag_{p,s} a_{q,s},
// as an analytic "fork" MPO (bond dimension 4*norb+2), built directly without
// term enumeration or SVD. Building block / verification step toward the full
// complementary-operator MPO. QN-labeled bonds.
MPO build_qc_h1_mpo(const FCIDUMP& fd);

// Optimal QC Hamiltonian MPO via the bipartite-graph / complementary-operator
// algorithm (Ren et al., arXiv:2006.02056; the Block2 bipartite method): at each
// bond a minimum vertex cover of the operator-term bipartite graph yields the
// optimal bond dimension and the complementary operators directly -- automatic,
// symbolic, exact (no SVD, no numerical error). Same operator as build_qc_mpo.
MPO build_qc_bipartite_mpo(const FCIDUMP& fd);

// Build a compact MPO for sum_t coeff_t * (product of elementary operators).
// Each operator is (site, kind) with kind: 0 = a^dag_up, 1 = a^dag_dn,
// 2 = a_up, 3 = a_dn. Jordan-Wigner strings are applied automatically. Used for
// the spin operators and the RDM/measurement operator strings.
MPO build_sum_of_strings(int norb, const std::vector<std::pair<double, std::vector<std::pair<int, int>>>>& terms);

} // namespace mpo
