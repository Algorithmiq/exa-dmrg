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

#include <array>
#include <vector>

#include "compop/core/explicit_su2.hpp" // ReducedOp

namespace compop {

// The centre site in SU(2) mode: its three multiplets |0> (0,0), the doublet (1,1/2) and
// |updn> (2,0), and the reduced matrix elements of every operator family the engine stores on a
// single orbital. The table is built once by Wigner-Eckart extraction from the site's own
// second-quantized 4x4 matrices (build_explicit_block + su2_reduce), so the dot's conventions have
// no second source of truth; tests/data/su2_ref/dot_reduced.json is the gate.
struct SiteSU2 {
    // The three (N, 2S) sectors, one multiplet each, in SymmetryRules::dot_qn order.
    std::vector<SecRange> secs;
    ReducedOp cre; // a†_p        rank 1/2, dN = +1
    ReducedOp des; // ~a_p        rank 1/2, dN = -1
    ReducedOp a0;  // A^0_pp      rank 0,   dN = +2   (A^1_pp vanishes identically)
    ReducedOp b0;  // B^0_pp      rank 0,   dN = 0
    ReducedOp b2;  // B^1_pp      rank 1,   dN = 0
};

// The table, built on first use.
const SiteSU2& site_su2();

// The one-orbital Hamiltonian h_pp n_p + (pp|pp) n_{p,up} n_{p,dn} in reduced form (rank 0).
ReducedOp site_su2_hamiltonian(double h_pp, double v_pppp);

} // namespace compop
