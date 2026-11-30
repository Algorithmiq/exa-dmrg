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

#include "compop/core/block_matrix.hpp"

namespace compop {

// The single-orbital physical basis: four states with quantum numbers (N, 2Sz),
// in this order:
//   index 0: |0>    (0,  0)   empty
//   index 1: |up>   (1, +1)
//   index 2: |dn>   (1, -1)
//   index 3: |updn> (2,  0)   doubly occupied
Basis site_basis();

// Local second-quantized operators on one orbital, as block-sparse matrices.
// Convention: |updn> = a^dag_up a^dag_dn |0>, modes ordered (up, dn). With this
// convention the on-site fermion algebra {a_s, a^dag_s'} = delta_{ss'} holds and
// the parity operator (-1)^N anticommutes with the odd (creation/annihilation)
// operators. Signs between sites (Jordan-Wigner strings) are applied by the
// callers through the parity operator.
struct SiteOperators {
    Basis basis;
    BlockMatrix identity; // I
    BlockMatrix cre_up;   // a^dag_up   (delta_q = (+1, +1))
    BlockMatrix cre_dn;   // a^dag_dn   (delta_q = (+1, -1))
    BlockMatrix des_up;   // a_up       (delta_q = (-1, -1))
    BlockMatrix des_dn;   // a_dn       (delta_q = (-1, +1))
    BlockMatrix parity;   // (-1)^N = diag(1, -1, -1, 1)
    BlockMatrix n_up;     // a^dag_up a_up
    BlockMatrix n_dn;     // a^dag_dn a_dn
};

// The site operators over site_basis(), built on every call.
SiteOperators make_site_operators();

} // namespace compop
