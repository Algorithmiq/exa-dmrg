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

#include "compop/core/site.hpp"

namespace compop {

Basis site_basis() {
    Basis b;
    b.add(SZ(0, 0), 1);  // |0>
    b.add(SZ(1, 1), 1);  // |up>
    b.add(SZ(1, -1), 1); // |dn>
    b.add(SZ(2, 0), 1);  // |updn>
    return b;
}

SiteOperators make_site_operators() {
    const Basis b = site_basis();
    SiteOperators op;
    op.basis = b;

    // Identity.
    op.identity = BlockMatrix(b, b, SZ(0, 0));
    for (int i = 0; i < b.size(); ++i)
        op.identity.block(i, i)(0, 0) = 1.0;

    // Parity (-1)^N = diag(1, -1, -1, 1).
    op.parity = BlockMatrix(b, b, SZ(0, 0));
    op.parity.block_for(SZ(0, 0), SZ(0, 0))(0, 0) = 1.0;
    op.parity.block_for(SZ(1, 1), SZ(1, 1))(0, 0) = -1.0;
    op.parity.block_for(SZ(1, -1), SZ(1, -1))(0, 0) = -1.0;
    op.parity.block_for(SZ(2, 0), SZ(2, 0))(0, 0) = 1.0;

    // a^dag_up: |0> -> |up>, |dn> -> |updn>.
    op.cre_up = BlockMatrix(b, b, SZ(1, 1));
    op.cre_up.block_for(SZ(1, 1), SZ(0, 0))(0, 0) = 1.0;
    op.cre_up.block_for(SZ(2, 0), SZ(1, -1))(0, 0) = 1.0;

    // a^dag_dn: |0> -> |dn>, |up> -> -|updn> (sign from reordering past a^dag_up).
    op.cre_dn = BlockMatrix(b, b, SZ(1, -1));
    op.cre_dn.block_for(SZ(1, -1), SZ(0, 0))(0, 0) = 1.0;
    op.cre_dn.block_for(SZ(2, 0), SZ(1, 1))(0, 0) = -1.0;

    // a_up = (a^dag_up)^dagger: |up> -> |0>, |updn> -> |dn>.
    op.des_up = BlockMatrix(b, b, SZ(-1, -1));
    op.des_up.block_for(SZ(0, 0), SZ(1, 1))(0, 0) = 1.0;
    op.des_up.block_for(SZ(1, -1), SZ(2, 0))(0, 0) = 1.0;

    // a_dn = (a^dag_dn)^dagger: |dn> -> |0>, |updn> -> -|up>.
    op.des_dn = BlockMatrix(b, b, SZ(-1, 1));
    op.des_dn.block_for(SZ(0, 0), SZ(1, -1))(0, 0) = 1.0;
    op.des_dn.block_for(SZ(1, 1), SZ(2, 0))(0, 0) = -1.0;

    // Number operators.
    op.n_up = BlockMatrix(b, b, SZ(0, 0));
    op.n_up.block_for(SZ(1, 1), SZ(1, 1))(0, 0) = 1.0;
    op.n_up.block_for(SZ(2, 0), SZ(2, 0))(0, 0) = 1.0;

    op.n_dn = BlockMatrix(b, b, SZ(0, 0));
    op.n_dn.block_for(SZ(1, -1), SZ(1, -1))(0, 0) = 1.0;
    op.n_dn.block_for(SZ(2, 0), SZ(2, 0))(0, 0) = 1.0;

    return op;
}

} // namespace compop
