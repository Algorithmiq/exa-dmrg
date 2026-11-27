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

#include <algorithm>
#include <cmath>

#include "compop/core/site.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {

DenseMatrix dadd(const DenseMatrix& a, const DenseMatrix& b) {
    DenseMatrix c(a.rows(), a.cols(), 0.0);
    for (std::size_t n = 0; n < c.data().size(); ++n)
        c.data()[n] = a.data()[n] + b.data()[n];
    return c;
}

// Anticommutator {A, B} = AB + BA.
DenseMatrix anticomm(const DenseMatrix& a, const DenseMatrix& b) {
    return dadd(matmul(a, b), matmul(b, a));
}

double max_abs(const DenseMatrix& a) {
    double m = 0.0;
    for (double x : a.data())
        m = std::max(m, std::fabs(x));
    return m;
}

double max_abs_diff(const DenseMatrix& a, const DenseMatrix& b) {
    double d = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
    return d;
}

} // namespace

int main() {
    const SiteOperators op = make_site_operators();

    // Basis: four 1-dim sectors.
    CHECK(op.basis.size() == 4);
    CHECK(op.basis.total_dim() == 4);
    CHECK(op.basis.find(SZ(2, 0)) == 3);

    // Quantum-number changes of the operators.
    CHECK(op.cre_up.delta_q() == SZ(1, 1));
    CHECK(op.cre_dn.delta_q() == SZ(1, -1));
    CHECK(op.des_up.delta_q() == SZ(-1, -1));
    CHECK(op.des_dn.delta_q() == SZ(-1, 1));

    const DenseMatrix I = op.identity.to_dense();
    const DenseMatrix cu = op.cre_up.to_dense();
    const DenseMatrix cd = op.cre_dn.to_dense();
    const DenseMatrix au = op.des_up.to_dense();
    const DenseMatrix ad = op.des_dn.to_dense();

    // Annihilation is the adjoint (transpose, real) of creation.
    CHECK_CLOSE(max_abs_diff(au, transpose(cu)), 0.0, 1e-12);
    CHECK_CLOSE(max_abs_diff(ad, transpose(cd)), 0.0, 1e-12);

    // Canonical fermion algebra on one site.
    CHECK_CLOSE(max_abs_diff(anticomm(au, cu), I), 0.0, 1e-12); // {a_up, a^d_up}=1
    CHECK_CLOSE(max_abs_diff(anticomm(ad, cd), I), 0.0, 1e-12); // {a_dn, a^d_dn}=1
    CHECK_CLOSE(max_abs(anticomm(au, cd)), 0.0, 1e-12);         // {a_up, a^d_dn}=0
    CHECK_CLOSE(max_abs(anticomm(au, ad)), 0.0, 1e-12);         // {a_up, a_dn}=0
    CHECK_CLOSE(max_abs(anticomm(cu, cd)), 0.0, 1e-12);         // {a^d_up,a^d_dn}=0
    CHECK_CLOSE(max_abs(matmul(au, au)), 0.0, 1e-12);           // a_up^2 = 0
    CHECK_CLOSE(max_abs(matmul(cu, cu)), 0.0, 1e-12);           // (a^d_up)^2 = 0

    // Number operators: n_s = a^dag_s a_s.
    CHECK_CLOSE(max_abs_diff(op.n_up.to_dense(), matmul(cu, au)), 0.0, 1e-12);
    CHECK_CLOSE(max_abs_diff(op.n_dn.to_dense(), matmul(cd, ad)), 0.0, 1e-12);

    // Parity (-1)^N: diagonal (1,-1,-1,1) and anticommutes with odd operators.
    const DenseMatrix P = op.parity.to_dense();
    CHECK_CLOSE(P(0, 0), 1.0, 1e-12);
    CHECK_CLOSE(P(1, 1), -1.0, 1e-12);
    CHECK_CLOSE(P(2, 2), -1.0, 1e-12);
    CHECK_CLOSE(P(3, 3), 1.0, 1e-12);
    CHECK_CLOSE(max_abs(anticomm(P, cu)), 0.0, 1e-12); // {P, a^d_up} = 0
    CHECK_CLOSE(max_abs(anticomm(P, ad)), 0.0, 1e-12); // {P, a_dn}   = 0

    return dmrg_test::summary();
}
