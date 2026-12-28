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

// Validate the explicit operator construction (Jordan-Wigner signs, integral
// routing, block Hamiltonian) against exact second quantization and FCI, without
// any renormalization / block-sparse machinery.

#include <algorithm>
#include <cmath>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "compop/core/fcidump.hpp"
#include "compop/core/full_hamiltonian.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/matrix.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_support.hpp"

using namespace compop;

namespace {

// C = A*B + B*A (anticommutator) for dense square matrices.
DenseMatrix anticomm(const DenseMatrix& A, const DenseMatrix& B) {
    DenseMatrix c = matmul(A, B);
    const DenseMatrix d = matmul(B, A);
    for (std::size_t n = 0; n < c.data().size(); ++n)
        c.data()[n] += d.data()[n];
    return c;
}

double max_abs_diff(const DenseMatrix& A, const DenseMatrix& B) {
    double m = 0.0;
    for (std::size_t n = 0; n < A.data().size(); ++n)
        m = std::max(m, std::fabs(A.data()[n] - B.data()[n]));
    return m;
}

bool is_identity(const DenseMatrix& A) {
    for (int i = 0; i < A.rows(); ++i)
        for (int j = 0; j < A.cols(); ++j)
            if (std::fabs(A(i, j) - (i == j ? 1.0 : 0.0)) > 1e-12)
                return false;
    return true;
}

bool is_zero(const DenseMatrix& A) {
    for (double x : A.data())
        if (std::fabs(x) > 1e-12)
            return false;
    return true;
}

// Restrict a full-space (4^K) operator to the (n_elec, two_sz) symmetry sector.
DenseMatrix restrict_sector(const DenseMatrix& H, int K, int n_elec, int two_sz) {
    static const int Nof[4] = {0, 1, 1, 2};
    static const int Szof[4] = {0, 1, -1, 0};
    const long dim = 1L << (2 * K);
    std::vector<int> idxs;
    for (long idx = 0; idx < dim; ++idx) {
        int N = 0, Sz = 0;
        for (int j = 0; j < K; ++j) {
            const int dd = static_cast<int>((idx >> (2 * (K - 1 - j))) & 3);
            N += Nof[dd];
            Sz += Szof[dd];
        }
        if (N == n_elec && Sz == two_sz)
            idxs.push_back(static_cast<int>(idx));
    }
    const int D = static_cast<int>(idxs.size());
    DenseMatrix Hs(D, D, 0.0);
    for (int a = 0; a < D; ++a)
        for (int b = 0; b < D; ++b)
            Hs(a, b) = H(idxs[a], idxs[b]);
    return Hs;
}

// The block Hamiltonian of the explicit block over all orbitals.
DenseMatrix block_hamiltonian_of(const FCIDUMP& fd) {
    const Integrals ints{&fd};
    std::vector<int> all(fd.norb);
    for (int i = 0; i < fd.norb; ++i)
        all[i] = i;
    return block_hamiltonian(build_explicit_block(all), ints);
}

} // namespace

TEST_CASE("the operators of a two-orbital block obey the fermion algebra") {
    const ExplicitBlock b = build_explicit_block({0, 1});
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    CAPTURE(i, j, s, t);
                    // {a_iσ, a†_jτ} = δ_ij δ_στ I
                    const DenseMatrix ac = anticomm(b.des[i][s], b.cre[j][t]);
                    if (i == j && s == t)
                        CHECK(is_identity(ac));
                    else
                        CHECK(is_zero(ac));
                    // {a_iσ, a_jτ} = 0
                    CHECK(is_zero(anticomm(b.des[i][s], b.des[j][t])));
                }
}

TEST_CASE("the block Hamiltonian equals build_full_hamiltonian") {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    const DenseMatrix Hq = block_hamiltonian_of(fd);
    const DenseMatrix Href = build_full_hamiltonian(fd);
    REQUIRE(Hq.data().size() == Href.data().size());
    const double dconsist = max_abs_diff(Hq, Href);
    CAPTURE(dconsist);
    CHECK(dconsist < 1e-12);
}

TEST_CASE("the ground energy of the block Hamiltonian in the target sector is FCI") {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    const DenseMatrix Hs = restrict_sector(block_hamiltonian_of(fd), fd.norb, fd.nelec, fd.ms2);
    const double e0 = smallest_eigenvalue(Hs) + fd.ecore;
    const double fci = exa_dmrg_test::fci_h4_sto3g;
    CAPTURE(e0, fci);
    CHECK(std::fabs(e0 - fci) < 1e-9);
}
