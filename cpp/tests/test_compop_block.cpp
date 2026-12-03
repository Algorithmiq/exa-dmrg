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

// Gate: the DMRG blocking recursion (grow_block: a_iσ^{L*}=a_iσ^L⊗I,
// a_pσ^{L*}=P^L⊗a_pσ) must, without truncation, reproduce the explicit operators of
// the combined block. Growing one site at a time over the whole lattice and
// comparing to build_explicit_block bit-for-bit validates the tensor-product +
// Jordan-Wigner-parity step that underlies operator renormalization. As a corollary
// the recursively grown block's Hamiltonian equals FCI.

#include <algorithm>
#include <cmath>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "compop/core/fcidump.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/matrix.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_support.hpp"

using namespace compop;

namespace {

double max_abs_diff(const DenseMatrix& A, const DenseMatrix& B) {
    if (A.rows() != B.rows() || A.cols() != B.cols())
        return 1e9;
    double m = 0.0;
    for (std::size_t n = 0; n < A.data().size(); ++n)
        m = std::max(m, std::fabs(A.data()[n] - B.data()[n]));
    return m;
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

std::vector<int> first_orbitals(int n) {
    std::vector<int> orbs(n);
    for (int i = 0; i < n; ++i)
        orbs[i] = i;
    return orbs;
}

} // namespace

TEST_CASE("a block grown site by site has the operators of the explicit block") {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    ExplicitBlock blk = build_explicit_block({0});
    for (int p = 1; p < fd.norb; ++p) {
        blk = grow_block(blk, p);
        const ExplicitBlock ref = build_explicit_block(first_orbitals(p + 1));
        double d = 0.0;
        for (int i = 0; i <= p; ++i)
            for (int s = 0; s < 2; ++s) {
                d = std::max(d, max_abs_diff(blk.des[i][s], ref.des[i][s]));
                d = std::max(d, max_abs_diff(blk.cre[i][s], ref.cre[i][s]));
            }
        INFO("grown to " << p + 1 << " orbitals: max|diff| vs explicit = " << d);
        CHECK(d < 1e-12);
    }
}

TEST_CASE("the Hamiltonian of the grown block has the FCI ground energy") {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    const Integrals ints{&fd};
    const int K = fd.norb;
    ExplicitBlock blk = build_explicit_block({0});
    for (int p = 1; p < K; ++p)
        blk = grow_block(blk, p);
    const DenseMatrix Hs = restrict_sector(block_hamiltonian(blk, ints), K, fd.nelec, fd.ms2);
    const double e0 = smallest_eigenvalue(Hs) + fd.ecore;
    const double fci = exa_dmrg_test::fci_h4_sto3g;
    CAPTURE(e0, fci);
    CHECK(std::fabs(e0 - fci) < 1e-9);
}
