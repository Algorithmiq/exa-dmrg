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
//
// Usage: test_compop_block <fcidump> <fci_energy>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/matrix.hpp"
#include "compop/store/renorm_block.hpp"

using namespace compop;

namespace {
int failures = 0;
double max_abs_diff(const DenseMatrix& A, const DenseMatrix& B) {
    if (A.rows() != B.rows() || A.cols() != B.cols())
        return 1e9;
    double m = 0.0;
    for (std::size_t n = 0; n < A.data().size(); ++n)
        m = std::max(m, std::fabs(A.data()[n] - B.data()[n]));
    return m;
}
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
} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <fcidump> <fci_energy>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const double fci = std::atof(argv[2]);
    const int K = fd.norb;
    const Integrals ints{&fd};

    // Grow a block one site at a time; compare every elementary operator to the
    // explicit construction of the same orbital set.
    ExplicitBlock blk = build_explicit_block({0});
    for (int p = 1; p < K; ++p) {
        blk = grow_block(blk, p);
        std::vector<int> orbs(p + 1);
        for (int i = 0; i <= p; ++i)
            orbs[i] = i;
        const ExplicitBlock ref = build_explicit_block(orbs);
        double d = 0.0;
        for (int i = 0; i <= p; ++i)
            for (int s = 0; s < 2; ++s) {
                d = std::max(d, max_abs_diff(blk.des[i][s], ref.des[i][s]));
                d = std::max(d, max_abs_diff(blk.cre[i][s], ref.cre[i][s]));
            }
        std::printf("grow to %d orbitals: max|diff| vs explicit = %.2e\n", p + 1, d);
        if (d >= 1e-12)
            ++failures;
    }

    // Corollary: the recursively grown block's Hamiltonian reproduces FCI.
    const DenseMatrix H = block_hamiltonian(blk, ints);
    const DenseMatrix Hs = restrict_sector(H, K, fd.nelec, fd.ms2);
    const double e0 = smallest_eigenvalue(Hs) + fd.ecore;
    std::printf("grown-block H ground energy = %.10f  (FCI %.10f, dE = %.2e)\n", e0, fci, e0 - fci);
    if (std::fabs(e0 - fci) >= 1e-9)
        ++failures;

    if (failures == 0) {
        std::printf("test_compop_block: OK\n");
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
