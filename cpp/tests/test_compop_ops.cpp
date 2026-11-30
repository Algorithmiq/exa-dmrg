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
//
// Usage: test_compop_ops <h4.fcidump> <fci_energy>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/core/full_hamiltonian.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/matrix.hpp"
#include "compop/store/renorm_block.hpp"

using namespace compop;

namespace {

int failures = 0;
void check(bool ok, const std::string& msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg.c_str());
        ++failures;
    }
}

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

    // --- 1) Fermion algebra on a 2-orbital block (full Fock space) -----------
    {
        const ExplicitBlock b = build_explicit_block({0, 1});
        const DenseMatrix Id(b.dim, b.dim, 0.0); // template for size
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        // {a_iσ, a†_jτ} = δ_ij δ_στ I
                        const DenseMatrix ac = anticomm(b.des[i][s], b.cre[j][t]);
                        const bool want_id = (i == j && s == t);
                        check(want_id ? is_identity(ac) : is_zero(ac),
                              "{a,adag} canonical (i=" + std::to_string(i) + ",j=" + std::to_string(j)
                                  + ",s=" + std::to_string(s) + ",t=" + std::to_string(t) + ")");
                        // {a_iσ, a_jτ} = 0
                        check(is_zero(anticomm(b.des[i][s], b.des[j][t])), "{a,a}=0");
                    }
        std::printf("fermion algebra (2-orbital block): checked\n");
    }

    // --- 2) block Hamiltonian == build_full_hamiltonian (consistency) --------
    std::vector<int> all(K);
    for (int i = 0; i < K; ++i)
        all[i] = i;
    const ExplicitBlock full = build_explicit_block(all);
    const DenseMatrix Hq = block_hamiltonian(full, ints);
    const DenseMatrix Href = build_full_hamiltonian(fd);
    const double dconsist = max_abs_diff(Hq, Href);
    std::printf("block_hamiltonian vs build_full_hamiltonian: max|diff| = %.2e\n", dconsist);
    check(dconsist < 1e-12, "block_hamiltonian matches build_full_hamiltonian");

    // --- 3) ground-state energy in the target sector == FCI ------------------
    const DenseMatrix Hs = restrict_sector(Hq, K, fd.nelec, fd.ms2);
    const double e0 = smallest_eigenvalue(Hs) + fd.ecore;
    std::printf("compop block H ground energy = %.10f  (FCI %.10f, dE = %.2e)\n", e0, fci, e0 - fci);
    check(std::fabs(e0 - fci) < 1e-9, "compop block H ground energy == FCI");

    if (failures == 0)
        std::printf("test_compop_ops: OK\n");
    return failures == 0 ? 0 : 1;
}
