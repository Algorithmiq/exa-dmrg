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

// Gate: the factorized complementary-operator Hamiltonian (NC partition,
// Block2 Eq. B5 / KY09 Eq. 13, spin-restricted SZ) must reconstruct the TRUE
// many-body Hamiltonian on an explicit L|R orbital split — validating the
// complementary operators (S,P,Q), the µ-enumeration and ALL fermion signs,
// with no renormalization involved.
//
// Usage: test_compop_factorized <fcidump>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/core/full_hamiltonian.hpp"
#include "compop/core/matrix.hpp"
#include "compop/store/renorm_block.hpp"

using namespace compop;

namespace {

// full[(l',r'),(l,r)] = OL(l',l) * OR(r',r) * sign, with the Jordan-Wigner sign
// (-1)^{N_L(l)} applied when OR has odd fermion parity (it commutes through the
// left-block ket). L is the most significant tensor factor.
DenseMatrix kron_parity(const DenseMatrix& OL, const DenseMatrix& OR, const std::vector<int>& NL, bool or_odd) {
    const int dl = OL.rows(), dr = OR.rows();
    DenseMatrix full(dl * dr, dl * dr, 0.0);
    for (int lp = 0; lp < dl; ++lp)
        for (int l = 0; l < dl; ++l) {
            const double a = OL(lp, l);
            if (a == 0.0)
                continue;
            const double sign = (or_odd && (NL[l] & 1)) ? -1.0 : 1.0;
            const double as = a * sign;
            for (int rp = 0; rp < dr; ++rp)
                for (int r = 0; r < dr; ++r)
                    full(lp * dr + rp, l * dr + r) += as * OR(rp, r);
        }
    return full;
}

DenseMatrix transpose_of(const DenseMatrix& A) {
    DenseMatrix T(A.cols(), A.rows(), 0.0);
    for (int i = 0; i < A.rows(); ++i)
        for (int j = 0; j < A.cols(); ++j)
            T(j, i) = A(i, j);
    return T;
}

void add(DenseMatrix& dst, const DenseMatrix& src) {
    for (std::size_t n = 0; n < dst.data().size(); ++n)
        dst.data()[n] += src.data()[n];
}

double max_abs_diff(const DenseMatrix& A, const DenseMatrix& B) {
    double m = 0.0;
    for (std::size_t n = 0; n < A.data().size(); ++n)
        m = std::max(m, std::fabs(A.data()[n] - B.data()[n]));
    return m;
}

} // namespace

// Assemble the factorized NC Hamiltonian for the given integrals and L|R split.
// `one_only` keeps only the 1-electron + S(½h) parts (diagnostic).
DenseMatrix assemble(const Integrals& ints,
                     const ExplicitBlock& L,
                     const ExplicitBlock& R,
                     const std::vector<int>& NL,
                     const std::vector<int>& Lorb,
                     const std::vector<int>& Rorb) {
    const int nL = L.nloc(), nR = R.nloc();
    DenseMatrix Iden_L(L.dim, L.dim, 0.0), Iden_R(R.dim, R.dim, 0.0);
    for (int i = 0; i < L.dim; ++i)
        Iden_L(i, i) = 1.0;
    for (int i = 0; i < R.dim; ++i)
        Iden_R(i, i) = 1.0;

    DenseMatrix Hf = kron_parity(block_hamiltonian(L, ints), Iden_R, NL, false);
    add(Hf, kron_parity(Iden_L, block_hamiltonian(R, ints), NL, false));

    for (int li = 0; li < nL; ++li)
        for (int s = 0; s < 2; ++s) {
            DenseMatrix T = kron_parity(L.cre[li][s], comp_S(R, ints, Lorb[li], s), NL, true);
            add(Hf, T);
            add(Hf, transpose_of(T));
        }
    for (int ri = 0; ri < nR; ++ri)
        for (int s = 0; s < 2; ++s) {
            // H-term is a†_i^R · S_i^L (R-operator written first); converting to the
            // L-first kron_parity convention costs (-1)^{p_R·p_L} = -1 (both odd).
            DenseMatrix U = kron_parity(comp_S(L, ints, Rorb[ri], s), R.cre[ri][s], NL, true);
            for (double& x : U.data())
                x = -x;
            add(Hf, U);
            add(Hf, transpose_of(U));
        }
    for (int i = 0; i < nL; ++i)
        for (int j = 0; j < nL; ++j)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const DenseMatrix A = matmul(L.cre[i][s], L.cre[j][t]);
                    DenseMatrix V = kron_parity(A, comp_P(R, ints, Lorb[i], Lorb[j], s, t), NL, false);
                    add(Hf, V);
                    add(Hf, transpose_of(V));
                    const DenseMatrix B = matmul(L.cre[i][s], L.des[j][t]);
                    DenseMatrix W = kron_parity(B, comp_Q(R, ints, Lorb[i], Lorb[j], s, t), NL, false);
                    add(Hf, W);
                }
    return Hf;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    FCIDUMP fd = read_fcidump(argv[1]);
    const int K = fd.norb;
    const int nL = K / 2; // split: L = {0..nL-1}, R = {nL..K-1}

    std::vector<int> Lorb(nL), Rorb(K - nL);
    for (int i = 0; i < nL; ++i)
        Lorb[i] = i;
    for (int i = 0; i < K - nL; ++i)
        Rorb[i] = nL + i;
    const ExplicitBlock L = build_explicit_block(Lorb);
    const ExplicitBlock R = build_explicit_block(Rorb);
    const std::vector<int> NL = block_particle_numbers(L);

    int failures = 0;

    // Diagnostic: 1-electron only (zero the two-electron integrals).
    {
        FCIDUMP fd1 = fd;
        for (double& v : fd1.h2e)
            v = 0.0;
        const Integrals i1{&fd1};
        const DenseMatrix Hf = assemble(i1, L, R, NL, Lorb, Rorb);
        const DenseMatrix Ht = build_full_hamiltonian(fd1);
        const double d = max_abs_diff(Hf, Ht);
        std::printf("[1e only] factorized vs true: max|diff| = %.3e\n", d);
        if (d >= 1e-10)
            ++failures;
    }

    // Full Hamiltonian.
    {
        const Integrals ints{&fd};
        const DenseMatrix Hf = assemble(ints, L, R, NL, Lorb, Rorb);
        const DenseMatrix Ht = build_full_hamiltonian(fd);
        const double d = max_abs_diff(Hf, Ht);
        std::printf("[full]    factorized NC H vs true H (K=%d, |L|=%d): max|diff| = %.3e\n", K, nL, d);
        if (d >= 1e-10)
            ++failures;
    }

    if (failures == 0) {
        std::printf("test_compop_factorized: OK\n");
        return 0;
    }
    std::printf("FAIL: factorized H does not match true H\n");
    return 1;
}
