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

#include <cmath>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "compop/core/fcidump.hpp"
#include "compop/core/full_hamiltonian.hpp"
#include "compop/core/matrix.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_support.hpp"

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

// Assemble the factorized NC Hamiltonian for the given integrals and L|R split.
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

} // namespace

TEST_CASE("the factorized Hamiltonian is the full one on an L|R split") {
    const char* name = GENERATE("h2_sto3g.fcidump", "h4_sto3g.fcidump");
    CAPTURE(name);
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file(name));
    const int K = fd.norb;
    const int nL = K / 2; // L = {0..nL-1}, R = {nL..K-1}

    std::vector<int> Lorb(nL), Rorb(K - nL);
    for (int i = 0; i < nL; ++i)
        Lorb[i] = i;
    for (int i = 0; i < K - nL; ++i)
        Rorb[i] = nL + i;
    const ExplicitBlock L = build_explicit_block(Lorb);
    const ExplicitBlock R = build_explicit_block(Rorb);
    const std::vector<int> NL = block_particle_numbers(L);

    SECTION("the one-electron part alone") {
        FCIDUMP fd1 = fd;
        for (double& v : fd1.h2e)
            v = 0.0;
        const Integrals i1{&fd1};
        CHECK(max_abs_diff(assemble(i1, L, R, NL, Lorb, Rorb), build_full_hamiltonian(fd1)) < 1e-10);
    }

    SECTION("the whole Hamiltonian") {
        const Integrals ints{&fd};
        CHECK(max_abs_diff(assemble(ints, L, R, NL, Lorb, Rorb), build_full_hamiltonian(fd)) < 1e-10);
    }
}
