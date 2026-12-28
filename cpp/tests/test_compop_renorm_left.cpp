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

// Left growth: grow_renorm_left must, lossless, reproduce the explicit operators
// of the prepended block. Build a right block {1..K-1} by prepending orbitals and
// compare its elementary, complementary (S,P,Q) and Hamiltonian operators to the
// explicit construction. Validates the mirror renormalization recursion.
// H4/STO-3G.

#include <algorithm>
#include <cmath>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_run.hpp"
#include "test_support.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
} // namespace

namespace {
double mad(const DenseMatrix& A, const DenseMatrix& B) {
    if (A.rows() != B.rows() || A.cols() != B.cols())
        return 1e9;
    double m = 0.0;
    for (std::size_t n = 0; n < A.data().size(); ++n)
        m = std::max(m, std::fabs(A.data()[n] - B.data()[n]));
    return m;
}
int locb(const ExplicitBlock& B, int g) {
    for (int a = 0; a < B.nloc(); ++a)
        if (B.orbs[a] == g)
            return a;
    return -1;
}
} // namespace

TEST_CASE("the left growth reproduces the explicit operators of the prepended block") {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    const int K = fd.norb;
    const Integrals ints{&fd};

    auto complement = [&](int lo, int hi) {
        std::vector<int> v;
        for (int o = 0; o < K; ++o)
            if (o < lo || o > hi)
                v.push_back(o);
        return v;
    };

    RenormBlock R = init_renorm_block(u1, K - 1, ints, complement(K - 1, K - 1));
    for (int p = K - 2; p >= 1; --p) { // prepend p; stop at 1 so {0} stays external
        R = grow_renorm_left(test_run(), R, p, ints, complement(p, K - 1), DenseMatrix());
        const ExplicitBlock E = build_explicit_block(R.e.orbs);
        const std::vector<int> ext = complement(p, K - 1);
        double dE = 0.0, dS = 0.0, dP = 0.0, dQ = 0.0, dH = 0.0;
        // elementary
        for (int g : R.e.orbs)
            for (int s = 0; s < 2; ++s) {
                dE = std::max(dE, mad(R.desd(locb(R.e, g), s), E.des[locb(E, g)][s]));
                dE = std::max(dE, mad(R.cred(locb(R.e, g), s), E.cre[locb(E, g)][s]));
            }
        // complementary + H
        for (int i : ext)
            for (int s = 0; s < 2; ++s) {
                dS = std::max(dS, mad(R.S.at({i, s}), comp_S(E, ints, i, s)));
                for (int j : ext)
                    for (int t = 0; t < 2; ++t) {
                        // Base-only store: only the canonical half is stored.
                        if (i * 2 + s < j * 2 + t)
                            dP = std::max(dP, mad(R.P.at({i, j, s, t}), comp_P(E, ints, i, j, s, t)));
                        if (i * 2 + s <= j * 2 + t)
                            dQ = std::max(dQ, mad(R.Q.at({i, j, s, t}), comp_Q(E, ints, i, j, s, t)));
                    }
            }
        dH = mad(R.Hd(), block_hamiltonian(E, ints));
        CAPTURE(p, dE, dS, dP, dQ, dH);
        CHECK(dE < 1e-12);
        CHECK(dS < 1e-12);
        CHECK(dP < 1e-12);
        CHECK(dQ < 1e-12);
        CHECK(dH < 1e-12);
    }
}
