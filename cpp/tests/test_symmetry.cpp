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

// The symmetry seam: the U1 rules reproduce the Abelian U(1) rules (and the dot table of
// blocksparse.hpp), the recoupling scalars are exactly 1, and under the SU2 rules the labels fuse
// by the Clebsch-Gordan triangle and a label counts a multiplet.

#include <cmath>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "compop/core/blocksparse.hpp" // kSiteQN — the U(1) dot table the rules must agree with
#include "compop/core/symmetry.hpp"
#include "compop/store/renorm_block.hpp" // op_sym

using namespace compop;
using Catch::Matchers::WithinAbs;

namespace {

bool same(const PairTerms& t, bool a, double a_mult, double b_mult, bool b_hc) {
    return t.a == a && t.a_mult == a_mult && t.b_mult == b_mult && t.b_hc == b_hc;
}

} // namespace

TEST_CASE("the triangle rule holds on doubled momenta with their parity") {
    CHECK(triangle(1, 1, 0));
    CHECK(triangle(1, 1, 2));
    CHECK(!triangle(1, 1, 1));
    CHECK(!triangle(1, 1, 4));
    CHECK(triangle(0, 0, 0));
    CHECK(triangle(3, 2, 1));
    CHECK(!triangle(3, 2, 0));
}

TEST_CASE("the U1 rules are the Abelian U(1) rules") {
    const SymmetryRules& r = symmetry_rules(SymMode::U1);
    CHECK(r.kind == SymMode::U1);

    // Fusion is addition, one label per pair, and a label stands for one state.
    CHECK((r.fuse(SZ(1, 1), SZ(1, -1)) == std::vector<SZ>{SZ(2, 0)}));
    CHECK((r.fuse(SZ(3, 1), SZ(2, 0)) == std::vector<SZ>{SZ(5, 1)}));
    CHECK(r.mult(SZ(0, 0)) == 1);
    CHECK(r.mult(SZ(7, 3)) == 1);

    // The dot: four Fock states, identical to the table the engine indexes.
    CHECK(r.n_dot_states == 4);
    for (int a = 0; a < 4; ++a) {
        CAPTURE(a);
        CHECK(r.dot_qn(a) == kSiteQN[a]);
        CHECK(r.dot_dim(a) == 1);
    }

    // A block exists iff bra == ket + the operator's exact (dN, d2Sz) shift — the rule
    // to_blocksparse implemented before the seam existed.
    for (int dn = -2; dn <= 2; ++dn)
        for (int dsz = -2; dsz <= 2; ++dsz) {
            const OpSym s{dn, dsz};
            for (int n = 0; n < 4; ++n)
                for (int sz = -2; sz <= 2; ++sz) {
                    CAPTURE(dn, dsz, n, sz);
                    const SZ ket(n, sz), bra(n + dn, sz + dsz);
                    CHECK(r.allows(s, bra, ket));
                    CHECK(!r.allows(s, SZ(bra.n + 1, bra.two_sz), ket));
                    CHECK(!r.allows(s, SZ(bra.n, bra.two_sz + 2), ket));
                }
        }

    // The U(1) operator families, spin by spin (alpha = 0, beta = 1).
    CHECK((op_sym(r, OpKind::A, 0, 0) == OpSymSet{OpSym{+2, +2}}));
    CHECK((op_sym(r, OpKind::A, 0, 1) == OpSymSet{OpSym{+2, 0}}));
    CHECK((op_sym(r, OpKind::B, 0, 1) == OpSymSet{OpSym{0, +2}}));
    CHECK((op_sym(r, OpKind::P, 1, 1) == OpSymSet{OpSym{-2, +2}}));
    CHECK((op_sym(r, OpKind::S, 1, 0) == OpSymSet{OpSym{-1, +1}}));
    CHECK((op_sym(r, OpKind::H, 0, 0) == OpSymSet{OpSym{0, 0}}));
    // Q carries two S_z shifts unless its two spins agree.
    CHECK(op_sym(r, OpKind::Q, 0, 0).size() == 1);
    CHECK(op_sym(r, OpKind::Q, 0, 1) == (OpSymSet{OpSym{0, 0}, OpSym{0, -2}}));
    // A set allows a block iff one of its members does.
    CHECK(r.allows(op_sym(r, OpKind::Q, 0, 1), SZ(2, 0), SZ(2, 0)));
    CHECK(r.allows(op_sym(r, OpKind::Q, 0, 1), SZ(2, -2), SZ(2, 0)));
    CHECK(!r.allows(op_sym(r, OpKind::Q, 0, 1), SZ(2, +2), SZ(2, 0)));
    CHECK((sym_cre(r, 0) == OpSymSet{OpSym{+1, +1}}));
    CHECK((sym_cre(r, 1) == OpSymSet{OpSym{+1, -1}}));

    // A coupled product is a plain product: every recoupling scalar is exactly one.
    CHECK(r.f1(1, 0, 1, 1, 0, 1, 0, 0, 0) == 1.0);
    CHECK(r.f2(1, 1, 1, 1, 0, 2) == 1.0);
    CHECK(r.f3(1, 1, 2, 1, 0, 1) == 1.0);
    CHECK(r.f4(0, 1, 0, 1, 1, 0) == 1.0);
    CHECK(r.c_adj(1, 0, 1) == 1.0);
}

TEST_CASE("under the SU2 rules labels fuse by the triangle and count a multiplet") {
    const SymmetryRules& r = symmetry_rules(SymMode::SU2);
    CHECK(r.kind == SymMode::SU2);

    // Fusion runs over the triangle in integer steps of S.
    CHECK(r.fuse(SZ(1, 1), SZ(1, 1)) == (std::vector<SZ>{SZ(2, 0), SZ(2, 2)}));
    CHECK((r.fuse(SZ(2, 0), SZ(1, 1)) == std::vector<SZ>{SZ(3, 1)}));
    CHECK(r.fuse(SZ(3, 1), SZ(1, 1)) == (std::vector<SZ>{SZ(4, 0), SZ(4, 2)}));
    CHECK(r.fuse(SZ(4, 2), SZ(2, 2)) == (std::vector<SZ>{SZ(6, 0), SZ(6, 2), SZ(6, 4)}));

    // A label is a multiplet of 2S+1 states.
    CHECK(r.mult(SZ(0, 0)) == 1);
    CHECK(r.mult(SZ(1, 1)) == 2);
    CHECK(r.mult(SZ(2, 2)) == 3);

    // The dot has three multiplets, the middle one two states wide.
    CHECK(r.n_dot_states == 3);
    CHECK(r.dot_qn(0) == SZ(0, 0));
    CHECK(r.dot_qn(1) == SZ(1, 1));
    CHECK(r.dot_qn(2) == SZ(2, 0));
    CHECK(r.dot_dim(0) == 1);
    CHECK(r.dot_dim(1) == 2);
    CHECK(r.dot_dim(2) == 1);

    // Selection: the particle number is exact, the spin obeys the triangle with the rank.
    const OpSym cre{+1, 1}; // a rank-1/2 tensor
    CHECK(r.allows(cre, SZ(1, 1), SZ(0, 0)));
    CHECK(r.allows(cre, SZ(2, 0), SZ(1, 1)));
    CHECK(r.allows(cre, SZ(2, 2), SZ(1, 1)));
    CHECK(!r.allows(cre, SZ(2, 4), SZ(1, 1))); // outside the triangle
    CHECK(!r.allows(cre, SZ(1, 1), SZ(1, 1))); // wrong particle number
    const OpSym scalar{0, 0};                  // a rank-0 tensor is sector-diagonal in S
    CHECK(r.allows(scalar, SZ(3, 1), SZ(3, 1)));
    CHECK(!r.allows(scalar, SZ(3, 3), SZ(3, 1)));
    const OpSym rank1{0, 2};
    CHECK(r.allows(rank1, SZ(3, 3), SZ(3, 1)));
    CHECK(r.allows(rank1, SZ(3, 1), SZ(3, 1)));
    CHECK(!r.allows(rank1, SZ(3, 5), SZ(3, 1)));
    // Half-integer and integer spin never mix (the parity half of the triangle rule).
    CHECK(!r.allows(rank1, SZ(3, 2), SZ(3, 1)));

    // In SU2 mode the recoupling scalars are not the identity; their values are gated against the
    // oracle in test_wigner. Here: the trivial couplings, and a zero outside the triangle.
    CHECK_THAT(r.f1(0, 0, 0, 0, 0, 0, 0, 0, 0), WithinAbs(1.0, 1e-14));
    CHECK_THAT(r.f2(0, 0, 0, 0, 0, 0), WithinAbs(1.0, 1e-14));
    CHECK_THAT(r.f4(0, 0, 0, 0, 0, 0), WithinAbs(1.0, 1e-14));
    CHECK_THAT(r.c_adj(0, 1, 1), WithinAbs(-std::sqrt(2.0), 1e-14)); // the phase (-1)^(S-S'+k), see c_adj.json
    CHECK(r.f1(0, 0, 0, 0, 0, 0, 0, 2, 0) == 0.0);
    CHECK(r.f2(0, 0, 0, 0, 0, 2) == 0.0);
    CHECK(r.f3(0, 1, 1, 1, 0, 2) == 0.0);
    CHECK(r.f4(0, 0, 2, 0, 0, 0) == 0.0);
    CHECK(r.c_adj(0, 2, 0) == 0.0);
}

// U1: spin orbitals at measured class costs. SU2: orbitals, both rank channels on one site,
// classes weighted by the bra sectors their A and B channels reach.
TEST_CASE("the pair owner map lays out its line by the symmetry") {
    const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
    CHECK(!u1.spin_adapted());
    CHECK(u1.pair_site(3, 1) == 7);
    CHECK(u1.pair_sites(5) == 10);
    CHECK(u1.pair_class(2, 4) == 0);
    CHECK(u1.pair_class(2, 5) == 1);
    CHECK(u1.pair_class(4, 4) == 2);
    CHECK((u1.pair_class_weights() == std::vector<double>{2.0, 1.0, 0.9}));
    CHECK(u1.s_key_weight() == 1.0);
    CHECK(!u1.diagonal_a(0));

    const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
    CHECK(su2.spin_adapted());
    CHECK(su2.pair_site(3, 0) == 3);
    CHECK(su2.pair_site(3, 2) == 3);
    CHECK(su2.pair_sites(5) == 5);
    CHECK(su2.pair_class(2, 4) == 0);
    CHECK(su2.pair_class(4, 4) == 1);
    // off-diagonal: A and B in rank 0 (1 sector each) and rank 1 (3 each); diagonal: no A^1
    CHECK((su2.pair_class_weights() == std::vector<double>{4.0, 2.5}));
    CHECK(su2.s_key_weight() == 2.0);
    CHECK(su2.diagonal_a(0));
    CHECK(!su2.diagonal_a(2));
}

// U1 sums the ordered pairs (A·P ×2 with its transpose, B·Q with its transpose off the diagonal);
// SU2 adds the transpose of every ordered pair.
TEST_CASE("a canonical two-index key has the terms of its symmetry") {
    const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
    CHECK(same(u1.pair_terms(2, 5, 1), true, 2.0, 1.0, true));
    CHECK(same(u1.pair_terms(4, 4, 0), false, 1.0, 1.0, false));
    CHECK(u1.s_env_sign() == -1.0);

    const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
    CHECK(same(su2.pair_terms(2, 5, 2), true, 2.0, 2.0, true));
    CHECK(same(su2.pair_terms(4, 4, 0), true, 1.0, 1.0, true));
    CHECK(same(su2.pair_terms(4, 4, 2), false, 1.0, 1.0, true));
    CHECK(su2.s_env_sign() == 1.0);
}
