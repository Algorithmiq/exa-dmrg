// The symmetry seam: in U1 mode every accessor reproduces the Abelian U(1) rules (and the dot
// table of blocksparse.hpp), the recoupling scalars are exactly 1,
// and in SU2 mode the labels fuse by the Clebsch-Gordan triangle, a label counts a multiplet, and
// the unimplemented paths throw instead of silently falling back.

#include <cmath>
#include <vector>

#include "compop/core/blocksparse.hpp" // kSiteQN — the U(1) dot table dot_qn() must agree with
#include "compop/core/symmetry.hpp"
#include "compop/store/renorm_block.hpp" // op_sym
#include "test_util.hpp"

using namespace compop;

namespace {

void u1_mode() {
    set_sym_mode(SymMode::U1);
    CHECK(sym_mode() == SymMode::U1);

    // Fusion is addition, one label per pair, and a label stands for one state.
    CHECK((fuse(SZ(1, 1), SZ(1, -1)) == std::vector<SZ>{SZ(2, 0)}));
    CHECK((fuse(SZ(3, 1), SZ(2, 0)) == std::vector<SZ>{SZ(5, 1)}));
    CHECK(mult(SZ(0, 0)) == 1);
    CHECK(mult(SZ(7, 3)) == 1);

    // The dot: four Fock states, identical to the table the engine indexes.
    CHECK(n_dot_states() == 4);
    for (int a = 0; a < 4; ++a) {
        CHECK(dot_qn(a) == kSiteQN[a]);
        CHECK(dot_dim(a) == 1);
    }

    // A block exists iff bra == ket + the operator's exact (dN, d2Sz) shift — the rule
    // to_blocksparse implemented before the seam existed.
    for (int dn = -2; dn <= 2; ++dn)
        for (int dsz = -2; dsz <= 2; ++dsz) {
            const OpSym s{dn, dsz};
            for (int n = 0; n < 4; ++n)
                for (int sz = -2; sz <= 2; ++sz) {
                    const SZ ket(n, sz), bra(n + dn, sz + dsz);
                    CHECK(sym_allows(s, bra, ket));
                    CHECK(!sym_allows(s, SZ(bra.n + 1, bra.two_sz), ket));
                    CHECK(!sym_allows(s, SZ(bra.n, bra.two_sz + 2), ket));
                }
        }

    // The U(1) operator families, spin by spin (alpha = 0, beta = 1).
    CHECK((op_sym(OpKind::A, 0, 0) == OpSymSet{OpSym{+2, +2}}));
    CHECK((op_sym(OpKind::A, 0, 1) == OpSymSet{OpSym{+2, 0}}));
    CHECK((op_sym(OpKind::B, 0, 1) == OpSymSet{OpSym{0, +2}}));
    CHECK((op_sym(OpKind::P, 1, 1) == OpSymSet{OpSym{-2, +2}}));
    CHECK((op_sym(OpKind::S, 1, 0) == OpSymSet{OpSym{-1, +1}}));
    CHECK((op_sym(OpKind::H, 0, 0) == OpSymSet{OpSym{0, 0}}));
    // Q carries two S_z shifts unless its two spins agree.
    CHECK(op_sym(OpKind::Q, 0, 0).size() == 1);
    CHECK(op_sym(OpKind::Q, 0, 1) == (OpSymSet{OpSym{0, 0}, OpSym{0, -2}}));
    // A set allows a block iff one of its members does.
    CHECK(sym_allows(op_sym(OpKind::Q, 0, 1), SZ(2, 0), SZ(2, 0)));
    CHECK(sym_allows(op_sym(OpKind::Q, 0, 1), SZ(2, -2), SZ(2, 0)));
    CHECK(!sym_allows(op_sym(OpKind::Q, 0, 1), SZ(2, +2), SZ(2, 0)));
    CHECK((sym_cre(0) == OpSymSet{OpSym{+1, +1}}));
    CHECK((sym_cre(1) == OpSymSet{OpSym{+1, -1}}));

    // A coupled product is a plain product: every recoupling scalar is exactly one.
    CHECK(f1(1, 0, 1, 1, 0, 1, 0, 0, 0) == 1.0);
    CHECK(f2(1, 1, 1, 1, 0, 2) == 1.0);
    CHECK(f3(1, 1, 2, 1, 0, 1) == 1.0);
    CHECK(f4(0, 1, 0, 1, 1, 0) == 1.0);
    CHECK(c_adj(1, 0, 1) == 1.0);
}

void su2_mode() {
    set_sym_mode(SymMode::SU2);
    CHECK(sym_mode() == SymMode::SU2);

    // Fusion runs over the triangle in integer steps of S.
    CHECK(fuse(SZ(1, 1), SZ(1, 1)) == (std::vector<SZ>{SZ(2, 0), SZ(2, 2)}));
    CHECK((fuse(SZ(2, 0), SZ(1, 1)) == std::vector<SZ>{SZ(3, 1)}));
    CHECK(fuse(SZ(3, 1), SZ(1, 1)) == (std::vector<SZ>{SZ(4, 0), SZ(4, 2)}));
    CHECK(fuse(SZ(4, 2), SZ(2, 2)) == (std::vector<SZ>{SZ(6, 0), SZ(6, 2), SZ(6, 4)}));

    // A label is a multiplet of 2S+1 states.
    CHECK(mult(SZ(0, 0)) == 1);
    CHECK(mult(SZ(1, 1)) == 2);
    CHECK(mult(SZ(2, 2)) == 3);

    // The dot has three multiplets, the middle one two states wide.
    CHECK(n_dot_states() == 3);
    CHECK(dot_qn(0) == SZ(0, 0));
    CHECK(dot_qn(1) == SZ(1, 1));
    CHECK(dot_qn(2) == SZ(2, 0));
    CHECK(dot_dim(0) == 1);
    CHECK(dot_dim(1) == 2);
    CHECK(dot_dim(2) == 1);

    // Selection: the particle number is exact, the spin obeys the triangle with the rank.
    const OpSym cre{+1, 1}; // a rank-1/2 tensor
    CHECK(sym_allows(cre, SZ(1, 1), SZ(0, 0)));
    CHECK(sym_allows(cre, SZ(2, 0), SZ(1, 1)));
    CHECK(sym_allows(cre, SZ(2, 2), SZ(1, 1)));
    CHECK(!sym_allows(cre, SZ(2, 4), SZ(1, 1))); // outside the triangle
    CHECK(!sym_allows(cre, SZ(1, 1), SZ(1, 1))); // wrong particle number
    const OpSym scalar{0, 0};                    // a rank-0 tensor is sector-diagonal in S
    CHECK(sym_allows(scalar, SZ(3, 1), SZ(3, 1)));
    CHECK(!sym_allows(scalar, SZ(3, 3), SZ(3, 1)));
    const OpSym rank1{0, 2};
    CHECK(sym_allows(rank1, SZ(3, 3), SZ(3, 1)));
    CHECK(sym_allows(rank1, SZ(3, 1), SZ(3, 1)));
    CHECK(!sym_allows(rank1, SZ(3, 5), SZ(3, 1)));
    // Half-integer and integer spin never mix (the parity half of the triangle rule).
    CHECK(!sym_allows(rank1, SZ(3, 2), SZ(3, 1)));

    // In SU2 mode the recoupling scalars are not the identity; their values are gated against the
    // oracle in test_wigner. Here: the trivial couplings, and a zero outside the triangle.
    CHECK_CLOSE(f1(0, 0, 0, 0, 0, 0, 0, 0, 0), 1.0, 1e-14);
    CHECK_CLOSE(f2(0, 0, 0, 0, 0, 0), 1.0, 1e-14);
    CHECK_CLOSE(f4(0, 0, 0, 0, 0, 0), 1.0, 1e-14);
    CHECK_CLOSE(c_adj(0, 1, 1), -std::sqrt(2.0), 1e-14); // the phase (-1)^(S-S'+k), see c_adj.json
    CHECK(f1(0, 0, 0, 0, 0, 0, 0, 2, 0) == 0.0);
    CHECK(f2(0, 0, 0, 0, 0, 2) == 0.0);
    CHECK(f3(0, 1, 1, 1, 0, 2) == 0.0);
    CHECK(f4(0, 0, 2, 0, 0, 0) == 0.0);
    CHECK(c_adj(0, 2, 0) == 0.0);

    set_sym_mode(SymMode::U1);
}

// The pair owner map's line: U1 spin orbitals at measured class costs; SU2 orbitals, both rank
// channels on one site, classes weighted by the bra sectors their A and B channels reach.
void pair_line() {
    const SymmetryRules& u1 = symmetry_rules();
    CHECK(!u1.spin_adapted());
    CHECK(u1.pair_site(3, 1) == 7 && u1.pair_sites(5) == 10);
    CHECK(u1.pair_class(2, 4) == 0 && u1.pair_class(2, 5) == 1 && u1.pair_class(4, 4) == 2);
    CHECK((u1.pair_class_weights() == std::vector<double>{2.0, 1.0, 0.9}));
    CHECK(u1.s_key_weight() == 1.0);
    CHECK(!u1.diagonal_a(0));

    const SymModeScope scope(SymMode::SU2);
    const SymmetryRules& su2 = symmetry_rules();
    CHECK(su2.spin_adapted());
    CHECK(su2.pair_site(3, 0) == 3 && su2.pair_site(3, 2) == 3 && su2.pair_sites(5) == 5);
    CHECK(su2.pair_class(2, 4) == 0 && su2.pair_class(4, 4) == 1);
    // off-diagonal: A and B in rank 0 (1 sector each) and rank 1 (3 each); diagonal: no A^1
    CHECK((su2.pair_class_weights() == std::vector<double>{4.0, 2.5}));
    CHECK(su2.s_key_weight() == 2.0);
    CHECK(su2.diagonal_a(0) && !su2.diagonal_a(2));
}

bool same(const PairTerms& t, bool a, double a_mult, double b_mult, bool b_hc) {
    return t.a == a && t.a_mult == a_mult && t.b_mult == b_mult && t.b_hc == b_hc;
}

// The terms of a canonical two-index key: U1 sums the ordered pairs (A·P ×2 with its transpose,
// B·Q with its transpose off the diagonal); SU2 adds the transpose of every ordered pair.
void pair_terms() {
    const SymmetryRules& u1 = symmetry_rules();
    CHECK(same(u1.pair_terms(2, 5, 1), true, 2.0, 1.0, true));
    CHECK(same(u1.pair_terms(4, 4, 0), false, 1.0, 1.0, false));
    CHECK(u1.s_env_sign() == -1.0);

    const SymModeScope scope(SymMode::SU2);
    const SymmetryRules& su2 = symmetry_rules();
    CHECK(same(su2.pair_terms(2, 5, 2), true, 2.0, 2.0, true));
    CHECK(same(su2.pair_terms(4, 4, 0), true, 1.0, 1.0, true));
    CHECK(same(su2.pair_terms(4, 4, 2), false, 1.0, 1.0, true));
    CHECK(su2.s_env_sign() == 1.0);
}

} // namespace

int main() {
    // The triangle rule itself (doubled momenta, parity included).
    CHECK(triangle(1, 1, 0));
    CHECK(triangle(1, 1, 2));
    CHECK(!triangle(1, 1, 1));
    CHECK(!triangle(1, 1, 4));
    CHECK(triangle(0, 0, 0));
    CHECK(triangle(3, 2, 1));
    CHECK(!triangle(3, 2, 0));

    u1_mode();
    su2_mode();
    pair_line();
    pair_terms();
    // The mode is process-global and must be back where it started.
    CHECK(sym_mode() == SymMode::U1);
    return dmrg_test::summary();
}
