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

// SU(2) forming recipes: the normal, complementary S / P' / Q' and Hamiltonian contributions of a grown
// block in spatial coupling order and the centre site's reduced dots.
#include "compop/algebra/dotblocks_internal.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include "compop/core/explicit_su2.hpp"
#include "compop/core/site_su2.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {
namespace {

// The recipes below are the spin-adapted ones; their labels are read under the SU(2) rules.
const SymmetryRules& su2_rules() {
    return symmetry_rules(SymMode::SU2);
}

DenseMatrix dense_dot(const ReducedOp& op) {
    // The three single-orbital sectors hold one multiplet each, in SymmetryRules::dot_qn order.
    const SymmetryRules& rules = su2_rules();
    const int nd = rules.n_dot_states;
    DenseMatrix d(nd, nd, 0.0);
    for (int a = 0; a < nd; ++a)
        for (int b = 0; b < nd; ++b)
            if (const DenseMatrix* m = op.block(rules.dot_qn(a), rules.dot_qn(b)))
                d(a, b) = (*m)(0, 0);
    return d;
}

int rank_of_family(int fam, const std::array<int, 4>& key) {
    switch (fam) {
        case recipe_code(Fam::Cre):
            return 1; // a†
        case recipe_code(Fam::S):
            return 1; // S
        case recipe_code(Fam::H):
            return 0; // H
        default:
            return key[2]; // A/B/P/Q: the key's rank slot
    }
}

} // namespace

const SU2Dots& su2_dots() {
    static const SU2Dots d = [] {
        const SymmetryRules& rules = su2_rules();
        const SiteSU2& s = site_su2();
        SU2Dots out;
        const int nd = rules.n_dot_states;
        out.I = DenseMatrix(nd, nd, 0.0);
        out.P = DenseMatrix(nd, nd, 0.0);
        for (int a = 0; a < nd; ++a) {
            out.I(a, a) = 1.0;
            out.P(a, a) = rules.dot_qn(a).is_odd() ? -1.0 : 1.0;
        }
        out.cre = dense_dot(s.cre);
        out.des = dense_dot(s.des);
        {
            // n is diagonal: its reduced product scales the bra row
            DenseMatrix n(nd, nd, 0.0);
            for (int a = 0; a < nd; ++a)
                n(a, a) = rules.dot_qn(a).n;
            out.ndes = matmul(n, out.des);
        }
        out.a0 = dense_dot(s.a0);
        {
            ReducedOp adj; // (~a ⊗ ~a)^0 = −adj([a† ⊗ a†]^0): transpose with c_adj, then the phase
            adj.two_k = 0;
            adj.dn = -2;
            for (const auto& [key, m] : s.a0.blocks) {
                DenseMatrix t = transpose(m);
                const double c = -rules.c_adj(key.second.two_sz, key.first.two_sz, 0);
                for (double& x : t.data())
                    x *= c;
                adj.blocks[{key.second, key.first}] = std::move(t);
            }
            out.aa0 = dense_dot(adj);
        }
        out.b0 = dense_dot(s.b0);
        out.b2 = dense_dot(s.b2);
        return out;
    }();
    return d;
}

void comp_normal_recipe_su2(const RenormBlock& X,
                            int p,
                            const BSBlock& bx,
                            bool sysSide,
                            std::vector<SContrib>& recipe,
                            std::vector<DenseMatrix>& dots,
                            bool with_pairs) {
    const SU2Dots& sd = su2_dots();
    const std::vector<int>& Sorb = X.e.orbs;
    // Dot registry: the recipe's `did` indexes `dots` (exact-value dedup, as the U(1) recipes).
    auto dotid = [&](const DenseMatrix& D) {
        for (int k = 0; k < static_cast<int>(dots.size()); ++k)
            if (dot_eq(dots[static_cast<std::size_t>(k)], D))
                return k;
        dots.push_back(D);
        return static_cast<int>(dots.size()) - 1;
    };
    // One contribution: weight w (a rank phase), transposed ⇒ the adjoint tensor of `src`, the JW
    // parity as PX on the block (sys) or folded into the dot (env), ranks (k_src, k_dot, k_out).
    auto rec = [&](int fam,
                   std::array<int, 4> key,
                   const BlockSparseOp& src,
                   int two_k_src,
                   const DenseMatrix& D,
                   int two_k_dot,
                   double w,
                   bool tr,
                   bool parBra,
                   bool parKet) {
        SContrib c{key, dotid(D), &src, w, tr, parBra, parKet, fam};
        c.two_k_src = two_k_src;
        c.two_k_dot = two_k_dot;
        c.two_k_out = rank_of_family(fam, key);
        recipe.push_back(c);
    };
    // The parity of the first spatial factor multiplies an odd operator of the second: sys → the
    // block is first (PX on the block side of the dot operator = parKet/parBra flags on the src
    // when the src is the identity... the U(1) recipes fold PX into the src for the dot-odd
    // terms), env → the dot is first (its (-1)^N goes into the dot matrix).
    const DenseMatrix creP = sysSide ? sd.cre : matmul(sd.P, sd.cre); // env: a†_p carries no parity of
    const DenseMatrix desP = sysSide ? sd.des : matmul(sd.P, sd.des); //      its own; a†_i (block, second)
    (void)creP;                                                       //      carries the dot's — see below
    (void)desP;

    // --- a†: block orbitals extended by the identity on the dot; the dot's own a†_p with the
    //         parity of the first factor when it is second (sys: a†_p is second → PX on the block).
    for (int i : Sorb)
        rec(recipe_code(Fam::Cre),
            {i, 0, 0, 0},
            bx.cre(loc(X, i), 0),
            1,
            sysSide ? sd.I : sd.P,
            0,
            1.0,
            false,
            false,
            false);
    if (sysSide)
        rec(recipe_code(Fam::Cre), {p, 0, 0, 0}, bx.PX, 0, sd.cre, 1, 1.0, false, false, false);
    else
        rec(recipe_code(Fam::Cre), {p, 0, 0, 0}, bx.IX, 0, sd.cre, 1, 1.0, false, false, false);

    if (!with_pairs)
        return;
    // --- A^k, B^k for canonical pairs i <= j over X.orbs ∪ {p}, in spatial coupling order.
    std::vector<int> orbs = Sorb;
    if (sysSide)
        orbs.push_back(p);
    else
        orbs.insert(orbs.begin(), p);
    for (int gi : orbs)
        for (int gj : orbs) {
            if (gi > gj)
                continue;
            const bool ip = gi == p, jp = gj == p;
            for (const int k : {0, 2}) {
                const double ph = (k / 2) & 1 ? -1.0 : 1.0; // (-1)^k: operator order reversed vs spatial
                const bool wantA = !(k == 2 && gi == gj);
                if (!ip && !jp) {
                    // both in X: lift by the identity on the dot
                    if (wantA)
                        rec(recipe_code(Fam::A),
                            {gi, gj, k, 0},
                            X.A.m.at({gi, gj, k, 0}),
                            k,
                            sd.I,
                            0,
                            1.0,
                            false,
                            false,
                            false);
                    rec(recipe_code(Fam::B),
                        {gi, gj, k, 0},
                        X.B.m.at({gi, gj, k, 0}),
                        k,
                        sd.I,
                        0,
                        1.0,
                        false,
                        false,
                        false);
                }
                else if (ip && jp) {
                    // both the dot: the site's own pair operators on the identity of X
                    if (k == 0)
                        rec(recipe_code(Fam::A), {gi, gj, 0, 0}, bx.IX, 0, sd.a0, 0, 1.0, false, false, false);
                    rec(recipe_code(Fam::B),
                        {gi, gj, k, 0},
                        bx.IX,
                        0,
                        k == 0 ? sd.b0 : sd.b2,
                        k,
                        1.0,
                        false,
                        false,
                        false);
                }
                else if (sysSide) {
                    // block first. jp: A_{i p} = [a†_i ⊗ a†_p]^k (operator order == spatial), the odd
                    // dot operator sees the block's parity: PX on the ket side of a†_i (the U(1)
                    // diag_mul_right(cre, PX) → parKet). B_{i p} = [a†_i ⊗ ~a_p]^k likewise.
                    // ip (gi = p < gj impossible on the sys side, p is the largest orbital).
                    if (wantA)
                        rec(recipe_code(Fam::A),
                            {gi, gj, k, 0},
                            bx.cre(loc(X, gi), 0),
                            1,
                            sd.cre,
                            1,
                            1.0,
                            false,
                            false,
                            true);
                    rec(recipe_code(Fam::B),
                        {gi, gj, k, 0},
                        bx.cre(loc(X, gi), 0),
                        1,
                        sd.des,
                        1,
                        1.0,
                        false,
                        false,
                        true);
                }
                else {
                    // env, dot first (ip: gi = p < gj). A_{p j} = [a†_p ⊗ a†_j]^k: the block a†_j is
                    // second → it carries the dot's parity, folded into the dot matrix (P · a†_p).
                    // B_{p j} = [a†_p ⊗ ~a_j]^k the same way.
                    if (wantA)
                        rec(recipe_code(Fam::A),
                            {gi, gj, k, 0},
                            bx.cre(loc(X, gj), 0),
                            1,
                            matmul(sd.cre, sd.P),
                            1,
                            1.0,
                            false,
                            false,
                            false);
                    rec(recipe_code(Fam::B),
                        {gi, gj, k, 0},
                        bx.des(loc(X, gj), 0),
                        1,
                        matmul(sd.cre, sd.P),
                        1,
                        1.0,
                        false,
                        false,
                        false);
                }
                (void)ph;
            }
        }
}

// The fitted rank-channel weights of the S recursion (tests/data/su2_ref/su2_recipe_coeffs.json). Index: term
// type as named there; [0]/[1] = the rank-0/rank-1 channel where the term has two.
namespace {
struct SRecipeWeights {
    double t2, t3[2], t4[2], t5, t6[2], t7;
};
const SRecipeWeights& s_weights(bool sysSide) {
    static const SRecipeWeights sys{2.0,
                                    {-1.0, -1.7320508075688772},
                                    {-1.0, -1.7320508075688772},
                                    2.0,
                                    {-1.0, 1.7320508075688772},
                                    -1.0};
    static const SRecipeWeights env{2.0,
                                    {-1.0, 1.7320508075688772},
                                    {-1.0, 1.7320508075688772},
                                    2.0,
                                    {-1.0, -1.7320508075688772},
                                    -1.0};
    return sysSide ? sys : env;
}
} // namespace

void comp_S_recipe_su2(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const std::vector<int>& externals,
                       const BSBlock& bx,
                       bool sysSide,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots) {
    const SU2Dots& sd = su2_dots();
    const SRecipeWeights& W = s_weights(sysSide);
    const std::vector<int>& Sorb = X.e.orbs;
    auto dotid = [&](const DenseMatrix& D) {
        for (int k = 0; k < static_cast<int>(dots.size()); ++k)
            if (dot_eq(dots[static_cast<std::size_t>(k)], D))
                return k;
        dots.push_back(D);
        return static_cast<int>(dots.size()) - 1;
    };
    // Parity rule: the first spatial factor's (-1)^N multiplies an odd operator of the second. sys
    // (X first): an odd dot operator → PX on X's ket, anchored to the stored matrix (a transposed
    // source carries it on its bra); env (p first): an odd X operator → the dot matrix times the
    // dot parity on its ket (D · P).
    auto rec = [&](int i,
                   const BlockSparseOp& src,
                   int k_src,
                   bool src_odd,
                   const DenseMatrix& D,
                   int k_dot,
                   bool dot_odd,
                   double w,
                   bool tr) {
        SContrib c{{i, 0, 0, 0}, 0, &src, w, tr, false, false, recipe_code(Fam::S)};
        DenseMatrix dot = D;
        if (sysSide && dot_odd) {
            c.parKet = true;
            c.parBra = false;
        }
        if (!sysSide && src_odd)
            dot = matmul(D, sd.P);
        c.did = dotid(dot);
        c.two_k_src = k_src;
        c.two_k_dot = k_dot;
        c.two_k_out = 1;
        recipe.push_back(c);
    };
    for (int i : externals) {
        // t0: X's own S'_i, extended by the identity on the dot
        rec(i, X.S.m.at({i, 0}), 1, true, sd.I, 0, false, 1.0, false);
        // t1: the site's own S'_i(p) = c_S (½ h_ip ~a_p + (ip|pp) n_p ~a_p) on the identity of X, its
        // integrals in the weights of two dots every key shares
        const double hip = ints.h(i, p), vippp = ints.v(i, p, p, p);
        if (hip != 0.0)
            rec(i, bx.IX, 0, false, sd.des, 1, true, SU2Coeffs::S * 0.5 * hip, false);
        if (vippp != 0.0)
            rec(i, bx.IX, 0, false, sd.ndes, 1, true, SU2Coeffs::S * vippp, false);
        // t2: j = p — Σ_kl (ip|kl) B⁰_kl(X) ⊗ ~a_p
        for (int k : Sorb)
            for (int l : Sorb) {
                const double v = ints.v(i, p, k, l);
                if (v == 0.0)
                    continue;
                const Fetched2 f = fetch_B(su2_rules(), X, {k, l, 0, 0});
                if (f.op)
                    rec(i, *f.op, 0, false, sd.des, 1, true, W.t2 * v * f.sign, f.tr);
            }
        for (const int h : {0, 2}) {
            const int hi = h / 2;
            // t3: k = p — Σ_jl (ij|pl) [(~a_l ⊗ ~a_j)^h ⊗ a†_p], (~a_l ⊗ ~a_j)^h = −adj(A^h_lj)
            for (int j : Sorb)
                for (int l : Sorb) {
                    if (h == 2 && l == j)
                        continue;
                    const double v = ints.v(i, j, p, l);
                    if (v == 0.0)
                        continue;
                    const Fetched2 f = fetch_A(su2_rules(), X, {l, j, h, 0});
                    if (f.op)
                        rec(i, *f.op, h, false, sd.cre, 1, true, -W.t3[hi] * v * f.sign, /*adjoint*/ true);
                }
            // t4: l = p — Σ_jk (ij|kp) B^h_kj(X) ⊗ ~a_p
            for (int j : Sorb)
                for (int k : Sorb) {
                    const double v = ints.v(i, j, k, p);
                    if (v == 0.0)
                        continue;
                    const Fetched2 f = fetch_B(su2_rules(), X, {k, j, h, 0});
                    if (f.op)
                        rec(i, *f.op, h, false, sd.des, 1, true, W.t4[hi] * v * f.sign, f.tr);
                }
            // t6: j = k = p — Σ_l (ip|pl) ~a_l(X) ⊗ B^h_pp
            for (int l : Sorb) {
                const double v = ints.v(i, p, p, l);
                if (v != 0.0)
                    rec(i, bx.des(loc(X, l), 0), 1, true, hi == 0 ? sd.b0 : sd.b2, h, false, W.t6[hi] * v, false);
            }
        }
        // t5: k = l = p — Σ_j (ij|pp) ~a_j(X) ⊗ n_p (= B⁰_pp)
        for (int j : Sorb) {
            const double v = ints.v(i, j, p, p);
            if (v != 0.0)
                rec(i, bx.des(loc(X, j), 0), 1, true, sd.b0, 0, false, W.t5 * v, false);
        }
        // t7: j = l = p — Σ_k (ip|kp) a†_k(X) ⊗ (~a_p ⊗ ~a_p)^0
        for (int k : Sorb) {
            const double v = ints.v(i, p, k, p);
            if (v != 0.0)
                rec(i, bx.cre(loc(X, k), 0), 1, true, sd.aa0, 0, false, W.t7 * v, false);
        }
    }
}

void comp_H_recipe_su2(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const BSBlock& bx,
                       bool sysSide,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots) {
    const SU2Dots& sd = su2_dots();
    const std::vector<int>& Sorb = X.e.orbs;
    auto dotid = [&](const DenseMatrix& D) {
        for (int k = 0; k < static_cast<int>(dots.size()); ++k)
            if (dot_eq(dots[static_cast<std::size_t>(k)], D))
                return k;
        dots.push_back(D);
        return static_cast<int>(dots.size()) - 1;
    };
    // One rank-0 term and, when asked, its literal transpose: the same source (transposed
    // plainly), the parity-included dot transposed, the parity flags unchanged (they anchor to
    // the ket side of the stored matrix, as every recipe's do; on the adjoint tensor that is the
    // effective operator's bra), the recoupling scalar of the untransposed labels (hc_pair).
    auto rec = [&](const BlockSparseOp& src,
                   int k_src,
                   bool src_odd,
                   const DenseMatrix& D,
                   int k_dot,
                   bool dot_odd,
                   double w,
                   bool tr,
                   bool with_partner) {
        SContrib c{{0, 0, 0, 0}, 0, &src, w, tr, false, false, recipe_code(Fam::H)};
        DenseMatrix dot = D;
        if (sysSide && dot_odd) {
            c.parKet = true;
            c.parBra = false;
        }
        if (!sysSide && src_odd)
            dot = matmul(D, sd.P);
        c.did = dotid(dot);
        c.two_k_src = k_src;
        c.two_k_dot = k_dot;
        c.two_k_out = 0;
        recipe.push_back(c);
        if (!with_partner)
            return;
        SContrib t = c; // same source and base flags: the transpose acts on the assembled term
        t.hc_pair = true;
        t.did = dotid(transpose(dot));
        recipe.push_back(t);
    };
    const ExplicitBlock dp = build_explicit_block({p});
    const SU2Basis basis1 = explicit_su2_basis(1);
    auto site_dot = [&](const std::map<int, DenseMatrix>& comps, int two_k, int dn) {
        return dense_dot(su2_reduce(basis1, comps, two_k, dn));
    };
    // H_X ⊗ 1 and 1 ⊗ h_p
    rec(bx.H(), 0, false, sd.I, 0, false, 1.0, false, false);
    rec(bx.IX,
        0,
        false,
        dense_dot(site_su2_hamiltonian(ints.h(p, p), ints.v(p, p, p, p))),
        0,
        false,
        1.0,
        false,
        false);
    // Σ_i [a†_i(X) ⊗ S'_i(p)]⁰ + transpose, S'_i(p) = c_S (½ h_ip ~a_p + (ip|pp) n_p ~a_p): the
    // integrals in the weights of two dots every i shares
    for (int i : Sorb) {
        const BlockSparseOp& cre = bx.cre(loc(X, i), 0);
        const double hip = ints.h(i, p), vippp = ints.v(i, p, p, p);
        if (hip != 0.0)
            rec(cre, 1, true, sd.des, 1, true, SU2Coeffs::S * 0.5 * hip, false, true);
        if (vippp != 0.0)
            rec(cre, 1, true, sd.ndes, 1, true, SU2Coeffs::S * vippp, false, true);
    }
    // [S'_p(X) ⊗ a†_p]⁰ + transpose
    rec(X.S.m.at({p, 0}), 1, true, sd.cre, 1, true, 1.0, false, true);
    // Σ_{ij ordered} Σ_k [A^k_ij ⊗ P'^k_ij(p)]⁰ + transpose, [B^k_ij ⊗ Q'^k_ij(p)]⁰ + transpose. On
    // the one site p every P'^k_ij(p) and Q'^k_ij(p) is a pair integral times one dot per family
    // and rank: the first dot of each is shared and the integrals go into the weights, so the pairs
    // of X make a few factors instead of one each. A dot off that line keeps its own.
    // (0 = P' / 1 = Q', 2k) → the shared dot
    std::map<std::array<int, 2>, DenseMatrix> line;
    auto on_line = [&line](int fam, int k, const DenseMatrix& D, double& w) -> const DenseMatrix& {
        const auto [it, fresh] = line.try_emplace({fam, k}, D);
        w = 1.0;
        if (fresh)
            return it->second;
        const std::vector<double>& d = D.data();
        const std::vector<double>& r = it->second.data();
        double dr = 0.0, rr = 0.0, dd = 0.0;
        for (std::size_t x = 0; x < d.size(); ++x) {
            dr += d[x] * r[x];
            rr += r[x] * r[x];
            dd += d[x] * d[x];
        }
        const double c = dr / rr;
        double res = 0.0;
        for (std::size_t x = 0; x < d.size(); ++x)
            res += (d[x] - c * r[x]) * (d[x] - c * r[x]);
        if (res > 1e-24 * dd)
            return D;
        w = c;
        return it->second;
    };
    for (int gi : Sorb)
        for (int gj : Sorb)
            for (const int k : {0, 2}) {
                if (!(k == 2 && gi == gj)) {
                    const Fetched2 fa = fetch_A(su2_rules(), X, {gi, gj, k, 0});
                    const std::map<int, DenseMatrix> P = comp_P_su2(dp, ints, gi, gj, k);
                    if (fa.op && !P.empty()) {
                        const DenseMatrix D = site_dot(P, k, -2);
                        double w = 1.0;
                        const DenseMatrix& S = on_line(0, k, D, w);
                        rec(*fa.op, k, false, S, k, false, fa.sign * w, fa.tr, true);
                    }
                }
                const Fetched2 fb = fetch_B(su2_rules(), X, {gi, gj, k, 0});
                const std::map<int, DenseMatrix> Q = comp_Q_su2(dp, ints, gi, gj, k);
                if (fb.op && !Q.empty()) {
                    const DenseMatrix D = site_dot(Q, k, 0);
                    double w = 1.0;
                    const DenseMatrix& S = on_line(1, k, D, w);
                    rec(*fb.op, k, false, S, k, false, fb.sign * w, fb.tr, true);
                }
            }
}

// The fitted weights of the P/Q recursion per side; [0]/[1] = rank 0 / rank 1. tA/tD (X's own and
// the site's own operator, identity-extended) are 1 for every rank.
namespace {
struct PQRecipeWeights {
    double pB[2], pC[2]; // P: (ip|jl) ~a_l ⊗ ~a_p, (il|jp) ~a_l ⊗ ~a_p
    double qB[2], qC[2]; // Q exchange: (il|pj) ~a_l ⊗ a†_p, (ip|lj) a†_l ⊗ ~a_p
    double qE, qF;       // Q Coulomb (rank 0): (ij|pl) ~a_l ⊗ a†_p, (ij|lp) a†_l ⊗ ~a_p
};
const PQRecipeWeights& pq_weights(bool sysSide) {
    static const PQRecipeWeights sys{{-0.5, 0.8660254037844386},
                                     {-0.5, -0.8660254037844386},
                                     {-0.5, -0.8660254037844386},
                                     {-0.5, 0.8660254037844386},
                                     1.0,
                                     1.0};
    static const PQRecipeWeights env{{-0.5, -0.8660254037844386},
                                     {-0.5, 0.8660254037844386},
                                     {-0.5, 0.8660254037844386},
                                     {-0.5, -0.8660254037844386},
                                     1.0,
                                     1.0};
    return sysSide ? sys : env;
}
} // namespace

std::array<double, 3> pq_leg_weights_su2(const Integrals& ints, int i, int j, int k, int l, int p, bool sysSide) {
    const PQRecipeWeights& W = pq_weights(sysSide);
    const int ki = k / 2;
    std::array<double, 3> w{};
    if (!(k == 2 && i == j)) // ~a_l(X) ⊗ ~a_p, two integral patterns
        w[0] = W.pB[ki] * ints.v(i, p, j, l) + W.pC[ki] * ints.v(i, l, j, p);
    // ~a_l(X) ⊗ a†_p : exchange (il|pj) and, at rank 0, Coulomb (ij|pl)
    w[1] = W.qB[ki] * ints.v(i, l, p, j) + (k == 0 ? W.qE * ints.v(i, j, p, l) : 0.0);
    // a†_l(X) ⊗ ~a_p : exchange (ip|lj) and, at rank 0, Coulomb (ij|lp)
    w[2] = W.qC[ki] * ints.v(i, p, l, j) + (k == 0 ? W.qF * ints.v(i, j, l, p) : 0.0);
    return w;
}

void comp_PQ_recipe_su2(const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const BSBlock& bx,
                        bool sysSide,
                        std::vector<SContrib>& recipe,
                        std::vector<DenseMatrix>& dots,
                        const OpStore<std::array<int, 4>>* P,
                        const OpStore<std::array<int, 4>>* Q,
                        bool one_leg) {
    const OpStore<std::array<int, 4>>& Ps = P ? *P : X.P;
    const OpStore<std::array<int, 4>>& Qs = Q ? *Q : X.Q;
    const SU2Dots& sd = su2_dots();
    const std::vector<int>& Sorb = X.e.orbs;
    auto dotid = [&](const DenseMatrix& D) {
        for (int k = 0; k < static_cast<int>(dots.size()); ++k)
            if (dot_eq(dots[static_cast<std::size_t>(k)], D))
                return k;
        dots.push_back(D);
        return static_cast<int>(dots.size()) - 1;
    };
    // The parity rule of the S recipe: an odd dot operator on the sys side puts PX on X's ket
    // (anchored to the stored matrix); an odd X operator on the env side multiplies the dot by its
    // parity on the ket.
    auto rec = [&](int fam,
                   std::array<int, 4> key,
                   const BlockSparseOp& src,
                   int k_src,
                   bool src_odd,
                   const DenseMatrix& D,
                   int k_dot,
                   bool dot_odd,
                   double w,
                   bool tr) {
        SContrib c{key, 0, &src, w, tr, false, false, fam};
        DenseMatrix dot = D;
        if (sysSide && dot_odd) {
            c.parKet = true;
            c.parBra = false;
        }
        if (!sysSide && src_odd)
            dot = matmul(D, sd.P);
        c.did = dotid(dot);
        c.two_k_src = k_src;
        c.two_k_dot = k_dot;
        c.two_k_out = key[2];
        recipe.push_back(c);
    };
    const ExplicitBlock dp = build_explicit_block({p});
    const SU2Basis basis1 = explicit_su2_basis(1);
    // X's own P'/Q': the formed or stored operators when there are any (borrowed as factors of their
    // own), otherwise their linear expansion in X's stored A^k / B^k (form_PQ_su2's relations,
    // contribution by contribution):
    //   P'^k_ij = c_A[k] · ½ Σ_kl (ik|jl) · (−adj(A^k_lk)),
    //   Q'^k_ij = Σ_kl [c_QX[k] (il|kj) + δ_k0 c_QC (−√2) (ij|kl)] · B^k_kl.
    const bool stored = !Ps.m.empty() || !Qs.m.empty();
    auto own_P = [&](const std::array<int, 4>& key, int i, int j, int k) {
        if (stored) {
            rec(recipe_code(Fam::P), key, Ps.m.at(key), k, false, sd.I, 0, false, 1.0, false);
            recipe.back().borrow = true;
            return;
        }
        const double cA = k == 0 ? SU2Coeffs::A0 : SU2Coeffs::A1;
        for (int kk : Sorb)
            for (int l : Sorb) {
                const double v = 0.5 * ints.v(i, kk, j, l);
                if (v == 0.0)
                    continue;
                const Fetched2 f = fetch_A(su2_rules(), X, {l, kk, k, 0});
                if (f.op)
                    rec(recipe_code(Fam::P), key, *f.op, k, false, sd.I, 0, false, -cA * v * f.sign, /*adjoint*/ true);
            }
    };
    auto own_Q = [&](const std::array<int, 4>& key, int i, int j, int k) {
        if (stored) {
            rec(recipe_code(Fam::Q), key, Qs.m.at(key), k, false, sd.I, 0, false, 1.0, false);
            recipe.back().borrow = true;
            return;
        }
        for (int kk : Sorb)
            for (int l : Sorb) {
                double w = (k == 0 ? SU2Coeffs::QX0 : SU2Coeffs::QX1) * ints.v(i, l, kk, j);
                if (k == 0)
                    w += SU2Coeffs::QC * -1.4142135623730951 * ints.v(i, j, kk, l);
                if (w == 0.0)
                    continue;
                const Fetched2 f = fetch_B(su2_rules(), X, {kk, l, k, 0});
                if (f.op)
                    rec(recipe_code(Fam::Q), key, *f.op, k, false, sd.I, 0, false, w * f.sign, f.tr);
            }
    };
    for (int i : externals)
        for (int j : externals) {
            if (i > j)
                continue; // base-only store (fetch2 regenerates the partner)
            for (const int k : {0, 2}) {
                if (!(k == 2 && i == j)) {
                    const std::array<int, 4> key{i, j, k, 0};
                    own_P(key, i, j, k); // X's own
                    const std::map<int, DenseMatrix> Pp = comp_P_su2(dp, ints, i, j, k);
                    if (!Pp.empty())
                        rec(recipe_code(Fam::P),
                            key,
                            bx.IX,
                            0,
                            false,
                            dense_dot(su2_reduce(basis1, Pp, k, -2)),
                            k,
                            false,
                            1.0,
                            false);
                    for (int l : Sorb) { // ~a_l(X) ⊗ ~a_p
                        if (one_leg)
                            break;
                        const double w = pq_leg_weights_su2(ints, i, j, k, l, p, sysSide)[0];
                        if (w != 0.0)
                            rec(recipe_code(Fam::P), key, bx.des(loc(X, l), 0), 1, true, sd.des, 1, true, w, false);
                    }
                }
                const std::array<int, 4> key{i, j, k, 0};
                own_Q(key, i, j, k); // X's own
                const std::map<int, DenseMatrix> Qp = comp_Q_su2(dp, ints, i, j, k);
                if (!Qp.empty())
                    rec(recipe_code(Fam::Q),
                        key,
                        bx.IX,
                        0,
                        false,
                        dense_dot(su2_reduce(basis1, Qp, k, 0)),
                        k,
                        false,
                        1.0,
                        false);
                for (int l : Sorb) {
                    if (one_leg)
                        break;
                    const std::array<double, 3> w = pq_leg_weights_su2(ints, i, j, k, l, p, sysSide);
                    if (w[1] != 0.0)
                        rec(recipe_code(Fam::Q), key, bx.des(loc(X, l), 0), 1, true, sd.cre, 1, true, w[1], false);
                    if (w[2] != 0.0)
                        rec(recipe_code(Fam::Q), key, bx.cre(loc(X, l), 0), 1, true, sd.des, 1, true, w[2], false);
                }
            }
        }
    // The one-leg factors, each on its own: the matvec moves the pair sums to the other half.
    if (one_leg)
        for (int l : Sorb)
            for (const int k : {0, 2}) {
                rec(kLegCode, {l, 0, k, 0}, bx.des(loc(X, l), 0), 1, true, sd.des, 1, true, 1.0, false);
                rec(kLegCode, {l, 1, k, 0}, bx.des(loc(X, l), 0), 1, true, sd.cre, 1, true, 1.0, false);
                rec(kLegCode, {l, 2, k, 0}, bx.cre(loc(X, l), 0), 1, true, sd.des, 1, true, 1.0, false);
            }
}

} // namespace compop
