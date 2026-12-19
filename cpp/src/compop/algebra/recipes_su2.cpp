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
#include <exception>
#include <iterator>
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
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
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

namespace {

// The S' recipe of comp_S_recipe_su2; with groups the A/B cross terms (t2, t3, t4) go there in class
// form instead of the recipe.
void s_recipe_su2(const RenormBlock& X,
                  int p,
                  const Integrals& ints,
                  const std::vector<int>& externals,
                  const BSBlock& bx,
                  bool sysSide,
                  std::vector<SContrib>& recipe,
                  std::vector<DenseMatrix>& dots,
                  std::vector<SGroup>* groups) {
    const SU2Dots& sd = su2_dots();
    const SRecipeWeights& W = s_weights(sysSide);
    const std::vector<int>& Sorb = X.e.orbs;
    // The recipe's dots, coded by matrix and whether the dot parity multiplies its ket (env, odd
    // source); the codes become dot ids in order of first appearance, as one pass would assign them.
    const DenseMatrix* const table[] = {&sd.I, &sd.des, &sd.ndes, &sd.cre, &sd.b0, &sd.b2, &sd.aa0};
    constexpr int kDots = 7;
    enum : int { dI, dDes, dNdes, dCre, dB0, dB2, dAa0 };
    // Parity rule: the first spatial factor's (-1)^N multiplies an odd operator of the second. sys
    // (X first): an odd dot operator → PX on X's ket, anchored to the stored matrix (a transposed
    // source carries it on its bra); env (p first): an odd X operator → the dot matrix times the
    // dot parity on its ket (D · P).
    auto rec = [&](std::vector<SContrib>& out,
                   int i,
                   const BlockSparseOp& src,
                   int k_src,
                   bool src_odd,
                   int dot,
                   int k_dot,
                   bool dot_odd,
                   double w,
                   bool tr) {
        SContrib c{{i, 0, 0, 0}, 0, &src, w, tr, false, false, recipe_code(Fam::S)};
        if (sysSide && dot_odd) {
            c.parKet = true;
            c.parBra = false;
        }
        c.did = dot + (!sysSide && src_odd ? kDots : 0);
        c.two_k_src = k_src;
        c.two_k_dot = k_dot;
        c.two_k_out = 1;
        out.push_back(c);
    };
    // Class form: the canonical pairs (a <= b) of X's orbitals, ascending, are the members of every
    // group; the groups are B^0 (plain, partner), B^2 (plain, partner), A^0 and A^2 (adjoint).
    std::vector<int> so(Sorb.begin(), Sorb.end());
    std::sort(so.begin(), so.end());
    const int n = static_cast<int>(so.size());
    std::vector<int> pos(so.empty() ? 0 : static_cast<std::size_t>(so.back() + 1), -1);
    for (int a = 0; a < n; ++a)
        pos[static_cast<std::size_t>(so[static_cast<std::size_t>(a)])] = a;
    const std::size_t nmem = static_cast<std::size_t>(n) * static_cast<std::size_t>(n + 1) / 2;
    // the member index of the pair (x, y); swapped: the stored operator is the pair's partner (x > y)
    auto member = [&](int x, int y, bool& swapped) {
        std::size_t a = static_cast<std::size_t>(pos[static_cast<std::size_t>(x)]);
        std::size_t b = static_cast<std::size_t>(pos[static_cast<std::size_t>(y)]);
        swapped = a > b;
        if (swapped)
            std::swap(a, b);
        return a * static_cast<std::size_t>(n) - a * (a - 1) / 2 + (b - a);
    };
    enum : int { gB0, gB0t, gB2, gB2t, gA0, gA2, kGroups };
    if (groups) {
        groups->assign(kGroups, SGroup());
        for (int g = 0; g < kGroups; ++g) {
            SGroup& G = (*groups)[static_cast<std::size_t>(g)];
            const bool b = g < gA0;
            const int h = g == gB2 || g == gB2t || g == gA2 ? 2 : 0;
            G.kind = b ? OpKind::B : OpKind::A;
            G.s = h;
            G.t = 0;
            G.did = b ? dDes : dCre;
            G.tr = b ? (g == gB0t || g == gB2t) : true;
            G.parKet = sysSide;
            G.family = recipe_code(Fam::S);
            G.two_k_src = h;
            G.two_k_dot = 1;
            G.two_k_out = 1;
            G.members.reserve(nmem);
            for (int a = 0; a < n; ++a)
                for (int c = a; c < n; ++c)
                    G.members.push_back({so[static_cast<std::size_t>(a)], so[static_cast<std::size_t>(c)], h, 0});
            for (const int i : externals)
                G.keys.push_back({i, 0, 0, 0});
            G.W.assign(nmem * externals.size(), 0.0);
        }
    }
    std::vector<const BlockSparseOp*> own(externals.size());
    for (std::size_t e = 0; e < externals.size(); ++e)
        own[e] = &X.S.m.at({externals[e], 0});
    // One chunk per external, on the threads; the chunks are appended in order. In class form each
    // external writes its own column of the groups.
    std::vector<std::vector<SContrib>> per(externals.size());
    std::exception_ptr err;
#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t e = 0; e < externals.size(); ++e) {
        try {
            const int i = externals[e];
            std::vector<SContrib>& out = per[e];
            auto col = [&](int g) { return (*groups)[static_cast<std::size_t>(g)].W.data() + e * nmem; };
            // t0: X's own S'_i, extended by the identity on the dot
            rec(out, i, *own[e], 1, true, dI, 0, false, 1.0, false);
            // t1: the site's own S'_i(p) = c_S (½ h_ip ~a_p + (ip|pp) n_p ~a_p) on the identity of X, its
            // integrals in the weights of two dots every key shares
            const double hip = ints.h(i, p), vippp = ints.v(i, p, p, p);
            if (hip != 0.0)
                rec(out, i, bx.IX, 0, false, dDes, 1, true, SU2Coeffs::S * 0.5 * hip, false);
            if (vippp != 0.0)
                rec(out, i, bx.IX, 0, false, dNdes, 1, true, SU2Coeffs::S * vippp, false);
            // t2: j = p — Σ_kl (ip|kl) B⁰_kl(X) ⊗ ~a_p
            for (int k : Sorb)
                for (int l : Sorb) {
                    const double v = ints.v(i, p, k, l);
                    if (v == 0.0)
                        continue;
                    if (groups) {
                        bool sw = false;
                        const std::size_t m = member(k, l, sw);
                        col(sw ? gB0t : gB0)[m] += W.t2 * v;
                        continue;
                    }
                    const Fetched2 f = fetch_B(su2_rules(), X, {k, l, 0, 0});
                    if (f.op)
                        rec(out, i, *f.op, 0, false, dDes, 1, true, W.t2 * v * f.sign, f.tr);
                }
            for (const int h : {0, 2}) {
                const int hi = h / 2;
                const double ph = hi & 1 ? -1.0 : 1.0; // the sign of a partner (fetch2)
                // t3: k = p — Σ_jl (ij|pl) [(~a_l ⊗ ~a_j)^h ⊗ a†_p], (~a_l ⊗ ~a_j)^h = −adj(A^h_lj)
                for (int j : Sorb)
                    for (int l : Sorb) {
                        if (h == 2 && l == j)
                            continue;
                        const double v = ints.v(i, j, p, l);
                        if (v == 0.0)
                            continue;
                        if (groups) {
                            bool sw = false;
                            const std::size_t m = member(l, j, sw);
                            col(hi ? gA2 : gA0)[m] += -W.t3[hi] * v * (sw ? ph : 1.0);
                            continue;
                        }
                        const Fetched2 f = fetch_A(su2_rules(), X, {l, j, h, 0});
                        if (f.op)
                            rec(out, i, *f.op, h, false, dCre, 1, true, -W.t3[hi] * v * f.sign, /*adjoint*/ true);
                    }
                // t4: l = p — Σ_jk (ij|kp) B^h_kj(X) ⊗ ~a_p
                for (int j : Sorb)
                    for (int k : Sorb) {
                        const double v = ints.v(i, j, k, p);
                        if (v == 0.0)
                            continue;
                        if (groups) {
                            bool sw = false;
                            const std::size_t m = member(k, j, sw);
                            col(hi ? (sw ? gB2t : gB2) : (sw ? gB0t : gB0))[m] += W.t4[hi] * v * (sw ? ph : 1.0);
                            continue;
                        }
                        const Fetched2 f = fetch_B(su2_rules(), X, {k, j, h, 0});
                        if (f.op)
                            rec(out, i, *f.op, h, false, dDes, 1, true, W.t4[hi] * v * f.sign, f.tr);
                    }
                // t6: j = k = p — Σ_l (ip|pl) ~a_l(X) ⊗ B^h_pp
                for (int l : Sorb) {
                    const double v = ints.v(i, p, p, l);
                    if (v != 0.0)
                        rec(out, i, bx.des(loc(X, l), 0), 1, true, hi == 0 ? dB0 : dB2, h, false, W.t6[hi] * v, false);
                }
            }
            // t5: k = l = p — Σ_j (ij|pp) ~a_j(X) ⊗ n_p (= B⁰_pp)
            for (int j : Sorb) {
                const double v = ints.v(i, j, p, p);
                if (v != 0.0)
                    rec(out, i, bx.des(loc(X, j), 0), 1, true, dB0, 0, false, W.t5 * v, false);
            }
            // t7: j = l = p — Σ_k (ip|kp) a†_k(X) ⊗ (~a_p ⊗ ~a_p)^0
            for (int k : Sorb) {
                const double v = ints.v(i, p, k, p);
                if (v != 0.0)
                    rec(out, i, bx.cre(loc(X, k), 0), 1, true, dAa0, 0, false, W.t7 * v, false);
            }
        }
        catch (...) {
#pragma omp critical(su2_s_recipe_err)
            if (!err)
                err = std::current_exception();
        }
    }
    if (err)
        std::rethrow_exception(err);
    // The dot ids, in order of first appearance (exact-value dedup against the shared pool).
    int ids[2 * kDots];
    std::fill(std::begin(ids), std::end(ids), -1);
    auto dotid = [&](int code) {
        if (ids[code] >= 0)
            return ids[code];
        const DenseMatrix D = code < kDots ? *table[code] : matmul(*table[code - kDots], sd.P);
        int k = 0;
        while (k < static_cast<int>(dots.size()) && !dot_eq(dots[static_cast<std::size_t>(k)], D))
            ++k;
        if (k == static_cast<int>(dots.size()))
            dots.push_back(D);
        return ids[code] = k;
    };
    std::size_t nr = recipe.size();
    for (const std::vector<SContrib>& v : per)
        nr += v.size();
    recipe.reserve(nr);
    for (std::vector<SContrib>& v : per)
        for (SContrib& c : v) {
            c.did = dotid(c.did);
            recipe.push_back(c);
        }
    if (groups)
        for (SGroup& G : *groups)
            G.did = dotid(G.did);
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
    s_recipe_su2(X, p, ints, externals, bx, sysSide, recipe, dots, nullptr);
}

void comp_S_groups_su2(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const std::vector<int>& externals,
                       const BSBlock& bx,
                       bool sysSide,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots,
                       std::vector<SGroup>& groups) {
    groups.clear();
    s_recipe_su2(X, p, ints, externals, bx, sysSide, recipe, dots, X.e.orbs.empty() ? nullptr : &groups);
}

void expand_groups(const RenormBlock& X, const std::vector<SGroup>& groups, std::vector<SContrib>& recipe) {
    for (const SGroup& G : groups) {
        const OpStore<std::array<int, 4>>& st = G.kind == OpKind::A ? X.A : X.B;
        const std::size_t nm = G.members.size();
        for (std::size_t m = 0; m < nm; ++m) {
            const auto it = st.m.find(G.members[m]);
            if (it == st.m.end())
                continue;
            for (std::size_t c = 0; c < G.keys.size(); ++c) {
                const double w = G.W[m + nm * c];
                if (w == 0.0)
                    continue;
                SContrib x{G.keys[c], G.did, &it->second, w, G.tr, G.parBra, G.parKet, G.family};
                x.hc_pair = G.hc_pair;
                x.two_k_src = G.two_k_src;
                x.two_k_dot = G.two_k_dot;
                x.two_k_out = G.two_k_out;
                recipe.push_back(x);
            }
        }
    }
}

namespace {

// tensor scaled by a
std::map<int, DenseMatrix> scaled(std::map<int, DenseMatrix> t, double a) {
    for (auto& [q, m] : t)
        for (double& x : m.data())
            x *= a;
    return t;
}

bool all_zero(const DenseMatrix& m) {
    for (const double x : m.data())
        if (x != 0.0)
            return false;
    return true;
}

// The H pair sums of X | p in class form: per family (A with P', B with Q') and rank k the unit dot
// of the site's P'^k / Q'^k and per canonical pair of X the weight of both orders (the partner of
// A by its sign, of B transposed into its own group); every group with its literal-transpose
// partner (hc_pair, the transposed dot).
void pair_groups_su2(const RenormBlock& X,
                     int p,
                     const Integrals& ints,
                     std::vector<DenseMatrix>& dots,
                     std::vector<SGroup>& groups) {
    const ExplicitBlock dp = build_explicit_block({p});
    const SU2Basis basis1 = explicit_su2_basis(1);
    auto site_dot = [&](const std::map<int, DenseMatrix>& comps, int two_k, int dn) {
        return dense_dot(su2_reduce(basis1, comps, two_k, dn));
    };
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    std::vector<int> so(X.e.orbs.begin(), X.e.orbs.end());
    std::sort(so.begin(), so.end());
    const int n = static_cast<int>(so.size());
    std::vector<int> pos(so.empty() ? 0 : static_cast<std::size_t>(so.back() + 1), -1);
    for (int a = 0; a < n; ++a)
        pos[static_cast<std::size_t>(so[static_cast<std::size_t>(a)])] = a;
    const std::size_t nmem = static_cast<std::size_t>(n) * static_cast<std::size_t>(n + 1) / 2;
    auto member = [&](int x, int y) {
        std::size_t a = static_cast<std::size_t>(pos[static_cast<std::size_t>(x)]);
        std::size_t b = static_cast<std::size_t>(pos[static_cast<std::size_t>(y)]);
        if (a > b)
            std::swap(a, b);
        return a * static_cast<std::size_t>(n) - a * (a - 1) / 2 + (b - a);
    };
    // a group and its partner over the canonical pairs of rank k: (kind, tr, dot) → index of the plain one
    auto add = [&](OpKind kind, int k, bool tr, const DenseMatrix& D) {
        const std::size_t g = groups.size();
        for (const bool hc : {false, true}) {
            SGroup G;
            G.kind = kind;
            G.s = k;
            G.t = 0;
            G.did = dotid(hc ? transpose(D) : D);
            G.tr = tr;
            G.hc_pair = hc;
            G.family = recipe_code(Fam::H);
            G.two_k_src = k;
            G.two_k_dot = k;
            G.two_k_out = 0;
            G.members.reserve(nmem);
            for (int a = 0; a < n; ++a)
                for (int c = a; c < n; ++c)
                    G.members.push_back({so[static_cast<std::size_t>(a)], so[static_cast<std::size_t>(c)], k, 0});
            G.keys.push_back({0, 0, 0, 0});
            G.W.assign(nmem, 0.0);
            groups.push_back(std::move(G));
        }
        return g;
    };
    // both of a pair: the weight goes to the plain group and its partner alike
    auto put = [&](std::size_t g, std::size_t m, double w) {
        groups[g].W[m] += w;
        groups[g + 1].W[m] += w;
    };
    for (const int k : {0, 2}) {
        const double ph = (k / 2) & 1 ? -1.0 : 1.0;
        // P'^k_ij(p) = (ip|jp) · ½ c_A[k] [~a_p ⊗ ~a_p]^k
        const DenseMatrix DP = site_dot(scaled(couple_tensors(des_tensor(dp, 0), 1, des_tensor(dp, 0), 1, k),
                                               0.5 * (k == 0 ? SU2Coeffs::A0 : SU2Coeffs::A1)),
                                        k,
                                        -2);
        if (!all_zero(DP)) {
            const std::size_t gA = add(OpKind::A, k, false, DP);
            for (const int gi : so)
                for (const int gj : so) {
                    if (k == 2 && gi == gj)
                        continue;
                    const double v = ints.v(gi, p, gj, p);
                    if (v != 0.0)
                        put(gA, member(gi, gj), gi > gj ? ph * v : v);
                }
        }
        // Q'^k_ij(p) = (ip|pj) · c_QX[k] [a†_p ⊗ ~a_p]^k + δ_k0 (ij|pp) · c_QC n_p
        const DenseMatrix DX = site_dot(scaled(couple_tensors(cre_tensor(dp, 0), 1, des_tensor(dp, 0), 1, k),
                                               k == 0 ? SU2Coeffs::QX0 : SU2Coeffs::QX1),
                                        k,
                                        0);
        DenseMatrix DC;
        double alpha = 0.0; // DC = alpha · DX when the two are on one line
        bool line = true;
        if (k == 0) {
            DenseMatrix np = matmul(dp.cre[0][ALPHA], dp.des[0][ALPHA]);
            const DenseMatrix nb = matmul(dp.cre[0][BETA], dp.des[0][BETA]);
            for (std::size_t e = 0; e < np.data().size(); ++e)
                np.data()[e] += nb.data()[e];
            DC = site_dot(scaled(scalar_tensor(np), SU2Coeffs::QC), 0, 0);
            double dr = 0.0, rr = 0.0, dd = 0.0;
            for (std::size_t x = 0; x < DC.data().size(); ++x) {
                dr += DC.data()[x] * DX.data()[x];
                rr += DX.data()[x] * DX.data()[x];
                dd += DC.data()[x] * DC.data()[x];
            }
            alpha = rr > 0.0 ? dr / rr : 0.0;
            double res = 0.0;
            for (std::size_t x = 0; x < DC.data().size(); ++x)
                res += (DC.data()[x] - alpha * DX.data()[x]) * (DC.data()[x] - alpha * DX.data()[x]);
            line = rr > 0.0 && res <= 1e-24 * dd;
        }
        const bool hx = !all_zero(DX);
        const std::size_t gB = hx ? add(OpKind::B, k, false, DX) : 0;
        const std::size_t gBt = hx ? add(OpKind::B, k, true, DX) : 0;
        const bool own_c = k == 0 && !line && !all_zero(DC);
        const std::size_t gC = own_c ? add(OpKind::B, k, false, DC) : 0;
        const std::size_t gCt = own_c ? add(OpKind::B, k, true, DC) : 0;
        for (const int gi : so)
            for (const int gj : so) {
                const double vx = ints.v(gi, p, p, gj);
                const double vc = k == 0 ? ints.v(gi, gj, p, p) : 0.0;
                const std::size_t m = member(gi, gj);
                const double s = gi > gj ? ph : 1.0;
                const double w = vx + (line ? alpha * vc : 0.0);
                if (hx && w != 0.0)
                    put(gi > gj ? gBt : gB, m, s * w);
                if (own_c && vc != 0.0)
                    put(gi > gj ? gCt : gC, m, s * vc);
            }
    }
}

// comp_H_recipe_su2; with groups the pair sums Σ_ij [A^k_ij ⊗ P'^k_ij(p)]⁰ and [B^k_ij ⊗ Q'^k_ij(p)]⁰ go to
// class groups: on the one site p every P'^k_ij(p) / Q'^k_ij(p) is a pair integral times one dot per
// family and rank, so the dot is built once and the integrals are the members' weights.
void h_recipe_su2(const RenormBlock& X,
                  int p,
                  const Integrals& ints,
                  const BSBlock& bx,
                  bool sysSide,
                  std::vector<SContrib>& recipe,
                  std::vector<DenseMatrix>& dots,
                  std::vector<SGroup>* groups) {
    const SU2Dots& sd = su2_dots();
    const std::vector<int>& Sorb = X.e.orbs;
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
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
    if (groups) {
        pair_groups_su2(X, p, ints, dots, *groups);
        return;
    }
    // Σ_{ij ordered} Σ_k [A^k_ij ⊗ P'^k_ij(p)]⁰ + transpose, [B^k_ij ⊗ Q'^k_ij(p)]⁰ + transpose. On
    // the one site p, P'^k_ij(p) = (ip|jp) · DP_k and Q'^k_ij(p) = (ip|pj) · DX_k + δ_k0 (ij|pp) · DC:
    // the dots are built once per rank and the integrals are the weights. DC on the line of DX
    // folds into the DX weight.
    struct PairDots {
        DenseMatrix DP, DX, DC;
        double alpha = 0.0;
        bool line = true;
    };
    PairDots pd[2];
    for (const int k : {0, 2}) {
        PairDots& d = pd[k / 2];
        d.DP = site_dot(scaled(couple_tensors(des_tensor(dp, 0), 1, des_tensor(dp, 0), 1, k),
                               0.5 * (k == 0 ? SU2Coeffs::A0 : SU2Coeffs::A1)),
                        k,
                        -2);
        d.DX = site_dot(scaled(couple_tensors(cre_tensor(dp, 0), 1, des_tensor(dp, 0), 1, k),
                               k == 0 ? SU2Coeffs::QX0 : SU2Coeffs::QX1),
                        k,
                        0);
        if (k != 0)
            continue;
        DenseMatrix np = matmul(dp.cre[0][ALPHA], dp.des[0][ALPHA]);
        const DenseMatrix nb = matmul(dp.cre[0][BETA], dp.des[0][BETA]);
        for (std::size_t e = 0; e < np.data().size(); ++e)
            np.data()[e] += nb.data()[e];
        d.DC = site_dot(scaled(scalar_tensor(np), SU2Coeffs::QC), 0, 0);
        double dr = 0.0, rr = 0.0, dd = 0.0;
        for (std::size_t x = 0; x < d.DC.data().size(); ++x) {
            dr += d.DC.data()[x] * d.DX.data()[x];
            rr += d.DX.data()[x] * d.DX.data()[x];
            dd += d.DC.data()[x] * d.DC.data()[x];
        }
        d.alpha = rr > 0.0 ? dr / rr : 0.0;
        double res = 0.0;
        for (std::size_t x = 0; x < d.DC.data().size(); ++x)
            res += (d.DC.data()[x] - d.alpha * d.DX.data()[x]) * (d.DC.data()[x] - d.alpha * d.DX.data()[x]);
        d.line = rr > 0.0 && res <= 1e-24 * dd;
    }
    for (int gi : Sorb)
        for (int gj : Sorb)
            for (const int k : {0, 2}) {
                const PairDots& d = pd[k / 2];
                if (!(k == 2 && gi == gj)) {
                    const double v = ints.v(gi, p, gj, p);
                    if (v != 0.0) {
                        const Fetched2 fa = fetch_A(su2_rules(), X, {gi, gj, k, 0});
                        if (fa.op)
                            rec(*fa.op, k, false, d.DP, k, false, fa.sign * v, fa.tr, true);
                    }
                }
                const double vx = ints.v(gi, p, p, gj);
                const double vc = k == 0 ? ints.v(gi, gj, p, p) : 0.0;
                if (vx == 0.0 && vc == 0.0)
                    continue;
                const Fetched2 fb = fetch_B(su2_rules(), X, {gi, gj, k, 0});
                if (!fb.op)
                    continue;
                const double w = vx + (d.line ? d.alpha * vc : 0.0);
                if (w != 0.0)
                    rec(*fb.op, k, false, d.DX, k, false, fb.sign * w, fb.tr, true);
                if (!d.line && vc != 0.0)
                    rec(*fb.op, k, false, d.DC, k, false, fb.sign * vc, fb.tr, true);
            }
}

} // namespace

void comp_H_recipe_su2(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const BSBlock& bx,
                       bool sysSide,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots) {
    h_recipe_su2(X, p, ints, bx, sysSide, recipe, dots, nullptr);
}

void comp_H_groups_su2(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const BSBlock& bx,
                       bool sysSide,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots,
                       std::vector<SGroup>& groups) {
    groups.clear();
    h_recipe_su2(X, p, ints, bx, sysSide, recipe, dots, X.e.orbs.empty() ? nullptr : &groups);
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
                        bool one_leg,
                        std::vector<SGroup>* groups) {
    const OpStore<std::array<int, 4>>& Ps = P ? *P : X.P;
    const OpStore<std::array<int, 4>>& Qs = Q ? *Q : X.Q;
    const SU2Dots& sd = su2_dots();
    const std::vector<int>& Sorb = X.e.orbs;
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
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
    // The cross pairs in class form: per type t (0 ~a_l ⊗ ~a_p of P', 1 ~a_l ⊗ a†_p and 2 a†_l ⊗ ~a_p
    // of Q') and rank k one group over X's cre class, ~a_l its adjoint, with the parity rule of rec
    // (an adjoint's ket is the stored a†'s bra).
    const bool cls = groups && !one_leg;
    std::vector<int> so(Sorb.begin(), Sorb.end());
    std::sort(so.begin(), so.end());
    std::size_t g0 = 0;
    if (cls) {
        g0 = groups->size();
        for (int t = 0; t < 3; ++t)
            for (const int k : {0, 2}) {
                SGroup G;
                G.kind = OpKind::Cre;
                G.tr = t != 2;
                const DenseMatrix& D = t == 1 ? sd.cre : sd.des;
                if (sysSide)
                    (G.tr ? G.parBra : G.parKet) = true;
                G.did = dotid(sysSide ? D : matmul(D, sd.P));
                G.family = recipe_code(t == 0 ? Fam::P : Fam::Q);
                G.two_k_src = 1;
                G.two_k_dot = 1;
                G.two_k_out = k;
                for (const int l : so)
                    G.members.push_back({l, 0, 0, 0});
                groups->push_back(std::move(G));
            }
    }
    // the group of type t and rank k gains the column of key (i, j, k)
    auto cross = [&](int t, int i, int j, int k) {
        SGroup& G = (*groups)[g0 + static_cast<std::size_t>(t * 2 + k / 2)];
        const std::size_t c = G.W.size();
        G.W.resize(c + so.size(), 0.0);
        bool any = false;
        for (std::size_t m = 0; m < so.size(); ++m) {
            G.W[c + m] = pq_leg_weights_su2(ints, i, j, k, so[m], p, sysSide)[static_cast<std::size_t>(t)];
            any = any || G.W[c + m] != 0.0;
        }
        if (any)
            G.keys.push_back({i, j, k, 0});
        else
            G.W.resize(c);
    };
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
                    if (cls)
                        cross(0, i, j, k);
                    for (int l : Sorb) { // ~a_l(X) ⊗ ~a_p
                        if (one_leg || cls)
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
                if (cls) {
                    cross(1, i, j, k);
                    cross(2, i, j, k);
                }
                for (int l : Sorb) {
                    if (one_leg || cls)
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
