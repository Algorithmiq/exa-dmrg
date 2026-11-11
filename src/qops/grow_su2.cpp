#include "qops/grow_su2.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "common/symmetry.hpp"
#include "dotblocks_internal.hpp"
#include "qops/explicit_su2.hpp"
#include "qops/site_su2.hpp"

namespace dmrg {
namespace {

DenseMatrix dense_dot(const ReducedOp& op) {
    // The three single-orbital sectors hold one multiplet each, in dot_qn() order.
    const int nd = n_dot_states();
    DenseMatrix d(nd, nd, 0.0);
    for (int a = 0; a < nd; ++a)
        for (int b = 0; b < nd; ++b)
            if (const DenseMatrix* m = op.block(dot_qn(a), dot_qn(b)))
                d(a, b) = (*m)(0, 0);
    return d;
}

int rank_of_family(int fam, const std::array<int, 4>& key) {
    switch (fam) {
        case 0:
            return 1; // a†
        case 3:
            return 1; // S
        case 4:
            return 0; // H
        default:
            return key[2]; // A/B/P/Q: the key's rank slot
    }
}

} // namespace

const SU2Dots& su2_dots() {
    static const SU2Dots d = [] {
        const SymModeScope scope(SymMode::SU2);
        const SiteSU2& s = site_su2();
        SU2Dots out;
        const int nd = n_dot_states();
        out.I = DenseMatrix(nd, nd, 0.0);
        out.P = DenseMatrix(nd, nd, 0.0);
        for (int a = 0; a < nd; ++a) {
            out.I(a, a) = 1.0;
            out.P(a, a) = dot_qn(a).is_odd() ? -1.0 : 1.0;
        }
        out.cre = dense_dot(s.cre);
        out.des = dense_dot(s.des);
        out.a0 = dense_dot(s.a0);
        {
            ReducedOp adj; // (~a ⊗ ~a)^0 = −adj([a† ⊗ a†]^0): transpose with c_adj, then the phase
            adj.two_k = 0;
            adj.dn = -2;
            for (const auto& [key, m] : s.a0.blocks) {
                DenseMatrix t = transpose(m);
                const double c = -c_adj(key.second.two_sz, key.first.two_sz, 0);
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
                            std::vector<DenseMatrix>& dots) {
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
    // The parity of the FIRST spatial factor multiplies an odd operator of the second: sys → the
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
        rec(0, {i, 0, 0, 0}, bx.cre(loc(X, i), 0), 1, sysSide ? sd.I : sd.P, 0, 1.0, false, false, false);
    if (sysSide)
        rec(0, {p, 0, 0, 0}, bx.PX, 0, sd.cre, 1, 1.0, false, false, false);
    else
        rec(0, {p, 0, 0, 0}, bx.IX, 0, sd.cre, 1, 1.0, false, false, false);

    // --- A^k, B^k for canonical pairs i <= j over X.orbs ∪ {p}, in SPATIAL coupling order.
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
                        rec(1, {gi, gj, k, 0}, X.A.m.at({gi, gj, k, 0}), k, sd.I, 0, 1.0, false, false, false);
                    rec(2, {gi, gj, k, 0}, X.B.m.at({gi, gj, k, 0}), k, sd.I, 0, 1.0, false, false, false);
                }
                else if (ip && jp) {
                    // both the dot: the site's own pair operators on the identity of X
                    if (k == 0)
                        rec(1, {gi, gj, 0, 0}, bx.IX, 0, sd.a0, 0, 1.0, false, false, false);
                    rec(2, {gi, gj, k, 0}, bx.IX, 0, k == 0 ? sd.b0 : sd.b2, k, 1.0, false, false, false);
                }
                else if (sysSide) {
                    // block first. jp: A_{i p} = [a†_i ⊗ a†_p]^k (operator order == spatial), the odd
                    // dot operator sees the block's parity: PX on the KET side of a†_i (the U(1)
                    // diag_mul_right(cre, PX) → parKet). B_{i p} = [a†_i ⊗ ~a_p]^k likewise.
                    // ip (gi = p < gj impossible on the sys side, p is the largest orbital).
                    if (wantA)
                        rec(1, {gi, gj, k, 0}, bx.cre(loc(X, gi), 0), 1, sd.cre, 1, 1.0, false, false, true);
                    rec(2, {gi, gj, k, 0}, bx.cre(loc(X, gi), 0), 1, sd.des, 1, 1.0, false, false, true);
                }
                else {
                    // env, dot first (ip: gi = p < gj). A_{p j} = [a†_p ⊗ a†_j]^k: the block a†_j is
                    // second → it carries the dot's parity, folded into the dot matrix (P · a†_p).
                    // B_{p j} = [a†_p ⊗ ~a_j]^k the same way.
                    if (wantA)
                        rec(1,
                            {gi, gj, k, 0},
                            bx.cre(loc(X, gj), 0),
                            1,
                            matmul(sd.cre, sd.P),
                            1,
                            1.0,
                            false,
                            false,
                            false);
                    rec(2, {gi, gj, k, 0}, bx.des(loc(X, gj), 0), 1, matmul(sd.cre, sd.P), 1, 1.0, false, false, false);
                }
                (void)ph;
            }
        }
}

// The fitted rank-channel weights of the S recursion (ref/su2_recipe_coeffs.json). Index: term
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
    // Parity rule (the oracle's pair_product): the FIRST spatial factor's (-1)^N multiplies an odd
    // operator of the second. sys (X first): an odd dot operator → PX on X's KET, anchored to the
    // stored matrix (a transposed source carries it on its bra); env (p first): an odd X operator
    // → the dot matrix times the dot parity on its ket (D · P).
    auto rec = [&](int i,
                   const BlockSparseOp& src,
                   int k_src,
                   bool src_odd,
                   const DenseMatrix& D,
                   int k_dot,
                   bool dot_odd,
                   double w,
                   bool tr) {
        SContrib c{{i, 0, 0, 0}, 0, &src, w, tr, false, false, /*family S*/ 3};
        DenseMatrix dot = D;
        if (sysSide && dot_odd) {
            c.parKet = !tr;
            c.parBra = tr;
        }
        if (!sysSide && src_odd)
            dot = matmul(D, sd.P);
        c.did = dotid(dot);
        c.two_k_src = k_src;
        c.two_k_dot = k_dot;
        c.two_k_out = 1;
        recipe.push_back(c);
    };
    const ExplicitBlock dp = build_explicit_block({p});
    const SU2Basis basis1 = explicit_su2_basis(1);
    for (int i : externals) {
        // t0: X's own S'_i, extended by the identity on the dot
        rec(i, X.S.m.at({i, 0}), 1, true, sd.I, 0, false, 1.0, false);
        // t1: the site's own folded S'_i(p) on the identity of X
        const DenseMatrix Sp = dense_dot(su2_reduce(basis1, comp_S_su2(dp, ints, i), 1, -1));
        rec(i, bx.IX, 0, false, Sp, 1, true, 1.0, false);
        // t2: j = p — Σ_kl (ip|kl) B⁰_kl(X) ⊗ ~a_p
        for (int k : Sorb)
            for (int l : Sorb) {
                const double v = ints.v(i, p, k, l);
                if (v == 0.0)
                    continue;
                const Fetched2 f = fetch_B(X, {k, l, 0, 0});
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
                    const Fetched2 f = fetch_A(X, {l, j, h, 0});
                    if (f.op)
                        rec(i, *f.op, h, false, sd.cre, 1, true, -W.t3[hi] * v * f.sign, /*adjoint*/ true);
                }
            // t4: l = p — Σ_jk (ij|kp) B^h_kj(X) ⊗ ~a_p
            for (int j : Sorb)
                for (int k : Sorb) {
                    const double v = ints.v(i, j, k, p);
                    if (v == 0.0)
                        continue;
                    const Fetched2 f = fetch_B(X, {k, j, h, 0});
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
    // the stored matrix, and the transpose moves the parity to the other side of the effective
    // operator), the recoupling scalar of the untransposed labels (hc_pair).
    auto rec = [&](const BlockSparseOp& src,
                   int k_src,
                   bool src_odd,
                   const DenseMatrix& D,
                   int k_dot,
                   bool dot_odd,
                   double w,
                   bool tr,
                   bool with_partner) {
        SContrib c{{0, 0, 0, 0}, 0, &src, w, tr, false, false, /*family H*/ 4};
        DenseMatrix dot = D;
        if (sysSide && dot_odd) {
            c.parKet = !tr;
            c.parBra = tr;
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
        SContrib t = c; // same source and base flags: the transpose acts on the ASSEMBLED term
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
    // Σ_i [a†_i(X) ⊗ S'_i(p)]⁰ + transpose
    for (int i : Sorb)
        rec(bx.cre(loc(X, i), 0), 1, true, site_dot(comp_S_su2(dp, ints, i), 1, -1), 1, true, 1.0, false, true);
    // [S'_p(X) ⊗ a†_p]⁰ + transpose
    rec(X.S.m.at({p, 0}), 1, true, sd.cre, 1, true, 1.0, false, true);
    // Σ_{ij ordered} Σ_k [A^k_ij ⊗ P'^k_ij(p)]⁰ + transpose, [B^k_ij ⊗ Q'^k_ij(p)]⁰ + transpose
    for (int gi : Sorb)
        for (int gj : Sorb)
            for (const int k : {0, 2}) {
                if (!(k == 2 && gi == gj)) {
                    const Fetched2 fa = fetch_A(X, {gi, gj, k, 0});
                    const std::map<int, DenseMatrix> P = comp_P_su2(dp, ints, gi, gj, k);
                    if (fa.op && !P.empty())
                        rec(*fa.op, k, false, site_dot(P, k, -2), k, false, fa.sign, fa.tr, true);
                }
                const Fetched2 fb = fetch_B(X, {gi, gj, k, 0});
                const std::map<int, DenseMatrix> Q = comp_Q_su2(dp, ints, gi, gj, k);
                if (fb.op && !Q.empty())
                    rec(*fb.op, k, false, site_dot(Q, k, 0), k, false, fb.sign, fb.tr, true);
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

void comp_PQ_recipe_su2(const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const BSBlock& bx,
                        bool sysSide,
                        std::vector<SContrib>& recipe,
                        std::vector<DenseMatrix>& dots) {
    const SU2Dots& sd = su2_dots();
    const PQRecipeWeights& W = pq_weights(sysSide);
    const std::vector<int>& Sorb = X.e.orbs;
    auto dotid = [&](const DenseMatrix& D) {
        for (int k = 0; k < static_cast<int>(dots.size()); ++k)
            if (dot_eq(dots[static_cast<std::size_t>(k)], D))
                return k;
        dots.push_back(D);
        return static_cast<int>(dots.size()) - 1;
    };
    // The parity rule of the S recipe (the oracle's pair_product): an odd dot operator on the sys
    // side puts PX on X's ket (anchored to the stored matrix); an odd X operator on the env side
    // multiplies the dot by its parity on the ket.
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
            c.parKet = !tr;
            c.parBra = tr;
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
    for (int i : externals)
        for (int j : externals) {
            if (i > j)
                continue; // base-only store (fetch2 regenerates the partner)
            for (const int k : {0, 2}) {
                const int ki = k / 2;
                if (!(k == 2 && i == j)) {
                    const std::array<int, 4> key{i, j, k, 0};
                    rec(5, key, X.P.m.at(key), k, false, sd.I, 0, false, 1.0, false); // X's own
                    const std::map<int, DenseMatrix> Pp = comp_P_su2(dp, ints, i, j, k);
                    if (!Pp.empty())
                        rec(5, key, bx.IX, 0, false, dense_dot(su2_reduce(basis1, Pp, k, -2)), k, false, 1.0, false);
                    for (int l : Sorb) { // ~a_l(X) ⊗ ~a_p, two integral patterns
                        const double vB = ints.v(i, p, j, l), vC = ints.v(i, l, j, p);
                        const double w = W.pB[ki] * vB + W.pC[ki] * vC;
                        if (w != 0.0)
                            rec(5, key, bx.des(loc(X, l), 0), 1, true, sd.des, 1, true, w, false);
                    }
                }
                const std::array<int, 4> key{i, j, k, 0};
                rec(6, key, X.Q.m.at(key), k, false, sd.I, 0, false, 1.0, false); // X's own
                const std::map<int, DenseMatrix> Qp = comp_Q_su2(dp, ints, i, j, k);
                if (!Qp.empty())
                    rec(6, key, bx.IX, 0, false, dense_dot(su2_reduce(basis1, Qp, k, 0)), k, false, 1.0, false);
                for (int l : Sorb) {
                    // ~a_l(X) ⊗ a†_p : exchange (il|pj) and, at rank 0, Coulomb (ij|pl)
                    double w = W.qB[ki] * ints.v(i, l, p, j);
                    if (k == 0)
                        w += W.qE * ints.v(i, j, p, l);
                    if (w != 0.0)
                        rec(6, key, bx.des(loc(X, l), 0), 1, true, sd.cre, 1, true, w, false);
                    // a†_l(X) ⊗ ~a_p : exchange (ip|lj) and, at rank 0, Coulomb (ij|lp)
                    w = W.qC[ki] * ints.v(i, p, l, j);
                    if (k == 0)
                        w += W.qF * ints.v(i, j, l, p);
                    if (w != 0.0)
                        rec(6, key, bx.cre(loc(X, l), 0), 1, true, sd.des, 1, true, w, false);
                }
            }
        }
}

std::map<std::pair<int, std::array<int, 4>>, DotOp> reduce_recipe_su2(const std::vector<SContrib>& recipe,
                                                                      const std::vector<DenseMatrix>& dots,
                                                                      const BSBlock& bx) {
    std::map<std::pair<int, std::array<int, 4>>, DotOp> out;
    for (const SContrib& c : recipe) {
        DotOp& O = out[{c.family, c.key}];
        if (O.secs.empty()) {
            O.secs = bx.secs;
            O.M = bx.M;
        }
        // The effective block operator: the stored one or its adjoint tensor, with the sector
        // parities; a literal-transpose partner (hc_pair) is the plain transpose of THAT.
        BlockSparseOp B = c.tr ? bs_adjoint(*c.src, c.two_k_src, bx.secs) : *c.src;
        if (c.parBra)
            B = bs_diag_mul_left(bx.PX, B);
        if (c.parKet)
            B = bs_diag_mul_right(B, bx.PX);
        if (c.hc_pair)
            B = bs_transpose(B);
        const DenseMatrix& D = dots[static_cast<std::size_t>(c.did)];
        // Merge contributions that share the dot AND the ranks: (Σ_k w_k B_k) ⊗ D is one factor
        // only when every B_k has the same rank — the recoupling scalar of the projection is
        // evaluated per factor from its ranks.
        Fac* target = nullptr;
        for (Fac& f : O.facs)
            if (f.two_k_src == c.two_k_src && f.two_k_dot == c.two_k_dot && f.two_k_out == c.two_k_out
                && f.hc_pair == c.hc_pair && dot_eq(f.dot, D)) {
                target = &f;
                break;
            }
        if (!target) {
            Fac nf;
            nf.dot = D;
            nf.coeff = 1.0;
            nf.two_k_src = c.two_k_src;
            nf.two_k_dot = c.two_k_dot;
            nf.two_k_out = c.two_k_out;
            nf.hc_pair = c.hc_pair;
            O.facs.push_back(std::move(nf));
            target = &O.facs.back();
        }
        bs_axpy(target->block, B, c.w);
    }
    return out;
}

BlockSparseOp trunc_dot_facs_su2(const std::vector<Fac>& facs,
                                 const BlockC& C,
                                 const std::vector<SecRange>& blockSecs) {
    const std::vector<SecRange>& kept = C.keptSecs;
    std::map<std::pair<int, int>, DenseMatrix> R; // (kept bra, kept ket) → block
    for (const Fac& f : facs) {
        const BlockSparseOp& B = f.ref();
        for (int x = 0; x < B.nblocks(); ++x) {
            const int bb = B.bra[static_cast<std::size_t>(x)], bk = B.ket[static_cast<std::size_t>(x)];
            for (int a = 0; a < n_dot_states(); ++a)
                for (int b = 0; b < n_dot_states(); ++b) {
                    const double d = f.coeff * f.dot(a, b);
                    if (d == 0.0)
                        continue;
                    const BlockSparseOp& Ca = C.slice[static_cast<std::size_t>(a)];
                    const BlockSparseOp& Cb = C.slice[static_cast<std::size_t>(b)];
                    for (int ia = 0; ia < Ca.nblocks(); ++ia) {
                        if (Ca.bra[static_cast<std::size_t>(ia)] != bb)
                            continue;
                        const int kb = Ca.ket[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < Cb.nblocks(); ++ib) {
                            if (Cb.bra[static_cast<std::size_t>(ib)] != bk)
                                continue;
                            const int kk = Cb.ket[static_cast<std::size_t>(ib)];
                            const double f1w = f.hc_pair ? block_dot_factor(f.two_k_src,
                                                                            f.two_k_dot,
                                                                            f.two_k_out,
                                                                            blockSecs[static_cast<std::size_t>(bk)].q,
                                                                            blockSecs[static_cast<std::size_t>(bb)].q,
                                                                            b,
                                                                            a,
                                                                            kept[static_cast<std::size_t>(kk)].q,
                                                                            kept[static_cast<std::size_t>(kb)].q,
                                                                            C.sysSide)
                                                         : block_dot_factor(f.two_k_src,
                                                                            f.two_k_dot,
                                                                            f.two_k_out,
                                                                            blockSecs[static_cast<std::size_t>(bb)].q,
                                                                            blockSecs[static_cast<std::size_t>(bk)].q,
                                                                            a,
                                                                            b,
                                                                            kept[static_cast<std::size_t>(kb)].q,
                                                                            kept[static_cast<std::size_t>(kk)].q,
                                                                            C.sysSide);
                            if (f1w == 0.0)
                                continue;
                            DenseMatrix T = matmul(
                                transpose(Ca.blk[static_cast<std::size_t>(ia)]),
                                matmul(B.blk[static_cast<std::size_t>(x)], Cb.blk[static_cast<std::size_t>(ib)]));
                            auto it = R.find({kb, kk});
                            if (it == R.end())
                                it = R.emplace(std::pair<int, int>{kb, kk}, DenseMatrix(T.rows(), T.cols(), 0.0)).first;
                            for (std::size_t e = 0; e < T.data().size(); ++e)
                                it->second.data()[e] += d * f1w * T.data()[e];
                        }
                    }
                }
        }
    }
    BlockSparseOp out;
    for (auto& [key, m] : R) {
        double mx = 0.0;
        for (double v : m.data())
            mx = std::max(mx, std::fabs(v));
        if (mx == 0.0)
            continue;
        out.bra.push_back(key.first);
        out.ket.push_back(key.second);
        out.blk.push_back(std::move(m));
    }
    return out;
}

BlockC blockc_identity_su2(const CoupledBasis& cb, const std::vector<SecRange>& blockSecs) {
    BlockC C;
    C.blockDim = cb.lay.blockDim;
    C.keptDim = cb.dim;
    C.sysSide = cb.lay.sysSide;
    C.blockSecs = blockSecs;
    // Kept sectors = the coupled sectors: consecutive entries of one label form one sector.
    for (const CoupledEntry& en : cb.e) {
        if (!C.keptSecs.empty() && C.keptSecs.back().q == en.q) {
            C.keptSecs.back().len += en.len;
            continue;
        }
        C.keptSecs.push_back(SecRange{en.q, en.start, en.len});
    }
    auto sec_of_start = [&](int start) {
        for (int s = 0; s < static_cast<int>(C.keptSecs.size()); ++s)
            if (C.keptSecs[static_cast<std::size_t>(s)].start <= start
                && start < C.keptSecs[static_cast<std::size_t>(s)].start + C.keptSecs[static_cast<std::size_t>(s)].len)
                return s;
        throw std::runtime_error("blockc_identity_su2: entry outside the kept sectors");
    };
    for (const CoupledEntry& en : cb.e) {
        const int ks = sec_of_start(en.start);
        const SecRange& kept = C.keptSecs[static_cast<std::size_t>(ks)];
        DenseMatrix m(en.len, kept.len, 0.0); // the entry's multiplets, at their offset in the sector
        for (int r = 0; r < en.len; ++r)
            m(r, en.start - kept.start + r) = 1.0;
        BlockSparseOp& sl = C.slice[static_cast<std::size_t>(en.dot)];
        sl.bra.push_back(en.bsec);
        sl.ket.push_back(ks);
        sl.blk.push_back(std::move(m));
    }
    return C;
}

RenormBlock grow_su2(const RenormBlock& X,
                     int p,
                     const Integrals& ints,
                     const std::vector<int>& externals,
                     const BlockC& C,
                     bool sysSide,
                     bool pq_recursive) {
    const BSBlock bx = bs_block(X);
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_normal_recipe_su2(X, p, bx, sysSide, recipe, dots);
    comp_S_recipe_su2(X, p, ints, externals, bx, sysSide, recipe, dots);
    comp_H_recipe_su2(X, p, ints, bx, sysSide, recipe, dots);
    if (pq_recursive)
        comp_PQ_recipe_su2(X, p, ints, externals, bx, sysSide, recipe, dots);
    const auto ops = reduce_recipe_su2(recipe, dots, bx);

    RenormBlock Y;
    Y.e.orbs = X.e.orbs;
    if (sysSide)
        Y.e.orbs.push_back(p);
    else
        Y.e.orbs.insert(Y.e.orbs.begin(), p);
    Y.e.dim = C.keptDim;
    for (const SecRange& s : C.keptSecs)
        for (int r = 0; r < s.len; ++r)
            Y.qn.push_back(s.q);
    Y.setbasis();
    Y.cre.resize(Y.e.orbs.size());
    Y.des.resize(Y.e.orbs.size());
    for (const auto& [fk, O] : ops) {
        BlockSparseOp R = trunc_dot_facs_su2(O.facs, C, bx.secs);
        switch (fk.first) {
            case 0: {
                const int l = loc(Y, fk.second[0]);
                Y.cre[static_cast<std::size_t>(l)][0] = std::move(R);
                Y.des[static_cast<std::size_t>(l)][0] = bs_adjoint(Y.cre[static_cast<std::size_t>(l)][0], 1, Y.secs);
                break;
            }
            case 1:
                Y.A.set(fk.second, std::move(R));
                break;
            case 2:
                Y.B.set(fk.second, std::move(R));
                break;
            case 3:
                Y.S.set({fk.second[0], 0}, std::move(R));
                break;
            case 4:
                Y.H = std::move(R);
                break;
            case 5:
                Y.P.set(fk.second, std::move(R));
                break;
            case 6:
                Y.Q.set(fk.second, std::move(R));
                break;
            default:
                throw std::runtime_error("grow_su2: unexpected family in the normal recipe");
        }
    }
    if (!pq_recursive)
        form_PQ_su2(Y, ints, externals);
    return Y;
}

void form_PQ_su2(RenormBlock& Y, const Integrals& ints, const std::vector<int>& externals) {
    const std::vector<int>& orbs = Y.e.orbs;
    // Adjoint reads of the stored A: (ã_l ⊗ ã_k)^k = −adj(A^k_lk), the partner of a non-canonical
    // key being (−1)^k A^k_kl.
    auto aa = [&](int l, int k, int two_k, BlockSparseOp& acc, double w) {
        const Fetched2 f = fetch_A(Y, {l, k, two_k, 0});
        if (!f.op)
            return;
        bs_axpy(acc, bs_adjoint(*f.op, two_k, Y.secs), -w * f.sign);
    };
    auto bb = [&](int k, int l, int two_k, BlockSparseOp& acc, double w) {
        const Fetched2 f = fetch_B(Y, {k, l, two_k, 0});
        if (!f.op)
            return;
        bs_axpy(acc, f.tr ? bs_adjoint(*f.op, two_k, Y.secs) : *f.op, w * f.sign);
    };
    for (int i : externals)
        for (int j : externals) {
            if (i > j)
                continue; // base-only store; fetch2 regenerates the partner
            for (const int two_k : {0, 2}) {
                const double cA = two_k == 0 ? SU2Coeffs::A0 : SU2Coeffs::A1;
                if (!(two_k == 2 && i == j)) {
                    BlockSparseOp P;
                    for (int k : orbs)
                        for (int l : orbs) {
                            const double v = 0.5 * ints.v(i, k, j, l);
                            if (v != 0.0)
                                aa(l, k, two_k, P, cA * v);
                        }
                    Y.P.set({i, j, two_k, 0}, std::move(P));
                }
                BlockSparseOp Q;
                for (int k : orbs)
                    for (int l : orbs) {
                        const double vx = ints.v(i, l, k, j);
                        if (vx != 0.0)
                            bb(k, l, two_k, Q, (two_k == 0 ? SU2Coeffs::QX0 : SU2Coeffs::QX1) * vx);
                        if (two_k == 0) {
                            const double vc = ints.v(i, j, k, l);
                            if (vc != 0.0)
                                bb(k, l, 0, Q, SU2Coeffs::QC * -1.4142135623730951 * vc); // n_kl = −√2 B⁰_kl
                        }
                    }
                Y.Q.set({i, j, two_k, 0}, std::move(Q));
            }
        }
}

} // namespace dmrg
