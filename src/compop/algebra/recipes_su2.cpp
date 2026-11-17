// SU(2) forming recipes: the normal, complementary S / P' / Q' and Hamiltonian contributions of a grown
// block in spatial coupling order, the centre site's reduced dots, and the reduction into factor lists.
#include "compop/algebra/dotblocks_internal.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compop/core/explicit_su2.hpp"
#include "compop/core/site_su2.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {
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

    if (!with_pairs)
        return;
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
    // Parity rule: the FIRST spatial factor's (-1)^N multiplies an odd operator of the second. sys
    // (X first): an odd dot operator → PX on X's KET, anchored to the stored matrix (a transposed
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
        SContrib c{{i, 0, 0, 0}, 0, &src, w, tr, false, false, /*family S*/ 3};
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
    // the ket side of the STORED matrix, as every recipe's do; on the adjoint tensor that is the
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
        SContrib c{{0, 0, 0, 0}, 0, &src, w, tr, false, false, /*family H*/ 4};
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
    // X's own P'/Q': the stored operators when the block carries them, otherwise their linear
    // expansion in X's stored A^k / B^k (form_PQ_su2's relations, contribution by contribution —
    // the block never stores them, the consumer forms them):
    //   P'^k_ij = c_A[k] · ½ Σ_kl (ik|jl) · (−adj(A^k_lk)),
    //   Q'^k_ij = Σ_kl [c_QX[k] (il|kj) + δ_k0 c_QC (−√2) (ij|kl)] · B^k_kl.
    const bool stored = !X.P.m.empty() || !X.Q.m.empty();
    auto own_P = [&](const std::array<int, 4>& key, int i, int j, int k) {
        if (stored) {
            rec(5, key, X.P.m.at(key), k, false, sd.I, 0, false, 1.0, false);
            return;
        }
        const double cA = k == 0 ? SU2Coeffs::A0 : SU2Coeffs::A1;
        for (int kk : Sorb)
            for (int l : Sorb) {
                const double v = 0.5 * ints.v(i, kk, j, l);
                if (v == 0.0)
                    continue;
                const Fetched2 f = fetch_A(X, {l, kk, k, 0});
                if (f.op)
                    rec(5, key, *f.op, k, false, sd.I, 0, false, -cA * v * f.sign, /*adjoint*/ true);
            }
    };
    auto own_Q = [&](const std::array<int, 4>& key, int i, int j, int k) {
        if (stored) {
            rec(6, key, X.Q.m.at(key), k, false, sd.I, 0, false, 1.0, false);
            return;
        }
        for (int kk : Sorb)
            for (int l : Sorb) {
                double w = (k == 0 ? SU2Coeffs::QX0 : SU2Coeffs::QX1) * ints.v(i, l, kk, j);
                if (k == 0)
                    w += SU2Coeffs::QC * -1.4142135623730951 * ints.v(i, j, kk, l);
                if (w == 0.0)
                    continue;
                const Fetched2 f = fetch_B(X, {kk, l, k, 0});
                if (f.op)
                    rec(6, key, *f.op, k, false, sd.I, 0, false, w * f.sign, f.tr);
            }
    };
    for (int i : externals)
        for (int j : externals) {
            if (i > j)
                continue; // base-only store (fetch2 regenerates the partner)
            for (const int k : {0, 2}) {
                const int ki = k / 2;
                if (!(k == 2 && i == j)) {
                    const std::array<int, 4> key{i, j, k, 0};
                    own_P(key, i, j, k); // X's own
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
                own_Q(key, i, j, k); // X's own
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

std::map<std::pair<int, std::array<int, 4>>, DotOp> reduce_recipe_su2(
    const std::vector<SContrib>& recipe,
    const std::vector<DenseMatrix>& dots,
    const BSBlock& bx,
    std::map<const double*, std::vector<SU2FormEntry>>* forms,
    std::vector<SU2StackForm>* stacks,
    const std::vector<char>* live) {
    // Pass 1: group the contributions by output operator and factor identity, in order of first
    // appearance (the merge key: dot, ranks, partner class — (Σ_k w_k B_k) ⊗ D is one factor only
    // when every B_k has the same rank, since the projection's recoupling scalar is evaluated per
    // factor from its ranks).
    struct Group {
        int family;
        std::array<int, 4> key;
        int did, two_k_src, two_k_dot, two_k_out;
        bool hc_pair;
        std::vector<const SContrib*> cs;
    };
    std::vector<Group> groups;
    std::map<std::tuple<int, std::array<int, 4>, int, int, int, int, bool>, int> gidx;
    for (const SContrib& c : recipe) {
        const auto k = std::make_tuple(c.family, c.key, c.did, c.two_k_src, c.two_k_dot, c.two_k_out, c.hc_pair);
        auto it = gidx.find(k);
        if (it == gidx.end()) {
            it = gidx.emplace(k, static_cast<int>(groups.size())).first;
            groups.push_back({c.family, c.key, c.did, c.two_k_src, c.two_k_dot, c.two_k_out, c.hc_pair, {}});
        }
        groups[static_cast<std::size_t>(it->second)].cs.push_back(&c);
    }
    auto parity = [&](int sec) { return bx.secs[static_cast<std::size_t>(sec)].q.is_odd() ? -1.0 : 1.0; };
    // One shell contribution: contribution c's stored block x lands on the shell block (ob, ok) —
    // the adjoint and the partner each transpose once — with the weight w carrying the parities
    // and the adjoint's per-block scale.
    struct Hit {
        int ob, ok;
        bool tr;
        double w;
    };
    auto hit = [&](const SContrib& c, int x) {
        const BlockSparseOp& src = *c.src;
        const int sb = src.bra[static_cast<std::size_t>(x)], sk = src.ket[static_cast<std::size_t>(x)];
        double w = c.w;
        if (c.parBra)
            w *= parity(sb);
        if (c.parKet)
            w *= parity(sk);
        if (c.tr)
            w *= c_adj(bx.secs[static_cast<std::size_t>(sk)].q.two_sz,
                       bx.secs[static_cast<std::size_t>(sb)].q.two_sz,
                       c.two_k_src);
        const bool tr = c.tr != c.hc_pair;
        return Hit{tr ? sk : sb, tr ? sb : sk, tr, w};
    };
    // Stacked forming: one builder per factor class (the group key without the output key) and
    // shell sector pair. The groups below register the shell blocks as rows and the source blocks
    // as columns, and append each weight to its row; the dense W is assembled at the end, when
    // the column count of every builder is known, summing a row's weights in recipe order. A
    // source block of one class always lands in the same builder (its sector pair follows from
    // the block and the transpose), so its column is cached per (class, source operator) and
    // looked up once per contribution, not once per block.
    const long nsec = static_cast<long>(bx.secs.size());
    auto pair_key = [nsec](int ob, int ok) { return static_cast<long>(ob) * nsec + ok; };
    struct Builder {
        int rows, cols;
        std::vector<const double*> out;
        std::vector<const double*> src;
        std::vector<char> tr;
        std::vector<std::vector<std::pair<int, double>>> wrow; // per row: (column, weight)
    };
    std::vector<Builder> builders;
    std::map<std::tuple<int, int, int, int, int, bool>, int> cidx; // factor class → index
    std::vector<std::unordered_map<long, int>> cbld;               // per class: sector pair → builder
    // per class: source operator → column per (block, transpose), −1 until registered
    std::vector<std::unordered_map<const BlockSparseOp*, std::vector<int>>> ccol;
    // per shell block of the current group (in the shell's block order): its (builder, row), or
    // (-1, -1) while no nonzero contribution has reached it
    std::vector<std::pair<int, int>> brow;
    // the shell block of a sector pair: a short linear scan (a factor has few blocks)
    auto find_blk = [](const BlockSparseOp& sh, int ob, int ok) {
        for (int i = 0; i < sh.nblocks(); ++i)
            if (sh.bra[static_cast<std::size_t>(i)] == ob && sh.ket[static_cast<std::size_t>(i)] == ok)
                return i;
        return -1;
    };
    // Pass 2: one factor per group.
    std::map<std::pair<int, std::array<int, 4>>, DotOp> out;
    for (std::size_t gi = 0; gi < groups.size(); ++gi) {
        const Group& g = groups[gi];
        DotOp& O = out[{g.family, g.key}];
        if (O.secs.empty()) {
            O.secs = bx.secs;
            O.M = bx.M;
        }
        Fac nf;
        nf.dot = dots[static_cast<std::size_t>(g.did)];
        nf.coeff = 1.0;
        nf.two_k_src = g.two_k_src;
        nf.two_k_dot = g.two_k_dot;
        nf.two_k_out = g.two_k_out;
        nf.hc_pair = g.hc_pair;
        const SContrib& c0 = *g.cs.front();
        if (g.cs.size() == 1 && c0.w == 1.0 && !c0.tr && !c0.parBra && !c0.parKet && !c0.hc_pair) {
            nf.src = c0.src; // the factor IS a stored operator: borrow it
            O.facs.push_back(std::move(nf));
            continue;
        }
        if (!forms && !stacks) {
            // The effective block operator of each contribution: the stored one with the sector
            // parities on ITS bra / ket side (the flags anchor to the stored matrix), then its
            // adjoint tensor when `tr` — the parity sign is a sector constant, so it commutes with
            // the per-block adjoint scale; a literal-transpose partner (hc_pair) is the plain
            // transpose of THAT.
            for (const SContrib* cp : g.cs) {
                const SContrib& c = *cp;
                BlockSparseOp B = *c.src;
                if (c.parBra)
                    B = bs_diag_mul_left(bx.PX, B);
                if (c.parKet)
                    B = bs_diag_mul_right(B, bx.PX);
                if (c.tr)
                    B = bs_adjoint(B, c.two_k_src, bx.secs);
                if (c.hc_pair)
                    B = bs_transpose(B);
                bs_axpy(nf.block, B, c.w);
            }
            O.facs.push_back(std::move(nf));
            continue;
        }
        // A shell: per contribution and stored block, the shell block it lands on (Hit); the
        // block diagonal (bra == ket, unchanged by a transpose) accumulates on the host for the
        // preconditioner, the values are the device's.
        BlockSparseOp& sh = nf.block;
        std::vector<std::vector<SU2FormEntry>> entries;
        brow.clear();
        int cls = -1;
        if (stacks) {
            const auto ck = std::make_tuple(g.family, g.did, g.two_k_src, g.two_k_dot, g.two_k_out, g.hc_pair);
            auto it = cidx.find(ck);
            if (it == cidx.end()) {
                it = cidx.emplace(ck, static_cast<int>(cbld.size())).first;
                cbld.emplace_back();
                ccol.emplace_back();
            }
            cls = it->second;
        }
        for (const SContrib* cp : g.cs) {
            const SContrib& c = *cp;
            const BlockSparseOp& src = *c.src;
            std::vector<int>* scol = nullptr; // this source's columns, (block, transpose) → column
            if (stacks)
                scol = &ccol[static_cast<std::size_t>(cls)]
                            .try_emplace(c.src, static_cast<std::size_t>(2 * src.nblocks()), -1)
                            .first->second;
            for (int x = 0; x < src.nblocks(); ++x) {
                const Hit h = hit(c, x);
                if (live && (!(*live)[static_cast<std::size_t>(h.ob)] || !(*live)[static_cast<std::size_t>(h.ok)]))
                    continue; // a block no wavefunction of the bond reaches
                const int ob = h.ob, ok = h.ok;
                const bool tr = h.tr;
                const double w = h.w;
                const int rows = bx.secs[static_cast<std::size_t>(ob)].len,
                          cols = bx.secs[static_cast<std::size_t>(ok)].len;
                int b = find_blk(sh, ob, ok);
                if (b < 0) {
                    sh.bra.push_back(ob);
                    sh.ket.push_back(ok);
                    sh.blk.emplace_back(std::min(rows, cols), 1, 0.0);
                    sh.vrows.push_back(rows);
                    sh.vcols.push_back(cols);
                    entries.emplace_back();
                    if (stacks)
                        brow.emplace_back(-1, -1);
                    b = sh.nblocks() - 1;
                }
                if (w == 0.0)
                    continue;
                const DenseMatrix& m = src.blk[static_cast<std::size_t>(x)];
                if (ob == ok) {
                    DenseMatrix& d = sh.blk[static_cast<std::size_t>(b)];
                    for (int i = 0; i < d.rows(); ++i)
                        d(i, 0) += w * m(i, i);
                }
                if (stacks) {
                    if ((tr ? m.cols() : m.rows()) != rows || (tr ? m.rows() : m.cols()) != cols)
                        throw std::runtime_error("reduce_recipe_su2: a source block off its sector shape");
                    std::pair<int, int>& at = brow[static_cast<std::size_t>(b)];
                    if (at.first < 0) {
                        const auto [bit, bnew] =
                            cbld[static_cast<std::size_t>(cls)].try_emplace(pair_key(ob, ok),
                                                                            static_cast<int>(builders.size()));
                        if (bnew) {
                            Builder nb;
                            nb.rows = rows;
                            nb.cols = cols;
                            builders.push_back(std::move(nb));
                        }
                        Builder& B = builders[static_cast<std::size_t>(bit->second)];
                        at = {bit->second, static_cast<int>(B.out.size())};
                        B.out.push_back(sh.blk[static_cast<std::size_t>(b)].data().data());
                        B.wrow.emplace_back();
                    }
                    Builder& B = builders[static_cast<std::size_t>(at.first)];
                    int& col = (*scol)[static_cast<std::size_t>(2 * x + (tr ? 1 : 0))];
                    if (col < 0) {
                        col = static_cast<int>(B.src.size());
                        B.src.push_back(m.data().data());
                        B.tr.push_back(tr ? 1 : 0);
                    }
                    B.wrow[static_cast<std::size_t>(at.second)].emplace_back(col, w);
                    continue;
                }
                entries[static_cast<std::size_t>(b)].push_back(
                    {m.data().data(), w, tr, rows, cols, m.rows(), m.cols()});
            }
        }
        if (!stacks)
            for (int b = 0; b < sh.nblocks(); ++b)
                (*forms)[sh.blk[static_cast<std::size_t>(b)].data().data()] =
                    std::move(entries[static_cast<std::size_t>(b)]);
        O.facs.push_back(std::move(nf));
    }
    if (!stacks)
        return out;
    for (Builder& B : builders) {
        SU2StackForm f;
        f.rows = B.rows;
        f.cols = B.cols;
        f.out = std::move(B.out);
        f.src = std::move(B.src);
        f.tr = std::move(B.tr);
        f.W.assign(f.out.size() * f.src.size(), 0.0);
        for (std::size_t g = 0; g < f.out.size(); ++g) {
            for (const auto& [col, w] : B.wrow[g])
                f.W[g * f.src.size() + static_cast<std::size_t>(col)] += w;
            B.wrow[g] = {};
        }
        stacks->push_back(std::move(f));
    }
    return out;
}

} // namespace compop
