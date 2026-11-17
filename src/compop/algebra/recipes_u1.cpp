// U(1) forming recipes: the normal cre/A/B, complementary S/P/Q and folded-H contributions of a grown block
// as SContrib reductions over the stored operators, the multi-rank owner filter of the S/H contributions,
// and the reducer that turns a recipe into the matvec's factor lists.
#include "compop/algebra/dotblocks_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compop/comm/mpi.hpp" // compop_pair_owner / compop_s_term_owner — the S/H owner filter
#include "compop/core/site.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/util/cprof.hpp"

namespace compop {

namespace {
// Hash index over the shared `dots` pool. A LINEAR scan × dot_eq per recipe entry would be
// millions of entries × hundreds of dots at large K, the dominant grow/recipe host cost. The
// index hashes the dot's content (zero-normalized: matmul products carry -0.0 where sums carry
// +0.0, and dot_eq compares by VALUE) and verifies bucket hits with
// dot_eq — ids match the linear scan exactly (first equal wins; the pool never holds value
// duplicates), so the recipes stay bit-identical. Each recipe builder constructs a local index
// over the shared pool (re-indexing the prefix earlier builders appended — cheap, ~100s of dots).
struct DotIndex {
    std::vector<DenseMatrix>& dots;
    std::unordered_map<std::uint64_t, std::vector<int>> h;
    explicit DotIndex(std::vector<DenseMatrix>& d) : dots(d) {
        for (int k = 0; k < static_cast<int>(d.size()); ++k)
            h[hash(d[k])].push_back(k);
    }
    static std::uint64_t hash(const DenseMatrix& D) {
        std::uint64_t x = 1469598103934665603ull
                          ^ (static_cast<std::uint64_t>(D.rows()) << 32 ^ static_cast<std::uint64_t>(D.cols()));
        for (const double v : D.data()) {
            const double z = v + 0.0; // -0.0 → +0.0 (value hash, matching dot_eq's ==)
            std::uint64_t b;
            std::memcpy(&b, &z, sizeof b);
            x = (x ^ b) * 1099511628211ull;
        }
        return x;
    }
    int id(const DenseMatrix& D) {
        std::vector<int>& bucket = h[hash(D)];
        for (int k : bucket)
            if (dot_eq(dots[k], D))
                return k;
        dots.push_back(D);
        bucket.push_back(static_cast<int>(dots.size()) - 1);
        return static_cast<int>(dots.size()) - 1;
    }
};
} // namespace

// The complementary S forming recipe (ENV dot order, Eq 24): X.S extended + the dot-site integral terms.
// Env order: parity is in the 4×4 dot → pure reduction (one transpose flag for X.A^T). `bx` must outlive
// the recipe (it holds the srcs).
void comp_S_recipe_env(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const std::vector<int>& externals,
                       const BSBlock& bx,
                       const SiteOperators& so,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const int ne = static_cast<int>(externals.size());
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](int i, int s, const BlockSparseOp& src, const DenseMatrix& D, double w, bool tr) {
        recipe.push_back({{i, s, 0, 0}, dotid(D), &src, w, tr, false, false, /*family S*/ 3}); // env: parity in dot
    };
    for (int ii = 0; ii < ne; ++ii)
        for (int s = 0; s < 2; ++s) {
            const int i = externals[ii];
            rec(i, s, X.S.m.at({i, s}), oP, 1.0, false);
            const double hip = ints.h(i, p, s);
            if (hip != 0.0)
                rec(i, s, bx.IX, oa[s], 0.5 * hip, false);
            for (int t = 0; t < 2; ++t) {
                for (int gk : Sorb)
                    for (int gl : Sorb) { // j=p
                        const double v = ints.v(i, p, gk, gl, s, t);
                        if (v == 0.0)
                            continue;
                        const Fetched2 f = fetch_B(X, {gk, gl, t, t}); // base-only store (KY09 §III.A)
                        if (f.op)
                            rec(i, s, *f.op, oa[s], v * f.sign, f.tr);
                    }
                for (int gj : Sorb)
                    for (int gl : Sorb) { // k=p (X.A^T)
                        const double v = ints.v(i, gj, p, gl, s, t);
                        if (v == 0.0)
                            continue;
                        const Fetched2 f = fetch_A(X, {gj, gl, s, t});
                        if (f.op)
                            rec(i, s, *f.op, oc[t], v * f.sign, !f.tr);
                    }
                for (int gj : Sorb)
                    for (int gk : Sorb) { // l=p
                        const double v = ints.v(i, gj, gk, p, s, t);
                        if (v == 0.0)
                            continue;
                        const Fetched2 f = fetch_B(X, {gk, gj, t, s});
                        if (f.op)
                            rec(i, s, *f.op, oa[t], -v * f.sign, f.tr);
                    }
                for (int gj : Sorb) { // {k,l}=p
                    const double v = ints.v(i, gj, p, p, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.des(loc(X, gj), s), matmul(matmul(oc[t], oa[t]), oP), v, false);
                }
                for (int gl : Sorb) { // {j,k}=p
                    const double v = ints.v(i, p, p, gl, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.des(loc(X, gl), t), matmul(matmul(oc[t], oP), oa[s]), v, false);
                }
                for (int gk : Sorb) { // {j,l}=p
                    const double v = ints.v(i, p, gk, p, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.cre(loc(X, gk), t), matmul(matmul(oP, oa[t]), oa[s]), v, false);
                }
                const double vppp = ints.v(i, p, p, p, s, t);
                if (vppp != 0.0)
                    rec(i, s, bx.IX, matmul(matmul(oc[t], oa[t]), oa[s]), vppp, false);
            }
        }
}

// SYS dot order counterpart: the dot folds the JW block parity via bs_diag_mul_left/right(bx.PX,·); since
// bx.PX is sector-constant ((-1)^N), that is a per-sector-block scalar ±1 folded into the WEIGHT
// (parBra/parKet) — still a pure reduction over the stored compop.
void comp_S_recipe_sys(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const std::vector<int>& externals,
                       const BSBlock& bx,
                       const SiteOperators& so,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Idot = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const int ne = static_cast<int>(externals.size());
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec =
        [&](int i, int s, const BlockSparseOp& src, const DenseMatrix& D, double w, bool tr, bool parBra, bool parKet) {
            recipe.push_back({{i, s, 0, 0}, dotid(D), &src, w, tr, parBra, parKet, /*family S*/ 3});
        };
    for (int ii = 0; ii < ne; ++ii)
        for (int s = 0; s < 2; ++s) {
            const int i = externals[ii];
            rec(i, s, X.S.m.at({i, s}), Idot, 1.0, false, false, false);
            const double hip = ints.h(i, p, s);
            if (hip != 0.0)
                rec(i, s, bx.PX, oa[s], 0.5 * hip, false, false, false);
            for (int t = 0; t < 2; ++t) {
                // Base-only store (KY09 §III.A): non-canonical B reads become canonical + transpose; the
                // par flags anchor to the STORED matrix (M = op_tr(P_pb·S·P_pk)), so a fetched
                // transpose flips tr AND swaps parBra↔parKet. A partners are a pure sign.
                for (int gk : Sorb)
                    for (int gl : Sorb) { // j=p : diag_mul_right(X.B, PX) → parKet
                        const double v = ints.v(i, p, gk, gl, s, t);
                        if (v == 0.0)
                            continue;
                        const Fetched2 f = fetch_B(X, {gk, gl, t, t});
                        if (f.op)
                            rec(i, s, *f.op, oa[s], v, f.tr, f.tr, !f.tr);
                    }
                for (int gj : Sorb)
                    for (int gl : Sorb) { // k=p : diag_mul_left(PX, X.A^T) → transpose + parity(X.A.ket)
                        const double v = ints.v(i, gj, p, gl, s, t);
                        if (v == 0.0)
                            continue;
                        const Fetched2 f = fetch_A(X, {gj, gl, s, t});
                        if (f.op)
                            rec(i, s, *f.op, oc[t], v * f.sign, true, false, true);
                    }
                for (int gj : Sorb)
                    for (int gk : Sorb) { // l=p : diag_mul_left(PX, X.B) → parBra
                        const double v = ints.v(i, gj, gk, p, s, t);
                        if (v == 0.0)
                            continue;
                        const Fetched2 f = fetch_B(X, {gk, gj, t, s});
                        if (f.op)
                            rec(i, s, *f.op, oa[t], -v, f.tr, !f.tr, f.tr);
                    }
                for (int gj : Sorb) { // {k,l}=p : bx.des, no parity
                    const double v = ints.v(i, gj, p, p, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.des(loc(X, gj), s), matmul(oc[t], oa[t]), v, false, false, false);
                }
                for (int gl : Sorb) { // {j,k}=p : diag_mul_right(diag_mul_left(PX, des), PX) → parBra+parKet
                    const double v = ints.v(i, p, p, gl, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.des(loc(X, gl), t), matmul(oc[t], oa[s]), v, false, true, true);
                }
                for (int gk : Sorb) { // {j,l}=p : bx.cre, no parity
                    const double v = ints.v(i, p, gk, p, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.cre(loc(X, gk), t), matmul(oa[t], oa[s]), v, false, false, false);
                }
                const double vppp = ints.v(i, p, p, p, s, t);
                if (vppp != 0.0)
                    rec(i, s, bx.PX, matmul(matmul(oc[t], oa[t]), oa[s]), vppp, false, false, false);
            }
        }
}

namespace {
// The dot-extended complementary P/Q of a block, keyed per external pair: X's own operator on the
// identity dot (borrowed) and the terms with one or two of the summed indices on the site p.
// P_ij^{st} = ½ Σ_kl (ik|jl) a_lt a_ks and Q_ij^{st} = δ_st Σ_kl,λ (ij|kl) a†_kλ a_lλ − Σ_kl (il|kj)
// a†_kt a_ls over k, l ∈ X ∪ {p}. Base-only: P for μ_i < μ_j, Q for μ_i ≤ μ_j (μ = 2·orb + spin);
// above one rank only this rank's pairs. rec(family, key, term class, orbital in X, u, v, weight);
// l_first: the P terms with l = p before those with k = p.
template <class Rec, class Borrow>
void comp_PQ_terms(const RenormBlock& X,
                   int p,
                   const Integrals& ints,
                   const std::vector<int>& externals,
                   bool l_first,
                   Rec&& rec,
                   Borrow&& borrow) {
    const std::vector<int>& Sorb = X.e.orbs;
    const int np = compop_mpi().size, rank = compop_mpi().rank;
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const int mi = i * 2 + s, mj = j * 2 + t;
                    if (mi > mj)
                        continue;
                    if (np > 1 && compop_pair_owner(mi, mj) != rank)
                        continue;
                    const std::array<int, 4> k{i, j, s, t};
                    if (mi < mj) { // P
                        borrow(5, k, X.P.m.at(k));
                        auto k_on_site = [&] {
                            for (int l : Sorb) {
                                const double v = ints.v(i, p, j, l, s, t);
                                if (v != 0.0)
                                    rec(5, k, 0, l, t, s, 0.5 * v);
                            }
                        };
                        auto l_on_site = [&] {
                            for (int kk : Sorb) {
                                const double v = ints.v(i, kk, j, p, s, t);
                                if (v != 0.0)
                                    rec(5, k, 1, kk, s, t, 0.5 * v);
                            }
                        };
                        if (l_first) {
                            l_on_site();
                            k_on_site();
                        }
                        else {
                            k_on_site();
                            l_on_site();
                        }
                        const double v = ints.v(i, p, j, p, s, t); // k = l = p
                        if (v != 0.0)
                            rec(5, k, 2, -1, t, s, 0.5 * v);
                    }
                    borrow(6, k, X.Q.m.at(k)); // Q
                    if (s == t)
                        for (int lam = 0; lam < 2; ++lam) {
                            for (int l : Sorb) { // k = p
                                const double v = ints.v(i, j, p, l, s, lam);
                                if (v != 0.0)
                                    rec(6, k, 3, l, lam, lam, v);
                            }
                            for (int kk : Sorb) { // l = p
                                const double v = ints.v(i, j, kk, p, s, lam);
                                if (v != 0.0)
                                    rec(6, k, 4, kk, lam, lam, v);
                            }
                            const double vpp = ints.v(i, j, p, p, s, lam); // k = l = p
                            if (vpp != 0.0)
                                rec(6, k, 5, -1, lam, lam, vpp);
                        }
                    for (int l : Sorb) { // exchange, k = p
                        const double v = ints.v(i, l, p, j, s, t);
                        if (v != 0.0)
                            rec(6, k, 3, l, s, t, -v);
                    }
                    for (int kk : Sorb) { // exchange, l = p
                        const double v = ints.v(i, p, kk, j, s, t);
                        if (v != 0.0)
                            rec(6, k, 4, kk, t, s, -v);
                    }
                    const double v2 = ints.v(i, p, p, j, s, t); // exchange, k = l = p
                    if (v2 != 0.0)
                        rec(6, k, 5, -1, t, s, -v2);
                }
}
} // namespace

// The complementary P/Q forming recipe (ENV dot order): the parity lives in the 4×4 dot, so every
// cross term is a plain reduction over X's cre/des and the identity.
void comp_PQ_recipe_env(const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const BSBlock& bx,
                        const SiteOperators& so,
                        std::vector<SContrib>& recipe,
                        std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    DotIndex didx(dots);
    const int dI = didx.id(so.identity.to_dense());
    std::array<int, 2> Pa, aP, cP;            // oP·a_s, a_s·oP, a†_s·oP
    std::array<std::array<int, 2>, 2> aa, ca; // a_u·a_v, a†_u·a_v
    for (int u = 0; u < 2; ++u) {
        Pa[u] = didx.id(matmul(oP, oa[u]));
        aP[u] = didx.id(matmul(oa[u], oP));
        cP[u] = didx.id(matmul(oc[u], oP));
        for (int v = 0; v < 2; ++v) {
            aa[u][v] = didx.id(matmul(oa[u], oa[v]));
            ca[u][v] = didx.id(matmul(oc[u], oa[v]));
        }
    }
    auto borrow = [&](int fam, const std::array<int, 4>& k, const BlockSparseOp& src) {
        SContrib c{k, dI, &src, 1.0, false, false, false, fam};
        c.borrow = true;
        recipe.push_back(c);
    };
    // term class: 0 = a_lu on X with oP·a_v, 1 = a_ku on X with a_v·oP, 2 = a_u·a_v on the site,
    // 3 = a_lu on X with a†_v·oP, 4 = a†_ku on X with oP·a_v, 5 = a†_u·a_v on the site
    auto rec = [&](int fam, const std::array<int, 4>& k, int cls, int g, int u, int v, double w) {
        const BlockSparseOp* src = nullptr;
        int did = 0;
        switch (cls) {
            case 0:
                src = &bx.des(loc(X, g), u);
                did = Pa[v];
                break;
            case 1:
                src = &bx.des(loc(X, g), u);
                did = aP[v];
                break;
            case 2:
                src = &bx.IX;
                did = aa[u][v];
                break;
            case 3:
                src = &bx.des(loc(X, g), u);
                did = cP[v];
                break;
            case 4:
                src = &bx.cre(loc(X, g), u);
                did = Pa[v];
                break;
            default:
                src = &bx.IX;
                did = ca[u][v];
                break;
        }
        recipe.push_back({k, did, src, w, false, false, false, fam});
    };
    comp_PQ_terms(X, p, ints, externals, /*l_first=*/false, rec, borrow);
}

// SYS dot order counterpart: a cross term with one index in X carries the block parity on the side
// of the site operator, a per-sector sign folded into the weight (parBra/parKet).
void comp_PQ_recipe_sys(const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const BSBlock& bx,
                        const SiteOperators& so,
                        std::vector<SContrib>& recipe,
                        std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    DotIndex didx(dots);
    const int dI = didx.id(so.identity.to_dense());
    std::array<int, 2> a, c;                  // a_s, a†_s
    std::array<std::array<int, 2>, 2> aa, ca; // a_u·a_v, a†_u·a_v
    for (int u = 0; u < 2; ++u) {
        a[u] = didx.id(oa[u]);
        c[u] = didx.id(oc[u]);
        for (int v = 0; v < 2; ++v) {
            aa[u][v] = didx.id(matmul(oa[u], oa[v]));
            ca[u][v] = didx.id(matmul(oc[u], oa[v]));
        }
    }
    auto borrow = [&](int fam, const std::array<int, 4>& k, const BlockSparseOp& src) {
        SContrib e{k, dI, &src, 1.0, false, false, false, fam};
        e.borrow = true;
        recipe.push_back(e);
    };
    // term class as in comp_PQ_recipe_env; PX·op → parBra, op·PX → parKet
    auto rec = [&](int fam, const std::array<int, 4>& k, int cls, int g, int u, int v, double w) {
        switch (cls) {
            case 0: // a_lu on X, a_v on the site: op·PX
                recipe.push_back({k, a[v], &bx.des(loc(X, g), u), w, false, false, true, fam});
                break;
            case 1: // a_ku on X, a_v on the site: PX·op
                recipe.push_back({k, a[v], &bx.des(loc(X, g), u), w, false, true, false, fam});
                break;
            case 2:
                recipe.push_back({k, aa[u][v], &bx.IX, w, false, false, false, fam});
                break;
            case 3: // a_lu on X, a†_v on the site: PX·op
                recipe.push_back({k, c[v], &bx.des(loc(X, g), u), w, false, true, false, fam});
                break;
            case 4: // a†_ku on X, a_v on the site: op·PX
                recipe.push_back({k, a[v], &bx.cre(loc(X, g), u), w, false, false, true, fam});
                break;
            default:
                recipe.push_back({k, ca[u][v], &bx.IX, w, false, false, false, fam});
                break;
        }
    };
    comp_PQ_terms(X, p, ints, externals, /*l_first=*/true, rec, borrow);
}

// The folded block Hamiltonian H forming recipe (ENV dot order, keep_h_fold=true): the centre-site h, the
// renormalized H^Rb, and the c2<->Rb internal coupling (cre·comp_S, S_p·cre, A·comp_P, B·comp_Q + their
// h.c. transposes). Env order: parity is in the dot → pure reduction (transpose flag only). The 4×4 dots
// (block_hamiltonian / comp_S/P/Q on the centre site) carry the integrals. Mirrors the H of
// build_env_dotblocks(keep_h_fold=true) term-for-term. `bx` must outlive the recipe (it holds the srcs).
void comp_H_recipe_env(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const BSBlock& bx,
                       const SiteOperators& so,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots) {
    const DenseMatrix oP = so.parity.to_dense();
    const DenseMatrix oI = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const ExplicitBlock dp = build_explicit_block({p});
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](const BlockSparseOp& src, const DenseMatrix& D, double w, bool tr) {
        recipe.push_back({{0, 0, 0, 0}, dotid(D), &src, w, tr, false, false, /*family H*/ 4});
    };
    rec(bx.IX, block_hamiltonian(dp, ints), 1.0, false); // h_c2 (centre-site Hamiltonian)
    rec(bx.H(), oI, 1.0, false);                         // H^Rb (renormalized matrix)
    for (int gi : Sorb)
        for (int s = 0; s < 2; ++s) {
            const DenseMatrix dotS = matmul(oP, comp_S(dp, ints, gi, s));
            rec(bx.cre(loc(X, gi), s), dotS, 1.0, false);
            rec(bx.cre(loc(X, gi), s), transpose(dotS), 1.0, true);
        }
    for (int s = 0; s < 2; ++s) {
        const DenseMatrix dotU = matmul(dp.cre[0][s], oP);
        rec(X.S.m.at({p, s}), dotU, 1.0, false);
        rec(X.S.m.at({p, s}), transpose(dotU), 1.0, true);
    }
    for (int gi : Sorb)
        for (int gj : Sorb)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    // Base-only store (KY09 §III.A): the (gi,gj)↔(gj,gi) full-pair loop still runs — only
                    // the reads redirect (A partner = sign, B partner = transpose; the B h.c. is
                    // covered by the swapped-pair iteration).
                    const Fetched2 fa = fetch_A(X, {gi, gj, s, t});
                    if (fa.op) {
                        const DenseMatrix Pd = comp_P(dp, ints, gi, gj, s, t);
                        rec(*fa.op, Pd, fa.sign, false);
                        rec(*fa.op, transpose(Pd), fa.sign, true);
                    }
                    const Fetched2 fb = fetch_B(X, {gi, gj, s, t});
                    if (fb.op)
                        rec(*fb.op, comp_Q(dp, ints, gi, gj, s, t), 1.0, fb.tr);
                }
}

// SYS dot order counterpart: the internal coupling folds the JW block parity (bs_diag_mul_right(·,PX) on
// the cre/S_p sources) → per-block ±1 in the weight (parKet), with the same transpose-h.c. terms.
void comp_H_recipe_sys(const RenormBlock& X,
                       int p,
                       const Integrals& ints,
                       const BSBlock& bx,
                       const SiteOperators& so,
                       std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots) {
    const DenseMatrix Idot = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const ExplicitBlock dp = build_explicit_block({p});
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](const BlockSparseOp& src, const DenseMatrix& D, double w, bool tr, bool parKet) {
        recipe.push_back({{0, 0, 0, 0}, dotid(D), &src, w, tr, false, parKet, /*family H*/ 4});
    };
    rec(bx.H(), Idot, 1.0, false, false);                       // H^Lb (renormalized matrix)
    rec(bx.IX, block_hamiltonian(dp, ints), 1.0, false, false); // h_c1 (centre-site Hamiltonian)
    for (int gi : Sorb)
        for (int s = 0; s < 2; ++s) {
            const DenseMatrix Sd = comp_S(dp, ints, gi, s); // Dcre = bs_diag_mul_right(cre, PX) → parKet
            rec(bx.cre(loc(X, gi), s), Sd, 1.0, false, true);
            rec(bx.cre(loc(X, gi), s), transpose(Sd), 1.0, true, true); // transpose(Dcre)
        }
    for (int s = 0; s < 2; ++s) {
        const DenseMatrix dc = dp.cre[0][s]; // Dsp = bs_diag_mul_right(S_p, PX) → parKet
        rec(X.S.m.at({p, s}), dc, -1.0, false, true);
        rec(X.S.m.at({p, s}), transpose(dc), -1.0, true, true);
    }
    for (int gi : Sorb)
        for (int gj : Sorb)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    // Base-only store (KY09 §III.A): see comp_H_recipe_env — reads redirect, sum unchanged.
                    const Fetched2 fa = fetch_A(X, {gi, gj, s, t});
                    if (fa.op) {
                        const DenseMatrix Pd = comp_P(dp, ints, gi, gj, s, t);
                        rec(*fa.op, Pd, fa.sign, false, false);
                        rec(*fa.op, transpose(Pd), fa.sign, true, false);
                    }
                    const Fetched2 fb = fetch_B(X, {gi, gj, s, t});
                    if (fb.op)
                        rec(*fb.op, comp_Q(dp, ints, gi, gj, s, t), 1.0, fb.tr, false);
                }
}

// The NORMAL families (cre, A=a†a†, B=a†a) forming recipe — appended DIRECTLY from the stored compop of X
// (no host bs_axpy / build_*_dotblocks materialization; complementary-operator references the stored operators). Each
// is SINGLE-contribution (one source × dot per key): the dot-extension of X's operators by the new site p. family tags
// cre=0, A=1, B=2. Mirrors the cre/A/B loops of build_{env,sys}_dotblocks term-for-term. ENV dot order (p first):
// parity lives in the dot → no parity flags.
void comp_normal_recipe_env(const RenormBlock& X,
                            int p,
                            const BSBlock& bx,
                            const SiteOperators& so,
                            std::vector<SContrib>& recipe,
                            std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const DenseMatrix oI = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    std::vector<int> orbs = Sorb;
    orbs.insert(orbs.begin(), p); // env: {p} ∪ X.orbs
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec = [&](int fam, std::array<int, 4> key, const BlockSparseOp& src, const DenseMatrix& D) {
        recipe.push_back({key, dotid(D), &src, 1.0, false, false, false, fam}); // coeff 1, no parity (env)
    };
    // --- normal a† (cre): a†_p = I_X ⊗ a†_p ; a†_i = o_P ⊗ a†_i^X ---
    for (int s = 0; s < 2; ++s)
        rec(0, {p, s, 0, 0}, bx.IX, oc[s]);
    for (int i : Sorb)
        for (int s = 0; s < 2; ++s)
            rec(0, {i, s, 0, 0}, bx.cre(loc(X, i), s), oP);
    // --- normal A=a†a†, B=a†a (i,j ∈ {p}∪X), base-only (KY09 §III.A): only the canonical half is
    // formed/projected/stored (source X.A/X.B at the SAME key is canonical too); consumers
    // regenerate partners via fetch_A/fetch_B. ---
    for (int gi : orbs)
        for (int gj : orbs)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const bool wantA = gi * 2 + s < gj * 2 + t, wantB = gi * 2 + s <= gj * 2 + t;
                    if (!wantB)
                        continue; // wantA ⊂ wantB
                    const bool ip = (gi == p), jp = (gj == p);
                    if (!ip && !jp) {
                        if (wantA)
                            rec(1, {gi, gj, s, t}, X.A.m.at({gi, gj, s, t}), oI);
                        rec(2, {gi, gj, s, t}, X.B.m.at({gi, gj, s, t}), oI);
                    }
                    else if (ip && !jp) {
                        if (wantA)
                            rec(1, {gi, gj, s, t}, bx.cre(loc(X, gj), t), matmul(oc[s], oP));
                        rec(2, {gi, gj, s, t}, bx.des(loc(X, gj), t), matmul(oc[s], oP));
                    }
                    else if (!ip && jp) {
                        if (wantA)
                            rec(1, {gi, gj, s, t}, bx.cre(loc(X, gi), s), matmul(oP, oc[t]));
                        rec(2, {gi, gj, s, t}, bx.cre(loc(X, gi), s), matmul(oP, oa[t]));
                    }
                    else {
                        if (wantA)
                            rec(1, {gi, gj, s, t}, bx.IX, matmul(oc[s], oc[t]));
                        rec(2, {gi, gj, s, t}, bx.IX, matmul(oc[s], oa[t]));
                    }
                }
}

// SYS dot order (p last): the dot folds the JW block parity via bs_diag_mul_left/right(bx.PX,·) → a
// per-sector-block scalar ±1 in the weight (parBra/parKet). Mirrors build_sys_dotblocks' cre/A/B loops.
void comp_normal_recipe_sys(const RenormBlock& X,
                            int p,
                            const BSBlock& bx,
                            const SiteOperators& so,
                            std::vector<SContrib>& recipe,
                            std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Idot = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    std::vector<int> orbs = Sorb;
    orbs.push_back(p); // sys: X.orbs ∪ {p}
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    auto rec =
        [&](int fam, std::array<int, 4> key, const BlockSparseOp& src, const DenseMatrix& D, bool parBra, bool parKet) {
            recipe.push_back({key, dotid(D), &src, 1.0, false, parBra, parKet, fam});
        };
    // --- normal a† (cre): a†_i^X ⊗ I ; P^X ⊗ a†_p ---
    for (int i : Sorb)
        for (int s = 0; s < 2; ++s)
            rec(0, {i, s, 0, 0}, bx.cre(loc(X, i), s), Idot, false, false);
    for (int s = 0; s < 2; ++s)
        rec(0, {p, s, 0, 0}, bx.PX, oc[s], false, false);
    // --- normal A,B, base-only (KY09 §III.A, see the env emitter); bs_diag_mul_right(·,PX)→parKet,
    // bs_diag_mul_left(PX,·)→parBra ---
    for (int gi : orbs)
        for (int gj : orbs)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const bool wantA = gi * 2 + s < gj * 2 + t, wantB = gi * 2 + s <= gj * 2 + t;
                    if (!wantB)
                        continue; // wantA ⊂ wantB
                    const bool ip = (gi == p), jp = (gj == p);
                    if (!ip && !jp) {
                        if (wantA)
                            rec(1, {gi, gj, s, t}, X.A.m.at({gi, gj, s, t}), Idot, false, false);
                        rec(2, {gi, gj, s, t}, X.B.m.at({gi, gj, s, t}), Idot, false, false);
                    }
                    else if (!ip && jp) { // gj=p : diag_mul_right(cre, PX) → parKet
                        if (wantA)
                            rec(1, {gi, gj, s, t}, bx.cre(loc(X, gi), s), oc[t], false, true);
                        rec(2, {gi, gj, s, t}, bx.cre(loc(X, gi), s), oa[t], false, true);
                    }
                    else if (ip && !jp) { // gi=p : diag_mul_left(PX, cre/des) → parBra
                        if (wantA)
                            rec(1, {gi, gj, s, t}, bx.cre(loc(X, gj), t), oc[s], true, false);
                        rec(2, {gi, gj, s, t}, bx.des(loc(X, gj), t), oc[s], true, false);
                    }
                    else { // both p
                        if (wantA)
                            rec(1, {gi, gj, s, t}, bx.IX, matmul(oc[s], oc[t]), false, false);
                        rec(2, {gi, gj, s, t}, bx.IX, matmul(oc[s], oa[t]), false, false);
                    }
                }
}

// filter_sh_recipe (declared in dotblocks_internal.hpp — SHARED by the grow and the matvec's comp-S,
// host and device): drop the S/H (family 3/4) contributions this rank does not own — an A/B (2-index)-sourced
// contribution belongs to its pair's OWNER rank, one from a replicated source (cre/des/S/H/IX/PX/site
// pieces) to rank 0 — so every contribution is counted exactly once across ranks. The projected/formed
// S/H come out PARTIAL and are completed by a rank merge / device reduce (grow: allreduce_grow_sh —
// the paper's "communication of Ŝp and Ĥ"; matvec-S: build_comp's S merge). The A/B outputs (family
// 1/2) are output-filtered in form_and_project_facs_gpu; cre stays replicated-compute. No-op at
// 1 rank. Sources are matched by ADDRESS against X's stored A/B (fetch_A/fetch_B return those).
void filter_sh_recipe(std::vector<SContrib>& recipe, const RenormBlock& X, bool zero_weight) {
    const MpiCtx& mpi = compop_mpi();
    if (mpi.size <= 1)
        return;
    std::unordered_map<const BlockSparseOp*, int> owner;
    for (const auto& kv : X.A.m)
        owner.emplace(&kv.second, compop_pair_owner(kv.first[0] * 2 + kv.first[2], kv.first[1] * 2 + kv.first[3]));
    for (const auto& kv : X.B.m)
        owner.emplace(&kv.second, compop_pair_owner(kv.first[0] * 2 + kv.first[2], kv.first[1] * 2 + kv.first[3]));
    // Single-orbital and S sources carry the store-distribution key (orbital, spin): assigning
    // their contributions to that owner means every rank reads only stores it owns — the
    // precondition for dropping the foreign replicas. (Truly replicated sources — H, IX, PX, the
    // site dots — miss this map and fall to rank 0 below; they are cheap and stay replicated.)
    for (std::size_t a = 0; a < X.e.orbs.size(); ++a)
        for (int s = 0; s < 2; ++s) {
            const int ow = compop_s_term_owner(X.e.orbs[a], s);
            if (a < X.cre.size())
                owner.emplace(&X.cre[a][s], ow);
            if (a < X.des.size())
                owner.emplace(&X.des[a][s], ow);
        }
    for (const auto& kv : X.S.m)
        owner.emplace(&kv.second, compop_s_term_owner(kv.first[0], kv.first[1]));
    std::vector<SContrib> kept;
    kept.reserve(recipe.size());
    for (SContrib c : recipe) {
        if (c.family == 3 || c.family == 4) {
            const auto it = owner.find(c.src);
            const int ow = it != owner.end() ? it->second : 0; // replicated source → rank 0
            if (ow != mpi.rank) {
                if (!zero_weight)
                    continue; // DROP (grow: the projection uniformizes the structure)
                c.w = 0.0;    // KEEP as zero (matvec: unprojected S needs rank-uniform structure → flat merge)
            }
        }
        kept.push_back(c);
    }
    recipe.swap(kept);
}

void comp_grow_recipe(const RenormBlock& X,
                      int p,
                      const Integrals& ints,
                      const std::vector<int>& externals,
                      const BSBlock& bx,
                      bool sysSide,
                      std::vector<SContrib>& recipe,
                      std::vector<DenseMatrix>& dots) {
    const SiteOperators so = make_site_operators();
    if (sysSide) {
        comp_normal_recipe_sys(X, p, bx, so, recipe, dots);             // cre/A/B (families 0/1/2)
        comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots); // S (family 3)
        comp_H_recipe_sys(X, p, ints, bx, so, recipe, dots);            // H (family 4)
    }
    else {
        comp_normal_recipe_env(X, p, bx, so, recipe, dots);
        comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots);
        comp_H_recipe_env(X, p, ints, bx, so, recipe, dots);
    }
    filter_sh_recipe(recipe, X); // multi-rank: partial S/H (owned contributions only)
}

std::map<std::pair<int, std::array<int, 4>>, DotOp> reduce_recipe_u1(
    const std::vector<SContrib>& recipe,
    const std::vector<DenseMatrix>& dots,
    const BSBlock& bx,
    bool shells,
    std::map<const double*, std::vector<CompFormRed>>* forms) {
    if (shells && !forms)
        throw std::invalid_argument("reduce_recipe_u1: shells need their forming reductions");
    // The contributions of each output operator, in recipe order (a recipe emits the contributions
    // of one output mostly in a row, so the last group is tried first).
    std::map<std::pair<int, std::array<int, 4>>, int> gidx;
    std::vector<std::vector<const SContrib*>> groups;
    int last = -1;
    std::pair<int, std::array<int, 4>> last_key;
    for (const SContrib& c : recipe) {
        if (last < 0 || c.family != last_key.first || c.key != last_key.second) {
            last_key = {c.family, c.key};
            const auto [it, fresh] = gidx.try_emplace(last_key, static_cast<int>(groups.size()));
            if (fresh)
                groups.emplace_back();
            last = it->second;
        }
        groups[static_cast<std::size_t>(last)].push_back(&c);
    }
    const int ng = static_cast<int>(groups.size());
    const long nsec = static_cast<long>(bx.secs.size());
    auto odd = [&](int sec) { return (bx.secs[static_cast<std::size_t>(sec)].q.n & 1) != 0; };
    std::vector<DotOp> ops(static_cast<std::size_t>(ng));
    std::vector<std::vector<std::pair<const double*, std::vector<CompFormRed>>>> gforms(forms ? ng : 0);
    // A formed factor: its dot, its place in the factor list, its block per sector pair and the
    // reductions per block.
    struct Formed {
        int did, fac;
        std::unordered_map<long, int> at;
        std::vector<std::vector<CompFormRed>> red;
    };
#pragma omp parallel for schedule(dynamic, 1)
    for (int g = 0; g < ng; ++g) {
        DotOp& O = ops[static_cast<std::size_t>(g)];
        O.secs = bx.secs;
        O.M = bx.M;
        std::vector<Formed> formed;
        for (const SContrib* cp : groups[static_cast<std::size_t>(g)]) {
            const SContrib& c = *cp;
            if (c.borrow) {
                Fac f;
                f.src = c.src;
                f.dot = dots[static_cast<std::size_t>(c.did)];
                f.coeff = c.w;
                O.facs.push_back(std::move(f));
                continue;
            }
            int fi = -1;
            for (std::size_t e = 0; e < formed.size(); ++e)
                if (formed[e].did == c.did) {
                    fi = static_cast<int>(e);
                    break;
                }
            if (fi < 0) {
                Fac f;
                f.dot = dots[static_cast<std::size_t>(c.did)];
                f.coeff = 1.0;
                O.facs.push_back(std::move(f));
                formed.push_back({c.did, static_cast<int>(O.facs.size()) - 1, {}, {}});
                fi = static_cast<int>(formed.size()) - 1;
            }
            Formed& F = formed[static_cast<std::size_t>(fi)];
            BlockSparseOp& dst = O.facs[static_cast<std::size_t>(F.fac)].block;
            const BlockSparseOp& src = *c.src;
            if (!shells && c.w != 0.0 && src.shell())
                throw std::runtime_error("reduce_recipe_u1: a stub source has no values to materialize");
            for (int x = 0; x < src.nblocks(); ++x) {
                const int sb = src.bra[static_cast<std::size_t>(x)], sk = src.ket[static_cast<std::size_t>(x)];
                const int ob = c.tr ? sk : sb, ok = c.tr ? sb : sk;
                const int rows = c.tr ? src.bcols(x) : src.brows(x);
                const int cols = c.tr ? src.brows(x) : src.bcols(x);
                // the weight with the sector parities of the stored block
                const double w = ((c.parBra && odd(sb)) != (c.parKet && odd(sk))) ? -c.w : c.w;
                const DenseMatrix& m = src.blk[static_cast<std::size_t>(x)];
                const auto [it, fresh] = F.at.try_emplace(ob * nsec + ok, dst.nblocks());
                const int b = it->second;
                if (fresh) {
                    dst.bra.push_back(ob);
                    dst.ket.push_back(ok);
                    if (forms)
                        F.red.emplace_back();
                    if (shells) {
                        dst.blk.emplace_back(std::min(rows, cols), 1, 0.0);
                        dst.vrows.push_back(rows);
                        dst.vcols.push_back(cols);
                    }
                    else if (c.w == 0.0) {
                        dst.blk.emplace_back(rows, cols, 0.0);
                    }
                    else {
                        DenseMatrix nb(rows, cols, 0.0);
                        for (int r = 0; r < rows; ++r)
                            for (int q = 0; q < cols; ++q)
                                nb(r, q) = (c.tr ? m(q, r) : m(r, q)) * w;
                        dst.blk.push_back(std::move(nb));
                    }
                }
                else if (!shells && c.w != 0.0) {
                    DenseMatrix& d = dst.blk[static_cast<std::size_t>(b)];
                    for (int r = 0; r < rows; ++r)
                        for (int q = 0; q < cols; ++q)
                            d(r, q) += w * (c.tr ? m(q, r) : m(r, q));
                }
                // A zero weight (a contribution another rank owns) keeps the structure only and
                // never reads the source.
                if (c.w == 0.0)
                    continue;
                if (shells && ob == ok) { // the block diagonal (the preconditioner)
                    DenseMatrix& d = dst.blk[static_cast<std::size_t>(b)];
                    const int n = std::min(d.rows(), std::min(rows, cols));
                    if (src.shell())
                        for (int i = 0; i < n; ++i)
                            d(i, 0) += w * m(i, 0);
                    else
                        for (int i = 0; i < n; ++i)
                            d(i, 0) += w * m(i, i);
                }
                if (forms)
                    F.red[static_cast<std::size_t>(b)].push_back(
                        {m.data().data(), w, c.tr ? 1 : 0, dst.brows(b), dst.bcols(b)});
            }
        }
        if (forms)
            for (Formed& F : formed) {
                const BlockSparseOp& blk = O.facs[static_cast<std::size_t>(F.fac)].block;
                for (int b = 0; b < blk.nblocks(); ++b)
                    gforms[static_cast<std::size_t>(g)].emplace_back(blk.blk[static_cast<std::size_t>(b)].data().data(),
                                                                     std::move(F.red[static_cast<std::size_t>(b)]));
            }
    }
    std::map<std::pair<int, std::array<int, 4>>, DotOp> out;
    for (const auto& [k, g] : gidx)
        out.emplace_hint(out.end(), k, std::move(ops[static_cast<std::size_t>(g)]));
    if (forms)
        for (auto& gf : gforms)
            for (auto& [ptr, red] : gf)
                (*forms)[ptr] = std::move(red);
    return out;
}

std::map<std::array<int, 2>, DotOp> comp_S_facs(const RenormBlock& X,
                                                int p,
                                                const Integrals& ints,
                                                const std::vector<int>& externals,
                                                const BSBlock& bx,
                                                bool sysSide,
                                                bool shells,
                                                std::map<const double*, std::vector<CompFormRed>>* forms) {
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _t("compS/recipe");
        const SiteOperators so = make_site_operators();
        if (sysSide)
            comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots);
        else
            comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots);
        filter_sh_recipe(recipe, X, /*zero_weight=*/true);
    }
    CProfScope _t("compS/reduce");
    auto ops = reduce_recipe_u1(recipe, dots, bx, shells, forms);
    std::map<std::array<int, 2>, DotOp> S;
    for (auto& [fk, O] : ops)
        S.emplace_hint(S.end(), std::array<int, 2>{fk.second[0], fk.second[1]}, std::move(O));
    return S;
}

CompPQFacs comp_PQ_facs(const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const BSBlock& bx,
                        bool sysSide,
                        bool shells,
                        std::map<const double*, std::vector<CompFormRed>>* forms) {
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _t("compPQ/recipe");
        const SiteOperators so = make_site_operators();
        if (sysSide)
            comp_PQ_recipe_sys(X, p, ints, externals, bx, so, recipe, dots);
        else
            comp_PQ_recipe_env(X, p, ints, externals, bx, so, recipe, dots);
    }
    CProfScope _t("compPQ/reduce");
    auto ops = reduce_recipe_u1(recipe, dots, bx, shells, forms);
    // every canonical key is present; another rank's pairs stay empty
    CompPQFacs out;
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    if (i * 2 + s < j * 2 + t)
                        out.P[{i, j, s, t}];
                    if (i * 2 + s <= j * 2 + t)
                        out.Q[{i, j, s, t}];
                }
    for (auto& [fk, O] : ops)
        (fk.first == 5 ? out.P : out.Q).at(fk.second) = std::move(O);
    return out;
}

} // namespace compop
