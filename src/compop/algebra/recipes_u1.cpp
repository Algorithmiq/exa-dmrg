// U(1) forming recipes: the normal cre/A/B, complementary-S and folded-H contributions of a grown block as
// SContrib reductions over the stored operators, and the multi-rank owner filter of the S/H contributions.
#include "compop/algebra/dotblocks_internal.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "compop/comm/mpi.hpp" // compop_pair_owner / compop_s_term_owner — the S/H owner filter
#include "compop/core/site.hpp"
#include "compop/store/renorm_block.hpp"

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
// Env order: parity is in the 4×4 dot → pure reduction (one transpose flag for X.A^T). Mirrors the S loop
// of build_env_dotblocks term-for-term. `bx` must outlive the recipe (it holds the srcs).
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
// (parBra/parKet) — still a pure reduction over the stored compop. Mirrors the S loop of build_sys_dotblocks.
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

// filter_sh_recipe (declared in dotblocks_internal.hpp — SHARED by the grow AND the matvec-S GPU
// forming): drop the S/H (family 3/4) contributions this rank does not own — an A/B (2-index)-sourced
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

} // namespace compop
