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

// U(1) forming recipes: the normal cre/A/B, complementary S/P/Q and folded-H contributions of a grown block
// as SContrib reductions over the stored operators, the multi-rank owner filter of the S/H contributions,
// and the matvec's complementary factor lists reduced from them.
#include "compop/algebra/dotblocks_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compop/core/site.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

namespace {

// The recipes below are the U(1) ones; their stores are read under the U(1) rules.
const SymmetryRules& u1_rules() {
    return symmetry_rules(SymMode::U1);
}

// Builds a recipe in independent chunks on the threads and appends them in chunk order. A chunk's
// contributions carry an index into `cand` as their dot; the ids into the shared pool are assigned
// in the appended order, so the recipe and the dot ids equal a serial build's.
template <class Build>
void build_chunked(int nchunk,
                   const std::vector<DenseMatrix>& cand,
                   std::vector<DenseMatrix>& dots,
                   std::vector<SContrib>& recipe,
                   const Build& build) {
    std::vector<std::vector<SContrib>> part(static_cast<std::size_t>(nchunk));
    std::vector<std::exception_ptr> err(static_cast<std::size_t>(nchunk));
#pragma omp parallel for schedule(dynamic, 1)
    for (int q = 0; q < nchunk; ++q) {
        try {
            build(q, part[static_cast<std::size_t>(q)]);
        }
        catch (...) {
            err[static_cast<std::size_t>(q)] = std::current_exception();
        }
    }
    for (const std::exception_ptr& e : err)
        if (e)
            std::rethrow_exception(e);
    DotIndex didx(dots);
    std::vector<int> id(cand.size(), -1);
    std::size_t n = recipe.size();
    for (const std::vector<SContrib>& pc : part)
        n += pc.size();
    recipe.reserve(n);
    for (std::vector<SContrib>& pc : part)
        for (SContrib& c : pc) {
            int& d = id[static_cast<std::size_t>(c.did)];
            if (d < 0)
                d = didx.id(cand[static_cast<std::size_t>(c.did)]);
            c.did = d;
            recipe.push_back(c);
        }
}
} // namespace

// The complementary S forming recipe, env dot order: X's S extended by the site and the terms with one
// to three of the summed indices on the site.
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
    // The dots: P, a_s, a†_t, then per t the {k,l}=p product and per (s,t) the {j,k}, {j,l} and
    // {j,k,l}=p products.
    std::vector<DenseMatrix> cand = {oP, oa[0], oa[1], oc[0], oc[1]};
    for (int t = 0; t < 2; ++t)
        cand.push_back(matmul(matmul(oc[t], oa[t]), oP));
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            cand.push_back(matmul(matmul(oc[t], oP), oa[s]));
            cand.push_back(matmul(matmul(oP, oa[t]), oa[s]));
            cand.push_back(matmul(matmul(oc[t], oa[t]), oa[s]));
        }
    const auto d_a = [](int s) { return 1 + s; };
    const auto d_c = [](int t) { return 3 + t; };
    const auto d_kl = [](int t) { return 5 + t; };
    const auto d_st = [](int s, int t, int k) { return 7 + 3 * (2 * s + t) + k; };
    build_chunked(2 * ne, cand, dots, recipe, [&](int q, std::vector<SContrib>& part) {
        const int ii = q / 2, s = q % 2;
        auto rec = [&](int ki, int ks, const BlockSparseOp& src, int d, double w, bool tr) {
            part.push_back({{ki, ks, 0, 0}, d, &src, w, tr, false, false, recipe_code(Fam::S)}); // env: parity in dot
        };
        const int i = externals[ii];
        rec(i, s, X.S.m.at({i, s}), 0, 1.0, false);
        const double hip = ints.h(i, p, s);
        if (hip != 0.0)
            rec(i, s, bx.IX, d_a(s), 0.5 * hip, false);
        for (int t = 0; t < 2; ++t) {
            for (int gk : Sorb)
                for (int gl : Sorb) { // j=p
                    const double v = ints.v(i, p, gk, gl, s, t);
                    if (v == 0.0)
                        continue;
                    const Fetched2 f = fetch_B(u1_rules(), X, {gk, gl, t, t}); // base-only store (KY09 §III.A)
                    if (f.op)
                        rec(i, s, *f.op, d_a(s), v * f.sign, f.tr);
                }
            for (int gj : Sorb)
                for (int gl : Sorb) { // k=p (X.A^T)
                    const double v = ints.v(i, gj, p, gl, s, t);
                    if (v == 0.0)
                        continue;
                    const Fetched2 f = fetch_A(u1_rules(), X, {gj, gl, s, t});
                    if (f.op)
                        rec(i, s, *f.op, d_c(t), v * f.sign, !f.tr);
                }
            for (int gj : Sorb)
                for (int gk : Sorb) { // l=p
                    const double v = ints.v(i, gj, gk, p, s, t);
                    if (v == 0.0)
                        continue;
                    const Fetched2 f = fetch_B(u1_rules(), X, {gk, gj, t, s});
                    if (f.op)
                        rec(i, s, *f.op, d_a(t), -v * f.sign, f.tr);
                }
            for (int gj : Sorb) { // {k,l}=p
                const double v = ints.v(i, gj, p, p, s, t);
                if (v != 0.0)
                    rec(i, s, bx.des(loc(X, gj), s), d_kl(t), v, false);
            }
            for (int gl : Sorb) { // {j,k}=p
                const double v = ints.v(i, p, p, gl, s, t);
                if (v != 0.0)
                    rec(i, s, bx.des(loc(X, gl), t), d_st(s, t, 0), v, false);
            }
            for (int gk : Sorb) { // {j,l}=p
                const double v = ints.v(i, p, gk, p, s, t);
                if (v != 0.0)
                    rec(i, s, bx.cre(loc(X, gk), t), d_st(s, t, 1), v, false);
            }
            const double vppp = ints.v(i, p, p, p, s, t);
            if (vppp != 0.0)
                rec(i, s, bx.IX, d_st(s, t, 2), vppp, false);
        }
    });
}

// The sys dot order counterpart: the dot folds the JW block parity via bs_diag_mul_left/right(bx.PX,·); since
// bx.PX is sector-constant ((-1)^N), that is a per-sector-block scalar ±1 folded into the weight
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
    // The dots: 1, a_s, a†_t, then per t the {k,l}=p product and per (s,t) the {j,k}, {j,l} and
    // {j,k,l}=p products.
    std::vector<DenseMatrix> cand = {Idot, oa[0], oa[1], oc[0], oc[1]};
    for (int t = 0; t < 2; ++t)
        cand.push_back(matmul(oc[t], oa[t]));
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            cand.push_back(matmul(oc[t], oa[s]));
            cand.push_back(matmul(oa[t], oa[s]));
            cand.push_back(matmul(matmul(oc[t], oa[t]), oa[s]));
        }
    const auto d_a = [](int s) { return 1 + s; };
    const auto d_c = [](int t) { return 3 + t; };
    const auto d_kl = [](int t) { return 5 + t; };
    const auto d_st = [](int s, int t, int k) { return 7 + 3 * (2 * s + t) + k; };
    build_chunked(2 * ne, cand, dots, recipe, [&](int q, std::vector<SContrib>& part) {
        const int ii = q / 2, s = q % 2;
        auto rec = [&](int ki, int ks, const BlockSparseOp& src, int d, double w, bool tr, bool parBra, bool parKet) {
            part.push_back({{ki, ks, 0, 0}, d, &src, w, tr, parBra, parKet, recipe_code(Fam::S)});
        };
        const int i = externals[ii];
        rec(i, s, X.S.m.at({i, s}), 0, 1.0, false, false, false);
        const double hip = ints.h(i, p, s);
        if (hip != 0.0)
            rec(i, s, bx.PX, d_a(s), 0.5 * hip, false, false, false);
        for (int t = 0; t < 2; ++t) {
            // Base-only store (KY09 §III.A): non-canonical B reads become canonical + transpose; the
            // par flags anchor to the stored matrix (M = op_tr(P_pb·S·P_pk)), so a fetched
            // transpose flips tr and swaps parBra↔parKet. A partners are a pure sign.
            for (int gk : Sorb)
                for (int gl : Sorb) { // j=p : diag_mul_right(X.B, PX) → parKet
                    const double v = ints.v(i, p, gk, gl, s, t);
                    if (v == 0.0)
                        continue;
                    const Fetched2 f = fetch_B(u1_rules(), X, {gk, gl, t, t});
                    if (f.op)
                        rec(i, s, *f.op, d_a(s), v, f.tr, f.tr, !f.tr);
                }
            for (int gj : Sorb)
                for (int gl : Sorb) { // k=p : diag_mul_left(PX, X.A^T) → transpose + parity(X.A.ket)
                    const double v = ints.v(i, gj, p, gl, s, t);
                    if (v == 0.0)
                        continue;
                    const Fetched2 f = fetch_A(u1_rules(), X, {gj, gl, s, t});
                    if (f.op)
                        rec(i, s, *f.op, d_c(t), v * f.sign, true, false, true);
                }
            for (int gj : Sorb)
                for (int gk : Sorb) { // l=p : diag_mul_left(PX, X.B) → parBra
                    const double v = ints.v(i, gj, gk, p, s, t);
                    if (v == 0.0)
                        continue;
                    const Fetched2 f = fetch_B(u1_rules(), X, {gk, gj, t, s});
                    if (f.op)
                        rec(i, s, *f.op, d_a(t), -v, f.tr, !f.tr, f.tr);
                }
            for (int gj : Sorb) { // {k,l}=p : bx.des, no parity
                const double v = ints.v(i, gj, p, p, s, t);
                if (v != 0.0)
                    rec(i, s, bx.des(loc(X, gj), s), d_kl(t), v, false, false, false);
            }
            for (int gl : Sorb) { // {j,k}=p : diag_mul_right(diag_mul_left(PX, des), PX) → parBra+parKet
                const double v = ints.v(i, p, p, gl, s, t);
                if (v != 0.0)
                    rec(i, s, bx.des(loc(X, gl), t), d_st(s, t, 0), v, false, true, true);
            }
            for (int gk : Sorb) { // {j,l}=p : bx.cre, no parity
                const double v = ints.v(i, p, gk, p, s, t);
                if (v != 0.0)
                    rec(i, s, bx.cre(loc(X, gk), t), d_st(s, t, 1), v, false, false, false);
            }
            const double vppp = ints.v(i, p, p, p, s, t);
            if (vppp != 0.0)
                rec(i, s, bx.PX, d_st(s, t, 2), vppp, false, false, false);
        }
    });
}

void comp_S_groups_u1(const RenormBlock& X,
                      int p,
                      const Integrals& ints,
                      const std::vector<int>& externals,
                      const BSBlock& bx,
                      const SiteOperators& so,
                      bool sysSide,
                      std::vector<SContrib>& recipe,
                      std::vector<DenseMatrix>& dots,
                      std::vector<SGroup>& groups) {
    groups.clear();
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const int ne = static_cast<int>(externals.size());
    // The dots as comp_S_recipe_env / comp_S_recipe_sys number them.
    std::vector<DenseMatrix> cand = {sysSide ? so.identity.to_dense() : oP, oa[0], oa[1], oc[0], oc[1]};
    for (int t = 0; t < 2; ++t)
        cand.push_back(sysSide ? matmul(oc[t], oa[t]) : matmul(matmul(oc[t], oa[t]), oP));
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            cand.push_back(sysSide ? matmul(oc[t], oa[s]) : matmul(matmul(oc[t], oP), oa[s]));
            cand.push_back(sysSide ? matmul(oa[t], oa[s]) : matmul(matmul(oP, oa[t]), oa[s]));
            cand.push_back(matmul(matmul(oc[t], oa[t]), oa[s]));
        }
    const auto d_a = [](int s) { return 1 + s; };
    const auto d_c = [](int t) { return 3 + t; };
    const auto d_kl = [](int t) { return 5 + t; };
    const auto d_st = [](int s, int t, int k) { return 7 + 3 * (2 * s + t) + k; };
    const BlockSparseOp& one = sysSide ? bx.PX : bx.IX;
    // The rest of the recipe: X's own S, the site's own and the terms with two or three indices on p.
    build_chunked(2 * ne, cand, dots, recipe, [&](int q, std::vector<SContrib>& part) {
        const int ii = q / 2, s = q % 2;
        auto rec = [&](const BlockSparseOp& src, int d, double w, bool par) {
            part.push_back({{externals[ii], s, 0, 0}, d, &src, w, false, par, par, recipe_code(Fam::S)});
        };
        const int i = externals[ii];
        rec(X.S.m.at({i, s}), 0, 1.0, false);
        const double hip = ints.h(i, p, s);
        if (hip != 0.0)
            rec(one, d_a(s), 0.5 * hip, false);
        for (int t = 0; t < 2; ++t) {
            for (int gj : Sorb) { // {k,l}=p
                const double v = ints.v(i, gj, p, p, s, t);
                if (v != 0.0)
                    rec(bx.des(loc(X, gj), s), d_kl(t), v, false);
            }
            for (int gl : Sorb) { // {j,k}=p (sys: the block parity on both sides)
                const double v = ints.v(i, p, p, gl, s, t);
                if (v != 0.0)
                    rec(bx.des(loc(X, gl), t), d_st(s, t, 0), v, sysSide);
            }
            for (int gk : Sorb) { // {j,l}=p
                const double v = ints.v(i, p, gk, p, s, t);
                if (v != 0.0)
                    rec(bx.cre(loc(X, gk), t), d_st(s, t, 1), v, false);
            }
            const double vppp = ints.v(i, p, p, p, s, t);
            if (vppp != 0.0)
                rec(one, d_st(s, t, 2), vppp, false);
        }
    });
    if (Sorb.empty())
        return;
    // Class form. Members of every group: all ordered orbital pairs (a, b) of X, ascending; a group
    // reads those of its class's canonical keys (μ = 2·orbital + spin ascending).
    std::vector<int> so_(Sorb.begin(), Sorb.end());
    std::sort(so_.begin(), so_.end());
    const int n = static_cast<int>(so_.size());
    std::vector<int> pos(static_cast<std::size_t>(so_.back() + 1), -1);
    for (int a = 0; a < n; ++a)
        pos[static_cast<std::size_t>(so_[static_cast<std::size_t>(a)])] = a;
    const std::size_t nmem = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    const auto midx = [&](int x, int y) {
        return static_cast<std::size_t>(pos[static_cast<std::size_t>(x)]) * static_cast<std::size_t>(n)
               + static_cast<std::size_t>(pos[static_cast<std::size_t>(y)]);
    };
    // the group of (class kind/cs/ct, dot code, transpose, key spin s); the parities follow from the
    // term (sys) and are part of the group
    std::map<std::array<int, 8>, int> gix;
    auto group = [&](OpKind kind, int cs, int ct, int dcode, bool tr, bool pb, bool pk, int s) {
        const std::array<int, 8> k{static_cast<int>(kind), cs, ct, dcode, tr, pb, pk, s};
        const auto [it, fresh] = gix.try_emplace(k, static_cast<int>(groups.size()));
        if (fresh) {
            SGroup G;
            G.kind = kind;
            G.s = cs;
            G.t = ct;
            G.did = dcode;
            G.tr = tr;
            G.parBra = pb;
            G.parKet = pk;
            G.family = recipe_code(Fam::S);
            G.members.reserve(nmem);
            for (int a = 0; a < n; ++a)
                for (int b = 0; b < n; ++b)
                    G.members.push_back({so_[static_cast<std::size_t>(a)], so_[static_cast<std::size_t>(b)], cs, ct});
            for (const int i : externals)
                G.keys.push_back({i, s, 0, 0});
            G.W.assign(nmem * static_cast<std::size_t>(ne), 0.0);
            groups.push_back(std::move(G));
        }
        return it->second;
    };
    // The groups of the three A/B terms per (s, t), fixed before the threads fill their columns:
    // j=p B^{tt} (canonical, partner); k=p A^{st} or its partner A^{ts}, adjoint; l=p B^{ts} or its
    // partner B^{st}. sys: the parities anchored to the stored matrix (comp_S_recipe_sys).
    int gJ[2][2][2], gK[2][2][2], gL[2][2][2];
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t)
            for (int tr = 0; tr < 2; ++tr) {
                const bool sw = tr != 0;
                gJ[s][t][tr] = group(OpKind::B, t, t, d_a(s), sw, sysSide && sw, sysSide && !sw, s);
                gK[s][t][tr] = group(OpKind::A, sw ? t : s, sw ? s : t, d_c(t), true, false, sysSide, s);
                gL[s][t][tr] = group(OpKind::B, sw ? s : t, sw ? t : s, d_a(t), sw, sysSide && !sw, sysSide && sw, s);
            }
#pragma omp parallel for schedule(dynamic, 1)
    for (int q = 0; q < 2 * ne; ++q) {
        const int ii = q / 2, s = q % 2;
        const int i = externals[static_cast<std::size_t>(ii)];
        auto col = [&](int g) {
            return groups[static_cast<std::size_t>(g)].W.data() + static_cast<std::size_t>(ii) * nmem;
        };
        for (int t = 0; t < 2; ++t) {
            for (int gk : Sorb)
                for (int gl : Sorb) { // j=p: B^{tt}_kl
                    const double v = ints.v(i, p, gk, gl, s, t);
                    if (v == 0.0)
                        continue;
                    const bool sw = gk > gl;
                    col(gJ[s][t][sw])[sw ? midx(gl, gk) : midx(gk, gl)] += v;
                }
            for (int gj : Sorb)
                for (int gl : Sorb) { // k=p: A^{st}_jl, partner −A^{ts}_lj
                    const double v = ints.v(i, gj, p, gl, s, t);
                    if (v == 0.0)
                        continue;
                    const bool sw = 2 * gj + s > 2 * gl + t;
                    col(gK[s][t][sw])[sw ? midx(gl, gj) : midx(gj, gl)] += sw ? -v : v;
                }
            for (int gj : Sorb)
                for (int gk : Sorb) { // l=p: B^{ts}_kj, partner B^{st}_jk transposed
                    const double v = ints.v(i, gj, gk, p, s, t);
                    if (v == 0.0)
                        continue;
                    const bool sw = 2 * gk + t > 2 * gj + s;
                    col(gL[s][t][sw])[sw ? midx(gj, gk) : midx(gk, gj)] += -v;
                }
        }
    }
    // the dot codes as ids of the shared pool
    DotIndex didx(dots);
    for (SGroup& G : groups)
        G.did = didx.id(cand[static_cast<std::size_t>(G.did)]);
}

namespace {
// The dot-extended complementary P/Q of a block, keyed per external pair: X's own operator on the
// identity dot (borrowed) and the terms with one or two of the summed indices on the site p.
// P_ij^{st} = ½ Σ_kl (ik|jl) a_lt a_ks and Q_ij^{st} = δ_st Σ_kl,λ (ij|kl) a†_kλ a_lλ − Σ_kl (il|kj)
// a†_kt a_ls over k, l ∈ X ∪ {p}. Base-only: P for μ_i < μ_j, Q for μ_i ≤ μ_j (μ = 2·orb + spin);
// above one rank only this rank's pairs, with the matvec by cells those of its grid row.
// rec(family, key, term class, orbital in X, u, v, weight); l_first: the P terms with l = p before
// those with k = p.
template <class Rec, class Borrow>
void comp_PQ_terms(const Distribution& dist,
                   const RenormBlock& X,
                   int p,
                   const Integrals& ints,
                   const std::vector<int>& externals,
                   bool l_first,
                   Rec&& rec,
                   Borrow&& borrow) {
    const std::vector<int>& Sorb = X.e.orbs;
    const int np = dist.size(), rank = dist.rank(), my_row = dist.grid().row_of(rank);
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const int mi = i * 2 + s, mj = j * 2 + t;
                    if (mi > mj)
                        continue;
                    // the pair's owner, or with the matvec by cells every rank of its row (each applies
                    // its column's blocks of the factor)
                    if (np > 1 && (dist.cells() ? dist.key_row(mi, mj) != my_row : dist.pair_owner(mi, mj) != rank))
                        continue;
                    const std::array<int, 4> k{i, j, s, t};
                    if (mi < mj) { // P
                        borrow(recipe_code(Fam::P), k, X.P.m.at(k));
                        auto k_on_site = [&] {
                            for (int l : Sorb) {
                                const double v = ints.v(i, p, j, l, s, t);
                                if (v != 0.0)
                                    rec(recipe_code(Fam::P), k, 0, l, t, s, 0.5 * v);
                            }
                        };
                        auto l_on_site = [&] {
                            for (int kk : Sorb) {
                                const double v = ints.v(i, kk, j, p, s, t);
                                if (v != 0.0)
                                    rec(recipe_code(Fam::P), k, 1, kk, s, t, 0.5 * v);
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
                            rec(recipe_code(Fam::P), k, 2, -1, t, s, 0.5 * v);
                    }
                    borrow(recipe_code(Fam::Q), k, X.Q.m.at(k)); // Q
                    if (s == t)
                        for (int lam = 0; lam < 2; ++lam) {
                            for (int l : Sorb) { // k = p
                                const double v = ints.v(i, j, p, l, s, lam);
                                if (v != 0.0)
                                    rec(recipe_code(Fam::Q), k, 3, l, lam, lam, v);
                            }
                            for (int kk : Sorb) { // l = p
                                const double v = ints.v(i, j, kk, p, s, lam);
                                if (v != 0.0)
                                    rec(recipe_code(Fam::Q), k, 4, kk, lam, lam, v);
                            }
                            const double vpp = ints.v(i, j, p, p, s, lam); // k = l = p
                            if (vpp != 0.0)
                                rec(recipe_code(Fam::Q), k, 5, -1, lam, lam, vpp);
                        }
                    for (int l : Sorb) { // exchange, k = p
                        const double v = ints.v(i, l, p, j, s, t);
                        if (v != 0.0)
                            rec(recipe_code(Fam::Q), k, 3, l, s, t, -v);
                    }
                    for (int kk : Sorb) { // exchange, l = p
                        const double v = ints.v(i, p, kk, j, s, t);
                        if (v != 0.0)
                            rec(recipe_code(Fam::Q), k, 4, kk, t, s, -v);
                    }
                    const double v2 = ints.v(i, p, p, j, s, t); // exchange, k = l = p
                    if (v2 != 0.0)
                        rec(recipe_code(Fam::Q), k, 5, -1, t, s, -v2);
                }
}
} // namespace

// The complementary P/Q forming recipe (env dot order): the parity lives in the 4×4 dot, so every
// cross term is a plain reduction over X's cre/des and the identity.
void comp_PQ_recipe_env(const Distribution& dist,
                        const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const BSBlock& bx,
                        const SiteOperators& so,
                        std::vector<SContrib>& recipe,
                        std::vector<DenseMatrix>& dots,
                        PQLegs* legs) {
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
        if (legs && cls != 2 && cls != 5 && k[0] != legs->site && k[1] != legs->site) {
            legs->terms.push_back({k, cls, g, u, v, w});
            return;
        }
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
    comp_PQ_terms(dist, X, p, ints, externals, /*l_first=*/false, rec, borrow);
}

// The sys dot order counterpart: a cross term with one index in X carries the block parity on the side
// of the site operator, a per-sector sign folded into the weight (parBra/parKet).
void comp_PQ_recipe_sys(const Distribution& dist,
                        const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const BSBlock& bx,
                        const SiteOperators& so,
                        std::vector<SContrib>& recipe,
                        std::vector<DenseMatrix>& dots,
                        PQLegs* legs) {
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
        if (legs && cls != 2 && cls != 5 && k[0] != legs->site && k[1] != legs->site) {
            legs->terms.push_back({k, cls, g, u, v, w});
            return;
        }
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
    comp_PQ_terms(dist, X, p, ints, externals, /*l_first=*/true, rec, borrow);
}

// The folded block Hamiltonian H forming recipe (env dot order, keep_h_fold=true): the centre-site h, the
// renormalized H^Rb, and the c2<->Rb internal coupling (cre·comp_S, S_p·cre, A·comp_P, B·comp_Q + their
// h.c. transposes). Env order: parity is in the dot → pure reduction (transpose flag only). The 4×4 dots
// (block_hamiltonian / comp_S/P/Q on the centre site) carry the integrals. Mirrors the H of
// build_env_dotblocks(keep_h_fold=true) term-for-term. `bx` must outlive the recipe (it holds the srcs).
namespace {
// The site operators of the pair sums on the one site p: P'^{st}_ij(p) = ½ (ip|jp)^{st} a_pt a_ps and
// Q'^{st}_ij(p) = δ_st Σ_λ (ij|pp)^{sλ} n_pλ − (ip|pj)^{st} a†_pt a_ps, so every pair is integrals
// times a few fixed dots (for s = t the exchange dot is n_ps and folds into the Coulomb weights).
struct PairDotsU1 {
    DenseMatrix P[2][2], Pt[2][2], X[2][2], N[2];
    explicit PairDotsU1(const ExplicitBlock& dp) {
        for (int s = 0; s < 2; ++s) {
            N[s] = matmul(dp.cre[0][s], dp.des[0][s]);
            for (int t = 0; t < 2; ++t) {
                P[s][t] = matmul(dp.des[0][t], dp.des[0][s]);
                Pt[s][t] = transpose(P[s][t]);
                X[s][t] = matmul(dp.cre[0][t], dp.des[0][s]);
            }
        }
    }
    // The weights of the two Q' dots (q_dot) of the pair; false when both vanish.
    bool q_weights(const Integrals& ints, int i, int j, int p, int s, int t, double w[2]) const {
        if (s == t)
            for (int l = 0; l < 2; ++l)
                w[l] = ints.v(i, j, p, p, s, l) - (l == s ? ints.v(i, p, p, j, s, t) : 0.0);
        else {
            w[0] = -ints.v(i, p, p, j, s, t);
            w[1] = 0.0;
        }
        return w[0] != 0.0 || w[1] != 0.0;
    }
    const DenseMatrix& q_dot(int s, int t, int d) const { return s == t ? N[d] : X[s][t]; }
};
} // namespace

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
        recipe.push_back({{0, 0, 0, 0}, dotid(D), &src, w, tr, false, false, recipe_code(Fam::H)});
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
    const PairDotsU1 pd(dp);
    for (int gi : Sorb)
        for (int gj : Sorb)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    // Base-only store (KY09 §III.A): the (gi,gj)↔(gj,gi) full-pair loop still runs — only
                    // the reads redirect (A partner = sign, B partner = transpose; the B h.c. is
                    // covered by the swapped-pair iteration).
                    const double vp = ints.v(gi, p, gj, p, s, t);
                    if (vp != 0.0) {
                        const Fetched2 fa = fetch_A(u1_rules(), X, {gi, gj, s, t});
                        if (fa.op) {
                            rec(*fa.op, pd.P[s][t], fa.sign * 0.5 * vp, false);
                            rec(*fa.op, pd.Pt[s][t], fa.sign * 0.5 * vp, true);
                        }
                    }
                    double wq[2];
                    if (!pd.q_weights(ints, gi, gj, p, s, t, wq))
                        continue;
                    const Fetched2 fb = fetch_B(u1_rules(), X, {gi, gj, s, t});
                    if (!fb.op)
                        continue;
                    for (int d = 0; d < 2; ++d)
                        if (wq[d] != 0.0)
                            rec(*fb.op, pd.q_dot(s, t, d), wq[d], fb.tr);
                }
}

// The sys dot order counterpart: the internal coupling folds the JW block parity (bs_diag_mul_right(·,PX) on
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
        recipe.push_back({{0, 0, 0, 0}, dotid(D), &src, w, tr, false, parKet, recipe_code(Fam::H)});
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
    const PairDotsU1 pd(dp);
    for (int gi : Sorb)
        for (int gj : Sorb)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    // Base-only store (KY09 §III.A): see comp_H_recipe_env — reads redirect, sum unchanged.
                    const double vp = ints.v(gi, p, gj, p, s, t);
                    if (vp != 0.0) {
                        const Fetched2 fa = fetch_A(u1_rules(), X, {gi, gj, s, t});
                        if (fa.op) {
                            rec(*fa.op, pd.P[s][t], fa.sign * 0.5 * vp, false, false);
                            rec(*fa.op, pd.Pt[s][t], fa.sign * 0.5 * vp, true, false);
                        }
                    }
                    double wq[2];
                    if (!pd.q_weights(ints, gi, gj, p, s, t, wq))
                        continue;
                    const Fetched2 fb = fetch_B(u1_rules(), X, {gi, gj, s, t});
                    if (!fb.op)
                        continue;
                    for (int d = 0; d < 2; ++d)
                        if (wq[d] != 0.0)
                            rec(*fb.op, pd.q_dot(s, t, d), wq[d], fb.tr, false);
                }
}

// The normal families' recipe (cre = 0, A = 1, B = 2), env dot order (p first): one contribution per
// key, X's stored operator or cre/des times the site matrix. Mirrors the cre/A/B loops of
// build_{env,sys}_dotblocks term for term. The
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
        rec(recipe_code(Fam::Cre), {p, s, 0, 0}, bx.IX, oc[s]);
    for (int i : Sorb)
        for (int s = 0; s < 2; ++s)
            rec(recipe_code(Fam::Cre), {i, s, 0, 0}, bx.cre(loc(X, i), s), oP);
    // --- normal A=a†a†, B=a†a (i,j ∈ {p}∪X), base-only (KY09 §III.A): only the canonical half is
    // formed/projected/stored (source X.A/X.B at the same key is canonical too); consumers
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
                            rec(recipe_code(Fam::A), {gi, gj, s, t}, X.A.m.at({gi, gj, s, t}), oI);
                        rec(recipe_code(Fam::B), {gi, gj, s, t}, X.B.m.at({gi, gj, s, t}), oI);
                    }
                    else if (ip && !jp) {
                        if (wantA)
                            rec(recipe_code(Fam::A), {gi, gj, s, t}, bx.cre(loc(X, gj), t), matmul(oc[s], oP));
                        rec(recipe_code(Fam::B), {gi, gj, s, t}, bx.des(loc(X, gj), t), matmul(oc[s], oP));
                    }
                    else if (!ip && jp) {
                        if (wantA)
                            rec(recipe_code(Fam::A), {gi, gj, s, t}, bx.cre(loc(X, gi), s), matmul(oP, oc[t]));
                        rec(recipe_code(Fam::B), {gi, gj, s, t}, bx.cre(loc(X, gi), s), matmul(oP, oa[t]));
                    }
                    else {
                        if (wantA)
                            rec(recipe_code(Fam::A), {gi, gj, s, t}, bx.IX, matmul(oc[s], oc[t]));
                        rec(recipe_code(Fam::B), {gi, gj, s, t}, bx.IX, matmul(oc[s], oa[t]));
                    }
                }
}

// The sys dot order (p last): the dot folds the JW block parity via bs_diag_mul_left/right(bx.PX,·) → a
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
            rec(recipe_code(Fam::Cre), {i, s, 0, 0}, bx.cre(loc(X, i), s), Idot, false, false);
    for (int s = 0; s < 2; ++s)
        rec(recipe_code(Fam::Cre), {p, s, 0, 0}, bx.PX, oc[s], false, false);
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
                            rec(recipe_code(Fam::A), {gi, gj, s, t}, X.A.m.at({gi, gj, s, t}), Idot, false, false);
                        rec(recipe_code(Fam::B), {gi, gj, s, t}, X.B.m.at({gi, gj, s, t}), Idot, false, false);
                    }
                    else if (!ip && jp) { // gj=p : diag_mul_right(cre, PX) → parKet
                        if (wantA)
                            rec(recipe_code(Fam::A), {gi, gj, s, t}, bx.cre(loc(X, gi), s), oc[t], false, true);
                        rec(recipe_code(Fam::B), {gi, gj, s, t}, bx.cre(loc(X, gi), s), oa[t], false, true);
                    }
                    else if (ip && !jp) { // gi=p : diag_mul_left(PX, cre/des) → parBra
                        if (wantA)
                            rec(recipe_code(Fam::A), {gi, gj, s, t}, bx.cre(loc(X, gj), t), oc[s], true, false);
                        rec(recipe_code(Fam::B), {gi, gj, s, t}, bx.des(loc(X, gj), t), oc[s], true, false);
                    }
                    else { // both p
                        if (wantA)
                            rec(recipe_code(Fam::A), {gi, gj, s, t}, bx.IX, matmul(oc[s], oc[t]), false, false);
                        rec(recipe_code(Fam::B), {gi, gj, s, t}, bx.IX, matmul(oc[s], oa[t]), false, false);
                    }
                }
}

int sh_source_owner(const Distribution& dist, const BlockSparseOp& src, const RenormBlock& X) {
    const OpId& id = src.id.get();
    const int own = id.blk == X.id ? dist.owner(id) : -1;
    return own >= 0 ? own : dist.replicated_owner();
}

int sh_contrib_owner(const Distribution& dist, const SContrib& c, const RenormBlock& X) {
    return sh_source_owner(dist, *c.src, X);
}

// filter_sh_recipe (declared in dotblocks_internal.hpp — shared by the grow and the matvec's comp-S,
// host and device): drop the S/H contributions this rank does not own — an A/B (2-index)-sourced
// contribution belongs to its pair's owner rank, one from a replicated source (cre/des/S/H/IX/PX/site
// pieces) to rank 0 — so every contribution is counted exactly once across ranks. The projected/formed
// S/H come out partial and are completed by a rank merge / device reduce (grow: allreduce_grow_sh;
// matvec-S: build_comp's S merge). The A/B outputs (family
// 1/2) are output-filtered in form_and_project_facs_gpu; cre stays replicated-compute. No-op at
// 1 rank. A source's owner follows from its identity: X's stored A/B, cre/des and S by their keys
// (every rank then reads only stores it owns — the precondition for dropping the foreign replicas),
// anything else (H, IX, PX, the site dots) is replicated and falls to rank 0; it is cheap.
void filter_sh_recipe(const Distribution& dist, std::vector<SContrib>& recipe, const RenormBlock& X, bool zero_weight) {
    if (dist.size() <= 1)
        return;
    const auto foreign = [&](const SContrib& c) {
        return (c.family == recipe_code(Fam::S) || c.family == recipe_code(Fam::H))
               && sh_contrib_owner(dist, c, X) != dist.rank();
    };
    // drop (grow: the projection uniformizes the structure)
    if (!zero_weight) {
        recipe.erase(std::remove_if(recipe.begin(), recipe.end(), foreign), recipe.end());
        return;
    }
    // keep as zero (matvec: unprojected S needs rank-uniform structure → flat merge)
    for (SContrib& c : recipe)
        if (foreign(c)) {
            c.zeroed = true;
            c.w_owned = c.w;
            c.w = 0.0;
        }
}

void filter_pair_outputs(const Distribution& dist, const SymmetryRules& rules, std::vector<SContrib>& recipe) {
    if (dist.size() <= 1)
        return;
    const auto foreign = [&](const SContrib& c) {
        return (c.family == recipe_code(Fam::A) || c.family == recipe_code(Fam::B) || c.family == recipe_code(Fam::P)
                || c.family == recipe_code(Fam::Q))
               && dist.pair_owner(rules.pair_site(c.key[0], c.key[2]), rules.pair_site(c.key[1], c.key[3]))
                      != dist.rank();
    };
    recipe.erase(std::remove_if(recipe.begin(), recipe.end(), foreign), recipe.end());
}

void comp_grow_recipe(const RunContext& run,
                      const RenormBlock& X,
                      int p,
                      const Integrals& ints,
                      const std::vector<int>& externals,
                      const BSBlock& bx,
                      bool sysSide,
                      std::vector<SContrib>& recipe,
                      std::vector<DenseMatrix>& dots,
                      bool h_only,
                      std::vector<SGroup>* groups) {
    if (groups)
        groups->clear();
    if (run.sym.spin_adapted()) {
        if (!h_only) {
            comp_normal_recipe_su2(X, p, bx, sysSide, recipe, dots);
            if (groups)
                comp_S_groups_su2(X, p, ints, externals, bx, sysSide, recipe, dots, *groups);
            else
                comp_S_recipe_su2(X, p, ints, externals, bx, sysSide, recipe, dots);
        }
        comp_H_recipe_su2(X, p, ints, bx, sysSide, recipe, dots);
    }
    else {
        const SiteOperators so = make_site_operators();
        if (sysSide) {
            if (!h_only) {
                comp_normal_recipe_sys(X, p, bx, so, recipe, dots); // cre/A/B (families 0/1/2)
                if (groups)
                    comp_S_groups_u1(X, p, ints, externals, bx, so, /*sysSide=*/true, recipe, dots, *groups);
                else
                    comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots); // S
            }
            comp_H_recipe_sys(X, p, ints, bx, so, recipe, dots); // H
        }
        else {
            if (!h_only) {
                comp_normal_recipe_env(X, p, bx, so, recipe, dots);
                if (groups)
                    comp_S_groups_u1(X, p, ints, externals, bx, so, /*sysSide=*/false, recipe, dots, *groups);
                else
                    comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots);
            }
            comp_H_recipe_env(X, p, ints, bx, so, recipe, dots);
        }
    }
    filter_sh_recipe(run.dist, recipe, X); // multi-rank: partial S/H (owned contributions only)
}

std::map<std::array<int, 2>, DotOp> comp_S_facs(const RunContext& run,
                                                const RenormBlock& X,
                                                int p,
                                                const Integrals& ints,
                                                const std::vector<int>& externals,
                                                const BSBlock& bx,
                                                bool sysSide,
                                                bool shells,
                                                FormingEntries* forms) {
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _t("compS/recipe");
        const SiteOperators so = make_site_operators();
        if (sysSide)
            comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots);
        else
            comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots);
        filter_sh_recipe(run.dist, recipe, X, /*zero_weight=*/true);
    }
    CProfScope _t("compS/reduce");
    auto ops = reduce_recipe(run.sym, recipe, dots, bx.secs, bx.M, shells, forms);
    std::map<std::array<int, 2>, DotOp> S;
    for (auto& [fk, O] : ops)
        S.emplace_hint(S.end(), std::array<int, 2>{fk.second[0], fk.second[1]}, std::move(O));
    return S;
}

CompPQFacs comp_PQ_facs(const RunContext& run,
                        const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const BSBlock& bx,
                        bool sysSide,
                        bool shells,
                        FormingEntries* forms,
                        PQLegs* legs) {
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _t("compPQ/recipe");
        const SiteOperators so = make_site_operators();
        if (sysSide)
            comp_PQ_recipe_sys(run.dist, X, p, ints, externals, bx, so, recipe, dots, legs);
        else
            comp_PQ_recipe_env(run.dist, X, p, ints, externals, bx, so, recipe, dots, legs);
    }
    CProfScope _t("compPQ/reduce");
    auto ops = reduce_recipe(run.sym, recipe, dots, bx.secs, bx.M, shells, forms);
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
