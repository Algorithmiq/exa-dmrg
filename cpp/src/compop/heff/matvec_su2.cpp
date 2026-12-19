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

#include "compop/heff/matvec_su2.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/explicit_su2.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/heff/term_emit.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/run_context.hpp"

namespace compop {
namespace {

// The bond Hamiltonian below is the spin-adapted one; its labels are read under the SU(2) rules.
const SymmetryRules& su2_rules() {
    return symmetry_rules(SymMode::SU2);
}

// The owner of a recipe source: the owner of a stored operator of X (Distribution::owner), -1 for
// one every rank holds (the identity, the parity, the block H, an operator of another block).
int source_owner(const BlockSparseOp* src, const RenormBlock& X, const Distribution& dist) {
    const OpId& id = src->id.get();
    return id.blk == X.id ? dist.owner(id) : -1;
}

// Above one rank, contributions of one dot whose sources have different owners go to different
// factors (a copy of the dot per further owner), so every factor of [lo, hi) reads the sources of
// one owner.
void split_by_owner(std::vector<SContrib>& recipe,
                    std::size_t lo,
                    std::size_t hi,
                    std::vector<DenseMatrix>& dots,
                    const RenormBlock& X,
                    const Distribution& dist) {
    if (!dist.distributed())
        return;
    std::map<int, int> first;
    std::map<std::pair<int, int>, int> copy;
    for (std::size_t c = lo; c < hi; ++c) {
        SContrib& x = recipe[c];
        const int ow = source_owner(x.src, X, dist);
        const auto [fit, fresh] = first.try_emplace(x.did, ow);
        if (fresh || fit->second == ow)
            continue;
        const auto [cit, cnew] = copy.try_emplace({x.did, ow}, static_cast<int>(dots.size()));
        if (cnew) {
            DenseMatrix d = dots[static_cast<std::size_t>(x.did)];
            dots.push_back(std::move(d));
        }
        x.did = cit->second;
    }
}

// The factor list of family `fam` (recipe_code) and key k in a side's family maps: cre and S' keyed
// {i, channel}, the pairs {i, j, 2k, 0}, H by itself. insert: create it, else null when absent.
template <class Side>
DotOp* side_op(Side& side, int fam, const std::array<int, 4>& k, bool insert) {
    const auto two = [&](std::map<std::array<int, 2>, DotOp>& m) -> DotOp* {
        const std::array<int, 2> key{k[0], k[1]};
        if (insert)
            return &m[key];
        const auto it = m.find(key);
        return it == m.end() ? nullptr : &it->second;
    };
    const auto four = [&](std::map<std::array<int, 4>, DotOp>& m) -> DotOp* {
        if (insert)
            return &m[k];
        const auto it = m.find(k);
        return it == m.end() ? nullptr : &it->second;
    };
    switch (fam) {
        case recipe_code(Fam::Cre):
            return two(side.cre);
        case recipe_code(Fam::S):
            return two(side.S);
        case recipe_code(Fam::A):
            return four(side.A);
        case recipe_code(Fam::B):
            return four(side.B);
        case recipe_code(Fam::P):
            return four(side.P);
        case recipe_code(Fam::Q):
            return four(side.Q);
        case kLegCode:
            return four(side.leg);
        case recipe_code(Fam::H):
            return &side.H;
        default:
            throw std::logic_error("build_comp_su2: a factor list of an unknown family");
    }
}

// Reduces a side's recipe into its factor lists, placed in the side's family maps.
// The one-leg regroup of the pair coupling. A complementary P'^k_ij or Q'^k_ij holds the sums
// Σ_l w_l o_l(X) ⊗ o_p over the orbitals l of its block (comp_PQ_recipe_su2), one formed factor per
// pair. With the regroup the complementary half keeps o_l(X) ⊗ o_p on its own, and the normal half
// forms per l the pair sum Σ_ij mult · w_l(ij) F^k_ij (F = A for P', B for Q'), so the coupling
// applies one stored o_l per orbital instead of one formed sum per pair. A rank forms the sums over
// the pairs it owns; the others keep their structure, so every rank builds the same terms.
struct OneLeg {
    bool on = false;
    std::vector<int> comp_orbs; // the orbitals l of the complementary block
    int comp_site = -1;
    bool comp_sys = false; // the complementary half is sys
};

// The pair sums of the one-leg factors over the pairs with an orbital of X in class form: the pairs
// of X from X's stacked A^k / B^k under the identity dot (each sum's owner in slot 3 of its key), the
// pairs of X with p from X's stacked cre, one group per owner of the pairs. The pair (p, p) stays in
// the recipe.
void leg_groups_su2(const RenormBlock& X,
                    int p,
                    const Integrals& ints,
                    bool sysSide,
                    const OneLeg& leg,
                    const Distribution& dist,
                    std::vector<DenseMatrix>& dots,
                    std::vector<SGroup>& groups) {
    const SymmetryRules& rules = su2_rules();
    const SU2Dots& sd = su2_dots();
    DotIndex didx(dots);
    auto dotid = [&](const DenseMatrix& D) { return didx.id(D); };
    std::vector<int> so(X.e.orbs.begin(), X.e.orbs.end());
    std::sort(so.begin(), so.end());
    // the weight of pair (i, j) in the sum (l, type, k)
    auto weight = [&](int i, int j, int k, int l, int type) {
        const PairTerms pt = rules.pair_terms(i, j, k);
        if (type == 0 && !pt.a)
            return 0.0;
        return (type == 0 ? pt.a_mult : pt.b_mult)
               * pq_leg_weights_su2(ints, i, j, k, l, leg.comp_site, leg.comp_sys)[static_cast<std::size_t>(type)];
    };
    // the columns (l, type, k, slot3) of a group over pairs(m), the weight of member m
    auto columns =
        [&](SGroup& G, int kind, int k, int slot3, const std::function<std::array<int, 2>(std::size_t)>& pair) {
            const std::size_t nm = G.members.size();
            for (const int l : leg.comp_orbs)
                for (int type = kind == 0 ? 0 : 1; type < (kind == 0 ? 1 : 3); ++type) {
                    const std::size_t c = G.W.size();
                    G.W.resize(c + nm, 0.0);
                    bool any = false;
                    for (std::size_t m = 0; m < nm; ++m) {
                        const std::array<int, 2> ij = pair(m);
                        if (ij[0] < 0)
                            continue;
                        G.W[c + m] = weight(ij[0], ij[1], k, l, type);
                        any = any || G.W[c + m] != 0.0;
                    }
                    if (any)
                        G.keys.push_back({l, type, k, slot3});
                    else
                        G.W.resize(c);
                }
        };
    for (int kind = 0; kind < 2; ++kind)
        for (const int k : {0, 2}) {
            // the pairs of X: the stored A^k_ij / B^k_ij ⊗ 1
            SGroup G;
            G.kind = kind == 0 ? OpKind::A : OpKind::B;
            G.s = k;
            G.did = dotid(sd.I);
            G.owner_key = true;
            G.family = kLegCode;
            G.two_k_src = k;
            G.two_k_dot = 0;
            G.two_k_out = k;
            const OpStore<std::array<int, 4>>& st = kind == 0 ? X.A : X.B;
            for (std::size_t a = 0; a < so.size(); ++a)
                for (std::size_t b = a; b < so.size(); ++b) {
                    const std::array<int, 4> key{so[a], so[b], k, 0};
                    if (st.m.count(key))
                        G.members.push_back(key);
                }
            columns(G, kind, k, 0, [&](std::size_t m) { return std::array<int, 2>{G.members[m][0], G.members[m][1]}; });
            if (!G.keys.empty())
                groups.push_back(std::move(G));
            // the pairs of X with p (sys: (i, p), env: (p, j)) as rec of comp_normal_recipe_su2:
            // sys a†_i ⊗ a†_p / ~a_p with the parity on a†_i's ket, env a†_j / ~a_j ⊗ P a†_p
            std::map<int, std::vector<char>> by_owner;
            for (std::size_t m = 0; m < so.size(); ++m) {
                const std::array<int, 4> key{sysSide ? so[m] : p, sysSide ? p : so[m], k, 0};
                std::vector<char>& v = by_owner[dist.pair_key_owner(key)];
                v.resize(so.size(), 0);
                v[m] = 1;
            }
            for (const auto& [r, in] : by_owner) {
                SGroup C;
                C.kind = OpKind::Cre;
                C.cre_owner = r;
                C.family = kLegCode;
                C.two_k_src = 1;
                C.two_k_dot = 1;
                C.two_k_out = k;
                if (sysSide) {
                    C.parKet = true;
                    C.did = dotid(kind == 0 ? sd.cre : sd.des);
                }
                else {
                    C.tr = kind == 1; // ~a_j = adj(a†_j)
                    C.did = dotid(matmul(sd.cre, sd.P));
                }
                for (const int l : so)
                    C.members.push_back({l, 0, 0, 0});
                columns(C, kind, k, r, [&](std::size_t m) {
                    if (!in[m])
                        return std::array<int, 2>{-1, -1};
                    return std::array<int, 2>{sysSide ? so[m] : p, sysSide ? p : so[m]};
                });
                if (!C.keys.empty())
                    groups.push_back(std::move(C));
            }
        }
}

template <class Side>
void reduce_side(CompH& h,
                 Side& side,
                 const RenormBlock& X,
                 int p,
                 const Integrals& ints,
                 const std::vector<int>& externals,
                 bool sysSide,
                 bool normal,
                 bool device_forming,
                 const std::vector<char>& live,
                 std::map<std::array<int, 2>, DotOp>* formed_s,
                 const SU2Formed* formed,
                 const Distribution& dist,
                 bool owner_partial,
                 const OneLeg& leg) {
    // the identity/parity operands live as long as the Hamiltonian: borrowed factors and the
    // forming entries point into them
    std::optional<CProfScope> _ps(std::in_place, "terms/bsblock");
    h.keep.push_back(std::make_shared<BSBlock>(bs_block(X)));
    const BSBlock& bx = *h.keep.back();
    _ps.emplace("terms/recipe-normal");
    side.M = X.dim();
    // Only what the terms read: the normal half carries the pairs A^k/B^k (no P'/Q'), the
    // complementary half P'^k/Q'^k (no A^k/B^k); both carry cre, S' and H.
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_normal_recipe_su2(X, p, bx, sysSide, recipe, dots, /*with_pairs=*/normal);
    // the class groups (formed in place from X's stacked classes): the H pair sums, and the one-leg
    // and P'/Q' cross sums
    const GpuBondCtx* ab_ctx = formed ? formed->ab_ctx : nullptr;
    std::vector<SGroup> hgroups, cgroups;
    if (normal && leg.on) {
        // the pairs with an orbital of X in class form, when the classes are on the device
        int cls =
            device_forming && ab_ctx && !X.e.orbs.empty() && ab_ctx->stacked_class(X.id, OpKind::Cre, 0, 0, nullptr);
        for (int kind = 0; kind < 2 && cls; ++kind)
            for (const int k : {0, 2}) {
                const OpStore<std::array<int, 4>>& st = kind == 0 ? X.A : X.B;
                bool own = false;
                for (const auto& kv : st.m)
                    if (kv.first[2] == k && kv.second.nblocks() > 0 && dist.owner(kv.second.id.get()) == dist.rank()) {
                        own = true;
                        break;
                    }
                if (own && !ab_ctx->stacked_class(X.id, kind == 0 ? OpKind::A : OpKind::B, k, 0, nullptr))
                    cls = 0;
            }
        dist.agree_min(cls);
        if (cls)
            leg_groups_su2(X, p, ints, sysSide, leg, dist, dots, cgroups);
        // the pair sums of the one-leg factors from the contributions of A^k_ij / B^k_ij
        std::map<std::pair<int, std::array<int, 4>>, std::vector<std::size_t>> by_key;
        for (std::size_t c = 0; c < recipe.size(); ++c)
            if (recipe[c].family == recipe_code(Fam::A) || recipe[c].family == recipe_code(Fam::B))
                by_key[{recipe[c].family, recipe[c].key}].push_back(c);
        std::vector<int> orbs = X.e.orbs;
        orbs.push_back(p);
        std::sort(orbs.begin(), orbs.end());
        const SymmetryRules& rules = su2_rules();
        std::vector<SContrib> sums;
        for (int r = 0; r < dist.size(); ++r)
            for (const int l : leg.comp_orbs)
                for (int type = 0; type < 3; ++type)
                    for (const int k : {0, 2})
                        for (std::size_t a = 0; a < orbs.size(); ++a)
                            for (std::size_t b = a; b < orbs.size(); ++b) {
                                const int i = orbs[a], j = orbs[b];
                                if (cls && !(i == p && j == p))
                                    continue; // in the class groups
                                const std::array<int, 4> key{i, j, k, 0};
                                if (dist.pair_key_owner(key) != r)
                                    continue;
                                const PairTerms pt = rules.pair_terms(i, j, k);
                                if (type == 0 && !pt.a)
                                    continue;
                                const double w = (type == 0 ? pt.a_mult : pt.b_mult)
                                                 * pq_leg_weights_su2(ints,
                                                                      i,
                                                                      j,
                                                                      k,
                                                                      l,
                                                                      leg.comp_site,
                                                                      leg.comp_sys)[static_cast<std::size_t>(type)];
                                if (w == 0.0)
                                    continue;
                                const auto it = by_key.find({recipe_code(type == 0 ? Fam::A : Fam::B), key});
                                if (it == by_key.end())
                                    continue;
                                for (const std::size_t c : it->second) {
                                    SContrib x = recipe[c];
                                    x.family = kLegCode;
                                    x.key = {l, type, k, r};
                                    x.borrow = false;
                                    x.w = r == dist.rank() ? x.w * w : 0.0; // another rank's: structure only
                                    sums.push_back(x);
                                }
                            }
        recipe.insert(recipe.end(), sums.begin(), sums.end());
    }
    _ps.emplace("terms/recipe-S");
    if (!formed_s) {
        const std::size_t s0 = recipe.size();
        comp_S_recipe_su2(X, p, ints, externals, bx, sysSide, recipe, dots);
        // distributed stores: a rank forms the S' from the sources it owns (the replicated ones on
        // one rank), the others' contributions keep their structure; the S' are completed after
        if (owner_partial)
            for (std::size_t c = s0; c < recipe.size(); ++c) {
                const int ow = source_owner(recipe[c].src, X, dist);
                if ((ow >= 0 ? ow : dist.replicated_owner()) != dist.rank()) {
                    recipe[c].zeroed = true;
                    recipe[c].w_owned = recipe[c].w;
                    recipe[c].w = 0.0;
                }
            }
    }
    _ps.emplace("terms/recipe-H");
    const std::size_t h0 = recipe.size();
    // the pair sums of H in class form: formed in place from the stacked A/B classes, when every
    // rank holds the classes of its members
    if (device_forming) {
        comp_H_groups_su2(X, p, ints, bx, sysSide, recipe, dots, hgroups);
        int ok = 1;
        for (const SGroup& G : hgroups) {
            const OpStore<std::array<int, 4>>& st = G.kind == OpKind::A ? X.A : X.B;
            bool own = false;
            for (std::size_t m = 0; m < G.members.size() && !own; ++m) {
                if (G.W[m] == 0.0)
                    continue;
                const auto it = st.m.find(G.members[m]);
                own = it != st.m.end() && it->second.nblocks() > 0 && dist.owner(it->second.id.get()) == dist.rank();
            }
            if (own && !(ab_ctx && ab_ctx->stacked_class(X.id, G.kind, G.s, G.t, nullptr)))
                ok = 0;
        }
        if (!hgroups.empty())
            dist.agree_min(ok);
        if (!ok) {
            expand_groups(X, hgroups, recipe);
            hgroups.clear();
        }
    }
    else {
        comp_H_recipe_su2(X, p, ints, bx, sysSide, recipe, dots);
    }
    split_by_owner(recipe, h0, recipe.size(), dots, X, dist);
    // distributed stores: an H factor over another rank's store is applied by that rank alone
    // (fac_owner); here it keeps its structure only, its source being a stub
    if (owner_partial)
        for (std::size_t c = h0; c < recipe.size(); ++c) {
            const int ow = source_owner(recipe[c].src, X, dist);
            if (ow >= 0 && ow != dist.rank()) {
                recipe[c].zeroed = true;
                recipe[c].w_owned = recipe[c].w;
                recipe[c].w = 0.0;
            }
        }
    _ps.emplace("terms/recipe-PQ");
    if (!normal) {
        // the cross pairs of P'/Q' in class form over X's stacked cre, when every rank holds it
        int pq_cls = device_forming && !leg.on && !X.e.orbs.empty() && ab_ctx
                     && ab_ctx->stacked_class(X.id, OpKind::Cre, 0, 0, nullptr);
        dist.agree_min(pq_cls);
        comp_PQ_recipe_su2(X,
                           p,
                           ints,
                           externals,
                           bx,
                           sysSide,
                           recipe,
                           dots,
                           formed ? formed->P : nullptr,
                           formed ? formed->Q : nullptr,
                           leg.on,
                           pq_cls ? &cgroups : nullptr);
    }
    for (SGroup& G : cgroups)
        hgroups.push_back(std::move(G));
    // The forming entries are kept in both modes: the device plan forms the shells from them, and
    // the term owners read the sources of a formed factor from them.
    if (prof_level() >= 3 && dist.rank() == 0) {
        // the recipe by family: contributions, the live ones, source blocks
        long n[8] = {}, nb[8] = {}, nl[8] = {};
        for (const SContrib& c : recipe) {
            const int f = c.family >= 0 && c.family < 8 ? c.family : 0;
            ++n[f];
            nb[f] += c.src ? c.src->nblocks() : 0;
            nl[f] += c.w != 0.0;
        }
        std::fprintf(stderr, "    [debug] recipe %s:", sysSide ? "sys" : "env");
        for (int f = 0; f < 8; ++f)
            if (n[f])
                std::fprintf(stderr, " f%d %ld/%ld/%ld", f, n[f], nl[f], nb[f]);
        std::fprintf(stderr, " · dots %zu\n", dots.size());
    }
    _ps.emplace("terms/reduce");
    auto ops = reduce_recipe(su2_rules(),
                             recipe,
                             dots,
                             bx.secs,
                             bx.M,
                             /*shells=*/device_forming,
                             &h.comp_forms,
                             device_forming ? &live : nullptr);
    for (auto& [fk, O] : ops)
        *side_op(side, fk.first, fk.second, true) = std::move(O);
    if (!hgroups.empty()) {
        _ps.emplace("terms/reduce-groups");
        auto class_of = [&](const SGroup& G) {
            ClassView v;
            v.base = ab_ctx->stacked_class(X.id, G.kind, G.s, G.t, &v.cls);
            return v;
        };
        auto owner_of = [&](const BlockSparseOp& O) { return dist.owner(O.id.get()); };
        for (auto& [fk, f] : reduce_groups(su2_rules(),
                                           hgroups,
                                           dots,
                                           X,
                                           bx.secs,
                                           &live,
                                           class_of,
                                           owner_of,
                                           dist.rank(),
                                           h.comp_forms)) {
            DotOp* d = side_op(side, fk.first, fk.second, true);
            if (d->facs.empty()) {
                d->secs = bx.secs;
                d->M = bx.M;
            }
            d->facs.push_back(std::move(f));
        }
    }
    if (formed_s)
        for (auto& [key, O] : *formed_s) {
            if (key[1] != 0)
                continue; // one channel
            *side_op(side, recipe_code(Fam::S), {key[0], 0, 0, 0}, true) = std::move(O);
        }
}

// The owner of a factor's stored source (a borrowed operator or the first source of a formed one;
// split_by_owner gives every source of a factor one owner), -1 for a factor over replicated
// operators. Rank-uniform: a rank that holds none of the values names the source alike.
int fac_owner(const Fac& f, const Distribution& dist) {
    return dist.owner(f.src ? f.src->id.get() : f.src_id);
}

// The terms every rank builds alike — all but the S couplings [s_lo, s_hi), which a rank holds for
// its own S keys only when the S' was formed ahead — and their owners: one hash of their structure,
// agreed. The operator fill is left out: a complementary operator another rank owns is empty here.
void agree_terms(const CompH& h, const Distribution& dist, std::size_t s_lo, std::size_t s_hi) {
    if (!dist.distributed())
        return;
    std::uint64_t x = 1469598103934665603ull;
    auto mix = [&x](long long v) { x = (x ^ static_cast<std::uint64_t>(v)) * 1099511628211ull; };
    mix(static_cast<long long>(h.terms.size() - (s_hi - s_lo)));
    for (std::size_t i = 0; i < h.terms.size(); ++i) {
        if (i >= s_lo && i < s_hi)
            continue;
        const HTerm& t = h.terms[i];
        mix(t.owner);
        mix((t.L ? 1 : 0) + (t.R ? 2 : 0));
        mix(t.sym.kL * 64 + t.sym.kSys * 16 + t.sym.kR * 4 + t.sym.kEnv);
        mix((t.hc ? 2 : 0) + (t.sys_jw ? 1 : 0));
    }
    if (!dist.all_agree(x))
        throw std::runtime_error("build_comp_su2: the term list or its owners differ between the ranks");
}

} // namespace

HTerm su2_cross_term(const Fac& s, const Fac& e, double sign, bool env_odd, int owner) {
    HTerm t;
    t.L = s.ident ? nullptr : s.ptr();
    t.D1 = &s.dot;
    t.D2 = &e.dot;
    t.R = e.ident ? nullptr : e.ptr();
    t.coeff = sign * (s.ident ? s.ident_w : s.coeff) * (e.ident ? e.ident_w : e.coeff);
    t.sym.kL = static_cast<signed char>(s.two_k_src);
    t.sym.kC1 = static_cast<signed char>(s.two_k_dot);
    t.sym.kSys = static_cast<signed char>(s.two_k_out);
    t.sym.kC2 = static_cast<signed char>(e.two_k_dot);
    t.sym.kR = static_cast<signed char>(e.two_k_src);
    t.sym.kEnv = static_cast<signed char>(e.two_k_out);
    t.sym.swapL = s.hc_pair;
    t.sym.swapR = e.hc_pair;
    t.sys_jw = env_odd;
    t.owner = owner;
    return t;
}

CompH build_comp_su2(const Distribution& dist,
                     const RenormBlock& L,
                     int c1,
                     const RenormBlock& R,
                     int c2,
                     const Integrals& ints,
                     SZ target,
                     bool sys_normal,
                     bool device_forming,
                     SU2Formed* formed,
                     const SU2SplitS& split,
                     int one_leg) {
    const SymmetryRules& rules = su2_rules();
    CompH h;
    h.target = target;
    h.ML = L.dim();
    h.MR = R.dim();
    h.sysSecs = L.secs;
    h.envSecs = R.secs;
    h.cbL = couple(rules, L.secs, L.dim(), /*sysSide=*/true);
    h.cbR = couple(rules, R.secs, R.dim(), /*sysSide=*/false);
    std::vector<int> sysExt = {c2};
    for (int o : R.e.orbs)
        sysExt.push_back(o);
    std::vector<int> envExt = L.e.orbs;
    envExt.push_back(c1);
    // The block sectors a wavefunction of the target reaches (a device-formed shell needs no
    // other block: no term reads it).
    std::vector<char> liveL(L.secs.size(), 0), liveR(R.secs.size(), 0);
    for (const CoupledEntry& a : h.cbL.e)
        for (const CoupledEntry& b : h.cbR.e)
            if (in_target_su2(a, b, target)) {
                liveL[static_cast<std::size_t>(a.bsec)] = 1;
                liveR[static_cast<std::size_t>(b.bsec)] = 1;
            }
    // A host run's stores are distributed: the S' is formed owner-partial and completed below.
    const RunContext* run = current_run();
    const bool owner_partial = run && host_stores_distributed(*run) && !device_forming && !(formed && formed->s);
    // The one-leg regroup where it applies fewer products and forms no more: per rank the formed
    // pair sums cost one product and one formed block per owned pair and type, the regroup up to
    // three per orbital of the complementary block and type. The same on every rank.
    OneLeg leg;
    {
        const RenormBlock& C = sys_normal ? R : L;
        const long nn = static_cast<long>((sys_normal ? L : R).e.orbs.size()) + 1;
        leg.comp_orbs = C.e.orbs;
        leg.comp_site = sys_normal ? c2 : c1;
        leg.comp_sys = !sys_normal;
        leg.on = !leg.comp_orbs.empty()
                 && (one_leg >= 0 ? one_leg == 1
                                  : nn * (nn + 1) / 2 > 3L * dist.size() * static_cast<long>(leg.comp_orbs.size()));
    }
    // The two dot-extended blocks as factor lists (every family the bond needs).
    std::optional<CProfScope> _ts(std::in_place, "terms/side-sys");
    reduce_side(h,
                h.sys,
                L,
                c1,
                ints,
                sysExt,
                /*sysSide=*/true,
                sys_normal,
                device_forming,
                liveL,
                formed && formed->s ? &formed->s_sys : nullptr,
                formed,
                dist,
                owner_partial,
                leg);
    _ts.emplace("terms/side-env");
    reduce_side(h,
                h.env,
                R,
                c2,
                ints,
                envExt,
                /*sysSide=*/false,
                !sys_normal,
                device_forming,
                liveR,
                formed && formed->s ? &formed->s_env : nullptr,
                formed,
                dist,
                owner_partial,
                leg);
    _ts.emplace("terms/complete");
    if (owner_partial) {
        // complete the S' factors on every rank: a factor borrowed from an owned store is formed
        // first, so every rank holds the same factor list
        std::vector<BlockSparseOp*> ops;
        for (std::map<std::array<int, 2>, DotOp>* side : {&h.sys.S, &h.env.S})
            for (auto& kv : *side)
                for (Fac& f : kv.second.facs) {
                    if (f.src) {
                        BlockSparseOp b;
                        bs_axpy(b, *f.src, f.coeff);
                        f.block = std::move(b);
                        f.src = nullptr;
                        f.coeff = 1.0;
                    }
                    ops.push_back(&f.block);
                }
        dist.sum_ops_host(ops);
    }
    _ts.emplace("terms/emit");
    std::vector<int> sysOrbs = L.e.orbs;
    sysOrbs.push_back(c1);
    std::vector<int> envOrbs = R.e.orbs;
    envOrbs.insert(envOrbs.begin(), c2);

    // The term owners: a one-side H term the owner of the stored operator it reads, round robin over
    // the H terms on replicated operators; the S couplings by the S-key owner; the pair terms by
    // the pair owner of their key.
    int rrobin = 0;
    auto h_owner = [&](const Fac& f) {
        const int ow = fac_owner(f, dist);
        return ow >= 0 ? ow : dist.position_owner(rrobin++);
    };
    // One µ-term per (sys factor, env factor) pair, coupled to a scalar: coefficient = the two
    // factor coefficients (the Hamiltonian scalars are folded into the complementary operators);
    // with_hc adds the literal-transpose partner. The identity on a side (H ⊗ 1, 1 ⊗ H) is a
    // null operator with an identity dot.
    auto emit =
        [&](const DotOp* sf, const DotOp* ef, int k, double sign, bool env_odd, bool with_hc, int owner, int key) {
            if (!sf || !ef)
                return;
            for (const Fac& s : sf->facs)
                for (const Fac& e : ef->facs) {
                    if (s.two_k_out != k || e.two_k_out != k)
                        throw std::runtime_error("build_comp_su2: factor rank does not match the term's coupled rank");
                    HTerm t = su2_cross_term(s, e, sign, env_odd, owner);
                    t.cost_key = key;
                    h.terms.push_back(t);
                    if (with_hc) {
                        t.hc = true;
                        h.terms.push_back(t);
                    }
                }
        };
    // H_sys ⊗ 1 and 1 ⊗ H_env
    int n_one = 0;
    if (const DotOp* HS = side_op(h.sys, recipe_code(Fam::H), {0, 0, 0, 0}, false))
        for (const Fac& s : HS->facs) {
            HTerm t;
            t.L = s.ident ? nullptr : s.ptr();
            t.D1 = &s.dot;
            t.coeff = s.ident ? s.ident_w : s.coeff;
            t.sym.kL = static_cast<signed char>(s.two_k_src);
            t.sym.kC1 = static_cast<signed char>(s.two_k_dot);
            t.sym.swapL = s.hc_pair;
            t.owner = h_owner(s);
            t.cost_key = 8 * n_one + 4;
            ++n_one;
            h.terms.push_back(t);
        }
    if (const DotOp* HE = side_op(h.env, recipe_code(Fam::H), {0, 0, 0, 0}, false))
        for (const Fac& e : HE->facs) {
            HTerm t;
            t.D2 = &e.dot;
            t.R = e.ident ? nullptr : e.ptr();
            t.coeff = e.ident ? e.ident_w : e.coeff;
            t.sym.kC2 = static_cast<signed char>(e.two_k_dot);
            t.sym.kR = static_cast<signed char>(e.two_k_src);
            t.sym.swapR = e.hc_pair;
            t.owner = h_owner(e);
            t.cost_key = 8 * n_one + 4;
            ++n_one;
            h.terms.push_back(t);
        }
    // Σ_{i ∈ sys} [a†_i ⊗ S'_i(env)]⁰ + transpose ; Σ_{i ∈ env} [S'_i(sys) ⊗ a†_i]⁰ + transpose
    const std::size_t s_lo = h.terms.size();
    auto emit_s = [&]() {
        emit_s_terms(rules, sysOrbs, envOrbs, [&](bool sys_cre, int i, int /*s*/, double sign) {
            const int cre = recipe_code(Fam::Cre), sp = recipe_code(Fam::S);
            emit(side_op(h.sys, sys_cre ? cre : sp, {i, 0, 0, 0}, false),
                 side_op(h.env, sys_cre ? sp : cre, {i, 0, 0, 0}, false),
                 1,
                 sign,
                 /*env_odd=*/true,
                 true,
                 split ? dist.rank() : dist.s_key_owner(i, 0),
                 static_cast<int>(compop_pair_index(i, i)) * 8 + 1);
        });
    };
    // Σ_{ij ∈ normal half, ordered} Σ_k [A^k_ij ⊗ P'^k_ij]⁰ + transpose, [B^k_ij ⊗ Q'^k_ij]⁰ + transpose,
    // the normal operator on the shorter half and the complementary one on the other. The stores are
    // base-only (i <= j); the (j, i) term is the (i, j) one with both partners' signs (A: (−1)^k each,
    // P: (−1)^k each → +1; B/Q: adjoints → the transpose partner, which the with_hc emission of the
    // canonical term already is). Diagonal i = j: once, B·Q with its partner, A·P (rank 0) with its
    // partner.
    auto emit_pairs = [&]() {
        emit_pair_terms(rules,
                        sys_normal ? sysOrbs : envOrbs,
                        dist,
                        [&](const std::array<int, 4>& key, Fam f, double mult, bool hc, int ow, int mi, int mj) {
                            const int fn = recipe_code(f), fc = recipe_code(f == Fam::A ? Fam::P : Fam::Q);
                            emit(side_op(h.sys, sys_normal ? fn : fc, key, false),
                                 side_op(h.env, sys_normal ? fc : fn, key, false),
                                 key[2],
                                 mult,
                                 false,
                                 hc,
                                 ow,
                                 static_cast<int>(compop_pair_index(mi, mj)) * 8);
                        });
        // the one-leg terms [Σ_ij mult · w_l(ij) F^k_ij ⊗ o_l ⊗ o_p]^0 + transpose, per owner and l
        if (leg.on)
            for (int r = 0; r < dist.size(); ++r)
                for (const int l : leg.comp_orbs)
                    for (int type = 0; type < 3; ++type)
                        for (const int k : {0, 2}) {
                            const std::array<int, 4> nk{l, type, k, r}, ck{l, type, k, 0};
                            const DotOp* n =
                                sys_normal ? side_op(h.sys, kLegCode, nk, false) : side_op(h.env, kLegCode, nk, false);
                            const DotOp* c =
                                sys_normal ? side_op(h.env, kLegCode, ck, false) : side_op(h.sys, kLegCode, ck, false);
                            emit(sys_normal ? n : c, sys_normal ? c : n, k, 1.0, false, true, r, l * 8 + 5);
                        }
    };
    std::size_t s_hi = 0;
    if (!split) {
        emit_s();
        s_hi = h.terms.size();
        if (formed && formed->s && dist.distributed())
            for (std::size_t i = s_lo; i < s_hi; ++i)
                if (h.terms[i].owner != dist.rank())
                    throw std::logic_error("build_comp_su2: an S coupling of a key this rank does not own");
        emit_pairs();
    }
    else {
        // The pair terms set aside to keep the term order, the S' cut to this rank's parts over the
        // loads of the other terms, then the S couplings of its rows.
        emit_pairs();
        TermList post(h.terms.begin() + static_cast<std::ptrdiff_t>(s_lo), h.terms.end());
        h.terms.resize(s_lo);
        split(h, post);
        emit_s();
        s_hi = h.terms.size();
        h.terms.insert(h.terms.end(), post.begin(), post.end());
    }
    _ts.emplace("terms/agree");
    agree_terms(h, dist, s_lo, s_hi);
    _ts.reset();
    if (!device_forming)
        h.comp_forms.clear(); // materialized factors: nothing to form
    return h;
}

namespace {

// Entry lookup by flat start offset.
struct EntryIndex {
    std::map<int, int> by_start;
    explicit EntryIndex(const CoupledBasis& cb) {
        for (int i = 0; i < static_cast<int>(cb.e.size()); ++i)
            by_start[cb.e[static_cast<std::size_t>(i)].start] = i;
    }
    const CoupledEntry& at(const CoupledBasis& cb, int start) const {
        return cb.e[static_cast<std::size_t>(by_start.at(start))];
    }
};

} // namespace

bool in_target_su2(const CoupledEntry& a, const CoupledEntry& b, const SZ& target) {
    for (const SZ& q : su2_rules().fuse(a.q, b.q))
        if (q == target)
            return true;
    return false;
}

namespace {
bool in_target(const CoupledEntry& a, const CoupledEntry& b, const SZ& target) {
    return in_target_su2(a, b, target);
}
} // namespace

std::vector<EffBlock> effective_blocks_su2(const SymmetryRules& rules,
                                           const HTerm& t,
                                           bool sysSide,
                                           const std::vector<SecRange>& secs) {
    const BlockSparseOp* O = sysSide ? t.L : t.R;
    const bool adjoint = sysSide ? t.sym.trL : t.sym.trR;
    const int two_k = sysSide ? t.sym.kL : t.sym.kR;
    std::vector<EffBlock> out;
    if (!O) {
        for (int s = 0; s < static_cast<int>(secs.size()); ++s) {
            const int n = secs[static_cast<std::size_t>(s)].len;
            out.push_back({s, s, nullptr, false, 1.0, n, n});
        }
        return out;
    }
    for (int b = 0; b < O->nblocks(); ++b) {
        const int sb = O->bra[static_cast<std::size_t>(b)], sk = O->ket[static_cast<std::size_t>(b)];
        const int rows = secs[static_cast<std::size_t>(sb)].len, cols = secs[static_cast<std::size_t>(sk)].len;
        // the adjoint tensor: bs_adjoint's block (bra = sk, ket = sb) = c_adj(S_sk, S_sb, k) · mᵀ;
        // the literal transpose (hc) transposes once more — an even count is the stored layout
        const double c = adjoint ? rules.c_adj(secs[static_cast<std::size_t>(sk)].q.two_sz,
                                               secs[static_cast<std::size_t>(sb)].q.two_sz,
                                               two_k)
                                 : 1.0;
        const bool tr = adjoint != t.hc;
        out.push_back({tr ? sk : sb,
                       tr ? sb : sk,
                       &O->blk[static_cast<std::size_t>(b)],
                       tr,
                       c,
                       rows,
                       cols,
                       O->shell(),
                       operand_id(*O, b)});
    }
    return out;
}

double chain_weight_su2(const SymmetryRules& rules,
                        const CompH& h,
                        const HTerm& t,
                        const CoupledEntry& e1,
                        const CoupledEntry& e2,
                        const CoupledEntry& o1,
                        const CoupledEntry& o2,
                        int lb,
                        int lk,
                        int rb,
                        int rk) {
    auto dot = [&](const DenseMatrix* D, int a, int b) {
        if (!D)
            return a == b ? 1.0 : 0.0;
        return t.hc ? (*D)(b, a) : (*D)(a, b);
    };
    const double d1 = dot(t.D1, o1.dot, e1.dot);
    const double d2 = dot(t.D2, o2.dot, e2.dot);
    if (d1 == 0.0 || d2 == 0.0)
        return 0.0;
    // Recoupling scalars of the untransposed chain: a side whose data is transposed (hc, or an
    // hc_pair factor) takes the swapped labels; f2 and the JW ket follow the cross hc.
    const SZ &lbq = h.sysSecs[static_cast<std::size_t>(lb)].q, &lkq = h.sysSecs[static_cast<std::size_t>(lk)].q,
             &rbq = h.envSecs[static_cast<std::size_t>(rb)].q, &rkq = h.envSecs[static_cast<std::size_t>(rk)].q;
    const SymPayload& y = t.sym;
    const bool sL = t.hc != y.swapL, sR = t.hc != y.swapR;
    const double f1s = sL ? rules.block_dot(y.kL, y.kC1, y.kSys, lkq, lbq, e1.dot, o1.dot, e1.q, o1.q, true)
                          : rules.block_dot(y.kL, y.kC1, y.kSys, lbq, lkq, o1.dot, e1.dot, o1.q, e1.q, true);
    const double f1e = sR ? rules.block_dot(y.kR, y.kC2, y.kEnv, rkq, rbq, e2.dot, o2.dot, e2.q, o2.q, false)
                          : rules.block_dot(y.kR, y.kC2, y.kEnv, rbq, rkq, o2.dot, e2.dot, o2.q, e2.q, false);
    const double f2 = t.hc ? rules.term(y.kSys, e1.q, o1.q, e2.q, o2.q, h.target)
                           : rules.term(y.kSys, o1.q, e1.q, o2.q, e2.q, h.target);
    const double jw = t.sys_jw && (t.hc ? o1 : e1).q.is_odd() ? -1.0 : 1.0;
    return t.coeff * d1 * d2 * f1s * f1e * f2 * jw;
}

ChainParts chain_parts_su2(const SymmetryRules& rules,
                           const CompH& h,
                           const HTerm& t,
                           const CoupledEntry& e1,
                           const CoupledEntry& e2,
                           const CoupledEntry& o1,
                           const CoupledEntry& o2,
                           int lb,
                           int lk,
                           int rb,
                           int rk) {
    ChainParts p;
    // the dot element (a, b) as chain_weight_su2 reads it; no dot: the identity
    if (t.D1) {
        p.d1a = t.hc ? e1.dot : o1.dot;
        p.d1b = t.hc ? o1.dot : e1.dot;
    }
    else if (o1.dot != e1.dot)
        return p;
    if (t.D2) {
        p.d2a = t.hc ? e2.dot : o2.dot;
        p.d2b = t.hc ? o2.dot : e2.dot;
    }
    else if (o2.dot != e2.dot)
        return p;
    const SZ &lbq = h.sysSecs[static_cast<std::size_t>(lb)].q, &lkq = h.sysSecs[static_cast<std::size_t>(lk)].q,
             &rbq = h.envSecs[static_cast<std::size_t>(rb)].q, &rkq = h.envSecs[static_cast<std::size_t>(rk)].q;
    const SymPayload& y = t.sym;
    const bool sL = t.hc != y.swapL, sR = t.hc != y.swapR;
    const double f1s = sL ? rules.block_dot(y.kL, y.kC1, y.kSys, lkq, lbq, e1.dot, o1.dot, e1.q, o1.q, true)
                          : rules.block_dot(y.kL, y.kC1, y.kSys, lbq, lkq, o1.dot, e1.dot, o1.q, e1.q, true);
    const double f1e = sR ? rules.block_dot(y.kR, y.kC2, y.kEnv, rkq, rbq, e2.dot, o2.dot, e2.q, o2.q, false)
                          : rules.block_dot(y.kR, y.kC2, y.kEnv, rbq, rkq, o2.dot, e2.dot, o2.q, e2.q, false);
    const double f2 = t.hc ? rules.term(y.kSys, e1.q, o1.q, e2.q, o2.q, h.target)
                           : rules.term(y.kSys, o1.q, e1.q, o2.q, e2.q, h.target);
    const double jw = t.sys_jw && (t.hc ? o1 : e1).q.is_odd() ? -1.0 : 1.0;
    p.s = f1s * f1e * f2 * jw;
    return p;
}

DotBlockVec canonical_psi_su2(const CompH& h) {
    // The block list first, then the zero blocks allocated and filled in parallel.
    DotBlockVec v;
    // dot pair, rows, cols per block in list order
    std::vector<std::array<int, 3>> shape;
    for (const CoupledEntry& a : h.cbL.e)
        for (const CoupledEntry& b : h.cbR.e)
            if (in_target(a, b, h.target)) {
                const int cc = su2_rules().dot_pair(a.dot, b.dot);
                v.blk[cc].blocks.push_back({a.start, b.start, DenseMatrix()});
                shape.push_back({cc, a.len, b.len});
            }
    std::vector<DenseMatrix*> dst;
    dst.reserve(shape.size());
    std::array<std::size_t, kDotSlots> at{};
    for (const auto& sh : shape) {
        const std::size_t cc = static_cast<std::size_t>(sh[0]);
        dst.push_back(&v.blk[cc].blocks[at[cc]++].m);
    }
    const long nb = static_cast<long>(shape.size());
#pragma omp parallel for schedule(dynamic, 8)
    for (long i = 0; i < nb; ++i)
        *dst[static_cast<std::size_t>(i)] =
            DenseMatrix(shape[static_cast<std::size_t>(i)][1], shape[static_cast<std::size_t>(i)][2], 0.0);
    return v;
}

DotBlockVec apply_su2(const CompH& h, const DotBlockVec& psi, const Distribution& dist) {
    if (!h.comp_forms.empty())
        throw std::runtime_error("apply_su2: the Hamiltonian's complementary factors are device-formed shells — "
                                 "it has no host values to apply");
    const EntryIndex iL(h.cbL), iR(h.cbR);
    DotBlockVec sig = canonical_psi_su2(h);
    // output block lookup: (sys start, env start) → block
    std::map<std::pair<int, int>, DenseMatrix*> out;
    for (BlockVec& bv : sig.blk)
        for (BlockVec::Blk& b : bv.blocks)
            out[{b.r0, b.c0}] = &b.m;

    const SymmetryRules& rules = su2_rules();
    const int rank = dist.rank();
    for (const HTerm& t : h.terms) {
        if (t.owner != rank)
            continue;
        // The operator on each side as effective blocks (adjoint / literal transpose applied),
        // materialized per block here — the reference path; the device plan reads the same view.
        auto materialize = [](const std::vector<EffBlock>& eb, const std::vector<SecRange>& secs) {
            std::vector<std::tuple<int, int, DenseMatrix>> bl;
            for (const EffBlock& b : eb) {
                if (!b.m) {
                    const int n = secs[static_cast<std::size_t>(b.bra)].len;
                    DenseMatrix I(n, n, 0.0);
                    for (int x = 0; x < n; ++x)
                        I(x, x) = 1.0;
                    bl.emplace_back(b.bra, b.ket, std::move(I));
                    continue;
                }
                DenseMatrix m = b.tr ? transpose(*b.m) : *b.m;
                for (double& x : m.data())
                    x *= b.scale;
                bl.emplace_back(b.bra, b.ket, std::move(m));
            }
            return bl;
        };
        const auto BL = materialize(effective_blocks_su2(rules, t, true, h.sysSecs), h.sysSecs);
        const auto BR = materialize(effective_blocks_su2(rules, t, false, h.envSecs), h.envSecs);
        for (const BlockVec& bv : psi.blk)
            for (const BlockVec::Blk& pb : bv.blocks) {
                const CoupledEntry& e1 = iL.at(h.cbL, pb.r0);
                const CoupledEntry& e2 = iR.at(h.cbR, pb.c0);
                for (const auto& [lb, lk, Lm] : BL) {
                    if (lk != e1.bsec)
                        continue;
                    for (const auto& [rb, rk, Rm] : BR) {
                        if (rk != e2.bsec)
                            continue;
                        // every output entry (lb, c1', S_sys') × (rb, c2', S_env') in the target
                        for (const CoupledEntry& o1 : h.cbL.e) {
                            if (o1.bsec != lb)
                                continue;
                            for (const CoupledEntry& o2 : h.cbR.e) {
                                if (o2.bsec != rb || !in_target(o1, o2, h.target))
                                    continue;
                                const double w = chain_weight_su2(rules, h, t, e1, e2, o1, o2, lb, lk, rb, rk);
                                if (w == 0.0)
                                    continue;
                                DenseMatrix* dst = out.at({o1.start, o2.start});
                                const DenseMatrix T = matmul(Lm, matmul(pb.m, transpose(Rm)));
                                for (std::size_t e = 0; e < T.data().size(); ++e)
                                    dst->data()[e] += w * T.data()[e];
                            }
                        }
                    }
                }
            }
    }
    return sig;
}

} // namespace compop
