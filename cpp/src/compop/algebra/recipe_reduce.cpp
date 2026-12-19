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

// The forming recipes reduced to factor lists, for both symmetries: the merge of the contributions
// into factors, borrowed or formed, and the host forming of a factor block.
#include <algorithm>
#include <array>
#include <exception>
#include <functional>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/util/config.hpp"

namespace compop {

int FormingEntries::base_of(const BlockSparseOp& O) {
    const auto [it, fresh] = src_base.try_emplace(&O, static_cast<int>(src.size()));
    if (fresh)
        for (int x = 0; x < O.nblocks(); ++x)
            src.push_back(O.blk[static_cast<std::size_t>(x)].data().data());
    return it->second;
}

void FormingEntries::clear() {
    std::unordered_map<const double*, std::vector<FormEntry>>::clear();
    src.clear();
    src_base.clear();
    wcls.clear();
}

void form_block_host(DenseMatrix& out, const std::vector<FormEntry>& es) {
    double* d = out.data().data();
    const int cols = out.cols();
    bool first = true;
    for (const FormEntry& e : es) {
        if (e.rows != out.rows() || e.cols != cols)
            throw std::runtime_error("form_block_host: an entry off the block shape");
        const double w = e.w, sc = e.scale;
        const double* s = e.src;
        // element n of op(src), with the adjoint's scale applied first
        auto v = [&](std::size_t n) { return sc == 1.0 ? s[n] : s[n] * sc; };
        if (!e.transpose) {
            const std::size_t n = static_cast<std::size_t>(e.rows) * cols;
            if (first)
                for (std::size_t i = 0; i < n; ++i)
                    d[i] = v(i) * w;
            else
                for (std::size_t i = 0; i < n; ++i)
                    d[i] += w * v(i);
        }
        else {
            // s is cols × rows
            for (int r = 0; r < e.rows; ++r) {
                double* dr = d + static_cast<std::size_t>(r) * cols;
                if (first)
                    for (int c = 0; c < cols; ++c)
                        dr[c] = v(static_cast<std::size_t>(c) * e.rows + r) * w;
                else
                    for (int c = 0; c < cols; ++c)
                        dr[c] += w * v(static_cast<std::size_t>(c) * e.rows + r);
            }
        }
        first = false;
    }
    if (first)
        std::fill(out.data().begin(), out.data().end(), 0.0);
}

namespace {

// One factor of an output operator: the merge key and the contributions in recipe order.
struct Group {
    int op = 0;
    int did = 0, two_k_src = 0, two_k_dot = 0, two_k_out = 0;
    bool hc_pair = false, borrow = false;
    std::vector<const SContrib*> cs;
};

// The blocks of a formed factor, in block order: data and reductions.
struct Formed {
    std::vector<const double*> blk;
    std::vector<std::vector<FormEntry>> es;
};

using Take = std::function<void(const RecipeKey&, DotOp&, const std::vector<int>&)>;

// The shared reduction: returns the output operators in order of first appearance and hands each
// one's factor list, with the dot id of every factor, to `take` (or moves it into (*ops)[op]).
std::vector<RecipeKey> reduce_core(const SymmetryRules& rules,
                                   const std::vector<SContrib>& recipe,
                                   const std::vector<DenseMatrix>& dots,
                                   const std::vector<SecRange>& secs,
                                   int M,
                                   bool shells,
                                   FormingEntries* forms,
                                   const std::vector<char>* live,
                                   std::vector<DotOp>* ops,
                                   const Take& take) {
    if (shells && !forms)
        throw std::invalid_argument("reduce_recipe: shells need their forming reductions");
    const bool su2 = rules.spin_adapted();

    // Pass 1: the output operators and their factors, both in order of first appearance (a recipe
    // emits the contributions of one output mostly in a row, so the last output is tried first).
    std::vector<RecipeKey> keys;
    std::vector<std::vector<int>> op_groups;
    std::vector<Group> groups;
    {
        std::map<RecipeKey, int> opidx;
        std::unordered_map<std::array<int, 6>, int, ArrayHash> gidx; // {op, did, ranks, partner}
        int last = -1;
        RecipeKey last_key;
        for (const SContrib& c : recipe) {
            if (last < 0 || c.family != last_key.first || c.key != last_key.second) {
                last_key = {c.family, c.key};
                const auto [it, fresh] = opidx.try_emplace(last_key, static_cast<int>(keys.size()));
                if (fresh) {
                    keys.push_back(last_key);
                    op_groups.emplace_back();
                }
                last = it->second;
            }
            int g = static_cast<int>(groups.size());
            if (c.borrow) {
                if (c.tr || c.parBra || c.parKet || c.hc_pair)
                    throw std::invalid_argument("reduce_recipe: a borrow contribution with a transpose or parity");
                groups.push_back({last, c.did, c.two_k_src, c.two_k_dot, c.two_k_out, false, true, {}});
                op_groups[static_cast<std::size_t>(last)].push_back(g);
            }
            else {
                const auto [it, fresh] =
                    gidx.try_emplace({last, c.did, c.two_k_src, c.two_k_dot, c.two_k_out, c.hc_pair ? 1 : 0}, g);
                if (fresh) {
                    groups.push_back({last, c.did, c.two_k_src, c.two_k_dot, c.two_k_out, c.hc_pair, false, {}});
                    op_groups[static_cast<std::size_t>(last)].push_back(g);
                }
                g = it->second;
            }
            groups[static_cast<std::size_t>(g)].cs.push_back(&c);
        }
    }
    const int nop = static_cast<int>(keys.size());
    if (!take)
        ops->assign(static_cast<std::size_t>(nop), DotOp{});
    // the forming sources' indices in *forms, per contribution (numbered here, on one thread)
    std::vector<int> cbase;
    if (forms) {
        cbase.resize(recipe.size());
        const BlockSparseOp* last_src = nullptr;
        int last_base = 0;
        for (std::size_t i = 0; i < recipe.size(); ++i) {
            if (recipe[i].src != last_src) {
                last_src = recipe[i].src;
                last_base = forms->base_of(*last_src);
            }
            cbase[i] = last_base;
        }
    }

    // Pass 2: one factor per group, every operator on one thread, the largest first.
    const bool keep = forms != nullptr;
    std::vector<Formed> formed(keep ? groups.size() : 0);
    std::vector<std::size_t> work(static_cast<std::size_t>(nop), 0);
    for (const Group& g : groups)
        for (const SContrib* c : g.cs)
            work[static_cast<std::size_t>(g.op)] += static_cast<std::size_t>(c->src->nblocks());
    std::vector<int> order(static_cast<std::size_t>(nop));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return work[static_cast<std::size_t>(a)] > work[static_cast<std::size_t>(b)];
    });
    const long nsec = static_cast<long>(secs.size());
    std::exception_ptr err;
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < nop; ++i) {
        try {
            const int op = order[static_cast<std::size_t>(i)];
            DotOp O;
            O.secs = secs;
            O.M = M;
            std::vector<int> did;
            for (const int gi : op_groups[static_cast<std::size_t>(op)]) {
                const Group& g = groups[static_cast<std::size_t>(gi)];
                Fac f;
                f.dot = dots[static_cast<std::size_t>(g.did)];
                f.coeff = 1.0;
                f.two_k_src = g.two_k_src;
                f.two_k_dot = g.two_k_dot;
                f.two_k_out = g.two_k_out;
                f.hc_pair = g.hc_pair;
                did.push_back(g.did);
                const SContrib& c0 = *g.cs.front();
                f.src_id = c0.src->id.get();
                if (!g.borrow) {
                    bool id = true;
                    double sw = 0.0;
                    for (const SContrib* cp : g.cs) {
                        const OpId oid = cp->src->id.get();
                        id = id && oid.named() && oid.fam == Fam::IX && !cp->tr && !cp->parBra && !cp->parKet
                             && !cp->hc_pair;
                        sw += cp->zeroed ? cp->w_owned : cp->w; // the factor is completed over the ranks
                    }
                    f.ident = id;
                    f.ident_w = id ? sw : 0.0;
                }
                // the factor is a stored operator: borrow it (in SU(2) mode also a single trivial
                // contribution)
                if (g.borrow
                    || (su2 && g.cs.size() == 1 && c0.w == 1.0 && !c0.tr && !c0.parBra && !c0.parKet && !c0.hc_pair)) {
                    f.src = c0.src;
                    f.coeff = c0.w;
                    O.facs.push_back(std::move(f));
                    continue;
                }
                // Formed: per contribution and stored block the block (ob, ok) it lands on (the
                // adjoint and the partner each transpose once) and its weight with the sector
                // parities of the stored block and the adjoint's per-block scale.
                Formed scratch;
                Formed& F = keep ? formed[static_cast<std::size_t>(gi)] : scratch;
                BlockSparseOp& B = f.block;
                std::unordered_map<long, int> at;
                for (const SContrib* cp : g.cs) {
                    const SContrib& c = *cp;
                    const BlockSparseOp& src = *c.src;
                    if (!shells && c.w != 0.0 && src.shell())
                        throw std::runtime_error("reduce_recipe: a stub source has no values to materialize");
                    const bool tr = c.tr != c.hc_pair;
                    for (int x = 0; x < src.nblocks(); ++x) {
                        const int sb = src.bra[static_cast<std::size_t>(x)], sk = src.ket[static_cast<std::size_t>(x)];
                        const int ob = tr ? sk : sb, ok = tr ? sb : sk;
                        if (live && (!(*live)[static_cast<std::size_t>(ob)] || !(*live)[static_cast<std::size_t>(ok)]))
                            continue; // a block no wavefunction of the bond reaches
                        const int rows = tr ? src.bcols(x) : src.brows(x);
                        const int cols = tr ? src.brows(x) : src.bcols(x);
                        const auto [it, fresh] = at.try_emplace(ob * nsec + ok, B.nblocks());
                        const int b = it->second;
                        if (fresh) {
                            B.bra.push_back(ob);
                            B.ket.push_back(ok);
                            if (shells) {
                                B.why = StubWhy::Formed;
                                B.blk.emplace_back(std::min(rows, cols), 1, 0.0);
                                B.vrows.push_back(rows);
                                B.vcols.push_back(cols);
                            }
                            else {
                                B.blk.emplace_back(rows, cols, 0.0);
                            }
                            F.es.emplace_back();
                        }
                        else if (rows != B.brows(b) || cols != B.bcols(b)) {
                            throw std::runtime_error("reduce_recipe: two source blocks of one block differ in shape");
                        }
                        double wp = c.w;
                        if (c.parBra && secs[static_cast<std::size_t>(sb)].q.is_odd())
                            wp = -wp;
                        if (c.parKet && secs[static_cast<std::size_t>(sk)].q.is_odd())
                            wp = -wp;
                        const double sc = c.tr ? rules.c_adj(secs[static_cast<std::size_t>(sk)].q.two_sz,
                                                             secs[static_cast<std::size_t>(sb)].q.two_sz,
                                                             c.two_k_src)
                                               : 1.0;
                        const double w = wp * sc;
                        // a zero weight (a contribution another rank owns, a forbidden adjoint
                        // block) keeps the structure only and never reads the source
                        if (w == 0.0)
                            continue;
                        const DenseMatrix& m = src.blk[static_cast<std::size_t>(x)];
                        if (shells && ob == ok) { // the block diagonal (the preconditioner)
                            DenseMatrix& d = B.blk[static_cast<std::size_t>(b)];
                            const int n = std::min(d.rows(), std::min(rows, cols));
                            if (src.shell())
                                for (int e = 0; e < n; ++e)
                                    d(e, 0) += w * m(e, 0);
                            else
                                for (int e = 0; e < n; ++e)
                                    d(e, 0) += w * m(e, e);
                        }
                        std::vector<FormEntry>& es = F.es[static_cast<std::size_t>(b)];
                        es.push_back({m.data().data(),
                                      wp,
                                      sc,
                                      tr,
                                      rows,
                                      cols,
                                      src.brows(x),
                                      src.bcols(x),
                                      src.shell(),
                                      operand_id(src, x),
                                      cbase.empty() ? -1 : cbase[static_cast<std::size_t>(cp - recipe.data())] + x});
                    }
                }
                if (!shells)
                    for (int b = 0; b < B.nblocks(); ++b)
                        form_block_host(B.blk[static_cast<std::size_t>(b)], F.es[static_cast<std::size_t>(b)]);
                if (keep)
                    for (const DenseMatrix& m : B.blk)
                        F.blk.push_back(m.data().data());
                O.facs.push_back(std::move(f));
            }
            if (take)
                take(keys[static_cast<std::size_t>(op)], O, did);
            else
                (*ops)[static_cast<std::size_t>(op)] = std::move(O);
        }
        catch (...) {
#pragma omp critical(reduce_recipe_err)
            if (!err)
                err = std::current_exception();
        }
    }
    if (err)
        std::rethrow_exception(err);

    // Pass 3: the forming outputs.
    if (forms)
        for (Formed& F : formed)
            for (std::size_t b = 0; b < F.blk.size(); ++b)
                (*forms)[F.blk[b]] = std::move(F.es[b]);
    return keys;
}

} // namespace

std::map<RecipeKey, DotOp> reduce_recipe(const SymmetryRules& rules,
                                         const std::vector<SContrib>& recipe,
                                         const std::vector<DenseMatrix>& dots,
                                         const std::vector<SecRange>& secs,
                                         int M,
                                         bool shells,
                                         FormingEntries* forms,
                                         const std::vector<char>* live) {
    std::vector<DotOp> ops;
    const std::vector<RecipeKey> keys = reduce_core(rules, recipe, dots, secs, M, shells, forms, live, &ops, {});
    std::map<RecipeKey, DotOp> out;
    for (std::size_t op = 0; op < keys.size(); ++op)
        out.emplace(keys[op], std::move(ops[op]));
    return out;
}

void reduce_recipe_each(const SymmetryRules& rules,
                        const std::vector<SContrib>& recipe,
                        const std::vector<DenseMatrix>& dots,
                        const std::vector<SecRange>& secs,
                        int M,
                        const std::function<void(const RecipeKey&, DotOp&, const std::vector<int>&)>& take) {
    reduce_core(rules, recipe, dots, secs, M, false, nullptr, nullptr, nullptr, take);
}

} // namespace compop

namespace compop {

std::vector<std::pair<RecipeKey, Fac>> reduce_groups(const SymmetryRules& rules,
                                                     const std::vector<SGroup>& groups,
                                                     const std::vector<DenseMatrix>& dots,
                                                     const RenormBlock& X,
                                                     const std::vector<SecRange>& secs,
                                                     const std::vector<char>* live,
                                                     const std::function<ClassView(const SGroup&)>& class_of,
                                                     const std::function<int(const BlockSparseOp&)>& owner_of,
                                                     int me,
                                                     FormingEntries& forms) {
    const int nsec = static_cast<int>(secs.size());
    struct DiagDst {
        int k;     // the weight column
        int g;     // the class pair
        double* d; // the block's diagonal
        int n;
    };
    // One group's share: its factors, its member weights (offsets from its own first), the forming
    // entries of its shells (nm < 0: a shell without one) and the work of its block diagonals. The
    // groups are independent: built in parallel, then merged in group order.
    struct Part {
        std::vector<std::pair<RecipeKey, Fac>> out;
        std::vector<double> wcls;
        std::vector<std::pair<const double*, FormEntry>> ents;
        ClassView cv;
        // The block diagonals (the preconditioner) are weighted member sums, C = D · W on the device
        // over the class's diagonal pairs: per pair its first row in C (-1: not diagonal) and its
        // parity and adjoint factor; per element its offset in a member slot. The weights are the
        // keys' columns in wcls, which follow each other from dwoff.
        std::vector<long> drow, dsrc;
        std::vector<double> dfac;
        std::vector<DiagDst> ddst;
        long dwoff = 0;
        int dnk = 0;
    };
    const auto build = [&](const SGroup& G, Part& q) {
        const std::size_t nm = G.members.size();
        std::vector<const BlockSparseOp*> op(nm, nullptr);
        std::vector<int> ow(nm, -1);
        // the members present (every rank holds every key), and their owners; a cre class is
        // complete on every rank (owner -1: every rank forms from it)
        for (std::size_t m = 0; m < nm; ++m) {
            const std::array<int, 4>& key = G.members[m];
            if (G.kind == OpKind::Cre) {
                const int l = loc(X, key[0]);
                if (l >= 0 && static_cast<std::size_t>(l) < X.cre.size())
                    op[m] = &X.cre[static_cast<std::size_t>(l)][static_cast<std::size_t>(key[2])];
                ow[m] = G.cre_owner;
                continue;
            }
            const OpStore<std::array<int, 4>>& st = G.kind == OpKind::A ? X.A : X.B;
            const auto it = st.m.find(key);
            if (it != st.m.end()) {
                op[m] = &it->second;
                ow[m] = owner_of(it->second);
            }
        }
        const auto mine = [&](std::size_t m) { return ow[m] == me || ow[m] < 0; };
        const bool tr = G.tr != G.hc_pair;
        ClassView& cv = q.cv;
        bool resolved = false;
        // the pair (bra·nsec + ket) → the class pair
        std::vector<int> pidx;
        // Per own member: the class pairs of its blocks; the union of the pairs over the own members
        // with blocks, and their count.
        std::vector<std::vector<int>> mpair;
        std::vector<char> uall, mbad; // mbad: a member with a block outside the class
        std::size_t n_own = 0;
        std::vector<long>&drow = q.drow, &dsrc = q.dsrc;
        std::vector<long> cm; // the group's member → the class's member (-1: not in the class)
        std::vector<double>& dfac = q.dfac;
        std::vector<DiagDst>& ddst = q.ddst;
        long& dwoff = q.dwoff;
        int& dnk = q.dnk;
        std::vector<std::size_t> nzw; // the members with a weight in the key's column
        std::vector<int> owners;
        std::vector<char> used_part;
        std::vector<int> blk_of;
        q.out.reserve(G.keys.size());
        for (std::size_t c = 0; c < G.keys.size(); ++c) {
            const double* Wc = G.W.data() + nm * c;
            nzw.clear();
            owners.clear();
            for (std::size_t m = 0; m < nm; ++m)
                if (Wc[m] != 0.0) {
                    nzw.push_back(m);
                    if (op[m])
                        owners.push_back(ow[m]);
                }
            std::sort(owners.begin(), owners.end());
            owners.erase(std::unique(owners.begin(), owners.end()), owners.end());
            for (const int r : owners) {
                std::array<int, 4> okey = G.keys[c];
                if (G.owner_key)
                    okey[3] = r;
                Fac f;
                f.dot = dots[static_cast<std::size_t>(G.did)];
                f.two_k_src = G.two_k_src;
                f.two_k_dot = G.two_k_dot;
                f.two_k_out = G.two_k_out;
                f.hc_pair = G.hc_pair;
                bool blocks = false; // an own member with a weight holds blocks
                bool named = false;
                for (const std::size_t m : nzw) {
                    if (!op[m] || ow[m] != r)
                        continue;
                    if (!named) {
                        f.src_id = op[m]->id.get();
                        named = true;
                    }
                    if ((r == me || r < 0) && op[m]->nblocks() > 0) {
                        blocks = true;
                        break;
                    }
                }
                BlockSparseOp& B = f.block;
                B.why = StubWhy::Formed;
                if (!blocks) { // applied by its owner alone, or empty
                    q.out.emplace_back(RecipeKey{G.family, okey}, std::move(f));
                    continue;
                }
                if (!resolved) {
                    resolved = true;
                    cv = class_of(G);
                    if (!cv.cls)
                        throw std::logic_error("reduce_groups: an own class that is not stacked");
                    cm.assign(nm, -1);
                    for (std::size_t mc = 0; mc < cv.cls->members.size(); ++mc) {
                        const std::array<int, 4> key{cv.cls->members[mc][0], cv.cls->members[mc][1], G.s, G.t};
                        const auto it = std::lower_bound(G.members.begin(), G.members.end(), key);
                        if (it != G.members.end() && *it == key)
                            cm[static_cast<std::size_t>(it - G.members.begin())] = static_cast<long>(mc);
                    }
                    pidx.assign(static_cast<std::size_t>(nsec) * static_cast<std::size_t>(nsec), -1);
                    for (std::size_t g = 0; g < cv.cls->pairs.size(); ++g)
                        pidx[static_cast<std::size_t>(cv.cls->pairs[g].bra) * static_cast<std::size_t>(nsec)
                             + static_cast<std::size_t>(cv.cls->pairs[g].ket)] = static_cast<int>(g);
                    mpair.assign(nm, {});
                    mbad.assign(nm, 0);
                    uall.assign(cv.cls->pairs.size(), 0);
                    for (std::size_t m = 0; m < nm; ++m) {
                        if (!op[m] || !mine(m))
                            continue;
                        const BlockSparseOp& O = *op[m];
                        if (O.nblocks() > 0)
                            ++n_own;
                        for (int x = 0; x < O.nblocks(); ++x) {
                            const int sb = O.bra[static_cast<std::size_t>(x)], sk = O.ket[static_cast<std::size_t>(x)];
                            const int g = pidx[static_cast<std::size_t>(sb) * nsec + static_cast<std::size_t>(sk)];
                            if (g < 0) {
                                mbad[m] = 1;
                                continue;
                            }
                            mpair[m].push_back(g);
                            uall[static_cast<std::size_t>(g)] = 1;
                        }
                    }
                    const std::vector<StackPair>& cp = cv.cls->pairs;
                    drow.assign(cp.size(), -1);
                    dfac.assign(cp.size(), 0.0);
                    for (std::size_t g = 0; g < cp.size(); ++g) {
                        const int sb = cp[g].bra, sk = cp[g].ket;
                        if (sb != sk)
                            continue;
                        double fd = 1.0;
                        if (G.parBra && secs[static_cast<std::size_t>(sb)].q.is_odd())
                            fd = -fd;
                        if (G.parKet && secs[static_cast<std::size_t>(sk)].q.is_odd())
                            fd = -fd;
                        if (G.tr)
                            fd *= rules.c_adj(secs[static_cast<std::size_t>(sk)].q.two_sz,
                                              secs[static_cast<std::size_t>(sb)].q.two_sz,
                                              G.two_k_src);
                        dfac[g] = fd;
                        drow[g] = static_cast<long>(dsrc.size());
                        const int n = std::min(cp[g].rows, cp[g].cols);
                        for (int i = 0; i < n; ++i)
                            dsrc.push_back(static_cast<long>(cp[g].off) + static_cast<long>(i) * (cp[g].cols + 1));
                    }
                }
                const StackClass& K = *cv.cls;
                // the members' weights, in class order
                const long woff = static_cast<long>(q.wcls.size());
                if (dnk == 0)
                    dwoff = woff;
                q.wcls.resize(q.wcls.size() + K.members.size(), 0.0);
                for (const std::size_t m : nzw)
                    if (cm[m] >= 0 && mine(m))
                        q.wcls[static_cast<std::size_t>(woff + cm[m])] = Wc[m];
                // the pairs of the own members with a weight, in class order: every own pair when every
                // own member with blocks has a weight
                std::size_t n_w = 0;
                for (const std::size_t m : nzw) {
                    if (!op[m] || !mine(m))
                        continue;
                    if (mbad[m])
                        throw std::logic_error("reduce_groups: a member block outside its class");
                    if (!mpair[m].empty())
                        ++n_w;
                }
                if (n_w != n_own) {
                    used_part.assign(K.pairs.size(), 0);
                    for (const std::size_t m : nzw)
                        if (op[m] && mine(m))
                            for (const int g : mpair[m])
                                used_part[static_cast<std::size_t>(g)] = 1;
                }
                const std::vector<char>& used = n_w != n_own ? used_part : uall;
                const auto keeps = [&](std::size_t g) {
                    if (!used[g])
                        return false;
                    const int ob = tr ? K.pairs[g].ket : K.pairs[g].bra, ok = tr ? K.pairs[g].bra : K.pairs[g].ket;
                    return !live || ((*live)[static_cast<std::size_t>(ob)] && (*live)[static_cast<std::size_t>(ok)]);
                };
                std::size_t nb = 0;
                for (std::size_t g = 0; g < K.pairs.size(); ++g)
                    nb += keeps(g) ? 1 : 0;
                B.bra.reserve(nb);
                B.ket.reserve(nb);
                B.blk.reserve(nb);
                B.vrows.reserve(nb);
                B.vcols.reserve(nb);
                blk_of.assign(K.pairs.size(), -1); // class pair → block of B
                for (std::size_t g = 0; g < K.pairs.size(); ++g) {
                    if (!keeps(g))
                        continue;
                    const StackPair& P = K.pairs[g];
                    const int sb = P.bra, sk = P.ket;
                    const int ob = tr ? sk : sb, ok = tr ? sb : sk;
                    const int rows = tr ? P.cols : P.rows, cols = tr ? P.rows : P.cols;
                    blk_of[g] = B.nblocks();
                    B.bra.push_back(ob);
                    B.ket.push_back(ok);
                    B.blk.emplace_back(std::min(rows, cols), 1, 0.0);
                    B.vrows.push_back(rows);
                    B.vcols.push_back(cols);
                    double wp = 1.0;
                    if (G.parBra && secs[static_cast<std::size_t>(sb)].q.is_odd())
                        wp = -wp;
                    if (G.parKet && secs[static_cast<std::size_t>(sk)].q.is_odd())
                        wp = -wp;
                    const double sc = G.tr ? rules.c_adj(secs[static_cast<std::size_t>(sk)].q.two_sz,
                                                         secs[static_cast<std::size_t>(sb)].q.two_sz,
                                                         G.two_k_src)
                                           : 1.0;
                    FormEntry e{};
                    e.nm = -1;
                    if (wp * sc == 0.0) { // a forbidden adjoint block keeps the structure only
                        q.ents.emplace_back(B.blk.back().data().data(), e);
                        continue;
                    }
                    e.src = nullptr;
                    e.w = wp;
                    e.scale = sc;
                    e.transpose = tr;
                    e.rows = rows;
                    e.cols = cols;
                    e.src_rows = P.rows;
                    e.src_cols = P.cols;
                    e.src_ix = -1;
                    e.cls = cv.base + P.off;
                    e.stride = static_cast<long>(K.stride);
                    e.woff = woff;
                    e.nm = static_cast<int>(K.members.size());
                    q.ents.emplace_back(B.blk.back().data().data(), e);
                }
                // the block diagonals: this key's weight column and where its diagonal pairs land
                for (std::size_t g = 0; g < K.pairs.size(); ++g) {
                    const int b = blk_of[g];
                    if (b < 0 || drow[g] < 0 || dfac[g] == 0.0)
                        continue;
                    DenseMatrix& dm = B.blk[static_cast<std::size_t>(b)];
                    ddst.push_back({dnk, static_cast<int>(g), dm.data().data(), dm.rows()});
                }
                ++dnk;
                q.out.emplace_back(RecipeKey{G.family, okey}, std::move(f)); // moved: the forming keys are its blocks
            }
        }
    };
    std::vector<Part> parts(groups.size());
    {
        const long ng = static_cast<long>(groups.size());
        std::exception_ptr err;
#pragma omp parallel for schedule(dynamic, 1)
        for (long gi = 0; gi < ng; ++gi) {
            try {
                build(groups[static_cast<std::size_t>(gi)], parts[static_cast<std::size_t>(gi)]);
            }
            catch (...) {
#pragma omp critical(reduce_groups_err)
                if (!err)
                    err = std::current_exception();
            }
        }
        if (err)
            std::rethrow_exception(err);
    }
    // The merge, in group order: the weights after the earlier groups', the entries keyed by their
    // shells, then the block diagonals (device GEMMs, one caller).
    std::size_t nout = 0, nent = 0, nw = 0;
    for (const Part& q : parts) {
        nout += q.out.size();
        nent += q.ents.size();
        nw += q.wcls.size();
    }
    std::vector<std::pair<RecipeKey, Fac>> out;
    out.reserve(nout);
    forms.reserve(forms.size() + nent);
    forms.wcls.reserve(forms.wcls.size() + nw);
    for (std::size_t gi = 0; gi < parts.size(); ++gi) {
        Part& q = parts[gi];
        const long base = static_cast<long>(forms.wcls.size());
        forms.wcls.insert(forms.wcls.end(), q.wcls.begin(), q.wcls.end());
        for (auto& [ptr, e] : q.ents) {
            std::vector<FormEntry>& es = forms[ptr];
            es.clear();
            if (e.nm < 0)
                continue;
            e.woff += base;
            es.push_back(e);
        }
        const std::vector<DiagDst>& ddst = q.ddst;
        const int dnk = q.dnk;
        if (dnk > 0 && !ddst.empty()) {
            const std::vector<long>&drow = q.drow, &dsrc = q.dsrc;
            const std::vector<double>& dfac = q.dfac;
            const long dwoff = base + q.dwoff;
            const ClassView& cv = q.cv;
            const StackClass& K = *cv.cls;
            const long E = static_cast<long>(dsrc.size());
            std::vector<double> C(static_cast<std::size_t>(E) * static_cast<std::size_t>(dnk));
            gpu_class_diag_gemm(cv.base,
                                static_cast<long>(K.stride),
                                static_cast<int>(K.members.size()),
                                dsrc,
                                forms.wcls.data() + dwoff,
                                dnk,
                                C.data());
            for (const DiagDst& x : ddst) {
                const double f = dfac[static_cast<std::size_t>(x.g)];
                const double* c = C.data() + drow[static_cast<std::size_t>(x.g)] + E * x.k;
                for (int i = 0; i < x.n; ++i)
                    x.d[i] = f * c[i];
            }
        }
        for (auto& x : q.out)
            out.push_back(std::move(x));
        q = Part{};
    }
    return out;
}

} // namespace compop
