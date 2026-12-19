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

// The structural GEMM flops of terms (matvec/term_cost.hpp), the cost the S split places by.
#include "compop/matvec/term_cost.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <tuple>
#include <unordered_map>

#include "compop/core/coupled.hpp"
#include "compop/core/matrix.hpp"
#include "compop/heff/comp.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/compiler.hpp"
#include "compop/matvec/expander.hpp"
#include "compop/matvec/psi_layout.hpp"
#include "compop/util/cprof.hpp"

namespace compop {

namespace {

// The extent of a block's sectors.
int block_extent(const std::vector<SecRange>& secs) {
    int n = 0;
    for (const SecRange& s : secs)
        n = std::max(n, s.start + s.len);
    return n;
}

double gemm_flops(int m, int n, int k) {
    return 2.0 * m * n * k;
}

double chain_flops(const UnitChains& tp) {
    double f = 0.0;
    for (const MatvecPlan::G1& g : tp.g1)
        f += gemm_flops(g.rows, g.cols, g.k);
    for (const MatvecPlan::G2& g : tp.g2)
        f += gemm_flops(g.rows, g.cols, g.k);
    return f;
}

// Σ cost(group) over the groups, costed in parallel (the largest groups first, by their terms' block pairs) and
// summed in group order (the same sum on every run).
template <class Cost>
double group_sum(const std::vector<std::vector<const HTerm*>>& groups, Cost&& cost) {
    const long ng = static_cast<long>(groups.size());
    std::vector<double> f(groups.size(), 0.0), work(groups.size(), 0.0);
    std::vector<long> by_work(groups.size());
    for (long g = 0; g < ng; ++g) {
        by_work[static_cast<std::size_t>(g)] = g;
        for (const HTerm* t : groups[static_cast<std::size_t>(g)])
            work[static_cast<std::size_t>(g)] +=
                static_cast<double>(t->L ? t->L->nblocks() : 1) * static_cast<double>(t->R ? t->R->nblocks() : 1);
    }
    std::stable_sort(by_work.begin(), by_work.end(), [&](long x, long y) {
        return work[static_cast<std::size_t>(x)] > work[static_cast<std::size_t>(y)];
    });
#pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < ng; ++i) {
        const long g = by_work[static_cast<std::size_t>(i)];
        f[static_cast<std::size_t>(g)] = cost(groups[static_cast<std::size_t>(g)]);
    }
    double sum = 0.0;
    for (const double x : f)
        sum += x;
    return sum;
}

// Each GEMM of a group's chains to the S row it serves: one that reads a block of an S operand to the block's
// bra, one that reads the other operator to the row of the first GEMM that consumes its output
// (through a pre-sum slot too), a stage-2 GEMM to the row of the stage-1 GEMM that wrote its input.
// cost(m, n, k) is added to rows[row].
template <class Cost>
void attribute_rows(const UnitChains& tp,
                    const std::vector<const BlockSparseOp*>& Ss,
                    std::vector<double>& rows,
                    Cost&& cost) {
    std::unordered_map<const double*, int> blk; // the data of a block of an S operand → its bra
    for (const BlockSparseOp* S : Ss)
        for (int x = 0; x < S->nblocks(); ++x)
            blk.emplace(S->blk[static_cast<std::size_t>(x)].data().data(), S->bra[static_cast<std::size_t>(x)]);
    const auto row_of = [&](int op) {
        const auto it = blk.find(tp.ops[static_cast<std::size_t>(op)].host);
        return it == blk.end() ? -1 : it->second;
    };
    std::unordered_map<long, int> u_row; // a U slot → its row
    for (const MatvecPlan::G1& g : tp.g1) {
        const int r = row_of(g.b_op);
        if (r >= 0)
            u_row.emplace(g.u_off, r);
    }
    std::unordered_map<long, std::vector<long>> pre_src; // a pre-sum slot → its U sources
    for (const MatvecPlan::Red& p : tp.pre)
        if (p.from_u)
            pre_src[p.s_off].push_back(p.v_off);
    for (const MatvecPlan::G2& g : tp.g2) {
        int r = row_of(g.a_op);
        std::vector<long> inputs;
        if (g.b_v) {
            const auto it = pre_src.find(g.b_off);
            if (it != pre_src.end())
                inputs = it->second;
        }
        else if (!g.b_psi)
            inputs.push_back(g.b_off);
        if (r < 0)
            for (long u : inputs) {
                const auto it = u_row.find(u);
                if (it != u_row.end()) {
                    r = it->second;
                    break;
                }
            }
        else
            for (long u : inputs)
                u_row.emplace(u, r); // a stage-1 GEMM on the other operator goes with its first reader
        if (r >= 0)
            rows[static_cast<std::size_t>(r)] += cost(g.rows, g.cols, g.k);
    }
    for (const MatvecPlan::G1& g : tp.g1) {
        int r = row_of(g.b_op);
        if (r < 0) {
            const auto it = u_row.find(g.u_off);
            r = it == u_row.end() ? -1 : it->second;
        }
        if (r >= 0)
            rows[static_cast<std::size_t>(r)] += cost(g.rows, g.cols, g.k);
    }
}

} // namespace

U1TermCost::U1TermCost(const SZ& target, const std::vector<SecRange>& Ls, const std::vector<SecRange>& Rs)
    : ex_(std::make_unique<U1ChainExpander>(symmetry_rules(SymMode::U1),
                                            target,
                                            Ls,
                                            Rs,
                                            block_extent(Ls),
                                            block_extent(Rs))) {
    ex_->prepare();
}

U1TermCost::~U1TermCost() = default;

// The flops of the chains the plan runs for t as a group of its own (U1ChainExpander::expand_term, then
// prune_chains and order_chains, counted without the U slot layout).
double U1TermCost::flops(const HTerm& t) const {
    return flops(std::vector<const HTerm*>{&t});
}

double U1TermCost::flops(const std::vector<const HTerm*>& group) const {
    std::vector<const HTerm*> live;
    for (const HTerm* t : group)
        if (t->coeff != 0.0)
            live.push_back(t);
    if (live.empty())
        return 0.0;
    UnitChains tp;
    ex_->expand_group(live, tp);
    prune_chains(tp);
    return ordered_flops(tp);
}

double U1TermCost::load(const std::vector<const HTerm*>& terms, bool by_key) const {
    // the groups of U1ChainExpander::units: one cost key and one row restriction, in order of
    // first appearance (a term without a key on its own)
    std::map<std::tuple<long, const KeepRows*, int>, std::size_t> gid;
    std::vector<std::vector<const HTerm*>> groups;
    for (std::size_t i = 0; i < terms.size(); ++i) {
        const HTerm& t = *terms[i];
        const long k = by_key && t.cost_key >= 0 ? t.cost_key : -1 - static_cast<long>(i);
        const auto [it, fresh] = gid.try_emplace({k, t.keep.get(), t.keep_side}, groups.size());
        if (fresh)
            groups.emplace_back();
        groups[it->second].push_back(&t);
    }
    return group_sum(groups, [this](const std::vector<const HTerm*>& g) { return flops(g); });
}

void U1TermCost::s_rows(const HTerm& t, bool s_left, std::vector<double>& rows, double moved, double each) const {
    s_rows(std::vector<const HTerm*>{&t}, s_left, rows, moved, each);
}

void U1TermCost::s_rows(const std::vector<const HTerm*>& group,
                        bool s_left,
                        std::vector<double>& rows,
                        double moved,
                        double each) const {
    std::vector<const HTerm*> live;
    std::vector<const BlockSparseOp*> Ss;
    for (const HTerm* t : group)
        if (const BlockSparseOp* S = s_left ? t->L : t->R; S && t->coeff != 0.0) {
            live.push_back(t);
            Ss.push_back(S);
        }
    if (live.empty())
        return;
    UnitChains tp;
    ex_->expand_group(live, tp);
    prune_chains(tp);
    order_chains(tp);
    attribute_rows(tp, Ss, rows, [&](int m, int n, int k) {
        double x = gemm_flops(m, n, k);
        if (moved > 0.0 || each > 0.0) // the elements the GEMM reads and writes, its output read again
            x += moved * (static_cast<double>(m) * k + static_cast<double>(k) * n + 2.0 * m * n) + each;
        return x;
    });
}

SU2TermCost::SU2TermCost(const SymmetryRules& rules, const CompH& h, bool family)
    : ex_(std::make_unique<SU2ChainExpander>(rules, h)),
      family_(family) {
    ex_->prepare();
}

SU2TermCost::~SU2TermCost() = default;

namespace {

// The chains the plan runs for one term as a unit of its own (SU2ChainExpander::expand_term, then
// prune_chains and, with ordered, order_chains; ordered_flops counts the flops without the layout).
UnitChains term_chains(const SU2ChainExpander& ex, const HTerm& t, bool ordered) {
    UnitChains tp;
    if (t.coeff == 0.0)
        return tp;
    ex.expand_term(t, tp);
    prune_chains(tp);
    if (ordered)
        order_chains(tp);
    return tp;
}

// The same for several terms as one unit.
UnitChains group_chains(const SU2ChainExpander& ex, const std::vector<const HTerm*>& group, bool ordered) {
    std::vector<const HTerm*> live;
    for (const HTerm* t : group)
        if (t->coeff != 0.0)
            live.push_back(t);
    UnitChains tp;
    if (live.empty())
        return tp;
    ex.expand_group(live, tp);
    prune_chains(tp);
    if (ordered)
        order_chains(tp);
    return tp;
}

} // namespace

double SU2TermCost::flops(const HTerm& t) const {
    return ordered_flops(term_chains(*ex_, t, false));
}

double SU2TermCost::flops(const std::vector<const HTerm*>& group) const {
    return ordered_flops(group_chains(*ex_, group, false));
}

double SU2TermCost::load(const std::vector<const HTerm*>& terms, bool by_key) const {
    // the units of SU2ChainExpander::units: runs of one cost key
    std::vector<std::vector<const HTerm*>> groups;
    for (std::size_t i = 0; i < terms.size(); ++i) {
        const int k = terms[i]->cost_key;
        if (i == 0 || !by_key || k < 0 || k != terms[i - 1]->cost_key)
            groups.emplace_back();
        groups.back().push_back(terms[i]);
    }
    if (!by_key || !family_)
        return group_sum(groups, [this](const std::vector<const HTerm*>& g) { return flops(g); });
    // the plan's families: each expanded once on its union patterns, its chains run for every run
    std::optional<CProfScope> _fs(std::in_place, "loads/families");
    const SU2ChainExpander::Families fu = ex_->families(groups);
    _fs.emplace("loads/expand");
    const long nu = static_cast<long>(fu.lo.size()) - 1;
    std::vector<double> f(static_cast<std::size_t>(nu), 0.0);
    const auto cost = [&](long u) {
        const long m0 = fu.lo[static_cast<std::size_t>(u)], n = fu.lo[static_cast<std::size_t>(u) + 1] - m0;
        const std::vector<const HTerm*>& rep = groups[static_cast<std::size_t>(fu.mem[static_cast<std::size_t>(m0)])];
        if (n == 1) {
            f[static_cast<std::size_t>(u)] = flops(rep);
            return;
        }
        UnitChains tp;
        std::vector<std::pair<int, int>> blk;
        ex_->expand_family(rep, fu.uni[static_cast<std::size_t>(u)], tp, blk);
        f[static_cast<std::size_t>(u)] = static_cast<double>(n) * chain_flops(tp);
    };
    // the units largest first (by their first run's block pairs), one unit per thread
    std::vector<double> work(static_cast<std::size_t>(nu), 0.0);
    for (long u = 0; u < nu; ++u)
        for (const HTerm* t :
             groups[static_cast<std::size_t>(fu.mem[static_cast<std::size_t>(fu.lo[static_cast<std::size_t>(u)])])])
            work[static_cast<std::size_t>(u)] +=
                static_cast<double>(t->L ? t->L->nblocks() : 1) * static_cast<double>(t->R ? t->R->nblocks() : 1);
    std::vector<long> by_work(static_cast<std::size_t>(nu));
    std::iota(by_work.begin(), by_work.end(), 0L);
    std::stable_sort(by_work.begin(), by_work.end(), [&](long x, long y) {
        return work[static_cast<std::size_t>(x)] > work[static_cast<std::size_t>(y)];
    });
#pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < nu; ++i)
        cost(by_work[static_cast<std::size_t>(i)]);
    double sum = 0.0;
    for (const double x : f)
        sum += x;
    return sum;
}

// Each GEMM to the S row it belongs to (attribute_rows). On the R block the rows of S are the output
// R sectors, so the GEMMs of a row are exactly those a restriction of S to the row keeps.
void SU2TermCost::s_rows(const HTerm& t, bool s_left, std::vector<double>& rows) const {
    s_rows(std::vector<const HTerm*>{&t}, s_left, rows);
}

void SU2TermCost::s_rows(const std::vector<const HTerm*>& group, bool s_left, std::vector<double>& rows) const {
    std::vector<const HTerm*> live;
    std::vector<const BlockSparseOp*> Ss;
    for (const HTerm* t : group)
        if (const BlockSparseOp* S = s_left ? t->L : t->R) {
            live.push_back(t);
            Ss.push_back(S);
        }
    if (live.empty())
        return;
    attribute_rows(group_chains(*ex_, live, true), Ss, rows, [](int m, int n, int k) { return gemm_flops(m, n, k); });
}

} // namespace compop
