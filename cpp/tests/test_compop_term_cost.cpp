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

// Gate: the structural term cost of the S split (U1TermCost) counts the GEMM flops the plan runs
// (the U(1) expander's chains after prune_chains and order_chains), per cost key, for every term of
// real bonds of N2/STO-3G (both 2-index decompositions); for the comp-S coupling terms its per-row
// split sums to the same flops, and where the S side's sectors have distinct quantum numbers (the
// decimated bases) a term restricted to some rows of its S costs exactly those rows. SU2TermCost
// the same against the SU(2) expander, term by term, on H4 and Li CAS(5,3) bonds in every target
// sector; a term restricted to the even rows of its S' costs what the expander runs for it, exactly
// those rows when the S' is on the R block. Host only.

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/heff/comp.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/expander.hpp"
#include "compop/matvec/term_cost.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_run.hpp"
#include "test_support.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
} // namespace

namespace {

std::vector<int> complement(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi)
            v.push_back(o);
    return v;
}

// At most Mmax states of the block (every stride-th); sorted: always, ordered by quantum number, so
// every quantum number is one sector as in a decimated basis.
RenormBlock cap_block(RenormBlock blk, int Mmax, bool sorted) {
    if (blk.dim() <= Mmax && !sorted)
        return blk;
    const int stride = (blk.dim() + Mmax - 1) / Mmax;
    std::vector<int> keep;
    for (int i = 0; i < blk.dim(); i += stride)
        keep.push_back(i);
    if (sorted)
        std::stable_sort(keep.begin(), keep.end(), [&](int a, int b) {
            const SZ& x = blk.qn[static_cast<std::size_t>(a)];
            const SZ& y = blk.qn[static_cast<std::size_t>(b)];
            return x.n != y.n ? x.n < y.n : x.two_sz < y.two_sz;
        });
    DenseMatrix C(blk.dim(), static_cast<int>(keep.size()), 0.0);
    for (int c = 0; c < static_cast<int>(keep.size()); ++c)
        C(keep[c], c) = 1.0;
    return truncate_block(u1, blk, C);
}

// The plan's GEMM flops per cost key of a term list.
std::map<int, double> expanded(const CompH& h, const TermList& terms) {
    U1ChainExpander ex(u1, h.target, h.sysSecs, h.envSecs, h.ML, h.MR);
    ex.units(terms, test_run().dist);
    ex.prepare();
    std::map<int, double> f;
    for (long u = 0; u < ex.size(); ++u) {
        UnitChains tp;
        ex.expand(u, tp);
        prune_chains(tp);
        order_chains(tp);
        double x = 0.0;
        for (const auto& g : tp.g1)
            x += 2.0 * g.rows * g.cols * g.k;
        for (const auto& g : tp.g2)
            x += 2.0 * g.rows * g.cols * g.k;
        f[ex.cost_key(u)] += x;
    }
    return f;
}

bool close(double a, double b) {
    return std::fabs(a - b) <= 1e-12 * std::max(1.0, std::fabs(b));
}

// The plan's GEMM flops of every term of an SU(2) term list, in list order.
std::vector<double> expanded_su2(const CompH& h, const TermList& terms) {
    SU2ChainExpander ex(symmetry_rules(SymMode::SU2), h);
    ex.units(terms);
    ex.prepare();
    std::vector<double> f(terms.size(), 0.0);
    for (long u = 0; u < ex.size(); ++u) {
        UnitChains tp;
        ex.expand(u, tp);
        prune_chains(tp);
        order_chains(tp);
        for (const auto& g : tp.g1)
            f[static_cast<std::size_t>(u)] += 2.0 * g.rows * g.cols * g.k;
        for (const auto& g : tp.g2)
            f[static_cast<std::size_t>(u)] += 2.0 * g.rows * g.cols * g.k;
    }
    return f;
}

// The terms and the S' coupling terms of a bond that were checked.
struct Su2Counts {
    long terms = 0;
    long parts = 0;
};

// SU2TermCost against the SU(2) expander on the bond L | c1 | c2 | R in every target sector, both
// layouts of the two-index terms.
Su2Counts check_su2_bond(const RenormBlock& L, int c1, const RenormBlock& R, int c2, const Integrals& ints) {
    const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
    Su2Counts counts;
    const int nmax = 2 * static_cast<int>(L.e.orbs.size() + R.e.orbs.size() + 2);
    for (int n = 1; n < nmax; ++n)
        for (int two_s = n % 2; two_s <= n; two_s += 2)
            for (const bool nc : {true, false}) {
                const CompH h = build_comp_su2(test_run(SymMode::SU2).dist, L, c1, R, c2, ints, SZ{n, two_s}, nc);
                if (canonical_psi_su2(h).empty())
                    continue;
                INFO("N=" << n << " 2S=" << two_s << (nc ? " NC" : " CN"));
                const SU2TermCost tc(su2, h);
                const std::vector<double> ref = expanded_su2(h, h.terms);
                for (std::size_t i = 0; i < h.terms.size(); ++i) {
                    ++counts.terms;
                    const double model = tc.flops(h.terms[i]);
                    INFO("term " << i << ": model " << model << " expander " << ref[i]);
                    CHECK(close(model, ref[i]));
                }
                std::set<const BlockSparseOp*> s_left, s_right;
                for (const auto& kv : h.sys.S)
                    for (const Fac& f : kv.second.facs)
                        s_left.insert(f.ptr());
                for (const auto& kv : h.env.S)
                    for (const Fac& f : kv.second.facs)
                        s_right.insert(f.ptr());
                for (const HTerm& t : h.terms) {
                    const bool left = s_left.count(t.L) != 0;
                    if (!left && !s_right.count(t.R))
                        continue;
                    const BlockSparseOp* S = left ? t.L : t.R;
                    std::vector<double> rows((left ? h.sysSecs : h.envSecs).size(), 0.0);
                    tc.s_rows(t, left, rows);
                    double sum = 0.0, even_rows = 0.0;
                    for (std::size_t x = 0; x < rows.size(); ++x) {
                        sum += rows[x];
                        if (x % 2 == 0)
                            even_rows += rows[x];
                    }
                    BlockSparseOp even;
                    for (int x = 0; x < S->nblocks(); ++x)
                        if (S->bra[x] % 2 == 0) {
                            even.bra.push_back(S->bra[x]);
                            even.ket.push_back(S->ket[x]);
                            even.blk.push_back(S->blk[x]);
                        }
                    HTerm te = t;
                    (left ? te.L : te.R) = &even;
                    const double whole = expanded_su2(h, TermList{t})[0];
                    const double part = expanded_su2(h, TermList{te})[0];
                    ++counts.parts;
                    const double model_part = tc.flops(te);
                    INFO("S' " << (left ? "left" : "right") << ": rows " << sum << " whole " << whole << " | model "
                               << model_part << " even rows " << even_rows << " part " << part);
                    CHECK(close(sum, whole));
                    CHECK(close(model_part, part));
                    if (!left)
                        CHECK(close(even_rows, part));
                }
            }
    return counts;
}

bool distinct_qn(const std::vector<SecRange>& secs) {
    std::set<std::pair<int, int>> q;
    for (const SecRange& r : secs)
        if (!q.insert({r.q.n, r.q.two_sz}).second)
            return false;
    return true;
}

} // namespace

TEST_CASE("the U(1) term cost counts the flops the expander runs") {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("n2_sto3g.fcidump"));
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    long keys = 0, parts = 0, rows_checked = 0;
    for (const bool sorted : {false, true})
        for (const int b : {2, K / 2, K - 4}) {
            RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
            for (int p = 1; p <= b - 1; ++p)
                L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), 24, sorted);
            RenormBlock R = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
            for (int q = K - 2; q >= b + 2; --q)
                R = cap_block(grow_renorm_left(test_run(), R, q, ints, complement(K, q, K - 1), none), 24, sorted);
            for (const bool sys_normal : {true, false}) {
                INFO("bond " << b << (sys_normal ? " NC" : " CN") << (sorted ? " sorted" : ""));
                const CompH h = build_comp(test_run(), L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, false);
                const U1TermCost tc(h.target, h.sysSecs, h.envSecs);
                // every term, per cost key
                std::map<int, double> model;
                for (const HTerm& t : h.terms)
                    model[t.cost_key] += tc.flops(t);
                const std::map<int, double> ref = expanded(h, h.terms);
                for (const auto& kv : ref) {
                    ++keys;
                    INFO("key " << kv.first << ": model " << model[kv.first] << " expander " << kv.second);
                    CHECK(close(model[kv.first], kv.second));
                }
                // the comp-S couplings: whole, and restricted to their even rows
                std::set<const BlockSparseOp*> s_left;
                for (const auto& kv : h.sys.S)
                    for (const Fac& f : kv.second.facs)
                        s_left.insert(f.ptr());
                for (const HTerm& t0 : h.terms) {
                    if ((t0.cost_key & 7) != 1)
                        continue;
                    const bool left = s_left.count(t0.L) != 0;
                    const BlockSparseOp* S = left ? t0.L : t0.R;
                    if (!S)
                        continue;
                    HTerm t = t0;
                    std::vector<double> rows((left ? h.sysSecs : h.envSecs).size(), 0.0);
                    tc.s_rows(t, left, rows);
                    double sum = 0.0;
                    for (double x : rows)
                        sum += x;
                    BlockSparseOp even;
                    double even_rows = 0.0;
                    for (int x = 0; x < S->nblocks(); ++x)
                        if (S->bra[x] % 2 == 0) {
                            even.bra.push_back(S->bra[x]);
                            even.ket.push_back(S->ket[x]);
                            even.blk.push_back(S->blk[x]);
                        }
                    for (std::size_t x = 0; x < rows.size(); x += 2)
                        even_rows += rows[x];
                    HTerm te = t;
                    (left ? te.L : te.R) = &even;
                    const double whole = expanded(h, TermList{t})[t.cost_key];
                    const double part = expanded(h, TermList{te})[t.cost_key];
                    ++parts;
                    const bool by_rows = distinct_qn(left ? h.sysSecs : h.envSecs);
                    rows_checked += by_rows;
                    INFO("key " << t.cost_key << " part: rows " << sum << " whole " << whole << " | even rows "
                                << even_rows << " part " << part);
                    CHECK(close(sum, whole));
                    CHECK(close(tc.flops(t), whole));
                    CHECK(close(tc.flops(te), part));
                    if (by_rows)
                        CHECK(close(even_rows, part));
                }
            }
        }
    CAPTURE(keys, parts, rows_checked);
    CHECK(keys > 0);
    CHECK(parts > 0);
    CHECK(rows_checked > 0);
}

TEST_CASE("the SU(2) term cost counts the flops the expander runs") {
    const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
    Su2Counts h4_counts, li_counts;
    {
        const FCIDUMP h4 = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
        const Integrals hi{&h4};
        const RenormBlock L = init_renorm_block(su2, 0, hi, {1, 2, 3});
        const RenormBlock R = init_renorm_block(su2, 3, hi, {0, 1, 2});
        INFO("H4");
        h4_counts = check_su2_bond(L, 1, R, 2, hi);
    }
    {
        const FCIDUMP li = read_fcidump(exa_dmrg_test::data_file("li_def2svp_cas53.fcidump"));
        const Integrals li_ints{&li};
        const RenormBlock X0 = init_renorm_block(su2, 0, li_ints, {1, 2, 3, 4});
        const CoupledBasis cb0 = couple(su2, X0.secs, X0.dim(), true);
        const RenormBlock L =
            grow_su2(X0, 1, li_ints, {2, 3, 4}, blockc_identity_su2(cb0, X0.secs), true, false, false);
        const RenormBlock R = init_renorm_block(su2, 4, li_ints, {0, 1, 2, 3});
        INFO("Li CAS(5,3)");
        li_counts = check_su2_bond(L, 2, R, 3, li_ints);
    }
    const long terms = h4_counts.terms + li_counts.terms, parts = h4_counts.parts + li_counts.parts;
    CAPTURE(terms, parts);
    CHECK(terms > 0);
    CHECK(parts > 0);
}
