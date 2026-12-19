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
//
// Usage: test_compop_term_cost <n2.fcidump> [h4.fcidump li_cas53.fcidump]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/heff/comp.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/expander.hpp"
#include "compop/matvec/term_cost.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_run.hpp"
#include "test_util.hpp"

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

// The plan's GEMM flops per cost key of a term list, every term expanded as a group of its own (the
// unit of the term cost).
std::map<int, double> expanded(const CompH& h, const TermList& terms) {
    U1ChainExpander ex(u1, h.target, h.sysSecs, h.envSecs, h.ML, h.MR);
    ex.units(terms, test_run().dist, /*by_key=*/false);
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

double chain_total(UnitChains& tp) {
    if (!tp.ordered) {
        prune_chains(tp);
        order_chains(tp);
    }
    double x = 0.0;
    for (const auto& g : tp.g1)
        x += 2.0 * g.rows * g.cols * g.k;
    for (const auto& g : tp.g2)
        x += 2.0 * g.rows * g.cols * g.k;
    return x * tp.members(); // a family unit's entries are the template of every member
}

// The plan's GEMM flops of a term list expanded as the matvec expands it, in groups of one cost key.
template <class Expander>
double grouped_total(Expander& ex, const TermList& terms) {
    ex.units(terms, test_run().dist, /*by_key=*/true);
    ex.prepare();
    double f = 0.0;
    for (long g = 0; g < ex.size(); ++g) {
        UnitChains tp;
        ex.expand(g, tp);
        f += chain_total(tp);
    }
    return f;
}

std::vector<const HTerm*> pointers(const TermList& terms) {
    std::vector<const HTerm*> v;
    for (const HTerm& t : terms)
        v.push_back(&t);
    return v;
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

// SU2TermCost against the SU(2) expander on the bond L | c1 | c2 | R in every target sector, both
// layouts of the two-index terms. Counts the terms and the S' coupling terms checked and the misses.
void check_su2_bond(const RenormBlock& L,
                    int c1,
                    const RenormBlock& R,
                    int c2,
                    const Integrals& ints,
                    long& terms,
                    long& bad,
                    long& parts,
                    long& bad_parts) {
    const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
    const int nmax = 2 * static_cast<int>(L.e.orbs.size() + R.e.orbs.size() + 2);
    for (int n = 1; n < nmax; ++n)
        for (int two_s = n % 2; two_s <= n; two_s += 2)
            for (const bool nc : {true, false}) {
                const CompH h = build_comp_su2(test_run(SymMode::SU2).dist, L, c1, R, c2, ints, SZ{n, two_s}, nc);
                if (canonical_psi_su2(h).empty())
                    continue;
                const SU2TermCost tc(su2, h);
                const std::vector<double> ref = expanded_su2(h, h.terms);
                {
                    // the load of the whole list in the plan's units, and term by term
                    SU2ChainExpander ex(su2, h);
                    const double grouped = grouped_total(ex, h.terms);
                    double single = 0.0;
                    for (const double x : ref)
                        single += x;
                    ++terms;
                    if (!close(tc.load(pointers(h.terms), true), grouped)
                        || !close(tc.load(pointers(h.terms), false), single)) {
                        ++bad;
                        std::printf("  SU(2) N=%d 2S=%d %s load: grouped %.6g plan %.6g · per term %.6g plan %.6g\n",
                                    n,
                                    two_s,
                                    nc ? "NC" : "CN",
                                    tc.load(pointers(h.terms), true),
                                    grouped,
                                    tc.load(pointers(h.terms), false),
                                    single);
                    }
                    // in the plan's families (zero blocks included)
                    SU2ChainExpander fx(su2, h);
                    fx.units(h.terms, test_run().dist, true, true);
                    fx.prepare();
                    double fam = 0.0;
                    for (long u = 0; u < fx.size(); ++u) {
                        UnitChains tp;
                        fx.expand(u, tp);
                        fam += chain_total(tp);
                    }
                    const double model = SU2TermCost(su2, h, true).load(pointers(h.terms), true);
                    ++terms;
                    if (!close(model, fam)) {
                        ++bad;
                        std::printf("  SU(2) N=%d 2S=%d %s load in families: %.6g plan %.6g\n",
                                    n,
                                    two_s,
                                    nc ? "NC" : "CN",
                                    model,
                                    fam);
                    }
                }
                for (std::size_t i = 0; i < h.terms.size(); ++i) {
                    ++terms;
                    if (!close(tc.flops(h.terms[i]), ref[i])) {
                        ++bad;
                        std::printf("  SU(2) N=%d 2S=%d %s term %zu: model %.6g expander %.6g\n",
                                    n,
                                    two_s,
                                    nc ? "NC" : "CN",
                                    i,
                                    tc.flops(h.terms[i]),
                                    ref[i]);
                    }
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
                    // the same S' as a shell (its diagonal stored, as the S split's region layout
                    // hands it to the costs) costs the same, row by row
                    const BlockSparseOp shell = bs_stub_of(*S, StubWhy::Formed);
                    HTerm ts = t;
                    (left ? ts.L : ts.R) = &shell;
                    std::vector<double> shell_rows(rows.size(), 0.0);
                    tc.s_rows(ts, left, shell_rows);
                    bool same_rows = close(tc.flops(ts), tc.flops(t));
                    for (std::size_t x = 0; x < rows.size(); ++x)
                        same_rows = same_rows && close(shell_rows[x], rows[x]);
                    if (!same_rows) {
                        ++bad_parts;
                        std::printf("  SU(2) N=%d 2S=%d %s S' %s: the shell costs differ\n",
                                    n,
                                    two_s,
                                    nc ? "NC" : "CN",
                                    left ? "left" : "right");
                    }
                    HTerm te = t;
                    (left ? te.L : te.R) = &even;
                    const double whole = expanded_su2(h, TermList{t})[0];
                    const double part = expanded_su2(h, TermList{te})[0];
                    ++parts;
                    if (!close(sum, whole) || !close(tc.flops(te), part) || (!left && !close(even_rows, part))) {
                        ++bad_parts;
                        std::printf("  SU(2) N=%d 2S=%d %s S' %s: rows %.6g whole %.6g | model %.6g even rows %.6g "
                                    "part %.6g\n",
                                    n,
                                    two_s,
                                    nc ? "NC" : "CN",
                                    left ? "left" : "right",
                                    sum,
                                    whole,
                                    tc.flops(te),
                                    even_rows,
                                    part);
                    }
                }
            }
}

bool distinct_qn(const std::vector<SecRange>& secs) {
    std::set<std::pair<int, int>> q;
    for (const SecRange& r : secs)
        if (!q.insert({r.q.n, r.q.two_sz}).second)
            return false;
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    long keys = 0, bad = 0, parts = 0, bad_parts = 0, rows_checked = 0;
    for (const bool sorted : {false, true})
        for (const int b : {2, K / 2, K - 4}) {
            RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
            for (int p = 1; p <= b - 1; ++p)
                L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), 24, sorted);
            RenormBlock R = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
            for (int q = K - 2; q >= b + 2; --q)
                R = cap_block(grow_renorm_left(test_run(), R, q, ints, complement(K, q, K - 1), none), 24, sorted);
            for (const bool sys_normal : {true, false}) {
                const CompH h = build_comp(test_run(), L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, false);
                const U1TermCost tc(h.target, h.sysSecs, h.envSecs);
                // every term, per cost key
                std::map<int, double> model;
                for (const HTerm& t : h.terms)
                    model[t.cost_key] += tc.flops(t);
                const std::map<int, double> ref = expanded(h, h.terms);
                {
                    // the load of the whole list in the plan's groups, and term by term
                    U1ChainExpander ex(u1, h.target, h.sysSecs, h.envSecs, h.ML, h.MR);
                    const double grouped = grouped_total(ex, h.terms);
                    double single = 0.0;
                    for (const auto& kv : ref)
                        single += kv.second;
                    ++keys;
                    if (!close(tc.load(pointers(h.terms), true), grouped)
                        || !close(tc.load(pointers(h.terms), false), single)) {
                        ++bad;
                        std::printf("  bond %d %s load: grouped %.6g plan %.6g · per term %.6g plan %.6g\n",
                                    b,
                                    sys_normal ? "NC" : "CN",
                                    tc.load(pointers(h.terms), true),
                                    grouped,
                                    tc.load(pointers(h.terms), false),
                                    single);
                    }
                }
                for (const auto& kv : ref) {
                    ++keys;
                    if (!close(model[kv.first], kv.second)) {
                        ++bad;
                        std::printf("  bond %d %s key %d: model %.6g expander %.6g\n",
                                    b,
                                    sys_normal ? "NC" : "CN",
                                    kv.first,
                                    model[kv.first],
                                    kv.second);
                    }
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
                    // the same S as a shell (as the S split's region layout hands it to the costs)
                    const BlockSparseOp shell = bs_stub_of(*S, StubWhy::Formed);
                    HTerm ts = t;
                    (left ? ts.L : ts.R) = &shell;
                    std::vector<double> shell_rows(rows.size(), 0.0);
                    tc.s_rows(ts, left, shell_rows);
                    bool same_rows = close(tc.flops(ts), tc.flops(t));
                    for (std::size_t x = 0; x < rows.size(); ++x)
                        same_rows = same_rows && close(shell_rows[x], rows[x]);
                    if (!same_rows) {
                        ++bad_parts;
                        std::printf("  bond %d %s key %d: the shell costs differ\n",
                                    b,
                                    sys_normal ? "NC" : "CN",
                                    t.cost_key);
                    }
                    HTerm te = t;
                    (left ? te.L : te.R) = &even;
                    const double whole = expanded(h, TermList{t})[t.cost_key];
                    const double part = expanded(h, TermList{te})[t.cost_key];
                    ++parts;
                    const bool by_rows = distinct_qn(left ? h.sysSecs : h.envSecs);
                    rows_checked += by_rows;
                    if (!close(sum, whole) || !close(tc.flops(t), whole) || !close(tc.flops(te), part)
                        || (by_rows && !close(even_rows, part))) {
                        ++bad_parts;
                        std::printf("  bond %d %s key %d part: rows %.6g whole %.6g | even rows %.6g part %.6g\n",
                                    b,
                                    sys_normal ? "NC" : "CN",
                                    t.cost_key,
                                    sum,
                                    whole,
                                    even_rows,
                                    part);
                    }
                }
            }
        }
    std::printf("  %ld cost keys, %ld off the expander; %ld part terms (%ld with rows checked), %ld off\n",
                keys,
                bad,
                parts,
                rows_checked,
                bad_parts);
    CHECK(keys > 0 && bad == 0);
    CHECK(parts > 0 && bad_parts == 0 && rows_checked > 0);
    if (argc > 3) {
        const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
        long terms = 0, sbad = 0, sparts = 0, sbad_parts = 0;
        {
            const FCIDUMP h4 = read_fcidump(argv[2]);
            const Integrals hi{&h4};
            const RenormBlock L = init_renorm_block(su2, 0, hi, {1, 2, 3});
            const RenormBlock R = init_renorm_block(su2, 3, hi, {0, 1, 2});
            check_su2_bond(L, 1, R, 2, hi, terms, sbad, sparts, sbad_parts);
        }
        {
            const FCIDUMP li = read_fcidump(argv[3]);
            const Integrals li_ints{&li};
            const RenormBlock X0 = init_renorm_block(su2, 0, li_ints, {1, 2, 3, 4});
            const CoupledBasis cb0 = couple(su2, X0.secs, X0.dim(), true);
            const RenormBlock L =
                grow_su2(X0, 1, li_ints, {2, 3, 4}, blockc_identity_su2(cb0, X0.secs), true, false, false);
            const RenormBlock R = init_renorm_block(su2, 4, li_ints, {0, 1, 2, 3});
            check_su2_bond(L, 2, R, 3, li_ints, terms, sbad, sparts, sbad_parts);
        }
        std::printf("  SU(2): %ld terms, %ld off the expander; %ld S' coupling terms, %ld off\n",
                    terms,
                    sbad,
                    sparts,
                    sbad_parts);
        CHECK(terms > 0 && sbad == 0);
        CHECK(sparts > 0 && sbad_parts == 0);
    }
    return dmrg_test::summary();
}
