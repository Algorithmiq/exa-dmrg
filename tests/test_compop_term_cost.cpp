// Gate: the structural term cost of the S split (U1TermCost) counts the GEMM flops the plan runs
// (the U(1) expander's chains after prune_chains and order_chains), per cost key, for every term of
// real bonds of N2/STO-3G (both 2-index decompositions); for the comp-S coupling terms its per-row
// split sums to the same flops, and where the S side's sectors have distinct quantum numbers (the
// decimated bases) a term restricted to some rows of its S costs exactly those rows. Host only.
//
// Usage: test_compop_term_cost <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/heff/comp.hpp"
#include "compop/matvec/expander.hpp"
#include "compop/matvec/term_cost.hpp"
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
    return dmrg_test::summary();
}
