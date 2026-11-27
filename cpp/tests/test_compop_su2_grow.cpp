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

// The SU(2) growth step vs the oracle: the single-orbital block {0} grown by orbital 1 on the
// system side (and {1} by 0 on the environment side) LOSSLESSLY must carry exactly the reduced
// cre/des/A^k/B^k of the explicit two-orbital block (ref/h4_reduced.json, `block2`). The system
// side compares element by element (the coupling orders coincide); the environment side, whose
// chunks inside a sector come in the reverse order, compares the singular values of every block.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/store/estimate.hpp"
#include "su2_ref.hpp"
#include "test_run.hpp"
#include "test_util.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
} // namespace

namespace {

double worst = 0.0;

std::vector<double> singular_values(const DenseMatrix& m) {
    // The sorted eigenvalues of mᵀm — permutation-invariant in both indices. Compared WITHOUT
    // the square root: a singular value near zero would inherit sqrt(1e-16) ~ 1e-8 of roundoff.
    DenseMatrix g = matmul(transpose(m), m);
    std::vector<double> w(static_cast<std::size_t>(g.rows()));
    eigh(g, w, nullptr);
    std::sort(w.begin(), w.end());
    return w;
}

// Compare a stored operator with an exported reduced one: element-wise, or by singular values.
void cmp(const char* label,
         const BlockSparseOp& op,
         const std::vector<SecRange>& secs,
         const su2ref::Value& want,
         bool exact) {
    const su2ref::ReducedOp w = su2ref::reduced_op(want);
    int matched = 0;
    for (int b = 0; b < op.nblocks(); ++b) {
        const SZ& bq = secs[static_cast<std::size_t>(op.bra[static_cast<std::size_t>(b)])].q;
        const SZ& kq = secs[static_cast<std::size_t>(op.ket[static_cast<std::size_t>(b)])].q;
        const DenseMatrix& m = op.blk[static_cast<std::size_t>(b)];
        double mx = 0.0;
        for (double x : m.data())
            mx = std::fmax(mx, std::fabs(x));
        const auto it = w.blocks.find({{bq.n, bq.two_sz}, {kq.n, kq.two_sz}});
        if (it == w.blocks.end()) {
            if (mx > 1e-12)
                std::printf("  %s: block (%d,%d)<-(%d,%d) = %.3e has no oracle counterpart\n",
                            label,
                            bq.n,
                            bq.two_sz,
                            kq.n,
                            kq.two_sz,
                            mx);
            CHECK(mx <= 1e-12);
            continue;
        }
        ++matched;
        DenseMatrix o(static_cast<int>(it->second.size()), static_cast<int>(it->second[0].size()), 0.0);
        for (int r = 0; r < o.rows(); ++r)
            for (int c = 0; c < o.cols(); ++c)
                o(r, c) = it->second[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)];
        CHECK(o.rows() == m.rows() && o.cols() == m.cols());
        if (o.rows() != m.rows() || o.cols() != m.cols())
            continue;
        if (exact) {
            for (int r = 0; r < m.rows(); ++r)
                for (int c = 0; c < m.cols(); ++c)
                    worst = std::fmax(worst, std::fabs(m(r, c) - o(r, c)));
        }
        else {
            const std::vector<double> a = singular_values(m), c = singular_values(o);
            for (std::size_t i = 0; i < a.size(); ++i)
                worst = std::fmax(worst, std::fabs(a[i] - c[i]));
        }
    }
    if (matched != static_cast<int>(w.blocks.size()))
        std::printf("  %s: %d of %zu oracle blocks present\n", label, matched, w.blocks.size());
    CHECK(matched == static_cast<int>(w.blocks.size()));
}

void grown_two_orbital_block(const Integrals& ints,
                             const su2ref::Value& ops,
                             const su2ref::Value& comp,
                             bool sysSide,
                             bool pq_recursive) {
    const int x = sysSide ? 0 : 1, p = sysSide ? 1 : 0;
    // X carries the complementary operators for p and the externals {2,3}; Y keeps {2,3}.
    const RenormBlock X = init_renorm_block(su2, x, ints, {p, 2, 3});
    const CoupledBasis cb = couple(su2, X.secs, X.dim(), sysSide);
    const BlockC C = blockc_identity_su2(cb, X.secs);
    const RenormBlock Y = grow_su2(X, p, ints, {2, 3}, C, sysSide, /*pq_recursive=*/pq_recursive);
    CHECK(Y.dim() == 16 / 1 - 6 || Y.dim() == 10); // 10 multiplets in 16 states
    const bool exact = sysSide;
    for (int i = 0; i < 2; ++i) {
        const int l = i == Y.e.orbs[0] ? 0 : 1;
        cmp("cre", Y.cre[static_cast<std::size_t>(l)][0], Y.secs, ops["cre" + std::to_string(i)], exact);
        cmp("des", Y.des[static_cast<std::size_t>(l)][0], Y.secs, ops["des" + std::to_string(i)], exact);
    }
    for (int i = 0; i < 2; ++i)
        for (int j = i; j < 2; ++j)
            for (const int k : {0, 2}) {
                const std::string sfx = std::to_string(i) + std::to_string(j) + "_" + std::to_string(k);
                if (!(k == 2 && i == j))
                    cmp("A", Y.A.m.at({i, j, k, 0}), Y.secs, ops["a" + sfx], exact);
                cmp("B", Y.B.m.at({i, j, k, 0}), Y.secs, ops["b" + sfx], exact);
            }
    std::printf("  %s growth {%d} + %d: normal operators, worst deviation %.3e (%s)\n",
                sysSide ? "sys" : "env",
                x,
                p,
                worst,
                exact ? "element-wise" : "singular values");
    // The complementary S' of the grown block for the externals, vs the oracle's F4-formed ones.
    worst = 0.0;
    for (int i : {2, 3})
        cmp("S", Y.S.m.at({i, 0}), Y.secs, comp["s" + std::to_string(i)], exact);
    std::printf("  %s growth {%d} + %d: complementary S, worst deviation %.3e\n", sysSide ? "sys" : "env", x, p, worst);
    // H of the grown block (the cross terms with their literal-transpose partners).
    worst = 0.0;
    cmp("H", Y.H, Y.secs, ops["h"], exact);
    std::printf("  %s growth {%d} + %d: H, worst deviation %.3e\n", sysSide ? "sys" : "env", x, p, worst);
    // P'^k / Q'^k formed from the grown block's A/B, vs the oracle's F4-formed ones.
    worst = 0.0;
    int npq = 0;
    for (int i : {2, 3})
        for (int j : {2, 3}) {
            if (i > j)
                continue;
            for (const int k : {0, 2}) {
                const std::string sfx = std::to_string(i) + std::to_string(j) + "_" + std::to_string(k);
                if (comp.has("p" + sfx)) {
                    cmp("P", Y.P.m.at({i, j, k, 0}), Y.secs, comp["p" + sfx], exact);
                    ++npq;
                }
                if (comp.has("q" + sfx)) {
                    cmp("Q", Y.Q.m.at({i, j, k, 0}), Y.secs, comp["q" + sfx], exact);
                    ++npq;
                }
            }
        }
    std::printf("  %s growth {%d} + %d: %d %s P/Q, worst deviation %.3e\n",
                sysSide ? "sys" : "env",
                x,
                p,
                npq,
                pq_recursive ? "recursive" : "formed",
                worst);
}

// A sector-pure truncation of the lossless coupled basis: per kept sector S an orthonormal
// (dim_S × keep_S) matrix (a Householder-rotated identity with some columns dropped) — the
// isometry the decimation would produce. The slices' blocks are the entry rows of that matrix.
BlockC truncate_identity(const BlockC& I, unsigned seed) {
    BlockC C = I;
    C.keptSecs.clear();
    std::vector<DenseMatrix> U;
    std::vector<int> old_start;
    int start = 0;
    unsigned x = seed;
    auto rnd = [&] {
        x = x * 1664525u + 1013904223u;
        return static_cast<double>((x >> 8) & 0xffff) / 65536.0 - 0.5;
    };
    for (const SecRange& sec : I.keptSecs) {
        const int keep = std::max(1, sec.len - (sec.len > 2 ? 1 : 0));
        DenseMatrix Q(sec.len, keep, 0.0); // Gram-Schmidt of random columns
        for (int c = 0; c < keep; ++c) {
            std::vector<double> v(static_cast<std::size_t>(sec.len));
            for (double& e : v)
                e = rnd();
            for (int d = 0; d < c; ++d) {
                double dot = 0.0;
                for (int r = 0; r < sec.len; ++r)
                    dot += Q(r, d) * v[static_cast<std::size_t>(r)];
                for (int r = 0; r < sec.len; ++r)
                    v[static_cast<std::size_t>(r)] -= dot * Q(r, d);
            }
            double n = 0.0;
            for (double e : v)
                n += e * e;
            n = std::sqrt(n);
            for (int r = 0; r < sec.len; ++r)
                Q(r, c) = v[static_cast<std::size_t>(r)] / n;
        }
        U.push_back(Q);
        old_start.push_back(sec.start);
        C.keptSecs.push_back(SecRange{sec.q, start, keep});
        start += keep;
    }
    C.keptDim = start;
    for (BlockSparseOp& sl : C.slice)
        for (int b = 0; b < sl.nblocks(); ++b) {
            const int ks = sl.ket[static_cast<std::size_t>(b)];
            // the identity block selects the entry's rows of the sector: rows [off, off+len)
            const DenseMatrix& e = sl.blk[static_cast<std::size_t>(b)];
            int off = -1;
            for (int c = 0; c < e.cols() && off < 0; ++c)
                if (e(0, c) == 1.0)
                    off = c;
            DenseMatrix m(e.rows(), U[static_cast<std::size_t>(ks)].cols(), 0.0);
            for (int r = 0; r < e.rows(); ++r)
                for (int c = 0; c < m.cols(); ++c)
                    m(r, c) = U[static_cast<std::size_t>(ks)](off + r, c);
            sl.blk[static_cast<std::size_t>(b)] = std::move(m);
        }
    // stash U for the check: Uᵀ O U per sector pair
    static std::vector<DenseMatrix> g_u;
    g_u = U;
    return C;
}

// Uᵀ · O · U per kept-sector pair, from the lossless operator and the truncation's per-sector U.
void check_truncated(const char* label,
                     const BlockSparseOp& full,
                     const BlockC& I,
                     const BlockSparseOp& trunc,
                     const BlockC& C,
                     const std::vector<DenseMatrix>& U) {
    (void)C;
    for (int b = 0; b < full.nblocks(); ++b) {
        const int sb = full.bra[static_cast<std::size_t>(b)], sk = full.ket[static_cast<std::size_t>(b)];
        const DenseMatrix want = matmul(transpose(U[static_cast<std::size_t>(sb)]),
                                        matmul(full.blk[static_cast<std::size_t>(b)], U[static_cast<std::size_t>(sk)]));
        bool found = false;
        for (int t = 0; t < trunc.nblocks(); ++t)
            if (trunc.bra[static_cast<std::size_t>(t)] == sb && trunc.ket[static_cast<std::size_t>(t)] == sk) {
                found = true;
                const DenseMatrix& got = trunc.blk[static_cast<std::size_t>(t)];
                CHECK(got.rows() == want.rows() && got.cols() == want.cols());
                for (int r = 0; r < want.rows(); ++r)
                    for (int c = 0; c < want.cols(); ++c)
                        worst = std::fmax(worst, std::fabs(got(r, c) - want(r, c)));
            }
        if (!found) {
            double mx = 0.0;
            for (double v : want.data())
                mx = std::fmax(mx, std::fabs(v));
            worst = std::fmax(worst, mx);
        }
    }
    (void)I;
    (void)label;
}

// {0,1} → {0,1,2}: the second growth step against the oracle's twice-grown block, lossless; then
// the same step through a sector-pure truncation, against Uᵀ O U of the lossless result (the
// projection with an arbitrary isometry is the decimation's contract).
void three_orbitals(const Integrals& ints, const su2ref::Value& ops3) {
    const RenormBlock X0 = init_renorm_block(su2, 0, ints, {1, 2, 3});
    const CoupledBasis cb0 = couple(su2, X0.secs, X0.dim(), true);
    const RenormBlock X = grow_su2(X0, 1, ints, {2, 3}, blockc_identity_su2(cb0, X0.secs), true, true);
    const CoupledBasis cb = couple(su2, X.secs, X.dim(), true);
    const BlockC I = blockc_identity_su2(cb, X.secs);
    const RenormBlock Y = grow_su2(X, 2, ints, {3}, I, true, true); // recursive P/Q through both steps
    worst = 0.0;
    cmp("H", Y.H, Y.secs, ops3["h"], false);
    std::printf("  {0,1} + 2 lossless: H %.3e\n", worst);
    double wH = worst;
    worst = 0.0;
    for (int i = 0; i < 3; ++i) {
        cmp("cre", Y.cre[static_cast<std::size_t>(i)][0], Y.secs, ops3["cre" + std::to_string(i)], false);
        for (int j = 0; j < 3; ++j)
            for (const int k : {0, 2}) {
                const std::string sfx = std::to_string(i) + std::to_string(j) + "_" + std::to_string(k);
                if (i <= j) {
                    if (!(k == 2 && i == j))
                        cmp("A", Y.A.m.at({i, j, k, 0}), Y.secs, ops3["a" + sfx], false);
                    cmp("B", Y.B.m.at({i, j, k, 0}), Y.secs, ops3["b" + sfx], false);
                }
            }
    }
    std::printf("  {0,1} + 2 lossless: cre/A/B %.3e\n", worst);
    wH = std::fmax(wH, worst);
    worst = 0.0;
    cmp("S", Y.S.m.at({3, 0}), Y.secs, ops3["s3"], false);
    std::printf("  {0,1} + 2 lossless: S %.3e\n", worst);
    wH = std::fmax(wH, worst);
    worst = 0.0;
    cmp("P", Y.P.m.at({3, 3, 0, 0}), Y.secs, ops3["p33_0"], false);
    cmp("Q", Y.Q.m.at({3, 3, 0, 0}), Y.secs, ops3["q33_0"], false);
    cmp("Q", Y.Q.m.at({3, 3, 2, 0}), Y.secs, ops3["q33_2"], false);
    std::printf("  {0,1} + 2 lossless: P/Q %.3e\n", worst);
    worst = std::fmax(wH, worst);
    std::printf("  {0,1} + 2 lossless: worst deviation %.3e (eigenvalues per block)\n", worst);
    CHECK(worst < 1e-11);

    // The store estimate enumerates exactly the stored A/B keys: B^1_ii and A^k_{i,i+1} included.
    const BlockDoubles est = estimate_block_doubles(test_run(SymMode::SU2), block_shape(su2, Y, 'L'), {3}, 0, 1);
    std::size_t a = 0, b = 0;
    for (const auto& kv : Y.A.m)
        a += allowed_doubles(su2, Y.secs, op_sym(su2, OpKind::A, kv.first[2], kv.first[3]));
    for (const auto& kv : Y.B.m)
        b += allowed_doubles(su2, Y.secs, op_sym(su2, OpKind::B, kv.first[2], kv.first[3]));
    std::printf("  {0,1} + 2: A/B estimate %zu/%zu, stored keys %zu/%zu\n", est.A, est.B, a, b);
    CHECK(est.A == a && est.B == b);

    // truncated: the same growth through a sector-pure isometry
    std::vector<DenseMatrix> U;
    const BlockC C = [&] {
        BlockC c = truncate_identity(I, 12345u);
        // recover U from the slices: entry (bsec, dot) rows of U[ks] — rebuild U by stacking
        for (const SecRange& ks : c.keptSecs)
            U.emplace_back(0, 0, 0.0);
        for (int a = 0; a < su2.n_dot_states; ++a)
            for (int b = 0; b < c.slice[static_cast<std::size_t>(a)].nblocks(); ++b) {
                const int ks = c.slice[static_cast<std::size_t>(a)].ket[static_cast<std::size_t>(b)];
                const DenseMatrix& m = c.slice[static_cast<std::size_t>(a)].blk[static_cast<std::size_t>(b)];
                const int off = [&] { // the entry's offset inside its kept sector, from the identity
                    const DenseMatrix& e = I.slice[static_cast<std::size_t>(a)].blk[static_cast<std::size_t>(b)];
                    for (int cc = 0; cc < e.cols(); ++cc)
                        if (e(0, cc) == 1.0)
                            return cc;
                    return -1;
                }();
                DenseMatrix& u = U[static_cast<std::size_t>(ks)];
                if (u.rows() == 0)
                    u = DenseMatrix(I.keptSecs[static_cast<std::size_t>(ks)].len, m.cols(), 0.0);
                for (int r = 0; r < m.rows(); ++r)
                    for (int cc = 0; cc < m.cols(); ++cc)
                        u(off + r, cc) = m(r, cc);
            }
        return c;
    }();
    const RenormBlock Yt = grow_su2(X, 2, ints, {3}, C, true);
    worst = 0.0;
    check_truncated("H", Y.H, I, Yt.H, C, U);
    for (int i = 0; i < 3; ++i)
        check_truncated("cre", Y.cre[static_cast<std::size_t>(i)][0], I, Yt.cre[static_cast<std::size_t>(i)][0], C, U);
    for (const auto& [k, op] : Y.A.m)
        check_truncated("A", op, I, Yt.A.m.at(k), C, U);
    for (const auto& [k, op] : Y.B.m)
        check_truncated("B", op, I, Yt.B.m.at(k), C, U);
    check_truncated("S", Y.S.m.at({3, 0}), I, Yt.S.m.at({3, 0}), C, U);
    std::printf("  {0,1} + 2 truncated (%d of %d multiplets): worst deviation from Uᵀ O U %.3e\n",
                C.keptDim,
                I.keptDim,
                worst);
    CHECK(worst < 1e-12);
    CHECK(C.keptDim < I.keptDim);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s h4.fcidump\n", argv[0]);
        return 1;
    }
    su2ref::Value t;
    t = su2ref::load("h4_reduced.json");
    const FCIDUMP fd = read_fcidump(argv[1]);
    const Integrals ints{&fd};
    for (const bool rec : {false, true}) {
        grown_two_orbital_block(ints, t["block2"]["ops"], t["block2_comp"]["ops"], /*sysSide=*/true, rec);
        CHECK(worst < 1e-12);
        worst = 0.0;
        grown_two_orbital_block(ints, t["block2"]["ops"], t["block2_comp"]["ops"], /*sysSide=*/false, rec);
        CHECK(worst < 1e-12);
        worst = 0.0;
    }
    if (t.has("block3"))
        three_orbitals(ints, t["block3"]["ops"]);
    return dmrg_test::summary();
}
