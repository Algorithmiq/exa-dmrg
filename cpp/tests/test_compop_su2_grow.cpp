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
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "compop/core/fcidump.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/store/estimate.hpp"
#include "su2_ref.hpp"
#include "test_run.hpp"
#include "test_support.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {

const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);

// The H4 integrals and the oracle's tables.
struct H4 {
    su2ref::Value table = su2ref::load("h4_reduced.json");
    FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    Integrals ints{&fd};
};

const H4& h4() {
    static const H4 h;
    return h;
}

std::vector<double> singular_values(const DenseMatrix& m) {
    // The sorted eigenvalues of m^T m, invariant under permutations of both indices. Compared
    // WITHOUT the square root: a singular value near zero would inherit sqrt(1e-16) ~ 1e-8 of
    // roundoff.
    DenseMatrix g = matmul(transpose(m), m);
    std::vector<double> w(static_cast<std::size_t>(g.rows()));
    eigh(g, w, nullptr);
    std::sort(w.begin(), w.end());
    return w;
}

// Compare a stored operator with an exported reduced one, element-wise or by singular values; the
// largest deviation goes into worst.
void cmp(const std::string& label,
         const BlockSparseOp& op,
         const std::vector<SecRange>& secs,
         const su2ref::Value& want,
         bool exact,
         double& worst) {
    CAPTURE(label);
    const su2ref::ReducedOp w = su2ref::reduced_op(want);
    int matched = 0;
    for (int b = 0; b < op.nblocks(); ++b) {
        const SZ& bq = secs[static_cast<std::size_t>(op.bra[static_cast<std::size_t>(b)])].q;
        const SZ& kq = secs[static_cast<std::size_t>(op.ket[static_cast<std::size_t>(b)])].q;
        CAPTURE(bq.n, bq.two_sz, kq.n, kq.two_sz);
        const DenseMatrix& m = op.blk[static_cast<std::size_t>(b)];
        double mx = 0.0;
        for (double x : m.data())
            mx = std::fmax(mx, std::fabs(x));
        const auto it = w.blocks.find({{bq.n, bq.two_sz}, {kq.n, kq.two_sz}});
        if (it == w.blocks.end()) {
            // a block without an oracle counterpart is zero
            CHECK(mx <= 1e-12);
            continue;
        }
        ++matched;
        DenseMatrix o(static_cast<int>(it->second.size()), static_cast<int>(it->second[0].size()), 0.0);
        for (int r = 0; r < o.rows(); ++r)
            for (int c = 0; c < o.cols(); ++c)
                o(r, c) = it->second[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)];
        CHECK((o.rows() == m.rows() && o.cols() == m.cols()));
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
    CAPTURE(w.blocks.size());
    CHECK(matched == static_cast<int>(w.blocks.size())); // every oracle block is present
}

// A sector-pure truncation of the lossless coupled basis: per kept sector S an orthonormal
// (dim_S x keep_S) matrix (Gram-Schmidt of random columns, some columns dropped), the isometry the
// decimation would produce. The slices' blocks are the entry rows of that matrix.
BlockC truncate_identity(const BlockC& I, unsigned seed) {
    BlockC C = I;
    C.keptSecs.clear();
    std::vector<DenseMatrix> U;
    int start = 0;
    unsigned x = seed;
    auto rnd = [&] {
        x = x * 1664525u + 1013904223u;
        return static_cast<double>((x >> 8) & 0xffff) / 65536.0 - 0.5;
    };
    for (const SecRange& sec : I.keptSecs) {
        const int keep = std::max(1, sec.len - (sec.len > 2 ? 1 : 0));
        DenseMatrix Q(sec.len, keep, 0.0);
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
    return C;
}

// U^T O U per kept-sector pair, from the lossless operator and the truncation's per-sector U, vs
// the truncated operator; the largest deviation goes into worst.
void check_truncated(const BlockSparseOp& full,
                     const BlockSparseOp& trunc,
                     const std::vector<DenseMatrix>& U,
                     double& worst) {
    for (int b = 0; b < full.nblocks(); ++b) {
        const int sb = full.bra[static_cast<std::size_t>(b)], sk = full.ket[static_cast<std::size_t>(b)];
        CAPTURE(sb, sk);
        const DenseMatrix want = matmul(transpose(U[static_cast<std::size_t>(sb)]),
                                        matmul(full.blk[static_cast<std::size_t>(b)], U[static_cast<std::size_t>(sk)]));
        bool found = false;
        for (int t = 0; t < trunc.nblocks(); ++t)
            if (trunc.bra[static_cast<std::size_t>(t)] == sb && trunc.ket[static_cast<std::size_t>(t)] == sk) {
                found = true;
                const DenseMatrix& got = trunc.blk[static_cast<std::size_t>(t)];
                REQUIRE((got.rows() == want.rows() && got.cols() == want.cols()));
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
}

// {0} grown by 1 (with the externals {2,3}) and then by 2 (with {3}), lossless, P/Q recursive
// through both steps; I is the identity isometry of the second step.
struct ThreeOrbitals {
    const Integrals& ints = h4().ints;
    RenormBlock X0 = init_renorm_block(su2, 0, ints, {1, 2, 3});
    CoupledBasis cb0 = couple(su2, X0.secs, X0.dim(), true);
    RenormBlock X = grow_su2(X0, 1, ints, {2, 3}, blockc_identity_su2(cb0, X0.secs), true, true);
    CoupledBasis cb = couple(su2, X.secs, X.dim(), true);
    BlockC I = blockc_identity_su2(cb, X.secs);
    RenormBlock Y = grow_su2(X, 2, ints, {3}, I, true, true);
};

const ThreeOrbitals& three_orbitals() {
    static const ThreeOrbitals t;
    return t;
}

} // namespace

TEST_CASE("growing a single-orbital block gives the oracle's two-orbital block") {
    const bool pq_recursive = GENERATE(false, true);
    const bool sys_side = GENERATE(true, false);
    CAPTURE(pq_recursive, sys_side);
    const Integrals& ints = h4().ints;
    const su2ref::Value& ops = h4().table["block2"]["ops"];
    const su2ref::Value& comp = h4().table["block2_comp"]["ops"];
    const int x = sys_side ? 0 : 1, p = sys_side ? 1 : 0;
    // X carries the complementary operators for p and the externals {2,3}; Y keeps {2,3}.
    const RenormBlock X = init_renorm_block(su2, x, ints, {p, 2, 3});
    const CoupledBasis cb = couple(su2, X.secs, X.dim(), sys_side);
    const BlockC C = blockc_identity_su2(cb, X.secs);
    const RenormBlock Y = grow_su2(X, p, ints, {2, 3}, C, sys_side, pq_recursive);
    CHECK(Y.dim() == 10); // 10 multiplets in 16 states
    const bool exact = sys_side;

    double normal = 0.0;
    for (int i = 0; i < 2; ++i) {
        const int l = i == Y.e.orbs[0] ? 0 : 1;
        cmp("cre" + std::to_string(i),
            Y.cre[static_cast<std::size_t>(l)][0],
            Y.secs,
            ops["cre" + std::to_string(i)],
            exact,
            normal);
        cmp("des" + std::to_string(i),
            Y.des[static_cast<std::size_t>(l)][0],
            Y.secs,
            ops["des" + std::to_string(i)],
            exact,
            normal);
    }
    for (int i = 0; i < 2; ++i)
        for (int j = i; j < 2; ++j)
            for (const int k : {0, 2}) {
                const std::string sfx = std::to_string(i) + std::to_string(j) + "_" + std::to_string(k);
                if (!(k == 2 && i == j))
                    cmp("a" + sfx, Y.A.m.at({i, j, k, 0}), Y.secs, ops["a" + sfx], exact, normal);
                cmp("b" + sfx, Y.B.m.at({i, j, k, 0}), Y.secs, ops["b" + sfx], exact, normal);
            }
    // the complementary S' of the grown block for the externals, vs the oracle's F4-formed ones
    double comp_s = 0.0;
    for (int i : {2, 3})
        cmp("s" + std::to_string(i), Y.S.m.at({i, 0}), Y.secs, comp["s" + std::to_string(i)], exact, comp_s);
    // H of the grown block (the cross terms with their literal-transpose partners)
    double ham = 0.0;
    cmp("h", Y.H, Y.secs, ops["h"], exact, ham);
    // P'^k / Q'^k formed from the grown block's A/B, vs the oracle's F4-formed ones
    double pq = 0.0;
    int npq = 0;
    for (int i : {2, 3})
        for (int j : {2, 3}) {
            if (i > j)
                continue;
            for (const int k : {0, 2}) {
                const std::string sfx = std::to_string(i) + std::to_string(j) + "_" + std::to_string(k);
                if (comp.has("p" + sfx)) {
                    cmp("p" + sfx, Y.P.m.at({i, j, k, 0}), Y.secs, comp["p" + sfx], exact, pq);
                    ++npq;
                }
                if (comp.has("q" + sfx)) {
                    cmp("q" + sfx, Y.Q.m.at({i, j, k, 0}), Y.secs, comp["q" + sfx], exact, pq);
                    ++npq;
                }
            }
        }
    CAPTURE(normal, comp_s, ham, npq, pq);
    CHECK(normal < 1e-12);
    CHECK(comp_s < 1e-12);
    CHECK(ham < 1e-12);
    CHECK(pq < 1e-12);
}

TEST_CASE("growing the two-orbital block gives the oracle's three-orbital block") {
    // eigenvalues per block: the coupling orders of the oracle and of the engine differ
    REQUIRE(h4().table.has("block3"));
    const su2ref::Value& ops3 = h4().table["block3"]["ops"];
    const RenormBlock& Y = three_orbitals().Y;
    double ham = 0.0;
    cmp("h", Y.H, Y.secs, ops3["h"], false, ham);
    double normal = 0.0;
    for (int i = 0; i < 3; ++i) {
        cmp("cre" + std::to_string(i),
            Y.cre[static_cast<std::size_t>(i)][0],
            Y.secs,
            ops3["cre" + std::to_string(i)],
            false,
            normal);
        for (int j = 0; j < 3; ++j)
            for (const int k : {0, 2}) {
                const std::string sfx = std::to_string(i) + std::to_string(j) + "_" + std::to_string(k);
                if (i <= j) {
                    if (!(k == 2 && i == j))
                        cmp("a" + sfx, Y.A.m.at({i, j, k, 0}), Y.secs, ops3["a" + sfx], false, normal);
                    cmp("b" + sfx, Y.B.m.at({i, j, k, 0}), Y.secs, ops3["b" + sfx], false, normal);
                }
            }
    }
    double comp_s = 0.0;
    cmp("s3", Y.S.m.at({3, 0}), Y.secs, ops3["s3"], false, comp_s);
    double pq = 0.0;
    cmp("p33_0", Y.P.m.at({3, 3, 0, 0}), Y.secs, ops3["p33_0"], false, pq);
    cmp("q33_0", Y.Q.m.at({3, 3, 0, 0}), Y.secs, ops3["q33_0"], false, pq);
    cmp("q33_2", Y.Q.m.at({3, 3, 2, 0}), Y.secs, ops3["q33_2"], false, pq);
    CAPTURE(ham, normal, comp_s, pq);
    CHECK(std::fmax(std::fmax(ham, normal), std::fmax(comp_s, pq)) < 1e-11);
}

TEST_CASE("the store estimate counts exactly the stored A and B keys") {
    // B^1_ii and A^k_{i,i+1} included
    const RenormBlock& Y = three_orbitals().Y;
    const BlockDoubles est = estimate_block_doubles(test_run(SymMode::SU2), block_shape(su2, Y, 'L'), {3}, 0, 1);
    std::size_t a = 0, b = 0;
    for (const auto& kv : Y.A.m)
        a += allowed_doubles(su2, Y.secs, op_sym(su2, OpKind::A, kv.first[2], kv.first[3]));
    for (const auto& kv : Y.B.m)
        b += allowed_doubles(su2, Y.secs, op_sym(su2, OpKind::B, kv.first[2], kv.first[3]));
    CHECK(est.A == a);
    CHECK(est.B == b);
}

TEST_CASE("growing through a sector-pure truncation projects the lossless operators") {
    // The projection with an arbitrary isometry is the decimation's contract.
    const ThreeOrbitals& t = three_orbitals();
    const BlockC& I = t.I;
    const BlockC C = truncate_identity(I, 12345u);
    // U per kept sector, stacked from the slices: entry (bsec, dot) rows of U[ks]
    std::vector<DenseMatrix> U;
    for (std::size_t s = 0; s < C.keptSecs.size(); ++s)
        U.emplace_back(0, 0, 0.0);
    for (int a = 0; a < su2.n_dot_states; ++a)
        for (int b = 0; b < C.slice[static_cast<std::size_t>(a)].nblocks(); ++b) {
            const int ks = C.slice[static_cast<std::size_t>(a)].ket[static_cast<std::size_t>(b)];
            const DenseMatrix& m = C.slice[static_cast<std::size_t>(a)].blk[static_cast<std::size_t>(b)];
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
    const RenormBlock& Y = t.Y;
    const RenormBlock Yt = grow_su2(t.X, 2, t.ints, {3}, C, true);
    double worst = 0.0;
    check_truncated(Y.H, Yt.H, U, worst);
    for (int i = 0; i < 3; ++i)
        check_truncated(Y.cre[static_cast<std::size_t>(i)][0], Yt.cre[static_cast<std::size_t>(i)][0], U, worst);
    for (const auto& [k, op] : Y.A.m)
        check_truncated(op, Yt.A.m.at(k), U, worst);
    for (const auto& [k, op] : Y.B.m)
        check_truncated(op, Yt.B.m.at(k), U, worst);
    check_truncated(Y.S.m.at({3, 0}), Yt.S.m.at({3, 0}), U, worst);
    CAPTURE(C.keptDim, I.keptDim, worst);
    CHECK(worst < 1e-12);
    CHECK(C.keptDim < I.keptDim);
}
