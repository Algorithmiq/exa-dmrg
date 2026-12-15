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

// The interfaces for several roots of one target sector: the block apply of a linear operator
// equals its apply column by column, a state block holds its roots and checks their weights, and
// the wide layout of a columns packs and unpacks them losslessly, places every element where
// wide_pos says, and runs a stage-1 or stage-2 GEMM over a block as one GEMM that equals the
// GEMMs column by column to 1e-14 relative; the RDM sink keeps root pairs apart and mirrors them,
// an MPS with two roots over one chain reads each back and overlaps them, and the convergence
// monitor reports the roots of the bond with the lowest averaged energy. Host only, no data.
// Usage: test_compop_roots

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/state_block.hpp"
#include "compop/matvec/psi_layout.hpp"
#include "compop/measure/observable.hpp"
#include "compop/measure/rdm12.hpp"
#include "compop/measure/sink.hpp"
#include "compop/solver/linear_operator.hpp"
#include "compop/state/mps.hpp"
#include "compop/state/overlap.hpp"
#include "compop/sweep/convergence.hpp"
#include "compop/sweep/driver.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {

// y = A·x for a dense row-major n × n matrix, host only.
class DenseOp final : public LinearOperator {
public:
    explicit DenseOp(std::vector<double> a, int n) : a_(std::move(a)), n_(n) {}
    long size() const override { return n_; }
    void apply_host(const double* x, double* y) override {
        for (int r = 0; r < n_; ++r) {
            double s = 0.0;
            for (int c = 0; c < n_; ++c)
                s += a_[static_cast<std::size_t>(r) * n_ + c] * x[c];
            y[r] = s;
        }
    }

private:
    std::vector<double> a_;
    int n_;
};

std::vector<double> random_vec(std::size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> v(n);
    for (double& x : v)
        x = u(rng);
    return v;
}

void block_apply() {
    std::printf("[roots] block apply\n");
    std::mt19937 rng(7);
    const int n = 7, a = 3;
    DenseOp op(random_vec(static_cast<std::size_t>(n) * n, rng), n);
    CHECK(op.max_cols() == 1);
    const std::vector<double> X = random_vec(static_cast<std::size_t>(a) * n, rng);
    std::vector<double> Y(static_cast<std::size_t>(a) * n, -1.0), y(static_cast<std::size_t>(n));
    op.apply_block_host(X.data(), Y.data(), BlockLayout{a, static_cast<std::size_t>(n)});
    for (int i = 0; i < a; ++i) {
        op.apply_host(X.data() + static_cast<std::size_t>(i) * n, y.data());
        for (int r = 0; r < n; ++r)
            CHECK(Y[static_cast<std::size_t>(i) * n + r] == y[static_cast<std::size_t>(r)]);
    }
    std::vector<double> Z(Y);
    op.apply_block_host(X.data(), Z.data(), BlockLayout{0, static_cast<std::size_t>(n)});
    CHECK(Z == Y);
    // slices of 3 rows: entry j of column i at (j / 3) · a · 3 + i · 3 + j % 3, the padding untouched
    const BlockLayout sl{a, 3};
    std::vector<double> Xs(sl.span(n), 0.0), Ys(sl.span(n), -2.0);
    for (int i = 0; i < a; ++i)
        for (int r = 0; r < n; ++r)
            Xs[sl.pos(i, static_cast<std::size_t>(r))] = X[static_cast<std::size_t>(i) * n + r];
    op.apply_block_host(Xs.data(), Ys.data(), sl);
    int pad = 0;
    for (int i = 0; i < a; ++i)
        for (int r = 0; r < n; ++r)
            CHECK(Ys[sl.pos(i, static_cast<std::size_t>(r))] == Y[static_cast<std::size_t>(i) * n + r]);
    for (const double v : Ys)
        pad += v == -2.0 ? 1 : 0;
    CHECK(pad == static_cast<int>(sl.span(n)) - a * n);
    bool threw = false;
    try {
        op.apply_block_device(X.data(), Z.data(), BlockLayout{a, static_cast<std::size_t>(n)});
    }
    catch (const std::logic_error&) {
        threw = true;
    }
    CHECK(threw);
}

bool refused(const StateBlock& s) {
    try {
        s.validate();
    }
    catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void state_block() {
    std::printf("[roots] state block\n");
    DotBlockVec psi;
    psi.blk[1].blocks.push_back({2, 3, DenseMatrix(2, 2, 0.5)});
    StateBlock s = StateBlock::single(psi);
    CHECK(s.nroots() == 1);
    CHECK(s.weight(0) == 1.0);
    CHECK(s.root(0).blk[1].blocks.size() == 1 && s.root(0).blk[1].blocks[0].r0 == 2);
    CHECK(!refused(s));

    s.roots.push_back(psi);
    s.weights.push_back(0.0);
    scal(s.root(1), 2.0);
    CHECK(s.nroots() == 2);
    CHECK(s.root(1).blk[1].blocks[0].m(0, 0) == 1.0 && s.root(0).blk[1].blocks[0].m(0, 0) == 0.5);
    CHECK(!refused(s)); // a zero weight and the sum of the weights are the caller's rule
    StateBlock t = s;
    t.weights[1] = 0.5;
    CHECK(!refused(t));

    t.weights.pop_back();
    CHECK(refused(t));
    t = s;
    t.weights[1] = -0.25;
    CHECK(refused(t));
    t.weights[1] = std::numeric_limits<double>::quiet_NaN();
    CHECK(refused(t));
    t.weights[1] = std::numeric_limits<double>::infinity();
    CHECK(refused(t));
    CHECK(refused(StateBlock{}));
    bool threw = false;
    try {
        (void)s.root(2);
    }
    catch (const std::out_of_range&) {
        threw = true;
    }
    CHECK(threw);
}

// A U(1) layout over a few small sectors of both blocks.
PsiLayout sector_layout() {
    const std::vector<SecRange> Ls = {{SZ(0, 0), 0, 2}, {SZ(1, 1), 2, 3}, {SZ(1, -1), 5, 1}, {SZ(2, 0), 6, 2}};
    const std::vector<SecRange> Rs = {{SZ(0, 0), 0, 1}, {SZ(1, 1), 1, 2}, {SZ(1, -1), 3, 3}, {SZ(2, 0), 6, 2}};
    return psi_layout_u1(SZ(2, 0), Ls, Rs);
}

// A layout of larger blocks, thin ones among them.
PsiLayout shape_layout() {
    const int shapes[][2] = {{37, 23}, {1, 17}, {29, 1}, {13, 40}, {1, 1}, {24, 31}};
    PsiLayout L;
    int off = 0, r0 = 0;
    for (const auto& s : shapes) {
        L.blk.push_back({0, static_cast<int>(L.blk.size()), 0, r0, 0, s[0], s[1], off});
        off += s[0] * s[1];
        r0 += s[0];
    }
    L.total = off;
    return L;
}

// pack_cols places element (r, c) of block b in column i at wide_pos, unpack_cols inverts it, the
// positions cover the wide vector once, and one column is the packed layout itself.
void wide_round_trip(const PsiLayout& L, const char* name) {
    std::mt19937 rng(11);
    const std::size_t n = static_cast<std::size_t>(L.total);
    for (int a : {1, 2, 3, 5}) {
        const std::vector<double> cols = random_vec(static_cast<std::size_t>(a) * n, rng);
        std::vector<double> wide(cols.size(), 0.0), back(cols.size(), 0.0);
        L.pack_cols(cols.data(), a, wide.data());
        L.unpack_cols(wide.data(), a, back.data());
        CHECK(back == cols);
        if (a == 1)
            CHECK(wide == cols);
        std::vector<char> seen(wide.size(), 0);
        bool placed = true;
        for (int b = 0; b < static_cast<int>(L.blk.size()); ++b) {
            const PsiLayout::Blk& k = L.blk[static_cast<std::size_t>(b)];
            for (int i = 0; i < a; ++i)
                for (int r = 0; r < k.rows; ++r)
                    for (int c = 0; c < k.cols; ++c) {
                        const std::size_t w = L.wide_pos(b, a, i, r, c);
                        const std::size_t p =
                            static_cast<std::size_t>(i) * n + k.off + static_cast<std::size_t>(r) * k.cols + c;
                        placed = placed && w < wide.size() && wide[w] == cols[p];
                        if (w < seen.size())
                            ++seen[w];
                    }
        }
        CHECK(placed);
        CHECK(std::all_of(seen.begin(), seen.end(), [](char x) { return x == 1; }));
        // the blocks of each column read as its block vector does
        bool same = true;
        for (int i = 0; i < a; ++i) {
            const std::vector<double> col(cols.begin() + static_cast<std::ptrdiff_t>(i * n),
                                          cols.begin() + static_cast<std::ptrdiff_t>((i + 1) * n));
            const DotBlockVec v = L.unpack(col);
            std::array<std::size_t, 16> next{};
            for (int b = 0; b < static_cast<int>(L.blk.size()); ++b) {
                const PsiLayout::Blk& k = L.blk[static_cast<std::size_t>(b)];
                const BlockVec::Blk& m =
                    v.blk[static_cast<std::size_t>(k.cc)].blocks[next[static_cast<std::size_t>(k.cc)]++];
                same = same && m.r0 == k.r0 && m.c0 == k.c0;
                for (int r = 0; r < k.rows; ++r)
                    for (int c = 0; c < k.cols; ++c)
                        same = same && m.m(r, c) == wide[L.wide_pos(b, a, i, r, c)];
            }
        }
        CHECK(same);
        std::printf("  %s: %zu blocks, a = %d round trip\n", name, L.blk.size(), a);
    }
}

double max_abs(const std::vector<double>& v) {
    double m = 0.0;
    for (double x : v)
        m = std::max(m, std::fabs(x));
    return m;
}

// The largest |wide − column| over a block's outputs of a columns, relative to the largest |column|:
// wide is (rows, a, cols), the columns are rows × cols each.
double wide_vs_cols(const std::vector<double>& wide, const std::vector<std::vector<double>>& per, int rows, int cols) {
    const int a = static_cast<int>(per.size());
    double err = 0.0, scale = 0.0;
    for (int i = 0; i < a; ++i) {
        scale = std::max(scale, max_abs(per[static_cast<std::size_t>(i)]));
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                const double w = wide[(static_cast<std::size_t>(r) * a + i) * cols + c];
                err = std::max(err,
                               std::fabs(w - per[static_cast<std::size_t>(i)][static_cast<std::size_t>(r) * cols + c]));
            }
    }
    return scale > 0.0 ? err / scale : err;
}

// Over every block of the layout and both transpose flags: stage 1, U = sgn · Ψ · op(O^R), is one
// GEMM with M = rows · a and the leading dimensions of one column; stage 2, V = sgn · op(O^L) · B
// with B = U or B = Ψ, is one GEMM with N = cols · a and ldb = ldc = cols · a.
double wide_gemms(const PsiLayout& L, int a, std::mt19937& rng) {
    std::uniform_int_distribution<int> dim(1, 40);
    const std::size_t n = static_cast<std::size_t>(L.total);
    const std::vector<double> cols = random_vec(static_cast<std::size_t>(a) * n, rng);
    std::vector<double> wide(cols.size());
    L.pack_cols(cols.data(), a, wide.data());
    double worst = 0.0;
    for (const PsiLayout::Blk& k : L.blk) {
        const int R = k.rows, C = k.cols;
        const double* psi_w = wide.data() + static_cast<std::size_t>(a) * k.off;
        auto psi_col = [&](int i) { return cols.data() + static_cast<std::size_t>(i) * n + k.off; };
        for (bool trans : {false, true}) {
            const double sgn = trans ? -1.0 : 1.0;
            // stage 1: O^R is C × Cp, or Cp × C under transB
            const int Cp = dim(rng);
            const std::vector<double> OR = random_vec(static_cast<std::size_t>(C) * Cp, rng);
            const int ldor = trans ? C : Cp;
            std::vector<std::vector<double>> u(static_cast<std::size_t>(a),
                                               std::vector<double>(static_cast<std::size_t>(R) * Cp));
            for (int i = 0; i < a; ++i)
                gemm_raw(false,
                         trans,
                         R,
                         Cp,
                         C,
                         sgn,
                         psi_col(i),
                         C,
                         OR.data(),
                         ldor,
                         0.0,
                         u[static_cast<std::size_t>(i)].data(),
                         Cp);
            std::vector<double> uw(static_cast<std::size_t>(R) * a * Cp, 0.0);
            gemm_raw(false, trans, R * a, Cp, C, sgn, psi_w, C, OR.data(), ldor, 0.0, uw.data(), Cp);
            worst = std::max(worst, wide_vs_cols(uw, u, R, Cp));

            // stage 2: O^L is Rp × R, or R × Rp under transA; B = U (R × Cp) or B = Ψ (R × C)
            const int Rp = dim(rng);
            const std::vector<double> OL = random_vec(static_cast<std::size_t>(R) * Rp, rng);
            const int ldol = trans ? Rp : R;
            std::vector<std::vector<double>> v(static_cast<std::size_t>(a),
                                               std::vector<double>(static_cast<std::size_t>(Rp) * Cp));
            for (int i = 0; i < a; ++i)
                gemm_raw(trans,
                         false,
                         Rp,
                         Cp,
                         R,
                         sgn,
                         OL.data(),
                         ldol,
                         u[static_cast<std::size_t>(i)].data(),
                         Cp,
                         0.0,
                         v[static_cast<std::size_t>(i)].data(),
                         Cp);
            std::vector<double> vw(static_cast<std::size_t>(Rp) * a * Cp, 0.0);
            gemm_raw(trans, false, Rp, Cp * a, R, sgn, OL.data(), ldol, uw.data(), Cp * a, 0.0, vw.data(), Cp * a);
            worst = std::max(worst, wide_vs_cols(vw, v, Rp, Cp));

            std::vector<std::vector<double>> p(static_cast<std::size_t>(a),
                                               std::vector<double>(static_cast<std::size_t>(Rp) * C));
            for (int i = 0; i < a; ++i)
                gemm_raw(trans,
                         false,
                         Rp,
                         C,
                         R,
                         sgn,
                         OL.data(),
                         ldol,
                         psi_col(i),
                         C,
                         0.0,
                         p[static_cast<std::size_t>(i)].data(),
                         C);
            std::vector<double> pw(static_cast<std::size_t>(Rp) * a * C, 0.0);
            gemm_raw(trans, false, Rp, C * a, R, sgn, OL.data(), ldol, psi_w, C * a, 0.0, pw.data(), C * a);
            worst = std::max(worst, wide_vs_cols(pw, p, Rp, C));
        }
    }
    return worst;
}

void wide_layout() {
    std::printf("[roots] wide layout\n");
    const PsiLayout sec = sector_layout(), shp = shape_layout();
    CHECK(!sec.blk.empty() && sec.total > 0);
    wide_round_trip(sec, "sector layout");
    wide_round_trip(shp, "shape layout");
    std::mt19937 rng(13);
    for (int a : {1, 2, 4, 10}) {
        const double e = std::max(wide_gemms(sec, a, rng), wide_gemms(shp, a, rng));
        std::printf("  a = %d: wide GEMMs vs column GEMMs, max relative deviation %.3g\n", a, e);
        CHECK(e <= 1e-14);
    }
}

// The sink keyed by root pairs: every pair keeps its own elements, a diagonal pair mirrors into
// itself, a transition pair (j, i) mirrors from (i, j), and the pyscf repack reads one pair. A pair
// without its swap, a pair twice and a foreign pair are refused.
void sink_pairs() {
    std::printf("[roots] sink root pairs\n");
    const int K = 3;
    const std::vector<RootPair> pairs{{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    DenseSink sink(K, pairs);
    CHECK(sink.pairs().size() == 4);
    CHECK(sink.output_bytes() == 4 * (2 * 9 + 3 * 81) * sizeof(double));
    // A value that names its pair and its element.
    auto v1 = [](RootPair rp, int sp, int p, int q) {
        return 1000.0 * rp.bra + 100.0 * rp.ket + 10.0 * sp + p + 0.1 * q;
    };
    auto v2 = [](RootPair rp, int c, int p, int q, int r, int s) {
        return 1e4 * rp.bra + 1e3 * rp.ket + 100.0 * c + 10.0 * p + q + 0.1 * r + 0.01 * s;
    };
    for (const RootPair rp : pairs) {
        for (int sp = 0; sp < 2; ++sp)
            for (int p = 0; p < K; ++p)
                for (int q = p; q < K; ++q)
                    sink.put1(rp, sp, p, q, v1(rp, sp, p, q));
        for (int c = 0; c < 3; ++c)
            for (int p = 0; p < K; ++p)
                for (int q = 0; q < K; ++q)
                    for (int r = 0; r < K; ++r)
                        for (int s = 0; s < K; ++s) {
                            const std::array<int, 4> idx{p, q, r, s}, mir{s, r, q, p};
                            if (!(mir < idx))
                                sink.put2(rp, c, p, q, r, s, v2(rp, c, p, q, r, s));
                        }
    }
    sink.finish(Comm{});
    for (const RootPair rp : pairs) {
        const RootPair sw{rp.ket, rp.bra};
        RdmResults res;
        sink.results(res, rp);
        bool ok = res.K == K;
        for (int p = 0; p < K; ++p)
            for (int q = 0; q < K; ++q) {
                // dm1a[p,q] = g1[q,p]: evaluated for q <= p, else the swap pair's g1[p,q]
                const double want = q <= p ? v1(rp, 0, q, p) : v1(sw, 0, p, q);
                ok = ok && res.dm1a[static_cast<std::size_t>(p) * K + q] == want;
            }
        for (int p = 0; p < K; ++p)
            for (int q = 0; q < K; ++q)
                for (int r = 0; r < K; ++r)
                    for (int s = 0; s < K; ++s) {
                        // dm2ab[p,q,r,s] = g2[1][p,r,s,q]
                        const std::array<int, 4> idx{p, r, s, q}, mir{q, s, r, p};
                        const double want = mir < idx ? v2(sw, 1, q, s, r, p) : v2(rp, 1, p, r, s, q);
                        ok = ok && res.dm2ab[((static_cast<std::size_t>(p) * K + q) * K + r) * K + s] == want;
                    }
        CHECK(ok);
    }
    auto refused = [](std::vector<RootPair> p) {
        try {
            DenseSink s(2, std::move(p));
        }
        catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    CHECK(!refused({{0, 0}}));
    CHECK(refused({}));
    CHECK(refused({{0, 0}, {0, 1}}));
    CHECK(refused({{0, 0}, {0, 0}}));
    CHECK(refused({{-1, -1}}));
    bool threw = false;
    DenseSink one(2);
    try {
        one.put1(RootPair{1, 1}, 0, 0, 0, 1.0);
    }
    catch (const std::out_of_range&) {
        threw = true;
    }
    CHECK(threw);
}

// A four-orbital state in the right gauge: the centre over sites 0, 1 onto the 16 states of
// orbitals 2, 3, and site 2 the lossless isometry onto them (a permutation of (n2, r3)).
state::DenseMps four_orbital_state(std::mt19937& rng) {
    state::DenseMps d;
    d.gauge = state::Gauge::Right;
    d.norb = 4;
    d.target = SZ{4, 0};
    d.bonds.resize(5);
    d.sites.resize(4);
    d.bonds[0] = {SZ{0, 0}};
    d.bonds[4] = {SZ{0, 0}};
    d.bonds[3] = {kSiteQN[0], kSiteQN[1], kSiteQN[2], kSiteQN[3]};
    // bond 2: the pairs (n2, n3) grouped by label, first appearance first
    std::vector<std::pair<int, int>> pairs;
    std::vector<SZ> labels;
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) {
            const SZ q = kSiteQN[a] + kSiteQN[b];
            if (std::find(labels.begin(), labels.end(), q) == labels.end())
                labels.push_back(q);
        }
    for (const SZ& q : labels)
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b)
                if (kSiteQN[a] + kSiteQN[b] == q) {
                    pairs.push_back({a, b});
                    d.bonds[2].push_back(q);
                }
    state::DenseTensor& t = d.sites[2];
    t.shape = {16, 4, 4};
    t.data.assign(16 * 4 * 4, 0.0);
    for (int l = 0; l < 16; ++l)
        t.data[(static_cast<std::size_t>(l) * 4 + pairs[static_cast<std::size_t>(l)].first) * 4
               + pairs[static_cast<std::size_t>(l)].second] = 1.0;
    d.centre.shape = {1, 4, 4, 16};
    d.centre.data.assign(4 * 4 * 16, 0.0);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (int c1 = 0; c1 < 4; ++c1)
        for (int c2 = 0; c2 < 4; ++c2)
            for (int r = 0; r < 16; ++r)
                if (kSiteQN[c1] + kSiteQN[c2] + d.bonds[2][static_cast<std::size_t>(r)] == d.target)
                    d.centre.data[(static_cast<std::size_t>(c1) * 4 + c2) * 16 + r] = u(rng);
    return d;
}

// Two roots over one isometry chain: both validate, each root reads back as its own dense centre,
// the overlap of root i with root j is the dot product of their centres (the chain is shared and
// orthonormal), and a missing weight or an empty root is refused.
void mps_roots() {
    std::printf("[roots] Mps with two roots\n");
    std::mt19937 rng(11);
    const state::DenseMps d0 = four_orbital_state(rng), d1 = four_orbital_state(rng);
    state::Mps m = state::from_dense(d0);
    CHECK(m.nroots() == 1 && m.weights == std::vector<double>{1.0});
    m.roots.push_back(state::from_dense(d1).root(0));
    m.weights = {0.5, 0.5};
    state::validate(m);
    CHECK(state::to_dense(m, -1, 0).data == d0.centre.data);
    CHECK(state::to_dense(m, -1, 1).data == d1.centre.data);
    auto sp = std::make_shared<const state::Mps>(m);
    double ref[2][2] = {{0, 0}, {0, 0}};
    const state::DenseTensor* c[2] = {&d0.centre, &d1.centre};
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            for (std::size_t e = 0; e < c[i]->data.size(); ++e)
                ref[i][j] += c[i]->data[e] * c[j]->data[e];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            const double ov = mps_overlap(state::to_chain(sp, i), state::to_chain(sp, j), false);
            CHECK(std::fabs(ov - ref[i][j]) <= 1e-12 * std::max(1.0, std::fabs(ref[i][j])));
        }
    auto refused = [](const state::Mps& x) {
        try {
            state::validate(x);
        }
        catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    state::Mps w = m;
    w.weights.pop_back();
    CHECK(refused(w));
    w = m;
    w.weights[1] = -1.0;
    CHECK(refused(w));
    w = m;
    w.roots[1].clear();
    CHECK(refused(w));
    bool threw = false;
    try {
        state::to_chain(sp, 2);
    }
    catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

// The convergence monitor over roots: one root keeps the lowest bond energy; several report the
// root energies of the bond with the lowest averaged energy, and converge once every root's energy
// settles in both directions. The run's weights are normalized and checked.
void monitor_roots() {
    std::printf("[roots] convergence monitor\n");
    {
        ConvergenceMonitor m(0.0, 0, false, 1, false);
        m.begin_sweep(0);
        for (double e : {-1.0, -1.5, -1.2})
            m.bond({e});
        m.end_sweep(0.0, 0.0);
        RunResult r;
        m.fill(r);
        CHECK(r.energy == -1.5 && r.energies == std::vector<double>{-1.5} && r.weights == std::vector<double>{1.0});
        CHECK(r.last_bond_energies == (std::vector<double>{-1.0, -1.5, -1.2}));
    }
    {
        ConvergenceMonitor m(0.0, 0, false, 1, false, {0.5, 0.5});
        m.begin_sweep(0);
        m.bond({-1.0, -0.5});
        m.bond({-1.25, -0.25});
        m.bond({-1.125, -0.625});
        m.end_sweep(0.0, 0.0);
        RunResult r;
        m.fill(r);
        // one consistent bond: the third (averaged -0.875), not the per-root minima
        CHECK(r.energy == -0.875 && r.energies == (std::vector<double>{-1.125, -0.625}));
        CHECK(r.sweep_root_energies.size() == 1 && r.sweep_root_energies[0] == r.energies);
    }
    // A root that keeps moving holds the run off while the averaged energy stands still.
    auto run = [](double drift) {
        ConvergenceMonitor m(1e-6, 0, false, 8, false, {0.5, 0.5});
        int stop = -1;
        for (int s = 0; s < 8 && stop < 0; ++s) {
            m.begin_sweep(s);
            const double d = drift * s;
            m.bond({-1.0 - d, -0.5 + d});
            if (m.end_sweep(0.0, 0.0))
                stop = s;
        }
        RunResult r;
        m.fill(r);
        return std::make_pair(stop, r.last_de);
    };
    const auto still = run(0.0), moving = run(1e-4);
    CHECK(still.first == 3 && still.second == 0.0);
    CHECK(moving.first == -1 && std::fabs(std::fabs(moving.second) - 2e-4) < 1e-12);
    RunOptions o;
    CHECK(run_weights(o) == std::vector<double>{1.0});
    o.nroots = 2;
    CHECK(run_weights(o) == (std::vector<double>{0.5, 0.5}));
    o.weights = {3.0, 1.0};
    CHECK(run_weights(o) == (std::vector<double>{0.75, 0.25}));
    auto refused = [](const RunOptions& x) {
        try {
            run_weights(x);
        }
        catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    o.weights = {1.0};
    CHECK(refused(o));
    o.weights = {1.0, -1.0};
    CHECK(refused(o));
    o.weights = {0.0, 0.0};
    CHECK(refused(o));
    o.weights.clear();
    o.nroots = kMaxRoots + 1;
    CHECK(refused(o));
    o.nroots = 0;
    CHECK(refused(o));
}

} // namespace

int main() {
    block_apply();
    state_block();
    wide_layout();
    sink_pairs();
    mps_roots();
    monitor_roots();
    return dmrg_test::summary();
}
