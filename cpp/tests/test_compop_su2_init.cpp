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

// The SU(2) single-orbital block: its stores hold the oracle's reduced operators (the normal
// cre/des/A/B/H of the site and, for the external orbitals, the FOLDED complementary S'/P'^k/Q'^k
// of the 3|1 split of H4: ref/h4_reduced.json, `comp1`), and the vacuum block carries the SU(2)
// key channels.

#include <cmath>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "compop/core/explicit_su2.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/store/renorm_block.hpp"
#include "su2_ref.hpp"
#include "test_support.hpp"

using namespace compop;

namespace {

const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);

// Orbital 3 with externals {0,1,2}: the 3|1 split's complementary block, and the oracle's tables.
struct Fixture {
    su2ref::Value h4 = su2ref::load("h4_reduced.json");
    su2ref::Value dot = su2ref::load("dot_reduced.json");
    FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    Integrals ints{&fd};
    RenormBlock block = init_renorm_block(su2, 3, ints, {0, 1, 2});
};

const Fixture& fixture() {
    static const Fixture f;
    return f;
}

// A stored block-sparse operator vs an exported reduced one, block by block over the sectors; the
// largest deviation goes into worst.
void cmp(const char* label,
         const BlockSparseOp& op,
         const std::vector<SecRange>& secs,
         const su2ref::Value& want,
         double& worst) {
    CAPTURE(label);
    const su2ref::ReducedOp w = su2ref::reduced_op(want);
    int nonzero = 0;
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
            // a block the oracle does not have is zero
            CHECK(mx <= 1e-12);
            continue;
        }
        ++nonzero;
        REQUIRE(static_cast<int>(it->second.size()) == m.rows());
        for (int r = 0; r < m.rows(); ++r) {
            REQUIRE(static_cast<int>(it->second[static_cast<std::size_t>(r)].size()) == m.cols());
            for (int c = 0; c < m.cols(); ++c)
                worst = std::fmax(
                    worst,
                    std::fabs(m(r, c) - it->second[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)]));
        }
    }
    CHECK(nonzero == static_cast<int>(w.blocks.size()));
}

} // namespace

TEST_CASE("the single-orbital block holds the oracle's normal operators") {
    const Fixture& f = fixture();
    const RenormBlock& B = f.block;
    CHECK(B.dim() == 3);
    CHECK(B.secs.size() == 3);
    double worst = 0.0;
    cmp("cre", B.cre[0][0], B.secs, f.dot["cre"], worst);
    cmp("des", B.des[0][0], B.secs, f.dot["des"], worst);
    cmp("A0", B.A.m.at({3, 3, 0, 0}), B.secs, f.dot["a0"], worst);
    cmp("B0", B.B.m.at({3, 3, 0, 0}), B.secs, f.dot["b0"], worst);
    cmp("B1", B.B.m.at({3, 3, 2, 0}), B.secs, f.dot["b2"], worst);
    cmp("H", B.H, B.secs, f.h4["site"]["orbitals"]["3"]["h"], worst);
    CAPTURE(worst);
    CHECK(worst < 1e-12);
}

TEST_CASE("the single-orbital block holds the oracle's folded complementary operators") {
    const Fixture& f = fixture();
    const RenormBlock& B = f.block;
    const su2ref::Value& comp = f.h4["comp1"]["ops"];
    double worst = 0.0;
    for (int i = 0; i < 3; ++i) {
        CAPTURE(i);
        cmp("S", B.S.m.at({i, 0}), B.secs, comp["s" + std::to_string(i)], worst);
    }
    int checked = 0;
    for (int i = 0; i < 3; ++i)
        for (int j = i; j < 3; ++j)
            for (const int k : {0, 2}) {
                CAPTURE(i, j, k);
                const std::string sfx = std::to_string(i) + std::to_string(j) + "_" + std::to_string(k);
                if (comp.has("p" + sfx)) {
                    cmp("P", B.P.m.at({i, j, k, 0}), B.secs, comp["p" + sfx], worst);
                    ++checked;
                }
                if (comp.has("q" + sfx)) {
                    cmp("Q", B.Q.m.at({i, j, k, 0}), B.secs, comp["q" + sfx], worst);
                    ++checked;
                }
            }
    CAPTURE(checked, worst);
    CHECK(checked >= 12);
    CHECK(worst < 1e-12);
}

TEST_CASE("fetching A and B gives the base-only partners") {
    const RenormBlock& B = fixture().block;
    // A^1_10 from the canonical A^1_01 (if stored)
    const Fetched2 a = fetch_A(su2, B, {1, 0, 2, 0});
    CHECK((a.op == nullptr || (a.sign == -1.0 && !a.tr)));
    const Fetched2 b0 = fetch_B(su2, B, {1, 0, 0, 0});
    CHECK((b0.op == nullptr || (b0.sign == 1.0 && b0.tr)));
}

TEST_CASE("the vacuum block carries the SU(2) channels") {
    // one S slot per external, two ranks per pair
    const RenormBlock V = init_vacuum_block(su2, {0, 1});
    CHECK(V.S.m.count({0, 0}) == 1);
    CHECK(V.S.m.count({0, 1}) == 0);
    CHECK(V.P.m.count({0, 1, 0, 0}) == 1);
    CHECK(V.P.m.count({0, 1, 2, 0}) == 1);
    CHECK(V.P.m.count({0, 1, 0, 1}) == 0);
}
