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

// Stable operand identities through the operations a block and its operators go through: moves,
// copies, stubbing, the pager (block files and the A/B spill), rebuilds and truncation.

#include <algorithm>
#include <array>
#include <atomic>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "compop/core/blocksparse.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/store/block_pager.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_run.hpp"
#include "test_support.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {

const SymmetryRules& u1 = symmetry_rules(SymMode::U1);

std::vector<int> complement(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi)
            v.push_back(o);
    return v;
}

// Whether every operator of the block carries its identity; the first one off it goes to the
// next assertion's message.
bool sealed(const RenormBlock& X) {
    std::string first;
    const int bad = verify_ids(X, &first);
    if (bad)
        UNSCOPED_INFO(bad << " operators off their identity, first " << first);
    return bad == 0;
}

// The H4 integrals and the blocks L0 (site 0) and L1 (grown to site 1) of a fresh run.
struct H4 {
    FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    Integrals ints{&fd};
    int K = fd.norb;
    RenormBlock L0 = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
    RenormBlock L1 = grow_renorm(test_run(), L0, 1, ints, complement(K, 0, 1), DenseMatrix());

    H4() = default;
    H4(const H4&) = delete;
    H4& operator=(const H4&) = delete;

    // A rebuild of the slot of L1.
    RenormBlock rebuild_l1() const { return grow_renorm(test_run(), L0, 1, ints, complement(K, 0, 1), DenseMatrix()); }
};

} // namespace

TEST_CASE("the producers stamp their blocks and every rebuild is a new instance") {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    const Integrals ints{&fd};
    const int K = fd.norb;

    const RenormBlock L0 = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
    CHECK(L0.id.gen != 0);
    CHECK(L0.id.side == 'L');
    CHECK(L0.id.site == 0);
    CHECK(sealed(L0));
    const RenormBlock R0 = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1), 'R');
    CHECK(R0.id.side == 'R');
    CHECK(R0.id.site == K - 1);
    CHECK(R0.id.gen > L0.id.gen);
    const RenormBlock V = init_vacuum_block(u1, complement(K, -1, -1));
    CHECK(V.id.side == 'V');
    CHECK(sealed(V));
    const RenormBlock L1 = grow_renorm(test_run(), L0, 1, ints, complement(K, 0, 1), DenseMatrix());
    CHECK(L1.id.gen > V.id.gen);
    CHECK(L1.id.side == 'L');
    CHECK(L1.id.site == 1);
    CHECK(sealed(L1));
    const RenormBlock L1b = grow_renorm(test_run(), L0, 1, ints, complement(K, 0, 1), DenseMatrix());
    CHECK(L1b.id.gen != L1.id.gen); // a rebuild of the slot
    CHECK(L1.cre[1][0].id.get() == make_op_id(L1.id, Fam::Cre, kViewPlain, 1, 0));
    CHECK(L1.des[1][1].id.get() == make_op_id(L1.id, Fam::Cre, kViewAdj, 1, 1));
    CHECK(L1.H.id.get() == make_op_id(L1.id, Fam::H, kViewPlain));
    CHECK(L1.A.m.begin()->second.id.get().fam == Fam::A);
    CHECK(L1.S.m.begin()->second.id.get().fam == Fam::S);
}

TEST_CASE("a truncation is a new instance and the lossless one is the same block") {
    const H4 h;
    const RenormBlock L1b = h.rebuild_l1();
    DenseMatrix C(h.L1.dim(), 4, 0.0);
    for (int m = 0; m < 4; ++m)
        C(m, m) = 1.0;
    const RenormBlock T = truncate_block(u1, h.L1, C);
    CHECK(T.id.gen > L1b.id.gen);
    CHECK(T.id.side == 'L');
    CHECK(T.id.site == 1);
    CHECK(sealed(T));
    const RenormBlock same = truncate_block(u1, h.L1, DenseMatrix());
    CHECK(same.id == h.L1.id);
    CHECK(sealed(same));
}

TEST_CASE("moves keep the identities and copies are anonymous until stamped or set") {
    H4 h;
    const RenormBlock L1b = h.rebuild_l1();
    RenormBlock& L1 = h.L1;

    BlockSparseOp a = L1.cre[0][0];
    CHECK(!a.id.named());
    a.id.set(L1.cre[0][0].id.get());
    CHECK(a.id.get() == L1.cre[0][0].id.get());
    BlockSparseOp b = std::move(a);
    CHECK(b.id.get() == L1.cre[0][0].id.get());
    CHECK(!a.id.named()); // a move leaves the source anonymous
    BlockSparseOp c;
    c = b;
    CHECK(!c.id.named());
    RenormBlock moved = std::move(L1);
    CHECK(moved.id.gen < L1b.id.gen);
    CHECK(sealed(moved));
    RenormBlock copy = moved;
    CHECK(copy.id == moved.id);
    CHECK(!copy.cre[0][0].id.named());
    seal_ids(copy);
    CHECK(sealed(copy));
    CHECK(copy.cre[0][0].id.get() == moved.cre[0][0].id.get());
}

TEST_CASE("a stub is the same operator") {
    const H4 h;
    BlockSparseOp op = h.L1.B.m.begin()->second;
    op.id.set(h.L1.B.m.begin()->second.id.get());
    const OperandId x0 = operand_id(op, 0);
    const BlockSparseOp st = bs_stub_of(op, StubWhy::Offloaded);
    CHECK(st.shell());
    CHECK(st.why == StubWhy::Offloaded);
    CHECK(st.host_form() == HostForm::Diag);
    CHECK(operand_id(st, 0) == x0);
    bs_to_stub(op, StubWhy::Foreign);
    CHECK(op.shell());
    CHECK(op.why == StubWhy::Foreign);
    CHECK(operand_id(op, 0) == x0);
    const BlockSparseOp tr = bs_transpose(op);
    CHECK(!tr.id.named());
    CHECK(tr.why == StubWhy::Foreign);
}

TEST_CASE("the pager keeps the identities through the block files and the A/B spill") {
    const H4 h;
    const RenormBlock& L1 = h.L1;
    const std::string root = (std::filesystem::temp_directory_path() / "compop_t2").string();
    std::filesystem::create_directories(root);
    {
        BlockPager pager(root, SymMode::U1);
        pager.save('L', 1, L1);
        RenormBlock back = pager.load('L', 1);
        CHECK(back.id == L1.id);
        CHECK(sealed(back));
        CHECK(back.A.m.begin()->second.id.get() == L1.A.m.begin()->second.id.get());
        CHECK(back.cre[0][0].blk[0].data().data() != L1.cre[0][0].blk[0].data().data());

        // spill the A/B payloads, keep stubs, read them back
        RenormBlock S = std::move(back);
        std::vector<std::pair<std::array<int, 5>, BlockSparseOp>> spill;
        for (auto& kv : S.A.m) {
            BlockSparseOp full = std::move(kv.second);
            kv.second = bs_stub_of(full, StubWhy::Offloaded);
            spill.emplace_back(
                std::array<int, 5>{recipe_code(Fam::A), kv.first[0], kv.first[1], kv.first[2], kv.first[3]},
                std::move(full));
        }
        S.ab_stub = true;
        CHECK(sealed(S));
        const RenormBlock stubs = S; // the stubbed block, for the reads ahead below
        pager.save_ab('L', 1, spill);
        pager.load_ab('L', 1, S);
        CHECK(sealed(S));
        CHECK(!S.A.m.begin()->second.shell());
        CHECK(S.A.m.begin()->second.id.get() == L1.A.m.begin()->second.id.get());

        // the spill read ahead, whole or in part, hydrates the same values
        const auto same_a = [&](const RenormBlock& X) {
            bool eq = X.A.m.size() == S.A.m.size();
            auto b = S.A.m.cbegin();
            for (auto a = X.A.m.cbegin(); eq && a != X.A.m.cend(); ++a, ++b) {
                eq = a->first == b->first && a->second.nblocks() == b->second.nblocks();
                for (int x = 0; eq && x < a->second.nblocks(); ++x)
                    eq = a->second.blk[x].data() == b->second.blk[x].data();
            }
            return eq;
        };
        const std::atomic<bool> go{false};
        const std::unique_ptr<AbPrefix> whole = pager.read_ab_prefix('L', 1, std::size_t(1) << 40, go);
        REQUIRE(whole);
        CHECK(whole->n == whole->size);
        CHECK(whole->n > 16);
        const std::unique_ptr<AbPrefix> part = pager.read_ab_prefix('L', 1, whole->n / 3, go);
        REQUIRE(part);
        CHECK(part->n == whole->n / 3);
        for (const AbPrefix* pre : {whole.get(), part.get()}) {
            CAPTURE(pre->n);
            RenormBlock X = stubs;
            seal_ids(X);
            pager.load_ab('L', 1, X, pre);
            CHECK(sealed(X));
            CHECK(!X.ab_stub);
            CHECK(same_a(X));
        }
        const std::atomic<bool> stop{true};
        CHECK(!pager.read_ab_prefix('L', 1, std::size_t(1) << 40, stop));
        CHECK(!pager.read_ab_prefix('L', 7, std::size_t(1) << 40, go)); // no such spill

        // the background reader hands over the read it was started for, after the writer
        {
            AbWriter writer(pager);
            AbPrefetch ahead(pager, writer);
            ahead.start('L', 1, std::size_t(1) << 40);
            CHECK(!ahead.take('L', 2)); // another block's read stays
            const std::unique_ptr<AbPrefix> got = ahead.take('L', 1);
            REQUIRE(got);
            CHECK(got->n == whole->n);
            CHECK(std::equal(got->bytes.get(), got->bytes.get() + got->n, whole->bytes.get()));
            CHECK(!ahead.take('L', 1)); // handed over once
            ahead.start('L', 1, 64);
            ahead.cancel();
            CHECK(!ahead.take('L', 1));
            ahead.start('L', 7, std::size_t(1) << 40); // a missing spill reads nothing
            CHECK(!ahead.take('L', 7));
        }

        // a prefix of a file rewritten since is ignored: the operator the new spill lacks stays a stub
        const std::array<int, 5> gone = spill.back().first;
        spill.pop_back();
        pager.save_ab('L', 1, spill);
        RenormBlock X = stubs;
        seal_ids(X);
        pager.load_ab('L', 1, X, whole.get());
        const auto it = X.A.m.find(std::array<int, 4>{gone[1], gone[2], gone[3], gone[4]});
        REQUIRE(it != X.A.m.end());
        CHECK(it->second.shell());
        CHECK((!X.A.m.begin()->second.shell() || X.A.m.size() == 1));
        pager.remove('L', 1);
    }
    std::filesystem::remove_all(root);
}
