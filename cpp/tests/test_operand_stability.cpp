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
//
// Usage: test_operand_stability <fcidump>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/store/block_pager.hpp"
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
bool sealed(const RenormBlock& X) {
    std::string first;
    const int bad = verify_ids(X, &first);
    if (bad)
        std::printf("  %d operators off their identity, first %s\n", bad, first.c_str());
    return bad == 0;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_operand_stability <fcidump>\n");
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const Integrals ints{&fd};
    const int K = fd.norb;

    // --- producers stamp, every rebuild is a new instance --------------------
    RenormBlock L0 = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
    CHECK(L0.id.gen != 0 && L0.id.side == 'L' && L0.id.site == 0);
    CHECK(sealed(L0));
    const RenormBlock R0 = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1), 'R');
    CHECK(R0.id.side == 'R' && R0.id.site == K - 1 && R0.id.gen > L0.id.gen);
    const RenormBlock V = init_vacuum_block(u1, complement(K, -1, -1));
    CHECK(V.id.side == 'V' && sealed(V));
    RenormBlock L1 = grow_renorm(test_run(), L0, 1, ints, complement(K, 0, 1), DenseMatrix());
    CHECK(L1.id.gen > V.id.gen && L1.id.side == 'L' && L1.id.site == 1 && sealed(L1));
    const RenormBlock L1b = grow_renorm(test_run(), L0, 1, ints, complement(K, 0, 1), DenseMatrix());
    CHECK(L1b.id.gen != L1.id.gen); // a rebuild of the slot
    CHECK(L1.cre[1][0].id.get() == make_op_id(L1.id, Fam::Cre, kViewPlain, 1, 0));
    CHECK(L1.des[1][1].id.get() == make_op_id(L1.id, Fam::Cre, kViewAdj, 1, 1));
    CHECK(L1.H.id.get() == make_op_id(L1.id, Fam::H, kViewPlain));
    CHECK(L1.A.m.begin()->second.id.get().fam == Fam::A && L1.S.m.begin()->second.id.get().fam == Fam::S);

    // --- truncation: a new instance, the lossless one is the same block -----
    DenseMatrix C(L1.dim(), 4, 0.0);
    for (int m = 0; m < 4; ++m)
        C(m, m) = 1.0;
    const RenormBlock T = truncate_block(u1, L1, C);
    CHECK(T.id.gen > L1b.id.gen && T.id.side == 'L' && T.id.site == 1 && sealed(T));
    const RenormBlock same = truncate_block(u1, L1, DenseMatrix());
    CHECK(same.id == L1.id && sealed(same));

    // --- moves keep, copies are anonymous until stamped or set ----------------
    {
        BlockSparseOp a = L1.cre[0][0];
        CHECK(!a.id.named());
        a.id.set(L1.cre[0][0].id.get());
        CHECK(a.id.get() == L1.cre[0][0].id.get());
        BlockSparseOp b = std::move(a);
        CHECK(b.id.get() == L1.cre[0][0].id.get() && !a.id.named());
        BlockSparseOp c;
        c = b;
        CHECK(!c.id.named());
        RenormBlock moved = std::move(L1);
        CHECK(moved.id.gen < L1b.id.gen && sealed(moved));
        RenormBlock copy = moved;
        CHECK(copy.id == moved.id && !copy.cre[0][0].id.named());
        seal_ids(copy);
        CHECK(sealed(copy) && copy.cre[0][0].id.get() == moved.cre[0][0].id.get());
        L1 = std::move(moved);
    }

    // --- stubs are the same operator -----------------------------------------
    {
        BlockSparseOp op = L1.B.m.begin()->second;
        op.id.set(L1.B.m.begin()->second.id.get());
        const OperandId x0 = operand_id(op, 0);
        const BlockSparseOp st = bs_stub_of(op, StubWhy::Offloaded);
        CHECK(st.shell() && st.why == StubWhy::Offloaded && st.host_form() == HostForm::Diag);
        CHECK(operand_id(st, 0) == x0);
        bs_to_stub(op, StubWhy::Foreign);
        CHECK(op.shell() && op.why == StubWhy::Foreign && operand_id(op, 0) == x0);
        const BlockSparseOp tr = bs_transpose(op);
        CHECK(!tr.id.named() && tr.why == StubWhy::Foreign);
    }

    // --- the pager: block files and the A/B spill keep the identities --------
    {
        const std::string root = (std::filesystem::temp_directory_path() / "compop_t2").string();
        std::filesystem::create_directories(root);
        {
            BlockPager pager(root, SymMode::U1);
            pager.save('L', 1, L1);
            RenormBlock back = pager.load('L', 1);
            CHECK(back.id == L1.id && sealed(back));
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
            CHECK(sealed(S) && !S.A.m.begin()->second.shell());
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
            CHECK(whole && whole->n == whole->size && whole->n > 16);
            const std::unique_ptr<AbPrefix> part = pager.read_ab_prefix('L', 1, whole->n / 3, go);
            CHECK(part && part->n == whole->n / 3);
            for (const AbPrefix* pre : {whole.get(), part.get()}) {
                RenormBlock X = stubs;
                seal_ids(X);
                pager.load_ab('L', 1, X, pre);
                CHECK(sealed(X) && !X.ab_stub && same_a(X));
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
                CHECK(got && got->n == whole->n
                      && std::equal(got->bytes.get(), got->bytes.get() + got->n, whole->bytes.get()));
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
            CHECK(it != X.A.m.end() && it->second.shell());
            CHECK(!X.A.m.begin()->second.shell() || X.A.m.size() == 1);
            pager.remove('L', 1);
        }
        std::filesystem::remove_all(root);
    }

    return dmrg_test::summary();
}
