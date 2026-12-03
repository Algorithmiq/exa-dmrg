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

// Stable operand identities: family codes, block generations, operand ids and their hash.

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_set>

#include <catch2/catch_test_macros.hpp>

#include "compop/core/operand_id.hpp"

using namespace compop;

TEST_CASE("the family codes follow the plan's order") {
    CHECK(fam_code(Fam::Cre) == 0);
    CHECK(fam_code(Fam::A) == 1);
    CHECK(fam_code(Fam::B) == 2);
    CHECK(fam_code(Fam::S) == 3);
    CHECK(fam_code(Fam::P) == 4);
    CHECK(fam_code(Fam::Q) == 5);
    CHECK(fam_code(Fam::H) == 6);
    CHECK(fam_code(Fam::IX) == 7);
    CHECK(fam_code(Fam::PX) == 8);
    CHECK(fam_code(Fam::Iso) == 9);
    CHECK(fam_code(Fam::Psi) == 10);
}

TEST_CASE("block generations are issued in order and never reused") {
    const std::uint32_t g0 = last_block_gen();
    const BlockId a = issue_block_id('L', 3);
    const BlockId b = issue_block_id('R', 7);
    CHECK(a.gen == g0 + 1);
    CHECK(b.gen == g0 + 2);
    CHECK(last_block_gen() == g0 + 2);
    CHECK(a.side == 'L');
    CHECK(a.site == 3);
    CHECK(b.side == 'R');
    CHECK(b.site == 7);
    CHECK(a != b);
    CHECK(a == a);
    CHECK(BlockId{}.gen == 0);
}

TEST_CASE("operator and operand ids tell instances views and positions apart") {
    const BlockId a = issue_block_id('L', 3);
    const BlockId b = issue_block_id('R', 7);
    const OpId cre = make_op_id(a, Fam::Cre, kViewPlain, 4, 1);
    const OpId des = make_op_id(a, Fam::Cre, kViewAdj, 4, 1);
    const OpId anon;
    CHECK(cre.named());
    CHECK(!anon.named());
    CHECK(cre != des);
    CHECK(make_op_id(b, Fam::Cre, kViewPlain, 4, 1) != cre); // another instance
    const OperandId x = make_operand_id(cre, 2, 5);
    const OperandId y = make_operand_id(cre, 5, 2);
    CHECK(x.named());
    CHECK(x != y);
    CHECK(x == make_operand_id(cre, 2, 5));
    CHECK(x.bra == 2);
    CHECK(x.ket == 5);
    CHECK(!make_operand_id(anon, 0, 0).named());
}

TEST_CASE("distinct operand ids of one operator hash to distinct buckets") {
    const BlockId a = issue_block_id('L', 3);
    const OpId cre = make_op_id(a, Fam::Cre, kViewPlain, 4, 1);
    const OpId des = make_op_id(a, Fam::Cre, kViewAdj, 4, 1);
    const OperandId x = make_operand_id(cre, 2, 5);
    const OperandId y = make_operand_id(cre, 5, 2);
    std::unordered_set<OperandId, OperandIdHash> set;
    for (int i = 0; i < 20; ++i)
        for (int j = 0; j < 20; ++j)
            set.insert(make_operand_id(cre, i, j));
    set.insert(make_operand_id(des, 2, 5));
    CHECK(set.size() == 401);
    CHECK(set.count(x) == 1);
    CHECK(set.count(make_operand_id(des, 2, 5)) == 1);
    CHECK(set.count(make_operand_id(des, 5, 2)) == 0);
    CHECK(OperandIdHash{}(x) != OperandIdHash{}(y));
}

TEST_CASE("an index out of the range of an id throws") {
    CHECK_THROWS_AS(make_op_id(BlockId{}, Fam::A, kViewPlain, 40000), std::runtime_error);
    CHECK_THROWS_AS(make_operand_id(OpId{}, -1, 0), std::runtime_error);
    CHECK_THROWS_AS(make_operand_id(OpId{}, 0, 70000), std::runtime_error);
}

TEST_CASE("an operand id prints its family and view") {
    const OpId des = make_op_id(issue_block_id('L', 3), Fam::Cre, kViewAdj, 4, 1);
    CHECK(to_string(make_operand_id(des, 2, 5)).find("cre+") != std::string::npos);
    CHECK(std::string(fam_name(Fam::Iso)) == "Iso");
}
