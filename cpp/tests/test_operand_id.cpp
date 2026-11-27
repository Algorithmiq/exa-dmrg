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

#include <stdexcept>
#include <unordered_set>

#include "compop/core/operand_id.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {
bool throws(void (*f)()) {
    try {
        f();
    }
    catch (const std::runtime_error&) {
        return true;
    }
    return false;
}
} // namespace

int main() {
    // --- family codes: the plan's order --------------------------------------
    CHECK(fam_code(Fam::Cre) == 0 && fam_code(Fam::A) == 1 && fam_code(Fam::B) == 2 && fam_code(Fam::S) == 3);
    CHECK(fam_code(Fam::P) == 4 && fam_code(Fam::Q) == 5 && fam_code(Fam::H) == 6);
    CHECK(fam_code(Fam::IX) == 7 && fam_code(Fam::PX) == 8 && fam_code(Fam::Iso) == 9 && fam_code(Fam::Psi) == 10);

    // --- block generations: issued in order, never reused ---------------------
    const std::uint32_t g0 = last_block_gen();
    const BlockId a = issue_block_id('L', 3);
    const BlockId b = issue_block_id('R', 7);
    CHECK(a.gen == g0 + 1 && b.gen == g0 + 2 && last_block_gen() == g0 + 2);
    CHECK(a.side == 'L' && a.site == 3 && b.side == 'R' && b.site == 7);
    CHECK(a != b && a == a);
    CHECK(BlockId{}.gen == 0);

    // --- operator and operand ids --------------------------------------------
    const OpId cre = make_op_id(a, Fam::Cre, kViewPlain, 4, 1);
    const OpId des = make_op_id(a, Fam::Cre, kViewAdj, 4, 1);
    const OpId anon;
    CHECK(cre.named() && !anon.named());
    CHECK(cre != des);
    CHECK(make_op_id(b, Fam::Cre, kViewPlain, 4, 1) != cre); // another instance
    const OperandId x = make_operand_id(cre, 2, 5);
    const OperandId y = make_operand_id(cre, 5, 2);
    CHECK(x.named() && x != y && x == make_operand_id(cre, 2, 5));
    CHECK(x.bra == 2 && x.ket == 5);
    CHECK(!make_operand_id(anon, 0, 0).named());

    // --- hashing: distinct ids of one operator land in distinct buckets -------
    std::unordered_set<OperandId, OperandIdHash> set;
    for (int i = 0; i < 20; ++i)
        for (int j = 0; j < 20; ++j)
            set.insert(make_operand_id(cre, i, j));
    set.insert(make_operand_id(des, 2, 5));
    CHECK(set.size() == 401);
    CHECK(set.count(x) == 1 && set.count(make_operand_id(des, 2, 5)) == 1
          && set.count(make_operand_id(des, 5, 2)) == 0);
    CHECK(OperandIdHash{}(x) != OperandIdHash{}(y));

    // --- range checks ---------------------------------------------------------
    CHECK(throws([] { (void)make_op_id(BlockId{}, Fam::A, kViewPlain, 40000); }));
    CHECK(throws([] { (void)make_operand_id(OpId{}, -1, 0); }));
    CHECK(throws([] { (void)make_operand_id(OpId{}, 0, 70000); }));

    // --- diagnostics ----------------------------------------------------------
    CHECK(to_string(make_operand_id(des, 2, 5)).find("cre+") != std::string::npos);
    CHECK(std::string(fam_name(Fam::Iso)) == "Iso");

    return dmrg_test::summary();
}
