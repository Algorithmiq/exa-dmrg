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

// The centre site's reduced operator table: it equals the oracle's ref/dot_reduced.json entry by
// entry, its sectors are the SU(2) dot multiplets of the symmetry seam, and the one-orbital
// Hamiltonian reproduces the oracle's per-orbital H of H4 (ref/h4_reduced.json).

#include <string>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "compop/core/fcidump.hpp"
#include "compop/core/site_su2.hpp"
#include "compop/core/symmetry.hpp"
#include "su2_ref.hpp"
#include "test_support.hpp"

using namespace compop;
using Catch::Matchers::WithinAbs;

namespace {

const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);

void cmp(const char* label, const ReducedOp& op, const su2ref::Value& want) {
    CAPTURE(label);
    const su2ref::ReducedOp w = su2ref::reduced_op(want);
    CHECK(op.two_k == w.two_k);
    CHECK(op.dn == w.dn);
    CHECK(op.blocks.size() == w.blocks.size());
    for (const auto& [key, m] : op.blocks) {
        const su2ref::Sector bra{key.first.n, key.first.two_sz}, ket{key.second.n, key.second.two_sz};
        CAPTURE(bra.n, bra.two_s, ket.n, ket.two_s);
        const auto it = w.blocks.find({bra, ket});
        CHECK(it != w.blocks.end()); // the block is in the oracle
        if (it == w.blocks.end())
            continue;
        // one multiplet per single-orbital sector
        CHECK((m.rows() == 1 && m.cols() == 1));
        if (m.rows() == 1 && m.cols() == 1)
            CHECK_THAT(m(0, 0), WithinAbs(it->second[0][0], 1e-13));
    }
}

} // namespace

TEST_CASE("the site sectors are the SU(2) dot multiplets") {
    const SiteSU2& s = site_su2();
    // in the order the seam reports them
    CHECK(static_cast<int>(s.secs.size()) == su2.n_dot_states);
    for (int a = 0; a < su2.n_dot_states && a < static_cast<int>(s.secs.size()); ++a) {
        CAPTURE(a);
        CHECK(s.secs[static_cast<std::size_t>(a)].q == su2.dot_qn(a));
        CHECK(s.secs[static_cast<std::size_t>(a)].len == 1);
    }
}

TEST_CASE("the site operators equal the oracle's dot table") {
    const SiteSU2& s = site_su2();
    const su2ref::Value t = su2ref::load("dot_reduced.json");
    cmp("cre", s.cre, t["cre"]);
    cmp("des", s.des, t["des"]);
    cmp("a0", s.a0, t["a0"]);
    cmp("b0", s.b0, t["b0"]);
    cmp("b2", s.b2, t["b2"]);
}

TEST_CASE("the site table is built once and handed out by reference") {
    CHECK(&site_su2() == &site_su2());
}

TEST_CASE("the one-orbital Hamiltonians equal the oracle's of H4") {
    const su2ref::Value t = su2ref::load("h4_reduced.json");
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    const Integrals ints{&fd};
    const int p = GENERATE(0, 1, 2, 3);
    CAPTURE(p);
    cmp("h", site_su2_hamiltonian(ints.h(p, p), ints.v(p, p, p, p)), t["site"]["orbitals"][std::to_string(p)]["h"]);
}
