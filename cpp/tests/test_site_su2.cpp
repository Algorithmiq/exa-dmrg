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

#include <cmath>
#include <cstdio>
#include <string>

#include "compop/core/fcidump.hpp"
#include "compop/core/site_su2.hpp"
#include "compop/core/symmetry.hpp"
#include "su2_ref.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {
const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
} // namespace

namespace {

void cmp(const char* label, const ReducedOp& op, const su2ref::Value& want) {
    const su2ref::ReducedOp w = su2ref::reduced_op(want);
    CHECK(op.two_k == w.two_k);
    CHECK(op.dn == w.dn);
    CHECK(op.blocks.size() == w.blocks.size());
    for (const auto& [key, m] : op.blocks) {
        const su2ref::Sector bra{key.first.n, key.first.two_sz}, ket{key.second.n, key.second.two_sz};
        const auto it = w.blocks.find({bra, ket});
        CHECK(it != w.blocks.end());
        if (it == w.blocks.end()) {
            std::printf("  %s: block (%d,%d)<-(%d,%d) missing from the oracle\n",
                        label,
                        bra.n,
                        bra.two_s,
                        ket.n,
                        ket.two_s);
            continue;
        }
        CHECK(m.rows() == 1 && m.cols() == 1); // one multiplet per single-orbital sector
        CHECK_CLOSE(m(0, 0), it->second[0][0], 1e-13);
    }
}

} // namespace

int main(int argc, char** argv) {
    const SiteSU2& s = site_su2();

    // The sectors are the dot multiplets the seam reports in SU(2) mode, in the same order.
    CHECK(static_cast<int>(s.secs.size()) == su2.n_dot_states);
    for (int a = 0; a < su2.n_dot_states && a < static_cast<int>(s.secs.size()); ++a) {
        CHECK(s.secs[static_cast<std::size_t>(a)].q == su2.dot_qn(a));
        CHECK(s.secs[static_cast<std::size_t>(a)].len == 1);
    }

    su2ref::Value t;
    t = su2ref::load("dot_reduced.json");
    {
        cmp("cre", s.cre, t["cre"]);
        cmp("des", s.des, t["des"]);
        cmp("a0", s.a0, t["a0"]);
        cmp("b0", s.b0, t["b0"]);
        cmp("b2", s.b2, t["b2"]);
    }

    // The table is built once and handed out by reference.
    CHECK(&site_su2() == &s);

    if (argc > 1) {
        t = su2ref::load("h4_reduced.json");
        const FCIDUMP fd = read_fcidump(argv[1]);
        const Integrals ints{&fd};
        for (int p = 0; p < 4; ++p)
            cmp("h",
                site_su2_hamiltonian(ints.h(p, p), ints.v(p, p, p, p)),
                t["site"]["orbitals"][std::to_string(p)]["h"]);
    }
    return dmrg_test::summary();
}
