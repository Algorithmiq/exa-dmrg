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

// The dot-extended basis table: in U1 mode it reproduces the flat (block state, dot state) layout
// the engine indexes by hand, and in SU2 mode its coupled sectors are the multiplet counts the
// Python oracle's explicit CG coupling produces (ref/couple_m2.json, ref/couple_m3.json).

#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "compop/core/coupled.hpp"
#include "su2_ref.hpp"

using namespace compop;
using Catch::Matchers::WithinAbs;

namespace {

const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);

// A block basis with three sectors, in the sector order every renormalized basis has.
std::vector<SZ> block_labels() {
    return {SZ(0, 0), SZ(1, -1), SZ(1, -1), SZ(1, 1), SZ(2, 0), SZ(2, 0), SZ(2, 0)};
}

// Multiplet count per sector of a coupled basis.
std::map<std::pair<int, int>, int> counts(const CoupledBasis& cb) {
    std::map<std::pair<int, int>, int> out;
    for (const CoupledEntry& en : cb.e)
        out[{en.q.n, en.q.two_sz}] += en.len;
    return out;
}

// The sector ranges a coupled basis would present to the next coupling step.
std::vector<SecRange> as_secs(const CoupledBasis& cb) {
    std::vector<SecRange> secs;
    for (const CoupledEntry& en : cb.e) {
        if (!secs.empty() && secs.back().q == en.q) {
            secs.back().len += en.len;
            continue;
        }
        secs.push_back(SecRange{en.q, en.start, en.len});
    }
    return secs;
}

// The three site multiplets of one orbital, one each.
std::vector<SecRange> one_orbital() {
    return {SecRange{SZ(0, 0), 0, 1}, SecRange{SZ(1, 1), 1, 1}, SecRange{SZ(2, 0), 2, 1}};
}

} // namespace

TEST_CASE("in U(1) mode the coupled basis is the flat layout") {
    const bool sys_side = GENERATE(true, false);
    CAPTURE(sys_side);
    const std::vector<SZ> bq = block_labels();
    const int M = static_cast<int>(bq.size());

    const CoupledBasis cb = couple(u1, bq, sys_side);
    CHECK(cb.dim == 4 * M);
    CHECK(static_cast<int>(cb.e.size()) == 4 * static_cast<int>(sector_ranges(bq).size()));
    // The flat layout is the one the engine writes out by hand.
    for (int x = 0; x < M; ++x)
        for (int d = 0; d < 4; ++d) {
            CAPTURE(x, d);
            CHECK(cb.flat(x, d) == (sys_side ? x * 4 + d : d * M + x));
        }
    // Every entry covers its block sector's states at one dot state, and carries the sum label.
    const std::vector<SecRange> secs = sector_ranges(bq);
    std::vector<int> seen(static_cast<std::size_t>(cb.dim), 0);
    for (const CoupledEntry& en : cb.e) {
        CAPTURE(en.bsec, en.dot);
        CHECK(en.q == secs[static_cast<std::size_t>(en.bsec)].q + u1.dot_qn(en.dot));
        CHECK(en.len == secs[static_cast<std::size_t>(en.bsec)].len);
        for (int k = 0; k < en.len; ++k) {
            const int i = en.start + k * en.stride;
            CHECK(i == cb.flat(secs[static_cast<std::size_t>(en.bsec)].start + k, en.dot));
            ++seen[static_cast<std::size_t>(i)];
        }
    }
    for (int v : seen)
        CHECK(v == 1); // the entries tile the basis exactly once
    // of_bsec lists a sector's entries; a wavefunction block finds its entry by the sector's
    // start and the dot, and a (sector, dot, label) by the sum label only.
    for (int b = 0; b < static_cast<int>(secs.size()); ++b) {
        CAPTURE(b);
        CHECK(cb.of_bsec[static_cast<std::size_t>(b)].size() == 4u);
        for (int d = 0; d < 4; ++d) {
            CAPTURE(d);
            const int i = cb.of_bsec[static_cast<std::size_t>(b)][static_cast<std::size_t>(d)];
            const CoupledEntry& en = cb.e[static_cast<std::size_t>(i)];
            CHECK((en.bsec == b && en.dot == d && en.psi == secs[static_cast<std::size_t>(b)].start));
            CHECK(cb.at_psi(en.psi, d) == i);
            CHECK(cb.find(b, d, en.q) == i);
            CHECK(cb.find(b, d, en.q + SZ(0, 2)) == -1);
        }
    }
    CHECK(cb.at_psi(secs[1].start + 1, 0) == -1);
    // The per-state labels are what the qn builders produced before the table existed.
    const std::vector<SZ> qn = coupled_labels(cb);
    CHECK(static_cast<int>(qn.size()) == 4 * M);
    for (int x = 0; x < M; ++x)
        for (int d = 0; d < 4; ++d) {
            CAPTURE(x, d);
            CHECK(qn[static_cast<std::size_t>(cb.flat(x, d))] == bq[static_cast<std::size_t>(x)] + u1.dot_qn(d));
        }
}

TEST_CASE("in SU(2) mode the coupled sectors are the oracle's multiplet counts") {
    std::vector<SecRange> secs = one_orbital();
    int dim = 3;
    for (int m = 2; m <= 3; ++m) {
        CAPTURE(m);
        const CoupledBasis cb = couple(su2, secs, dim, /*sysSide=*/true);
        // Entries tile a contiguous basis, sector by sector, and every label is in the triangle.
        int total = 0;
        for (const CoupledEntry& en : cb.e) {
            CAPTURE(en.bsec, en.dot);
            CHECK(en.start == total);
            CHECK(en.stride == 1);
            total += en.len;
            const std::vector<SZ> allowed = su2.fuse(secs[static_cast<std::size_t>(en.bsec)].q, su2.dot_qn(en.dot));
            CHECK(std::find(allowed.begin(), allowed.end(), en.q) != allowed.end());
        }
        CHECK(total == cb.dim);
        // Sectors come out in label order.
        for (std::size_t i = 1; i < cb.e.size(); ++i)
            CHECK(!(cb.e[i].q < cb.e[i - 1].q));
        // The multiplet count per sector is the oracle's explicit CG coupling of m orbitals.
        const su2ref::Value t = su2ref::load("couple_m" + std::to_string(m) + ".json");
        const std::map<std::pair<int, int>, int> got = counts(cb);
        int checked = 0;
        for (const auto& [key, val] : t["sectors"].o()) {
            CAPTURE(key);
            const su2ref::Sector s = su2ref::sector(key);
            const auto it = got.find({s.n, s.two_s});
            CHECK(it != got.end());
            if (it != got.end())
                CHECK(it->second == val.i());
            ++checked;
        }
        CHECK(checked == static_cast<int>(got.size()));
        // and the total number of states is the Fock dimension of m orbitals
        int states = 0;
        for (const auto& [key, n] : got)
            states += n * (key.second + 1);
        CHECK(states == (1 << (2 * m)));
        secs = as_secs(cb);
        dim = cb.dim;
    }
}

TEST_CASE("in SU(2) mode an entry is found by its start and by sector dot and label") {
    // The labels are per multiplet, sector by sector; a block sector lists the entries of every
    // spin it couples to. The block of three orbitals, coupled to a fourth.
    std::vector<SecRange> secs = one_orbital();
    int dim = 3;
    for (int m = 2; m <= 3; ++m) {
        const CoupledBasis c = couple(su2, secs, dim, true);
        secs = as_secs(c);
        dim = c.dim;
    }
    const CoupledBasis cb = couple(su2, secs, dim, true);
    const std::vector<SZ> qn = coupled_labels(cb);
    CHECK(static_cast<int>(qn.size()) == cb.dim);
    std::vector<int> per_bsec(secs.size(), 0);
    for (int i = 0; i < static_cast<int>(cb.e.size()); ++i) {
        CAPTURE(i);
        const CoupledEntry& en = cb.e[static_cast<std::size_t>(i)];
        for (int k = 0; k < en.len; ++k)
            CHECK(qn[static_cast<std::size_t>(en.start + k)] == en.q);
        CHECK(en.psi == en.start);
        CHECK(cb.at_psi(en.psi, en.dot) == i);
        CHECK(cb.at_psi(en.psi, (en.dot + 1) % 3) == -1);
        CHECK(cb.find(en.bsec, en.dot, en.q) == i);
        ++per_bsec[static_cast<std::size_t>(en.bsec)];
    }
    for (std::size_t b = 0; b < secs.size(); ++b) {
        CAPTURE(b);
        CHECK(static_cast<int>(cb.of_bsec[b].size()) == per_bsec[b]);
        // the dot doublet couples a block sector of nonzero spin to two spins
        CHECK(per_bsec[b] == (secs[b].q.two_sz > 0 ? 4 : 3));
    }
}

TEST_CASE("in U(1) mode the per-GEMM scalars are one") {
    CHECK(u1.block_dot(1, 1, 0, SZ(2, 2), SZ(1, 1), 1, 0, SZ(3, 1), SZ(1, 1), true) == 1.0);
    CHECK(u1.term(2, SZ(3, 3), SZ(3, 1), SZ(2, 2), SZ(2, 0), SZ(5, 1)) == 1.0);
}

TEST_CASE("in SU(2) mode the per-GEMM scalars are the oracle's f1 and f2") {
    // a+(block) x ~a(dot) coupled to rank 0 between the doublet x doublet singlet and the
    // vacuum-like sector: the same call the oracle's f1 table pins (test_wigner covers the table).
    CHECK_THAT(su2.block_dot(1, 1, 0, SZ(2, 2), SZ(1, 1), 1, 1, SZ(3, 1), SZ(2, 0), true),
               WithinAbs(su2.f1(2, 1, 1, 1, 1, 1, 1, 0, 0), 1e-15));
    CHECK_THAT(su2.block_dot(1, 1, 0, SZ(2, 2), SZ(1, 1), 1, 1, SZ(3, 1), SZ(2, 0), false),
               WithinAbs(su2.f1(1, 1, 1, 2, 1, 1, 1, 0, 0), 1e-15));
    CHECK_THAT(su2.term(2, SZ(3, 3), SZ(3, 1), SZ(2, 2), SZ(2, 0), SZ(5, 1)),
               WithinAbs(su2.f2(3, 1, 2, 0, 1, 2), 1e-15));
    CHECK(su2.term(2, SZ(3, 3), SZ(3, 1), SZ(2, 2), SZ(2, 0), SZ(5, 1)) != 1.0);
}
