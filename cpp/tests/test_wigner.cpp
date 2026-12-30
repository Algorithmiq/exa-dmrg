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

// The C++ Wigner symbols and the recoupling scalars reproduce the oracle's exact-rational values
// (tests/data/su2_ref/*.json, cross-checked against sympy): 2000 sampled CG/6j/9j arguments, and
// EVERY nonzero entry of the four recoupling tables and of the adjoint factor.

#include <cmath>
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "compop/core/symmetry.hpp"
#include "compop/core/wigner.hpp"
#include "su2_ref.hpp"

using namespace compop;
using Catch::Matchers::WithinAbs;

namespace {

const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);

// The largest deviation from the oracle over the rows compared.
struct Deviation {
    double worst = 0.0;
    int rows = 0;

    void add(double got, double want) {
        ++rows;
        worst = std::fmax(worst, std::fabs(got - want));
    }
};

} // namespace

TEST_CASE("the Clebsch-Gordan coefficients are normalized") {
    // sum over m1 m2 of <j1 m1; j2 m2|J M>^2 = 1
    for (int j1 = 0; j1 <= 5; ++j1)
        for (int j2 = 0; j2 <= 5; ++j2)
            for (int J = std::abs(j1 - j2); J <= j1 + j2; J += 2)
                for (int M = -J; M <= J; M += 2) {
                    CAPTURE(j1, j2, J, M);
                    double s = 0.0;
                    for (int m1 = -j1; m1 <= j1; m1 += 2)
                        for (int m2 = -j2; m2 <= j2; m2 += 2) {
                            const double c = clebsch_gordan(j1, m1, j2, m2, J, M);
                            s += c * c;
                        }
                    CHECK_THAT(s, WithinAbs(1.0, 1e-12));
                }
}

TEST_CASE("the Clebsch-Gordan coefficients follow the Condon-Shortley phase") {
    // <j1 j1; j2 (J-j1)|J J> > 0
    for (int j1 = 1; j1 <= 6; ++j1)
        for (int j2 = 1; j2 <= 6; ++j2)
            for (int J = std::abs(j1 - j2); J <= j1 + j2; J += 2) {
                CAPTURE(j1, j2, J);
                CHECK(clebsch_gordan(j1, j1, j2, J - j1, J, J) > 0.0);
            }
}

TEST_CASE("the 6j symbols have the column symmetry and the closed form with a zero") {
    // {a b c; 0 c b} = (-1)^(a+b+c) / sqrt((2b+1)(2c+1))
    for (int a = 0; a <= 6; ++a)
        for (int b = 0; b <= 6; ++b)
            for (int c = std::abs(a - b); c <= a + b; c += 2) {
                CAPTURE(a, b, c);
                CHECK_THAT(wigner_6j(a, b, c, 0, c, b),
                           WithinAbs((((a + b + c) / 2) & 1 ? -1.0 : 1.0) / std::sqrt((b + 1.0) * (c + 1.0)), 1e-12));
                CHECK_THAT(wigner_6j(a, b, c, 3, 2, 1), WithinAbs(wigner_6j(b, a, c, 2, 3, 1), 1e-12));
            }
}

TEST_CASE("a 9j symbol with a zero entry collapses to a 6j") {
    // The zero forces j3 = j6 and j7 = j8:
    //   {j1 j2 j3; j4 j5 j3; j7 j7 0} = (-1)^(j2+j3+j4+j7) 6j{j1 j2 j3; j5 j4 j7}
    //                                   / sqrt((2j3+1)(2j7+1)).
    for (int j1 = 0; j1 <= 4; ++j1)
        for (int j2 = 0; j2 <= 4; ++j2)
            for (int j3 = std::abs(j1 - j2); j3 <= j1 + j2; j3 += 2)
                for (int j4 = 0; j4 <= 4; ++j4)
                    for (int j5 = 0; j5 <= 4; ++j5) {
                        if (!triangle(j4, j5, j3))
                            continue;
                        for (int j7 = 0; j7 <= 4; ++j7) {
                            if (!triangle(j1, j4, j7) || !triangle(j2, j5, j7))
                                continue;
                            CAPTURE(j1, j2, j3, j4, j5, j7);
                            CHECK_THAT(
                                wigner_9j(j1, j2, j3, j4, j5, j3, j7, j7, 0),
                                WithinAbs((((j2 + j3 + j4 + j7) / 2) & 1 ? -1.0 : 1.0)
                                              * wigner_6j(j1, j2, j3, j5, j4, j7) / std::sqrt((j3 + 1.0) * (j7 + 1.0)),
                                          1e-12));
                        }
                    }
}

TEST_CASE("the symbols are zero outside the selection rules") {
    // unfiltered arguments allowed
    CHECK(clebsch_gordan(1, 1, 1, 1, 1, 2) == 0.0);
    CHECK(clebsch_gordan(1, 1, 1, 1, 4, 2) == 0.0);
    CHECK(clebsch_gordan(2, 4, 2, 0, 2, 4) == 0.0);
    CHECK(wigner_6j(1, 1, 1, 1, 1, 1) == 0.0);
    CHECK(wigner_9j(1, 1, 1, 1, 1, 1, 1, 1, 1) == 0.0);
}

TEST_CASE("coupling to spin zero is the identity") {
    // <0 0; j m | j m> = 1
    for (int j = 0; j <= 6; ++j)
        for (int m = -j; m <= j; m += 2) {
            CAPTURE(j, m);
            CHECK_THAT(clebsch_gordan(0, 0, j, m, j, m), WithinAbs(1.0, 1e-14));
        }
}

TEST_CASE("the symbols equal the oracle's exact values") {
    const su2ref::Value t = su2ref::load("wigner.json");
    Deviation d;
    for (const su2ref::Value& r : t["cg"].a())
        d.add(clebsch_gordan(r[0].i(), r[1].i(), r[2].i(), r[3].i(), r[4].i(), r[5].i()), r[6].d());
    for (const su2ref::Value& r : t["six_j"].a())
        d.add(wigner_6j(r[0].i(), r[1].i(), r[2].i(), r[3].i(), r[4].i(), r[5].i()), r[6].d());
    for (const su2ref::Value& r : t["nine_j"].a())
        d.add(wigner_9j(r[0].i(), r[1].i(), r[2].i(), r[3].i(), r[4].i(), r[5].i(), r[6].i(), r[7].i(), r[8].i()),
              r[9].d());
    CAPTURE(d.rows, d.worst);
    CHECK(d.rows > 1900);
    CHECK(d.worst < 1e-13);
}

TEST_CASE("the recoupling scalars equal the oracle's exact values") {
    Deviation d;
    su2ref::Value t = su2ref::load("f1.json");
    CHECK(t.size() > 0);
    for (const su2ref::Value& r : t.a())
        d.add(su2.f1(r[0].i(), r[1].i(), r[2].i(), r[3].i(), r[4].i(), r[5].i(), r[6].i(), r[7].i(), r[8].i()),
              r[9].d());
    t = su2ref::load("f2.json");
    CHECK(t.size() > 0);
    for (const su2ref::Value& r : t.a())
        d.add(su2.f2(r[0].i(), r[1].i(), r[2].i(), r[3].i(), r[4].i(), r[5].i()), r[6].d());
    t = su2ref::load("f3.json");
    CHECK(t.size() > 0);
    for (const su2ref::Value& r : t.a())
        d.add(su2.f3(r[0].i(), r[1].i(), r[2].i(), r[3].i(), r[4].i(), r[5].i()), r[6].d());
    t = su2ref::load("f4.json");
    CHECK(t.size() > 0);
    for (const su2ref::Value& r : t.a())
        d.add(su2.f4(r[0].i(), r[1].i(), r[2].i(), r[3].i(), r[4].i(), r[5].i()), r[6].d());
    t = su2ref::load("c_adj.json");
    CHECK(t.size() > 0);
    for (const su2ref::Value& r : t.a())
        d.add(su2.c_adj(r[0].i(), r[1].i(), r[2].i()), r[3].d());
    CAPTURE(d.rows, d.worst);
    CHECK(d.worst < 1e-13);
}

TEST_CASE("f1 keeps its accuracy at large block spins") {
    // Block spins of 2S ~ 60 with a small dot spin and small ranks: the shape the engine asks for.
    // The 9j's inner sum stays short there, so full accuracy survives.
    const su2ref::Value t = su2ref::load("f1_large.json");
    Deviation d;
    for (const su2ref::Value& r : t.a())
        d.add(su2.f1(r[0].i(), r[1].i(), r[2].i(), r[3].i(), r[4].i(), r[5].i(), r[6].i(), r[7].i(), r[8].i()),
              r[9].d());
    CAPTURE(d.rows, d.worst);
    CHECK(d.rows > 0);
    CHECK(d.worst < 1e-13);
}

TEST_CASE("in U(1) mode the recoupling scalars are one") {
    // whatever the labels
    CHECK(u1.f1(2, 1, 1, 1, 2, 1, 3, 3, 2) == 1.0);
    CHECK(u1.f2(2, 1, 1, 2, 3, 1) == 1.0);
    CHECK(u1.f3(2, 1, 1, 2, 3, 1) == 1.0);
    CHECK(u1.f4(2, 1, 1, 2, 3, 1) == 1.0);
    CHECK(u1.c_adj(2, 1, 1) == 1.0);
}
