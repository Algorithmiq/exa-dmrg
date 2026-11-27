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

#pragma once

namespace compop {

// Clebsch-Gordan coefficients and Wigner 6j/9j symbols on doubled angular momenta: every
// argument is 2j or 2m as an int, so half-integer spins stay exact. Condon-Shortley phase
// convention (the one every quantum-chemistry and DMRG code uses):
//   <j1 j1; j2 (J-j1) | J J>  >  0.
//
// The Racah closed forms are evaluated through a table of log-factorials, so each term of the
// alternating sum carries full relative accuracy and the only error left is the cancellation
// between terms. The reference values in tests/data/su2_ref (exact rational arithmetic,
// cross-checked against sympy) are the gate. What that cancellation costs, measured:
//   * 6j: machine precision at every label size.
//   * 9j: machine precision as long as some entries are small, which is the only shape the
//     engine asks for (a dot spin and a rank of at most 1 sit in every 9j it evaluates, so the
//     inner sum is a handful of terms). Nine large entries would lose digits.
//   * CG: machine precision up to 2j ~ 40, then degrading; unusable beyond 2j ~ 80 — unless a spin
//     is small or the projection stretched, see cg_precise. The spin-adapted engine itself needs
//     it only where the labels are single digits; the uncoupling to the Abelian labels reaches
//     renormalized bonds and checks cg_precise.
//
// All three return exactly 0.0 when the arguments violate a triangle, a projection bound or the
// integrality of a sum, so callers may pass unfiltered label combinations.

// |a - b| <= c <= a + b with a + b + c integer, on doubled values.
constexpr bool triangle(int two_a, int two_b, int two_c) {
    const int d = two_a > two_b ? two_a - two_b : two_b - two_a;
    return d <= two_c && two_c <= two_a + two_b && ((two_a + two_b + two_c) & 1) == 0;
}

// <j1 m1; j2 m2 | J M> — all six arguments doubled.
double clebsch_gordan(int two_j1, int two_m1, int two_j2, int two_m2, int two_J, int two_M);

// Where clebsch_gordan keeps an absolute accuracy of about 1e-13 (gated against exact rational
// values): when one of the three spins is at most 1 (2j <= 2) or of rank 2 (2j = 4), or the
// projection is stretched (|M| = J), the alternating sum has few terms or none that cancel, and
// the other spins may reach 2j = 160; otherwise up to 2j = 20.
constexpr int kCgPreciseTwoJ = 160;
constexpr int kCgPreciseGeneralTwoJ = 20;
bool cg_precise(int two_j1, int two_j2, int two_J, int two_M);

// {j1 j2 j3; j4 j5 j6} and {a b c; d e f; g h i}, all arguments doubled.
double wigner_6j(int two_j1, int two_j2, int two_j3, int two_j4, int two_j5, int two_j6);
double wigner_9j(int two_a, int two_b, int two_c, int two_d, int two_e, int two_f, int two_g, int two_h, int two_i);

} // namespace compop
