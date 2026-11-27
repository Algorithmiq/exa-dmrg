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

#include "compop/core/wigner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace compop {
namespace {

// log(n!) for n = 0 … kMaxFact, built on first use and of fixed size. The largest index a symbol reads is
// at most the sum of four of its spins (undoubled) plus one, so a DMRG bond's spins stay far inside the
// table. An index beyond it is not checked.
constexpr int kMaxFact = 4096;

const std::vector<double>& log_fact() {
    static const std::vector<double> table = [] {
        std::vector<double> t(kMaxFact + 1, 0.0);
        for (int n = 1; n <= kMaxFact; ++n)
            t[static_cast<std::size_t>(n)] = t[static_cast<std::size_t>(n - 1)] + std::log(static_cast<double>(n));
        return t;
    }();
    return table;
}

// log((x/2)!) for a doubled, non-negative, even argument. Callers check those properties first.
inline double lf2(int two_x) {
    return log_fact()[static_cast<std::size_t>(two_x / 2)];
}

// Is (x/2)! defined, i.e. is the doubled value non-negative and even?
inline bool ok2(int two_x) {
    return two_x >= 0 && (two_x & 1) == 0;
}

// log Δ(abc)² = log[(a+b-c)!(a-b+c)!(-a+b+c)!/(a+b+c+1)!], on doubled values; the caller has
// checked the triangle, so every factorial exists.
inline double log_delta_sq(int a, int b, int c) {
    return lf2(a + b - c) + lf2(a - b + c) + lf2(-a + b + c) - lf2(a + b + c + 2);
}

// Sign of (-1)^(two_x/2) for an even doubled value.
inline double phase2(int two_x) {
    return ((two_x / 2) & 1) ? -1.0 : 1.0;
}

// A memo for the two symbols whose evaluation is a sum: the plan builders ask for the same
// labels over and over. thread_local so no lock is needed; the visited label space is small.
template <int N>
double& memo_slot(const int (&args)[N], bool& hit) {
    static thread_local std::unordered_map<std::uint64_t, double> cache;
    std::uint64_t key = 0;
    for (int i = 0; i < N; ++i)
        key = (key << 7) | static_cast<std::uint64_t>(args[i]);
    auto it = cache.find(key);
    hit = it != cache.end();
    if (hit)
        return it->second;
    return cache[key];
}

// Labels wider than 7 bits cannot be packed into the memo key; such calls are evaluated directly.
template <int N>
bool memoizable(const int (&args)[N]) {
    for (int i = 0; i < N; ++i)
        if (args[i] < 0 || args[i] > 127)
            return false;
    return true;
}

double wigner_6j_eval(int j1, int j2, int j3, int j4, int j5, int j6) {
    // Racah's single-sum formula:
    //   {j1 j2 j3; j4 j5 j6} = sqrt(Δ(j1j2j3)Δ(j1j5j6)Δ(j4j2j6)Δ(j4j5j3))
    //                          · Σ_t (-1)^t (t+1)! / [ Π_i (t - a_i)! Π_j (b_j - t)! ]
    // with a = the four triads' half-sums and b = the three pair half-sums.
    const double log_pref =
        log_delta_sq(j1, j2, j3) + log_delta_sq(j1, j5, j6) + log_delta_sq(j4, j2, j6) + log_delta_sq(j4, j5, j3);
    const int a[4] = {(j1 + j2 + j3) / 2, (j1 + j5 + j6) / 2, (j4 + j2 + j6) / 2, (j4 + j5 + j3) / 2};
    const int b[3] = {(j1 + j2 + j4 + j5) / 2, (j2 + j3 + j5 + j6) / 2, (j3 + j1 + j6 + j4) / 2};
    int lo = a[0], hi = b[0];
    for (int i = 1; i < 4; ++i)
        lo = a[i] > lo ? a[i] : lo;
    for (int i = 1; i < 3; ++i)
        hi = b[i] < hi ? b[i] : hi;
    const std::vector<double>& lg = log_fact();
    // The prefactor goes into each term's exponent: separately, sqrt(pref) overflows and the sum
    // underflows long before the (order-one) result would.
    double sum = 0.0;
    for (int t = lo; t <= hi; ++t) {
        double e = 0.5 * log_pref + lg[static_cast<std::size_t>(t + 1)];
        for (int i = 0; i < 4; ++i)
            e -= lg[static_cast<std::size_t>(t - a[i])];
        for (int i = 0; i < 3; ++i)
            e -= lg[static_cast<std::size_t>(b[i] - t)];
        sum += ((t & 1) ? -1.0 : 1.0) * std::exp(e);
    }
    return sum;
}

} // namespace

double clebsch_gordan(int two_j1, int two_m1, int two_j2, int two_m2, int two_J, int two_M) {
    if (two_m1 + two_m2 != two_M)
        return 0.0;
    if (std::abs(two_m1) > two_j1 || std::abs(two_m2) > two_j2 || std::abs(two_M) > two_J)
        return 0.0;
    if (!ok2(two_j1 + two_m1) || !ok2(two_j2 + two_m2) || !ok2(two_J + two_M))
        return 0.0;
    if (!triangle(two_j1, two_j2, two_J))
        return 0.0;
    // <j1 m1; j2 m2 | J M> = sqrt( (2J+1) Δ(j1 j2 J) (J+M)!(J-M)!(j1-m1)!(j1+m1)!(j2-m2)!(j2+m2)! )
    //                        · Σ_k (-1)^k / [ k! (j1+j2-J-k)! (j1-m1-k)! (j2+m2-k)!
    //                                         (J-j2+m1+k)! (J-j1-m2+k)! ]
    const double log_pref = std::log(two_J + 1.0) + log_delta_sq(two_j1, two_j2, two_J) + lf2(two_J + two_M)
                            + lf2(two_J - two_M) + lf2(two_j1 - two_m1) + lf2(two_j1 + two_m1) + lf2(two_j2 - two_m2)
                            + lf2(two_j2 + two_m2);
    const std::vector<double>& lg = log_fact();
    double sum = 0.0;
    for (int two_k = 0; two_k <= two_j1 + two_j2 - two_J; two_k += 2) {
        const int d[6] = {two_k,
                          two_j1 + two_j2 - two_J - two_k,
                          two_j1 - two_m1 - two_k,
                          two_j2 + two_m2 - two_k,
                          two_J - two_j2 + two_m1 + two_k,
                          two_J - two_j1 - two_m2 + two_k};
        bool defined = true;
        for (int x : d)
            defined = defined && ok2(x);
        if (!defined)
            continue;
        double e = 0.5 * log_pref;
        for (int x : d)
            e -= lg[static_cast<std::size_t>(x / 2)];
        sum += phase2(two_k) * std::exp(e);
    }
    return sum;
}

bool cg_precise(int two_j1, int two_j2, int two_J, int two_M) {
    const int lo = std::min({two_j1, two_j2, two_J}), hi = std::max({two_j1, two_j2, two_J});
    if (lo <= 4 || std::abs(two_M) == two_J)
        return hi <= kCgPreciseTwoJ;
    return hi <= kCgPreciseGeneralTwoJ;
}

double wigner_6j(int two_j1, int two_j2, int two_j3, int two_j4, int two_j5, int two_j6) {
    if (!triangle(two_j1, two_j2, two_j3) || !triangle(two_j1, two_j5, two_j6) || !triangle(two_j4, two_j2, two_j6)
        || !triangle(two_j4, two_j5, two_j3))
        return 0.0;
    const int args[6] = {two_j1, two_j2, two_j3, two_j4, two_j5, two_j6};
    if (!memoizable(args))
        return wigner_6j_eval(two_j1, two_j2, two_j3, two_j4, two_j5, two_j6);
    bool hit = false;
    double& slot = memo_slot(args, hit);
    if (!hit)
        slot = wigner_6j_eval(two_j1, two_j2, two_j3, two_j4, two_j5, two_j6);
    return slot;
}

double wigner_9j(int two_a, int two_b, int two_c, int two_d, int two_e, int two_f, int two_g, int two_h, int two_i) {
    // Σ_x (-1)^(2x) (2x+1) {a b c; f i x} {d e f; b x h} {g h i; x a d}, the sum running over the
    // x that are compatible with all three 6j symbols. (-1)^(2x) is +1 for integer and -1 for
    // half-integer x, which is exactly (-1)^(doubled x).
    const int args[9] = {two_a, two_b, two_c, two_d, two_e, two_f, two_g, two_h, two_i};
    auto eval = [&] {
        int lo = std::abs(two_a - two_i);
        lo = std::max(lo, std::abs(two_d - two_h));
        lo = std::max(lo, std::abs(two_b - two_f));
        int hi = two_a + two_i;
        hi = std::min(hi, two_d + two_h);
        hi = std::min(hi, two_b + two_f);
        double total = 0.0;
        for (int x = lo; x <= hi; ++x)
            total += ((x & 1) ? -1.0 : 1.0) * (x + 1) * wigner_6j(two_a, two_b, two_c, two_f, two_i, x)
                     * wigner_6j(two_d, two_e, two_f, two_b, x, two_h)
                     * wigner_6j(two_g, two_h, two_i, x, two_a, two_d);
        return total;
    };
    if (!memoizable(args))
        return eval();
    bool hit = false;
    double& slot = memo_slot(args, hit);
    if (!hit)
        slot = eval();
    return slot;
}

} // namespace compop
