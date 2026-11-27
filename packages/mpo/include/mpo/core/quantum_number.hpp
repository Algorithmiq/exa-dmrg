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

#include <cstddef>
#include <functional>
#include <string>

namespace mpo {

// Which symmetry labels the renormalized bases of a run. U1 is the spin-restricted Abelian mode
// (labels (N, 2Sz)), UHF_U1 the same labels with spin-unrestricted integrals, SU2 the spin-adapted
// mode in which the second label is 2*S and one label stands for a whole multiplet. The accessors
// and every symmetry-dependent operation live in common/symmetry.hpp.
enum class SymMode { U1, UHF_U1, SU2 };

// Abelian SZ quantum number: particle number N and twice the spin projection
// (2*S_z, integer so half-integer S_z stays exact). This is the only symmetry
// used in M1. Fusion of quantum numbers is additive (an Abelian group).
struct SZ {
    int n = 0;      // particle number
    int two_sz = 0; // 2 * S_z

    constexpr SZ() = default;
    constexpr SZ(int n_, int two_sz_) : n(n_), two_sz(two_sz_) {}

    constexpr SZ operator+(const SZ& o) const { return {n + o.n, two_sz + o.two_sz}; }
    constexpr SZ operator-(const SZ& o) const { return {n - o.n, two_sz - o.two_sz}; }
    constexpr SZ operator-() const { return {-n, -two_sz}; }

    constexpr bool operator==(const SZ& o) const { return n == o.n && two_sz == o.two_sz; }
    constexpr bool operator!=(const SZ& o) const { return !(*this == o); }

    // Total order so SZ can be used as a map/set key.
    constexpr bool operator<(const SZ& o) const { return n != o.n ? n < o.n : two_sz < o.two_sz; }

    // Fermionic parity: an odd particle number flips sign on operator exchange.
    constexpr bool is_odd() const { return (n & 1) != 0; }

    std::string str() const { return "(N=" + std::to_string(n) + ", 2Sz=" + std::to_string(two_sz) + ")"; }
};

// Sign picked up when two fermionic objects of the given parities are exchanged.
constexpr int exchange_sign(bool odd_a, bool odd_b) {
    return (odd_a && odd_b) ? -1 : 1;
}

} // namespace mpo

// Hash support for use in unordered containers.
template <>
struct std::hash<mpo::SZ> {
    std::size_t operator()(const mpo::SZ& q) const noexcept {
        return (static_cast<std::size_t>(static_cast<unsigned>(q.n)) << 32) ^ static_cast<unsigned>(q.two_sz);
    }
};
