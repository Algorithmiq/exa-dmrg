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

// The cross terms of a bond that both symmetries emit alike, enumerated from the rules: the S
// couplings and the two-index family. Each builder resolves the factors of a key on its own halves
// and makes the terms. Private to cpp/src/compop.
#pragma once

#include <array>
#include <vector>

#include "compop/core/operand_id.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {

// The S couplings: a†_i(sys) · S_i(env) for every orbital i of the sys half, then S_i(sys) · a†_i(env)
// for every orbital of the env half, each per one-index channel s, with the sign
// SymmetryRules::s_env_sign on the second family. emit(sys_cre, i, s, sign).
template <class Emit>
void emit_s_terms(const SymmetryRules& rules,
                  const std::vector<int>& sys_orbs,
                  const std::vector<int>& env_orbs,
                  Emit&& emit) {
    const int nc = n_one_channels(rules);
    for (int i : sys_orbs)
        for (int s = 0; s < nc; ++s)
            emit(true, i, s, 1.0);
    const double sign = rules.s_env_sign();
    for (int i : env_orbs)
        for (int s = 0; s < nc; ++s)
            emit(false, i, s, sign);
}

// The two-index family over the orbitals of the normal half (the shorter one): for every canonical
// store key (i, j, channels), in the order i, j, channels, the A·P term where it exists and the B·Q
// term, with the multiplicities and transposes of SymmetryRules::pair_terms, owned by the key's
// pair owner. emit(key, fam, mult, with_hc, owner, mi, mj): fam is Fam::A for A·P and Fam::B for B·Q;
// the caller takes the normal factor of the key on the normal half and the complementary one on
// the other.
template <class Emit>
void emit_pair_terms(const SymmetryRules& rules, const std::vector<int>& orbs, const Distribution& dist, Emit&& emit) {
    const std::vector<std::array<int, 2>> chans = pair_channels(rules);
    for (int i : orbs)
        for (int j : orbs)
            for (const std::array<int, 2>& c : chans) {
                const int mi = rules.pair_site(i, c[0]), mj = rules.pair_site(j, c[1]);
                if (mi > mj)
                    continue;
                const std::array<int, 4> key{i, j, c[0], c[1]};
                const int owner = dist.pair_key_owner(key);
                const PairTerms pt = rules.pair_terms(mi, mj, c[0]);
                if (pt.a)
                    emit(key, Fam::A, pt.a_mult, true, owner, mi, mj);
                emit(key, Fam::B, pt.b_mult, pt.b_hc, owner, mi, mj);
            }
}

} // namespace compop
