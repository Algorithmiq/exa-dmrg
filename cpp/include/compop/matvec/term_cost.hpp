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

#include <array>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/heff/term_list.hpp"

// The GEMM flops of terms over a bond's packed Ψ layout, counted as the plan runs their chains (the
// symmetry's chain expander, then prune_chains and order_chains): the structural cost the S split
// places parts by. Only the block lists (bra, ket) of the operators are read, so shape-only operators
// can be costed too.

namespace compop {

struct CompH;
struct SymmetryRules;

class U1TermCost {
public:
    U1TermCost(const SZ& target, const std::vector<SecRange>& Ls, const std::vector<SecRange>& Rs);
    // The flops of term t over all of its dot-state transitions: the sum of 2·m·n·k of the GEMMs
    // the plan runs for it.
    double flops(const HTerm& t) const;
    // The flops of t whose O^L (s_left) or O^R is a comp-S factor, added to rows[the row sector of
    // the S block each GEMM serves]; rows has one entry per sector of that side. moved adds that
    // many flops for every element a GEMM reads or writes (and its output's reduction) and each that
    // many for every GEMM, a cost that weighs the small GEMMs by their traffic and their count.
    void s_rows(const HTerm& t, bool s_left, std::vector<double>& rows, double moved = 0.0, double each = 0.0) const;

private:
    template <class Visit>
    void walk(const HTerm& t, Visit&& visit) const;

    std::vector<SecRange> Ls_, Rs_;
    int nL_ = 0, nR_ = 0;
    // cohort_[cc]: the (L sector, R sector) of every Ψ block of dot pair cc, in layout order;
    // sigma_[(cc · nL + l) · nR + r]: σ has the block (l, r) of dot pair cc.
    std::vector<std::vector<std::array<int, 2>>> cohort_;
    std::vector<char> sigma_;
};

// The same for SU(2) terms (SU2ChainExpander): a chain exists where its recoupling weight is nonzero.
class SU2TermCost {
public:
    // h: the bond's coupled bases, sectors and target (its terms are not read); it must outlive the
    // cost.
    SU2TermCost(const SymmetryRules& rules, const CompH& h);
    double flops(const HTerm& t) const;
    void s_rows(const HTerm& t, bool s_left, std::vector<double>& rows) const;

private:
    template <class Visit>
    void walk(const HTerm& t, Visit&& visit) const;

    const SymmetryRules& rules_;
    const CompH& h_;
    // psi_[x]: the Ψ blocks (sys entry, env entry) whose sys entry lies on L sector x
    std::vector<std::vector<std::array<int, 2>>> psi_;
    // The coupled entries by block sector, both sides.
    std::vector<std::vector<int>> entL_, entR_;
    // (sys entry, env entry) in the target sector.
    std::vector<char> in_target_;
};

} // namespace compop
