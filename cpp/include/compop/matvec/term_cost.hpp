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
#include <memory>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/heff/term_list.hpp"

// The GEMM flops of terms over a bond's packed Ψ layout, counted as the plan runs their chains (the
// symmetry's chain expander, then prune_chains and order_chains): the structural cost the S split
// places parts by. Only the block lists (bra, ket) of the operators are read, so shape-only operators
// can be costed too.

namespace compop {

class SU2ChainExpander;
class U1ChainExpander;

struct CompH;
struct SymmetryRules;

class U1TermCost {
public:
    U1TermCost(const SZ& target, const std::vector<SecRange>& Ls, const std::vector<SecRange>& Rs);
    ~U1TermCost();
    // The flops of term t over all of its dot-state transitions: the sum of 2·m·n·k of the GEMMs
    // the plan runs for it as a group of its own.
    double flops(const HTerm& t) const;
    // The flops of terms that the plan expands as one group (those of one cost key and one row
    // restriction): their shared stage-1 products and pre-sums counted once.
    double flops(const std::vector<const HTerm*>& group) const;
    // The flops of a term list as the plan expands it: by_key in groups of one cost key and one row
    // restriction (U1ChainExpander::units), else term by term.
    double load(const std::vector<const HTerm*>& terms, bool by_key) const;
    // The flops of t whose O^L (s_left) or O^R is a comp-S factor, added to rows[the row sector of
    // the S block each GEMM serves]; rows has one entry per sector of that side. moved adds that
    // many flops for every element a GEMM reads or writes (and its output's reduction) and each that
    // many for every GEMM, a cost that weighs the small GEMMs by their traffic and their count.
    void s_rows(const HTerm& t, bool s_left, std::vector<double>& rows, double moved = 0.0, double each = 0.0) const;
    // The same for terms over one comp-S key that the plan expands as one group.
    void s_rows(const std::vector<const HTerm*>& group,
                bool s_left,
                std::vector<double>& rows,
                double moved = 0.0,
                double each = 0.0) const;

private:
    std::unique_ptr<U1ChainExpander> ex_;
};

// The same for SU(2) terms: the chains the SU(2) expander runs for the term as a unit of its own.
class SU2TermCost {
public:
    // h: the bond's coupled bases, sectors and target (its terms are not read); it must outlive the
    // cost. family: the plan forms families of runs (SU2ChainExpander::units).
    SU2TermCost(const SymmetryRules& rules, const CompH& h, bool family = false);
    ~SU2TermCost();
    double flops(const HTerm& t) const;
    // Several terms as one unit (a run of one cost key), and a term list in the plan's units (by_key:
    // runs of one cost key, with family their families, else term by term).
    double flops(const std::vector<const HTerm*>& group) const;
    double load(const std::vector<const HTerm*>& terms, bool by_key) const;
    void s_rows(const HTerm& t, bool s_left, std::vector<double>& rows) const;
    void s_rows(const std::vector<const HTerm*>& group, bool s_left, std::vector<double>& rows) const;

private:
    std::unique_ptr<SU2ChainExpander> ex_;
    bool family_ = false;
};

} // namespace compop
