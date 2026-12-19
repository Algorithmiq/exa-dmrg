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

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/heff/term_list.hpp"
#include "compop/matvec/compiler.hpp"
#include "compop/matvec/psi_layout.hpp"

// The chain expansion of a symmetry: how a bond's term list becomes this rank's units and each
// unit its GEMM chains over the packed Ψ/σ layout, and the preconditioner diagonal of the bond.
// One implementation per symmetry, chosen from the run's SymmetryRules; plan building, the
// preconditioner and the U(1) reference matvec read it.

namespace compop {

struct CompH;

// Members per family unit: a family's runs or groups in slices of this many, which bounds a unit's U/V extent.
inline constexpr long kFamilySlice = 64;

// The interface of a chain expansion: this rank's units, their chains and the diagonal.
class ChainExpander {
public:
    virtual ~ChainExpander() = default;
    // The packed layout and whatever the expansion looks up in it; called once before the layout
    // or an expand is read.
    virtual void prepare() {}
    // The packed Ψ/σ layout the chains address.
    const PsiLayout& layout() const { return layout_; }
    // This rank's units, and the units of every rank.
    virtual long size() const = 0;
    virtual long total() const = 0;
    // The block operators unit u reads (identities left out), appended to out, for the operand census.
    virtual void operands(long u, std::vector<const BlockSparseOp*>& out) const = 0;
    // The chains of unit u, with U/V offsets local to the unit; called concurrently for distinct units.
    virtual void expand(long u, UnitChains& out) const = 0;
    // The cost key of unit u (COMPOP_COST_DUMP), when the units carry keys.
    virtual bool has_cost_keys() const { return false; }
    virtual int cost_key(long) const { return -1; }
    // Unit u for the distribution audit's report.
    virtual std::string describe(long u) const { return "u=" + std::to_string(u); }
    // A rough measure of unit u's expansion work, for the order the units expand in (the largest first); equal
    // when the expander has none.
    virtual double work(long) const { return 1.0; }
    // The diagonal of the bond Hamiltonian over the canonical structure (the Davidson preconditioner).
    virtual DotBlockVec diagonal() const = 0;
    // Frees the units and the layout once the device holds the plan.
    virtual void release_units() {}

protected:
    PsiLayout layout_;
};

// The Abelian expansion. A term's centre-site operators are numbers per dot-state transition
// (c1, c2) → (c1', c2'), so every term splits into its transitions — the units — with the weight
// coeff · D1(c1', c1) · D2(c2', c2), and every chain of a unit carries that weight. The plan expands
// the units in groups (those of one cost key and one row restriction): the group's units share the
// stage-1 products U = Ψ · op(O^R) with the same operator, input dot pair and input parity, and
// where several units apply one O^L into one output dot pair and R sector over common U slots,
// their weighted U slots are summed first (pre-sums), so O^L acts once.
class U1ChainExpander final : public ChainExpander {
public:
    // One dot-state-resolved term: O^L · Ψ(c1, c2) · op(O^R) → σ(c1', c2'), weight w.
    struct Unit {
        int c1, c2, c1p, c2p;    // input / output centre-site states
        double w;                // coeff · D1(c1', c1) · D2(c2', c2), with the odd-h.c. c1' parity
        const BlockSparseOp* OL; // M_L × M_L block-sparse (nullptr = identity on l)
        const BlockSparseOp* OR; // M_R × M_R block-sparse (nullptr = identity on r)
        bool hc;                 // O^L, O^R transposed; coupling parity on the output
        bool odd;                // apply the N(sys) coupling parity
        int owner;               // the rank that applies it
        int key = -1;            // cost key
        // The rows of one operator it applies (HTerm::keep_side / keep).
        signed char keep_side = -1;
        std::shared_ptr<const KeepRows> keep;
        // The rows [first, second) of sector s (len rows) it applies of its operator on `side`.
        std::pair<int, int> rows(int side, int s, int len) const {
            return KeepRows::of(keep_side == side ? keep.get() : nullptr, s, len);
        }
    };
    // Ls / Rs: the L / R block sectors the operators index (ML / MR states); target: the sector of
    // Ψ and σ.
    U1ChainExpander(const SymmetryRules& rules,
                    const SZ& target,
                    std::vector<SecRange> Ls,
                    std::vector<SecRange> Rs,
                    int ML,
                    int MR);
    // The units of a term list: every term's dot-state transitions, stable-sorted by output dot
    // pair, then grouped by owner (dist); this rank's units are its owner range. At one rank the
    // list is not regrouped and every unit is this rank's. by_key: a group holds the units of one
    // cost key (and row restriction), else those of one term. family (with by_key): the groups whose
    // units differ only in their operators and weights (the same transitions, flags, row restriction,
    // operator sharing and block patterns) form one plan unit, a family: its chains are expanded once,
    // for its first group, and every group runs them with its own operators and weights.
    void units(const TermList& terms, const Distribution& dist, bool by_key = true, bool family = false);
    // The plan units: a group, or a family of groups.
    long size() const override { return static_cast<long>(ulo_.size()) - 1; }
    long total() const override { return static_cast<long>(units_.size()); }
    // This rank's units, and unit u of them.
    long n_units() const { return hi_ - lo_; }
    const Unit& unit(long u) const { return units_[static_cast<std::size_t>(lo_ + u)]; }
    void operands(long g, std::vector<const BlockSparseOp*>& out) const override;
    // The L / R block sectors.
    const std::vector<SecRange>& Ls() const { return Ls_; }
    const std::vector<SecRange>& Rs() const { return Rs_; }
    // The packed layout and its lookup tables (the CPU matvec needs neither).
    void prepare() override;
    void release_units() override;

    void expand(long g, UnitChains& out) const override;
    // The chains of one term's units as a group of their own (the term cost); after prepare.
    void expand_term(const HTerm& t, UnitChains& out) const;
    // The chains of the units of several terms as one group, as the plan expands the terms of one
    // cost key (the term cost); after prepare.
    void expand_group(const std::vector<const HTerm*>& ts, UnitChains& out) const;
    bool has_cost_keys() const override { return true; }
    int cost_key(long u) const override { return member(group(u, 0), 0).key; }
    std::string describe(long u) const override;
    DotBlockVec diagonal() const override;

private:
    // The dot-state transitions of term q as units (appended to out).
    void make_units(const HTerm& q, std::vector<Unit>& out) const;
    // A group's chains; wred / wpre (if given) record per reduction and pre-sum the unit whose weight it
    // carries and the factor on it ({-1, 0}: a constant weight), in entry order.
    void expand_units(const std::vector<const Unit*>& us,
                      UnitChains& out,
                      std::vector<std::pair<int, double>>* wred = nullptr,
                      std::vector<std::pair<int, double>>* wpre = nullptr) const;
    // The units of group g, in group order.
    std::vector<const Unit*> group_units(long g) const;
    // What makes groups one family: their units' transitions, flags and row restriction, which units share
    // an operator, and the block patterns of the operators.
    std::vector<std::int64_t> group_signature(long g) const;
    // Member i of plan unit u (a group).
    long group(long u, long i) const { return umem_[static_cast<std::size_t>(ulo_[static_cast<std::size_t>(u)] + i)]; }
    // Unit i of group g.
    const Unit& member(long g, long i) const {
        return units_[static_cast<std::size_t>(gidx_[static_cast<std::size_t>(glo_[static_cast<std::size_t>(g)] + i)])];
    }

    const SymmetryRules& rules_;
    SZ target_;
    std::vector<SecRange> Ls_, Rs_;
    int ML_ = 0, MR_ = 0;
    std::vector<Unit> units_;
    long lo_ = 0, hi_ = 0;
    // group g: the units units_[gidx_[glo_[g]]], ..., units_[gidx_[glo_[g + 1] - 1]]
    std::vector<long> gidx_, glo_{0};
    // plan unit u: the groups umem_[ulo_[u]], ..., umem_[ulo_[u + 1] - 1] (one, or a family)
    std::vector<long> umem_, ulo_{0};
    bool prepared_ = false;
    // coff_[(cc · nL + li) · nR + rj]: the packed σ offset of a block (−1 outside the layout);
    // cohort_[cc]: the layout blocks of dot pair cc.
    struct Cb {
        int li, rj, off;
    };
    std::vector<int> coff_;
    std::vector<std::vector<Cb>> cohort_;
};

// The spin-adapted expansion. A chain's weight depends on the input and output coupled entries of
// both sides (chain_weight_su2), so the chains carry their weights on the reductions: each term
// expands into one chain per (Ψ block, effective L block, effective R block, output entry pair).
// A unit is a run of terms with one cost key (the factor products of one coupling and their
// transpose partners), so its terms share the stage-1 products U = Ψ · op(R block) and the stage-2
// GEMMs of one L block. Stage 2 runs V = op(L block) · U per source, or op(L block) · Σ w · U over the
// sources of one output entry pair (a pre-sum slot) where that takes fewer GEMMs, and the
// reductions σ(o1, o2) += ζ · V carry the weights. Both GEMM stages run with alpha 1. A term with the
// identity on the R block reads Ψ directly in stage 2, one with the identity on the L block reduces
// its stage-1 slot directly, and one with the identity on both blocks reduces Ψ through a pre-sum
// slot.
class SU2ChainExpander final : public ChainExpander {
public:
    // h: the bond's coupled bases and sectors; it must outlive the expander.
    SU2ChainExpander(const SymmetryRules& rules, const CompH& h);
    // The packed layout and its lookup tables, before the first expand.
    void prepare() override;
    // The units: the terms of the list this rank owns (dist), in list order, a unit per run of one
    // cost key (by_key), else per term. family (with by_key): the runs whose terms differ only in their
    // operators, coefficients and dot values (the same zero patterns) form one unit, a family. Its chains
    // are expanded once, over the union of the runs' block patterns, and applied to every run with that
    // run's blocks, a zero block where the run has none, and its weights, the recorded weight parts
    // contracted with the run's coefficients and dots; a family takes a run only while its zero blocks
    // stay within max_pad times the elements of its runs' own blocks. The list must outlive the expander.
    void units(const TermList& terms,
               const Distribution& dist,
               bool by_key = true,
               bool family = false,
               double max_pad = kMaxPad);
    // The zero blocks a family may run, as a share of its runs' own elements.
    static constexpr double kMaxPad = 0.1;
    // Families of key runs: the runs in unit order (mem), unit u the runs mem[lo[u], lo[u + 1]); a unit
    // of several runs with the union of their block sector pairs per operator slot (2 · term + side,
    // the first term of a shared operator; bra << 32 | ket, sorted), none for a unit of one run.
    struct Families {
        std::vector<long> mem, lo{0};
        std::vector<std::vector<std::vector<std::int64_t>>> uni;
    };
    // The families that units() forms of the runs (each the terms of one cost key, in list order).
    Families families(const std::vector<std::vector<const HTerm*>>& runs, double max_pad = kMaxPad) const;
    // The chains of a family once, for its first run rep on operators with the union patterns uni,
    // pruned and ordered; blk names each operand by its slot and union index (the operands' host
    // buffers are null). After prepare.
    void expand_family(const std::vector<const HTerm*>& rep,
                       const std::vector<std::vector<std::int64_t>>& uni,
                       UnitChains& out,
                       std::vector<std::pair<int, int>>& blk) const;
    // Every term of the list as a unit of its own.
    void units(const TermList& terms);
    long size() const override { return static_cast<long>(unit_lo_.size()) - 1; }
    long total() const override { return terms_ ? static_cast<long>(terms_->size()) : 0; }
    // This rank's key runs (as many as units without families).
    long runs() const { return static_cast<long>(run_lo_.size()) - 1; }
    // Whether a family runs a zero block.
    bool pads() const { return !zeros_.empty(); }
    void operands(long u, std::vector<const BlockSparseOp*>& out) const override;
    void expand(long u, UnitChains& out) const override;
    // The chains of one term as a unit of its own (the term cost); after prepare.
    void expand_term(const HTerm& t, UnitChains& out) const;
    // The chains of several terms as one unit, as the plan expands a run of one cost key (the term
    // cost); after prepare.
    void expand_group(const std::vector<const HTerm*>& ts, UnitChains& out) const { expand_terms(ts, out); }
    bool has_cost_keys() const override { return true; }
    int cost_key(long u) const override;
    double work(long u) const override;
    // Its cost key and class (HTerm::cost_key), its runs, the terms of a run and their operators' blocks.
    std::string describe(long u) const override;
    // Over this rank's units: above one rank a partial that the solve completes.
    DotBlockVec diagonal() const override;
    void release_units() override;

private:
    // record: keep every chain whose weight is not zero by its structure and the zero patterns of the
    // coefficients and dots (no sum cancels), and record each weight's parts (UnitChains::wpart).
    void expand_terms(const std::vector<const HTerm*>& ts, UnitChains& out, bool record = false) const;
    // The terms of key run g.
    std::vector<const HTerm*> run_terms(long g) const;

    const SymmetryRules& rules_;
    const CompH& h_;
    const TermList* terms_ = nullptr;
    std::vector<long> owned_;
    std::vector<long> run_lo_{0}; // key run g: owned_[run_lo_[g], run_lo_[g + 1])
    // unit u: the key runs mem_[unit_lo_[u], unit_lo_[u + 1]), the first the one expanded
    std::vector<long> unit_lo_{0}, mem_;
    // A unit of several runs: per operator slot of its runs (2 · term + side, the first term of a
    // shared operator) the union of the runs' block sector pairs (bra << 32 | ket, sorted); none for
    // a unit of one run.
    std::vector<std::vector<std::vector<std::int64_t>>> upat_;
    std::map<long, std::vector<double>> zeros_; // zero blocks by elements
    bool prepared_ = false;
    std::vector<int> sig_off_;                  // (o1, o2) → packed σ offset (−1 outside the layout)
    std::vector<std::vector<int>> entL_, entR_; // coupled entries by block sector, both sides
    std::vector<char> in_target_;               // (sys entry, env entry) in the target sector
};

} // namespace compop
