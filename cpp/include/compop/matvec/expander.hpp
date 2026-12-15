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
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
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

// The preconditioner diagonal of a bond, evaluated over ranges of its packed layout on demand: this
// rank's diagonal units (dot transitions c → c of operators with a diagonal block) with copies of
// their operators' diagonals, so it outlives the units the executor build releases. Its values are
// the packed ChainExpander::diagonal bit for bit, and it holds O(operators × block dimension)
// doubles instead of the whole vector.
class DiagonalPlan {
public:
    // A unit: its weight, the diagonals of its L and R operator (indices into diag), and the rows
    // of the operator on `side` it applies (keep, nullptr: all of them).
    struct Unit {
        double w = 0.0;
        int dl = 0, dr = 0;
        int side = -1;
        std::shared_ptr<const KeepRows> keep;
    };
    PsiLayout layout;
    std::vector<SecRange> Ls, Rs;
    std::array<std::vector<Unit>, 16> units; // per dot pair, in unit order
    std::vector<std::vector<double>> diag;   // the operator diagonals the units read
    // This rank's partial diagonal over the packed range [lo, hi) of whole blocks into out (hi − lo
    // doubles).
    void eval(long lo, long hi, double* out) const;
    // The whole packed diagonal (the host path).
    std::vector<double> whole() const;
};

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
    // The block operators unit u reads (nullptr: the identity), for the operand census.
    virtual void operands(long u, const BlockSparseOp*& L, const BlockSparseOp*& R) const = 0;
    // The chains of unit u, with U/V offsets local to the unit; called concurrently for distinct units.
    virtual void expand(long u, UnitChains& out) const = 0;
    // The chains of unit u that write σ inside the output window w of a windowed plan.
    virtual void expand_window(long u, const VecWindows::Win& w, UnitChains& out) const {
        expand(u, out);
        window_chains(out, w.lo, w.hi);
    }
    // The cost key of unit u (COMPOP_COST_DUMP), when the units carry keys.
    virtual bool has_cost_keys() const { return false; }
    virtual int cost_key(long) const { return -1; }
    // Unit u for the distribution audit's report.
    virtual std::string describe(long u) const { return "u=" + std::to_string(u); }
    // The diagonal of the bond Hamiltonian over the canonical structure (the Davidson preconditioner).
    virtual DotBlockVec diagonal() const = 0;
    // Frees the units and the layout once the device holds the plan.
    virtual void release_units() {}

protected:
    PsiLayout layout_;
};

// The Abelian expansion. A term's centre-site operators are numbers per dot-state transition
// (c1, c2) → (c1', c2'), so every term splits into its transitions — the units — with the weight
// coeff · D1(c1', c1) · D2(c2', c2), and every chain of a unit carries that weight.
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
        // The rows and the columns of its operators it applies (HTerm::keep_side / keep, cols_side /
        // cols).
        signed char keep_side = -1;
        std::shared_ptr<const KeepRows> keep;
        signed char cols_side = -1;
        std::shared_ptr<const KeepRows> cols;
        // The rows [first, second) of sector s (len rows) it applies of its operator on `side`.
        std::pair<int, int> rows(int side, int s, int len) const {
            return KeepRows::of(keep_side == side ? keep.get() : nullptr, s, len);
        }
        // The columns of ket sector s (len columns) of its operator on `side`.
        std::pair<int, int> columns(int side, int s, int len) const {
            return KeepRows::of(cols_side == side ? cols.get() : nullptr, s, len);
        }
        // The range of input sector s on `side` it contracts (or, with the identity there, carries
        // over) and the range of output sector s it writes: a plain operator contracts its columns and
        // writes its rows, its transpose the other way round; the identity both, the rows and the
        // columns restricting one index.
        std::pair<int, int> in_range(int side, int s, int len) const {
            const BlockSparseOp* op = side == 0 ? OL : OR;
            if (!op)
                return KeepRows::both(keep_side == side ? keep.get() : nullptr,
                                      cols_side == side ? cols.get() : nullptr,
                                      s,
                                      len);
            return hc ? rows(side, s, len) : columns(side, s, len);
        }
        std::pair<int, int> out_range(int side, int s, int len) const {
            const BlockSparseOp* op = side == 0 ? OL : OR;
            if (!op)
                return in_range(side, s, len);
            return hc ? columns(side, s, len) : rows(side, s, len);
        }
    };
    // Ls / Rs: the L / R block sectors the operators index (ML / MR states); target: the sector of
    // Ψ and σ; order: the block order of the packed layout.
    U1ChainExpander(const SymmetryRules& rules,
                    const SZ& target,
                    std::vector<SecRange> Ls,
                    std::vector<SecRange> Rs,
                    int ML,
                    int MR,
                    PsiOrder order = PsiOrder::Canonical);
    // The units of a term list: every term's dot-state transitions, stable-sorted by output dot
    // pair, then grouped by owner (dist); this rank's units are its owner range. At one rank the
    // list is not regrouped and every unit is this rank's.
    void units(const TermList& terms, const Distribution& dist);
    long size() const override { return hi_ - lo_; }
    long total() const override { return static_cast<long>(units_.size()); }
    // This rank's unit u.
    const Unit& unit(long u) const { return units_[static_cast<std::size_t>(lo_ + u)]; }
    void operands(long u, const BlockSparseOp*& L, const BlockSparseOp*& R) const override {
        L = unit(u).OL;
        R = unit(u).OR;
    }
    // The L / R block sectors.
    const std::vector<SecRange>& Ls() const { return Ls_; }
    const std::vector<SecRange>& Rs() const { return Rs_; }
    // The packed layout and its lookup tables (the CPU matvec needs neither).
    void prepare() override;
    void release_units() override;

    void expand(long u, UnitChains& out) const override { expand_in(u, nullptr, out); }
    // Only the input blocks with an output in the window's q-groups and only the left operator's
    // blocks into them.
    void expand_window(long u, const VecWindows::Win& w, UnitChains& out) const override { expand_in(u, &w, out); }
    bool has_cost_keys() const override { return true; }
    int cost_key(long u) const override { return unit(u).key; }
    std::string describe(long u) const override;
    DotBlockVec diagonal() const override;
    // The same diagonal as a plan over the packed layout (after prepare).
    std::unique_ptr<DiagonalPlan> diagonal_plan() const;
    // The doubles of Ψ that the units passing `take` (of every rank with `all`, else this rank's)
    // read when each writes σ only in the cells, the rows [cells.lo[s], cells.hi[s]) of every sector
    // s on `side` (0 = L, 1 = R): the whole input block of an output block with cells, or only the
    // cells' rows of it when the unit's operator on that side is the identity. After prepare().
    long cell_reach(int side, const KeepRows& cells, bool all, const std::function<bool(const Unit&)>& take) const;
    // The same in two steps, for many cuts: per input block the sectors on `side` of the output
    // blocks the units reach from it, through an operator on that side (whole) or the identity
    // (rows), as bit sets; then the reach of the cells from them.
    struct CellMap {
        int side = 0;
        std::size_t words = 0;
        std::vector<std::uint64_t> whole, rows; // per input block (cc · nL + li) · nR + rj, `words` each
    };
    CellMap cell_map(int side, bool all, const std::function<bool(const Unit&)>& take) const;
    long cell_reach(const CellMap& m, const KeepRows& cells) const;
    // The doubles of the cells: per block the rows (side 0) or columns (side 1) in them.
    long cell_doubles(int side, const KeepRows& cells) const;
    // The doubles of Ψ that this rank's units passing `take` read and of σ they write, from their
    // input and output ranges: per block the bounding rectangle over the units. After prepare().
    std::pair<long, long> unit_reach(const std::function<bool(const Unit&)>& take) const;

private:
    const SymmetryRules& rules_;
    SZ target_;
    std::vector<SecRange> Ls_, Rs_;
    int ML_ = 0, MR_ = 0;
    PsiOrder order_ = PsiOrder::Canonical;
    std::vector<Unit> units_;
    long lo_ = 0, hi_ = 0;
    bool prepared_ = false;
    // coff_[(cc · nL + li) · nR + rj]: the packed σ offset of a block (−1 outside the layout);
    // cohort_[cc]: the layout blocks of dot pair cc, in canonical order.
    struct Cb {
        int li, rj;
        long off;
    };
    std::vector<long> coff_;
    std::vector<std::vector<Cb>> cohort_;
    // cohort_lo_[cc][li]: the first block of L sector li in cohort_[cc] (the cohorts are in (li, rj)
    // order), cohort_lo_[cc][nL] its end.
    std::vector<std::vector<int>> cohort_lo_;
    // lgrp_[c · nL + li]: the q-group of L sector li with first dot state c (−1: none).
    std::vector<int> lgrp_;
    // The chains of unit u, those writing σ inside window w when it is set.
    void expand_in(long u, const VecWindows::Win* w, UnitChains& out) const;
};

// The spin-adapted expansion. A chain's weight depends on the input and output coupled entries of
// both sides (chain_weight_su2), so the units are the terms themselves: each expands into one
// chain per (Ψ block, effective L block, effective R block, output entry pair), the weight on the
// chain's reduction. Every chain becomes stage 1 U = Ψ · op(R block), stage 2 V = op(L block) · U
// and a ζ-reduction σ(o1, o2) += ζ · V: the stage-1 slot is keyed by (Ψ block, output R block
// sector), the same intermediate for every output entry that shares the R block, and the stage-2
// slot by (output entry pair, weight), so chains into the same output with the same weight share
// it and the weight is its ζ. Both GEMM stages run with alpha 1. A term with the identity on the
// R block reads Ψ directly in stage 2, one with the identity on the L block reduces its stage-1
// slot directly, and one with the identity on both blocks reads an explicit identity on the L
// block, which the expander owns.
class SU2ChainExpander final : public ChainExpander {
public:
    // h: the bond's coupled bases and sectors; it must outlive the expander.
    SU2ChainExpander(const SymmetryRules& rules, const CompH& h);
    // The packed layout, its lookup tables and the identity, before the first expand.
    void prepare() override;
    // The units: the terms of the list this rank owns (dist), in list order. The list must outlive
    // the expander.
    void units(const TermList& terms, const Distribution& dist);
    // Every term of the list as a unit.
    void units(const TermList& terms);
    long size() const override { return static_cast<long>(owned_.size()); }
    long total() const override { return terms_ ? static_cast<long>(terms_->size()) : 0; }
    void operands(long u, const BlockSparseOp*& L, const BlockSparseOp*& R) const override;
    void expand(long u, UnitChains& out) const override;
    bool has_cost_keys() const override { return true; }
    int cost_key(long u) const override {
        return (*terms_)[static_cast<std::size_t>(owned_[static_cast<std::size_t>(u)])].cost_key;
    }
    // Over this rank's units: above one rank a partial that the solve completes.
    DotBlockVec diagonal() const override;
    void release_units() override;

private:
    const SymmetryRules& rules_;
    const CompH& h_;
    const TermList* terms_ = nullptr;
    std::vector<long> owned_;
    bool prepared_ = false;
    BlockSparseOp identity_L_;                  // read by the plan's executors: lives as long as the plan
    std::vector<long> sig_off_;                 // (o1, o2) → packed σ offset (−1 outside the layout)
    std::vector<std::vector<int>> entL_, entR_; // coupled entries by block sector, both sides
    std::vector<char> in_target_;               // (sys entry, env entry) in the target sector
};

} // namespace compop
