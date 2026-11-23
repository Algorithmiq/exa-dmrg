#pragma once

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

struct SU2Heff;

// The interface of a chain expansion: this rank's units, their chains and the diagonal.
class ChainExpander {
public:
    virtual ~ChainExpander() = default;
    // The packed layout and whatever the expansion looks up in it; called once before the layout
    // or an expand is read.
    virtual void prepare() {}
    // The packed Ψ/σ layout the chains address.
    const PsiLayout& layout() const { return layout_; }
    // This rank's units.
    virtual long size() const = 0;
    // The chains of unit u, with U/V offsets local to the unit; called concurrently for distinct units.
    virtual void expand(long u, UnitChains& out) const = 0;
    // The cost key of unit u (COMPOP_COST_DUMP), when the units carry keys.
    virtual bool has_cost_keys() const { return false; }
    virtual int cost_key(long) const { return -1; }
    // Unit u for the distribution audit's report.
    virtual std::string describe(long u) const { return "u=" + std::to_string(u); }
    // The diagonal of the bond Hamiltonian over the canonical structure (the Davidson preconditioner).
    virtual DotBlockVec diagonal() const = 0;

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
    // list is not regrouped and every unit is this rank's.
    void units(const TermList& terms, const Distribution& dist);
    long size() const override { return hi_ - lo_; }
    // The units of every rank, and this rank's unit u.
    long total() const { return static_cast<long>(units_.size()); }
    const Unit& unit(long u) const { return units_[static_cast<std::size_t>(lo_ + u)]; }
    // The L / R block sectors.
    const std::vector<SecRange>& Ls() const { return Ls_; }
    const std::vector<SecRange>& Rs() const { return Rs_; }
    // The packed layout and its lookup tables (the CPU matvec needs neither).
    void prepare() override;
    // Frees the units and the layout once the device holds the plan.
    void release_units();

    void expand(long u, UnitChains& out) const override;
    bool has_cost_keys() const override { return true; }
    int cost_key(long u) const override { return unit(u).key; }
    std::string describe(long u) const override;
    DotBlockVec diagonal() const override;

private:
    const SymmetryRules& rules_;
    SZ target_;
    std::vector<SecRange> Ls_, Rs_;
    int ML_ = 0, MR_ = 0;
    std::vector<Unit> units_;
    long lo_ = 0, hi_ = 0;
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
// both sides (chain_weight_su2), so the units are the terms themselves: each expands into one
// chain per (Ψ block, effective L block, effective R block, output entry pair), the weight on the
// chain's reduction. A term with the identity on both blocks reads an explicit identity on the L
// block, which the expander owns.
class SU2ChainExpander final : public ChainExpander {
public:
    // h: the bond's coupled bases and sectors; it must outlive the expander.
    SU2ChainExpander(const SymmetryRules& rules, const SU2Heff& h);
    // The packed layout, its lookup tables and the identity, before the first expand.
    void prepare() override;
    // The units: the terms of the list this rank owns (dist), in list order. The list must outlive
    // the expander.
    void units(const TermList& terms, const Distribution& dist);
    long size() const override { return static_cast<long>(owned_.size()); }
    void expand(long u, UnitChains& out) const override;
    // Over every term of the bond: the diagonal is replicated, not owner-sliced.
    DotBlockVec diagonal() const override;

private:
    const SymmetryRules& rules_;
    const SU2Heff& h_;
    const TermList* terms_ = nullptr;
    std::vector<long> owned_;
    bool prepared_ = false;
    BlockSparseOp identity_L_;                  // read by the plan's executors: lives as long as the plan
    std::vector<int> sig_off_;                  // (o1, o2) → packed σ offset (−1 outside the layout)
    std::vector<std::vector<int>> entL_, entR_; // coupled entries by block sector, both sides
    std::vector<char> in_target_;               // (sys entry, env entry) in the target sector
};

} // namespace compop
