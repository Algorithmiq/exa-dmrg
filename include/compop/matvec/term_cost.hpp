#pragma once

#include <array>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/heff/term_list.hpp"

// The GEMM flops of U(1) terms over a bond's packed Ψ layout, counted as the plan runs their chains
// (U1ChainExpander, then prune_chains and order_chains): the structural cost the S split places
// parts by. Only the block lists (bra, ket) of the operators are read, so shape-only operators can
// be costed too.

namespace compop {

class U1TermCost {
public:
    U1TermCost(const SZ& target, const std::vector<SecRange>& Ls, const std::vector<SecRange>& Rs);
    // The flops of term t over all of its dot-state transitions: the sum of 2·m·n·k of the GEMMs
    // the plan runs for it.
    double flops(const HTerm& t) const;
    // The flops of t whose O^L (s_left) or O^R is a comp-S factor, added to rows[the row sector of
    // the S block each GEMM serves]; rows has one entry per sector of that side.
    void s_rows(const HTerm& t, bool s_left, std::vector<double>& rows) const;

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

} // namespace compop
