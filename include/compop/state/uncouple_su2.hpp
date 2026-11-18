#pragma once

#include <map>
#include <vector>

#include "compop/core/blockvec.hpp"
#include "compop/core/coupled.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {

// From the spin-adapted representation back to the Abelian one: a block's reduced operators
// become the (N, 2Sz)-labelled block-sparse operators of the U(1) engine (Wigner-Eckart, one
// state per multiplet member), and a bond's reduced wavefunction becomes the M = S component of
// the state. Everything the U(1) engine evaluates on a two-site state — reduced density matrices,
// spin expectations, entropies — then runs unchanged on the uncoupled objects, and the
// spin-resolved arrays it returns are exactly those of the M = S member (pyscf's convention).
//
// The uncoupled basis of a block: the states of every multiplet, sector-ordered by (N, 2M); inside
// one (N, 2M) sector the multiplets appear in the order of their (N, 2S) sectors, then by index.

struct UncoupledLayout {
    std::vector<SZ> qn;         // (N, 2M) of every state
    std::vector<SecRange> secs; // its sector ranges
    // (SU(2) sector index, 2M) → first state of that multiplet run; the run's length is the
    // sector's multiplet count.
    std::map<std::pair<int, int>, int> run;
    int dim = 0;
};

UncoupledLayout uncoupled_layout(const std::vector<SecRange>& su2secs);

// The U(1) block of an SU(2) block: e.orbs, qn/secs, cre/des per spin, A/B with (i, j, s, t) keys,
// built block by block from the reduced blocks (no dense intermediate over the uncoupled basis).
// The complementary S/P/Q and H are not carried (the measurements do not read them).
RenormBlock uncouple_block(const RenormBlock& X);

// The M = S component of a bond's reduced wavefunction over the two uncoupled blocks, as the U(1)
// engine's DotBlockVec (canonical structure of the target (N, 2M = 2S)).
DotBlockVec uncouple_psi(const DotBlockVec& psi,
                         const CoupledBasis& cbL,
                         const CoupledBasis& cbR,
                         const std::vector<SecRange>& Lsecs,
                         const std::vector<SecRange>& Rsecs,
                         const RenormBlock& Lu,
                         const RenormBlock& Ru,
                         SZ target);

} // namespace compop
