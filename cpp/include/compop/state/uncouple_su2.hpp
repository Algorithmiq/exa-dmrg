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

#include <map>
#include <vector>

#include "compop/core/blockvec.hpp"
#include "compop/core/coupled.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/state/mps.hpp"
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
//
// Every uncoupling throws where a Clebsch-Gordan coefficient it needs would lose its precision
// (cg_precise in compop/core/wigner.hpp), rather than return a slightly wrong result.

// The uncoupled basis of a block's multiplet sectors, in the order described above.
struct UncoupledLayout {
    std::vector<SZ> qn;         // (N, 2M) of every state
    std::vector<SecRange> secs; // its sector ranges
    // (SU(2) sector index, 2M) → first state of that multiplet run; the run's length is the
    // sector's multiplet count.
    std::map<std::pair<int, int>, int> run;
    int dim = 0;
};

// The layout of the (N, 2S) sector table su2secs.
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

// The Abelian isometry of a spin-adapted one: each member of a kept multiplet as the
// Clebsch-Gordan combination of block and site members it is, coupled block (x) site on the
// system side and site (x) block on the environment side (the engine's order). Over the uncoupled
// bases of the block and kept sectors; every block the U(1) labels allow is present.
BlockC uncouple(const BlockC& c);

namespace state {

// The 2M = two_m component of a spin-adapted MPS as a U(1) one: every isometry uncoupled, the
// centre's (N, 2S) state projected onto its 2M member, bonds over the uncoupled bases (the site
// basis bond in the U(1) site order). Norm-preserving. two_m = target 2S gives the highest member.
Mps uncouple(const Mps& m, int two_m);

} // namespace state

} // namespace compop
