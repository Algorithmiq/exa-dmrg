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

#include <vector>

#include "compop/core/blocksparse.hpp" // SecRange
#include "compop/core/quantum_number.hpp"
#include "compop/core/symmetry.hpp"

namespace compop {

// The dot-extended basis of a renormalized block: the block combined with the centre site — block
// x site on the system side (the block is the more significant factor), site x block on the
// environment side. Every layer that resolves a (block state, dot state) pair into a basis index
// goes through the layout below instead of writing the arithmetic out, and every layer that needs
// the sectors of the combined basis goes through couple().

// How a (block state, dot state) pair maps to a flat basis index. This is the layout the whole
// engine indexes: sys = x * n_dot + d, env = d * blockDim + x.
struct DotLayout {
    int ndot = 4;
    int blockDim = 0;
    bool sysSide = true;

    // Number of (block state, dot state) pairs.
    int dim() const { return ndot * blockDim; }
    // Flat index of block state x and dot state d.
    int flat(int x, int d) const { return sysSide ? x * ndot + d : d * blockDim + x; }
};

// One sector of the dot-extended basis: block sector `bsec` combined with dot state `dot` into
// the label `q`, occupying the `len` flat indices start, start + stride, start + 2*stride, ...
// In U1 mode one (bsec, dot) pair gives exactly one entry; in SU2 mode it gives one entry per
// total spin the triangle allows (two, for a block of nonzero spin combined with the dot doublet).
// `psi` is the offset a wavefunction block of the entry carries on this side (BlockVec::Blk r0 for
// the system, c0 for the environment), the dot pair's slot holding the dot: the block sector's start
// in U1 mode, the entry's own start in SU2 mode, where one block sector and dot give two labels.
struct CoupledEntry {
    int bsec = 0;
    int dot = 0;
    SZ q;
    int start = 0;
    int stride = 1;
    int len = 0;
    int psi = 0;
};

// The dot-extended basis: its entries, its layout, and the entries of each block sector. The
// entries ascend in (psi, dot).
struct CoupledBasis {
    std::vector<CoupledEntry> e;
    // The indices into e of each block sector's entries, ascending.
    std::vector<std::vector<int>> of_bsec;
    DotLayout lay;
    int dim = 0;

    // The layout's flat index of block state x and dot state d.
    int flat(int x, int d) const { return lay.flat(x, d); }
    // The entry a wavefunction block at offset psi addresses at dot d, or -1.
    int at_psi(int psi, int d) const;
    // The entry of block sector bsec at dot d with label q, or -1.
    int find(int bsec, int d, const SZ& q) const;
};

// Does the quadruple (sys block sector, sys dot, env dot, env block sector) carry a block of the
// target sector?
//   U1:  the four labels add up to the target.
//   SU2: some total spin of the sys coupling and some of the env coupling fuse to the target —
//        which ones, i.e. the block structure inside the quadruple, is the coupled table's job.
bool dot_pair_couples(const SymmetryRules& rules, const SZ& lq, int c1, int c2, const SZ& rq, const SZ& target);

// The dot-extended basis of a block whose sector ranges are `blockSecs` (blockDim states in
// total). U1 mode: one entry per (block sector, dot state), block sectors outermost, at the indices of
// the flat layout. SU2 mode: the coupled sectors in label order, the entries of one sector in
// (block sector, dot) order, with stride 1.
CoupledBasis couple(const SymmetryRules& rules, const std::vector<SecRange>& blockSecs, int blockDim, bool sysSide);

// The same from a block's per-state label list (sector-ordered, as every renormalized basis is).
CoupledBasis couple(const SymmetryRules& rules, const std::vector<SZ>& blockQn, bool sysSide);

// The label of every basis vector of the dot-extended basis, in flat-index order: a state in U1
// mode, a multiplet in SU2 mode.
std::vector<SZ> coupled_labels(const CoupledBasis& cb);

} // namespace compop
