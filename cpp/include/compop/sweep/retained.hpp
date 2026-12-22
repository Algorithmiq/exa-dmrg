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

// The state a run leaves behind for the next one (run_dmrg's `keep`): the retained MPS, the
// renormalized blocks the measurements read and what the state describes.
#pragma once

#include <algorithm>
#include <memory>
#include <vector>

#include "compop/core/blockvec.hpp"
#include "compop/core/state_block.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/store/async_ooc.hpp"
#include "compop/store/block_pager.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/store/serialize.hpp" // EnergyRecord

namespace compop {

// What a retained state describes: its chain (orbital count, orbital order), its target and its
// labels, the integral flavour it was built with and its root count. A restart reuses it only on
// the same key; the root count is not compared, since a restart takes as many roots as it has.
struct RetainedKey {
    int norb = 0, n_elec = 0, two_sz = 0; // two_sz is 2S in SU(2) mode
    SymMode sym = SymMode::U1;            // U1 or SU2: the labels
    bool uhf = false;
    std::vector<int> order; // site k holds orbital order[k]; empty = the orbital order
    int nroots = 1;
    // Equal orbital count, target, labels (U1 and UHF_U1 are the same labels), integral flavour and
    // order (the identity equals the empty order); nroots is not compared.
    bool operator==(const RetainedKey& o) const;
};

// The retained end-of-run state. The MPS is the two isometry sides (CsysBc/CenvBc) plus the final
// two-site roots psi; the renormalized blocks carry the operators the measurements read. With OOC
// these live in the pager's scratch.
//
// Member order matters: the pager must outlive the async front-end, and members destroy in
// reverse declaration order, so pager is declared first.
struct RetainedState {
    int K = 0, n_elec = 0, two_sz = 0, max_bond = 0;
    bool use_ooc = false;
    std::unique_ptr<BlockPager> pager;
    std::unique_ptr<AsyncOoc> ooc;
    RenormBlock vac;
    std::vector<RenormBlock> Lblk, Rblk;
    std::vector<BlockC> CsysBc, CenvBc;
    // The final converged two-site roots with their weights and where they live: bond 0 after a
    // backward half, bond K-2 after a forward half.
    StateBlock psi;
    // Per-bond warm-start guesses, both directions (with OOC they live on the pager). A resumed
    // run seeds its Davidson solves from these; without them the first resumed sweep's early
    // bonds start from the Davidson's cold seed and under-converge.
    std::vector<StateBlock> guessF, guessB;
    int psi_bond = 0;
    bool psi_fwd = false; // true = the last half was forward (isometries fresh on the L side)
    // Trial mode, set by restart()/trial_mps(): only CenvBc is meaningful — Lblk/Rblk/CsysBc
    // belong to a different Hamiltonian, or were never built, and must be rebuilt. The warm-up
    // then takes each CenvBc[k] instead of deriving it. run_dmrg clears this on the way out.
    bool isometries_only = false;
    // Trial mode from the system chain instead (a save after a forward half): only CsysBc is
    // meaningful, the warm-up rebuilds the left blocks from it and the run starts backward.
    bool trial_sys = false;
    // The lowest energy of the run a trial start continues (a save's, see EnergyRecord). The run
    // takes it when it continues that run and clears it on the way out.
    EnergyRecord record;
    // The labels of the retained blocks: (N, 2Sz) in U1 mode, (N, 2S) over multiplet bases in SU2
    // mode, so a cross-mode reuse is refused. Set by the run.
    SymMode sym = SymMode::U1;
    // The integral flavour and the orbital order the state was built with. Set by the run.
    bool uhf = false;
    std::vector<int> order;
    // Whether the state describes a chain (K > 0).
    bool valid() const { return K > 0; }
    // Empties the state and removes the scratch directory. The front-end goes before the pager: a
    // run that converged may leave a prefetch behind, which still reads through the pager. Assigning
    // an empty state instead would destroy the pager first.
    void drop();
    // What the state describes, with at least one root.
    RetainedKey key() const { return RetainedKey{K, n_elec, two_sz, sym, uhf, order, std::max(psi.nroots(), 1)}; }
};

// Whether a retained state was produced by a spin-adapted run (its blocks carry (N, 2S) labels
// and multiplet bases). A cross-mode reuse is refused.
bool session_is_su2(const RetainedState& st);

} // namespace compop
