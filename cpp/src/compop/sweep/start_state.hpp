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

// How a run starts: from scratch or from a retained state. Private to cpp/src/compop.
#pragma once

#include "compop/sweep/chain_store.hpp"
#include "compop/sweep/retained.hpp"

namespace compop {

// What a run starts from.
enum class StartKind {
    Fresh,    // the warm-up builds the environment chain, the first half runs forward
    Resume,   // the retained blocks and chains carry over (the session's project())
    TrialEnv, // a retained environment chain on a new Hamiltonian: the warm-up rebuilds its blocks
    TrialSys, // a retained system chain: the warm-up rebuilds the left blocks, the first half runs backward
};

// A valid retained state is the run's input: a plain resume skips the warm-up and starts opposite
// to the half the state ended on, re-decimating to the run's max_bond at every bond of its first
// sweep — the bond-dimension projection, up or down. A trial start is a resume whose operator
// blocks are void because the Hamiltonian changed under them: only the isometry chain carries
// over, and the warm-up takes it instead of deriving one.
struct StartState {
    StartKind kind = StartKind::Fresh;
    int dir0 = 0; // 1: the first half runs backward
    // The first sweep of a plain resume solves in mixed bases: the side it re-decimates first is
    // already at the new bond dimension while the other is still in the old one. A trial start
    // rebuilt the whole chain, so its first sweep counts.
    bool mixed_first = false;

    // The start reads a retained state; it is a trial start; it is a trial start from a system chain.
    bool retained() const { return kind != StartKind::Fresh; }
    bool trial() const { return kind == StartKind::TrialEnv || kind == StartKind::TrialSys; }
    bool trial_sys() const { return kind == StartKind::TrialSys; }

    // The start a run of n_sweeps on a K-site chain in the symmetry mode `sym` takes from `keep`
    // (null or invalid: fresh). Throws when the retained state does not fit the run, its labels
    // included.
    static StartState of(const RetainedState* keep, SymMode sym, int K, int n_elec, int two_sz, bool ooc, int n_sweeps);

    // Hand the retained warm starts to the store and seed the first bond with the retained Ψ,
    // exact in the current bases since it was saved at that bond; the retained Ψ is dropped either
    // way. A trial start keeps no warm starts (they were converged against the previous
    // Hamiltonian) and takes the Ψ only when it sits at the bond it starts on. The run's roots
    // (the store's weights) take the first min(old, new) retained roots; the others start empty,
    // and the warm starts of retained roots beyond the run's are removed from the pager.
    void seed(RetainedState& keep, ChainStore& store, int K) const;
};

} // namespace compop
