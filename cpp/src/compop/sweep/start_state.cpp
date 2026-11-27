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

#include "compop/sweep/start_state.hpp"

#include <stdexcept>
#include <utility>

namespace compop {

StartState
StartState::of(const RetainedState* keep, SymMode sym, int K, int n_elec, int two_sz, bool ooc, int n_sweeps) {
    StartState s;
    if (!keep || !keep->valid())
        return s;
    if ((keep->sym == SymMode::SU2) != (sym == SymMode::SU2))
        throw std::runtime_error(keep->sym == SymMode::SU2
                                     ? "run_dmrg: the retained state was built in the spin-adapted mode — an "
                                       "Abelian run cannot resume from it"
                                     : "run_dmrg: the retained state was built in the Abelian mode — a "
                                       "spin-adapted run cannot resume from it");
    s.kind = !keep->isometries_only ? StartKind::Resume : (keep->trial_sys ? StartKind::TrialSys : StartKind::TrialEnv);
    if (keep->K != K || keep->n_elec != n_elec || keep->two_sz != two_sz)
        throw std::runtime_error("run_dmrg: retained MPS belongs to a different system");
    if (keep->use_ooc != ooc)
        throw std::runtime_error("run_dmrg: retained MPS has a different OOC mode");
    if (n_sweeps < 1)
        throw std::runtime_error("run_dmrg: resume needs n_sweeps >= 1");
    if (s.trial() && static_cast<int>((s.trial_sys() ? keep->CsysBc : keep->CenvBc).size()) != K)
        throw std::runtime_error("run_dmrg: a trial start needs a full-length isometry chain");
    s.mixed_first = s.kind == StartKind::Resume;
    // A resume continues the alternation: it starts opposite to the half its state ended on. A
    // trial start begins forward from bond 0 — its warm-up rebuilt the environment chain right to
    // left and left the system chain empty, a fresh run's configuration — or, from a system chain,
    // backward from bond K-2 after rebuilding the left blocks.
    s.dir0 = ((s.kind == StartKind::Resume && keep->psi_fwd) || s.trial_sys()) ? 1 : 0;
    return s;
}

void StartState::seed(RetainedState& keep, ChainStore& store, int K) const {
    if (!retained())
        return;
    // A run of fewer roots than the one before reads none of the extra roots' warm starts.
    store.drop_guesses_from(static_cast<int>(store.weights().size()));
    if (!trial())
        store.adopt_warm(keep);
    // Later bonds are seeded by the White prediction chain; a stale cross-sweep guess is
    // dim-checked and dropped in the solve. A trial start's Ψ at the bond it starts on (bond 0
    // forward, K-2 backward) is structurally valid: that bond's outer side is the
    // Hamiltonian-independent init block and its inner side was rebuilt from the same isometries.
    // Its values may be a previous Hamiltonian's, which is fine for a guess.
    const bool start_fwd = dir0 == 0;
    const int gb = start_fwd ? 0 : K - 2;
    if (!trial() || keep.psi_bond == gb) {
        fit_roots(keep.psi, store.weights());
        if (store.ooc_on())
            store.save_guess(start_fwd ? "Gf" : "Gb", gb, keep.psi); // load_warm picks it up at the first bond
        else
            store.warm(start_fwd)[static_cast<std::size_t>(gb)] = std::move(keep.psi);
    }
    keep.psi = StateBlock(); // consumed above, or unusable at this end
}

} // namespace compop
