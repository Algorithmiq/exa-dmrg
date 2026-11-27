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

// What the sweep of each symmetry supports beyond the solve itself. A run that asks for more than
// its symmetry's sweep offers is refused before it starts. Private to cpp/src/compop.
#pragma once

#include <stdexcept>
#include <string>

#include "compop/core/symmetry.hpp"

namespace compop {

// The features a symmetry's sweep supports.
struct SweepCaps {
    bool noise = true;          // the perturbative-noise schedule
    bool warm_starts = true;    // per-bond warm starts across sweeps and the half hand-off
    bool frozen_measure = true; // the measurement sweep transports the retained state without a solve
    bool checkpoints = true;    // the isometries saved after every half
};

// The features of the sweep of `sym`: all of them in the Abelian modes, no noise in SU(2) mode.
inline SweepCaps sweep_caps(SymMode sym) {
    SweepCaps c;
    if (sym == SymMode::SU2)
        c = SweepCaps{false, true, true, true};
    return c;
}

// Throws unless the sweep of `sym` supports what the run asks for.
inline void require_caps(SymMode sym, bool noise) {
    const SweepCaps c = sweep_caps(sym);
    const char* name = sym == SymMode::SU2 ? "SU(2)" : sym_mode_name(sym);
    if (noise && !c.noise)
        throw std::runtime_error(std::string("run_dmrg: the perturbative-noise schedule is not available in ") + name
                                 + " mode yet");
}

} // namespace compop
