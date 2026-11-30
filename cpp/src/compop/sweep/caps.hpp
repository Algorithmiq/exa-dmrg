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
