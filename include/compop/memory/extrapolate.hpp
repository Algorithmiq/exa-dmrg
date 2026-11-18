#pragma once

#include <string>
#include <vector>

#include "compop/core/quantum_number.hpp"
#include "compop/memory/shape.hpp"

// Block shapes of a sweep that has not run yet: the forecast before the first sweep sizes every
// bond from them. The Abelian labels (U1, UHF): a sector (N, 2Sz) of k spatial orbitals holds
// C(k, Nα)·C(k, Nβ) states.

namespace compop {

enum class ForecastMode {
    Conservative, // every reachable sector at its full-space dimension, at most max_bond
    Scaled,       // the warm-up's sectors scaled to max_bond, at most the conservative dimension
    Off,          // no forecast before the first sweep
};

// "conservative", "scaled", "off"; false for another name.
bool parse_forecast_mode(const std::string& name, ForecastMode* mode);
const char* forecast_mode_name(ForecastMode mode);

// The full-space dimension of sector q of k spatial orbitals (saturating at `cap`).
long full_space_dim(int k, SZ q, long cap);

// The block of side `side` with `k` orbitals of a chain of K that the target sector can still be
// completed from: every sector (N, 2Sz) whose complement on the other K - k orbitals is a valid
// sector, at min(full-space dimension, max_bond), every allowed sector pair counted (fill 1).
BlockShape conservative_block_shape(char side, int k, int K, SZ target, int max_bond);

// `warm` (a block the warm-up built) scaled to max_bond: every sector's dimension times
// max_bond / warm.dim() rounded up, at most its conservative dimension; the conservative block's
// sectors the warm-up block lacks enter at their conservative dimension, and a warm-up sector the
// target cannot be completed from is left out.
BlockShape scaled_block_shape(const BlockShape& warm, int K, SZ target, int max_bond);

} // namespace compop
