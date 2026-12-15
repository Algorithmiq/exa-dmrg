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

// The perturbative noise of a run (RunOptions::noise): the per-sweep amplitudes, the channels the
// decimation mixes into the density matrix, and the jitter of the Davidson guess. Private to
// cpp/src/compop.
#pragma once

#include <string>
#include <vector>

#include "compop/core/blockvec.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {

// The amplitude each sweep runs at. Zero leaves every path as without noise.
class NoiseSchedule {
public:
    // Rank 0's amplitudes become every rank's: the mix in the decimation is a collective, so a
    // sweep's amplitude must be rank-uniform. Collective above one rank.
    static void share(std::vector<double>& amplitudes);

    // The schedule a run of n_sweeps sweeps uses: `given` cut so that the final sweep runs without
    // noise (fit_noise_schedule); rank 0 says so, once per process, when it cuts.
    NoiseSchedule(const std::vector<double>& given, int n_sweeps, bool root);

    // Whether a schedule was passed, whether or not any of it is left after the cut.
    bool given() const { return given_; }
    // The amplitude of `sweep`: zero past the schedule and in a frozen run, which transports a
    // finished state.
    double at(int sweep, bool frozen) const;
    // The sweep's name in the profiling summaries. A noisy sweep's energy and discarded weight are
    // not final-quality figures, so its label carries the amplitude, and "rho-only" when the guess
    // jitter is off.
    static std::string label(int sweep, int n_sweeps, bool fwd, double lam, bool jitter);

private:
    std::vector<double> lam_;
    bool given_ = false;
};

// The noise channels of the block a decimation consumes (see NoiseSource): this rank's owned
// operators of X — the integral-weighted S and pair A/B carry H's structure, cre/des open the
// ±1-particle sectors, H the rotations within a sector. The owner keys are the stores'
// distribution, so under distribution exactly the entries with complete local values are taken.
// In SU(2) mode each channel carries its rank, and the annihilation tensor of an orbital is the
// adjoint of its a† (bs_adjoint), kept in the source.
void noise_channels(const SymmetryRules& rules,
                    const RenormBlock& X,
                    const Distribution& dist,
                    NoiseSource& ns,
                    double lam);

// The perturbative jitter of a Davidson guess of norm `norm` at bond `bond`. A transported guess
// that is an (almost) exact excited eigenvector of the bond's H_eff has a residual near zero, and
// the Davidson accepts it without ever expanding toward the lower root; no density-side noise can
// fix a solve that never moves. Every element of the guess's blocks gets a deterministic offset
// (splitmix64 over the bond, `seed` and `root`, identical on every rank) scaled to lam of the norm, so the
// residual is nonzero and the subspace expands. Conserves the labels of the blocks: (N, 2Sz) in
// U(1) mode, where the total spin can change, and (N, S) in SU(2) mode, whose blocks are reduced.
// A no-op unless lam > 0 and norm > 1e-8.
void noise_jitter(DotBlockVec& psi, double lam, double norm, int bond, int seed, int root = 0);

} // namespace compop
