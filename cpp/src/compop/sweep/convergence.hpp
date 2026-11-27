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

// The energies of a run and its e_conv stop (RunOptions::e_conv). Private to cpp/src/compop.
#pragma once

#include <limits>
#include <vector>

#include "compop/store/serialize.hpp" // EnergyRecord
#include "compop/sweep/driver.hpp"

namespace compop {

// A sweep's energy is the lowest of its bond energies. The run stops early once that moves less
// than e_conv between two sweeps of the same direction, in both directions; if it never does
// within n_sweeps, a warning is printed at the end. With several roots a bond's energy is the
// state-averaged one, Σ_i w_i E_i, the sweep's root energies are those of its lowest averaged bond,
// and the run stops once every root's energy moves less than e_conv.
//
// Same direction, not consecutive: the bond-energy profile along the chain is U-shaped — a bond at
// either chain end carries the truncation error of one side only (the other block is short enough
// to be exact), a bond in the middle carries both. The two ends are not equally deep, so a forward
// half (ending at one end) and a backward half (ending at the other) minimize over different
// floors. Once a half's gain drops below that end-to-end difference, the half ending at the
// shallower end can never better the other's minimum and reports its inherited hand-off value —
// dE reads exactly 0 on a state that is still improving. Comparing halves that end at the same
// chain end cancels the difference exactly. Both directions are required because the two are
// interleaved sequences over different chain ends: one can stand still for a sweep while the other
// is still descending.
//
// A noisy sweep can never satisfy the criterion: both endpoints must be clean, since a perturbed
// sweep's energy is not a converged variational number. A resumed run's first sweep solves in
// mixed bases — the side it re-decimates first is already at the new bond dimension while the
// other is still in the old one — so its energies are not variational: it is excluded from the
// comparison and from the run's energy, unless it is the only sweep. A run that continues a save
// starts from the save's lowest energy (carry), so its energy is the lowest over both parts.
class ConvergenceMonitor {
public:
    // e_conv: the threshold in Ha (0: the run never stops early); min_sweeps: no stop before this
    // sweep (1-based); mixed_first: the first sweep is a resumed run's; n_sweeps: the sweeps the run
    // may take.
    // frozen: a measurement run, which solves no bond and has no energies; weights: the roots'.
    ConvergenceMonitor(double e_conv,
                       int min_sweeps,
                       bool mixed_first,
                       int n_sweeps,
                       bool frozen,
                       std::vector<double> weights = {1.0});

    // The lowest averaged energy of the run this one continues and its roots' energies: the run's
    // energy is the lower of it and its own. Before the first sweep.
    void carry(double energy, const std::vector<double>& energies);
    // The run's lowest averaged bond energy so far with its roots' energies and the weights, the
    // carried one included; invalid before there is one. The bond dimension and the integrals are
    // the caller's to fill in.
    EnergyRecord best() const;

    // Starts sweep `sweep` (0-based) without bond energies.
    void begin_sweep(int sweep);
    void bond(const std::vector<double>& e); // a solved bond's root energies (incl. ecore)
    // Closes the sweep, run at noise amplitude lam with largest discarded weight dw, and decides
    // whether the run stops. Collective: the ranks take the decision together.
    bool end_sweep(double lam, double dw);

    // Whether `sweep` solves in mixed bases (a resumed run's first sweep, when more follow).
    bool mixed(int sweep) const { return mixed_first_ && sweep == 0 && n_sweeps_ > 1; }
    // The current sweep's energy for its summary: the run's lowest so far, or the sweep's own
    // during an excluded mixed-basis sweep; NaN in a frozen run.
    double summary_energy() const;
    // The last closed sweep's change against its same-direction predecessor (NaN without one), and
    // whether that sweep met the criterion.
    double last_de() const { return last_de_; }
    bool converged() const { return converged_; }

    // The converged line after the stopping sweep and, at the end of a run that did not
    // converge, the warning (rank 0).
    void note_converged(int n_sweeps, bool root) const;
    void warn_unconverged(int n_sweeps, bool root) const;

    // The run's energies, sweeps, convergence and last-sweep figures.
    void fill(RunResult& res) const;

private:
    // The largest change of a root's energy from sweep s-2 to sweep s, signed.
    double root_change(std::size_t s) const;

    double e_conv_;
    int min_sweeps_;
    bool mixed_first_;
    int n_sweeps_;
    bool frozen_;
    std::vector<double> weights_;
    double best_ = 1e18;                                     // the lowest counted averaged bond energy
    double cur_e_ = std::numeric_limits<double>::infinity(); // the current sweep's lowest
    std::vector<double> best_roots_, cur_roots_;             // the root energies at those bonds
    int sweep_ = -1;                                         // the current sweep
    int last_sweep_ = -1;                                    // the last closed sweep
    double last_de_ = std::numeric_limits<double>::quiet_NaN();
    double dw_ = std::numeric_limits<double>::quiet_NaN();
    bool converged_ = false;
    std::vector<double> sweep_e_, sweep_lam_, sweep_dw_, bond_e_;
    std::vector<std::vector<double>> sweep_roots_;
};

} // namespace compop
