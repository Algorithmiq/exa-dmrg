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

#include "compop/sweep/convergence.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>

#include "compop/comm/mpi.hpp"
#include "compop/core/state_block.hpp"

namespace compop {

ConvergenceMonitor::ConvergenceMonitor(double e_conv,
                                       int min_sweeps,
                                       bool mixed_first,
                                       int n_sweeps,
                                       bool frozen,
                                       std::vector<double> weights)
    : e_conv_(e_conv),
      min_sweeps_(min_sweeps),
      mixed_first_(mixed_first),
      n_sweeps_(n_sweeps),
      frozen_(frozen),
      weights_(std::move(weights)) {}

void ConvergenceMonitor::carry(double energy, const std::vector<double>& energies) {
    best_ = energy;
    best_roots_ = energies;
}

EnergyRecord ConvergenceMonitor::best() const {
    EnergyRecord r;
    if (frozen_ || best_roots_.empty())
        return r;
    r.energy = best_;
    r.energies = best_roots_;
    r.weights = weights_;
    return r;
}

void ConvergenceMonitor::begin_sweep(int sweep) {
    sweep_ = sweep;
    cur_e_ = frozen_ ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity();
    cur_roots_.clear();
    bond_e_.clear();
}

void ConvergenceMonitor::bond(const std::vector<double>& e) {
    const double sa = weighted_sum(e, weights_);
    bond_e_.push_back(sa);
    if (!mixed(sweep_) && (sa < best_ || best_roots_.empty())) {
        best_ = std::min(best_, sa);
        best_roots_ = e;
    }
    if (sa < cur_e_ || cur_roots_.empty())
        cur_roots_ = e;
    cur_e_ = std::min(cur_e_, sa);
}

double ConvergenceMonitor::root_change(std::size_t s) const {
    // The largest change of a root's energy against sweep s-2, signed; NaN when either has none.
    const std::vector<double>&a = sweep_roots_[s], &b = sweep_roots_[s - 2];
    if (a.size() != b.size() || a.empty())
        return std::numeric_limits<double>::quiet_NaN();
    double d = 0.0;
    for (std::size_t r = 0; r < a.size(); ++r)
        if (std::fabs(a[r] - b[r]) > std::fabs(d) || std::isnan(a[r] - b[r]))
            d = a[r] - b[r];
    return d;
}

bool ConvergenceMonitor::end_sweep(double lam, double dw) {
    sweep_e_.push_back(cur_e_);
    sweep_roots_.push_back(cur_roots_);
    sweep_lam_.push_back(lam);
    sweep_dw_.push_back(dw);
    // Sweep s against its same-direction predecessor s-2, and whether that pair may be believed:
    // both endpoints noise-free, neither a resumed run's mixed-basis first sweep. The amplitudes
    // are rank-uniform, so this keeps the stop decision collective.
    auto settled = [&](int s) {
        if (s < 2)
            return false;
        const std::size_t i = static_cast<std::size_t>(s), j = i - 2;
        if (sweep_lam_[i] != 0.0 || sweep_lam_[j] != 0.0)
            return false;
        if (mixed_first_ && j == 0 && n_sweeps_ > 1)
            return false;
        if (weights_.size() == 1)
            return std::fabs(sweep_e_[i] - sweep_e_[j]) < e_conv_;
        return std::fabs(root_change(i)) < e_conv_;
    };
    const int s = sweep_;
    if (s < 2)
        last_de_ = std::numeric_limits<double>::quiet_NaN();
    else if (weights_.size() == 1)
        last_de_ = cur_e_ - sweep_e_[static_cast<std::size_t>(s) - 2];
    else
        last_de_ = root_change(static_cast<std::size_t>(s));
    last_sweep_ = s;
    dw_ = dw;
    // The bond energies are the same on every rank (the bond solve hands every rank rank 0's
    // energy), but the decision is allreduced all the same: diverging ranks would deadlock in the
    // collectives of the next sweep.
    int conv = (e_conv_ > 0 && s + 1 >= min_sweeps_ && settled(s) && settled(s - 1)) ? 1 : 0;
    compop_allreduce_min(conv);
    converged_ = conv != 0;
    return converged_;
}

double ConvergenceMonitor::summary_energy() const {
    return frozen_ ? std::numeric_limits<double>::quiet_NaN() : std::min(best_, cur_e_);
}

void ConvergenceMonitor::note_converged(int n_sweeps, bool root) const {
    if (root)
        std::fprintf(stderr,
                     "[compop] converged after sweep %d/%d: |dE| = %.3e < e_conv = %.3e\n",
                     last_sweep_ + 1,
                     n_sweeps,
                     std::fabs(last_de_),
                     e_conv_);
}

void ConvergenceMonitor::warn_unconverged(int n_sweeps, bool root) const {
    if (!(e_conv_ > 0 && !converged_ && root))
        return;
    if (std::isnan(last_de_)) // no same-direction pair ran — no energy difference exists
        std::fprintf(stderr,
                     "[compop] WARNING: energy convergence (e_conv = %.3e) not verifiable "
                     "with %d sweep(s) — both directions are compared against their own "
                     "predecessor, so it needs at least 4\n",
                     e_conv_,
                     n_sweeps);
    else
        std::fprintf(stderr,
                     "[compop] WARNING: energy NOT converged after %d sweeps: |dE| = %.3e "
                     ">= e_conv = %.3e\n",
                     n_sweeps,
                     std::fabs(last_de_),
                     e_conv_);
}

void ConvergenceMonitor::fill(RunResult& res) const {
    res.energy = frozen_ ? std::numeric_limits<double>::quiet_NaN() : best_;
    res.energies = frozen_ ? std::vector<double>() : best_roots_;
    res.weights = weights_;
    res.sweep_root_energies = sweep_roots_;
    res.discarded = dw_;
    res.sweeps = last_sweep_ + 1;
    res.converged = converged_;
    res.last_de = last_de_;
    res.sweep_energies = sweep_e_;
    res.sweep_noise = sweep_lam_;
    res.sweep_discarded = sweep_dw_;
    res.last_bond_energies = bond_e_;
}

} // namespace compop
