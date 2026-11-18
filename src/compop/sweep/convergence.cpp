#include "compop/sweep/convergence.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "compop/comm/mpi.hpp"

namespace compop {

ConvergenceMonitor::ConvergenceMonitor(double e_conv, int min_sweeps, bool mixed_first, int n_sweeps, bool frozen)
    : e_conv_(e_conv),
      min_sweeps_(min_sweeps),
      mixed_first_(mixed_first),
      n_sweeps_(n_sweeps),
      frozen_(frozen) {}

void ConvergenceMonitor::begin_sweep(int sweep) {
    sweep_ = sweep;
    cur_e_ = frozen_ ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity();
    bond_e_.clear();
}

void ConvergenceMonitor::bond(double e) {
    bond_e_.push_back(e);
    if (!mixed(sweep_))
        best_ = std::min(best_, e);
    cur_e_ = std::min(cur_e_, e);
}

bool ConvergenceMonitor::end_sweep(double lam, double dw) {
    sweep_e_.push_back(cur_e_);
    sweep_lam_.push_back(lam);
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
        return std::fabs(sweep_e_[i] - sweep_e_[j]) < e_conv_;
    };
    const int s = sweep_;
    last_de_ = s >= 2 ? cur_e_ - sweep_e_[static_cast<std::size_t>(s) - 2] : std::numeric_limits<double>::quiet_NaN();
    last_sweep_ = s;
    dw_ = dw;
    // The bond energies are rank-synchronized (the Davidson broadcast pins every rank to rank 0's
    // vectors), but the decision is allreduced all the same: diverging ranks would deadlock in the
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
    res.discarded = dw_;
    res.sweeps = last_sweep_ + 1;
    res.converged = converged_;
    res.last_de = last_de_;
    res.sweep_energies = sweep_e_;
    res.sweep_noise = sweep_lam_;
    res.last_bond_energies = bond_e_;
}

} // namespace compop
