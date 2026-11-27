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

// The SU(2) run's own lines around the shared sweep hooks. Private to cpp/src/compop.
#pragma once

#include "compop/sweep/bond_ops.hpp"
#include "compop/sweep/bond_step.hpp"

namespace compop {

// The states a block's multiplets span: Σ (2S+1) over its basis.
int su2_state_count(const RenormBlock& X);

// The spin-adapted run's side of its sweeps: it passes every hook on to the run's shared hooks `run`
// (the convergence monitor and the profiling summaries) and, with the run's verbosity, prints a
// line per bond and per sweep with the bond dimension in both currencies (the multiplets kept and
// the states they span). It counts the largest block of the run in states.
class Su2Report final : public SweepRun {
public:
    Su2Report(const RunContext& ctx, BondOps& ops, SweepRun& run, int n_sweeps, bool verbose);

    // The run's first line, before its sweeps (verbose).
    void run_begin(int K, int n_elec, int two_s, int max_bond) const;

    void begin_sweep(int sweep) override;
    void begin_bond(const Mirror& m, int b) override;
    void bond_energy(const Mirror& m, int b, const std::vector<double>& e, const StateBlock& psi) override;
    void end_bond(const Mirror& m, int b, double e, double dw) override;
    bool end_sweep(int sweep, bool fwd, double lam, double dw) override;

    // The largest block of the run, in states.
    int states_kept() const { return states_kept_; }

private:
    const RunContext& ctx_;
    BondOps& ops_;
    SweepRun& run_;
    int n_sweeps_;
    bool verbose_;
    // The sweep in progress and its largest block in both currencies.
    int sweep_ = 0;
    int mult_sweep_ = 0, states_sweep_ = 0;
    // The bond in progress: its start and its blocks' sizes in multiplets and states.
    double t_bond_ = 0.0;
    int l_mult_ = 0, l_states_ = 0, r_mult_ = 0, r_states_ = 0;
    int states_kept_ = 0;
};

} // namespace compop
