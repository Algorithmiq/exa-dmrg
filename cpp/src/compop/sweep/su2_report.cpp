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

#include "compop/sweep/su2_report.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/util/cprof.hpp"

namespace compop {

int su2_state_count(const RenormBlock& X) {
    int n = 0;
    for (const SecRange& s : X.secs)
        n += s.len * symmetry_rules(SymMode::SU2).mult(s.q);
    return n;
}

Su2Report::Su2Report(const RunContext& ctx, BondOps& ops, SweepRun& run, int n_sweeps, bool verbose)
    : ctx_(ctx),
      ops_(ops),
      run_(run),
      n_sweeps_(n_sweeps),
      verbose_(verbose) {}

void Su2Report::run_begin(int K, int n_elec, int two_s, int max_bond) const {
    if (verbose_)
        std::fprintf(stderr,
                     "[compop] sym=SU(2) · K=%d N=%d 2S=%d · M=%d multiplets · bond solve and grow on the %s\n",
                     K,
                     n_elec,
                     two_s,
                     max_bond,
                     ctx_.dev.gpu && gpu_available() ? "device" : "host");
}

void Su2Report::begin_sweep(int sweep) {
    sweep_ = sweep;
    mult_sweep_ = states_sweep_ = 0;
    run_.begin_sweep(sweep);
}

void Su2Report::begin_bond(const Mirror& m, int b) {
    t_bond_ = cprof_now();
    // the bond's block sizes, taken now: out of core the grow releases its source block
    const RenormBlock& Lb = ops_.left_of(b);
    const RenormBlock& Rb = ops_.right_of(b);
    l_mult_ = Lb.dim();
    l_states_ = su2_state_count(Lb);
    r_mult_ = Rb.dim();
    r_states_ = su2_state_count(Rb);
    run_.begin_bond(m, b);
}

void Su2Report::bond_energy(const Mirror& m, int b, const std::vector<double>& e, const StateBlock& psi) {
    run_.bond_energy(m, b, e, psi);
}

void Su2Report::end_bond(const Mirror& m, int b, double e, double dw) {
    if (verbose_)
        std::fprintf(stderr,
                     "[su2] sweep %d bond %d: L %d (%d states)  R %d (%d states)  E = %.12f  dw %.2e  it %d  "
                     "%.1f s\n",
                     sweep_,
                     b,
                     l_mult_,
                     l_states_,
                     r_mult_,
                     r_states_,
                     e,
                     dw,
                     ctx_.prof.bond_iterations,
                     cprof_now() - t_bond_);
    states_kept_ = std::max(states_kept_, std::max(l_states_, r_states_));
    mult_sweep_ = std::max(mult_sweep_, std::max(l_mult_, r_mult_));
    states_sweep_ = std::max(states_sweep_, std::max(l_states_, r_states_));
    run_.end_bond(m, b, e, dw);
}

bool Su2Report::end_sweep(int sweep, bool fwd, double lam, double dw) {
    if (verbose_)
        std::fprintf(stderr,
                     "[su2] sweep %d/%d (%s): M = %d multiplets (%d states)\n",
                     sweep + 1,
                     n_sweeps_,
                     fwd ? "forward" : "backward",
                     mult_sweep_,
                     states_sweep_);
    return run_.end_sweep(sweep, fwd, lam, dw);
}

} // namespace compop
