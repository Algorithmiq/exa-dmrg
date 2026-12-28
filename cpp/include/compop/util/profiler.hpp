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

#pragma once

#include <vector>

#include "compop/util/bsprof.hpp" // kBsPhases

// The profiling of one run: its verbosity, the phase timers of its sweeps and the figures its
// summaries print. Pure observation: nothing here changes the computation.

namespace compop {

// The run's cumulative phase timers (wall seconds since its start). The process-wide counters
// (cprof buckets, bsprof phases, executor brackets, GEMM flops) are read beside them by the
// summaries.
struct SweepTimers {
    double build = 0, mv = 0, decimate = 0, grow = 0, predict = 0;
    // Wall time of the measurement hook and its hydration share. The grow row excludes them.
    double measure = 0, meas_hyd = 0;
    // The on-demand P/Q forming runs inside gpu_resident_batched_gemm, whose device brackets are
    // global — this captured share gives the formPQ row its own GPU/IO/CPU split, and the grow
    // row subtracts it (de-pollution). [h2d, gemm, kern, d2h, host-prep] + its GEMM flops.
    double fpq_rg[5] = {0, 0, 0, 0, 0}, fpq_flops = 0;
    // Same capture around build_comp (its only executor user is the comp-S device forming) —
    // the compS-form-gpu row's split + the grow row's second de-pollution term.
    double csf_rg[5] = {0, 0, 0, 0, 0}, csf_flops = 0;
    // Mode-B (P/Q never stored) accounting: the virtual doubles of every on-demand-formed block
    // P/Q store (this rank's share) — the bytes a stored-P/Q run would carry through every block
    // save/load instead. Feeds the per-sweep [pqform] price line (profiling>=2).
    double fpq_stored_doubles = 0;
    double ooc_save = 0, ooc_load = 0; // sync-OOC disk I/O (async runs report residual waits instead)
    // Each bond's matvec GEMM flops, the largest and the mean over the ranks, summed over the bonds:
    // the ratio is the imbalance the σ reduce of every bond waits for (above one rank, profiling).
    double mv_bond_max = 0, mv_bond_mean = 0;
    // The matvec by cells: each bond's cells' work on the cut's heaviest column and its mean over the
    // columns (the work counted from the terms), summed over the bonds.
    double cell_cut_max = 0, cell_cut_mean = 0;
    // The matvec by cells: seconds counting the cells' work per sector.
    double cell_walk = 0;
};

// The sweep's peak of the resident block-store split at a bond (L + R of the solve, this rank,
// doubles), the capacity figures of the sweep summary. dist: the distributed families, A/B (+P/Q
// when stored), the owned share that scales as K²M²/np. repl: cre/des + S + block H; under store
// distribution the full cre/des and S values are the owner's share (~KM²/np) and only their stubs
// (~KM) and H (~M²) sit on every rank, the floor that adding ranks cannot lower. The stub shares
// are those of the same bond.
struct StorePeaks {
    double dist = 0, repl = 0, repl_cd = 0, repl_s = 0, stub_cd = 0, stub_s = 0;
};

// The steps of the arrival probe (sweep/sweep_prof.hpp).
enum ArrivalStep { kArrSave = 0, kArrTrim, kArrPre, kArrStart, kArrBuild, kArrSteps };

struct ArrivalProbe {
    double last = -1.0;                // time of the last mark (< 0: no open interval)
    double step[kArrSteps] = {};       // this bond's step times on this rank
    double excess[kArrSteps + 1] = {}; // Σ over the bonds of (max − mean), last entry the total
    int bonds = 0;
};

// The steps of the solve probe (sweep/sweep_prof.hpp): this rank's seconds per solved bond.
enum SolveStep {
    kSolPre = 0, // the solve's start to the plan agreement: the diagonal, the guess, the plan
    kSolCtor,    // the agreement to the device vote: the executor and its operand upload
    kSolApply,   // the applies, each to its finished pipeline
    kSolGemm,    // their GEMMs
    kSolKern,    // their kernels
    kSolGraph,   // their graph builds
    kSolSigma,   // the σ reduces: the wait for the latest rank and the transfer
    kSolRest,    // the vote to the end, less the applies and the σ reduces
    kSolApplies, // the number of applies
    kSolSteps
};

struct SolveProbe {
    // The solve's start (< 0: no open solve).
    double t0 = -1.0;
    // The marks inside an open solve: entry into and exit from the plan agreement, entry into the
    // device vote.
    double t_agree = -1.0, t_agreed = -1.0, t_vote = -1.0;
    // The counters at the start (sweep/sweep_prof.cpp).
    double c0[6] = {};
    // kSolSteps per solved bond.
    std::vector<double> bonds;
    // Set a mark, inside an open solve only.
    void mark_agree(double t) {
        if (t0 >= 0.0)
            t_agree = t;
    }
    void mark_agreed(double t) {
        if (t0 >= 0.0)
            t_agreed = t;
    }
    void mark_vote(double t) {
        if (t0 >= 0.0)
            t_vote = t;
    }
};

// The sweep's maxima of the [vram2] components and the least free device memory seen.
struct Vram2Peaks {
    double max[8] = {};
    double min_free = -1.0;
    bool any = false;
};

class Profiler {
public:
    Profiler() = default;
    // level: 0 warnings only, 1 the setup, the warm-up and per-sweep summaries, 2 also the per-bond
    // lines, 3 also the deep diagnostics; root: this rank prints.
    Profiler(int level, bool root) : level_(level), root_(root) {}

    int level() const { return level_; }
    bool on() const { return level_ >= 1; } // the timers, on every rank
    bool per_bond() const { return root_ && level_ >= 2; }
    bool deep() const { return root_ && level_ >= 3; }
    // The level the per-bond markers of this rank print at: the run's on rank 0, else 0.
    int print_level() const { return root_ ? level_ : 0; }

    SweepTimers tim;
    StorePeaks store;
    ArrivalProbe arrival;
    SolveProbe solve;
    Vram2Peaks vram2;
    double cost_prev[kBsPhases] = {}; // the bsprof phases at the previous cost dump
    int bond_iterations = 0;          // the Davidson iterations of the last bond solve

private:
    int level_ = 0;
    bool root_ = false;
};

} // namespace compop
