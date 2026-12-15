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

// The warm-up: the blocks a run's first sweep reads, built before it. Private to cpp/src/compop.
#pragma once

#include <functional>
#include <vector>

#include "compop/core/quantum_number.hpp"
#include "compop/memory/forecast.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/sweep/chain_store.hpp"
#include "compop/sweep/start_state.hpp"
#include "compop/sweep/sweep_prof.hpp"

namespace compop {

// Where a warm-up step's isometry comes from. It caps the block grown by site k from X (the
// environment block R[k+1], or the system block L[k-1] when sys) and is stored in the chain as the
// isometry of site k.
class WarmupSeeder {
public:
    virtual ~WarmupSeeder() = default;
    // tp: the start of the step's timing; a seeder that builds books its share to the build timer
    // and moves tp on.
    virtual void seed(ChainStore& store, const RenormBlock& X, int k, bool sys, double& tp) = 0;
    // Whether the isometries are given (a trial chain) rather than derived from the blocks: then no
    // step needs a grown block's full operators.
    virtual bool given() const = 0;
    // The untruncated basis labels of the last derived step, for the debug line; empty without.
    virtual const std::vector<SZ>& raw_qn() const { return none_; }

private:
    std::vector<SZ> none_;
};

// The cold seed, environment side: the low-energy basis of the grown block's Hamiltonian, at most
// `cap` states (multiplets in SU(2)) chosen around the target filling (lowest_h_eigvecs). Only that
// one operator is built, densified for the per-sector eigensolve, which runs on the CPU; a lossless
// step keeps every state but still yields a real isometry. In SU(2) the operator is the H-only grow
// over the lossless coupled basis (grow_h_only, on the device when the run has one), the spins
// the rest of the chain cannot balance to the target are not candidates (SymmetryRules::spin_cap),
// and a step that fits the cap keeps the lossless coupled basis as it is.
class BlockHSeeder : public WarmupSeeder {
public:
    // With the configuration's debug switch, rank 0 keeps each step's untruncated labels for the
    // debug line. two_s: the target's second label.
    BlockHSeeder(const RunContext& ctx, const Integrals& ints, int K, int n_elec, int two_s, int cap);
    void seed(ChainStore& store, const RenormBlock& X, int k, bool sys, double& tp) override;
    bool given() const override { return false; }
    const std::vector<SZ>& raw_qn() const override { return raw_qn_; }

private:
    // The spin-adapted seed of step k, the filling n_target.
    void seed_su2(ChainStore& store, const RenormBlock& X, int k, int n_target, double& tp);

    const RunContext& ctx_;
    const Integrals& ints_;
    int K_, n_elec_, two_s_, cap_;
    bool debug_, prof_;
    SweepTimers& tim_;
    std::vector<SZ> raw_qn_;
};

// The trial seed: the isometries of a supplied chain, read from the pager out of core. The chain is
// self-consistent by construction (the block dimension of site k is the kept dimension of the site
// before it, 4 at the chain end), so an isometry that does not fit its block means the chain does
// not belong to this run: a hard error, not a renormalization against the wrong basis.
class ChainSeeder : public WarmupSeeder {
public:
    void seed(ChainStore& store, const RenormBlock& X, int k, bool sys, double& tp) override;
    bool given() const override { return true; }
};

// Builds the blocks the first sweep reads and leaves them on the pager out of core. A fresh run
// grows the environment blocks leftward from {K-1}, capping each grown block to the seed
// dimension, which keeps the warm-up O(M) instead of the lossless 4^(K-k); a trial start from an
// environment chain does the same with the given isometries. A trial start from a system chain is
// the mirror image: it grows the left blocks rightward from {0} with the given isometries, as the
// forward sweep grows them, and the run starts backward at bond K-2. A plain resume needs no
// warm-up. With given isometries the grow runs as the sweep's does (on the device, this rank's
// A/B only, the P/Q left to the consuming bond); a cold warm-up grows on the host, a spin-adapted
// one on the device as well, so its blocks are owner-split like the sweep's. Where the sweep's
// growth keeps S divided by rows (grow_keeps_s_rows), every block the warm-up leaves holds its S so:
// the single-site blocks at the chain ends and the host growth's blocks take the holders of the
// panel rule after the warm-up's last read of them.
//
// The warm-up's dense steps are not OpenMP-parallelized, so it runs with threaded BLAS; the
// sweep, which parallelizes its own block-sparse work, runs BLAS on one thread.
class Warmup {
public:
    // The cre/des window of a grow from X onto `site` (sys: a system block).
    using GrowWindow = std::function<void(RenormBlock& X, bool sys, int site)>;
    // The warm-up of a K-site chain into `store`; with `device` the grows may run on the device, and
    // `window` is called before every device grow. The referenced objects must outlive the warm-up.
    Warmup(const RunContext& ctx, int K, const Integrals& ints, ChainStore& store, bool device, GrowWindow window);

    // The warm-up `start` needs, with its isometries from `seeder`; whether one ran. Collective.
    bool run(const StartState& start, WarmupSeeder& seeder);
    // The phase boundary before the sweep: the warm-up's freed heap goes back to the OS, BLAS to
    // one thread.
    void finish();

private:
    // The environment blocks R[K-1] down to R[1], and the single-site block L[0].
    void grow_env(WarmupSeeder& seeder);
    // The system blocks L[0] up to L[K-3], and the single-site block R[K-1].
    void grow_sys(WarmupSeeder& seeder);
    // Grow block k of one side from X through its isometry.
    void grow(bool sys, int k, RenormBlock& X, bool given);
    // Whether the grows with given (or derived) isometries run on the device.
    bool device_grow(bool given) const;
    // Whether the sweep's growth keeps S divided by rows, and with it every block of the warm-up.
    bool rows() const;
    // Block k of one side with its S held by rows (hold_s_rows): the holders the panel rule gives its
    // isometry (host_rows_), the identity over the dot states at a chain end. Collective.
    void hold_rows(bool sys, int k);
    // Whether the sweep's growth keeps S as row tiles, and with it every block of the warm-up.
    bool tiles() const;
    // Block k of one side, in memory and read by the warm-up for the last time, with its S held by row tiles
    // (compop_s_tiles_hold), with cd_rows its cre too, saved again. Collective.
    void hold_tiles(bool sys, int k);
    // With cd_rows on the S tiles: the cre of X held by row tiles (compop_cre_tiles_hold). Collective.
    void hold_cre_tiles(RenormBlock& X);
    // Restores the A/B values of block i of `side` that the A/B offload stubbed.
    void hydrate(RenormBlock& X, char side, int i);
    // The device grow's forecast: the memory report's warm-up record (sweep -1) and a warning when it
    // exceeds the device memory the planner may use.
    void forecast(bool sys, int k, const BlockC& C, const std::vector<int>& ext);

    const RunContext& ctx_;
    int K_;
    const Integrals& ints_;
    ChainStore& store_;
    bool use_gpu_, prof_;
    SweepTimers& tim_;
    GrowWindow window_;
    MemForecast forecast_;
    bool reported_ = false; // a warm-up record is pending in the memory report
    // By site: the holders the panel rule gives a host-grown block's isometry, taken when the growth has it in
    // memory (out of core the isometry then goes to the pager).
    std::vector<std::vector<int>> host_rows_;
};

} // namespace compop
