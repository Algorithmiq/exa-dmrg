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

// The memory model of a bond: the sets a bond allocates on the device and in host memory,
// each sized from the block shapes, the budgets and what is resident already, and the phases it
// lives through. The bond fills it in steps as the figures become known, each before the sets it
// adds are allocated: the blocks at the bond's start, the matvec once its plan is compiled
// (matvec/estimate.hpp), the Davidson at the solve, the grow once the decimation has chosen the
// kept block. Private to cpp/src/compop.
#pragma once

#include <cstddef>
#include <vector>

#include "compop/memory/forecast.hpp"
#include "compop/memory/shape.hpp"

namespace compop {

struct Config;
struct RunContext;

// The bond's sets up to the solve.
struct BondBlocksIn {
    int rank = 0, np = 1;
    std::size_t total = 0;                        // device memory (bytes), for the size rules
    std::size_t staging_pinned = 0;               // pinned staging held (bytes, grows within a run)
    std::size_t pair_pinned = 0;                  // of that, the d_op upload's pinned pair (bytes)
    std::size_t psi = 0;                          // the two-site state (doubles)
    std::size_t dense = 0;                        // the device eigensolver's buffers held (bytes)
    std::size_t carry_exec = 0;                   // the executor pool held from the previous bond (bytes)
    std::size_t carry_scratch = 0;                // the region scratch held from the previous bond (bytes)
    std::size_t carry_op = 0, carry_work = 0;     // the previous bond's matvec pool when it did not grow (bytes)
    std::size_t carry_window = 0;                 // and its rolling window (bytes)
    std::size_t scratch_hwm = 0;                  // the largest region scratch slot so far (bytes)
    bool cd_device = false;                       // the cre/des region of the solve window lives on the device
    std::size_t cd_cap = 0;                       // bytes the cre/des region holds from an earlier bond
    const BlockShape* ab[2] = {nullptr, nullptr}; // the blocks the A/B window holds (null: none)
    bool ab_device = false;                       // the A/B window is a device region
    bool ab_released = false;                     // the matvec reads nothing from it: released before the solve
    std::size_t stash_in = 0;                     // bytes of the incoming stash
    const BlockShape* comp = nullptr;             // the complementary block (null: none or the vacuum)
    std::vector<int> comp_ext;                    // the orbitals outside it
    bool comp_ab_stashed = false;                 // its A/B are read from the stash
    // the matvec by row boxes with ab_panels: the normal block's A/B panels this rank holds and the windows it
    // sends to them (doubles, forecast_ab_panels) in place of the row's A/B whole
    bool ab_panels = false;
    std::size_t ab_panel_held = 0, ab_panel_sent = 0;
    // with s_panels: the normal side's S′ panels this rank holds (doubles, forecast_s_panels)
    std::size_t s_panels = 0;
    // with S held by row tiles: this rank's windows of the S keys of the dots (doubles, forecast_s_tiles)
    std::size_t s_tiles = 0;
    long forming_budget = 0;        // the P/Q forming chunk budget (doubles)
    long pq_slab = 0;               // the P/Q forming slab budget (doubles, np > 1)
    long comps_slab = 0;            // the comp-S slab budget (doubles)
    long comps_residual = 0;        // the comp-S residual source budget (doubles)
    long stack_budget = 0;          // the stacked forming budget (doubles)
    int s_inflight = 2;             // comp-S slabs in flight
    bool comps_device = false;      // the comp-S is formed on the device before the matvec
    std::size_t comps_download = 0; // what that forming downloads on one rank (doubles)
};
// With S held by row tiles: the windows rank holds of the S keys of the dots of bond b on a chain of K sites
// between L and R (the S of orbital b in L, of b + 1 in R; doubles), on the device from the build through the
// solve.
std::size_t forecast_s_tiles(const RunContext& run, const BlockShape& L, const BlockShape& R, int b, int K, int rank);
// Adds those sets to f for the bond between the blocks L and R (empty: the vacuum).
void forecast_bond_blocks(const RunContext& run,
                          const BlockShape& L,
                          const BlockShape& R,
                          const BondBlocksIn& in,
                          MemForecast& f);

// Whether the cre/des region of the solve window between L and R (empty: the vacuum) streams or is
// released before the solve, by the configuration or its size against `total` device bytes.
bool cd_region_leaves(const RunContext& run, const BlockShape& L, const BlockShape& R, int np, std::size_t total);

// The Davidson's subspace of up to `maxdim` columns over Ψ of n doubles, k roots and kcap columns
// per apply (parts > 0: a rank's rows of a windowed matvec's windows). It replaces a Davidson set f
// holds.
void forecast_davidson(int maxdim, long n, int np, MemForecast& f, int k = 1, int kcap = 1, std::size_t parts = 0);

// The grow of X into Y over `ext` (the orbitals outside Y): the outgoing stash, the grow's
// context, its executor pool and its slab scratch.
struct GrowIn {
    int rank = 0, np = 1;
    bool stash_in = false;       // X's A/B are read from the incoming stash
    bool cd_region = false;      // X's cre/des are read from the cre/des region
    std::size_t stash_cap = 0;   // the stash budget (doubles)
    long grow_res = 0;           // the grow executor's chunk budget (doubles)
    long comps_slab = 0;         // the S/H slab budget (doubles)
    std::size_t scratch_hwm = 0; // the largest region scratch slot so far (bytes)
    std::size_t psi = 0;         // the bond's two-site state (doubles)
    bool ab_streamed = false;    // the A/B the stash does not hold go to the pager as they complete
    bool s_from_mv = false;      // the grown S comes from the matvec's S' (grow_s_mv): H alone is completed
    std::size_t kept_s = 0;      // this rank's kept S' (doubles), held from the matvec to the grow
    bool s_split = false;        // the kept S' is split into parts over the ranks
    bool panels = false;         // the growth by panels (Config::grow_panels): the rows its panel reads
};
// Adds the grow's sets to f; ext_x and ext_y are the orbitals outside X and Y.
void forecast_grow(const RunContext& run,
                   const BlockShape& X,
                   const std::vector<int>& ext_x,
                   const BlockShape& Y,
                   const std::vector<int>& ext_y,
                   const GrowIn& in,
                   MemForecast& f);
// forecast_grow with the outgoing stash only where the grow's device peak with it stays within
// `device` (the device memory the run's allocations may take; 0: no bound). Returns the stash cap
// the grow takes: in.stash_cap, or 0.
std::size_t forecast_grow_placed(const RunContext& run,
                                 const BlockShape& X,
                                 const std::vector<int>& ext_x,
                                 const BlockShape& Y,
                                 const std::vector<int>& ext_y,
                                 GrowIn in,
                                 MemForecast& f,
                                 std::size_t device);

// A warm-up grow of X into Y on the device, all of it in the warm-up phase: what the previous grow
// left (its executor pool and slab scratch), the staging, the cre/des region of X the grow reads
// unless it streams, and the grow's own sets; the grown A/B that fit the stash budget stay in the
// grow's own context until it ends.
struct WarmupGrowIn {
    GrowIn grow;
    std::size_t total = 0;          // device memory (bytes), for the size rules
    std::size_t staging_pinned = 0; // pinned staging held (bytes)
    std::size_t carry_exec = 0;     // the executor pool held from the previous grow (bytes)
    std::size_t carry_scratch = 0;  // the region scratch held from the previous grow (bytes)
    bool cd_device = false;         // the cre/des region lives on the device
};
// Adds the warm-up grow's sets to f.
void forecast_warmup_grow(const RunContext& run,
                          const BlockShape& X,
                          const std::vector<int>& ext_x,
                          const BlockShape& Y,
                          const std::vector<int>& ext_y,
                          const WarmupGrowIn& in,
                          MemForecast& f);

// Host memory of a bond: the process's resident memory at the run's start, the blocks the bond
// holds in host memory and the Ψ-sized vectors of the solve; parts > 1: the bond's Ψ distributed
// over that many ranks (Config::psi_dist); diag > 0: the doubles of the diagonal when it is not held
// whole (a windowed solve's window buffers), else the diagonal and its packed form.
void forecast_host(std::size_t base,
                   std::size_t blocks,
                   std::size_t psi,
                   MemForecast& f,
                   int k = 1,
                   int parts = 1,
                   std::size_t diag = 0);
// Whether bond b of a chain of K sites keeps its Ψ distributed after the solve (BondOps::parts).
bool psi_parts_at(const RunContext& run, int b, int K, bool frozen);

} // namespace compop
