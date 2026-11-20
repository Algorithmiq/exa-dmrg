// The memory model of a U(1) bond: the sets a bond allocates on the device and in host memory,
// each sized from the block shapes, the budgets and what is resident already, and the phases it
// lives through. The bond fills it in steps as the figures become known, each before the sets it
// adds are allocated: the blocks at the bond's start, the matvec once its plan is compiled
// (matvec/estimate.hpp), the Davidson at the solve, the grow once the decimation has chosen the
// kept block. Private to src/compop.
#pragma once

#include <cstddef>
#include <vector>

#include "compop/memory/forecast.hpp"
#include "compop/memory/shape.hpp"

namespace compop {

struct Config;

// The bond's sets up to the solve.
struct BondBlocksIn {
    int rank = 0, np = 1;
    std::size_t total = 0;                        // device memory (bytes), for the size rules
    std::size_t staging_pinned = 0;               // pinned staging held (bytes, grows within a run)
    std::size_t psi = 0;                          // the two-site state (doubles)
    bool ab_offload = false;                      // the A/B host offload is on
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
    long forming_budget = 0;                      // the P/Q forming chunk budget (doubles)
    long pq_slab = 0;                             // the P/Q forming slab budget (doubles, np > 1)
    long comps_slab = 0;                          // the comp-S slab budget (doubles)
    long comps_residual = 0;                      // the comp-S residual source budget (doubles)
    long stack_budget = 0;                        // the stacked forming budget (doubles)
    int s_inflight = 2;                           // comp-S slabs in flight
};
// Adds those sets to f for the bond between the blocks L and R (empty: the vacuum).
void forecast_bond_blocks(const Config& cfg,
                          const BlockShape& L,
                          const BlockShape& R,
                          const BondBlocksIn& in,
                          MemForecast& f);

// Whether the cre/des region of the solve window between L and R (empty: the vacuum) streams or is
// released before the solve, by the configuration or its size against `total` device bytes.
bool cd_region_leaves(const Config& cfg, const BlockShape& L, const BlockShape& R, int np, std::size_t total);

// The Davidson's subspace of up to `maxdim` columns over Ψ of n doubles, k roots and kcap columns
// per apply. It replaces a Davidson set f holds.
void forecast_davidson(int maxdim, int n, int np, MemForecast& f, int k = 1, int kcap = 1);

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
};
// Adds the grow's sets to f; ext_x and ext_y are the orbitals outside X and Y.
void forecast_grow(const BlockShape& X,
                   const std::vector<int>& ext_x,
                   const BlockShape& Y,
                   const std::vector<int>& ext_y,
                   const GrowIn& in,
                   MemForecast& f);
// forecast_grow with the outgoing stash only where the grow's device peak with it stays within
// `device` (the device memory the run's allocations may take; 0: no bound). Returns the stash cap
// the grow takes: in.stash_cap, or 0.
std::size_t forecast_grow_placed(const BlockShape& X,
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
void forecast_warmup_grow(const Config& cfg,
                          const BlockShape& X,
                          const std::vector<int>& ext_x,
                          const BlockShape& Y,
                          const std::vector<int>& ext_y,
                          const WarmupGrowIn& in,
                          MemForecast& f);

// A spin-adapted bond's device sets at its top: the staging, and what the previous bond left until
// the build frees it (its grow's executor pool; a bond that did not grow, its matvec pool).
struct Su2BondIn {
    std::size_t staging_pinned = 0;           // pinned staging held (bytes)
    std::size_t carry_exec = 0;               // the executor pool held (bytes)
    std::size_t carry_op = 0, carry_work = 0; // the matvec pool held (bytes)
    std::size_t carry_window = 0;             // its rolling window (bytes)
};
// Adds those sets to f.
void forecast_su2_bond(const Su2BondIn& in, MemForecast& f);
// The spin-adapted grow of a source block of `source` stored doubles: its device context (at most
// the block's operators and the `extra` doubles of the isometry, the identity and the parity) and
// the executor pool its budget caps, held into the next bond's top.
void forecast_su2_grow(std::size_t source, std::size_t extra, long grow_res, MemForecast& f);

// Host memory of a bond: the process's resident memory at the run's start, the blocks the bond
// holds in host memory and the Ψ-sized vectors of the solve.
void forecast_host(std::size_t base, std::size_t blocks, std::size_t psi, MemForecast& f, int k = 1);

} // namespace compop
