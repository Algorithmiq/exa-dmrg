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

#include <cstddef>
#include <vector>

#include "compop/matvec/plan.hpp"
#include "compop/memory/forecast.hpp"
#include "compop/memory/planner.hpp"
#include "compop/memory/shape.hpp"
#include "compop/util/run_context.hpp"

// Device sizes of a bond's matvec: the sets of a compiled plan as its executor allocates them, and
// the formed complementary operators from block shapes for a bond whose matvec is not built yet.

namespace compop {

struct SymmetryRules;
struct BoxShape;

class GpuBondCtx;

// What the executor of a compiled plan holds on the device (doubles).
struct MatvecDevice {
    std::size_t op = 0;     // d_op: the uploaded, the formed and the copied operands
    std::size_t work = 0;   // Ψ, σ, U and V
    std::size_t desc = 0;   // the GEMM, reduction and forming descriptors (bytes)
    std::size_t window = 0; // the rolling forming window
    std::size_t fcache = 0; // the pinned host cache of the rolling window
};
// The sets of the executor of p over op_ctx (nullptr: no operator context), without building it.
// kcap: the columns per apply (Ψ, σ, U and V held that many times, and the stage pointers of more
// than one column).
MatvecDevice estimate_matvec_device(const MatvecPlan& p, const GpuBondCtx* op_ctx, int kcap = 1);

// This rank's figures of the bond's second agreement from its compiled plan: whether it forms
// rolling, whether its executor releases the cre/des region, and the device memory left for the
// Davidson once the executor is built (the memory free now, less the executor's sets and a cre/des
// stream's reserve, plus what the executor releases), without and with the cre/des region.
SolveAgreement solve_figures(const MatvecPlan& p, const MatvecDevice& d);

// The executor's sets from its construction until the grow releases them: d_op (exact), the work
// buffers with the descriptors (a bound) and the rolling window (exact).
void forecast_matvec(const MatvecDevice& d, MemForecast& f);

// The complementary P and Q factors the matvec forms on the block X grown by its dot, over the
// orbitals outside both (`externals`): per output key this rank owns, one factor per distinct dot
// operator of its recipe — one creation or annihilation on X, or X's identity (a diagonal block per
// sector) where both summed orbitals sit on the dot. `sys_side`: X is the system block, whose dot
// order merges the two same-spin P factors into one. Every allowed sector pair counts. In SU2 mode
// the keys are the rules' key channels and the factors the reduced operators of the SU(2) recipe.
std::size_t estimate_formed_pq_doubles(const RunContext& run,
                                       const BlockShape& X,
                                       const std::vector<int>& externals,
                                       bool sys_side,
                                       int rank,
                                       int np);

// The complementary S factors of the block X grown by its dot over `externals`: per key (orbital,
// spin) this rank owns, one factor per distinct dot operator of its recipe, each the sector pairs
// its shift (SU2: its rank) allows. With the S split (split) the parts are placed by cost, so a
// rank's share is bounded by the even share of all keys plus one key.
std::size_t estimate_comp_s_doubles(const RunContext& run,
                                    const BlockShape& X,
                                    const std::vector<int>& externals,
                                    bool sys_side,
                                    int rank,
                                    int np,
                                    bool split = false);
// The windows of panel k of a row box `box` (box_windows) of one comp-S key of spin s of block X's half
// (sys_side: the system half): the factors estimate_comp_s_doubles counts for a key, each block cut to
// its windows, what a rank holds of the key as the normal side's S′ panels (Config::s_panels).
std::size_t estimate_comp_s_panel_doubles(const RunContext& run,
                                          const BlockShape& X,
                                          bool sys_side,
                                          int s,
                                          const BoxShape& box,
                                          int k);

// d_op of a bond's matvec from its block shapes, before the bond is built: the blocks it forms
// and the blocks it uploads. Formed: the complementary P/Q factors of the complementary block
// (the resident P/Q outputs are read in place), the complementary S factors of both blocks where
// the matvec forms them (not comp_s_before_matvec), and in SU2 mode the factors of H's coupling to
// the dot. Uploaded: both blocks' identity, parity and H; their cre/des unless the cre/des region
// holds them (a region that leaves before the solve gives the term operands copies); the normal
// block's owned A/B and, on one rank or in SU2 mode, the other block's as forming sources, unless
// the stash or the A/B window holds them; the stored S the forming and the dot coupling read; the
// owned complementary S factors formed before the matvec. Every recipe term counts, so integrals
// that vanish make it an upper bound.
struct MatvecOpIn {
    const BlockShape* L = nullptr;        // the block {0..b-1} (null or empty: the vacuum)
    const BlockShape* R = nullptr;        // the block {b+2..K-1} (null or empty: the vacuum)
    int b = 0, K = 0;                     // the bond (dots b and b+1) of a chain of K orbitals
    bool cd_region = false;               // both blocks' cre/des are read from the cre/des region
    bool cd_copies = false;               // that region leaves before the solve (released or streamed)
    bool ab_resident[2] = {false, false}; // L's / R's owned A/B are read from the stash or the A/B window
    int rank = 0, np = 1;
};
// The result of estimate_matvec_op: what the matvec forms and what it uploads into d_op.
struct MatvecOpShape {
    std::size_t formed = 0, upload = 0; // doubles
    // with the fine forming (Config::cd_fine) under row boxes, the rows of the grid row's formed blocks this rank
    // forms beside the stream: about one share of the formed P/Q dot extension (doubles)
    std::size_t fine = 0;
};
MatvecOpShape estimate_matvec_op(const RunContext& run, const MatvecOpIn& in);

// Whether the bond forms the complementary S on the device before the matvec, from its residual
// sources, and uploads the completed factors: above one rank, and in SU2 mode on any number.
bool comp_s_before_matvec(const SymmetryRules& rules, int np);
// The complementary S factors of both halves this rank holds (doubles): what that forming
// downloads.
std::size_t estimate_comp_s_download(const RunContext& run, const MatvecOpIn& in);

} // namespace compop
