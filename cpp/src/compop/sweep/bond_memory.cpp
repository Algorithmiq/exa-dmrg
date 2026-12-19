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

#include "compop/sweep/bond_memory.hpp"

#include <algorithm>

#include "compop/algebra/dotblocks.hpp" // comp_pq_resident_doubles, comp_pq_max_slab_doubles
#include "compop/core/symmetry.hpp"
#include "compop/memory/phase_table.hpp"
#include "compop/renorm/estimate.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/store/estimate.hpp"
#include "compop/util/config.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

namespace {

constexpr std::size_t kD = sizeof(double);
constexpr std::size_t kTrim = std::size_t{4} << 30;                // the region scratch kept at a bond's top
constexpr std::size_t kHostRegionStaging = std::size_t{512} << 20; // the device staging's cap
constexpr std::size_t kUploadLane = std::size_t{128} << 20;        // the upload lane's two pinned buffers
constexpr std::size_t kOpStage = std::size_t{32} << 20;            // one buffer of the d_op upload's pinned pair
constexpr std::size_t kFamilyStaging = std::size_t{64} << 20;      // the grow's family tables: two pinned pieces

// The phases from `first` through `last`.
constexpr unsigned span(MemPhase first, MemPhase last) {
    return phase_span(first, last);
}

// Doubles of the isometry blocks from X to Y: the (block sector, kept sector) pairs a dot state
// joins (the kept label among those the block and the dot labels combine to).
std::size_t isometry_doubles(const SymmetryRules& rules, const BlockShape& X, const BlockShape& Y) {
    std::size_t n = 0;
    for (int a = 0; a < rules.n_dot_states; ++a)
        for (const SecRange& x : X.secs)
            for (const SecRange& y : Y.secs)
                if (x.len && y.len && rules.fuses_to(x.q, rules.dot_qn(a), y.q))
                    n += static_cast<std::size_t>(x.len) * y.len;
    return n;
}

} // namespace

void forecast_bond_blocks(const RunContext& run,
                          const BlockShape& L,
                          const BlockShape& R,
                          const BondBlocksIn& in,
                          MemForecast& f) {
    const Config& cfg = run.cfg;
    const unsigned bond = span(MemPhase::Hydrate, MemPhase::Predict);
    // What the bond finds on the device and in pinned memory: the staging (the device buffer grows
    // up to its cap), the device eigensolver's buffers, and the previous grow's pool and slab
    // scratch until this bond's top frees the pool and trims the scratch.
    f.add_phases(MemTag::Staging, kHostRegionStaging, bond, MemFigure::Cap);
    if (in.np > 1) { // the regions of the bond pass the pinned bounce
        f.add_phases(MemTag::Staging, in.staging_pinned + kHostRegionStaging, bond, MemFigure::Cap, MemKind::Pinned);
    }
    else {
        // one rank: the upload lane (the A/B window, the bond contexts' uploads and the stash park
        // take it from the first bond on) and the grow's family tables, from the matvec the d_op
        // upload's pair, from the solve the bounce the Davidson reads its diagonal through (the grow's
        // downloads may grow it)
        std::size_t blk = 0; // the largest operand block
        for (const BlockShape* X : {&L, &R})
            for (const SecRange& r : X->secs)
                blk = std::max(blk, static_cast<std::size_t>(r.len) * r.len);
        const std::size_t lane = kUploadLane + kFamilyStaging;
        const std::size_t pair = 2 * std::max(kOpStage, blk * kD);
        const std::size_t diag = std::min(kHostRegionStaging, in.psi * kD);
        const std::size_t held = in.staging_pinned;
        // the comp-S forming before the matvec downloads its factors through a pinned stage of its
        // own, which grows next to the pinned buffers held already
        const std::size_t sdl = in.comps_device ? std::min(kHostRegionStaging, in.comps_download * kD) : 0;
        const std::size_t held_s = held + sdl;
        // the d_op upload's pair, as far as it is not held yet, comes on top of the pinned buffers held
        const std::size_t held_mv = held_s + (pair > in.pair_pinned ? pair - in.pair_pinned : 0);
        f.add(MemTag::Staging,
              std::max(held, lane),
              MemPhase::Hydrate,
              sdl > 0 ? MemPhase::FormPQ : MemPhase::CompS,
              MemFigure::Cap,
              MemKind::Pinned);
        if (sdl > 0)
            f.add(MemTag::Staging,
                  std::max(held_s, lane + pair + sdl),
                  MemPhase::CompS,
                  MemPhase::CompS,
                  MemFigure::Cap,
                  MemKind::Pinned);
        f.add(MemTag::Staging,
              std::max(held_mv, lane + pair + sdl),
              MemPhase::Matvec,
              MemPhase::Matvec,
              MemFigure::Cap,
              MemKind::Pinned);
        f.add(MemTag::Staging,
              std::max(held_mv, lane + pair + diag + sdl),
              MemPhase::Davidson,
              MemPhase::Measure,
              MemFigure::Cap,
              MemKind::Pinned);
        f.add(MemTag::Staging,
              std::max(held_mv, lane + pair + diag + sdl),
              MemPhase::Grow,
              MemPhase::Predict,
              MemFigure::Cap,
              MemKind::Pinned);
    }
    f.add_phases(MemTag::Dense, in.dense, bond, MemFigure::Exact);
    f.add(MemTag::ExecPool, in.carry_exec, MemPhase::Hydrate, MemPhase::Hydrate, MemFigure::Exact);
    f.add(MemTag::RegionScratch, in.carry_scratch, MemPhase::Hydrate, MemPhase::Hydrate, MemFigure::Exact);
    // A bond that did not grow leaves its matvec pool to this bond's build.
    f.add(MemTag::OpPool, in.carry_op, MemPhase::Hydrate, MemPhase::Hydrate, MemFigure::Exact);
    f.add(MemTag::MatvecWork, in.carry_work, MemPhase::Hydrate, MemPhase::Hydrate, MemFigure::Exact);
    f.add(MemTag::FormWindow, in.carry_window, MemPhase::Hydrate, MemPhase::Hydrate, MemFigure::Exact);
    // The cre/des region of the solve window: whole, or streamed slice by slice; released before
    // the solve by the configuration or its size. It keeps the capacity of an earlier bond.
    if (in.cd_device) {
        const std::size_t need =
            estimate_cd_region_doubles(run.sym, L.empty() ? nullptr : &L, R.empty() ? nullptr : &R) * kD;
        const bool stream = cfg.cd_stream != 0 && in.np > 1 && (cfg.cd_stream == 1 || need * 8 >= in.total);
        if (!stream) {
            const bool release = in.np > 1 && cfg.cd_release != 0 && (cfg.cd_release == 1 || need * 8 >= in.total);
            f.add_phases(MemTag::CdRegion,
                         std::max(in.cd_cap, need),
                         release ? span(MemPhase::Hydrate, MemPhase::Matvec) : bond,
                         MemFigure::Exact);
        }
    }
    // The A/B window: the owned A/B pairs of the blocks the host does not hold whole.
    if (in.ab_device) {
        std::size_t ab = in.ab_cre;
        for (const BlockShape* X : in.ab)
            if (X)
                ab += estimate_ab_owned_doubles(run, *X, in.rank, in.np);
        f.add_phases(MemTag::AbRegion,
                     ab * kD,
                     in.ab_released ? span(MemPhase::Hydrate, MemPhase::Matvec) : bond,
                     MemFigure::Bound);
    }
    // The incoming stash, until the grow consumes it (a parked one leaves the device for the solve).
    f.add(MemTag::Stash, in.stash_in, MemPhase::Hydrate, MemPhase::Grow, MemFigure::Bound);
    if (!in.comp)
        return;
    // The complementary block's formed P and Q and their A/B sources, from the forming through the
    // solve; above one rank this rank's share (at least one double each).
    const BlockShape& X = *in.comp;
    std::size_t pq = 0;
    for (bool p : {true, false}) {
        const std::size_t d = comp_pq_resident_doubles(run, X.secs, in.comp_ext, p, in.rank, in.np);
        pq += in.np > 1 ? std::max<std::size_t>(d, 1) : d;
    }
    f.add(MemTag::FormedPQ, pq * kD, MemPhase::FormPQ, MemPhase::Davidson, MemFigure::Exact);
    // The matvec by cells: the normal block's A/B of the row's pairs, replicated on the row from the
    // comp-S forming through the solve (what every rank of the row owns).
    if (in.np > 1 && run.dist.cells()) {
        const BlockShape* N = in.comp == &R ? &L : in.comp == &L ? &R : nullptr;
        if (N) {
            const Grid g = run.dist.grid();
            const int row = g.row_of(in.rank);
            std::size_t rep = 0;
            for (int c = 0; c < g.cols; ++c)
                rep += estimate_ab_owned_doubles(run, *N, g.at(row, c), in.np);
            f.add(MemTag::BondCtx,
                  std::max<std::size_t>(rep, 1) * kD,
                  MemPhase::CompS,
                  MemPhase::Davidson,
                  MemFigure::Bound);
        }
    }
    // The complementary block's A/B the forming uploads: as its values form, after the comp-S forming
    // when the matvec plan compiles beside it, unless the spin-adapted comp-S forming reads them first.
    if (!in.comp_ab_stashed) {
        const bool late = cfg.matvec_plan_async != 0 && !run.sym.spin_adapted();
        f.add_phases(MemTag::BondCtx,
                     estimate_ab_owned_doubles(run, X, in.rank, in.np) * kD,
                     late ? span(MemPhase::FormPQ, MemPhase::FormPQ) | span(MemPhase::Matvec, MemPhase::Davidson)
                          : span(MemPhase::FormPQ, MemPhase::Davidson),
                     MemFigure::Bound);
    }
    // The forming's executor pool and, above one rank, the slab slots of the P/Q forming and the
    // comp-S completion (one pool of slots, trimmed only once the matvec is set up), the comp-S
    // context and the stacked-forming scratch. Budgets cap them.
    const std::size_t hwm = in.scratch_hwm;
    f.add(MemTag::ExecPool,
          2 * static_cast<std::size_t>(std::max(in.forming_budget, 0L)) * kD,
          MemPhase::FormPQ,
          MemPhase::Matvec,
          MemFigure::Cap);
    const bool columns = in.np > 1 && comp_pq_columns(run);
    if (columns) { // the column path's buffers, held through the P and the Q forming
        std::size_t col = 0, src = 0;
        for (bool p : {true, false}) {
            const std::array<std::size_t, 2> d =
                comp_pq_column_doubles(run, X.secs, X.orbs, in.comp_ext, p, in.pq_slab, in.rank);
            col = std::max(col, d[0]);
            src = std::max(src, d[1]);
        }
        f.add(MemTag::ColRegion, col * kD, MemPhase::FormPQ, MemPhase::FormPQ, MemFigure::Bound);
        f.add(MemTag::SrcSlices, src * kD, MemPhase::FormPQ, MemPhase::FormPQ, MemFigure::Bound);
    }
    if (in.np > 1) {
        std::size_t slab = 0;
        if (!columns)
            for (bool p : {true, false})
                slab = std::max(slab, comp_pq_max_slab_doubles(run, X.secs, in.comp_ext, p, in.pq_slab) * kD);
        const std::size_t slots = static_cast<std::size_t>(std::max(2, std::min(in.s_inflight, 8)));
        const std::size_t comps = static_cast<std::size_t>(std::max(in.comps_slab, 0L)) * kD;
        f.add(MemTag::RegionScratch,
              std::max({std::min(in.carry_scratch, kTrim), 2 * std::max(hwm, slab), slots * std::max(hwm, comps)}),
              MemPhase::FormPQ,
              MemPhase::Matvec,
              MemFigure::Cap);
    }
    // the column path of the comp-S forming: at most two slabs of the comp-S budget (formed and
    // laid out by member), a row's piece of one, this rank's rows twice (gathered and placed), and
    // the sources received (twice: as received and by source group) and sent within the budget; the
    // forming raises them to its layout's figures before it allocates them
    if (in.np > 1 && in.comps_device && comp_s_by_columns(run)) {
        const std::size_t b = static_cast<std::size_t>(std::max(in.comps_slab, 1L));
        const std::size_t rows = static_cast<std::size_t>(std::max(run.dist.grid().rows, 1));
        f.add(MemTag::ColRegion,
              (2 * b + b / rows + 2 * in.comps_download) * kD,
              MemPhase::CompS,
              MemPhase::CompS,
              MemFigure::Cap);
        f.add(MemTag::SrcSlices, 3 * (b / 2) * kD, MemPhase::CompS, MemPhase::CompS, MemFigure::Cap);
    }
    // the comp-S forming's residual sources
    if (in.comps_device)
        f.add(MemTag::BondCtx,
              static_cast<std::size_t>(std::max(in.comps_residual, 0L)) * kD,
              MemPhase::CompS,
              MemPhase::CompS,
              MemFigure::Cap);
    // the stacked-forming scratch of the comp-S completion (which raises it to its real size
    // before allocating it) and of the matvec's forming
    const std::size_t stack = static_cast<std::size_t>(std::max(in.stack_budget, 0L)) * kD;
    f.add(MemTag::StackScratch, stack, MemPhase::CompS, MemPhase::CompS, MemFigure::Cap);
    f.add(MemTag::StackScratch, stack, MemPhase::Matvec, MemPhase::Matvec, MemFigure::Cap);
}

void forecast_davidson(int maxdim, int n, int np, MemForecast& f, int k, int kcap) {
    f.drop(MemTag::Davidson);
    f.add(MemTag::Davidson,
          dav_peak_bytes(maxdim, n, np, k, kcap),
          MemPhase::Davidson,
          MemPhase::Davidson,
          MemFigure::Cap);
}

void forecast_grow(const RunContext& run,
                   const BlockShape& X,
                   const std::vector<int>& ext_x,
                   const BlockShape& Y,
                   const std::vector<int>& ext_y,
                   const GrowIn& in,
                   MemForecast& f) {
    // The outgoing stash: the grown block's owned A/B, when they fit the stash budget.
    const std::size_t stash = estimate_stash_doubles(run, Y, in.rank, in.np);
    const bool stashed = stash <= in.stash_cap;
    if (stashed)
        f.add(MemTag::Stash, stash * kD, MemPhase::Grow, MemPhase::Predict, MemFigure::Bound);
    // The grown block in host memory next to the blocks the bond holds: its operators, the A/B
    // too when they do not stay on the device. A parked stash's host copy leaves before they
    // arrive, so the grow holds the larger of the two.
    const BlockDoubles y = estimate_block_doubles(run, Y, ext_y, in.rank, in.np);
    // The pinned staging the grow adds: on one rank the bounce the grown block's operators come down
    // through, which grows past the Davidson's diagonal up to its cap; out of core the image a stash
    // goes to the pager through, chunks that stay for the run's largest stash.
    std::size_t pin = 0;
    if (in.np <= 1) {
        const std::size_t dl = std::min(kHostRegionStaging, y.total() * kD);
        const std::size_t had = std::min(kHostRegionStaging, in.psi * kD);
        pin += dl > had ? dl - had : 0;
    }
    if (stashed && in.image_chunk > 0) {
        const std::size_t need = (stash + in.image_chunk - 1) / in.image_chunk * in.image_chunk;
        pin += need > in.image_held ? (need - in.image_held) * kD : 0;
    }
    if (pin > 0)
        f.add(MemTag::Staging, pin, MemPhase::Grow, MemPhase::Predict, MemFigure::Cap, MemKind::Pinned);
    const bool streamed = !stashed && in.ab_streamed;
    const std::size_t grown = (y.total() - (stashed || streamed ? y.A + y.B : 0)) * kD;
    const std::size_t parked = f.named_bytes(MemPhase::Grow, MemSpace::Host, "parked stash");
    f.add_named(MemSpace::Host, "grown block", grown > parked ? grown - parked : 0, MemPhase::Grow, MemPhase::Grow);
    f.add_named(MemSpace::Host, "grown block", grown, MemPhase::Predict, MemPhase::Predict);
    // streamed: the operators of a chunk on their way to the pager, and the part in flight
    if (streamed)
        f.add_named(MemSpace::Host,
                    "streamed A/B",
                    std::min(y.A + y.B, 2 * estimate_grow_res_doubles(run.sym, X, Y, in.grow_res)) * kD,
                    MemPhase::Grow,
                    MemPhase::Grow);
    // The grow's context: the source block's operands the stash does not hold and the isometry.
    const BlockDoubles x = estimate_block_doubles(run, X, ext_x, in.rank, in.np);
    std::size_t ident = 0; // the block's identity and parity per sector
    for (const SecRange& r : X.secs)
        ident += 2 * static_cast<std::size_t>(r.len) * r.len;
    const std::size_t ctx =
        (in.cd_region ? 0 : x.cd) + x.S + x.H + (in.stash_in ? 0 : x.A + x.B) + isometry_doubles(run.sym, X, Y) + ident;
    f.add(MemTag::BondCtx, ctx * kD, MemPhase::Grow, MemPhase::Grow, MemFigure::Bound);
    // Its executor pool (the results and the outputs of a chunk), held into the next bond's
    // hydration, and above one rank the S/H completion's two slab slots.
    f.add(MemTag::ExecPool,
          2 * estimate_grow_res_doubles(run.sym, X, Y, in.grow_res) * kD,
          MemPhase::Grow,
          MemPhase::Predict,
          MemFigure::Cap);
    if (in.np > 1) {
        long slab = 0;
        for (long s : estimate_sh_slabs(run.sym, Y, ext_y, std::max(in.comps_slab, 1L)))
            slab = std::max(slab, s);
        f.add(MemTag::RegionScratch,
              2 * std::max(in.scratch_hwm, static_cast<std::size_t>(slab) * kD),
              MemPhase::Grow,
              MemPhase::Predict,
              MemFigure::Cap);
    }
}

std::size_t forecast_grow_placed(const RunContext& run,
                                 const BlockShape& X,
                                 const std::vector<int>& ext_x,
                                 const BlockShape& Y,
                                 const std::vector<int>& ext_y,
                                 GrowIn in,
                                 MemForecast& f,
                                 std::size_t device) {
    if (device > 0) {
        MemForecast probe = f;
        forecast_grow(run, X, ext_x, Y, ext_y, in, probe);
        if (probe.phase_bytes(MemPhase::Grow) > device)
            in.stash_cap = 0;
    }
    forecast_grow(run, X, ext_x, Y, ext_y, in, f);
    return in.stash_cap;
}

void forecast_warmup_grow(const RunContext& run,
                          const BlockShape& X,
                          const std::vector<int>& ext_x,
                          const BlockShape& Y,
                          const std::vector<int>& ext_y,
                          const WarmupGrowIn& in,
                          MemForecast& f) {
    const Config& cfg = run.cfg;
    const MemPhase w = MemPhase::Warmup;
    f.add(MemTag::Staging, kHostRegionStaging, w, w, MemFigure::Cap);
    f.add(MemTag::Staging, in.staging_pinned + kHostRegionStaging, w, w, MemFigure::Cap, MemKind::Pinned);
    f.add(MemTag::ExecPool, in.carry_exec, w, w, MemFigure::Exact);
    f.add(MemTag::RegionScratch, in.carry_scratch, w, w, MemFigure::Exact);
    if (in.cd_device) {
        const std::size_t need =
            estimate_cd_region_doubles(run.sym, X.side == 'L' ? &X : nullptr, X.side == 'L' ? nullptr : &X) * kD;
        const int np = in.grow.np;
        const bool stream = cfg.cd_stream != 0 && np > 1 && (cfg.cd_stream == 1 || need * 8 >= in.total);
        if (!stream)
            f.add(MemTag::CdRegion, need, w, w, MemFigure::Exact);
    }
    // the grow's sets, moved into the warm-up phase; without a stash slot the grown A/B stay in a
    // context of the grow, booked as one
    MemForecast g;
    forecast_grow(run, X, ext_x, Y, ext_y, in.grow, g);
    for (const MemSet& s : g.sets())
        if (s.first == MemPhase::Grow)
            f.add(s.tag == MemTag::Stash ? MemTag::BondCtx : s.tag, s.bytes, w, w, s.fig, s.kind);
}

void forecast_host(std::size_t base, std::size_t blocks, std::size_t psi, MemForecast& f, int k) {
    f.add_named(MemSpace::Host, "process", base, MemPhase::Hydrate, MemPhase::Predict);
    f.add_named(MemSpace::Host, "blocks", blocks, MemPhase::Hydrate, MemPhase::Predict);
    // the guesses, the diagonal, the states and the residual of the solve
    f.add_named(MemSpace::Host,
                "psi",
                (2 * static_cast<std::size_t>(k) + 2) * psi * kD,
                MemPhase::Davidson,
                MemPhase::Predict);
    f.set_host_complete(true);
}

bool cd_region_leaves(const RunContext& run, const BlockShape& L, const BlockShape& R, int np, std::size_t total) {
    const Config& cfg = run.cfg;
    if (np <= 1)
        return false;
    const std::size_t need =
        estimate_cd_region_doubles(run.sym, L.empty() ? nullptr : &L, R.empty() ? nullptr : &R) * kD;
    const bool big = need * 8 >= total;
    return (cfg.cd_stream != 0 && (cfg.cd_stream == 1 || big)) || (cfg.cd_release != 0 && (cfg.cd_release == 1 || big));
}

} // namespace compop
