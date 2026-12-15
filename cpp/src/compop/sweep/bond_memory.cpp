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
#include <array>
#include <cmath>

#include "compop/algebra/dotblocks.hpp" // comp_pq_resident_doubles, comp_pq_max_slab_doubles
#include "compop/core/symmetry.hpp"
#include "compop/memory/phase_table.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/renorm/estimate.hpp"
#include "compop/renorm/grow_box.hpp"
#include "compop/renorm/h_factors.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/store/estimate.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/sweep/bond_panels.hpp"
#include "compop/util/config.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

namespace {

constexpr std::size_t kD = sizeof(double);
constexpr std::size_t kTrim = std::size_t{4} << 30;                // the region scratch kept at a bond's top
constexpr std::size_t kHostRegionStaging = std::size_t{512} << 20; // the device staging's cap
constexpr std::size_t kUploadLane = std::size_t{128} << 20;        // the upload lane's two pinned buffers
constexpr std::size_t kOpStage = std::size_t{32} << 20;            // one buffer of the d_op upload's pinned pair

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

std::size_t forecast_s_tiles(const RunContext& run, const BlockShape& L, const BlockShape& R, int b, int K, int rank) {
    const int np = run.dist.size();
    std::size_t n = 0;
    const Distribution& dist = run.dist;
    const Config& cfg = run.cfg;
    const BoxShape& box = dist.box_shape();
    const bool tiles = np > 1 && cfg.s_rows != 0 && cfg.grow_panels == 0 && cfg.grow_s_mv == 1 && cfg.grow_s_rs != 0
                       && !run.sym.spin_adapted();
    if (tiles && cfg.slot_panels != 0 && dist.cells() && box.on()) {
        // the keys of the dots' S on the boxes of their slots: the windows of every block on this rank's
        // column (hold_s_dot_panels) for the keys of its slot
        const auto [orbs, comp_dot] = bond_pair_sides(b, K);
        std::vector<int> all(static_cast<std::size_t>(K));
        for (int o = 0; o < K; ++o)
            all[static_cast<std::size_t>(o)] = o;
        const SlotTable slots = slot_of_key(dist, run.sym, orbs, comp_dot, all, box.p);
        const Grid g = dist.grid();
        const int row = g.row_of(rank), col = g.col_of(rank);
        const bool sys_normal = sys_normal_at(b, K);
        for (int side = 0; side < 2; ++side) {
            const BlockShape& X = side == 0 ? L : R;
            if (X.empty() || (side == 0 ? b == 0 : b == K - 2))
                continue;
            const bool normal = (side == 0) == sys_normal;
            std::vector<int> rows(X.secs.size());
            for (std::size_t q = 0; q < rows.size(); ++q)
                rows[q] = X.secs[q].len;
            const CellCut cut = normal ? CellCut() : dist.cell_cut(rows);
            for (int s = 0; s < n_one_channels(run.sym); ++s) {
                const SlotTable::At at = slots.of_one(side == 0 ? b : b + 1, s);
                if (at.row != row || at.slot != box.slot_of(col))
                    continue;
                const OpSymSet sym = op_sym(run.sym, OpKind::S, s, 0);
                for (std::size_t x = 0; x < X.secs.size(); ++x)
                    for (const SecRange& ket : X.secs) {
                        const SecRange& bra = X.secs[x];
                        if (!bra.len || !ket.len || !run.sym.allows(sym, bra.q, ket.q))
                            continue;
                        if (normal) {
                            n += static_cast<std::size_t>(box_windows(bra.len, ket.len, box, box.k_of(col)).doubles());
                            continue;
                        }
                        for (const RowRange& rr : cut[static_cast<std::size_t>(col)])
                            if (rr.sector == static_cast<int>(x))
                                n += static_cast<std::size_t>(rr.hi - rr.lo) * static_cast<std::size_t>(ket.len);
                    }
            }
        }
        return n;
    }
    if (b != 0 && !L.empty())
        n += estimate_s_tile_window_doubles(run, L, b, rank, np);
    if (b != K - 2 && !R.empty())
        n += estimate_s_tile_window_doubles(run, R, b + 1, rank, np);
    return n;
}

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
        // take it from the first bond on), from the matvec the d_op upload's pair, from the solve the
        // bounce the Davidson reads its diagonal through (the grow's downloads may grow it)
        std::size_t blk = 0; // the largest operand block
        for (const BlockShape* X : {&L, &R})
            for (const SecRange& r : X->secs)
                blk = std::max(blk, static_cast<std::size_t>(r.len) * r.len);
        const std::size_t lane = kUploadLane;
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
        std::size_t ab = 0;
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
    // S held by row tiles: this rank's windows of the dots' S keys, which the couplings of the dots read
    if (in.s_tiles > 0)
        f.add(MemTag::BondCtx, in.s_tiles * kD, MemPhase::CompS, MemPhase::Davidson, MemFigure::Bound);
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
    // comp-S forming through the solve (what every rank of the row owns); by row boxes with ab_panels
    // the panels of this rank's box, and while they are assembled the windows it sends.
    if (in.np > 1 && run.dist.cells()) {
        const BlockShape* N = in.comp == &R ? &L : in.comp == &L ? &R : nullptr;
        if (N && in.ab_panels) {
            f.add(MemTag::BondCtx,
                  std::max<std::size_t>(in.ab_panel_held, 1) * kD,
                  MemPhase::CompS,
                  MemPhase::Davidson,
                  MemFigure::Bound);
            f.add(MemTag::Staging,
                  std::max<std::size_t>(in.ab_panel_sent, 1) * kD,
                  MemPhase::CompS,
                  MemPhase::CompS,
                  MemFigure::Bound);
        }
        else if (N) {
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
        // with s_panels the normal side's S′ panels of this rank's box
        if (N && in.s_panels > 0)
            f.add(MemTag::BondCtx, in.s_panels * kD, MemPhase::CompS, MemPhase::Davidson, MemFigure::Bound);
    }
    if (!in.comp_ab_stashed)
        f.add(MemTag::BondCtx,
              estimate_ab_owned_doubles(run, X, in.rank, in.np) * kD,
              MemPhase::FormPQ,
              MemPhase::Davidson,
              MemFigure::Bound);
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

void forecast_davidson(int maxdim, long n, int np, MemForecast& f, int k, int kcap, std::size_t parts) {
    f.drop(MemTag::Davidson);
    f.add(MemTag::Davidson,
          dav_peak_bytes(maxdim, n, np, k, kcap, parts),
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
    // The outgoing stash: the grown block's owned A/B, when they fit the stash budget. By panels they land
    // on the device in any case, and leave it at the grow's end when they do not fit.
    const std::size_t stash = estimate_stash_doubles(run, Y, in.rank, in.np);
    const bool stashed = stash <= in.stash_cap;
    if (stashed)
        f.add(MemTag::Stash, stash * kD, MemPhase::Grow, MemPhase::Predict, MemFigure::Bound);
    else if (in.panels && in.np > 1)
        f.add(MemTag::Stash, stash * kD, MemPhase::Grow, MemPhase::Grow, MemFigure::Bound);
    // The grown block in host memory next to the blocks the bond holds: its operators, the A/B
    // too when they do not stay on the device. A parked stash's host copy leaves before they
    // arrive, so the grow holds the larger of the two.
    const BlockDoubles y = estimate_block_doubles(run, Y, ext_y, in.rank, in.np);
    // One rank: the grow downloads the grown block's operators through the pinned bounce, which
    // grows past the Davidson's diagonal up to its cap.
    if (in.np <= 1) {
        const std::size_t dl = std::min(kHostRegionStaging, y.total() * kD);
        const std::size_t had = std::min(kHostRegionStaging, in.psi * kD);
        if (dl > had)
            f.raise(MemTag::Staging, MemPhase::Grow, f.phase_bytes(MemPhase::Grow, MemKind::Pinned) + dl - had);
    }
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
    // With the grown S from the matvec's S' the projection reads X's S only for the coupling of H.
    const std::size_t iso = isometry_doubles(run.sym, X, Y);
    const std::size_t ctx =
        (in.cd_region ? 0 : x.cd) + (in.s_from_mv ? 0 : x.S) + x.H + (in.stash_in ? 0 : x.A + x.B) + iso + ident;
    // H summed before projecting, by pieces (Config::h_sum): this rank's piece of the factors; by columns
    // (Config::h_cols) the pieces follow the grid
    const bool h_rows = run.cfg.h_sum != 0 && in.np > 1 && !run.sym.spin_adapted() && !in.panels;
    const bool h_cols = h_rows && run.cfg.h_cols != 0 && in.np == run.dist.size();
    const Grid h_grid = h_cols ? run.dist.grid() : Grid{in.np, 1};
    const HFactorLayout lay = h_rows ? h_factor_layout(run.sym, X, Y, h_grid) : HFactorLayout{};
    // the box of the rank's group (Config::grow_box), g = 1 without it or where its plan takes none, on
    // this rank's factors (its A/B about twice, its cre/des and its piece of H's factors) and outputs
    const GrowBoxShape box_cfg = run.cfg.grow_box > 1 && in.np > 1 && !run.sym.spin_adapted() && !in.panels
                                     ? grow_box_shape(run.cfg.grow_box, run.cfg.grow_box_cols, in.np)
                                     : GrowBoxShape{};
    const GrowBoxIso box_geo = box_cfg.g > 1 ? grow_box_iso(run.sym, X, Y) : GrowBoxIso{};
    const Capacity& cap = run.mem.capacity();
    const double iso_cap = cap.device_total > cap.device_overhead
                               ? static_cast<double>(cap.device_total - cap.device_overhead) / 4.0 / kD
                               : 0.0;
    const auto box_for = [&](double facs, double outs) {
        return box_cfg.g > 1 ? grow_box_plan(box_geo, box_cfg, facs, outs, iso_cap).shape : box_cfg;
    };
    const double grow_facs = static_cast<double>(2 * (x.A + x.B) + x.cd)
                             + (h_rows ? static_cast<double>(lay.len[static_cast<std::size_t>(in.rank)]) : 0.0);
    const GrowBoxShape box_sh = box_for(grow_facs, static_cast<double>(y.A + y.B + y.cd + y.H));
    const std::size_t box_iso = box_sh.g > 1 ? grow_box_iso_doubles(run.sym, X, Y, box_sh, in.rank) : 0;
    if (in.panels && in.np > 1) {
        // By panels: the panel rule over Y's kept sectors (grow_panel_cut, a sector's work its isometry
        // elements) gives the source rows this rank reads, the readers per row and this rank's output rows,
        // each row of an operator taken at its share of the operator.
        const int nxs = static_cast<int>(X.secs.size()), nys = static_cast<int>(Y.secs.size());
        std::vector<double> work(static_cast<std::size_t>(nys), 0.0);
        std::vector<std::vector<int>> feeds(static_cast<std::size_t>(nxs));
        for (int a = 0; a < run.sym.n_dot_states; ++a)
            for (int xi = 0; xi < nxs; ++xi)
                for (int yi = 0; yi < nys; ++yi) {
                    const SecRange& x = X.secs[static_cast<std::size_t>(xi)];
                    const SecRange& y = Y.secs[static_cast<std::size_t>(yi)];
                    if (x.len && y.len && run.sym.fuses_to(x.q, run.sym.dot_qn(a), y.q)) {
                        work[static_cast<std::size_t>(yi)] += static_cast<double>(x.len) * y.len;
                        feeds[static_cast<std::size_t>(xi)].push_back(yi);
                    }
                }
        const std::vector<int> holder = grow_panel_cut(Y.secs, work, in.np);
        double x_all = 0.0, x_read = 0.0, reads = 0.0, y_all = 0.0, y_mine = 0.0, w_all = 0.0, w_want = 0.0;
        // the kept sectors whose isometry blocks this rank gathers: its own and those the columns of its rows
        // reach (a stored operator moves N by at most 2)
        std::vector<char> want(static_cast<std::size_t>(nys), 0);
        for (int xi = 0; xi < nxs; ++xi) {
            std::vector<int> r;
            for (const int yi : feeds[static_cast<std::size_t>(xi)])
                r.push_back(holder[static_cast<std::size_t>(yi)]);
            std::sort(r.begin(), r.end());
            r.erase(std::unique(r.begin(), r.end()), r.end());
            const double len = X.secs[static_cast<std::size_t>(xi)].len;
            x_all += len;
            reads += len * static_cast<double>(r.size());
            if (!std::binary_search(r.begin(), r.end(), in.rank))
                continue;
            x_read += len;
            for (int ci = 0; ci < nxs; ++ci)
                if (std::abs(X.secs[static_cast<std::size_t>(ci)].q.n - X.secs[static_cast<std::size_t>(xi)].q.n) <= 2)
                    for (const int yi : feeds[static_cast<std::size_t>(ci)])
                        want[static_cast<std::size_t>(yi)] = 1;
        }
        for (int yi = 0; yi < nys; ++yi) {
            const double len = Y.secs[static_cast<std::size_t>(yi)].len;
            const bool own = holder[static_cast<std::size_t>(yi)] == in.rank;
            y_all += len;
            w_all += work[static_cast<std::size_t>(yi)];
            if (own)
                y_mine += len;
            if (own || want[static_cast<std::size_t>(yi)])
                w_want += work[static_cast<std::size_t>(yi)];
        }
        const double f_read = x_all > 0.0 ? x_read / x_all : 0.0, f_mine = y_all > 0.0 ? y_mine / y_all : 0.0;
        const double f_readers = x_all > 0.0 ? reads / x_all : 0.0;
        const double f_iso = run.cfg.iso_owned != 0 && w_all > 0.0 ? w_want / w_all : 1.0;
        const BlockDoubles x1 = estimate_block_doubles(run, X, ext_x, 0, 1);
        const BlockDoubles y1 = estimate_block_doubles(run, Y, ext_y, 0, 1);
        const auto part = [](std::size_t n, double fr) {
            return static_cast<std::size_t>(static_cast<double>(n) * fr);
        };
        // the receive context (the rows read) with the isometry and the identity
        f.add(MemTag::BondCtx,
              (part(x1.total(), f_read) + part(iso, f_iso) + ident) * kD,
              MemPhase::Grow,
              MemPhase::Grow,
              MemFigure::Bound);
        // the staging buffers, one set at a time: the owned rows for their other readers, then the projected
        // A/B rows next to their landing place (the owned A/B before they move into the stash)
        const std::size_t src_send = part(x.cd + x.A + x.B + x.S, std::max(f_readers - f_read, 0.0));
        const std::size_t ab_send = part(y1.A + y1.B, f_mine) + stash;
        f.add(MemTag::Staging, std::max(src_send, ab_send) * kD, MemPhase::Grow, MemPhase::Grow, MemFigure::Bound);
        // on the host the owned A/B downloaded and cut into blocks, the projected cre and S rows sent and
        // received, and H's rows from every rank
        f.add_named(MemSpace::Host,
                    "grow panels",
                    (2 * (y.A + y.B) + 2 * part(y1.cd / 2 + y1.S, f_mine) + 2 * (y.cd + y.S) + 3 * y1.H) * kD,
                    MemPhase::Grow,
                    MemPhase::Grow);
    }
    else if (box_sh.g > 1) {
        // By the box of the rank's group: instead of the whole isometry its pieces and the factor rows of
        // its panel from every rank of the group, a round within the slab budget at a time; the factors it
        // sends, the partial outputs it sends and receives, and its keys' outputs summed whole.
        const std::size_t budget = in.comps_slab > 0 ? static_cast<std::size_t>(in.comps_slab) : ~std::size_t(0) / 4;
        const std::size_t round = std::min(2 * (x.A + x.B) + x.cd, budget);
        const std::size_t out = y.A + y.B + y.cd + y.H;
        f.add(MemTag::BondCtx,
              (ctx - iso + box_iso + static_cast<std::size_t>(box_sh.cb) * round) * kD,
              MemPhase::Grow,
              MemPhase::Grow,
              MemFigure::Bound);
        f.add(MemTag::Staging,
              (out + round + 2 * std::min(out, budget)) * kD,
              MemPhase::Grow,
              MemPhase::Grow,
              MemFigure::Bound);
    }
    else {
        f.add(MemTag::BondCtx, ctx * kD, MemPhase::Grow, MemPhase::Grow, MemFigure::Bound);
    }
    // H summed before projecting, by pieces (Config::h_sum): this rank's piece of the factors in a
    // context of its own through the grow, the slabs of the other pieces in the region scratch. By
    // columns (Config::h_cols) the pieces follow the grid, the slabs are those of this rank's column,
    // and the source blocks of other columns leave and arrive in staging buffers (about the share of
    // the rank's sources the other columns hold).
    long h_slab = 0;
    if (h_rows) {
        f.add(MemTag::BondCtx,
              static_cast<std::size_t>(lay.len[static_cast<std::size_t>(in.rank)]) * kD,
              MemPhase::Grow,
              MemPhase::Grow,
              MemFigure::Bound);
        const int col = h_grid.col_of(in.rank);
        for (int r = 0; r < h_grid.rows; ++r)
            if (h_grid.at(r, col) != in.rank)
                for (const std::array<int, 2>& sl :
                     h_factor_slabs(lay, h_grid.at(r, col), std::max(in.comps_slab, 1L))) {
                    const HFactorLayout::Block& last = lay.blocks[static_cast<std::size_t>(sl[1]) - 1];
                    h_slab = std::max(h_slab,
                                      last.off + static_cast<long>(last.rows) * last.cols
                                          - lay.blocks[static_cast<std::size_t>(sl[0])].off);
                }
        if (h_cols && h_grid.cols > 1) {
            const std::size_t moved = (x.A + x.B + x.cd + x.S) * static_cast<std::size_t>(h_grid.cols - 1)
                                      / static_cast<std::size_t>(h_grid.cols);
            f.add(MemTag::Staging, 2 * moved * kD, MemPhase::Grow, MemPhase::Grow, MemFigure::Bound);
        }
    }
    if (in.s_from_mv && !in.panels) {
        // The matvec's S' of this half on the host from the matvec through the grow. Its projection
        // runs after the other families', in a context of its own (S' and the isometry): the larger
        // of the two contexts. On the host the projected keys this rank holds, the sums of its owned
        // keys, their copy into the block and, with the split, the parts sent to and received from
        // the other holders (about four parts per rank).
        const GrowBoxShape box_sh_s = box_for(static_cast<double>(in.kept_s), static_cast<double>(in.kept_s));
        const std::size_t sctx =
            in.kept_s + (box_sh_s.g > 1 ? grow_box_iso_doubles(run.sym, X, Y, box_sh_s, in.rank) : iso);
        if (sctx > ctx)
            f.add(MemTag::BondCtx, (sctx - ctx) * kD, MemPhase::Grow, MemPhase::Grow, MemFigure::Bound);
        long klen = 0;
        for (int sp = 0; sp < n_one_channels(run.sym); ++sp)
            klen = std::max(klen, kept_s_key_doubles(run.sym, Y.secs, sp));
        f.add_named(MemSpace::Host, "kept S'", in.kept_s * kD, MemPhase::Matvec, MemPhase::Grow);
        f.add_named(MemSpace::Host,
                    "projected S",
                    (2 * y.S + (in.s_split ? 8 * static_cast<std::size_t>(klen) : 0)) * kD,
                    MemPhase::Grow,
                    MemPhase::Grow);
    }
    // S held by row tiles: the S keys the grow reads whole on their owners, gathered from the tiles' holders
    // (the new site's, and without the matvec's S′ every key).
    if (in.np > 1 && !in.panels) {
        // With the H factors by columns the holders form the new site's S from their windows.
        const bool h_windows = in.s_from_mv && run.cfg.h_sum != 0 && run.cfg.h_cols != 0 && !run.sym.spin_adapted();
        std::vector<int> whole;
        for (const int i : ext_x)
            if (!in.s_from_mv || (!h_windows && std::find(ext_y.begin(), ext_y.end(), i) == ext_y.end()))
                whole.push_back(i);
        const std::size_t own = estimate_s_tiles_own_doubles(run, X, whole, in.rank, in.np);
        if (own > 0)
            f.add_named(MemSpace::Host, "S of the grow", own * kD, MemPhase::Grow, MemPhase::Grow);
        // the windows of the new site's S keys, each in a whole block on the device (at most the keys whole)
        if (h_windows) {
            std::size_t win = 0;
            for (const int i : ext_x) {
                if (std::find(ext_y.begin(), ext_y.end(), i) != ext_y.end())
                    continue;
                std::vector<int> owners;
                for (int sp = 0; sp < n_one_channels(run.sym); ++sp)
                    owners.push_back(run.dist.s_key_owner(i, sp));
                std::sort(owners.begin(), owners.end());
                owners.erase(std::unique(owners.begin(), owners.end()), owners.end());
                for (const int r : owners)
                    win += estimate_s_tiles_own_doubles(run, X, {i}, r, in.np);
            }
            f.add(MemTag::Staging, win * kD, MemPhase::Grow, MemPhase::Grow, MemFigure::Bound);
        }
        // cre held by row tiles: before the grown block's owners send its tiles they hold its keys' cre and des
        // whole, and the windows they send
        if (in.s_from_mv) {
            const std::size_t cd = estimate_cd_rows_own_doubles(run, Y, in.rank, in.np);
            if (cd > 0)
                f.add_named(MemSpace::Host, "cre tiles", (cd + cd / 2) * kD, MemPhase::Grow, MemPhase::Grow);
        }
    }
    // Its executor pool (the results and the outputs of a chunk), held into the next bond's
    // hydration, and above one rank the S/H completion's two slab slots.
    f.add(MemTag::ExecPool,
          2 * estimate_grow_res_doubles(run.sym, X, Y, in.grow_res) * kD,
          MemPhase::Grow,
          MemPhase::Predict,
          MemFigure::Cap);
    if (in.np > 1 && !in.panels) {
        long slab = 0;
        for (long s :
             estimate_sh_slabs(run.sym, Y, in.s_from_mv ? std::vector<int>() : ext_y, std::max(in.comps_slab, 1L)))
            slab = std::max(slab, s);
        slab = std::max(slab, h_slab);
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

void forecast_host(std::size_t base,
                   std::size_t blocks,
                   std::size_t psi,
                   MemForecast& f,
                   int k,
                   int parts,
                   std::size_t diag) {
    f.add_named(MemSpace::Host, "process", base, MemPhase::Hydrate, MemPhase::Predict);
    f.add_named(MemSpace::Host, "blocks", blocks, MemPhase::Hydrate, MemPhase::Predict);
    const std::size_t kk = static_cast<std::size_t>(k);
    // the diagonal and its packed form, whole, or the window buffers of a windowed solve
    const std::size_t dg = diag > 0 ? diag : 2 * psi;
    if (parts <= 1) {
        // the guesses, the diagonal, the states and the residual of the solve
        f.add_named(MemSpace::Host, "psi", (2 * kk * psi + dg) * kD, MemPhase::Davidson, MemPhase::Predict);
    }
    else {
        // the diagonal; per root a share of the ranks: the guess part, its row slices, the regroup's
        // send and receive buffers and the part of the state
        const std::size_t share = (psi + static_cast<std::size_t>(parts) - 1) / static_cast<std::size_t>(parts);
        f.add_named(MemSpace::Host, "psi", (dg + 5 * kk * share) * kD, MemPhase::Davidson, MemPhase::Predict);
    }
    f.set_host_complete(true);
}

bool psi_parts_at(const RunContext& run, int b, int K, bool frozen) {
    return run.cfg.psi_dist != 0 && !run.sym.spin_adapted() && run.dist.distributed() && !frozen && b > 0 && b < K - 2;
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
