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

#include "compop/core/blocksparse.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/memory/shape.hpp"

// The box of the grow (Config::grow_box): the ranks of a group project the factors of their keys
// together, each rank the rows of one panel of the source block's basis and one column window of
// every kept sector, so that it reads only those pieces of the isometry. The geometry is a function
// of the isometry's shape, the same on every rank; the memory forecast replays it from the block
// shapes.

namespace compop {

struct BlockC;
struct RunContext;

// g ranks per group, as cx row panels by cb column windows (cx · cb = g); pick: the shape, or no box,
// is chosen for each projection by grow_box_plan (cx = g, cb = 1 until then).
struct GrowBoxShape {
    int g = 1, cx = 1, cb = 1;
    bool pick = false;
};

// The shape for `want` ranks per group and `cols` column windows (0: picked per projection) over np
// ranks: g is the largest divisor of np not above want, cb the largest divisor of g not above cols,
// cx = g / cb.
GrowBoxShape grow_box_shape(int want, int cols, int np);

// The box of the run (Config::grow_box, grow_box_cols): above one rank in U(1), not with the growth
// by panels; g = 1 when the grow runs without it.
GrowBoxShape grow_box_of(const RunContext& run);

// The row panels: the sectors in (N, 2Sz) order (stable), the rows of a sector in order, each row
// weighted by work[sector]; cx contiguous runs, each ending at the row boundary nearest its even share
// of the total (the earlier one on a tie), so every run is within one row's weight of the even share.
// Per sector its cx + 1 bounds: panel p holds rows [bounds[p], bounds[p + 1]) of the sector.
std::vector<std::vector<int>> grow_box_rows(const std::vector<SecRange>& secs, const std::vector<double>& work, int cx);

// The column windows: each length cut into cb even windows, cb + 1 bounds each.
std::vector<std::vector<int>> grow_box_cols(const std::vector<int>& len, int cb);

// The box of a grow over its isometry, from rank `rank`'s view.
struct GrowBox {
    GrowBoxShape shape;
    int base = 0;                       // the group's first rank
    int x = 0, b = 0;                   // this rank's panel and window: group-local index x · cb + b
    std::vector<std::vector<int>> rows; // per block sector of C: the bounds of the row panels in it
    std::vector<std::vector<int>> cols; // per kept sector of C: the bounds of its column windows

    // The rank of panel px and window pb of this rank's group.
    int rank_of(int px, int pb) const { return base + px * shape.cb + pb; }
    // The rows of block sector s in panel px and the columns of kept sector y in window pb.
    int r0(int s, int px) const { return rows[static_cast<std::size_t>(s)][static_cast<std::size_t>(px)]; }
    int r1(int s, int px) const { return rows[static_cast<std::size_t>(s)][static_cast<std::size_t>(px) + 1]; }
    int c0(int y, int pb) const { return cols[static_cast<std::size_t>(y)][static_cast<std::size_t>(pb)]; }
    int c1(int y, int pb) const { return cols[static_cast<std::size_t>(y)][static_cast<std::size_t>(pb) + 1]; }
};

// The weight of a row of each block sector of C: its elements over C's slices.
std::vector<double> grow_box_row_work(const BlockC& C);
// The same from the shapes of the block X and its grown block Y: the kept sectors it feeds.
std::vector<double> grow_box_row_work(const SymmetryRules& rules, const BlockShape& X, const BlockShape& Y);

// The share of the isometry the factors of a panel reach through their columns: the elements of the
// rows of every sector within two electrons of a sector with rows in the panel, over all of them; the
// largest over the cx panels of grow_box_rows.
double grow_box_reach(const std::vector<SecRange>& secs, const std::vector<double>& work, int cx);

// The isometry as the box sees it: the block's sectors and the elements of a row of each, and per kept
// sector its length and the block sectors that feed it.
struct GrowBoxIso {
    std::vector<SecRange> secs;
    std::vector<double> work;
    std::vector<int> klen;
    std::vector<std::vector<int>> feed;
    // ‖C‖: the isometry's elements.
    double elems() const;
};
GrowBoxIso grow_box_iso(const BlockC& C);
GrowBoxIso grow_box_iso(const SymmetryRules& rules, const BlockShape& X, const BlockShape& Y);

// ψ: the mean number of the cx row panels that hold rows feeding a kept sector, each kept sector weighted
// by its length squared. The partial outputs of a projection by the box are about ψ times its outputs.
double grow_box_spread(const GrowBoxIso& iso, int cx);

// The box of a projection (shape.g = 1: none) and its per-rank cost model, in doubles.
struct GrowBoxPlan {
    GrowBoxShape shape;
    double t_box = 0.0;  // the box's cost
    double pieces = 0.0; // the isometry pieces a rank of the box reads
    double t_none = 0.0; // ‖C‖: the whole isometry
    double reach = 1.0;  // φ of that box
    double spread = 1.0; // ψ of that box
    bool forced = false; // the isometry is above the cap
};
// The box for `facs` factor doubles and `outs` output doubles per rank (the same on every rank). A shape
// costs the isometry pieces (φ‖C‖ with one column window, which then holds the panel's rows, else
// ‖C‖/cx + φ‖C‖/cb, φ = grow_box_reach at cx), the factor rows received (cb·facs) and the partial
// outputs (ψ·outs, ψ = grow_box_spread at cx). The shapes: cfg's, or every divisor of cfg.g when picked;
// the cheapest (the fewer windows on a tie). When picked, no box where the whole isometry costs less
// (‖C‖), unless it is above iso_cap doubles (0: no cap): then a box, the cheapest whose pieces fit the
// cap, else the one with the least pieces.
GrowBoxPlan grow_box_plan(const GrowBoxIso& iso, GrowBoxShape cfg, double facs, double outs, double iso_cap);

// The box of C for `shape` seen from `rank`.
GrowBox grow_box(const BlockC& C, GrowBoxShape shape, int rank);

// The doubles of the isometry pieces rank `rank` reads in the box, from the shapes of the block X and
// its grown block Y: its panel's rows of every block, and a column window of every block whose rows
// lie within two electrons of a sector of its panel (with one window those blocks hold the panel's
// rows). An upper bound of what the box uploads.
std::size_t grow_box_iso_doubles(const SymmetryRules& rules,
                                 const BlockShape& X,
                                 const BlockShape& Y,
                                 GrowBoxShape shape,
                                 int rank);

} // namespace compop
