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
#include <unordered_map>
#include <utility>
#include <vector>

#include "compop/core/operand_id.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/heff/term_emit.hpp"
#include "compop/matvec/panels.hpp"
#include "compop/memory/shape.hpp"

namespace compop {

struct Config;
struct RunContext;

// The operator side's panel store of a bond for the matvec by row boxes. With slot_keys the one-index
// keys (a†_i, S′_i) and H go on the ranks of their slots: every rank of a key's slot receives the
// key's S′ (slot_s_parts) and reads a†_i and H as stored. The normal block's A/B of the rank's slot are
// held as their windows (put), on the device; the adjoint terms read row panels.
class BondPanels final : public PanelStore {
public:
    explicit BondPanels(bool slot_keys) : slot_keys_(slot_keys) {}
    bool holds() const override { return !at_.empty(); }
    PanelLoc find(const OperandId& id) const override {
        const auto it = at_.find(id);
        return it != at_.end() ? it->second : PanelLoc{};
    }
    bool column_panels(int) const override { return false; }
    bool slot_keys() const override { return slot_keys_; }
    // Holds loc as this rank's panel of block id.
    void put(const OperandId& id, const PanelLoc& loc) { at_[id] = loc; }

private:
    bool slot_keys_ = false;
    std::unordered_map<OperandId, PanelLoc, OperandIdHash> at_;
};

// Whether a bond whose matvec runs by row boxes puts the one-index keys and H on their slots
// (Config::slot_panels): above one rank, U(1), on the device, the grid by cells with a box of more than
// one panel or slot. The same on every rank.
bool bond_slot_keys(const Config& cfg, const Distribution& dist, bool spin_adapted, bool device);

// Whether a bond whose matvec runs by row boxes holds the normal block's A/B as the panels of the
// ranks' boxes (Config::ab_panels) instead of the row's A/B whole on every rank of the row: under the
// same conditions as bond_slot_keys. The same on every rank.
bool bond_ab_panels(const Config& cfg, const Distribution& dist, bool spin_adapted, bool device);

// The windows of a block of the normal block's A/B (rows × cols: the lengths of its bra and ket
// sectors) that panel k of a row box holds: its columns K(ket) (box_panel: part k of c_K of the sector),
// which the plain terms read, and the adjoint terms too when the complementary side has more than one
// panel; with one panel there the adjoints contract the rows K(bra), the second window, held after the
// first. One panel of the normal side: the whole block.
struct AbWindows {
    MatvecPlan::OpWin win, win2;
    long doubles() const { return static_cast<long>(win.rows) * win.cols + static_cast<long>(win2.rows) * win2.cols; }
};
AbWindows ab_panel_windows(int rows, int cols, const BoxShape& box, int k);

// The orbitals of bond b's normal half on a chain of K sites (its dot included) and the dot of the
// complementary side: the sides whose pair keys the row boxes deal to the slots (bond_key_rows).
std::pair<std::vector<int>, int> bond_pair_sides(int b, int K);

// The doubles of the normal block N's A/B panels of rank `rank` at a bond with box `box` and pair slots
// `slots`: held, the windows of the keys of its row and slot; sent, the windows of the keys it owns
// for every panel of the normal side. From N's shape, the bound of what the assembly allocates.
struct AbPanelDoubles {
    bool on = false;
    std::size_t held = 0, sent = 0;
};
AbPanelDoubles estimate_ab_panels(const RunContext& run,
                                  const BlockShape& N,
                                  const BoxShape& box,
                                  const SlotTable& slots,
                                  int rank);

// The same for bond b of a chain of K sites whose normal block is N, with the bond's box from `want`
// (bond_box), when the bond holds the panels (on: ab_panels, the matvec by cells, a box of more than one
// panel or slot, U(1), on the device, above one rank).
AbPanelDoubles forecast_ab_panels(const RunContext& run,
                                  const BlockShape& N,
                                  int b,
                                  int K,
                                  int rank,
                                  bool device,
                                  const BoxShape& want);

// The doubles of the normal side's S′ panels rank `rank` holds at bond b of a chain of K sites whose
// normal block is N (Config::s_panels with slot_panels, the bond's box from `want` as forecast_ab_panels
// takes it): the windows of its panel of the comp-S keys of the normal half that the slot table puts on
// its row and slot (estimate_comp_s_panel_doubles per key). 0 when the bond holds none.
std::size_t forecast_s_panels(const RunContext& run,
                              const BlockShape& N,
                              int b,
                              int K,
                              int rank,
                              bool device,
                              const BoxShape& want);

// The comp-S factors rank `rank` downloads at bond b of a chain of K sites between the blocks L and R with
// the one-index keys on their slots (Config::slot_panels) in the row box `box` (doubles): every key of
// either half the slot table puts on its row and slot, the normal half's whole, the complementary half's
// by the rank's share of the J panels.
std::size_t forecast_comp_s_slot_doubles(const RunContext& run,
                                         const BlockShape& L,
                                         const BlockShape& R,
                                         int b,
                                         int K,
                                         int rank,
                                         const BoxShape& box);

// The row boxes the planner tries (Config::mv_box_plan) at a grid row of `cols` columns, in its order of
// preference: (k, j) = (4, 4), (2, 2) and (1, 1), each whose panels tile the row (k · j divides cols), the
// rest of the row as slots, with `adj` (Config::mv_box_adj) in two halves where the slots split (make_box).
std::vector<BoxShape> box_candidates(int cols, bool adj = false);

} // namespace compop
