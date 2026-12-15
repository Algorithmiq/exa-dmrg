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

#include "compop/core/operand_id.hpp"
#include "compop/matvec/plan.hpp"

namespace compop {

// Where this rank's panel of an operand block lives: its window of the block (MatvecPlan::OpWin, in
// the block's coordinates) and its values, row after row or column after column (transposed), on
// the host or on the device. A block read in two shapes (a plain term's columns K and an adjoint's
// rows K) has a second window win2 (rows > 0), off2 doubles after the first in the same slot. Without
// an address the rank holds no panel of the block.
struct PanelLoc {
    MatvecPlan::OpWin win;
    const double* host = nullptr;
    const double* dev = nullptr;
    bool transposed = false;
    MatvecPlan::OpWin win2;
    long off2 = 0;
    bool held() const { return host != nullptr || dev != nullptr; }
};

// The operator panels of a bond on this rank, for the matvec by row boxes. The operator side fills
// it: a normal-side block by the rows or columns K of the rank's box, a complementary-side block by
// its rows or columns J. The matvec asks for the blocks its terms read. A panel on the device lives
// in a context of the bond's chain (GpuBondCtx, under the block's id), so the executor resolves the
// block to its window there.
class PanelStore {
public:
    virtual ~PanelStore() = default;
    // Whether the store holds any panel of the bond (the plan then takes the windows; the store
    // must outlive the bond's matvec).
    virtual bool holds() const = 0;
    // This rank's panel of operand block id.
    virtual PanelLoc find(const OperandId& id) const = 0;
    // Whether the store holds the column panels of the complementary operators on a side (0 = sys,
    // 1 = env), with the row panels of the normal ones: the adjoint terms then read the rows K of the
    // normal operator and the columns J of the complementary one. Else they read the rows J and the
    // columns K, as the plain terms do, and write σ[K, :].
    virtual bool column_panels(int side) const = 0;
    // Whether the store holds the panels of the one-index keys (a†_i, S′_i) and of H on the ranks of
    // their slots (SlotTable): their terms then go on those slots, boxed like the pair terms. Else
    // they stay on their owners, whole. The same on every rank.
    virtual bool slot_keys() const = 0;
};

// A bond without panels: every block whole.
class NoPanels final : public PanelStore {
public:
    bool holds() const override { return false; }
    PanelLoc find(const OperandId&) const override { return {}; }
    bool column_panels(int) const override { return false; }
    bool slot_keys() const override { return false; }
};

// Takes the panels of store into a compiled plan: an operand that the entries read as it is (not
// formed, no forming source), in one shape and each read within one of its panel's windows gets the
// window (MatvecPlan::op_win); with reads in the second window a copy of the operand (its handle off2
// further into the slot) takes that window and those entries. A host panel (row after row) replaces
// the operand's values; a device panel keeps the operand's handle, which the executor resolves in
// the bond's context chain. A plan with device panels runs on the device only. Returns the windows
// taken.
int take_panels(MatvecPlan& plan, const PanelStore& store);

} // namespace compop
