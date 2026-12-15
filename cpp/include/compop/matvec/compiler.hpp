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
#include <functional>
#include <map>
#include <unordered_map>
#include <vector>

#include "compop/matvec/plan.hpp"
#include "compop/store/operand.hpp"

// The plan compiler: merges the GEMM chains of a bond's units into one MatvecPlan (the operand
// table, the chunks over the reused U/V buffers and the forming of the formed operands), for both
// symmetries, under a CompilePolicy. It measures nothing and has no side effects; the budget it
// compiles under is decided before (matvec/budget.hpp).

namespace compop {

class ChainExpander;
struct VecWindows;
struct FormEntry;
struct PlanBudget;
struct Config;
struct SymmetryRules;

// The GEMM chains of one unit: its stage-1 and stage-2 entries and reductions with U/V offsets
// local to the unit, operand ids into its own operand list, and its U/V extents.
struct UnitChains {
    std::vector<MatvecPlan::G1> g1;
    std::vector<MatvecPlan::G2> g2;
    std::vector<MatvecPlan::Red> red;
    std::vector<OperandHandle> ops;
    long uloc = 0, vloc = 0;
    // The entries apply row ranges of their blocks (MatvecPlan::sub_blocks).
    bool sub_blocks = false;
    bool empty() const { return g1.empty() && g2.empty() && red.empty(); }
};

// Drops the stage-1 entries whose U slot no stage-2 entry or reduction reads (the left operator has
// no block in that sector) and the operands only they read. The U offsets stay.
void prune_chains(UnitChains& tp);
// Keeps the chains of a unit that write σ inside [lo, hi): the reductions there, the stage-2 entries
// whose V slots they read (the V slots laid out afresh) and the stage-1 entries those read
// (prune_chains). False when every reduction lies inside.
bool window_chains(UnitChains& tp, long lo, long hi);
// Per chain (a U slot with one stage-1 writer, read by stage-2 entries only), the contraction order
// with fewer FLOPs: U = Ψ · op(O^R) then V = op(O^L) · U, or U'_c = op(O^L_c) · Ψ per reader c then
// V_c = U'_c · op(O^R) (G1::op_left, G2::op_right). The U slots are laid out afresh in stage-1 order.
// A function of the entries' shapes alone.
void order_chains(UnitChains& tp);

// How the compile merges the units.
struct CompilePolicy {
    // Content: byte-identical uploaded blocks share one slot (verified by memcmp); resident and
    // formed blocks never merge. Pointer: equal host buffers share a slot.
    enum class Dedup : signed char { Content, Pointer };
    Dedup dedup = Dedup::Content;
    long batch = 0;          // units expanded and merged per pass (0: all in one pass)
    double reserve = 0.0;    // reserve the entries from the first pass, times this headroom (0: none)
    bool window = false;     // a rolling plan records the formed blocks of each chunk (its window)
    bool skip_empty = false; // a unit without entries takes no part in the chunk placement
    int grain = 16;          // units per thread in the expansion
    const char* name = "";   // the symmetry in the fingerprint line
    // The plan's units carry SU(2) labels (MatvecPlan::spin_adapted).
    bool spin_adapted = false;
};

// The forming of the formed operands. entries: per formed block (keyed by its host buffer) the
// weighted sources it is the sum of, wired after the merge and rolled through the chunk windows of
// a rolling plan.
struct FormingSet {
    const std::map<const double*, std::vector<FormEntry>>* entries = nullptr;
    // Whether the block with this host buffer is formed.
    bool formed(const double* host) const { return entries && entries->count(host) != 0; }
};

// The source of a forming entry as an operand.
OperandHandle source_operand(const FormEntry& e);

// The rows of every formed block of p that its entries read, as the window its slot holds (all
// columns, MatvecPlan::op_win): the bounding range over the stage-1 and stage-2 entries that read the
// block, in block coordinates; ops[i].size becomes the window's. A block read in every row stays whole,
// and so does one read in two shapes (two lds: a window has one shape). Returns the doubles the formed
// slots hold.
long window_formed_rows(MatvecPlan& p);

// What the operand table knows about the operands besides their handles.
struct CompileOperands {
    const OperandResolver* resolver = nullptr;                              // a unit operand's site (content dedup)
    const OperandResolver* source_resolver = nullptr;                       // a forming source's site
    const std::unordered_map<const double*, signed char>* family = nullptr; // op_fam
    const std::unordered_map<const double*, OpTag>* tag = nullptr;          // op_tag
};

// The compile policy of a symmetry's plans, the same for both: content dedup, batches of
// Config::plan_batch units (32768 by default) with a 20% reserve, the rolling window.
CompilePolicy compile_policy(const Config& cfg, const SymmetryRules& rules);

// Wall times of the compile phases (bsprof only) and the largest pass of unit chains (debug only).
struct CompileStats {
    double expand = 0.0, place = 0.0, write = 0.0, forming = 0.0;
    std::size_t pass_peak_bytes = 0;
};

// Compiles plans under one policy. operands and forming hold pointers: what they point to must outlive
// compile. A forming with stacks compiles in one pass.
class PlanCompiler {
public:
    PlanCompiler(const CompilePolicy& policy, const CompileOperands& operands, const FormingSet& forming);
    // The plan of the expander's units under the budget: the units' chains in unit order, a chunk
    // closing where the next unit would pass the U/V budget or the rolling window budget. With
    // windows, window after window: the chains of every unit that write σ inside the window, the
    // last chunk of a window closed at its end; throws when a chain reads Ψ outside its window's
    // input set.
    MatvecPlan compile(const ChainExpander& units,
                       const PlanBudget& budget,
                       CompileStats* stats = nullptr,
                       const VecWindows* windows = nullptr) const;

private:
    CompilePolicy policy_;
    CompileOperands operands_;
    FormingSet forming_;
};

} // namespace compop
