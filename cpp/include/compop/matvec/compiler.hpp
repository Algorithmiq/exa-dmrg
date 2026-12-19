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

#include <array>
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
struct FormEntry;
struct FormingEntries;
struct PlanBudget;
struct Config;
struct SymmetryRules;

// The GEMM chains of one unit: its stage-1 and stage-2 entries, pre-sums and reductions with U/V
// offsets local to the unit, operand ids into its own operand list, and its U/V extents (the
// pre-sum slots are part of the V extent).
// A share of a pre-sum's or a reduction's weight: a · coeff · D1(d1a, d1b) · D2(d2a, d2b) of term `term` of the unit,
// the coefficient and the dot elements of that term as chain_weight_su2 reads them (an index −1: no dot, a factor
// one), a the rest of the chain's weight.
struct WeightPart {
    double a;
    int term;
    signed char d1a, d1b, d2a, d2b;
};

struct UnitChains {
    std::vector<MatvecPlan::G1> g1;
    std::vector<MatvecPlan::G2> g2;
    std::vector<MatvecPlan::Red> red;
    std::vector<MatvecPlan::Red> pre;
    std::vector<OperandHandle> ops;
    long uloc = 0, vloc = 0;
    // The entries apply row ranges of their blocks (MatvecPlan::sub_blocks).
    bool sub_blocks = false;
    // The expansion pruned and ordered the chains already (prune_chains, order_chains).
    bool ordered = false;
    // A family unit's members (nm > 1), each placed on its own (a chunk may close between them): the
    // entries are the template, the chains of every member with U/V offsets local to the member and
    // operand ids into one member's operands; member m runs them on its operands ops[m · n, (m + 1) · n)
    // (n = ops.size() / nm), on U/V slots of its own (uloc and vloc are one member's extents) and with
    // its weights mzred[m · red.size() + i], mzpre[m · pre.size() + i].
    int nm = 1;
    std::vector<double> mzred, mzpre;
    // A recorded expansion (the template of a family): pre and red entry i's weight is the sum of the parts
    // wpart[w[0], w[0] + w[1]) of wpre[i] / wred[i], in chain order (none: a weight that is not a chain's).
    std::vector<WeightPart> wpart;
    std::vector<std::array<int, 2>> wpre, wred;
    int members() const { return nm; }
    bool empty() const { return g1.empty() && g2.empty() && red.empty() && pre.empty(); }
};

// Drops the stage-1 entries whose U slot no stage-2 entry or reduction reads (the left operator has
// no block in that sector) and the operands only they read. The U offsets stay.
void prune_chains(UnitChains& tp);
// Per chain (a U slot with one stage-1 writer, read by stage-2 entries only), the contraction order
// with fewer FLOPs: U = Ψ · op(O^R) then V = op(O^L) · U, or U'_c = op(O^L_c) · Ψ per reader c then
// V_c = U'_c · op(O^R) (G1::op_left, G2::op_right). The U slots are laid out afresh, grouped by their
// writers' operands and shapes and in the order of their Ψ rows, the stage-1 entries in that order.
// A function of the entries alone.
void order_chains(UnitChains& tp);
// The FLOPs of the stage-1 and stage-2 entries as order_chains leaves them, counted without laying out
// their U slots.
double ordered_flops(const UnitChains& tp);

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
    int grain = 1;           // units a thread takes at a time in the expansion and the write
    const char* name = "";   // the symmetry in the fingerprint line
    // The plan's units carry SU(2) labels (MatvecPlan::spin_adapted).
    bool spin_adapted = false;
};

// The forming of the formed operands. entries: per formed block (keyed by its host buffer) the
// weighted sources it is the sum of, wired after the merge and rolled through the chunk windows of
// a rolling plan.
struct FormingSet {
    const FormingEntries* entries = nullptr;
    // Whether the block with this host buffer is formed.
    bool formed(const double* host) const;
};

// The source of a forming entry as an operand.
OperandHandle source_operand(const FormEntry& e);

// What the operand table knows about the operands besides their handles.
struct CompileOperands {
    const OperandResolver* resolver = nullptr;                              // a unit operand's site (content dedup)
    const std::unordered_map<const double*, signed char>* family = nullptr; // op_fam
    const std::unordered_map<const double*, OpTag>* tag = nullptr;          // op_tag
};

// The compile policy of a symmetry's plans, the same for both: content dedup, batches of
// Config::plan_batch units (32768 by default) with a 20% reserve, the rolling window.
CompilePolicy compile_policy(const Config& cfg, const SymmetryRules& rules);

// Wall times of the compile phases (bsprof only) and the largest pass of unit chains (debug only).
struct CompileStats {
    double expand = 0.0, place = 0.0, write = 0.0, forming = 0.0;
    double unit_max = 0.0, unit_sum = 0.0; // the expansion's longest unit and all its units (CPU seconds)
    long unit_max_id = -1;                 // the longest unit
    std::size_t unit_max_entries = 0;      // its entries (all members)
    std::size_t pass_peak_bytes = 0;
};

// Compiles plans under one policy. operands and forming hold pointers: what they point to must outlive
// compile. A forming with stacks compiles in one pass.
class PlanCompiler {
public:
    PlanCompiler(const CompilePolicy& policy, const CompileOperands& operands, const FormingSet& forming);
    // The plan of the expander's units under the budget: the units' chains in unit order, a chunk
    // closing where the next unit would pass the U/V budget or the rolling window budget.
    MatvecPlan compile(const ChainExpander& units, const PlanBudget& budget, CompileStats* stats = nullptr) const;

private:
    CompilePolicy policy_;
    CompileOperands operands_;
    FormingSet forming_;
};

} // namespace compop
