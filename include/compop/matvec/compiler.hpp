#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <unordered_map>
#include <vector>

#include "compop/matvec/plan.hpp"
#include "compop/store/operand.hpp"

// The plan compiler: merges the GEMM chains of a bond's units into one GpuCompBsPlan (the operand
// table, the chunks over the reused U/V buffers and the forming of the formed operands), for both
// symmetries, under a CompilePolicy. It measures nothing and has no side effects; the budget it
// compiles under is decided before (matvec/budget.hpp).

namespace compop {

struct FormEntry;
struct StackForm;
struct PlanBudget;

// The GEMM chains of one unit: its stage-1 and stage-2 entries and reductions with U/V offsets
// local to the unit, operand ids into its own operand list, and its U/V extents.
struct UnitChains {
    std::vector<GpuCompBsPlan::G1> g1;
    std::vector<GpuCompBsPlan::G2> g2;
    std::vector<GpuCompBsPlan::Red> red;
    std::vector<OperandHandle> ops;
    long uloc = 0, vloc = 0;
    bool empty() const { return g1.empty() && g2.empty() && red.empty(); }
};

// The units a plan is compiled from.
struct UnitSource {
    const PsiLayout* layout = nullptr; // the packed Ψ/σ layout the chains address
    long count = 0;                    // this rank's units
    // The chains of unit u; called concurrently for distinct units.
    std::function<void(long u, UnitChains& out)> expand;
    // The cost key of unit u, for COMPOP_COST_DUMP (empty: the units carry none).
    std::function<int(long u)> cost_key;
    // Called for every operand of every unit in plan order, before it enters the table (empty: none).
    std::function<void(long u, const OperandHandle& op)> audit;
};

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
};

// The forming of the formed operands. entries: per formed block (keyed by its host buffer) the
// weighted sources it is the sum of, wired after the merge and rolled through the chunk windows of
// a rolling plan. stacks: stacked formings over the blocks the units read, wired once the operand
// table is complete and before the merge (one-pass compiles only); a plan with a stack list sizes
// op_formed even when the list is empty.
struct FormingSet {
    const std::map<const double*, std::vector<FormEntry>>* entries = nullptr;
    const std::vector<StackForm>* stacks = nullptr;
    bool formed(const double* host) const { return entries && entries->count(host) != 0; }
};

// The source of a forming entry as an operand.
OperandHandle source_operand(const FormEntry& e);

// What the operand table knows about the operands besides their handles.
struct CompileOperands {
    const OperandResolver* resolver = nullptr;                              // a unit operand's site (content dedup)
    const OperandResolver* source_resolver = nullptr;                       // a forming source's site
    const std::unordered_map<const double*, signed char>* family = nullptr; // op_fam
    const std::unordered_map<const double*, OpTag>* tag = nullptr;          // op_tag
};

// Wall times of the compile phases (bsprof only) and the largest pass of unit chains (debug only).
struct CompileStats {
    double expand = 0.0, place = 0.0, write = 0.0, forming = 0.0;
    std::size_t pass_peak_bytes = 0;
};

class PlanCompiler {
public:
    PlanCompiler(const CompilePolicy& policy, const CompileOperands& operands, const FormingSet& forming)
        : policy_(policy),
          operands_(operands),
          forming_(forming) {}
    // The plan of the units under the budget: the units' chains in unit order, a chunk closing
    // where the next unit would pass the U/V budget or the rolling window budget.
    GpuCompBsPlan compile(const UnitSource& units, const PlanBudget& budget, CompileStats* stats = nullptr) const;

private:
    CompilePolicy policy_;
    CompileOperands operands_;
    FormingSet forming_;
};

} // namespace compop
