#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "compop/core/blockvec.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/expander.hpp"
#include "compop/matvec/matvec.hpp"
#include "compop/matvec/plan.hpp"

namespace compop {

// The spin-adapted matvec as a MatvecPlan — the same plan the Abelian block-sparse executor
// (GpuExecutor) runs, so the device matvec and the device Davidson need no spin-adapted device
// code. Every GEMM chain of apply_su2 — a term, a Ψ block (e1, e2), an effective L block
// lk → lb and an effective R block rk → rb — becomes stage 1  U = Ψ · op(R block), stage 2
// V = op(L block) · U and a ζ-reduction σ(o1, o2) += ζ · V.
//
// Where the recoupling scalar rides. The chain weight (chain_weight_su2: the dot transitions,
// the three recoupling scalars, the JW sign, the adjoint scales of both blocks) depends on the
// input and output entries of both sides, so it cannot be applied to an intermediate that is
// summed over one of them. The plan therefore keys the stage-1 slot by (Ψ block, output R
// block sector) — the same intermediate for every output entry that shares the R block — and
// the stage-2 slot by (output entry pair, weight): chains into the same output with the same
// weight share the slot, and the weight is that slot's ζ. Both GEMM stages run with alpha 1.
// In the Abelian limit every chain of a term has the same weight, and the structure collapses
// to the Abelian plan's. Batching by shape is a property of the executor, untouched here.
//
// Identities. A term with the identity on the R block reads Ψ directly in stage 2 (the plan's
// Ψ-backed slot); one with the identity on the L block reduces its stage-1 slot directly
// (U-backed). A term with the identity on both blocks — the centre-site-only pieces of the two
// block Hamiltonians — uses an explicit identity operator on the L block, which the expander owns.
// The packed vectors of the plan (GpuExecutor::apply operands) come from and go to the canonical
// structure through plan.psi (psi_layout_su2).
//
// The chains come from the SU2ChainExpander and the plan from the PlanCompiler under the SU(2)
// compile policy.
struct SU2DevicePlan {
    MatvecPlan plan;
    std::unique_ptr<SU2ChainExpander> expander; // holds the identity the plan's operands point into
};

// The U/V budget of a plan (doubles per stage buffer), from its operand table and Ψ/σ sizes.
using UvBudget = std::function<long(const MatvecPlan&)>;

// The run's U/V budget of a spin-adapted plan: requested > 0, else the chunk setting, else the
// free device memory next to the operators, Ψ/σ and the Davidson subspace. tight: at most what the
// VRAM free now holds next to them (the request after an executor that did not fit). roots, cols:
// the block solve's roots and the columns one apply takes (Ψ and σ held cols times).
long su2_uv_budget(const MatvecPlan& p, long requested, bool tight = false, int roots = 1, int cols = 1);

// Build the plan of a bond Hamiltonian. uv_budget (doubles per stage buffer) bounds the reused
// U/V buffers by chunking the terms; the compile calls it once its operand table is known.
// The plan points into the operators the term list references, so the SU2Heff (and the blocks
// its borrowed factors point into) must outlive the plan's consumers.
// Only this rank's terms (dist) enter the plan. op_ctx: the bond's resident operators (the formed
// complementary P'/Q'), which the plan references in place.
SU2DevicePlan make_plan_su2(const SU2Heff& h,
                            const UvBudget& uv_budget,
                            const Distribution& dist = dist_1d(),
                            const GpuBondCtx* op_ctx = nullptr);
// The same with su2_uv_budget(requested).
SU2DevicePlan make_plan_su2(const SU2Heff& h,
                            long uv_budget = 0,
                            const Distribution& dist = dist_1d(),
                            const GpuBondCtx* op_ctx = nullptr);

// The spin-adapted bond matvec over a term list, which must outlive it: the device plan and the
// host plan are the same compile (su2_uv_budget), and the executors run them. op_ctx: the bond's
// resident operators (the executor references them in place; it must outlive the matvec).
class SU2Matvec final : public Matvec {
public:
    SU2Matvec(const SU2Heff& h, const Distribution& dist = dist_1d(), const GpuBondCtx* op_ctx = nullptr);
    // Over this rank's terms: above one rank a partial that the solve completes.
    DotBlockVec diagonal() const override;
    bool diagonal_partial() const override { return true; }

protected:
    MatvecPlan compile_device(bool tight) override;
    MatvecPlan compile_host() override;
    const GpuBondCtx* op_ctx() const override { return op_ctx_; }
    const char* build_scope() const override { return "su2/solve/upload+form"; }

private:
    const SU2Heff& h_;
    const Distribution& dist_;
    const GpuBondCtx* op_ctx_;
    // the expanders hold the identity operand each plan reads
    std::unique_ptr<SU2ChainExpander> device_ex_, host_ex_;
};

} // namespace compop
