#pragma once

#include <functional>
#include <vector>

#include "compop/core/blockvec.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/plan.hpp"

namespace compop {

// The spin-adapted matvec as a GpuCompBsPlan — the SAME plan the Abelian block-sparse executor
// (GpuCompBs) runs, so the device matvec and the device Davidson need no spin-adapted device
// code. Every GEMM chain of apply_su2 — a term, a Ψ block (e1, e2), an effective L block
// lk → lb and an effective R block rk → rb — becomes stage 1  U = Ψ · op(R block), stage 2
// V = op(L block) · U and a ζ-reduction σ(o1, o2) += ζ · V.
//
// Where the recoupling scalar rides. The chain weight (chain_weight_su2: the dot transitions,
// the three recoupling scalars, the JW sign, the adjoint scales of both blocks) depends on the
// input AND output entries of both sides, so it cannot be applied to an intermediate that is
// summed over one of them. The plan therefore keys the stage-1 slot by (Ψ block, output R
// block sector) — the same intermediate for every output entry that shares the R block — and
// the stage-2 slot by (output entry pair, weight): chains into the same output with the same
// weight share the slot, and the weight is that slot's ζ. Both GEMM stages run with alpha 1.
// In the Abelian limit every chain of a term has the same weight, and the structure collapses
// to the Abelian plan's. Batching by shape is a property of the executor, untouched here.
//
// Identities. A term with the identity on the R block reads Ψ directly in stage 2 (the plan's
// Ψ-backed slot); one with the identity on the L block reduces its stage-1 slot directly
// (U-backed). A term with the identity on BOTH blocks — the centre-site-only pieces of the two
// block Hamiltonians — uses an explicit identity operator on the L block, which the plan owns.
struct SU2DevicePlan {
    GpuCompBsPlan plan;
    DotBlockVec structure; // the canonical Ψ structure; its block order is the packed order
    BlockSparseOp identity_L;

    // The packed vectors of the plan (GpuCompBs::apply operands) from / to the canonical
    // structure. Blocks of `v` outside the structure are ignored, missing ones read as zero.
    std::vector<double> pack(const DotBlockVec& v) const;
    DotBlockVec unpack(const std::vector<double>& packed) const;
};

// The U/V budget of a plan (doubles per stage buffer), from its operand table and Ψ/σ sizes.
using UvBudget = std::function<long(const GpuCompBsPlan&)>;

// The run's U/V budget of a spin-adapted plan: requested > 0, else the chunk setting, else the
// free device memory next to the operators, Ψ/σ and the Davidson subspace.
long su2_uv_budget(const GpuCompBsPlan& p, long requested);

// Build the plan of a bond Hamiltonian. uv_budget (doubles per stage buffer) bounds the reused
// U/V buffers by chunking the terms; the compile calls it once its operand table is known.
// The plan points into the operators the term list references, so the SU2Heff (and the blocks
// its borrowed factors point into) must outlive the plan's consumers.
// Only this rank's terms (dist) enter the plan.
SU2DevicePlan make_plan_su2(const SU2Heff& h, const UvBudget& uv_budget, const Distribution& dist = dist_1d());
// The same with su2_uv_budget(requested).
SU2DevicePlan make_plan_su2(const SU2Heff& h, long uv_budget = 0, const Distribution& dist = dist_1d());

// The device Davidson on a bond: builds the plan and the executor, runs gpu_davidson_ground
// with the packed preconditioner diagonal and guess, and returns the energy with `psi` holding
// the converged vector. NaN when the device path is unavailable (no device, the host-Davidson
// kill switch, a resource bail-out) — the caller then solves on the host.
double davidson_su2_gpu(const SU2Heff& h,
                        const DotBlockVec& diag,
                        DotBlockVec& psi,
                        int max_it,
                        double rtol,
                        const Distribution& dist = dist_1d());

} // namespace compop
