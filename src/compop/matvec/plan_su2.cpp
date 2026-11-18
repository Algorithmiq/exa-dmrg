#include "compop/matvec/plan_su2.hpp"
#include "compop/backend/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

#include <cstdio>
#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/matvec/budget.hpp"
#include "compop/matvec/compiler.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"

namespace compop {

// The U/V budget (doubles per stage buffer): the caller's value, the run's chunk setting, or the
// adaptive default carved from the free device memory after the operators, Ψ/σ and the Davidson
// subspace reserve — with the same 32-bit offset clamp as the Abelian plan.
long su2_uv_budget(const GpuCompBsPlan& p, long requested, bool tight) {
    long b = requested > 0 ? requested : compop_cfg().gpu_chunk_doubles;
    std::size_t ops = 0;
    for (const OperandHandle& o : p.ops)
        ops += static_cast<std::size_t>(o.size);
    const int maxdim = std::max(compop_cfg().dav_maxdim, kDavMinSubspace);
    const std::size_t reserve = ops + static_cast<std::size_t>(p.total_psi) + p.total_sig
                                + dav_working_bytes(maxdim, p.total_psi, 1) / sizeof(double);
    if (b <= 0) {
        b = 16L << 20;
        const std::size_t adaptive = adaptive_uv_budget_doubles(reserve, gpu_bs_clean_free_bytes());
        if (adaptive > static_cast<std::size_t>(b))
            b = static_cast<long>(adaptive);
    }
    if (tight) {
        const std::size_t need = reserve * sizeof(double) + (std::size_t{2} << 30);
        const std::size_t free_b = gpu_free_vram_bytes();
        const long fit = free_b > need ? static_cast<long>((free_b - need) / 2 / sizeof(double)) : 0;
        b = std::max(16L << 20, std::min(b, fit));
    }
    return std::min(b, 1L << 30);
}

SU2DevicePlan make_plan_su2(const SU2Heff& h, long uv_budget, const Distribution& dist) {
    return make_plan_su2(h, [uv_budget](const GpuCompBsPlan& p) { return su2_uv_budget(p, uv_budget); }, dist);
}

SU2DevicePlan make_plan_su2(const SU2Heff& h, const UvBudget& uv_budget, const Distribution& dist) {
    const SymmetryRules& rules = symmetry_rules();
    SU2DevicePlan d;
    d.expander = std::make_unique<SU2ChainExpander>(rules, h);
    d.expander->prepare();
    d.expander->units(h.terms, dist);
    // the stacked forming of the shell blocks the terms read, then the U/V budget from the complete
    // operand table
    FormingSet forming;
    forming.stacks = &h.stacks;
    PlanBudget pb;
    pb.uv = uv_budget;
    d.plan = PlanCompiler(compile_policy(rules), CompileOperands{}, forming).compile(*d.expander, pb);
    return d;
}

SU2Matvec::SU2Matvec(const SU2Heff& h, const Distribution& dist) : h_(h), dist_(dist) {}

DotBlockVec SU2Matvec::diagonal() const {
    return diagonal_su2(h_);
}

GpuCompBsPlan SU2Matvec::compile_device(bool tight) {
    SU2DevicePlan d;
    {
        CProfScope _t("su2/solve/plan");
        d = make_plan_su2(h_, [tight](const GpuCompBsPlan& p) { return su2_uv_budget(p, 0, tight); }, dist_);
    }
    if (prof_level() >= 2) { // the plan's shape: what the executor batches
        long long work = 0;
        for (const GpuCompBsPlan::G1& g : d.plan.g1)
            work += 2LL * g.rows * g.cols * g.k;
        for (const GpuCompBsPlan::G2& g : d.plan.g2)
            work += 2LL * g.rows * g.cols * g.k;
        std::size_t nshell = 0, nweight = 0;
        for (char f : d.plan.op_formed)
            nshell += f != 0;
        for (const GpuCompBsPlan::SForm& f : d.plan.sform)
            nweight += f.W.size();
        double up_mb = 0.0; // the operand blocks the ctor uploads (the formed ones are built on the device)
        for (std::size_t i = 0; i < d.plan.ops.size(); ++i)
            if (i >= d.plan.op_formed.size() || d.plan.op_formed[i] == 0)
                up_mb += d.plan.ops[i].size * 8.0 / 1048576.0;
        std::fprintf(stderr,
                     "[su2-plan] psi %d doubles · terms %zu · g1 %zu g2 %zu red %zu · chunks %zu · GEMM work %.3g "
                     "flop · U/V %ld/%ld · shells %zu formed from %zu entries · %zu stacks of %.3g weights · "
                     "upload %.0f MB\n",
                     d.plan.total_psi,
                     h_.terms.size(),
                     d.plan.g1.size(),
                     d.plan.g2.size(),
                     d.plan.red.size(),
                     d.plan.chunks.size(),
                     static_cast<double>(work),
                     d.plan.total_U,
                     d.plan.total_V,
                     nshell,
                     d.plan.form.size(),
                     d.plan.sform.size(),
                     static_cast<double>(nweight),
                     up_mb);
    }
    device_ex_ = std::move(d.expander);
    return std::move(d.plan);
}

GpuCompBsPlan SU2Matvec::compile_host() {
    CProfScope _t("su2/solve/plan");
    SU2DevicePlan d = make_plan_su2(h_, 0, dist_);
    host_ex_ = std::move(d.expander);
    return std::move(d.plan);
}

} // namespace compop
