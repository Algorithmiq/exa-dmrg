#include "compop/matvec/plan_su2.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <utility>

#include "compop/backend/device.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/matvec/budget.hpp"
#include "compop/matvec/compiler.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/memory/query.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/store/operand.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

// The U/V budget (doubles per stage buffer): the caller's value, the run's chunk setting, or the
// adaptive default carved from the device memory the decisions are made against (RunMemory) after
// the operators, Ψ/σ and the Davidson's working subspace over this rank's rows — the Abelian plan's
// reserve rule and 32-bit offset clamp.
long su2_uv_budget(const MatvecPlan& p, long requested, bool tight, int roots, int cols) {
    const Config& cfg = compop_cfg();
    long b = requested > 0 ? requested : cfg.gpu_chunk_doubles;
    std::size_t ops = 0;
    for (const OperandHandle& o : p.ops)
        ops += static_cast<std::size_t>(o.size);
    const int min_dim = dav_min_subspace(roots);
    const int maxdim = std::max(cfg.dav_maxdim, min_dim);
    const int dav_dim = cfg.dav_reserve_dim > 0
                            ? std::min(maxdim, std::max(cfg.dav_reserve_dim, roots > 1 ? min_dim : 0))
                        : cfg.dav_reserve_dim < 0 ? std::min(maxdim, min_dim)
                                                  : maxdim;
    const std::size_t reserve =
        ops + (static_cast<std::size_t>(p.total_psi) + p.total_sig) * static_cast<std::size_t>(cols)
        + dav_working_bytes(dav_dim, p.total_psi, compop_mpi().size, roots, cols) / sizeof(double);
    if (b <= 0) {
        b = 16L << 20;
        const RunContext* run = current_run();
        const std::size_t adaptive =
            adaptive_uv_budget_doubles(reserve, run ? run->mem.baseline() : mem_device_baseline());
        if (adaptive > static_cast<std::size_t>(b))
            b = static_cast<long>(adaptive);
    }
    if (tight) {
        const std::size_t need = reserve * sizeof(double) + (std::size_t{2} << 30);
        const std::size_t free_b = mem_device_free();
        const long fit = free_b > need ? static_cast<long>((free_b - need) / 2 / sizeof(double)) : 0;
        b = std::max(16L << 20, std::min(b, fit));
    }
    return std::min(b, 1L << 30);
}

SU2DevicePlan make_plan_su2(const SU2Heff& h, long uv_budget, const Distribution& dist, const GpuBondCtx* op_ctx) {
    return make_plan_su2(h, [uv_budget](const MatvecPlan& p) { return su2_uv_budget(p, uv_budget); }, dist, op_ctx);
}

SU2DevicePlan make_plan_su2(const SU2Heff& h,
                            const UvBudget& uv_budget,
                            const Distribution& dist,
                            const GpuBondCtx* op_ctx) {
    const SymmetryRules& rules = symmetry_rules();
    SU2DevicePlan d;
    d.expander = std::make_unique<SU2ChainExpander>(rules, h);
    d.expander->prepare();
    d.expander->units(h.terms, dist);
    // The operands resolve against the bond's context chain (the formed complementary operators are
    // resident there); the formed factor blocks are formed from their entries.
    const OperandResolver resolver(op_ctx);
    CompileOperands operands;
    operands.resolver = &resolver;
    FormingSet forming;
    forming.entries = h.shells ? &h.forms : nullptr;
    PlanBudget pb;
    pb.uv = uv_budget;
    d.plan = PlanCompiler(compile_policy(rules), operands, forming).compile(*d.expander, pb);
    return d;
}

SU2Matvec::SU2Matvec(const SU2Heff& h, const Distribution& dist, const GpuBondCtx* op_ctx)
    : h_(h),
      dist_(dist),
      op_ctx_(op_ctx) {}

DotBlockVec SU2Matvec::diagonal() const {
    SU2ChainExpander ex(symmetry_rules(), h_);
    ex.units(h_.terms, dist_);
    return ex.diagonal();
}

MatvecPlan SU2Matvec::compile_device(bool tight) {
    SU2DevicePlan d;
    {
        CProfScope _t("su2/solve/plan");
        const int k = roots(), kc = columns(); // U and V are held once per column
        d = make_plan_su2(
            h_,
            [tight, k, kc](const MatvecPlan& p) { return std::max(1L, su2_uv_budget(p, 0, tight, k, kc) / k); },
            dist_,
            op_ctx_);
    }
    if (prof_level() >= 2) { // the plan's shape: what the executor batches
        long long work = 0;
        for (const MatvecPlan::G1& g : d.plan.g1)
            work += 2LL * g.rows * g.cols * g.k;
        for (const MatvecPlan::G2& g : d.plan.g2)
            work += 2LL * g.rows * g.cols * g.k;
        std::size_t nshell = 0;
        for (char f : d.plan.op_formed)
            nshell += f != 0;
        // the operand blocks the ctor uploads (the formed ones are built on the device, the resident
        // ones referenced in place): read by the GEMMs, or forming sources only
        std::vector<char> read(d.plan.ops.size(), 0);
        for (const MatvecPlan::G1& g : d.plan.g1)
            read[static_cast<std::size_t>(g.b_op)] = 1;
        for (const MatvecPlan::G2& g : d.plan.g2)
            read[static_cast<std::size_t>(g.a_op)] = 1;
        const OperandResolver resolver(op_ctx_);
        double up_mb = 0.0, src_mb = 0.0, res_mb = 0.0;
        for (std::size_t i = 0; i < d.plan.ops.size(); ++i) {
            if (i < d.plan.op_formed.size() && d.plan.op_formed[i] != 0)
                continue;
            const double mb = d.plan.ops[i].size * 8.0 / 1048576.0;
            if (resolver.site(d.plan.ops[i]) != OperandSite::Upload)
                res_mb += mb;
            else
                (read[i] ? up_mb : src_mb) += mb;
        }
        std::fprintf(stderr,
                     "[su2-plan] psi %d doubles · terms %zu · g1 %zu g2 %zu red %zu · chunks %zu · GEMM work %.3g "
                     "flop · U/V %ld/%ld · shells %zu formed from %zu entries · upload %.0f MB, forming sources "
                     "%.0f MB, resident %.0f MB\n",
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
                     up_mb,
                     src_mb,
                     res_mb);
    }
    device_ex_ = std::move(d.expander);
    return std::move(d.plan);
}

MatvecPlan SU2Matvec::compile_host() {
    CProfScope _t("su2/solve/plan");
    SU2DevicePlan d = make_plan_su2(h_, 0, dist_, op_ctx_);
    host_ex_ = std::move(d.expander);
    return std::move(d.plan);
}

} // namespace compop
