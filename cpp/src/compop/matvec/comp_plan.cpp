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

// CompMatvec — the plans: the packed block-sparse GEMM plan (operator dedup, U/V chunking, forming
// wiring) under the device or the host budget, for either symmetry's chain expander. The reference
// matvec and the CPU plan replay live in comp.cpp.
#include "compop/heff/comp.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "compop/comm/mpi.hpp" // the rank count of the plan request
#include "compop/matvec/budget.hpp"
#include "compop/matvec/compiler.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/store/operand.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/config.hpp" // plan/chunking tuning knobs
#include "compop/util/cprof.hpp"  // prof_level (deep-debug prints)
#include "compop/util/run_context.hpp"

namespace compop {

// Device-Davidson subspace cap (Config::dav_maxdim, floor 8). The U/V budget reserve and the bond
// solve must agree on the same value — they do, since the config is fixed for the whole run.
// The device Davidson grows V/W lazily toward the cap, so lowering the knob shrinks both the
// reserve and the peak.
static int dav_maxdim_cfg(const Config& cfg) {
    const int m = cfg.dav_maxdim;
    return m < 8 ? 8 : m;
}

namespace {

// The device footprint of the plan's operands over this rank's units: the plan uploads and forms
// only the operators its own units reference. Formed comp-ops count at their
// full size (a compact shell occupies its whole block on the device). A block read in place from a
// resident set (the bond's context chain, the A/B region, the cre/des region at one rank) costs
// no d_op: those sets are in the driver's resident ledger already. cre/des-region hits count
// apart, once per region slot (a des key shares its cre slot): the budget decides whether they
// become d_op copies. stash: the parkable grow source (nullptr: none), searched for operands.
OperandCensus operand_census(const ChainExpander& ex,
                             const CompH& h,
                             const GpuBondCtx* op_ctx,
                             const GpuBondCtx* stash) {
    OperandCensus c;
    c.forms = !h.comp_forms.empty();
    {
        std::unordered_map<const BlockSparseOp*, char> seen;
        std::unordered_set<const double*> cd_seen;
        auto formed_op = [&](const BlockSparseOp* O) {
            return O->nblocks() && h.comp_forms.count(O->blk[0].data().data()) != 0;
        };
        const OperandResolver resolver(op_ctx);
        auto count = [&](const BlockSparseOp* O) {
            if (formed_op(O)) {
                c.formed_doubles += O->velems();
                return;
            }
            for (int x = 0; x < O->nblocks(); ++x) {
                const OperandHandle oh = operand_handle(*O, x);
                const std::size_t n = static_cast<std::size_t>(oh.size);
                const OperandLoc loc = resolver.probe(oh);
                if (loc.site == OperandSite::CdRegion || loc.site == OperandSite::CdStream) {
                    // a streamed slot's offset in the layout stands in for its device address
                    const double* slot = loc.site == OperandSite::CdRegion
                                             ? loc.dev
                                             : reinterpret_cast<const double*>(loc.stream_off + 1);
                    if (cd_seen.insert(slot).second)
                        c.cd_doubles += n;
                    continue;
                }
                c.ab_used = c.ab_used || operand_in_ab_region(oh);
                (loc.site == OperandSite::Upload ? c.up_doubles : c.ref_doubles) += n;
            }
        };
        for (long t = 0; t < ex.size(); ++t) {
            const BlockSparseOp *OL = nullptr, *OR = nullptr;
            ex.operands(t, OL, OR);
            if (OR && seen.emplace(OR, 0).second)
                count(OR);
            if (OL && seen.emplace(OL, 0).second)
                count(OL);
        }
    }
    if (!c.ab_used)
        for (const auto& kv : h.comp_forms) {
            for (const FormEntry& r : kv.second)
                if (operand_in_ab_region(source_operand(r))) {
                    c.ab_used = true;
                    break;
                }
            if (c.ab_used)
                break;
        }
    if (stash) {
        bool used = false;
        for (long t = 0; t < ex.size() && !used; ++t) {
            const BlockSparseOp *OL = nullptr, *OR = nullptr;
            ex.operands(t, OL, OR);
            for (const BlockSparseOp* O : {OL, OR})
                if (O)
                    for (int x = 0; x < O->nblocks() && !used; ++x)
                        used = stash->has_own(operand_handle(*O, x));
        }
        for (const auto& kv : h.comp_forms) {
            if (used)
                break;
            for (const FormEntry& r : kv.second)
                if (stash->has_own(source_operand(r))) {
                    used = true;
                    break;
                }
        }
        c.stash_used = used;
    }
    return c;
}

} // namespace

VecWindows CompMatvec::device_windows() const {
    const RunContext& run = *run_;
    const PsiLayout& L = ex_->layout();
    const int np = run.dist.size();
    if (!vec_windows_on(run.cfg, run.sym.spin_adapted(), np) || L.order != PsiOrder::QGroup || L.total <= 0)
        return {};
    return plan_vec_windows(L,
                            u1_group_shifts(),
                            vec_window_doubles(run.cfg.mv_window_doubles, L.total),
                            np,
                            run.cfg.mv_window_lean != 0);
}

PlanBudget CompMatvec::plan_budget_for(bool tight, long n, const VecWindows& windows) const {
    const MatvecMemory mem = matvec_memory(tight);
    const OperandCensus census = operand_census(*ex_, h, op_ctx_, mem.stash > 0 ? compop_park_stash_get() : nullptr);
    PlanRequest req;
    req.tight = tight;
    const RunContext& run = *run_;
    req.device_davidson = device() && !run.cfg.host_davidson;
    req.dav_maxdim = std::max(dav_maxdim_cfg(run.cfg), dav_min_subspace(roots()));
    req.roots = roots();
    req.cols = columns();
    req.chunk_budget = chunk_budget_;
    req.ranks = run.comm.size;
    if (!windows.empty()) { // the executor's windows and the space's rows instead of whole vectors
        req.parts = windows.rows;
        req.win_psi = windows.in_doubles;
        req.win_sig = windows.sig_len + (columns() > 1 ? windows.sig_doubles : 0);
    }
    // a tight rebuild after the ranks agreed on the solve: the region is released only where they
    // agreed the grow re-hydrates it
    if (const SolvePlan* sp = tight ? run.mem.solve_plan() : nullptr)
        req.may_arm_cd = sp->rehydrate;
    if (run.cfg.plan_policy == 0)
        return plan_budget(census, mem, n, n, req);
    // Policy V1: the run's capacity and the bond forecast's resident sets; the V0 decisions are
    // checked against them.
    MatvecMemory v1 = mem;
    v1.clean_free = run.mem.baseline();
    std::size_t reserve = 0;
    if (run.mem.solve_reserve(&reserve))
        v1.external = reserve;
    const PlanBudget b1 = plan_budget(census, v1, n, n, req);
    const PlanBudget b0 = plan_budget(census, mem, n, n, req);
    run.mem.shadow("v1 vs v0: formed set resident", b1.form_resident ? 1 : 0, b0.form_resident ? 1 : 0);
    run.mem.shadow("v1 vs v0: cre/des region armed", b1.arm_cd ? 1 : 0, b0.arm_cd ? 1 : 0);
    run.mem.shadow("v1 vs v0: stash parked", b1.park_stash ? 1 : 0, b0.park_stash ? 1 : 0);
    run.mem.shadow("v1 vs v0: U/V budget (doubles)",
                   static_cast<double>(b1.uv_budget),
                   static_cast<double>(b0.uv_budget));
    return b1;
}

MatvecPlan CompMatvec::make_device_plan(bool tight) const {
    if (!ex_)
        throw std::logic_error("CompMatvec: the plan of a bond that was not built");
    ex_->prepare();
    const VecWindows windows = device_windows();
    PlanBudget pb = plan_budget_for(tight, ex_->layout().total, windows);
    if (roots() > 1) // U and V are held once per column
        pb.uv_budget = std::max(1L, pb.uv_budget / roots());
    prepare_matvec_residency(*run_, pb);
    MatvecPlan p = compile_plan(pb, windows.empty() ? nullptr : &windows);
    p.released_bytes = pb.released;
    return p;
}

MatvecPlan CompMatvec::make_host_plan() const {
    if (!ex_)
        throw std::logic_error("CompMatvec: the plan of a bond that was not built");
    ex_->prepare();
    return compile_plan(host_plan_budget(chunk_budget_));
}

MatvecPlan CompMatvec::compile_plan(const PlanBudget& pb, const VecWindows* windows) const {
    // The units are this rank's (build): under MPI each rank's plan (and its d_op upload/forming
    // set) covers its own units — the σ it produces is partial and the driver completes it.
    // Content dedup: the factors feeding the matvec store their blocks as separate copies, so
    // distinct pointers often hold byte-identical operators that d_op holds once.
    CompilePolicy pol = compile_policy(run_->cfg, run_->sym);
    if (plan_batch_ > 0)
        pol.batch = plan_batch_; // the caller's override (set_plan_batch)
    // A stub reaching the content hash would read past its diagonal-only host buffer: the resolver
    // throws for a stub that misses every resident set. The forming sources resolve against the
    // bond's context chain only under the A/B host offload, where stub sources must find their
    // resident device copies.
    const OperandResolver resolver(op_ctx_);
    const OperandResolver source_resolver(run_->cfg.ab_offload != 0 ? op_ctx_ : nullptr);
    CompileOperands operands;
    operands.resolver = &resolver;
    operands.source_resolver = &source_resolver;
    operands.family = &h.op_family;
    operands.tag = &h.op_tag;
    FormingSet forming;
    forming.entries = &h.comp_forms;
    CompileStats st;
    MatvecPlan p = PlanCompiler(pol, operands, forming).compile(*ex_, pb, &st, windows);

    if (prof_level() >= 3) // plan phase timings — deep debug only
        std::fprintf(stderr,
                     "    [debug] plan phase1(par) %.1f · phase2a(dedup) %.1f · phase2b(write) %.1f · "
                     "forming(recipe) %.1f s\n",
                     st.expand,
                     st.place,
                     st.write,
                     st.forming);

    if (run_->cfg.debug) { // host-memory breakdown of the per-bond GPU plan
        auto mb = [](std::size_t n, std::size_t sz) { return n * sz / 1048576.0; };
        std::size_t op_b = 0;
        for (const OperandHandle& o : p.ops)
            op_b += static_cast<std::size_t>(o.size) * sizeof(double);
        std::fprintf(stderr,
                     "[PLAN] ML=%d MR=%d nterm=%d terms=%.0fMB | g1=%zu(%.0fMB) g2=%zu(%.0fMB) red=%zu(%.0fMB) "
                     "tps_peak=%.0fMB opdata=%.0fMB | total_U=%ld total_V=%ld(%.0fMB) chunks=%zu\n",
                     ML,
                     MR,
                     nterm,
                     mb(static_cast<std::size_t>(ex_->total()), sizeof(U1ChainExpander::Unit)),
                     p.g1.size(),
                     mb(p.g1.size(), sizeof(MatvecPlan::G1)),
                     p.g2.size(),
                     mb(p.g2.size(), sizeof(MatvecPlan::G2)),
                     p.red.size(),
                     mb(p.red.size(), sizeof(MatvecPlan::Red)),
                     st.pass_peak_bytes / 1048576.0,
                     op_b / 1048576.0,
                     p.total_U,
                     p.total_V,
                     mb(static_cast<std::size_t>(p.total_U + p.total_V), sizeof(double)),
                     p.chunks.size());
    }
    // The sector hashes of the bond: setH over the sorted (n,2sz) labels of the L and R sectors, dimH
    // over the labels and the dimensions.
    if (prof_level() >= 3) { // plan signature (op counts + determinism hashes) — deep debug only
        const std::vector<SecRange>& Ls = h.sysSecs;
        const std::vector<SecRange>& Rs = h.envSecs;
        const int nL = static_cast<int>(Ls.size()), nR = static_cast<int>(Rs.size());
        auto hsec = [](const std::vector<SecRange>& S, bool withdim) -> std::uint64_t {
            std::vector<std::array<int, 3>> v;
            v.reserve(S.size());
            for (const SecRange& s : S)
                v.push_back({s.q.n, s.q.two_sz, withdim ? s.len : 0});
            std::sort(v.begin(), v.end());
            std::uint64_t hh = 1469598103934665603ull;
            for (const auto& a : v)
                for (int x : a)
                    hh = (hh ^ static_cast<unsigned int>(x)) * 1099511628211ull;
            return hh;
        };
        const std::uint64_t setH = hsec(Ls, false) * 31 + hsec(Rs, false);
        const std::uint64_t dimH = hsec(Ls, true) * 31 + hsec(Rs, true);
        std::fprintf(stderr,
                     "    [debug] plan ML=%d MR=%d nterm=%d nL=%d nR=%d g1=%zu g2=%zu red=%zu nop=%zu "
                     "setH=%016llx dimH=%016llx\n",
                     ML,
                     MR,
                     nterm,
                     nL,
                     nR,
                     p.g1.size(),
                     p.g2.size(),
                     p.red.size(),
                     p.ops.size(),
                     static_cast<unsigned long long>(setH),
                     static_cast<unsigned long long>(dimH));
    }
    return p;
}

} // namespace compop
