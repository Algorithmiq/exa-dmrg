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
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "compop/comm/mpi.hpp" // the rank count of the plan request
#include "compop/matvec/budget.hpp"
#include "compop/matvec/compiler.hpp"
#include "compop/matvec/panels.hpp"
#include "compop/matvec/reach.hpp"
#include "compop/matvec/row_forming.hpp"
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

// Config::mv_reach_report: what this rank's plan reads of Ψ and writes of σ, its column's cells,
// what its units would read if each wrote σ only in the cells (cell_reach: this rank's units, its
// grid row's, its row's per term family (HTerm::cost_key % 8: 0 two-index, 1 S coupling, 2 and 3
// internal couplings, 4 H) and every unit), and the windows' input and σ doubles; on rank 0 also the
// cell reach of every unit for the cut over 2, 4, 8 and 16 columns. Doubles of one column.
void report_reach(const RunContext& run, const CompH& h, const ChainExpander* ex, const MatvecPlan& p) {
    static long seq = 0;
    const Distribution& dist = run.dist;
    const PlanReach pr = plan_reach(p);
    const auto* u1 = dynamic_cast<const U1ChainExpander*>(ex);
    const HTerm* kt = nullptr;
    for (const HTerm& t : h.terms)
        if (t.keep && t.keep_side >= 0) {
            kt = &t;
            break;
        }
    const int rank = dist.rank(), my_row = dist.grid().row_of(rank);
    std::string model;
    if (u1 && kt) {
        const int side = kt->keep_side;
        const KeepRows& cells = *kt->keep;
        const auto all = [](const U1ChainExpander::Unit&) { return true; };
        const auto in_row = [&](const U1ChainExpander::Unit& t) { return dist.grid().row_of(t.owner) == my_row; };
        char buf[512];
        std::snprintf(buf,
                      sizeof buf,
                      " side=%c cells=%ld own=%ld row=%ld every=%ld fam",
                      side == 0 ? 'L' : 'R',
                      u1->cell_doubles(side, cells),
                      u1->cell_reach(side, cells, false, all),
                      u1->cell_reach(side, cells, true, in_row),
                      u1->cell_reach(side, cells, true, all));
        model = buf;
        for (int f = 0; f < 5; ++f) {
            const long r = u1->cell_reach(side, cells, true, [&](const U1ChainExpander::Unit& t) {
                return in_row(t) && t.key >= 0 && t.key % 8 == f;
            });
            model += (f ? "," : "=") + std::to_string(r);
        }
    }
    // The cut over 2 to 16 columns: on rank 0, the side that carries the complementary P and Q
    const int x_side = kt ? kt->keep_side : !h.env.P.empty() ? 1 : !h.sys.P.empty() ? 0 : -1;
    if (u1 && rank == 0 && x_side >= 0) {
        const int side = x_side;
        const std::vector<SecRange>& xs = side == 0 ? h.sysSecs : h.envSecs;
        std::vector<int> rows(xs.size());
        for (std::size_t s = 0; s < xs.size(); ++s)
            rows[s] = xs[s].len;
        // the column's rows of the sectors
        const auto keep_of = [&](const CellCut& cut, int c) {
            KeepRows k;
            k.lo.assign(rows.size(), 0);
            k.hi.assign(rows.size(), 0);
            for (const RowRange& rr : cut[static_cast<std::size_t>(c)]) {
                k.lo[static_cast<std::size_t>(rr.sector)] = rr.lo;
                k.hi[static_cast<std::size_t>(rr.sector)] = rr.hi;
            }
            return k;
        };
        // every unit, and the families of HTerm::cost_key % 8: two-index, S couplings, internal
        // couplings, H
        const std::array<std::pair<int, int>, 4> fams = {{{0, 0}, {1, 1}, {2, 3}, {4, 4}}};
        const U1ChainExpander::CellMap every =
            u1->cell_map(side, true, [](const U1ChainExpander::Unit&) { return true; });
        std::vector<U1ChainExpander::CellMap> fam_map;
        for (const auto& [f0, f1] : fams)
            fam_map.push_back(u1->cell_map(side, true, [f0 = f0, f1 = f1](const U1ChainExpander::Unit& t) {
                return t.key >= 0 && t.key % 8 >= f0 && t.key % 8 <= f1;
            }));
        std::string what_if, by_fam;
        char buf[256];
        for (const int cols : {2, 4, 8, 16}) {
            const CellCut cut = kt ? dist.cell_cut(rows, cols)
                                   : cell_cut(rows, std::vector<double>(rows.size(), 1.0), cols, run.cfg.dist2d_ranges);
            long rmax = 0, cmax = 0;
            double rsum = 0.0;
            std::array<long, 4> fmax{};
            for (int c = 0; c < cols; ++c) {
                const KeepRows k = keep_of(cut, c);
                const long r = u1->cell_reach(every, k);
                rmax = std::max(rmax, r);
                rsum += static_cast<double>(r);
                cmax = std::max(cmax, u1->cell_doubles(side, k));
                for (std::size_t f = 0; f < fams.size(); ++f)
                    fmax[f] = std::max(fmax[f], u1->cell_reach(fam_map[f], k));
            }
            std::snprintf(buf, sizeof buf, " P%d=%ld/%.0f/%ld", cols, rmax, rsum / cols, cmax);
            what_if += buf;
            std::snprintf(buf, sizeof buf, " P%d=%ld,%ld,%ld,%ld", cols, fmax[0], fmax[1], fmax[2], fmax[3]);
            by_fam += buf;
        }
        std::fprintf(stderr,
                     "[reach-if] n=%ld psi=%ld side=%c (every unit; max/mean reach, max cells)%s fam(max: two-index,S,"
                     "internal,H)%s\n",
                     seq,
                     p.total_psi,
                     side == 0 ? 'L' : 'R',
                     what_if.c_str(),
                     by_fam.c_str());
    }
    // The operator panels the plan reads: per operand block the rectangle its entries reference,
    // against the whole block, per family (fam_code: cre A B S P Q H, and the rest).
    {
        struct Box {
            int r0 = 1 << 30, r1 = 0, c0 = 1 << 30, c1 = 0;
            void add(int a0, int a1, int b0, int b1) {
                r0 = std::min(r0, a0);
                r1 = std::max(r1, a1);
                c0 = std::min(c0, b0);
                c1 = std::max(c1, b1);
            }
        };
        std::vector<Box> used(p.ops.size());
        std::vector<int> ld(p.ops.size(), 0);
        for (const MatvecPlan::G1& e : p.g1) {
            Box& b = used[static_cast<std::size_t>(e.b_op)];
            ld[static_cast<std::size_t>(e.b_op)] = e.b_ld;
            const int n = e.op_left ? e.rows : e.cols;
            if (e.transB != e.op_left)
                b.add(e.b_row, e.b_row + n, e.b_col, e.b_col + e.k);
            else
                b.add(e.b_row, e.b_row + e.k, e.b_col, e.b_col + n);
        }
        for (const MatvecPlan::G2& e : p.g2) {
            Box& b = used[static_cast<std::size_t>(e.a_op)];
            ld[static_cast<std::size_t>(e.a_op)] = e.a_ld;
            const int n = e.op_right ? e.cols : e.rows;
            if (e.transA != e.op_right)
                b.add(e.a_row, e.a_row + e.k, e.a_col, e.a_col + n);
            else
                b.add(e.a_row, e.a_row + n, e.a_col, e.a_col + e.k);
        }
        std::array<double, 8> held{}, panel{};
        for (std::size_t i = 0; i < p.ops.size(); ++i) {
            const auto f = h.op_family.find(p.ops[i].host);
            const std::size_t fam = f != h.op_family.end() && f->second >= 0 && f->second < 7 ? f->second : 7;
            held[fam] += static_cast<double>(p.ops[i].size);
            const Box& b = used[i];
            if (b.r1 > b.r0 && b.c1 > b.c0 && ld[i] > 0)
                panel[fam] += std::min(static_cast<double>(p.ops[i].size),
                                       static_cast<double>(b.r1 - b.r0) * static_cast<double>(b.c1 - b.c0));
        }
        std::string hf, pf;
        for (std::size_t f = 0; f < 8; ++f) {
            hf += (f ? "," : "") + std::to_string(static_cast<long>(held[f]));
            pf += (f ? "," : "") + std::to_string(static_cast<long>(panel[f]));
        }
        const BoxShape& bs = dist.box_shape();
        const int col = dist.grid().col_of(rank);
        // what the units read and write, of the families the boxes take (pair terms, couplings of pair
        // keys, H) and of the rest (the terms keyed to one rank's S or cre)
        std::pair<long, long> boxed{0, 0}, rest{0, 0};
        if (u1) {
            boxed = u1->unit_reach([](const U1ChainExpander::Unit& t) {
                return t.key < 0 || t.key % 8 == 0 || t.key % 8 == 2 || t.key % 8 == 4;
            });
            rest = u1->unit_reach(
                [](const U1ChainExpander::Unit& t) { return t.key >= 0 && (t.key % 8 == 1 || t.key % 8 == 3); });
        }
        std::fprintf(stderr,
                     "[box] n=%ld r=%d shape=%dx%dx%d k=%d j=%d slot=%d psi=%ld read_boxed=%ld written_boxed=%ld "
                     "read_rest=%ld written_rest=%ld held(cre,A,B,S,P,Q,H,rest)=%s panel=%s half=%d/%d\n",
                     seq,
                     rank,
                     bs.k,
                     bs.j,
                     bs.p,
                     bs.k_of(col),
                     bs.j_of(col),
                     bs.slot_of(col),
                     p.total_psi,
                     boxed.first,
                     boxed.second,
                     rest.first,
                     rest.second,
                     hf.c_str(),
                     pf.c_str(),
                     bs.h_of(col),
                     bs.h);
    }
    const long win_in = p.windowed() ? p.vw.in_doubles : p.total_psi;
    const long win_sig = p.windowed() ? p.vw.sig_len : p.total_sig;
    std::fprintf(stderr,
                 "[reach] n=%ld r=%d grid=%dx%d col=%d ML=%d MR=%d psi=%ld in=%ld inbox=%ld out=%ld outbox=%ld "
                 "win_in=%ld win_sig=%ld nwin=%d%s\n",
                 seq,
                 rank,
                 dist.grid().rows,
                 dist.grid().cols,
                 dist.grid().col_of(rank),
                 h.ML,
                 h.MR,
                 p.total_psi,
                 pr.in_exact,
                 pr.in_box,
                 pr.out_exact,
                 pr.out_box,
                 win_in,
                 win_sig,
                 p.windowed() ? p.vw.count() : 0,
                 model.c_str());
    ++seq;
}

} // namespace

VecWindows CompMatvec::device_windows() const {
    const RunContext& run = *run_;
    const PsiLayout& L = ex_->layout();
    const int np = run.dist.size();
    if (!vec_windows_on(run.cfg, run.sym.spin_adapted(), np) || L.order != PsiOrder::QGroup || L.total <= 0)
        return {};
    // the reach form: one window over the whole vector, its parts the flat slices
    if (reach_form())
        return plan_vec_windows(L, u1_group_shifts(), L.total, np, false);
    return plan_vec_windows(L,
                            u1_group_shifts(),
                            vec_window_doubles(run.cfg.mv_window_doubles, L.total),
                            np,
                            run.cfg.mv_window_lean != 0);
}

bool CompMatvec::reach_form() const {
    const RunContext& run = *run_;
    return run.cfg.mv_reach != 0 && run.dist.size() > 1 && !run.sym.spin_adapted()
           && (run.cfg.mv_reach == 2 || run.dist.cells());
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
    req.cols = reach_form() ? 1 : columns(); // the reach form applies one column at a time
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
    if (roots() > 1 && !reach_form()) // U and V are held once per column
        pb.uv_budget = std::max(1L, pb.uv_budget / roots());
    prepare_matvec_residency(*run_, pb);
    pb.form_windows = run_->cfg.dotext_cells != 0;
    MatvecPlan p = compile_plan(pb, windows.empty() ? nullptr : &windows);
    p.released_bytes = pb.released;
    if (fine_forming(run_->cfg, run_->dist)) {
        // the formed blocks of the grid row, and which of them this plan's operands are
        p.row_forms = row_forms_of(h);
        std::unordered_map<const double*, int> at;
        for (std::size_t n = 0; n < p.row_forms.size(); ++n)
            at.emplace(p.row_forms[n].block, static_cast<int>(n));
        p.op_row.assign(p.ops.size(), -1);
        for (std::size_t i = 0; i < p.ops.size() && i < p.op_formed.size(); ++i)
            if (p.op_formed[i]) {
                const auto it = at.find(p.ops[i].host);
                if (it != at.end())
                    p.op_row[i] = it->second;
            }
    }
    if (run_->cfg.mv_reach_report != 0)
        report_reach(*run_, h, ex_.get(), p);
    if (!windows.empty() && reach_form())
        make_reach_plan(p);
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
    if (h.panels) // the windows of the blocks the bond's panel store holds
        take_panels(p, *h.panels);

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
