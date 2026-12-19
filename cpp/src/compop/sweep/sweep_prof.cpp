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

#include "compop/sweep/sweep_prof.hpp"
#include "compop/backend/memory.hpp"
#include "compop/memory/report.hpp"
#include "compop/util/malloc_compat.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "compop/algebra/dotblocks.hpp" // comps_form_counts — the comp-S forming volume counters
#include "compop/backend/device.hpp"
#include "compop/comm/commledger.hpp" // comm_ledger_report — the per-collective communication table
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"        // compop_gather_double / compop_allreduce_sum (per-rank summary)
#include "compop/matvec/executor.hpp" // gpu_bs_*_peak_bytes, gpu_comp_gemm_flops
#include "compop/matvec/gemm_dump.hpp"
#include "compop/util/bsprof.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/rssmark.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

RbB renorm_doubles(const RenormBlock &X) {
    RbB r;
    for (const auto &cs : X.cre)
        for (const auto &o : cs) {
            r.cd += o.elems();
            if (o.shell())
                r.cd_stub += o.elems();
        }
    for (const auto &cs : X.des)
        for (const auto &o : cs) {
            r.cd += o.elems();
            if (o.shell())
                r.cd_stub += o.elems();
        }
    for (const auto &kv : X.A.m)
        r.A += kv.second.elems();
    for (const auto &kv : X.B.m)
        r.B += kv.second.elems();
    for (const auto &kv : X.P.m)
        r.P += kv.second.elems();
    for (const auto &kv : X.Q.m)
        r.Q += kv.second.elems();
    for (const auto &kv : X.S.m) {
        r.S += kv.second.elems();
        if (kv.second.shell())
            r.s_stub += kv.second.elems();
    }
    r.H = X.H.elems();
    return r;
}

void store_peaks_note(StorePeaks &pk, const RenormBlock &L, const RenormBlock &R) {
    const RbB l = renorm_doubles(L), r = renorm_doubles(R);
    const double dist = static_cast<double>(l.A + l.B + l.P + l.Q + r.A + r.B + r.P + r.Q);
    const double repl = static_cast<double>(l.cd + l.S + l.H + r.cd + r.S + r.H);
    if (dist > pk.dist)
        pk.dist = dist;
    if (repl > pk.repl) {
        pk.repl = repl;
        pk.repl_cd = static_cast<double>(l.cd + r.cd);
        pk.repl_s = static_cast<double>(l.S + r.S);
        pk.stub_cd = static_cast<double>(l.cd_stub + r.cd_stub);
        pk.stub_s = static_cast<double>(l.s_stub + r.s_stub);
    }
}

std::size_t dotop_doubles(const DotOp &o) {
    std::size_t n = 0;
    for (const auto &b : o.blk)
        n += b.elems();
    for (const auto &f : o.facs)
        n += f.block.elems() + f.dot.data().size();
    return n;
}

std::size_t dbv_doubles(const DotBlockVec &v) {
    std::size_t n = 0;
    for (const BlockVec &b : v.blk)
        n += static_cast<std::size_t>(b.stored());
    return n;
}

std::size_t sb_doubles(const StateBlock &s) {
    std::size_t n = 0;
    for (const DotBlockVec &r : s.roots)
        n += dbv_doubles(r);
    return n;
}

void prof_take_snap(ProfSnap &s, const SweepTimers &t, double ooc_save_wait, double ooc_load_wait) {
    s.wall = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    s.build = t.build;
    s.mv = t.mv;
    s.dec = t.decimate;
    s.grow = t.grow;
    s.pred = t.predict;
    s.meas = t.measure;
    s.msh = t.meas_hyd;
    s.os = ooc_save_wait;
    s.ol = ooc_load_wait;
    bsprof_snapshot(s.bs);
    gpu_res_prof_seconds(s.rg);
    gpu_res_prof_hpsplit(s.hp);
    s.mvf = gpu_comp_gemm_flops() + host_matvec_flops();
    s.mvup = gpu_comp_upload_bytes();
    gpu_comp_counts(s.mvc);
    s.mvb_max = t.mv_bond_max;
    s.mvb_mean = t.mv_bond_mean;
    s.ccut_max = t.cell_cut_max;
    s.ccut_mean = t.cell_cut_mean;
    s.cwalk = t.cell_walk;
    gpu_comp_gemm_flops_by_family(s.mvff);
    s.gwf = gpu_res_gemm_flops();
    for (int i = 0; i < 5; ++i)
        s.fpq[i] = t.fpq_rg[i];
    s.fpqf = t.fpq_flops;
    s.fpq_sd = t.fpq_stored_doubles;
    for (int i = 0; i < 5; ++i)
        s.csf[i] = t.csf_rg[i];
    s.csff = t.csf_flops;
    s.b_sys = cprof_get("build/sys");
    s.b_env = cprof_get("build/env");
    s.b_cS = cprof_get("build/compS-form");
    s.b_cPQ = cprof_get("build/compPQ-form");
    s.b_csm = cprof_get("build/compS-merge");
    s.b_csfg = cprof_get("build/compS-form-gpu");
    s.b_split = cprof_get("build/compS-split");
    s.b_su2t = cprof_get("build/su2-terms");
    s.csg_bsb = cprof_get("compSg/bsblock");
    s.csg_rec = cprof_get("compSg/recipe");
    s.csg_form = cprof_get("compSg/form");
    s.csg_rec_build = cprof_get("compSg/recipe/build");
    s.csg_plan = cprof_get("compSg/form/plan");
    s.csg_red = cprof_get("compSg/reduce");
    s.csg_unp = cprof_get("compSg/unpack");
    s.csg_rdir = cprof_get("compSg/reduce-dir");
    s.csg_cmp = cprof_get("compSg/complete");
    s.csg_rowx = cprof_get("compSg/rowx") + cprof_get("compSg/rowx0");
    s.csg_rowg = cprof_get("compSg/rowg");
    s.csg_pack = cprof_get("compSg/pack");
    s.csg_alloc = cprof_get("compSg/alloc");
    s.fq_rows = cprof_get("formPQ/rows");
    s.fq_rowx = cprof_get("formPQ/rowx") + cprof_get("formPQ/rowx0");
    s.fq_pack = cprof_get("formPQ/pack");
    s.fq_rowg = cprof_get("formPQ/rowg");
    s.fq_alloc = cprof_get("formPQ/alloc");
    s.fq_shells = cprof_get("formPQ/shells");
    s.fq_ctx = cprof_get("formPQ/ctx");
    s.fq_trim = cprof_get("formPQ/trim");
    for (int f = 0; f < 2; ++f) {
        const std::string pre = f == 0 ? "formPQ/" : "compSg/";
        s.col_gemm[f][0] = cprof_get((pre + "col-gemm").c_str());
        s.col_gemm[f][1] = cprof_get((pre + "col-gflop").c_str());
        s.col_gemm[f][2] = cprof_get((pre + "col-gmn").c_str());
        s.col_gemm[f][3] = cprof_get((pre + "col-calls").c_str());
    }
    for (int f = 0; f < 3; ++f) {
        const std::string pre = std::string("fill/") + "PQS"[f];
        s.fill[f][0] = cprof_get((pre + "/allowed").c_str());
        s.fill[f][1] = cprof_get((pre + "/nonzero").c_str());
        s.fill[f][2] = cprof_get((pre + "/pairs-nz").c_str());
        s.fill[f][3] = cprof_get((pre + "/pairs-src").c_str());
    }
    s.csg_f[0] = cprof_get("compSg/form/gather");
    s.csg_f[1] = cprof_get("compSg/form/gemm");
    s.csg_f[2] = cprof_get("compSg/form/scatter");
    s.csg_f[3] = cprof_get("compSg/form/weights");
    s.csg_f[4] = cprof_get("compSg/form/zero");
    s.csg_f[5] = cprof_get("compSg/form/residual");
    comps_form_counts(s.csg_c);
    comps_form_work(s.csw);
    s.b_asm = cprof_get("build/assembly");
    s.b_fpq = cprof_get("build/formPQ");
    s.b_fp1 = cprof_get("formPQ/pass1");
    s.fq_prep = cprof_get("formPQ/prep");
    s.fq_cmp = cprof_get("formPQ/complete");
    s.ab_load = cprof_get("ooc/ab-load");
    s.ab_up = cprof_get("ooc/ab-upload");
    s.ab_wait = cprof_get("ooc/ab-load-wait");
    s.mc_res = cprof_get("mvctor/resolve");
    s.mc_up = cprof_get("mvctor/upload");
    s.mc_rel = cprof_get("mvctor/release");
    s.mc_buf = cprof_get("mvctor/buffers");
    s.mc_sch = cprof_get("mvctor/schedule");
    s.mc_red = cprof_get("mvctor/red-descriptors");
    s.mc_ptr = cprof_get("mvctor/pointers");
    s.mc_til = cprof_get("mvctor/tiles");
    s.mc_tup = cprof_get("mvctor/tiles-upload");
    s.mc_tmax = cprof_get("mvctor/tiles-task-max");
    s.mc_tsum = cprof_get("mvctor/tiles-task-sum");
    s.mc_pfill = cprof_get("mvctor/pre-fill");
    s.mc_pgroup = cprof_get("mvctor/pre-group");
    s.mc_pup = cprof_get("mvctor/pre-upload");
    s.mp_prep = cprof_get("mvplan/prepare");
    s.mp_census = cprof_get("mvplan/census");
    s.mp_async = cprof_get("mvplan/async");
    s.mp_expand = cprof_get("mvplan/expand");
    s.mp_place = cprof_get("mvplan/place");
    s.mp_write = cprof_get("mvplan/write");
    s.mp_form = cprof_get("mvplan/forming");
    s.mv_est = cprof_get("mv/estimate");
    s.mp_ffirst = cprof_get("mvplan/forming/first");
    s.mp_ftable = cprof_get("mvplan/forming/table");
    s.mp_fwrite = cprof_get("mvplan/forming/write");
    s.mp_umax = cprof_get("mvplan/expand-unit-max");
    s.mp_usum = cprof_get("mvplan/expand-unit-sum");
    s.mv_rel = cprof_get("mv/release");
    s.b_sload = cprof_get("build/compS-split/loads");
    s.b_srows = cprof_get("build/compS-split/rows");
    s.g_unpark = cprof_get("grow/unpark");
    s.g_spill = cprof_get("grow/ab_spill");
    s.g_submit = cprof_get("grow/ab_submit");
    s.fq_wait = cprof_get("formPQ/ooc-wait");
    s.fq_desc = cprof_get("formPQ/wdesc");
    s.fq_zero = cprof_get("formPQ/slab-zero");
    s.fq_zalloc = cprof_get("formPQ/slab-zero/alloc");
    s.fq_form = cprof_get("formPQ/form");
    s.fq_fw = cprof_get("formPQ/form/weights");
    s.fq_groups = cprof_get("formPQ/groups");
    s.fq_fu = cprof_get("formPQ/form/upload");
    s.fq_fs = cprof_get("formPQ/form/stack");
    s.fq_fg = cprof_get("formPQ/form/gemm");
    s.fq_copy = cprof_get("formPQ/own-copy");
    s.fq_vote = cprof_get("formPQ/vote");
    gpu_res_kern_split(s.ks);
    {
        long c[4];
        gpu_mv_kern_split(s.mks, c);
        for (int i = 0; i < 4; ++i)
            s.mkc[i] = static_cast<double>(c[i]);
    }
    s.bc_bytes = gpu_bcast_bytes_total();
    s.bc_calls = static_cast<double>(gpu_bcast_call_count());
    s.cs_rec = cprof_get("compS/recipe");
    s.cs_red = cprof_get("compS/reduce");
    s.cq_rec = cprof_get("compPQ/recipe");
    s.cq_red = cprof_get("compPQ/reduce");
    s.g_proj = cprof_get("grow/gpu_proj");
    s.g_fq = cprof_get("grow/gpu_formQ");
    s.g_fp = cprof_get("grow/gpu_formP");
    s.g_con = cprof_get("grow/construct");
    s.g_sh = cprof_get("grow/mpi_reduceSH");
    s.g_plan1 = cprof_get("grow/fap_plan1");
    s.g_shred = cprof_get("grow/sh_reduce");
    s.g_shunp = cprof_get("grow/sh_unpack");
    s.g_abstr = cprof_get("grow/ab_stream");
    s.g_relmv = cprof_get("grow/release_mv");
    s.g_shset = cprof_get("grow/sh_setup");
    s.g_flat = cprof_get("grow/flatten");
    s.g_abal = cprof_get("grow/ab_alloc");
    s.g_fcast = cprof_get("grow/forecast");
    s.g_free = cprof_get("grow/free_src");
    s.g_take = cprof_get("grow/take");
    s.g_fin = cprof_get("grow/finish");
    s.g_loc = cprof_get("grow/localize");
    grow_family_flops(s.gff);
    s.mv_guess = cprof_get("mv/guess");
    s.mv_vec = cprof_get("mv/vectors");
    s.g_recipe = cprof_get("grow/recipe");
    s.g_fexec = cprof_get("grow/fap_exec");
    s.g_fmerge = cprof_get("grow/fap_merge");
    s.g_fm_ops = cprof_get("grow/fap_merge/ops");
    s.g_fm_alloc = cprof_get("grow/fap_merge/alloc");
    s.g_fm_fill = cprof_get("grow/fap_merge/fill");
    s.g_fams = cprof_get("grow/families");
    s.g_fctx = cprof_get("grow/fap_ctx");
    s.g_funpack = cprof_get("grow/fap_unpack");
    s.g_hyd = cprof_get("grow/hydrate_cd");
    s.g_reh = cprof_get("grow/cd-rehydrate");
    s.b_hyd = cprof_get("bond/hydrate_cd");
    s.cd_stream = cprof_get("cd/stream");
    s.cd_lay = cprof_get("cd/layout (host)");
    s.cd_alloc = cprof_get("cd/alloc (zero)");
    s.cd_fill = cprof_get("cd/fill (owner H2D)");
    s.cd_red = cprof_get("cd/reduce");
    s.cd_tr = cprof_get("cd/transpose");
    s.cd_wait = cprof_get("bond/hydrate_cd-wait");
    s.csg_skew = cprof_get("compSg/skew-issue");
    s.csg_fimb = cprof_get("compSg/form-imbalance");
    s.csg_floss = cprof_get("compSg/form-loss");
    s.formed_pk = static_cast<double>(gpu_bs_formed_peak_bytes());
    s.sh_pk = cprof_get("bsmerge/pack");
    s.sh_xf = cprof_get("bsmerge/xfer");
    s.sh_un = cprof_get("bsmerge/unpack");
    s.sh_sy = cprof_get("bsmerge/sync");
    s.sh_uni = cprof_get("bsmerge/union");
    s.sh_pad = cprof_get("bsmerge/pad");
    s.mv_sig = cprof_get("mv/sigma-reduce");
    s.mv_kb = cprof_get("mv/krylov-gather");
    s.mv_dg = cprof_get("mv/diag-reduce");
    s.mv_diag = cprof_get("mv/diagonal");
    s.d_rho = cprof_get("dec/rho");
    s.d_eig = cprof_get("dec/eigh");
    s.d_shr = cprof_get("dec/share");
    s.d_asm = cprof_get("dec/assemble");
    s.d_noi = cprof_get("dec/noise");
    s.p_plan = cprof_get("pred/plan");
    s.p_form = cprof_get("pred/form");
    s.p_run = cprof_get("pred/run");
    s.p_shr = cprof_get("pred/share");
    s.p_part = cprof_get("pred/part");
    s.p_iso = cprof_get("pred/iso");
}

namespace {

// The counters the solve probe differences per bond: the applies' wall, GEMM, kernel and graph
// seconds, the σ reduce seconds and the applies.
void solve_counters(double c[6]) {
    double bs[kBsPhases];
    bsprof_snapshot(bs);
    double mk[2];
    long cnt[4];
    gpu_mv_kern_split(mk, cnt);
    c[0] = bs[static_cast<int>(BsPhase::Apply)];
    c[1] = bs[static_cast<int>(BsPhase::Gemm)];
    c[2] = bs[static_cast<int>(BsPhase::Kern)];
    c[3] = bs[static_cast<int>(BsPhase::Graph)];
    c[4] = cprof_get("mv/sigma-reduce");
    c[5] = static_cast<double>(cnt[0]);
}

// The solve probe's figures over a sweep, for the [solve] lines.
struct SolveFigs {
    int bonds = 0;
    // Σ over the bonds of (max − mean) per step.
    double excess[kSolSteps] = {};
    // The same for the applies' host share (apply − GEMM − kernels − graphs).
    double host_excess = 0.0;
    double wait_min = 0.0, wait_mean = 0.0, wait_max = 0.0;
    // The rank with the least σ reduce time: the latest to arrive.
    int least = -1;
    // Mean over the ranks of Σ_b (longest apply − own apply).
    double explained = 0.0;
    // The applies of the sweep (rank 0).
    double applies = 0.0;
    // (bonds, rank): the ranks with the longest applies most often.
    std::vector<std::pair<int, int>> slowest;
    // The spread of the ranks' wall clocks right after a barrier.
    double clock_ms = -1.0;
};

// Collective: every rank's per-bond solve steps of the sweep, gathered to rank 0, which computes
// the figures; then the probe starts over. Also the spread of the wall clocks after a barrier, the
// resolution of every wall-clock comparison between hosts (the comp-S issue skew).
SolveFigs solve_collect(const RunContext &ctx) {
    SolveFigs f;
    SolveProbe &sp = ctx.prof.solve;
    const int np = ctx.comm.size;
    int nb = static_cast<int>(sp.bonds.size() / kSolSteps);
    compop_allreduce_max(nb);
    std::vector<double> mine(static_cast<std::size_t>(nb) * kSolSteps, 0.0);
    std::copy(sp.bonds.begin(), sp.bonds.begin() + std::min(sp.bonds.size(), mine.size()), mine.begin());
    sp.bonds.clear();
    compop_barrier();
    const double wall = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    double wc[2] = {wall, -wall};
    compop_allreduce_max_doubles(wc, 2);
    f.clock_ms = (wc[0] + wc[1]) * 1e3;
    if (nb == 0)
        return f;
    std::vector<double> all(mine.size() * static_cast<std::size_t>(np));
    compop_allgather_doubles(mine.data(), all.data(), mine.size());
    if (ctx.comm.rank != 0)
        return f;
    f.bonds = nb;
    auto at = [&](int r, int b, int i) {
        return all[(static_cast<std::size_t>(r) * static_cast<std::size_t>(nb) + static_cast<std::size_t>(b))
                       * kSolSteps
                   + static_cast<std::size_t>(i)];
    };
    auto host = [&](int r, int b) {
        return at(r, b, kSolApply) - at(r, b, kSolGemm) - at(r, b, kSolKern) - at(r, b, kSolGraph);
    };
    std::vector<double> wait(static_cast<std::size_t>(np), 0.0), expl(static_cast<std::size_t>(np), 0.0);
    std::vector<int> slow(static_cast<std::size_t>(np), 0);
    for (int b = 0; b < nb; ++b) {
        for (int i = 0; i < kSolSteps; ++i) {
            double mx = at(0, b, i), sm = 0.0;
            for (int r = 0; r < np; ++r) {
                mx = std::max(mx, at(r, b, i));
                sm += at(r, b, i);
            }
            f.excess[i] += mx - sm / np;
        }
        double hmx = host(0, b), hsm = 0.0, amx = at(0, b, kSolApply);
        int arg = 0;
        for (int r = 0; r < np; ++r) {
            hmx = std::max(hmx, host(r, b));
            hsm += host(r, b);
            if (at(r, b, kSolApply) > amx) {
                amx = at(r, b, kSolApply);
                arg = r;
            }
        }
        f.host_excess += hmx - hsm / np;
        if (amx > 0.0)
            ++slow[static_cast<std::size_t>(arg)];
        for (int r = 0; r < np; ++r) {
            expl[static_cast<std::size_t>(r)] += amx - at(r, b, kSolApply);
            wait[static_cast<std::size_t>(r)] += at(r, b, kSolSigma);
        }
        f.applies += at(0, b, kSolApplies);
    }
    f.wait_min = f.wait_max = wait[0];
    f.least = 0;
    for (int r = 0; r < np; ++r) {
        const double w = wait[static_cast<std::size_t>(r)];
        f.wait_mean += w / np;
        f.explained += expl[static_cast<std::size_t>(r)] / np;
        f.wait_max = std::max(f.wait_max, w);
        if (w < f.wait_min) {
            f.wait_min = w;
            f.least = r;
        }
        if (slow[static_cast<std::size_t>(r)] > 0)
            f.slowest.push_back({slow[static_cast<std::size_t>(r)], r});
    }
    std::sort(f.slowest.begin(), f.slowest.end(), [](const auto &x, const auto &y) {
        return x.first > y.first || (x.first == y.first && x.second < y.second);
    });
    if (f.slowest.size() > 3)
        f.slowest.resize(3);
    return f;
}

void solve_report(const SolveFigs &f) {
    if (f.bonds == 0)
        return;
    std::fprintf(stderr,
                 "    [solve] latest rank's excess over the mean, sum over %d bonds (s): to agreement %.1f · executor "
                 "%.1f · applies %.1f (gemm %.1f · kern %.1f · graph %.1f · host %.1f) · σ reduce %.1f · rest %.1f · "
                 "%.0f applies\n",
                 f.bonds,
                 f.excess[kSolPre],
                 f.excess[kSolCtor],
                 f.excess[kSolApply],
                 f.excess[kSolGemm],
                 f.excess[kSolKern],
                 f.excess[kSolGraph],
                 f.host_excess,
                 f.excess[kSolSigma],
                 f.excess[kSolRest],
                 f.applies);
    std::fprintf(stderr,
                 "    [solve] σ reduce per rank min/mean/max %.1f/%.1f/%.1f s (least r%d) · the apply spread "
                 "explains %.1f s of the mean · longest applies most often:",
                 f.wait_min,
                 f.wait_mean,
                 f.wait_max,
                 f.least,
                 f.explained);
    for (const auto &x : f.slowest)
        std::fprintf(stderr, " r%d (%d bonds)", x.second, x.first);
    std::fprintf(stderr, " · wall clocks after a barrier within %.1f ms\n", f.clock_ms);
}

} // namespace

void solve_probe_begin(const RunContext &ctx) {
    if (!ctx.prof.on() || ctx.comm.size <= 1)
        return;
    SolveProbe &s = ctx.prof.solve;
    s.t_agree = s.t_agreed = s.t_vote = -1.0;
    solve_counters(s.c0);
    s.t0 = cprof_now();
}

void solve_probe_end(const RunContext &ctx) {
    SolveProbe &s = ctx.prof.solve;
    if (s.t0 < 0.0)
        return;
    const double t = cprof_now();
    double c[6];
    solve_counters(c);
    double v[kSolSteps] = {};
    v[kSolPre] = s.t_agree >= 0.0 ? s.t_agree - s.t0 : 0.0;
    const double from = s.t_agreed >= 0.0 ? s.t_agreed : s.t0;
    v[kSolCtor] = s.t_vote >= 0.0 ? s.t_vote - from : 0.0;
    v[kSolApply] = c[0] - s.c0[0];
    v[kSolGemm] = c[1] - s.c0[1];
    v[kSolKern] = c[2] - s.c0[2];
    v[kSolGraph] = c[3] - s.c0[3];
    v[kSolSigma] = c[4] - s.c0[4];
    v[kSolApplies] = c[5] - s.c0[5];
    v[kSolRest] = t - (s.t_vote >= 0.0 ? s.t_vote : from) - v[kSolApply] - v[kSolSigma];
    s.bonds.insert(s.bonds.end(), v, v + kSolSteps);
    s.t0 = -1.0;
}

void prof_emit_summary(const RunContext &ctx,
                       const char *label,
                       double energy,
                       const ProfSnap &a,
                       const ProfSnap &b,
                       double ooc_scratch_mb,
                       bool use_ooc,
                       double dw,
                       double de,
                       const char *note) {
    auto dl = [](double x, double y) { return y - x > 0.0 ? y - x : 0.0; }; // clamped delta
    auto nz = [](double x) { return x > 0.0 ? x : 0.0; };
    const int rank = ctx.comm.rank, np = ctx.comm.size;
    const bool deep = ctx.prof.deep();
    const StorePeaks &st = ctx.prof.store;

    // --- Collectives (every rank must reach these — the print below is rank-0
    // only) ----------- Per-rank memory footprints gathered to rank 0 → one
    // combined Host-RAM/VRAM line per rank, plus this rank's per-sweep
    // block-store peaks (distributed share / replicated floor).
    const double d2mb = 8.0 / 1048576.0; // doubles → MB
    double memloc[10] = {rss_peak_mb(),
                         rss_vmhwm_mb(),
                         gpu_bs_op_peak_bytes() / 1048576.0,
                         gpu_bs_vram_peak_bytes() / 1048576.0,
                         st.dist * d2mb,
                         st.repl * d2mb,
                         st.repl_cd * d2mb,
                         st.repl_s * d2mb,
                         st.stub_cd * d2mb,
                         st.stub_s * d2mb};
    std::vector<double> memall(static_cast<std::size_t>(10) * np);
    compop_gather_double(memloc, 10, memall.data());
    // Host-RAM peak by phase (the rssmark sampler): rank 0's phase paths are the
    // reference list; every rank reports its own peak under each (0 where it
    // never entered that phase) → max over ranks and the rank holding it. This is
    // what localizes a host-memory peak that lives inside a phase on a many-rank
    // run — the per-rank lines above only say how high, not where.
    constexpr int kPh = 24, kPhLen = 64;
    const RssPeaks phmine = rss_phase_peaks_sweep();
    // print level 3: rank 0's busy cores per phase path (process CPU over wall, from the sampler's intervals)
    if (rank == 0 && prof_level() >= 3) {
        std::fprintf(stderr, "  [cpu] busy cores per phase (rank 0; wall s · CPU s · cores):\n");
        for (const auto &[path, wall, cpu] : rss_phase_cpu_sweep())
            if (wall >= 0.3)
                std::fprintf(stderr, "    %-70s %7.1f %8.1f %6.1f\n", path.c_str(), wall, cpu, cpu / wall);
    }
    char phnames[kPh * kPhLen] = {};
    int nph = 0;
    if (rank == 0)
        for (const auto &kv : phmine) {
            if (nph == kPh)
                break;
            std::strncpy(phnames + nph * kPhLen, kv.first.c_str(), kPhLen - 1);
            ++nph;
        }
    compop_bcast_bytes(&nph, sizeof nph);
    compop_bcast_bytes(phnames, sizeof phnames);
    double phloc[kPh] = {};
    for (int i = 0; i < nph; ++i)
        for (const auto &kv : phmine)
            if (kv.first == phnames + i * kPhLen) {
                phloc[i] = kv.second;
                break;
            }
    std::vector<double> phall(static_cast<std::size_t>(kPh) * np);
    compop_gather_double(phloc, kPh, phall.data());
    // Per-rank phase imbalance: the spread of each phase's wall time across ranks. The phase whose
    // spread is largest is the one that makes the ranks arrive at the next bond apart — the skew
    // the bond's first blocking collective then absorbs. A collective: every rank reaches it.
    // The matvec's GEMM time (device, no waiting in it) shows how evenly the terms are spread; the
    // phase walls above it end in collectives and come out level.
    constexpr int kImb = 10;
    double imb_v[kImb] = {dl(a.build, b.build),
                          dl(a.b_fpq, b.b_fpq),
                          dl(a.b_csfg, b.b_csfg),
                          dl(a.mv, b.mv),
                          dl(a.bs[2], b.bs[2]),
                          dl(a.dec, b.dec),
                          dl(a.grow, b.grow),
                          dl(a.pred, b.pred),
                          dl(a.os, b.os),
                          dl(a.ol, b.ol)};
    double imb_max[kImb], imb_min[kImb];
    for (int i = 0; i < kImb; ++i) {
        imb_max[i] = imb_v[i];
        imb_min[i] = imb_v[i];
    }
    if (np > 1) {
        compop_allreduce_max_doubles(imb_max, kImb);
        compop_allreduce_min_doubles(imb_min, kImb);
    }
    if (rank == 0 && np > 1) {
        const char *nm[kImb] = {"build",
                                "formPQ",
                                "compS",
                                "matvec",
                                "matvec-gemm",
                                "decimate",
                                "grow",
                                "predict",
                                "ooc-save-wait",
                                "ooc-load"};
        std::fprintf(stderr, "  [imbalance] per-rank phase wall min/here/max (s):");
        for (int i = 0; i < kImb; ++i)
            std::fprintf(stderr, " %s %.0f/%.0f/%.0f ·", nm[i], imb_min[i], imb_v[i], imb_max[i]);
        std::fprintf(stderr, "\n");
    }
    // Matvec work per rank: the GEMM flops this rank's term share executed, min/mean/max over the
    // ranks — the work behind the arrival skew the σ reduce waits for. Split by the operand family
    // of each GEMM when the plan carries tags (profiling >= 3), and the operand bytes this rank
    // uploaded. Collective: every rank reaches it.
    if (np > 1) {
        double w[10], wmin[10], wmax[10], wsum[10];
        w[0] = dl(a.mvf, b.mvf);
        for (int i = 0; i < 8; ++i)
            w[i + 1] = dl(a.mvff[i], b.mvff[i]);
        w[9] = dl(a.mvup, b.mvup);
        for (int i = 0; i < 10; ++i)
            wmin[i] = wmax[i] = wsum[i] = w[i];
        compop_allreduce_min_doubles(wmin, 10);
        compop_allreduce_max_doubles(wmax, 10);
        compop_allreduce_sum(wsum, 10);
        // every rank's GEMM flops, GEMM seconds, kernel seconds, GEMM entries, batched calls and
        // reduction work chunks
        constexpr int kPer = 7;
        const double mine[kPer] = {w[0],
                                   dl(a.bs[2], b.bs[2]),
                                   dl(a.bs[3], b.bs[3]),
                                   dl(a.mvc[0], b.mvc[0]),
                                   dl(a.mvc[1], b.mvc[1]),
                                   dl(a.mvc[2], b.mvc[2]),
                                   dl(a.mvc[3], b.mvc[3])};
        std::vector<double> per(static_cast<std::size_t>(np) * kPer, 0.0);
        compop_allgather_doubles(mine, per.data(), kPer);
        if (rank == 0) {
            std::fprintf(stderr,
                         "  [mvload] matvec GEMM work per rank min/mean/max (Tflop): %.0f/%.0f/%.0f",
                         wmin[0] / 1e12,
                         wsum[0] / np / 1e12,
                         wmax[0] / 1e12);
            const char *fname[8] = {"a", "A", "B", "S", "P", "Q", "H", "?"};
            for (int i = 0; i < 8; ++i)
                if (wsum[i + 1] > 0.0)
                    std::fprintf(stderr,
                                 " · %s %.0f/%.0f/%.0f",
                                 fname[i],
                                 wmin[i + 1] / 1e12,
                                 wsum[i + 1] / np / 1e12,
                                 wmax[i + 1] / 1e12);
            std::fprintf(stderr,
                         " · operand upload (GB) %.1f/%.1f/%.1f",
                         wmin[9] / 1e9,
                         wsum[9] / np / 1e9,
                         wmax[9] / 1e9);
            const double bmean = dl(a.mvb_mean, b.mvb_mean);
            if (bmean > 0.0)
                std::fprintf(stderr, " · per bond max/mean %.2f", dl(a.mvb_max, b.mvb_max) / bmean);
            const double cmean = dl(a.ccut_mean, b.ccut_mean);
            if (cmean > 0.0)
                std::fprintf(stderr,
                             " · cells columns max/mean %.2f (counted in %.1f s)",
                             dl(a.ccut_max, b.ccut_max) / cmean,
                             dl(a.cwalk, b.cwalk));
            std::fprintf(stderr, "\n");
            if (np <= 128) { // the work of every rank, in rank order, and its GEMM and kernel seconds
                auto at = [&](int r, int i) { return per[static_cast<std::size_t>(r) * kPer + i]; };
                std::fprintf(stderr, "  [mvload] per rank (Tflop):");
                for (int r = 0; r < np; ++r)
                    std::fprintf(stderr, " %.0f", at(r, 0) / 1e12);
                std::fprintf(stderr, "\n  [mvload] per rank GEMM/kernel (s):");
                for (int r = 0; r < np; ++r)
                    std::fprintf(stderr, " %.0f/%.0f", at(r, 1), at(r, 2));
                std::fprintf(stderr,
                             "\n  [mvload] per rank GEMMs/batched calls/reduction chunks (M)/reduction pairs (G):");
                for (int r = 0; r < np; ++r)
                    std::fprintf(stderr,
                                 " %.1f/%.2f/%.1f/%.0f",
                                 at(r, 3) / 1e6,
                                 at(r, 4) / 1e6,
                                 at(r, 5) / 1e6,
                                 at(r, 6) / 1e9);
                std::fprintf(stderr, "\n");
            }
        }
    }
    // comp-S forming work per rank by source class (A/B, cre/des, S, replicated), min/mean/max over
    // the ranks — what the slab collectives' forming spread comes from. Collective.
    if (np > 1) {
        double w[5], wmin[5], wmax[5], wsum[5];
        w[0] = 0.0;
        for (int i = 0; i < 4; ++i) {
            w[i + 1] = dl(a.csw[i], b.csw[i]);
            w[0] += w[i + 1];
        }
        for (int i = 0; i < 5; ++i)
            wmin[i] = wmax[i] = wsum[i] = w[i];
        compop_allreduce_min_doubles(wmin, 5);
        compop_allreduce_max_doubles(wmax, 5);
        compop_allreduce_sum(wsum, 5);
        if (rank == 0) {
            const char *cname[5] = {"total", "A/B", "cre/des", "S", "replicated"};
            std::fprintf(stderr, "  [csload] comp-S forming work per rank min/mean/max (G elem)");
            for (int i = 0; i < 5; ++i)
                std::fprintf(stderr,
                             "%s %s %.3g/%.3g/%.3g",
                             i ? " ·" : ":",
                             cname[i],
                             wmin[i] / 1e9,
                             wsum[i] / np / 1e9,
                             wmax[i] / 1e9);
            std::fprintf(stderr, "\n");
        }
    }
    // The grow's projection GEMM work per rank by output family, min/mean/max over the ranks: the
    // families whose work does not shrink with the rank count. Collective.
    {
        double g[7], gmin[7], gmax[7], gsum[7];
        for (int i = 0; i < 7; ++i)
            g[i] = gmin[i] = gmax[i] = gsum[i] = dl(a.gff[i], b.gff[i]);
        if (np > 1) {
            compop_allreduce_min_doubles(gmin, 7);
            compop_allreduce_max_doubles(gmax, 7);
            compop_allreduce_sum(gsum, 7);
        }
        double tot = 0.0;
        for (int i = 0; i < 7; ++i)
            tot += gsum[i];
        if (rank == 0 && tot > 0.0) {
            const char *gname[7] = {"cre", "A", "B", "S", "H", "P", "Q"};
            std::fprintf(stderr, "  [growload] grow projection GEMM work per rank min/mean/max (Tflop):");
            bool first = true;
            for (int i = 0; i < 7; ++i)
                if (gsum[i] > 0.0) {
                    std::fprintf(stderr,
                                 "%s %s %.1f/%.1f/%.1f",
                                 first ? "" : " ·",
                                 gname[i],
                                 gmin[i] / 1e12,
                                 gsum[i] / np / 1e12,
                                 gmax[i] / 1e12);
                    first = false;
                }
            std::fprintf(stderr, "\n");
        }
    }
    // The solve probe's figures (collective), printed with the timing tree.
    SolveFigs sfig;
    if (np > 1 && ctx.prof.on())
        sfig = solve_collect(ctx);
    // Aggregate device-GEMM throughput: sum each rank's flop-rate → total across all GPUs; /np →
    // per-GPU average (read efficiency vs the device's FP64 peak directly). Three figures:
    // matvec / formPQ forming / grow. The grow rate de-pollutes the shared executor counters by
    // subtracting formPQ's + comp-S's captured shares (as the grow row does below).
    const double f_gs = dl(a.fpq[1], b.fpq[1]), cs_gs = dl(a.csf[1], b.csf[1]);
    const double f_flops = dl(a.fpqf, b.fpqf), cs_flops = dl(a.csff, b.csff);
    auto rate = [](double fl, double s) { return (s > 0.05 && fl > 0) ? fl / 1e12 / s : 0.0; };
    double tfr[3] = {rate(dl(a.mvf, b.mvf), dl(a.bs[2], b.bs[2])),
                     rate(f_flops, f_gs),
                     rate(nz(dl(a.gwf, b.gwf) - f_flops - cs_flops), nz(dl(a.rg[1], b.rg[1]) - f_gs - cs_gs))};
    compop_allreduce_sum(tfr, 3); // → per-figure totals across all GPUs
    // Mode-B [pqform] accounting: sum the would-be-stored P/Q doubles across
    // ranks (owned-share stores at np>1 — the total is what a stored-P/Q run
    // would carry through the block stores).
    double pq_sd = dl(a.fpq_sd, b.fpq_sd);
    compop_allreduce_sum(&pq_sd, 1);
    // OOC scratch: each rank pages its own share to its own scratch directory —
    // sum the per-rank sizes so the printed figure is the run's total on-disk
    // footprint.
    compop_allreduce_sum(&ooc_scratch_mb, 1);
    // TFLOPS suffix: "(X.XX TFLOPS total · Y.YY/GPU)" (empty when no gemm ran).
    // At 1 rank total == /GPU.
    auto tflops = [&](char *buf, std::size_t n, double total) {
        if (total > 0)
            std::snprintf(buf, n, "(%.2f TFLOPS total · %.2f/GPU)", total, total / np);
        else if (n)
            buf[0] = '\0';
    };

    if (rank != 0)
        return; // the timing tree is rank 0's local breakdown — print there only

    std::fprintf(stderr, "\n################## %s summary ##################\n", label);
    if (!std::isnan(energy))
        std::fprintf(stderr,
                     "  Energy       %.10f Ha%s%s%s\n",
                     energy,
                     note ? "  (" : "",
                     note ? note : "",
                     note ? ")" : "");
    if (!std::isnan(de))
        std::fprintf(stderr, "  dE vs same-direction sweep  %+.3e Ha\n", de);
    if (!std::isnan(dw))
        std::fprintf(stderr, "  Discarded weight  %.3e  (max over this sweep's decimations)\n", dw);
    // One combined Host-RAM/VRAM line per rank (peaks; op-pool = operator VRAM,
    // total = incl. U/V).
    for (int r = 0; r < np; ++r)
        std::fprintf(stderr,
                     "  Rank %d: Host RAM sweep-peak %.0f MB · VmHWM %.0f MB   "
                     "VRAM op-pool peak %.0f MB · total peak %.0f MB\n",
                     r,
                     memall[10 * r + 0],
                     memall[10 * r + 1],
                     memall[10 * r + 2],
                     memall[10 * r + 3]);
    if (nph > 0) { // phase peaks, descending, down to 10% of the top; "(rN)" =
                   // the rank holding the max
        std::vector<std::pair<double, int>> mx(nph, {0.0, 0});
        std::vector<int> order(nph);
        for (int i = 0; i < nph; ++i) {
            order[i] = i;
            for (int r = 0; r < np; ++r)
                if (phall[static_cast<std::size_t>(kPh) * r + i] > mx[i].first)
                    mx[i] = {phall[static_cast<std::size_t>(kPh) * r + i], r};
        }
        std::sort(order.begin(), order.end(), [&](int x, int y) { return mx[x].first > mx[y].first; });
        std::string line = "  Host RAM peak by phase (max over ranks):";
        for (int k = 0; k < nph; ++k) {
            const int i = order[k];
            if (mx[i].first < 0.1 * mx[order[0]].first)
                break;
            char e[160];
            std::snprintf(e,
                          sizeof e,
                          "%s %s %.0f MB (r%d)",
                          k ? " ·" : "",
                          phnames + i * kPhLen,
                          mx[i].first,
                          mx[i].second);
            if (line.size() + std::strlen(e) > 118) {
                std::fprintf(stderr, "%s\n", line.c_str());
                line = "     ";
            }
            line += e;
        }
        std::fprintf(stderr, "%s\n", line.c_str());
    }
    { // Block-store capacity line: the peak resident (Lb+Rb) store split of this
        // sweep. The
        // distributed A/B share shrinks with ranks (∝ K²M²/np — max over ranks
        // printed). Under store distribution the full cre/des+S values are the
        // owner's share (∝ KM²/np too); only their structural stubs (∝ KM) and H (∝
        // M²) sit on every rank — the true per-rank floor that adding ranks cannot
        // reduce. Without distribution (stubs absent: np=1, kill switch, CPU) the
        // whole cre/des+S+H bucket is replicated (∝ KM²) and the line says so.
        double dmax = 0, rmax = 0, cd = 0, sv = 0, cds = 0, svs = 0;
        for (int r = 0; r < np; ++r) {
            dmax = std::max(dmax, memall[10 * r + 4]);
            if (memall[10 * r + 5] > rmax) {
                rmax = memall[10 * r + 5];
                cd = memall[10 * r + 6];
                sv = memall[10 * r + 7];
                cds = memall[10 * r + 8];
                svs = memall[10 * r + 9];
            }
        }
        if (cds + svs > 0)
            std::fprintf(stderr,
                         "  Block stores (peak bond, per rank): distributed A/B share %.0f MB "
                         "(~K²M²/np) · owner cre/des %.0f · S %.0f MB "
                         "(~KM²/np) · replicated floor %.0f MB [stubs %.0f (~KM) · "
                         "H %.0f (~M²)]\n",
                         dmax,
                         cd - cds,
                         sv - svs,
                         cds + svs + (rmax - cd - sv),
                         cds + svs,
                         rmax - cd - sv);
        else if (dmax + rmax > 0)
            std::fprintf(stderr,
                         "  Block stores (peak bond, per rank): distributed A/B%s %.0f MB "
                         "(~K\u00b2M\u00b2/np) \u00b7 replicated %.0f MB [cre/des %.0f \u00b7 "
                         "S %.0f "
                         "\u00b7 H %.0f] (~KM\u00b2, per-rank floor)\n",
                         np > 1 ? " share" : "",
                         dmax,
                         rmax,
                         cd,
                         sv,
                         rmax - cd - sv);
    }
    if (use_ooc)
        std::fprintf(stderr,
                     "  OOC scratch  %.0f MB on disk%s\n",
                     ooc_scratch_mb,
                     np > 1 ? "  (sum over all ranks)" : "");
    std::fprintf(stderr, "  Timings (wall %.1f s)\n", dl(a.wall, b.wall));
    // Aligned rows: indent+name in a fixed field so the [tag] and time columns
    // line up at every depth.
    auto row = [](int indent, const char *name, const char *tag, double s, const char *extra) {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "%*s%s", indent, "", name);
        std::fprintf(stderr,
                     "    %-24s %-13s %7.1f s%s%s\n",
                     lbl,
                     tag,
                     s,
                     (extra && extra[0]) ? "   " : "",
                     extra ? extra : "");
    };
    auto kid = [&](int indent, const char *name, const char *tag, double s) {
        if (s > 0.05)
            row(indent, name, tag, s, "");
    };
    // The GEMMs of a column path: device time, rate per GPU, flop-weighted mean depth, calls.
    auto col_gemm_row = [&](int f) {
        const double t = dl(a.col_gemm[f][0], b.col_gemm[f][0]), gf = dl(a.col_gemm[f][1], b.col_gemm[f][1]),
                     gmn = dl(a.col_gemm[f][2], b.col_gemm[f][2]), calls = dl(a.col_gemm[f][3], b.col_gemm[f][3]);
        if (t <= 0.05)
            return;
        char x[96];
        std::snprintf(x,
                      sizeof x,
                      "%.1f TF/GPU · depth %.0f · %.0f GEMMs",
                      gf / t * 1e-3,
                      gmn > 0 ? gf / (2.0 * gmn) : 0.0,
                      calls);
        row(6, "gemm (columns)", "[GPU]", t, x);
    };
    // GPU·IO·CPU resource-split suffix for a mixed phase (device gemm+kern /
    // transfer / the rest).
    auto split = [](char *buf, std::size_t n, double gpu, double io, double total) {
        std::snprintf(buf,
                      n,
                      "(GPU %.1f · IO %.1f · CPU %.1f)",
                      gpu,
                      io,
                      total - gpu - io > 0 ? total - gpu - io : 0.0);
    };
    char sbuf[96]; // resource split + (for grow) the appended TFLOPS-total/·GPU
                   // suffix
    // build [CPU] — operator construction (build_comp / warm-up dot-blocks)
    const double d_build = dl(a.build, b.build);
    const double b_sys = dl(a.b_sys, b.b_sys), b_env = dl(a.b_env, b.b_env), b_cS = dl(a.b_cS, b.b_cS),
                 b_cPQ = dl(a.b_cPQ, b.b_cPQ), b_asm = dl(a.b_asm, b.b_asm), b_fpq = dl(a.b_fpq, b.b_fpq);
    { // the bond's solve window: the cre/des region is hydrated disk->device before the plan
        const double bh = dl(a.b_hyd, b.b_hyd);
        if (bh > 0.05) {
            row(0, "hydrate_cd (solve)", "[IO]", bh, "");
            kid(2, "layout (host)", "[CPU]", dl(a.cd_lay, b.cd_lay));
            kid(2, "alloc (zero)", "[GPU]", dl(a.cd_alloc, b.cd_alloc));
            kid(2, "fill (owner H2D)", "[IO]", dl(a.cd_fill, b.cd_fill));
            kid(2, "reduce (wire)", "[IO]", dl(a.cd_red, b.cd_red));
            kid(2, "transpose", "[GPU]", dl(a.cd_tr, b.cd_tr));
        }
        const double bw = dl(a.cd_wait, b.cd_wait);
        if (bw > 0.05)
            row(0, "hydrate_cd wait (pre-build)", "[IO]", bw, "");
        // A streamed region is filled slice by slice while the matvec setup reads it (part of the
        // matvec row below).
        const double bs = dl(a.cd_stream, b.cd_stream);
        if (bs > 0.05)
            row(0, "cre/des stream (in matvec)", "[IO]", bs, "");
    }
    row(0, "build", "[CPU]", d_build, "");
    // formPQ (on-demand block-P/Q forming): the wastack executor's device
    // brackets are captured per-scope (SweepTimers::fpq_rg) so this row gets a
    // real GPU/IO/CPU split — and the grow row below subtracts the same share
    // (the executor counters are global).
    const double f_h2d = dl(a.fpq[0], b.fpq[0]), f_gemm = dl(a.fpq[1], b.fpq[1]), f_kern = dl(a.fpq[2], b.fpq[2]),
                 f_d2h = dl(a.fpq[3], b.fpq[3]),
                 f_hp = dl(a.fpq[4],
                           b.fpq[4]); // f_fl (formPQ flops) → tfr[1] in the head
    if (b_fpq > 0.05) {
        split(sbuf, sizeof(sbuf), f_gemm + f_kern, f_h2d + f_d2h, b_fpq);
        row(2, "formPQ", "[GPU·CPU·IO]", b_fpq, sbuf);
    }
    kid(4, "pass1(host scan)", "[CPU]", dl(a.b_fp1, b.b_fp1));
    {
        char tf[48] = "";
        tflops(tf, sizeof(tf), tfr[1]);
        if (f_gemm > 0.05)
            row(4, "exec-gemm", "[GPU]", f_gemm, tf);
    }
    kid(4, "exec-kern", "[GPU]", f_kern);
    kid(4, "transfer", "[IO]", f_h2d + f_d2h);
    kid(4, "exec-hostprep", "[CPU]", f_hp);
    // Host internals outside the executor: prep = sources+outs+W(integral
    // loops)+region layout, complete = the MPI partial-sum completion
    // (device-region allreduce or padded flat merge).
    kid(4, "groups (integral weights)", "[CPU]", dl(a.fq_groups, b.fq_groups));
    kid(4, "prep (W+layout)", "[CPU]", dl(a.fq_prep, b.fq_prep));
    kid(4, "complete (MPI)", "[IO]", dl(a.fq_cmp, b.fq_cmp));
    kid(4, "ooc-wait (save)", "[IO]", dl(a.fq_wait, b.fq_wait));
    kid(4, "wdesc (Wsub+reds)", "[CPU]", dl(a.fq_desc, b.fq_desc));
    // The per-slab forming call as a whole (its executor share is already in the rows above), the
    // slab zeroing and the owned-segment copy: synchronous stream-0 work beside the in-flight
    // completion. Informational — not subtracted from (other), the executor rows overlap "form".
    // The resident-decision vote is the bond's first blocking rendezvous: what it waits for is the
    // ranks' arrival skew from the previous bond's tail, not P/Q work.
    kid(4, "vote (arrival rendezvous)", "[skew]", dl(a.fq_vote, b.fq_vote));
    kid(4, "form (per-slab call)", "[GPU·CPU]", dl(a.fq_form, b.fq_form));
    kid(6, "weights (host)", "[CPU]", dl(a.fq_fw, b.fq_fw));
    kid(6, "weights (upload)", "[IO]", dl(a.fq_fu, b.fq_fu));
    kid(6, "stack (D2D)", "[GPU]", dl(a.fq_fs, b.fq_fs));
    kid(6, "gemm launches", "[GPU·CPU]", dl(a.fq_fg, b.fq_fg));
    kid(4, "slab-zero (memset)", "[GPU]", dl(a.fq_zero, b.fq_zero));
    kid(6, "scratch re-alloc (device sync)", "[GPU]", dl(a.fq_zalloc, b.fq_zalloc));
    kid(4, "own-copy (D2D)", "[GPU]", dl(a.fq_copy, b.fq_copy));
    // the column path: the row collectives with their host and device work (the packing inside the
    // source exchange), the buffers
    kid(4, "rows (weights gather)", "[CPU·IO]", dl(a.fq_rows, b.fq_rows));
    kid(4, "row exchange (sources)", "[GPU·IO]", dl(a.fq_rowx, b.fq_rowx));
    kid(6, "pack", "[GPU·CPU]", dl(a.fq_pack, b.fq_pack));
    col_gemm_row(0);
    kid(4, "row gather", "[GPU·IO]", dl(a.fq_rowg, b.fq_rowg));
    kid(4, "alloc", "[GPU]", dl(a.fq_alloc, b.fq_alloc));
    kid(4, "shells (+ Q diagonals)", "[CPU·IO]", dl(a.fq_shells, b.fq_shells));
    kid(4, "sources (upload)", "[CPU·IO]", dl(a.fq_ctx, b.fq_ctx));
    kid(4, "release", "[GPU]", dl(a.fq_trim, b.fq_trim));
    kid(4,
        "(other)",
        "[CPU]",
        b_fpq - f_gemm - f_kern - f_h2d - f_d2h - f_hp - dl(a.b_fp1, b.b_fp1) - dl(a.fq_prep, b.fq_prep)
            - dl(a.fq_cmp, b.fq_cmp) - dl(a.fq_wait, b.fq_wait) - dl(a.fq_desc, b.fq_desc) - dl(a.fq_vote, b.fq_vote)
            - dl(a.fq_rows, b.fq_rows) - dl(a.fq_rowx, b.fq_rowx) - dl(a.fq_rowg, b.fq_rowg)
            - dl(a.fq_alloc, b.fq_alloc) - dl(a.fq_shells, b.fq_shells) - dl(a.fq_ctx, b.fq_ctx)
            - dl(a.fq_trim, b.fq_trim) - dl(a.fq_groups, b.fq_groups));
    { // Executor reduction kernels, summed over all its users (formPQ + grow + comp-S): the four
        // parts have different fixes, and this is a process-global counter — not a sub-split of the
        // formPQ row above.
        const double z = dl(a.ks[0], b.ks[0]), g = dl(a.ks[1], b.ks[1]), r = dl(a.ks[2], b.ks[2]),
                     ac = dl(a.ks[3], b.ks[3]);
        if (z + g + r + ac > 0.05)
            std::fprintf(stderr,
                         "      [kern] executor reductions (all phases): res-zero "
                         "%.1f · gather "
                         "%.1f · reduce %.1f · accumulate %.1f s\n",
                         z,
                         g,
                         r,
                         ac);
    }
    { // The fill of the completed forming regions: the layouts' volume, the nonzero blocks in it and
        // what a layout of the sector pairs (slot classes) with a nonzero or a source block would carry.
        for (int f = 0; f < 3; ++f) {
            const double all = dl(a.fill[f][0], b.fill[f][0]);
            if (all <= 0.0)
                continue;
            const double nz = dl(a.fill[f][1], b.fill[f][1]), pnz = dl(a.fill[f][2], b.fill[f][2]),
                         psrc = dl(a.fill[f][3], b.fill[f][3]);
            std::fprintf(stderr,
                         "      [fill] %c completion layout %.1f GB · nonzero blocks %.1f GB (%.1f%%) · %s with a "
                         "nonzero block %.1f GB (%.1f%%)",
                         "PQS"[f],
                         all,
                         nz,
                         100.0 * nz / all,
                         f == 2 ? "slot classes" : "sector pairs",
                         pnz,
                         100.0 * pnz / all);
            if (f < 2)
                std::fprintf(stderr, " · with a source block %.1f GB (%.1f%%)", psrc, 100.0 * psrc / all);
            std::fprintf(stderr, "\n");
        }
    }
    { // The matvec's kern bucket by kernel class + how often each launches: the chunk count per
        // apply is what the U/V budget (VRAM pressure) drives, and this line shows which class
        // pays for it. Only meaningful under the per-phase profiling syncs.
        const double f = dl(a.mks[0], b.mks[0]), zt = dl(a.mks[1], b.mks[1]);
        const double ap = dl(a.mkc[0], b.mkc[0]), ch = dl(a.mkc[1], b.mkc[1]);
        if (ap > 0.5) // counts always; the per-class times fill only in serial mode
            std::fprintf(stderr,
                         "      [mvkern] matvec kernels: form %.1f · zeta %.1f s · %.0f applies · %.1f "
                         "chunks/apply\n",
                         f,
                         zt,
                         ap,
                         ap > 0 ? ch / ap : 0.0);
    }
    // Price tag (profiling>=2): the whole formPQ bracket above is what forming P/Q on demand
    // costs this sweep at the consumer (incl. its ooc-wait). The GB figure is the P/Q data kept
    // out of every block store — what storing P/Q would write/read per sweep through the
    // serializer, the OOC scratch and the save/load queues instead.
    if (ctx.prof.print_level() >= 2 && b_fpq > 0.05)
        std::fprintf(stderr,
                     "      [pqform] P/Q-never-stored price this sweep: %.1f s forming "
                     "· avoided ~%.1f GB of stored P/Q (disk + OOC traffic)\n",
                     b_fpq,
                     pq_sd * 8.0 / 1e9);
    kid(2, "sys", "[CPU]", b_sys);
    kid(2, "env", "[CPU]", b_env);
    kid(2, "compS-form", "[CPU]", b_cS);
    kid(4, "recipe", "[CPU]", dl(a.cs_rec, b.cs_rec));
    kid(4, "reduce", "[CPU]", dl(a.cs_red, b.cs_red));
    kid(2, "compPQ-form", "[CPU]", b_cPQ);
    kid(4, "recipe", "[CPU]", dl(a.cq_rec, b.cq_rec));
    kid(4, "reduce", "[CPU]", dl(a.cq_red, b.cq_red));
    kid(2, "assembly", "[CPU]", b_asm);
    const double b_csm = dl(a.b_csm, b.b_csm); // MPI: matvec-S rank-completion (0 serially)
    if (b_csm > 0.05)
        kid(2, "compS-merge (MPI)", "[CPU·IO]", b_csm);
    // With several ranks on the device the matvec S is formed on the device and completed across
    // the ranks; the sys/env and compS-merge rows are then empty. recipe
    // covers the owner filter + Δq layout (host, replicated per rank); (other) is
    // the residual (region free, scope gaps) — a growing (other) here means an
    // unattributed cost crept in.
    const double b_csfg = dl(a.b_csfg, b.b_csfg);
    const double cs_h2d = dl(a.csf[0], b.csf[0]), cs_gemm = dl(a.csf[1], b.csf[1]), cs_kern = dl(a.csf[2], b.csf[2]),
                 cs_d2h = dl(a.csf[3], b.csf[3]);
    // cs_fl (comp-S forming flops) → folded into tfr[2] (grow de-pollution) in
    // the head.
    if (b_csfg > 0.05) {
        const double csg_rec = dl(a.csg_rec, b.csg_rec), csg_form = dl(a.csg_form, b.csg_form);
        const double csg_red = dl(a.csg_red, b.csg_red), csg_unp = dl(a.csg_unp, b.csg_unp);
        // Executor share captured around build_comp → this row's own GPU/IO/CPU
        // split (the grow row subtracts the same share below).
        split(sbuf, sizeof(sbuf), cs_gemm + cs_kern, cs_h2d + cs_d2h, b_csfg);
        row(2, "compS-form-gpu (MPI)", "[GPU·CPU·IO]", b_csfg, sbuf);
        kid(4, "bsblock (store walk)", "[CPU]", dl(a.csg_bsb, b.csg_bsb));
        kid(4, "recipe (host,replic)", "[CPU]", csg_rec);
        const double rec_build = dl(a.csg_rec_build, b.csg_rec_build);
        if (rec_build > 0.05) {
            kid(6, "contributions", "[CPU]", rec_build);
            kid(6, "owner filter + layout", "[CPU]", csg_rec - rec_build);
        }
        kid(4, "form (gpu+D2H)", "[GPU·IO]", csg_form);
        { // the forming's device phases (deep level: the marks need syncs) + the volume moved
            double f[6];
            const double plan = dl(a.csg_plan, b.csg_plan);
            kid(6, "plan (host)", "[CPU]", plan);
            double named = plan;
            for (int i = 0; i < 6; ++i) {
                f[i] = dl(a.csg_f[i], b.csg_f[i]);
                named += f[i];
            }
            if (dl(a.csg_c[0], b.csg_c[0]) > 0) { // counts-based: the times fill in at the deep level only
                kid(6, "gather (stack)", "[GPU]", f[0]);
                kid(6, "gemm (pieces)", "[GPU]", f[1]);
                kid(6, "scatter (slots)", "[GPU]", f[2]);
                kid(6, "weights (H2D)", "[IO]", f[3]);
                kid(6, "region zero", "[GPU]", f[4]);
                kid(6, "residual (executor)", "[GPU·IO]", f[5]);
                kid(6, "(unmarked)", "[CPU]", csg_form - named);
                const double c0 = dl(a.csg_c[0], b.csg_c[0]), c1 = dl(a.csg_c[1], b.csg_c[1]),
                             c2 = dl(a.csg_c[2], b.csg_c[2]), c3 = dl(a.csg_c[3], b.csg_c[3]),
                             c4 = dl(a.csg_c[4], b.csg_c[4]), c5 = dl(a.csg_c[5], b.csg_c[5]),
                             c6 = dl(a.csg_c[6], b.csg_c[6]), c7 = dl(a.csg_c[7], b.csg_c[7]);
                std::fprintf(stderr,
                             "      [compSform] %.0f pieces · %.0f gather segs · %.1f GB gathered"
                             " · %.0f entries to the executor in %.0f calls\n",
                             c0,
                             c1,
                             c2 * 8 / 1e9,
                             c3,
                             c4);
                // The residual's per-entry cost against its own volume: a figure far below the
                // device's bandwidth means the path is bound by per-entry overhead, not by traffic.
                const double t_res = dl(a.csg_f[5], b.csg_f[5]); // form/residual
                if (c3 > 0)
                    std::fprintf(stderr,
                                 "      [compSres] %.0f entries (%.0f thin · %.0f unresolved)"
                                 " · %.1f GB · %.2f ms/entry → %.1f GB/s\n",
                                 c3,
                                 c6,
                                 c7,
                                 c5 * 8 / 1e9,
                                 t_res * 1e3 / c3,
                                 t_res > 0 ? c5 * 8 / 1e9 / t_res : 0.0);
            }
        }
        kid(4, "reduce (NCCL/host)", "[IO]", csg_red);
        kid(4, "reduce directed (per host)", "[IO]", dl(a.csg_rdir, b.csg_rdir));
        const double csg_col = dl(a.csg_cmp, b.csg_cmp) + dl(a.csg_rowx, b.csg_rowx) + dl(a.csg_rowg, b.csg_rowg)
                               + dl(a.csg_alloc, b.csg_alloc);
        kid(4, "row exchange (sources)", "[GPU·IO]", dl(a.csg_rowx, b.csg_rowx));
        kid(6, "pack", "[GPU·CPU]", dl(a.csg_pack, b.csg_pack));
        col_gemm_row(1);
        kid(4, "complete (column)", "[IO]", dl(a.csg_cmp, b.csg_cmp));
        kid(4, "row gather", "[GPU·IO]", dl(a.csg_rowg, b.csg_rowg));
        kid(4, "alloc", "[GPU]", dl(a.csg_alloc, b.csg_alloc));
        kid(4, "unpack (D2H)", "[CPU·IO]", csg_unp);
        // Not wall-time shares of the parent: the rank-to-rank spread each slab collective absorbs.
        kid(4, "issue skew Σ(max−min)", "[skew]", dl(a.csg_skew, b.csg_skew));
        kid(4, "form imbalance Σmax−Σmin", "[skew]", dl(a.csg_fimb, b.csg_fimb));
        kid(4, "form loss Σ(max−mean)", "[skew]", dl(a.csg_floss, b.csg_floss));
        kid(4,
            "(other)",
            "[CPU]",
            b_csfg - dl(a.csg_bsb, b.csg_bsb) - csg_rec - csg_form - csg_red - csg_unp - dl(a.csg_rdir, b.csg_rdir)
                - csg_col);
    }
    // the S split's costs and placement (the comp-S forming nested in it is the row above), and the
    // SU(2) terms around it
    const double b_split = dl(a.b_split, b.b_split), b_su2t = dl(a.b_su2t, b.b_su2t);
    const double b_scost = b_split > 0.0 ? nz(b_split - b_csfg) : 0.0;
    const double b_terms = nz(b_su2t - b_split);
    kid(2, "S split (costs, placement)", "[CPU]", b_scost);
    kid(4, "loads (own terms)", "[CPU]", dl(a.b_sload, b.b_sload));
    kid(4, "rows (S keys)", "[CPU]", dl(a.b_srows, b.b_srows));
    kid(2, "SU(2) terms", "[CPU]", b_terms);
    kid(2,
        "(other)",
        "[CPU]",
        d_build - b_fpq - b_sys - b_env - b_cS - b_cPQ - b_asm - b_csm - b_csfg - b_scost - b_terms);
    // matvec [GPU·CPU·IO] — Davidson; children are the resource split, echoed
    // inline on the header
    const double d_mv = dl(a.mv, b.mv);
    const double mv_gemm = dl(a.bs[2], b.bs[2]), mv_kern = dl(a.bs[3], b.bs[3]),
                 mv_xfer = dl(a.bs[1], b.bs[1]) + dl(a.bs[4], b.bs[4]);
    split(sbuf, sizeof(sbuf), mv_gemm + mv_kern, mv_xfer, d_mv);
    row(0, "matvec", "[GPU·CPU·IO]", d_mv, sbuf);
    // gemm row with the achieved FP64 throughput: delta flops / gemm seconds. Far below
    // the FP64 tensor-core peak points to math-mode or batching issues.
    {
        char tf[48] = "";
        tflops(tf, sizeof(tf), tfr[0]);
        if (mv_gemm > 0.05)
            row(2, "gemm", "[GPU]", mv_gemm, tf);
    }
    kid(2, "kern", "[GPU]", mv_kern);
    kid(2, "transfer", "[IO]", mv_xfer);
    // Host split from the bsprof buckets (Pack/Unpack/Krylov + the once-per-bond
    // plan/ctor phases) — without these rows the matvec "host" time would be one
    // unattributed blob.
    const double mv_host = d_mv - mv_gemm - mv_kern - mv_xfer;
    const double h_pack = dl(a.bs[0], b.bs[0]) + dl(a.bs[5], b.bs[5]), h_kry = dl(a.bs[6], b.bs[6]),
                 h_plan = dl(a.bs[7], b.bs[7]), h_alloc = dl(a.bs[8], b.bs[8]), h_grp = dl(a.bs[9], b.bs[9]),
                 h_form = dl(a.bs[10], b.bs[10]);
    kid(2, "host", "[CPU]", mv_host);
    // The two per-iteration device collectives of the distributed Davidson: their
    // volume is |σ| per rank per iteration and does not shrink with the rank
    // count.
    const double mv_sig = dl(a.mv_sig, b.mv_sig), mv_kb = dl(a.mv_kb, b.mv_kb);
    if (mv_sig > 0.05)
        kid(4, "sigma-reduce (MPI)", "[IO]", mv_sig);
    if (mv_kb > 0.05)
        kid(4, "krylov-gather (MPI)", "[IO]", mv_kb);
    // Streaming budget for the formed operator set: holding it resident on the device is what
    // costs the VRAM; the alternative is to keep it in pinned host memory and copy the window in
    // per apply. Whether that hides behind the GEMMs is decided by a bandwidth demand — the set's
    // bytes divided by the GEMM seconds one apply spends — against the measured link rate. The
    // demand falls as the bond dimension grows (the set scales with M², the arithmetic with M³).
    if (b.formed_pk > 0 && dl(a.mkc[0], b.mkc[0]) > 0.5 && mv_gemm > 0.05) {
        const double applies = dl(a.mkc[0], b.mkc[0]);
        const double gemm_per_apply = mv_gemm / applies;
        const double demand = b.formed_pk / 1e9 / gemm_per_apply;
        const double link = gpu_pinned_h2d_gbs();
        std::fprintf(stderr,
                     "      [stream] formed set %.1f GB · gemm %.3f s/apply → demand %.1f GB/s vs "
                     "pinned link %.1f GB/s%s\n",
                     b.formed_pk / 1e9,
                     gemm_per_apply,
                     demand,
                     link,
                     link > 0 ? (demand < link ? " (hides)" : " (link-bound)") : " (unmeasured)");
    }
    // The per-bond Ψ-sized collective: the term-sliced diagonal's completion.
    const double mv_dg = dl(a.mv_dg, b.mv_dg);
    if (mv_dg > 0.05)
        kid(4, "diag-reduce (MPI)", "[IO]", mv_dg);
    const double mv_diag = dl(a.mv_diag, b.mv_diag);
    const double mv_guess = dl(a.mv_guess, b.mv_guess), mv_vec = dl(a.mv_vec, b.mv_vec);
    const double h_graph = dl(a.bs[static_cast<int>(BsPhase::Graph)], b.bs[static_cast<int>(BsPhase::Graph)]);
    const double h_apply = dl(a.bs[static_cast<int>(BsPhase::Apply)], b.bs[static_cast<int>(BsPhase::Apply)]);
    const double h_ahost = h_apply > 0.0 ? nz(h_apply - mv_gemm - mv_kern - h_graph) : 0.0;
    kid(4, "diagonal", "[CPU]", mv_diag);
    kid(4, "guess (match, jitter)", "[CPU]", mv_guess);
    kid(4, "vectors (alloc, H2D, D2H)", "[CPU·IO]", mv_vec);
    kid(4, "pack+unpack", "[CPU]", h_pack);
    kid(4, "krylov", "[CPU]", h_kry);
    kid(4, "planEnum", "[CPU]", h_plan);
    // a plan compiled beside the P/Q forming: planEnum is the wait for it, its parts the thread's time
    kid(6, "beside the P/Q forming (hidden)", "[CPU]", dl(a.mp_async, b.mp_async));
    kid(6, "tables + census", "[CPU]", dl(a.mp_prep, b.mp_prep) + dl(a.mp_census, b.mp_census));
    kid(6, "expand", "[CPU]", dl(a.mp_expand, b.mp_expand));
    kid(8, "longest unit (per bond)", "[CPU]", dl(a.mp_umax, b.mp_umax));
    kid(8, "all units (CPU)", "[CPU]", dl(a.mp_usum, b.mp_usum));
    kid(6, "place (operand table)", "[CPU]", dl(a.mp_place, b.mp_place));
    kid(6, "write", "[CPU]", dl(a.mp_write, b.mp_write));
    kid(6, "forming", "[CPU]", dl(a.mp_form, b.mp_form));
    kid(8, "sources' first use", "[CPU]", dl(a.mp_ffirst, b.mp_ffirst));
    kid(8, "operand table", "[CPU]", dl(a.mp_ftable, b.mp_ftable));
    kid(8, "entries", "[CPU]", dl(a.mp_fwrite, b.mp_fwrite));
    kid(4, "ctorAlloc(upload)", "[CPU·IO]", h_alloc);
    kid(6, "resolve", "[CPU]", dl(a.mc_res, b.mc_res));
    kid(6, "upload", "[CPU·IO]", dl(a.mc_up, b.mc_up));
    kid(6, "release (regions, park)", "[IO]", dl(a.mc_rel, b.mc_rel));
    kid(6, "buffers", "[GPU]", dl(a.mc_buf, b.mc_buf));
    kid(4, "ctorGroup", "[CPU]", h_grp);
    kid(6, "schedule", "[CPU]", dl(a.mc_sch, b.mc_sch));
    kid(6, "reduction descriptors", "[CPU·IO]", dl(a.mc_red, b.mc_red));
    kid(8, "pre-sum entries", "[CPU]", dl(a.mc_pfill, b.mc_pfill));
    kid(8, "pre-sum groups", "[CPU]", dl(a.mc_pgroup, b.mc_pgroup));
    kid(8, "pre-sum allocation + upload", "[IO]", dl(a.mc_pup, b.mc_pup));
    kid(6, "pointer arrays", "[CPU·IO]", dl(a.mc_ptr, b.mc_ptr));
    kid(6, "tile programs", "[CPU·IO]", dl(a.mc_til, b.mc_til));
    kid(8, "upload", "[IO]", dl(a.mc_tup, b.mc_tup));
    kid(8, "longest task (per bond)", "[CPU]", dl(a.mc_tmax, b.mc_tmax));
    kid(8, "all tasks (CPU)", "[CPU]", dl(a.mc_tsum, b.mc_tsum));
    kid(4, "ctorForm", "[GPU]", h_form);
    const double mv_est = dl(a.mv_est, b.mv_est), mv_rel = dl(a.mv_rel, b.mv_rel);
    kid(4, "device estimate", "[CPU]", mv_est);
    kid(4, "release (plan arrays, host operands)", "[CPU]", mv_rel);
    kid(4, "apply host (launch, sync)", "[CPU]", h_ahost);
    kid(4, "graph build", "[CPU]", h_graph);
    kid(4,
        "(other)",
        "[CPU]",
        mv_host - h_pack - h_kry - h_plan - h_alloc - h_grp - h_form - mv_sig - mv_kb - mv_dg - mv_diag - mv_guess
            - mv_vec - h_ahost - h_graph - mv_est - mv_rel);
    // decimate [CPU] — density matrix + per-sector eigh. rho/eigh are the shares of the sectors
    // this rank owns; share is the (ws,Vs) rendezvous (transfer + wait on
    // the slowest rank — the owner split balances the eigh d³, not the ρ d²·M);
    // select+assemble is the replicated remainder.
    const double d_dec = dl(a.dec, b.dec);
    row(0, "decimate", "[CPU]", d_dec, "");
    {
        const double d_rho = dl(a.d_rho, b.d_rho), d_eig = dl(a.d_eig, b.d_eig);
        const double d_shr = dl(a.d_shr, b.d_shr), d_asm = dl(a.d_asm, b.d_asm);
        const double d_noi = dl(a.d_noi, b.d_noi);
        if (d_rho + d_eig + d_shr + d_asm + d_noi > 0.05) {
            kid(2, "rho (dist)", "[CPU]", d_rho);
            if (d_noi > 0.05)
                kid(2, "noise (channels)", "[CPU]", d_noi);
            kid(2, "eigh (dist)", "[CPU]", d_eig);
            if (d_shr > 0.05)
                kid(2, "share (MPI wait)", "[CPU·IO]", d_shr);
            kid(2, "select+assemble", "[CPU]", d_asm);
            kid(2, "(other)", "[CPU]", d_dec - d_rho - d_eig - d_shr - d_asm - d_noi);
        }
    }
    // grow [GPU·CPU·IO] — renormalization; sub-phases as children (gpu_proj's
    // internals nested one deeper), resource split echoed inline (device
    // gemm+kern / transfer / host-prep)
    const double d_grow = dl(a.grow, b.grow);
    const double g_proj = dl(a.g_proj, b.g_proj), g_fq = dl(a.g_fq, b.g_fq), g_fp = dl(a.g_fp, b.g_fp),
                 g_con = dl(a.g_con, b.g_con);
    // De-pollute: the executor counters are global — subtract formPQ's and the
    // comp-S forming's captured shares so this row shows the grow's own
    // device/transfer time only. (nz defined above.)
    const double gr_gpu = nz(dl(a.rg[1], b.rg[1]) + dl(a.rg[2], b.rg[2]) - f_gemm - f_kern - cs_gemm - cs_kern),
                 gr_xfer = nz(dl(a.rg[0], b.rg[0]) + dl(a.rg[3], b.rg[3]) - f_h2d - f_d2h - cs_h2d - cs_d2h);
    split(sbuf, sizeof(sbuf), gr_gpu, gr_xfer, d_grow);
    if (tfr[2] > 0) { // grow GEMM throughput appended to the resource split
                      // (aggregate + per-GPU)
        const std::size_t len = std::strlen(sbuf);
        std::snprintf(sbuf + len, sizeof(sbuf) - len, " · %.2f TFLOPS total · %.2f/GPU", tfr[2], tfr[2] / np);
    }
    row(0, "grow", "[GPU·CPU·IO]", d_grow, sbuf);
    row(2, "gpu_proj (project)", "[GPU·CPU·IO]", g_proj, "");
    kid(4, "recipe", "[CPU]", dl(a.g_recipe, b.g_recipe));
    kid(4, "fap_exec", "[GPU·IO]", dl(a.g_fexec, b.g_fexec));
    { // the projection executor's own split (same de-pollution as the grow row above): the
      // transfer rows say whether the grow pays for uploading operands or for downloading the
      // stores it produces.
        const double cs_hp = dl(a.csf[4], b.csf[4]);
        kid(6, "h2d (operands)", "[IO]", nz(dl(a.rg[0], b.rg[0]) - f_h2d - cs_h2d));
        kid(6, "gemm", "[GPU]", nz(dl(a.rg[1], b.rg[1]) - f_gemm - cs_gemm));
        kid(6, "kern (gather/reduce)", "[GPU]", nz(dl(a.rg[2], b.rg[2]) - f_kern - cs_kern));
        kid(6, "d2h (outputs)", "[IO]", nz(dl(a.rg[3], b.rg[3]) - f_d2h - cs_d2h));
        kid(6, "host-prep", "[CPU]", nz(dl(a.rg[4], b.rg[4]) - f_hp - cs_hp));
    }
    kid(4, "fap_merge", "[CPU]", dl(a.g_fmerge, b.g_fmerge));
    kid(6, "offsets + operand pool", "[CPU]", dl(a.g_fm_ops, b.g_fm_ops));
    kid(6, "alloc", "[CPU]", dl(a.g_fm_alloc, b.g_fm_alloc));
    kid(6, "fill", "[CPU]", dl(a.g_fm_fill, b.g_fm_fill));
    kid(4, "families (signatures)", "[CPU]", dl(a.g_fams, b.g_fams));
    kid(4, "fap_ctx", "[CPU]", dl(a.g_fctx, b.g_fctx));
    kid(4, "fap_unpack", "[CPU]", dl(a.g_funpack, b.g_funpack));
    {
        const double p1 = dl(a.g_plan1, b.g_plan1), shr = dl(a.g_shred, b.g_shred), shu = dl(a.g_shunp, b.g_shunp),
                     abst = dl(a.g_abstr, b.g_abstr);
        kid(4, "plan (host, parallel)", "[CPU]", p1);
        kid(4, "S/H completion (issue, wait)", "[IO]", shr);
        kid(4, "S/H unpack", "[CPU·IO]", shu);
        kid(4, "A/B stream", "[CPU·IO]", abst);
        const double rmv = dl(a.g_relmv, b.g_relmv), shs = dl(a.g_shset, b.g_shset), flt = dl(a.g_flat, b.g_flat),
                     aba = dl(a.g_abal, b.g_abal);
        kid(4, "matvec pool release", "[GPU]", rmv);
        kid(4, "S/H layout", "[CPU]", shs);
        kid(4, "plan list (stubs)", "[CPU]", flt);
        kid(4, "A/B stash alloc", "[GPU]", aba);
        kid(4,
            "(other)",
            "[CPU]",
            g_proj - dl(a.g_recipe, b.g_recipe) - dl(a.g_fexec, b.g_fexec) - dl(a.g_fmerge, b.g_fmerge)
                - dl(a.g_fctx, b.g_fctx) - dl(a.g_funpack, b.g_funpack) - p1 - shr - shu - abst - rmv - shs - flt
                - aba);
    }
    kid(2, "gpu_formQ (comp Q)", "[GPU·CPU·IO]", g_fq);
    kid(2, "gpu_formP (comp P)", "[GPU·CPU·IO]", g_fp);
    kid(2, "construct (cpu path)", "[CPU]", g_con);
    const double g_sh = dl(a.g_sh, b.g_sh); // MPI: grow S/H rank-completion (0 serially)
    if (g_sh > 0.05) {
        kid(2, "reduceSH (MPI)", "[CPU·IO]", g_sh);
        // Merge split (bsmerge/* — on the np>1 GPU path the grow S/H merge is the
        // only compop_allreduce_bsops consumer, so these are reduceSH's internals):
        // sync = structure hash + the agree rendezvous (rank skew waits here),
        // pack/unpack = host block copies, xfer = the allreduce (NCCL-staged or
        // host MPI — the transport decision number). A fat "union (fallback)" row
        // means the partial structures diverged — fix that, not transport.
        kid(4, "sync (hash+wait)", "[CPU·IO]", dl(a.sh_sy, b.sh_sy));
        kid(4, "pad (struct-union)", "[CPU·IO]", dl(a.sh_pad, b.sh_pad));
        kid(4, "pack", "[CPU]", dl(a.sh_pk, b.sh_pk));
        kid(4, "xfer (NCCL/host)", "[IO]", dl(a.sh_xf, b.sh_xf));
        kid(4, "unpack", "[CPU]", dl(a.sh_un, b.sh_un));
        kid(4, "union (fallback!)", "[CPU·IO]", dl(a.sh_uni, b.sh_uni));
    }
    kid(2, "hydrate_cd (MPI)", "[IO]", dl(a.g_hyd, b.g_hyd));
    // Price of handing the cre/des region to the solve: the grow rebuilds its own side.
    const double g_reh = dl(a.g_reh, b.g_reh);
    kid(2, "cd-rehydrate (MPI)", "[IO]", g_reh);
    const double g_unp = dl(a.g_unpark, b.g_unpark), g_spl = dl(a.g_spill, b.g_spill),
                 g_sub = dl(a.g_submit, b.g_submit);
    kid(2, "unpark (stash)", "[IO]", g_unp);
    kid(2, "A/B spill (move out)", "[CPU]", g_spl);
    kid(2, "A/B spill writer wait", "[IO]", g_sub);
    const double g_fcast = dl(a.g_fcast, b.g_fcast), g_free = dl(a.g_free, b.g_free), g_take = dl(a.g_take, b.g_take),
                 g_fin = dl(a.g_fin, b.g_fin), g_loc = dl(a.g_loc, b.g_loc);
    kid(2, "forecast", "[CPU]", g_fcast);
    kid(2, "source release", "[CPU]", g_free);
    kid(2, "take projected", "[CPU]", g_take);
    kid(2, "register, distribute", "[CPU]", g_fin);
    kid(2, "close windows", "[CPU]", g_loc);
    kid(2,
        "(other)",
        "[CPU]",
        d_grow - g_proj - g_fq - g_fp - g_con - g_sh - dl(a.g_hyd, b.g_hyd) - g_reh - g_unp - g_spl - g_sub - g_fcast
            - g_free - g_take - g_fin - g_loc);
    // measure [CPU] — the frozen sweep's per-bond RDM/observable hook (owner-distributed
    // per-element evaluation on the host) + its forced host-hydration windows. Zero outside
    // measurement sweeps, so the row only appears there.
    const double d_meas = dl(a.meas, b.meas), d_msh = dl(a.msh, b.msh);
    if (d_meas > 0.05) {
        row(0, "measure", "[CPU]", d_meas, "");
        kid(2, "hydrate cd/ab (MPI)", "[CPU·IO]", d_msh);
        kid(2, "eval (elements)", "[CPU]", d_meas - d_msh);
    }
    // predict [CPU] — White wavefunction transformation
    {
        const double d_pred = dl(a.pred, b.pred);
        row(0, "predict", "[CPU]", d_pred, "");
        const double p_plan = dl(a.p_plan, b.p_plan), p_form = dl(a.p_form, b.p_form);
        const double p_run = dl(a.p_run, b.p_run), p_shr = dl(a.p_shr, b.p_shr);
        const double p_part = dl(a.p_part, b.p_part), p_iso = dl(a.p_iso, b.p_iso);
        if (p_part + p_shr + p_iso > 0.05) {
            kid(2, "isometries", "[CPU·IO]", p_iso);
            kid(2, "parts (per root)", "[CPU·GPU]", p_part);
            kid(4, "plan (units, owners)", "[CPU]", p_plan);
            kid(4, "form (host GEMMs, queue)", "[CPU]", p_form);
            kid(4, "run (device batch)", "[GPU·IO]", p_run);
            kid(4, "(other)", "[CPU]", p_part - p_plan - p_form - p_run);
            kid(2, "share (MPI)", "[IO]", p_shr);
            kid(2, "(other)", "[CPU]", d_pred - p_iso - p_part - p_shr);
        }
    }
    // ooc [IO] — disk save + load (async residual: the wait not hidden behind
    // compute)
    // The A/B spill of the block a bond does not grow is read back before its solve, from the
    // previous bond's read-ahead when there is one (its wait is the part not hidden).
    const double d_os = dl(a.os, b.os), d_ol = dl(a.ol, b.ol), d_ab = dl(a.ab_load, b.ab_load);
    row(0, "ooc", "[IO]", d_os + d_ol + d_ab, "");
    kid(2, "save", "[IO]", d_os);
    kid(2, "load", "[IO]", d_ol);
    kid(2, "A/B spill read (before the solve)", "[IO]", d_ab);
    kid(4, "read-ahead wait", "[IO]", dl(a.ab_wait, b.ab_wait));
    kid(4, "upload (H2D)", "[IO]", dl(a.ab_up, b.ab_up));
    if (deep) { // profiling=3: grow host-prep breakdown + glibc arena
                // fragmentation
        std::fprintf(stderr,
                     "        [debug] grow host-prep: staging-concat %.1f · "
                     "out-split %.1f · sort %.1f · "
                     "op_dptr %.1f · ptr-build %.1f · pre-reduction arrays %.1f · reduction arrays %.1f s\n",
                     dl(a.hp[1], b.hp[1]),
                     dl(a.hp[6], b.hp[6]),
                     dl(a.hp[2], b.hp[2]),
                     dl(a.hp[0], b.hp[0]),
                     dl(a.hp[3], b.hp[3]),
                     dl(a.hp[4], b.hp[4]),
                     dl(a.hp[5], b.hp[5]));
        MallocInfo mi;
        if (malloc_info(mi))
            std::fprintf(stderr,
                         "        [debug] arena %.0f MB · mmap %.0f MB · in-use %.0f "
                         "MB · retained %.0f MB\n",
                         mi.arena_mb,
                         mi.mmap_mb,
                         mi.in_use_mb,
                         mi.retained_mb);
    }
    sweep_vram2_report_and_reset(ctx);
    arrival_report_and_reset(ctx);
    solve_report(sfig);
    // Per-collective ledger last: the rows above say how long a phase took, this says how much of
    // that was wire time, how much was waiting for the slowest rank, and what the link delivered.
    comm_ledger_report();
    std::fflush(stderr);
}

void sweep_vram2_note(const RunContext &ctx, const double mb[9]) {
    Vram2Peaks &v = ctx.prof.vram2;
    for (int i = 0; i < 8; ++i)
        v.max[i] = std::max(v.max[i], mb[i]);
    v.min_free = v.min_free < 0 ? mb[8] : std::min(v.min_free, mb[8]);
    v.any = true;
}

void arrival_reset(const RunContext &ctx) {
    if (!ctx.prof.on() || ctx.comm.size <= 1)
        return;
    ArrivalProbe &a = ctx.prof.arrival;
    a.last = cprof_now();
    for (double &v : a.step)
        v = 0.0;
}
void arrival_mark(const RunContext &ctx, int step) {
    ArrivalProbe &a = ctx.prof.arrival;
    if (a.last < 0.0)
        return;
    const double t = cprof_now();
    a.step[step] += t - a.last;
    a.last = t;
}
void arrival_settle(const RunContext &ctx) {
    if (!ctx.prof.on() || ctx.comm.size <= 1)
        return;
    ArrivalProbe &a = ctx.prof.arrival;
    const bool open = a.last >= 0.0;
    if (open)
        arrival_mark(ctx, kArrBuild);
    double v[kArrSteps + 1], mx[kArrSteps + 1], sm[kArrSteps + 1];
    v[kArrSteps] = 0.0;
    for (int i = 0; i < kArrSteps; ++i) {
        v[i] = open ? a.step[i] : 0.0;
        v[kArrSteps] += v[i];
    }
    for (int i = 0; i <= kArrSteps; ++i)
        mx[i] = sm[i] = v[i];
    compop_allreduce_max_doubles(mx, kArrSteps + 1);
    compop_allreduce_sum(sm, kArrSteps + 1);
    for (int i = 0; i <= kArrSteps; ++i)
        a.excess[i] += mx[i] - sm[i] / ctx.comm.size;
    a.bonds += mx[kArrSteps] > 0.0 ? 1 : 0;
    a.last = -1.0;
}
void arrival_report_and_reset(const RunContext &ctx) {
    ArrivalProbe &a = ctx.prof.arrival;
    if (a.bonds > 0 && ctx.comm.root())
        std::fprintf(stderr,
                     "    [arrival] latest rank's excess over the mean, sum over %d bonds (s): saves %.1f · "
                     "malloc_trim %.1f · pre-solve (warm start, A/B load) %.1f · bond start (cre/des issue, block "
                     "loads) %.1f · build to vote %.1f · all steps %.1f\n",
                     a.bonds,
                     a.excess[kArrSave],
                     a.excess[kArrTrim],
                     a.excess[kArrPre],
                     a.excess[kArrStart],
                     a.excess[kArrBuild],
                     a.excess[kArrSteps]);
    for (double &v : a.excess)
        v = 0.0;
    a.bonds = 0;
}

void sweep_vram2_report_and_reset(const RunContext &ctx) {
    Vram2Peaks &v = ctx.prof.vram2;
    if (v.any && ctx.comm.root())
        std::fprintf(stderr,
                     "    [vram2-peak] formpq qout=%.0f pout=%.0f ctx=%.0f · cd-region=%.0f · ab-region=%.0f"
                     " · A/B-stash=%.0f · region-scratch=%.0f · host-stage=%.0f MB · min free=%.0f MB"
                     " (per-component maxima over the sweep's bonds)\n",
                     v.max[0],
                     v.max[1],
                     v.max[2],
                     v.max[3],
                     v.max[4],
                     v.max[5],
                     v.max[6],
                     v.max[7],
                     v.min_free);
    if (v.any)
        sweep_ledger_phase_report(ctx);
    v = Vram2Peaks();
}

// The ledger's device peaks per bond phase over the sweep, with the tags that made them, on rank 0;
// then the phase peaks start over.
void sweep_ledger_phase_report(const RunContext &ctx) {
    mem_report_flush(); // the last bond's peaks, before they are cleared
    if (ctx.comm.root()) {
        const std::string t = mem_ledger_phase_table(MemKind::Device);
        std::size_t at = 0;
        while (at < t.size()) {
            const std::size_t nl = t.find('\n', at);
            std::fprintf(stderr, "    [ledger-phase] %s\n", t.substr(at, nl - at).c_str());
            at = nl + 1;
        }
    }
    mem_ledger_reset_phase_peaks();
}

void trace_bond_mark(int sweep, bool fwd, int b) {
    char text[64];
    std::snprintf(text, sizeof text, "bond %d %s %d", sweep, fwd ? "fwd" : "bwd", b);
    comm_trace_mark(text);
    mem_report_bond(sweep, fwd, b);
    gemm_dump_bond(sweep, fwd, b);
}

} // namespace compop
