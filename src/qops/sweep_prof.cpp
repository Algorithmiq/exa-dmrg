#include "sweep_prof.hpp"

#include <malloc.h>  // mallinfo2 (glibc arena diagnostic in the deep summary)

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "common/cprof.hpp"
#include "common/rssmark.hpp"
#include "qops/bsprof.hpp"
#include "qops/cuda_comp.hpp"  // gpu_bs_*_peak_bytes, gpu_comp_gemm_flops
#include "qops/cuda_gemm.hpp"  // gpu_res_prof_seconds/hpsplit, gpu_res_gemm_flops

namespace dmrg {

RbB renorm_doubles(const RenormBlock& X) {
    RbB r;
    for (const auto& cs : X.cre)
        for (const auto& o : cs) r.cd += o.elems();
    for (const auto& cs : X.des)
        for (const auto& o : cs) r.cd += o.elems();
    for (const auto& kv : X.A.m) r.A += kv.second.elems();
    for (const auto& kv : X.B.m) r.B += kv.second.elems();
    for (const auto& kv : X.P.m) r.P += kv.second.elems();
    for (const auto& kv : X.Q.m) r.Q += kv.second.elems();
    for (const auto& kv : X.S.m) r.S += kv.second.elems();
    r.H = X.H.elems();
    return r;
}

std::size_t dotop_doubles(const DotOp& o) {
    std::size_t n = 0;
    for (const auto& b : o.blk) n += b.elems();
    for (const auto& f : o.facs) n += f.block.elems() + f.dot.data().size();
    return n;
}

std::size_t dbv_doubles(const DotBlockVec& v) {
    std::size_t n = 0;
    for (const BlockVec& b : v.blk) n += static_cast<std::size_t>(b.stored());
    return n;
}

void prof_take_snap(ProfSnap& s, const SweepTimers& t, double ooc_save_wait, double ooc_load_wait) {
    s.wall = std::chrono::duration<double>(
                 std::chrono::steady_clock::now().time_since_epoch()).count();
    s.build = t.build; s.mv = t.mv; s.dec = t.decimate; s.grow = t.grow; s.pred = t.predict;
    s.os = ooc_save_wait;
    s.ol = ooc_load_wait;
    bsprof_snapshot(s.bs); gpu_res_prof_seconds(s.rg); gpu_res_prof_hpsplit(s.hp);
    s.mvf = gpu_comp_gemm_flops(); s.gwf = gpu_res_gemm_flops();
    for (int i = 0; i < 5; ++i) s.fpq[i] = t.fpq_rg[i];
    s.fpqf = t.fpq_flops;
    s.b_sys = cprof_get("build/sys"); s.b_env = cprof_get("build/env");
    s.b_cS = cprof_get("build/compS-form"); s.b_cPQ = cprof_get("build/compPQ-form");
    s.b_asm = cprof_get("build/assembly");
    s.b_fpq = cprof_get("build/formPQ");
    s.b_fp1 = cprof_get("formPQ/pass1");
    s.cs_bs = cprof_get("compS/bsblock"); s.cs_rec = cprof_get("compS/recipe");
    s.cs_mat = cprof_get("compS/match");
    s.cq_bs = cprof_get("compPQ/bsblock"); s.cq_mat = cprof_get("compPQ/match");
    s.g_proj = cprof_get("grow/gpu_proj"); s.g_fq = cprof_get("grow/gpu_formQ");
    s.g_fp = cprof_get("grow/gpu_formP"); s.g_con = cprof_get("grow/construct");
    s.g_recipe = cprof_get("grow/recipe"); s.g_fexec = cprof_get("grow/fap_exec");
    s.g_fmerge = cprof_get("grow/fap_merge"); s.g_fctx = cprof_get("grow/fap_ctx");
    s.g_funpack = cprof_get("grow/fap_unpack");
}

void prof_emit_summary(const char* label, double energy, const ProfSnap& a, const ProfSnap& b,
                       double resident_ops_mb, double fh_peak_mb, double dav_peak_mb,
                       double ooc_scratch_mb, bool use_ooc, bool deep) {
    auto dl = [](double x, double y) { return y - x > 0.0 ? y - x : 0.0; };  // clamped delta
    std::fprintf(stderr, "\n################## %s summary ##################\n", label);
    if (!std::isnan(energy)) std::fprintf(stderr, "  Energy       %.10f Ha\n", energy);
    std::fprintf(stderr,
                 "  Host RAM     sweep-peak %.0f MB · VmHWM %.0f MB   "
                 "[resident-ops %.0f · fh-peak %.0f · davidson-peak %.0f MB]\n",
                 rss_peak_mb(), rss_vmhwm_mb(), resident_ops_mb, fh_peak_mb, dav_peak_mb);
    // op-pool peak = the meaningful operator VRAM (total peak is dominated by the dynamic U/V budget).
    std::fprintf(stderr, "  VRAM         op-pool peak %.0f MB · total peak %.0f MB\n",
                 gpu_bs_op_peak_bytes() / 1048576.0, gpu_bs_vram_peak_bytes() / 1048576.0);
    if (use_ooc) std::fprintf(stderr, "  OOC scratch  %.0f MB on disk\n", ooc_scratch_mb);
    std::fprintf(stderr, "  Timings (wall %.1f s)\n", dl(a.wall, b.wall));
    // Aligned rows: indent+name in a fixed field so the [tag] and time columns line up at every depth.
    auto row = [](int indent, const char* name, const char* tag, double s, const char* extra) {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "%*s%s", indent, "", name);
        std::fprintf(stderr, "    %-24s %-13s %7.1f s%s%s\n", lbl, tag, s,
                     (extra && extra[0]) ? "   " : "", extra ? extra : "");
    };
    auto kid = [&](int indent, const char* name, const char* tag, double s) {
        if (s > 0.05) row(indent, name, tag, s, "");
    };
    // GPU·IO·CPU resource-split suffix for a mixed phase (device gemm+kern / transfer / the rest).
    auto split = [](char* buf, std::size_t n, double gpu, double io, double total) {
        std::snprintf(buf, n, "(GPU %.1f · IO %.1f · CPU %.1f)", gpu, io,
                      total - gpu - io > 0 ? total - gpu - io : 0.0);
    };
    char sbuf[64];
    // build [CPU] — operator construction (build_comp / warm-up dot-blocks)
    const double d_build = dl(a.build, b.build);
    const double b_sys = dl(a.b_sys, b.b_sys), b_env = dl(a.b_env, b.b_env), b_cS = dl(a.b_cS, b.b_cS),
                 b_cPQ = dl(a.b_cPQ, b.b_cPQ), b_asm = dl(a.b_asm, b.b_asm),
                 b_fpq = dl(a.b_fpq, b.b_fpq);
    row(0, "build", "[CPU]", d_build, "");
    // formPQ (on-demand block-P/Q forming): the wastack executor's device brackets are captured
    // per-scope (SweepTimers::fpq_rg) so this row gets a real GPU/IO/CPU split — and the grow
    // row below SUBTRACTS the same share (the executor counters are global).
    const double f_h2d = dl(a.fpq[0], b.fpq[0]), f_gemm = dl(a.fpq[1], b.fpq[1]),
                 f_kern = dl(a.fpq[2], b.fpq[2]), f_d2h = dl(a.fpq[3], b.fpq[3]),
                 f_hp = dl(a.fpq[4], b.fpq[4]), f_fl = dl(a.fpqf, b.fpqf);
    if (b_fpq > 0.05) {
        split(sbuf, sizeof(sbuf), f_gemm + f_kern, f_h2d + f_d2h, b_fpq);
        row(2, "formPQ", "[GPU·CPU·IO]", b_fpq, sbuf);
    }
    kid(4, "pass1(host scan)", "[CPU]", dl(a.b_fp1, b.b_fp1));
    {
        char tf[32] = "";
        if (f_gemm > 0.05 && f_fl > 0) std::snprintf(tf, sizeof(tf), "(%.2f TFLOPS)", f_fl / 1e12 / f_gemm);
        if (f_gemm > 0.05) row(4, "exec-gemm", "[GPU]", f_gemm, tf);
    }
    kid(4, "exec-kern", "[GPU]", f_kern);
    kid(4, "transfer", "[IO]", f_h2d + f_d2h);
    kid(4, "exec-hostprep", "[CPU]", f_hp);
    kid(4, "(other)", "[CPU]",
        b_fpq - f_gemm - f_kern - f_h2d - f_d2h - f_hp - dl(a.b_fp1, b.b_fp1));
    kid(2, "sys", "[CPU]", b_sys); kid(2, "env", "[CPU]", b_env);
    kid(2, "compS-form", "[CPU]", b_cS);
    kid(4, "bsblock", "[CPU]", dl(a.cs_bs, b.cs_bs));
    kid(4, "recipe", "[CPU]", dl(a.cs_rec, b.cs_rec));
    kid(4, "match", "[CPU]", dl(a.cs_mat, b.cs_mat));
    kid(2, "compPQ-form", "[CPU]", b_cPQ);
    kid(4, "bsblock", "[CPU]", dl(a.cq_bs, b.cq_bs));
    kid(4, "match", "[CPU]", dl(a.cq_mat, b.cq_mat));
    kid(2, "assembly", "[CPU]", b_asm);
    kid(2, "(other)", "[CPU]", d_build - b_fpq - b_sys - b_env - b_cS - b_cPQ - b_asm);
    // matvec [GPU·CPU·IO] — Davidson; children are the resource split, echoed inline on the header
    const double d_mv = dl(a.mv, b.mv);
    const double mv_gemm = dl(a.bs[2], b.bs[2]), mv_kern = dl(a.bs[3], b.bs[3]),
                 mv_xfer = dl(a.bs[1], b.bs[1]) + dl(a.bs[4], b.bs[4]);
    split(sbuf, sizeof(sbuf), mv_gemm + mv_kern, mv_xfer, d_mv);
    row(0, "matvec", "[GPU·CPU·IO]", d_mv, sbuf);
    // gemm row with the achieved FP64 throughput: delta flops / gemm seconds. The paper reaches
    // 13-15 TFLOPS on an A100 (FP64 tensor cores) — far below that means math mode/batching issues.
    {
        char tf[32] = "";
        const double df = dl(a.mvf, b.mvf);
        if (mv_gemm > 0.05 && df > 0) std::snprintf(tf, sizeof(tf), "(%.2f TFLOPS)", df / 1e12 / mv_gemm);
        if (mv_gemm > 0.05) row(2, "gemm", "[GPU]", mv_gemm, tf);
    }
    kid(2, "kern", "[GPU]", mv_kern);
    kid(2, "transfer", "[IO]", mv_xfer);
    // Host split from the bsprof buckets (Pack/Unpack/Krylov + the once-per-bond plan/ctor phases)
    // — without these rows the matvec "host" time would be one unattributed blob.
    const double mv_host = d_mv - mv_gemm - mv_kern - mv_xfer;
    const double h_pack = dl(a.bs[0], b.bs[0]) + dl(a.bs[5], b.bs[5]),
                 h_kry = dl(a.bs[6], b.bs[6]), h_plan = dl(a.bs[7], b.bs[7]),
                 h_alloc = dl(a.bs[8], b.bs[8]), h_grp = dl(a.bs[9], b.bs[9]),
                 h_form = dl(a.bs[10], b.bs[10]);
    kid(2, "host", "[CPU]", mv_host);
    kid(4, "pack+unpack", "[CPU]", h_pack);
    kid(4, "krylov", "[CPU]", h_kry);
    kid(4, "planEnum", "[CPU]", h_plan);
    kid(4, "ctorAlloc(upload)", "[CPU·IO]", h_alloc);
    kid(4, "ctorGroup", "[CPU]", h_grp);
    kid(4, "ctorForm", "[GPU]", h_form);
    kid(4, "(other)", "[CPU]", mv_host - h_pack - h_kry - h_plan - h_alloc - h_grp - h_form);
    // decimate [CPU] — density matrix + per-sector eigh
    row(0, "decimate", "[CPU]", dl(a.dec, b.dec), "");
    // grow [GPU·CPU·IO] — renormalization; sub-phases as children (gpu_proj's internals nested one
    // deeper), resource split echoed inline (device gemm+kern / transfer / host-prep)
    const double d_grow = dl(a.grow, b.grow);
    const double g_proj = dl(a.g_proj, b.g_proj), g_fq = dl(a.g_fq, b.g_fq),
                 g_fp = dl(a.g_fp, b.g_fp), g_con = dl(a.g_con, b.g_con);
    // De-pollute: the executor counters are global — subtract formPQ's captured share so
    // this row shows the GROW's own device/transfer time only.
    auto nz = [](double x) { return x > 0.0 ? x : 0.0; };
    const double gr_gpu = nz(dl(a.rg[1], b.rg[1]) + dl(a.rg[2], b.rg[2]) - f_gemm - f_kern),
                 gr_xfer = nz(dl(a.rg[0], b.rg[0]) + dl(a.rg[3], b.rg[3]) - f_h2d - f_d2h);
    split(sbuf, sizeof(sbuf), gr_gpu, gr_xfer, d_grow);
    {  // grow GEMM throughput appended to the resource split (rg[1] = the executor's gemm seconds)
        const double df = nz(dl(a.gwf, b.gwf) - f_fl), gs = nz(dl(a.rg[1], b.rg[1]) - f_gemm);
        if (gs > 0.05 && df > 0) {
            const std::size_t len = std::strlen(sbuf);
            std::snprintf(sbuf + len, sizeof(sbuf) - len, " · %.2f TFLOPS", df / 1e12 / gs);
        }
    }
    row(0, "grow", "[GPU·CPU·IO]", d_grow, sbuf);
    row(2, "gpu_proj (project)", "[GPU·CPU·IO]", g_proj, "");
    kid(4, "recipe", "[CPU]", dl(a.g_recipe, b.g_recipe));
    kid(4, "fap_exec", "[GPU·IO]", dl(a.g_fexec, b.g_fexec));
    kid(4, "fap_merge", "[CPU]", dl(a.g_fmerge, b.g_fmerge));
    kid(4, "fap_ctx", "[CPU]", dl(a.g_fctx, b.g_fctx));
    kid(4, "fap_unpack", "[CPU]", dl(a.g_funpack, b.g_funpack));
    kid(2, "gpu_formQ (comp Q)", "[GPU·CPU·IO]", g_fq);
    kid(2, "gpu_formP (comp P)", "[GPU·CPU·IO]", g_fp);
    kid(2, "construct (cpu path)", "[CPU]", g_con);
    kid(2, "(other)", "[CPU]", d_grow - g_proj - g_fq - g_fp - g_con);
    // predict [CPU] — White wavefunction transformation
    row(0, "predict", "[CPU]", dl(a.pred, b.pred), "");
    // ooc [IO] — disk save + load (async residual: the wait NOT hidden behind compute)
    const double d_os = dl(a.os, b.os), d_ol = dl(a.ol, b.ol);
    row(0, "ooc", "[IO]", d_os + d_ol, "");
    kid(2, "save", "[IO]", d_os); kid(2, "load", "[IO]", d_ol);
    if (deep) {  // profiling=3: grow host-prep breakdown + glibc arena fragmentation
        std::fprintf(stderr,
                     "        [debug] grow host-prep: staging-concat %.1f · out-split %.1f · sort %.1f · "
                     "op_dptr %.1f · ptr-build %.1f s\n",
                     dl(a.hp[1], b.hp[1]), dl(a.hp[6], b.hp[6]), dl(a.hp[2], b.hp[2]),
                     dl(a.hp[0], b.hp[0]), dl(a.hp[3], b.hp[3]));
#if defined(__GLIBC__)
        const struct mallinfo2 mi = mallinfo2();
        std::fprintf(stderr,
                     "        [debug] arena %.0f MB · mmap %.0f MB · in-use %.0f MB · retained %.0f MB\n",
                     mi.arena / 1048576.0, mi.hblkhd / 1048576.0, mi.uordblks / 1048576.0,
                     mi.fordblks / 1048576.0);
#endif
    }
    std::fflush(stderr);
}

}  // namespace dmrg
