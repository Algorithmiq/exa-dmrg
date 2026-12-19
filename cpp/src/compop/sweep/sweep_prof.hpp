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

// Profiling support for the sweep driver (run_dmrg): host-memory accounting helpers, the
// per-sweep accumulator/snapshot types and the summary printer. Pure observation — nothing here
// affects the computation. Private to cpp/src/compop (not installed).
#pragma once

#include <cstddef>
#include <limits>

#include "compop/algebra/dotblocks.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/core/state_block.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/util/profiler.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

// --- Host-memory accounting: stored doubles (block-sparse footprint) of the dominant host
// structures; ×8 = bytes. Answers whether the host footprint is per-bond (fh + Davidson
// subspace → OOC-friendly) or per-all-bonds (resident operators that OOC must page).

// Per-family stored doubles of a persistent renormalized block (OOC-paged across bonds).
// cd/S additionally split their stub share (shell entries: compact diagonals of the foreign,
// distributed entries) from the owner-full remainder — under store distribution the full cd/S
// values scale as ~KM²/np (owner share) while only the stubs (~KM) and H are on every rank.
struct RbB {
    std::size_t cd = 0, A = 0, B = 0, P = 0, Q = 0, S = 0, H = 0;
    std::size_t cd_stub = 0, s_stub = 0;
    std::size_t total() const { return cd + A + B + P + Q + S + H; }
};
RbB renorm_doubles(const RenormBlock& X);
// Raises the sweep's block-store peaks `pk` to the split of a bond's two blocks L and R.
void store_peaks_note(StorePeaks& pk, const RenormBlock& L, const RenormBlock& R);

// Stored doubles of one dot-extended operator (16 block-sparse dot-blocks + factors).
std::size_t dotop_doubles(const DotOp& o);

// Stored doubles of a whole SysDotOps/EnvDotOps set (they share field names → one template).
template <class DotOps>
std::size_t dotops_doubles(const DotOps& s) {
    std::size_t n = dotop_doubles(s.H);
    for (const auto& kv : s.cre)
        n += dotop_doubles(kv.second);
    for (const auto& kv : s.S)
        n += dotop_doubles(kv.second);
    for (const auto& kv : s.A)
        n += dotop_doubles(kv.second);
    for (const auto& kv : s.B)
        n += dotop_doubles(kv.second);
    for (const auto& kv : s.P)
        n += dotop_doubles(kv.second);
    for (const auto& kv : s.Q)
        n += dotop_doubles(kv.second);
    return n;
}

// Stored doubles of a DotBlockVec (Davidson-subspace footprint tracking), and of every root of a
// StateBlock.
std::size_t dbv_doubles(const DotBlockVec& v);
std::size_t sb_doubles(const StateBlock& s);

// --- Per-sweep timing ---------------------------------------------------------------------

// The figures below live in the run's profiler (util/profiler.hpp).
// Per-sweep peak of the resident device buffers outside the executor pool (the [vram2] line's
// components) and the minimum free VRAM seen — the figures a projection to a larger system scales.
void sweep_vram2_note(const RunContext& ctx, const double mb[9]);
void sweep_vram2_report_and_reset(const RunContext& ctx);
// The memory ledger's device peaks per bond phase over the sweep (rank 0 prints), then a fresh
// start.
void sweep_ledger_phase_report(const RunContext& ctx);

// Arrival probe (profiling, several ranks): every rank times the steps between the prediction's
// share, the last collective all ranks leave together, and the next bond's P/Q forming vote, the
// first one they meet again. At the vote the steps are compared across the ranks: the sum over the
// bonds of (max − mean) per step is what the latest rank brings to the vote and the others wait for.
void arrival_reset(const RunContext& ctx);
void arrival_mark(const RunContext& ctx, int step); // closes `step`: the time since the previous mark
void arrival_settle(const RunContext& ctx);         // collective: every rank calls it at the vote
void arrival_report_and_reset(const RunContext& ctx);

// Solve probe (profiling, several ranks): every rank times the steps of each bond solve (the
// SolveStep list); the sweep summary gathers them and prints, as `[solve]`, the latest rank's
// excess over the mean per step, the σ reduce wait per rank and how much of it the spread of the
// apply times explains.
void solve_probe_begin(const RunContext& ctx);
void solve_probe_end(const RunContext& ctx);

// Capture of every cumulative profiling accumulator at a point in time; the summary prints the
// delta between two snapshots, so each block shows only that sweep's (or the warm-up's) cost.
struct ProfSnap {
    double wall = 0, build = 0, mv = 0, dec = 0, grow = 0, pred = 0, os = 0, ol = 0;
    double meas = 0, msh = 0; // measurement hook total / its hydration share
    double bs[kBsPhases] = {0}, rg[5] = {0}, hp[7] = {0};
    double mvf = 0, gwf = 0;            // cumulative FP64 GEMM flops: matvec (GpuExecutor) / grow (resident executor)
    double mvff[8] = {0};               // matvec flops by operand family (profiling >= 3)
    double mvup = 0;                    // cumulative matvec operand upload (bytes)
    double mvc[4] = {0};                // gpu_comp_counts
    double mvb_max = 0, mvb_mean = 0;   // SweepTimers::mv_bond_max / mv_bond_mean
    double ccut_max = 0, ccut_mean = 0; // SweepTimers::cell_cut_max / cell_cut_mean
    double cwalk = 0;                   // SweepTimers::cell_walk
    double fpq[5] = {0}, fpqf = 0;      // formPQ's executor share of rg[] / gwf (grow de-pollution)
    double fpq_sd = 0;                  // mode-B would-be-stored P/Q doubles (this rank; [pqform] line)
    double csf[5] = {0}, csff = 0;      // comp-S forming's executor share (build_comp capture)
    double b_sys = 0, b_env = 0, b_cS = 0, b_cPQ = 0, b_asm = 0, b_fpq = 0, b_fp1 = 0;
    double b_csm = 0;                // build/compS-merge (MPI: complete the partial matvec-S facs across ranks)
    double fq_prep = 0, fq_cmp = 0;  // formPQ host internals (sources+outs+W+layout / MPI completion)
    double ab_load = 0, ab_up = 0;   // A/B spill read back per bond (spill → device) / its uploads
    double ab_wait = 0;              // the wait for the A/B spill read ahead
    double fq_wait = 0, fq_desc = 0; // formPQ: async-OOC save wait / wastack host descriptors+Wsub
    double g_hyd = 0;                // grow: distributed cre/des hydration windows (collective)
    double g_reh = 0;                // grow: cre/des region rebuilt after the solve released it
    double b_hyd = 0;                // per-bond solve-window cre/des hydration (device region)
    double cd_stream = 0;            // the streamed cre/des region's slices (inside the matvec setup)
    double g_unpark = 0;             // grow: the parked stash back on the device
    double g_spill = 0;              // grow: the A/B moved out to the spill
    double g_submit = 0;             // grow: the wait for the spill writer
    // The matvec constructor's operand resolution, upload, region release and buffers.
    double mc_res = 0, mc_up = 0, mc_rel = 0, mc_buf = 0;
    double mc_sch = 0, mc_red = 0, mc_ptr = 0, mc_til = 0; // ctorGroup: schedule, descriptors, pointers, tiles
    double mc_tup = 0;                                     // the tile programs' upload
    double mc_tmax = 0, mc_tsum = 0; // the tile build's longest task per bond, and all its tasks (CPU seconds)
    double mc_pfill = 0, mc_pgroup = 0, mc_pup = 0; // pre-sum descriptors: entries, groups, allocation + upload
    // planEnum: the expander's tables and the operand census, the expansion, placement, write and forming; the
    // device estimate of the plan
    double mp_prep = 0, mp_census = 0, mp_async = 0, mp_expand = 0, mp_place = 0, mp_write = 0, mp_form = 0, mv_est = 0;
    double mp_ffirst = 0, mp_ftable = 0,
           mp_fwrite = 0;            // forming: the sources' first use, the operand table, the entries
    double mp_umax = 0, mp_usum = 0; // the expansion's longest unit per bond, and all its units (CPU seconds)
    double mv_rel = 0;               // the plan's build arrays and the host operands released after the executor
    double b_sload = 0, b_srows = 0; // the S split: the ranks' loads, the S keys' rows
    // Hydration sub-phases. The completion's wall time is only interpretable once the layout walk,
    // the region zeroing, the owner uploads, the arrival skew and the transfer are separated.
    double cd_lay = 0, cd_alloc = 0, cd_fill = 0, cd_red = 0, cd_tr = 0;
    double cd_wait = 0;
    double fq_zero = 0, fq_form = 0, fq_copy = 0, fq_fw = 0, fq_fu = 0, fq_fs = 0, fq_fg = 0, fq_groups = 0;
    double fq_vote = 0; // the resident-decision vote: the first blocking collective of the bond  // formPQ slab
                        // zeroing, per-slab forming call, owned-segment copy  // the asynchronous hydration's
                        // completion, waited for ahead of the build
    // comp-S arrival skew: per-slab issue-time spread across ranks (wall clock) and the spread of
    // the forming seconds — what each slab collective waits for beyond its wire time.
    double csg_skew = 0, csg_fimb = 0, csg_floss = 0;
    double csw[4] = {0, 0, 0, 0}; // comp-S forming work by source class (comps_form_work)
    double fq_zalloc = 0;         // formPQ slab-zero: the scratch (re)allocation share
    double formed_pk = 0;         // largest per-bond formed operator set (bytes) — streaming numerator
    double ks[4] = {0, 0, 0, 0};  // exec-kern split [zero|gather|reduce|accumulate]
    double mks[2] = {0, 0};       // matvec kern split [form|zeta]
    double mkc[4] = {0, 0, 0, 0}; // matvec kern counters [applies|chunks|form-launch|zeta-launch]
    double bc_bytes = 0;          // region-broadcast bytes / collectives posted (all callers)
    double bc_calls = 0;
    double b_csfg = 0;  // build/compS-form-gpu (MPI-GPU: device-form the matvec-S + region reduce)
    double b_split = 0; // build/compS-split: the S split, the comp-S forming inside it included
    double b_su2t = 0;  // build/su2-terms: the SU(2) terms, the S split inside them included
    double csg_bsb = 0; // compS-form-gpu: the bs_block store walk
    double csg_rec = 0, csg_form = 0, csg_red = 0, csg_unp = 0;
    double csg_rec_build = 0, csg_plan = 0; // the recipe's contributions; the stack former's host planning
    double csg_rdir =
        0; // the directed (per-host) variant of the region completion  // its sub-splits (recipe/form/reduce/unpack)
    // The column path of a grid: the column completion and the row exchanges of the source slices
    // and of the completed pieces.
    double csg_cmp = 0, csg_rowx = 0, csg_rowg = 0, csg_pack = 0, csg_alloc = 0;
    // The column path of the P/Q forming: the row gather of the sources' weights, the row exchange
    // of the source slices (and its packing), the row gather of the completed pieces, the buffers.
    double fq_rows = 0, fq_rowx = 0, fq_pack = 0, fq_rowg = 0, fq_alloc = 0;
    // The P/Q forming's output shells (with the download of the Q diagonals).
    double fq_shells = 0;
    double fq_ctx = 0, fq_trim = 0; // the P/Q forming's source upload and scratch release
    // The GEMMs of the column paths (P/Q 0, comp-S 1): device seconds, Gflop, G(m·n), calls.
    double col_gemm[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    // The fill of the completed forming regions (profiling ≥ 2), per family P, Q, S, in GB: the
    // layout, its nonzero blocks, the sector pairs (S: slot classes) with a nonzero block, the ones
    // with a source block (P/Q).
    double fill[3][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    // The forming's own device phases (deep level only — they need syncs) and the volume they
    // moved: gather / piece GEMM / scatter / weight upload / region zero / executor residual,
    // then pieces, gather segments, doubles gathered, entries left to the executor, residual calls.
    double csg_f[6] = {0, 0, 0, 0, 0, 0};
    double csg_c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    double cs_rec = 0, cs_red = 0, cq_rec = 0, cq_red = 0;      // forming sub-splits (recipe / reduce)
    double g_proj = 0, g_fq = 0, g_fp = 0, g_con = 0, g_sh = 0; // g_sh: grow S/H rank-merge (MPI)
    double sh_pk = 0, sh_xf = 0, sh_un = 0;                     // flat-merge split (pack/transport/unpack — reduceSH)
    double sh_sy = 0, sh_uni = 0, sh_pad = 0;                   // merge rendezvous / union-fallback / key-union pad
    double mv_sig = 0, mv_kb = 0; // the distributed Davidson's per-iteration device collectives
    double mv_dg = 0;             // the per-bond Ψ-sized collective (diagonal completion)
    double mv_diag = 0;           // the Davidson diagonal on the host

    double d_rho = 0, d_eig = 0, d_shr = 0, d_asm = 0; // decimate sub-splits (ρ/eigh/share/assemble)
    double d_noi = 0; // decimate/noise — the perturbative-noise density mix (noisy sweeps only)
    double p_plan = 0, p_form = 0, p_run = 0, p_shr = 0; // predict sub-splits (plan/queue/device run/share)
    double p_part = 0, p_iso = 0;                        // the per-root parts whole, the isometry fetch
    double g_recipe = 0, g_fexec = 0, g_fmerge = 0, g_fctx = 0, g_funpack = 0, g_fm_ops = 0, g_fm_alloc = 0,
           g_fm_fill = 0, g_fams = 0; // gpu_proj internals
    // gpu_proj: the host plan, the S/H completion (issue + wait, unpack) and the A/B stream
    double g_plan1 = 0, g_shred = 0, g_shunp = 0, g_abstr = 0;
    // gpu_proj: releasing the matvec pool, the S/H layout, the plan list, the A/B stash allocation
    double g_relmv = 0, g_shset = 0, g_flat = 0, g_abal = 0;
    // the grow outside the projection: the forecast, the source's release, taking the projected
    // operators, registering and distributing the stores, closing the windows
    double g_fcast = 0, g_free = 0, g_take = 0, g_fin = 0, g_loc = 0;
    double gff[7] = {0, 0, 0, 0, 0, 0, 0}; // grow projection GEMM flops by family (grow_family_flops)
    double mv_guess = 0, mv_vec = 0;       // the solve's guess canonicalization / Davidson vector transfers
};

// Fill `s` from the timers + the global counters. ooc_save_wait/ooc_load_wait are the values to
// report as the "ooc" row (the async residual waits, or the sync-path timers).
void prof_take_snap(ProfSnap& s, const SweepTimers& t, double ooc_save_wait, double ooc_load_wait);

// Print one summary block (per-rank mem/VRAM + the per-phase timing tree) for the delta b − a.
// Must be called on every rank: it runs collectives (a per-rank memory gather + an aggregate-GPU
// throughput allreduce) and then prints on rank 0 only. ooc_scratch_mb is the caller's per-rank
// scratch size — summed across ranks inside (each rank pages its own share to its own scratch
// directory), so the printed figure is the run's total disk footprint. The profiler's deep level
// adds the profiling=3 diagnostics.
// dw (optional): the sweep's max discarded weight, printed next to the energy (NaN = no line —
// the warm-up has no wavefunction truncation). de (optional): the energy difference vs the
// previous sweep (NaN = no line — the first sweep and the warm-up have no predecessor).
// energy_note (optional): parenthesized qualifier printed after the energy — for a figure the
// reader must not take at face value, such as a resumed sweep's non-variational bond energies.
void prof_emit_summary(const RunContext& ctx,
                       const char* label,
                       double energy,
                       const ProfSnap& a,
                       const ProfSnap& b,
                       double ooc_scratch_mb,
                       bool use_ooc,
                       double dw,
                       double de = std::numeric_limits<double>::quiet_NaN(),
                       const char* energy_note = nullptr);

// "# bond <sweep> fwd|bwd <b>" in the collective trace (COMPOP_COLL_TRACE), so a trace difference
// can be placed at its bond; sweep -1 marks a bond of a measurement pass. The memory report
// (memory/report.hpp) starts its record of the bond here.
void trace_bond_mark(int sweep, bool fwd, int b);

} // namespace compop
