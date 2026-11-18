// Profiling support for the sweep driver (run_dmrg): host-memory accounting helpers, the
// per-sweep accumulator/snapshot types and the summary printer. Pure observation — nothing here
// affects the computation. Private to src/compop (not installed).
#pragma once

#include <cstddef>
#include <limits>

#include "compop/algebra/dotblocks.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {

// --- Host-memory accounting: STORED doubles (block-sparse footprint) of the dominant host
// structures; ×8 = bytes. Answers whether the host footprint is per-bond (fh + Davidson
// subspace → OOC-friendly) or per-all-bonds (resident operators that OOC must page).

// Per-family stored doubles of a persistent renormalized block (OOC-paged across bonds).
// cd/S additionally split their STUB share (shell entries: compact diagonals of the foreign,
// distributed entries) from the owner-full remainder — under store distribution the full cd/S
// values scale as ~KM²/np (owner share) while only the stubs (~KM) and H are on every rank.
struct RbB {
    std::size_t cd = 0, A = 0, B = 0, P = 0, Q = 0, S = 0, H = 0;
    std::size_t cd_stub = 0, s_stub = 0;
    std::size_t total() const { return cd + A + B + P + Q + S + H; }
};
RbB renorm_doubles(const RenormBlock& X);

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

// Stored doubles of a DotBlockVec (Davidson-subspace footprint tracking).
std::size_t dbv_doubles(const DotBlockVec& v);

// --- Per-sweep timing ---------------------------------------------------------------------

// The driver's own cumulative phase accumulators (wall seconds since run start). The global
// profiling counters (cprof buckets, bsprof phases, GPU executor brackets, GEMM flops) are read
// directly by prof_take_snap.
// Per-sweep peak of the resident device buffers outside the executor pool (the [vram2] line's
// components) and the minimum free VRAM seen — the figures a projection to a larger system scales.
void sweep_vram2_note(const double mb[9]);
void sweep_vram2_report_and_reset();
// The memory ledger's device peaks per bond phase over the sweep (rank 0 prints), then a fresh
// start.
void sweep_ledger_phase_report();

// Arrival probe (profiling, several ranks): every rank times the steps between the prediction's
// share, the last collective all ranks leave together, and the next bond's P/Q forming vote, the
// first one they meet again. At the vote the steps are compared across the ranks: the sum over the
// bonds of (max − mean) per step is what the latest rank brings to the vote and the others wait for.
enum ArrivalStep { kArrSave = 0, kArrTrim, kArrPre, kArrStart, kArrBuild, kArrSteps };
void arrival_reset();
void arrival_mark(int step); // closes `step`: the time since the previous mark
void arrival_settle();       // collective: every rank calls it at the vote
void arrival_report_and_reset();

struct SweepTimers {
    double build = 0, mv = 0, decimate = 0, grow = 0, predict = 0;
    // Measurement-hook wall (the frozen sweep's per-bond RDM/observable evaluation) and its
    // hydration share — kept OUT of the grow row (see the driver) so it needs its own row, or
    // the hook's hours vanish from the tree and only show in the sweep wall.
    double measure = 0, meas_hyd = 0;
    // The on-demand P/Q forming runs inside gpu_resident_batched_gemm, whose device brackets are
    // GLOBAL — this captured share gives the formPQ row its own GPU/IO/CPU split, and the grow
    // row subtracts it (de-pollution). [h2d, gemm, kern, d2h, host-prep] + its GEMM flops.
    double fpq_rg[5] = {0, 0, 0, 0, 0}, fpq_flops = 0;
    // Same capture around build_comp (its only executor user is the comp-S device forming) —
    // the compS-form-gpu row's split + the grow row's second de-pollution term.
    double csf_rg[5] = {0, 0, 0, 0, 0}, csf_flops = 0;
    // Mode-B (P/Q never stored) accounting: the VIRTUAL doubles of every on-demand-formed block
    // P/Q store (this rank's share) — the bytes a stored-P/Q run would carry through every block
    // save/load instead. Feeds the per-sweep [pqform] price line (profiling>=2).
    double fpq_stored_doubles = 0;
    double ooc_save = 0, ooc_load = 0; // sync-OOC disk I/O (async runs report residual waits instead)
};

// Capture of every cumulative profiling accumulator at a point in time; the summary prints the
// DELTA between two snapshots, so each block shows only that sweep's (or the warm-up's) cost.
struct ProfSnap {
    double wall = 0, build = 0, mv = 0, dec = 0, grow = 0, pred = 0, os = 0, ol = 0;
    double meas = 0, msh = 0; // measurement hook total / its hydration share
    double bs[11] = {0}, rg[5] = {0}, hp[7] = {0};
    double mvf = 0, gwf = 0;       // cumulative FP64 GEMM flops: matvec (GpuExecutor) / grow (resident executor)
    double mvff[8] = {0};          // matvec flops by operand family (profiling >= 3)
    double fpq[5] = {0}, fpqf = 0; // formPQ's executor share of rg[] / gwf (grow de-pollution)
    double fpq_sd = 0;             // mode-B would-be-stored P/Q doubles (this rank; [pqform] line)
    double csf[5] = {0}, csff = 0; // comp-S forming's executor share (build_comp capture)
    double b_sys = 0, b_env = 0, b_cS = 0, b_cPQ = 0, b_asm = 0, b_fpq = 0, b_fp1 = 0;
    double b_csm = 0;                // build/compS-merge (MPI: complete the partial matvec-S facs across ranks)
    double fq_prep = 0, fq_cmp = 0;  // formPQ host internals (sources+outs+W+layout / MPI completion)
    double ab_load = 0, ab_up = 0;   // A/B spill read back per bond (spill → device) / its uploads
    double fq_wait = 0, fq_desc = 0; // formPQ: async-OOC save wait / wastack host descriptors+Wsub
    double g_hyd = 0;                // grow: distributed cre/des hydration windows (collective)
    double g_reh = 0;                // grow: cre/des region rebuilt after the solve released it
    double b_hyd = 0;                // per-bond solve-window cre/des hydration (device region)
    double cd_stream = 0;            // the streamed cre/des region's slices (inside the matvec setup)
    // Hydration sub-phases. The completion's wall time is only interpretable once the layout walk,
    // the region zeroing, the owner uploads, the arrival skew and the transfer are separated.
    double cd_lay = 0, cd_alloc = 0, cd_fill = 0, cd_red = 0, cd_tr = 0;
    double cd_wait = 0;
    double fq_zero = 0, fq_form = 0, fq_copy = 0;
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
    double mks[4] = {0, 0, 0, 0}; // matvec kern split [form|memsetU|memsetV|zeta]
    double mkc[4] = {0, 0, 0, 0}; // matvec kern counters [applies|chunks|form-launch|zeta-launch]
    double bc_bytes = 0;          // region-broadcast bytes / collectives posted (all callers)
    double bc_calls = 0;
    double b_csfg = 0;  // build/compS-form-gpu (MPI-GPU: device-form the matvec-S + region reduce)
    double csg_bsb = 0; // compS-form-gpu: the bs_block store walk
    double csg_rec = 0, csg_form = 0, csg_red = 0, csg_unp = 0;
    double csg_rdir =
        0; // the directed (per-host) variant of the region completion  // its sub-splits (recipe/form/reduce/unpack)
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
    double mv_dg = 0, mv_pb = 0;  // per-bond Ψ-sized collectives (diagonal completion, Ψ hand-off)

    double d_rho = 0, d_eig = 0, d_shr = 0, d_asm = 0; // decimate sub-splits (ρ/eigh/F3-share/assemble)
    double d_noi = 0; // decimate/noise — the perturbative-noise density mix (noisy sweeps only)
    double g_recipe = 0, g_fexec = 0, g_fmerge = 0, g_fctx = 0, g_funpack = 0; // gpu_proj internals
};

// Fill `s` from the timers + the global counters. ooc_save_wait/ooc_load_wait are the values to
// report as the "ooc" row (the async residual waits, or the sync-path timers).
void prof_take_snap(ProfSnap& s, const SweepTimers& t, double ooc_save_wait, double ooc_load_wait);

// Print one summary block (per-rank mem/VRAM + the per-phase timing tree) for the delta b − a.
// MUST be called on EVERY rank: it runs collectives (a per-rank memory gather + an aggregate-GPU
// throughput allreduce) and then prints on rank 0 only. ooc_scratch_mb is the caller's per-rank
// scratch size — summed across ranks inside (each rank pages its own share to its own scratch
// directory), so the printed figure is the run's TOTAL disk footprint. deep adds the
// profiling=3 diagnostics.
// dw (optional): the sweep's max discarded weight, printed next to the energy (NaN = no line —
// the warm-up has no wavefunction truncation). de (optional): the energy difference vs the
// previous sweep (NaN = no line — the first sweep and the warm-up have no predecessor).
// energy_note (optional): parenthesized qualifier printed after the energy — for a figure the
// reader must not take at face value, such as a resumed sweep's non-variational bond energies.
void prof_emit_summary(const char* label,
                       double energy,
                       const ProfSnap& a,
                       const ProfSnap& b,
                       double ooc_scratch_mb,
                       bool use_ooc,
                       bool deep,
                       double dw,
                       double de = std::numeric_limits<double>::quiet_NaN(),
                       const char* energy_note = nullptr);

// "# bond <sweep> fwd|bwd <b>" in the collective trace (COMPOP_COLL_TRACE), so a trace difference
// can be placed at its bond; sweep -1 marks a bond of a measurement pass. The memory report
// (memory/report.hpp) starts its record of the bond here.
void trace_bond_mark(int sweep, bool fwd, int b);

} // namespace compop
