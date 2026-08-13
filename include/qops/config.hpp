// Central engine tuning configuration. Every knob that used to be a scattered getenv() read
// lives here, so one trivially-copyable struct fully determines the engine's plan/chunking
// decisions. This is a hard prerequisite for multi-process (MPI) runs: ranks whose environments
// differ would otherwise silently build DIFFERENT plans, and different chunk boundaries change
// the FP summation order — operators would become bit-divergent across ranks. An MPI driver
// broadcasts rank 0's QopsOptions (which embeds this struct as plain bytes — no pointers, no
// strings) and every rank computes identical plans.
//
// Semantics: each field stores the RAW override with a sentinel ("unset"); the consumer keeps
// its own default/adaptive resolution. from_env() reproduces the legacy env-var behaviour.
// This header is intentionally light (no engine types) so CUDA (.cu) and host (.cpp)
// translation units can both include it.
#pragma once

namespace dmrg {

struct QopsConfig {
    // --- Diagnostics ---------------------------------------------------------------------
    bool debug = false;      // DMRG_QOPS_DEBUG: warm-up sector-coverage lines + per-bond [PLAN]
                             // host-memory breakdown dumps
    bool gemm_prof = false;  // DMRG_GEMM_PROF: per-call prep/gemm/D2H split of gpu_batched_gemm
    int dist_stores = -1;  // DMRG_QOPS_DIST_STORES: distributed single-orbital/S stores — after a
                           // truncating GPU grow, a rank keeps full VALUES only for the
                           // (orbital, spin) entries it owns (qops_s_term_owner); foreign entries
                           // become structural stubs (keys, dims, diagonal — bs_to_stub). Every
                           // consumer is owner-aligned (gated by the poison audit), so nothing
                           // reads the dropped values; transient hydration covers the grow's
                           // cross-term window. Bit mask: 1 = cre/des, 2 = S; -1 = auto (all),
                           // 0 = kill switch (full replication as before).
    int cd_device = -1;  // DMRG_QOPS_CD_DEVICE: distributed cre/des hydrate to the DEVICE region
                         // only (stub block pointers resolve through the GpuBondCtx chains; no
                         // foreign values ever enter host RAM — removes the cre/des share of the
                         // per-rank peak). -1 = auto (on whenever the cre/des distribution is
                         // active), 0 = kill switch (host hydration windows as before), 1 = force.
    int poison_foreign = 0;  // DMRG_QOPS_POISON_FOREIGN (np>1): overwrite the VALUES of
                             // foreign-owned stores with NaN after every grow — the distribution
                             // audit. A consumer that reads a foreign value poisons its result and
                             // the gates fail loudly, enumerating exactly the reads a distributed
                             // store must eliminate. Bit mask: 1 = cre/des, 2 = S ("cd"/"s"/"all"
                             // accepted). A family whose gates are poison-green is PROVEN free of
                             // foreign-value reads — the precondition for actually dropping it.
    bool net_probe = false;  // DMRG_QOPS_NET_PROBE: measure the machine's collective throughput
                             // (per-owner broadcasts vs allgather vs one big broadcast) before the
                             // first sweep and print an [net] report — the reference a measured
                             // exchange rate needs. Costs a few seconds and one scratch buffer.

    // --- Davidson eigensolver ------------------------------------------------------------
    int dav_maxdim = 40;         // DMRG_QOPS_DAV_MAXDIM: device-Davidson Krylov subspace cap.
                                 // Also sizes the V/W VRAM reserve (2·maxdim·n doubles) the
                                 // U/V budget subtracts. Floor of 8 applied at the consumer.
    bool host_davidson = false;  // DMRG_QOPS_HOST_DAVIDSON: kill switch — force the host
                                 // Davidson loop (device matvec per iteration, subspace on CPU)
    double dav_rtol = 1e-7;      // DMRG_QOPS_DAV_RTOL: residual-norm convergence threshold
                                 // (host and device loops; the historic hard-coded 1e-7)
    double dav_rtol_warm = 0.0;  // DMRG_QOPS_DAV_RTOL_WARM: LOOSER rtol for the first
                                 // dav_warm_sweeps sweeps (early sweeps refine the basis anyway —
                                 // tight per-bond convergence there buys nothing but matvecs).
                                 // 0 = off (every sweep uses dav_rtol).
    int dav_warm_sweeps = 0;     // DMRG_QOPS_DAV_WARM_SWEEPS: how many leading sweeps use
                                 // dav_rtol_warm

    // --- Complementary-operator forming / matvec plan --------------------------------------
    long form_chunk_doubles = 0;     // DMRG_COMP_FORM_CHUNK: rolling forming-window budget
                                     // (doubles); <=0 = default (128 Mi doubles)
    int form_resident = -1;          // DMRG_COMP_FORM_RESIDENT: -1 = adaptive VRAM fit,
                                     // 0 = force rolling, 1 = force resident
    long form_persist_doubles = -1;  // DMRG_COMP_FORM_PERSIST: partial formed-residency budget
                                     // (doubles) in rolling mode; -1 = adaptive, 0 = disable
    bool no_compshell = false;       // DMRG_COMP_NO_COMPSHELL: force the materialized host
                                     // comp-op build (GPU never forms) — A/B isolation knob
    long gpu_chunk_doubles = 0;      // DMRG_COMP_GPU_CHUNK: U/V chunk budget (doubles); <=0 =
                                     // adaptive. The explicit QopsOptions.gpu_chunk_doubles
                                     // kwarg (set_chunk_budget) takes precedence over this.
    int plan_batch = 0;              // DMRG_COMP_PLAN_BATCH: tps build batch size; <=0 = default
                                     // (32768). QopsOptions.plan_batch takes precedence.
    int gemm_streams = -1;           // DMRG_COMP_GEMM_STREAMS: matvec batched-GEMM stages issue
                                     // their groups over concurrent CUDA streams (paper §2.3 —
                                     // one stream underfills the device at small batchCounts).
                                     // -1/1 = on (kill switch 0 = sequential default stream)

    // --- Device memory / chunk budgets -----------------------------------------------------
    int gpu_managed = -1;             // DMRG_QOPS_GPU_MANAGED: -1 = adaptive last-resort,
                                      // 0 = force plain, 1 = force managed (unified) d_op
    long gemm_chunk_doubles = 0;      // DMRG_GEMM_CHUNK: per-operand buffer cap of
                                      // gpu_batched_gemm (doubles); <=0 = default (32 Mi)
    long resident_chunk_doubles = 0;  // DMRG_RESIDENT_CHUNK: stage-1 P1 doubles budget of the
                                      // resident renorm batch; <=0 = default (8 Mi)
    int formpq_resident = -1;         // DMRG_FORMPQ_RESIDENT: on-demand P/Q forming output —
                                      // -1 = adaptive VRAM fit, 0 = force host, 1 = force resident
    long wastack_chunk_doubles = 0;   // DMRG_WASTACK_CHUNK: per-group res-pool budget of the
                                      // W·Astack P/Q forming (doubles); <=0 = default (256 Mi)
    long grow_res_chunk_doubles = 0;  // DMRG_GROW_RES_CHUNK: grow projection res-pool cap
                                      // (doubles); <=0 = default (256 Mi)
    long ab_stash_doubles = -1;       // DMRG_AB_STASH: resident A/B stash budget (doubles);
                                      // -1 = default (1 Gi doubles), 0 = disable the stash

    // --- P/Q storage mode ------------------------------------------------------------------
    // DMRG_QOPS_AB_OFFLOAD (tristate): host-offload of the A/B block stores. The grow spills the
    // freshly renormalized A/B to the pager's per-op file (background AbWriter) and keeps compact
    // diagonal STUBS on the host; consumers use the device stash (fast path) or hydrate the
    // owned share back per bond (same bytes the OOC block load carried before the split).
    // −1 = AUTO (ON whenever gpu && ooc && mode B — the offload is exact and bit-identical);
    // 0 = force OFF (kill switch); 1 = force ON. The grown side's A/B live as stubs + device
    // stash + pager spill and never re-enter host RAM; the other half hydrates per bond.
    int ab_offload = -1;
    int pq_stored = 0;  // DMRG_QOPS_PQ_STORED: 1 = mode A — the GPU grow also renormalizes the
                        // complementary P/Q RECURSIVELY (pair-local; stored/serialized like
                        // A/B; no per-bond forming and no forming communication — the many-node
                        // mode). 0 = mode B (default) — base-only storage, P/Q formed on demand
                        // at the consumer (smallest stores/disk). The CPU reference grow always
                        // carries P/Q (it is the recursion oracle). Broadcast with the config.

    // --- MPI ------------------------------------------------------------------------------
    int device_mpi = -1;  // DMRG_QOPS_DEVICE_MPI: pass CUDA device pointers straight into the
                          // MPI collectives (needs a CUDA-aware MPI). -1 = auto-detect
                          // (MPIX_Query_cuda_support), 0 = force host staging, 1 = force device
    bool s_device_reduce = false;  // DMRG_QOPS_S_DEVICE_REDUCE: force the matvec-S device-region
                                   // reduce without a device transport (host-staged allreduce —
                                   // test/CI knob). Normally auto: on when NCCL or CUDA-aware MPI
                                   // is up. Broadcast with the config — the flag selects between
                                   // two DIFFERENT collective sequences, so ranks must agree.

    // --- Out-of-core ----------------------------------------------------------------------
    bool async_ooc = false;  // DMRG_QOPS_ASYNC_OOC: async write-back + prefetch worker threads
                             // (default synchronous paging)

    // --- Measurements -----------------------------------------------------------------------
    int measure_sweep = -1;  // DMRG_QOPS_MEASURE_SWEEP: how the session evaluates observables on
                             // the retained MPS. -1/1 = MEASUREMENT SWEEP (default): one extra
                             // warm-started sweep re-solves each bond and measures the fresh
                             // two-site state against the current blocks — bases exactly
                             // consistent per bond (integer 1-RDM traces; the E_rec residual
                             // drops to the canonical-MPS level). 0 = legacy post-hoc WALK:
                             // transport Ψ through the STORED isometries (no re-optimization,
                             // cheaper, but one isometry chain is a half-sweep stale — the
                             // residual scales with ~1.5·DW). A/B diagnostic knob.

    // Read every knob from its environment variable (unset → the defaults above). This is the
    // single place environment variables are consulted; the engine itself only reads qops_cfg().
    static QopsConfig from_env();
};

// The process-wide active configuration. run_dmrg_qops publishes opts.cfg here at entry (before
// any consumer runs); direct library calls (unit tests) that never enter the driver get a
// lazily-initialized from_env() default. Set once per run from a single thread; read-only while
// the engine runs.
const QopsConfig& qops_cfg();
void qops_cfg_set(const QopsConfig& c);

}  // namespace dmrg
