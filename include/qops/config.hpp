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

#include <cstddef> // std::size_t — the forming budget helper below
namespace dmrg {

struct QopsConfig {
    // (The run's symmetry mode is NOT a tuning knob: it is QopsOptions::sym — a property of the
    // problem, not of the engine's plan choices.)
    // --- Diagnostics ---------------------------------------------------------------------
    bool debug = false;      // DMRG_QOPS_DEBUG: warm-up sector-coverage lines + per-bond [PLAN]
                             // host-memory breakdown dumps
    bool gemm_prof = false;  // DMRG_GEMM_PROF: per-call prep/gemm/D2H split of gpu_batched_gemm
    int dist_stores = -1;    // DMRG_QOPS_DIST_STORES: distributed single-orbital/S stores — after a
                             // truncating GPU grow, a rank keeps full VALUES only for the
                             // (orbital, spin) entries it owns (qops_s_term_owner); foreign entries
                             // become structural stubs (keys, dims, diagonal — bs_to_stub). Every
                             // consumer is owner-aligned (gated by the poison audit), so nothing
                             // reads the dropped values; transient hydration covers the grow's
                             // cross-term window. Bit mask: 1 = cre/des, 2 = S; -1 = auto (all),
                             // 0 = kill switch (full replication as before).
    int cd_device = -1;      // DMRG_QOPS_CD_DEVICE: distributed cre/des hydrate to the DEVICE region
                             // only (stub block pointers resolve through the GpuBondCtx chains; no
                             // foreign values ever enter host RAM — removes the cre/des share of the
                             // per-rank peak). -1 = auto (on whenever the cre/des distribution is
                             // active), 0 = kill switch (host hydration windows as before), 1 = force.
    bool rdm_verify = false; // DMRG_QOPS_RDM_VERIFY: evaluate every RDM element a second time
                             // through the per-element reference and report the largest
                             // deviation per bond (the grouped pass's correctness check; slow).
    int comm_skew = 0;       // DMRG_QOPS_COMM_SKEW: rendezvous before each blocking collective, so the
                             // ledger books the wait for the latest rank as skew instead of transfer.
    int crash_trace = -1;    // DMRG_QOPS_CRASH_TRACE: on a fatal signal report rank, phase and call
                             // stack before the default action. -1/1 = on, 0 = the launcher's report.
    long rdm_batch_mb = 0;   // DMRG_QOPS_RDM_BATCH_MB: device residual budget per batch of the
                             // grouped RDM sandwich (0 = auto: a quarter of the free memory, capped
                             // at 1 GB). Lower it to bound the footprint, raise it for fewer calls.
    int rdm_device = -1;     // DMRG_QOPS_RDM_DEVICE: run the grouped RDM sandwich on the GPU (the
                             // wavefunction resident per bond, the operators referenced in their
                             // device regions, the small traces as one reduction). -1 = auto (on with
                             // CUDA), 0 = kill switch (the host evaluator, which is the reference).
    int nan_check = 0;       // DMRG_QOPS_NAN_CHECK: after every device matvec, test σ for non-finite
                             // values and, on the first hit, scan Ψ, every operand (uploaded, formed,
                             // referenced in a resident region) and the U/V stages, report what holds
                             // the non-finite values (rank, family, formed/referenced, the GEMM that
                             // wrote them) and stop. The formed operator set is also scanned once per
                             // bond right after it is formed. Audit only — it reads every operand back.
    int poison_foreign = 0;  // DMRG_QOPS_POISON_FOREIGN (np>1): overwrite the VALUES of
                             // foreign-owned stores with NaN after every grow — the distribution
                             // audit. A consumer that reads a foreign value poisons its result and
                             // the gates fail loudly, enumerating exactly the reads a distributed
                             // store must eliminate. Bit mask: 1 = cre/des, 2 = S ("cd"/"s"/"all"
                             // accepted). A family whose gates are poison-green is PROVEN free of
                             // foreign-value reads — the precondition for actually dropping it.
    int cost_dump = 0;       // DMRG_QOPS_COST_DUMP: after every bond, append the matvec GEMM work of
                             // each of this rank's term keys (Quad::key, Σ over the bond's applies)
                             // to cost_r<rank>.tsv in the working directory — the input of an
                             // offline study of the term-to-rank map.
    bool net_probe = false;  // DMRG_QOPS_NET_PROBE: measure the machine's collective throughput
                             // (per-owner broadcasts vs allgather vs one big broadcast) before the
                             // first sweep and print an [net] report — the reference a measured
                             // exchange rate needs. Costs a few seconds and one scratch buffer.

    // --- Davidson eigensolver ------------------------------------------------------------
    int dav_maxdim = 40;        // DMRG_QOPS_DAV_MAXDIM: device-Davidson Krylov subspace cap.
                                // Also sizes the V/W VRAM reserve (2·maxdim·n doubles) the
                                // U/V budget subtracts. Floor of 8 applied at the consumer.
    bool host_davidson = false; // DMRG_QOPS_HOST_DAVIDSON: kill switch — force the host
                                // Davidson loop (device matvec per iteration, subspace on CPU)
    double dav_rtol = 1e-7;     // DMRG_QOPS_DAV_RTOL: residual-norm convergence threshold
                                // (host and device loops; the historic hard-coded 1e-7)
    double dav_rtol_warm = 0.0; // DMRG_QOPS_DAV_RTOL_WARM: LOOSER rtol for the first
                                // dav_warm_sweeps sweeps (early sweeps refine the basis anyway —
                                // tight per-bond convergence there buys nothing but matvecs).
                                // 0 = off (every sweep uses dav_rtol).
    int dav_warm_sweeps = 0;    // DMRG_QOPS_DAV_WARM_SWEEPS: how many leading sweeps use
                                // dav_rtol_warm

    // --- Perturbative noise ----------------------------------------------------------------
    int noise_jitter = -1; // DMRG_NOISE_JITTER: the guess jitter of a `noise` sweep. -1/1 = on
                           // (default), 0 = off: density enrichment only, block2's noise model.
                           // No effect on a sweep with noise 0.

    // --- Complementary-operator forming / matvec plan --------------------------------------
    long form_chunk_doubles = 0;    // DMRG_COMP_FORM_CHUNK: rolling forming-window budget
                                    // (doubles); <=0 = default (128 Mi doubles)
    int form_resident = -1;         // DMRG_COMP_FORM_RESIDENT: -1 = adaptive VRAM fit,
                                    // 0 = force rolling, 1 = force resident
    long form_persist_doubles = -1; // DMRG_COMP_FORM_PERSIST: partial formed-residency budget
                                    // (doubles) in rolling mode; -1 = adaptive, 0 = disable
    bool no_compshell = false;      // DMRG_COMP_NO_COMPSHELL: force the materialized host
                                    // comp-op build (GPU never forms) — A/B isolation knob
    long gpu_chunk_doubles = 0;     // DMRG_COMP_GPU_CHUNK: U/V chunk budget (doubles); <=0 =
                                    // adaptive. The explicit QopsOptions.gpu_chunk_doubles
                                    // kwarg (set_chunk_budget) takes precedence over this.
    int plan_batch = 0;             // DMRG_COMP_PLAN_BATCH: tps build batch size; <=0 = default
                                    // (32768). QopsOptions.plan_batch takes precedence.
    int gemm_streams = -1;          // DMRG_COMP_GEMM_STREAMS: matvec batched-GEMM stages issue
                                    // their groups over concurrent CUDA streams (paper §2.3 —
                                    // one stream underfills the device at small batchCounts).
                                    // -1/1 = on (kill switch 0 = sequential default stream)

    // --- Device memory / chunk budgets -----------------------------------------------------
    int gpu_managed = -1;            // DMRG_QOPS_GPU_MANAGED: -1 = adaptive last-resort,
                                     // 0 = force plain, 1 = force managed (unified) d_op
    long gemm_chunk_doubles = 0;     // DMRG_GEMM_CHUNK: per-operand buffer cap of
                                     // gpu_batched_gemm (doubles); <=0 = default (32 Mi)
    long resident_chunk_doubles = 0; // DMRG_RESIDENT_CHUNK: stage-1 P1 doubles budget of the
                                     // resident renorm batch; <=0 = default (8 Mi)
    int formpq_resident = -1;        // DMRG_FORMPQ_RESIDENT: on-demand P/Q forming output —
                                     // -1 = adaptive VRAM fit, 0 = force host, 1 = force resident
    // DMRG_QOPS_OWNER_MAP: the spin-orbital pair map that distributes the terms, the P/Q forming and
    // the A/B stores (qops_owner_map_setup). 1 = balanced on every left and right block, 0 = round
    // robin over the pair index.
    int owner_map = 1;
    // DMRG_QOPS_OWNER_S_WEIGHT: matvec cost of one S key in opposite-spin pair terms, which the
    // balanced map offsets against the pairs of the blocks up to the middle (0 = S keys not counted).
    double owner_s_weight = 1.5;
    // DMRG_QOPS_NODE_COMM_SPLIT: derive the per-host device communicator from the global one
    // (default) instead of creating it from its own unique id. Off restores the independent
    // communicator, which costs the global collectives some of their channels and buffers.
    int node_comm_split = 1;
    // DMRG_QOPS_S_INFLIGHT: slab completions the comp-S pipeline keeps in flight while forming the
    // next slab (2 = ping-pong). Deeper amortises rank-to-rank jitter in the forming at the cost of
    // one slab buffer per extra step. Bounded by gpu_region_max_inflight().
    int s_inflight = 2;
    // DMRG_QOPS_S_SERIALIZE: end each comp-S slab completion right after issuing it, so it never
    // overlaps the forming. A diagnostic: if the collective is faster this way, the overlap was
    // starving it rather than hiding it.
    int s_serialize = 0;
    // DMRG_QOPS_CD_ASYNC: issue the cre/des hydration collective at the top of the bond and wait
    // for it only where the region is first read (the comp-S forming), so it runs beside the P/Q
    // forming instead of holding the bond.
    int cd_async = 1;
    // DMRG_QOPS_RED_PRIORITY: create the region collectives' lane at the device's greatest stream
    // priority (1, default) or at the default priority (0). Priority protects a collective that
    // overlaps bandwidth-saturating forming; it can also starve the stream-0 work it overlaps.
    int red_priority = 1;
    long comps_slab_doubles = 0;     // DMRG_COMPS_SLAB: slab size (doubles) of the matvec comp-S
                                     // region — the unit of its completion collective. Separate
                                     // from the forming budget because it trades collective
                                     // BANDWIDTH (bigger slabs = fewer, larger calls) against
                                     // device scratch only, while the forming budget also sizes
                                     // the P/Q output slab and the S/H merge's host buffer.
                                     // 0 = follow the forming budget.
    long wastack_chunk_doubles = 0;  // DMRG_WASTACK_CHUNK: per-group res-pool budget of the
                                     // W·Astack P/Q forming (doubles); <=0 = default (256 Mi)
    long grow_res_chunk_doubles = 0; // DMRG_GROW_RES_CHUNK: grow projection res-pool cap
                                     // (doubles); <=0 = default (256 Mi)
    long ab_stash_doubles = -1;      // DMRG_AB_STASH: resident A/B stash budget (doubles);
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
    int cd_des_transposed = -1;             // DMRG_QOPS_CD_DES_T: the hydrated cre/des device region stores
                                            // only cre and resolves each des block as its TRANSPOSE (des =
                                            // creᵀ exactly), halving the per-bond ~4·K·M² region — the
                                            // largest device allocation that does not shrink with the rank
                                            // count, and the one that decides whether a K/M combination fits
                                            // at all. -1 = auto (on), 0 = materialize des as before.
    long form_cache_bytes = -1;             // DMRG_QOPS_FORM_CACHE: pinned-host cache for the comp-op set
                                            // formed inside every apply (rolling residency). The set is a
                                            // pure function of the bond, so the first apply keeps a copy and
                                            // the later ones copy it back instead of re-forming. -1 auto
                                            // (a bounded default), 0 = off, N = byte budget. Chunks past the
                                            // budget re-form as before.
    int s_complete = 1;                     // DMRG_QOPS_S_COMPLETE: how the comp-S region is completed across
                                            // ranks. 0 = one all-reduce per slab (every rank ends up with the
                                            // whole slab); 1 = slabs grouped by the OWNER'S HOST and completed
                                            // with a directed reduce to that host's leader plus a node-local
                                            // broadcast — half the wire volume, and the second hop stays on the
                                            // host's own links; 2 = alternate per bond, so one run measures both.
    int prof_level_env = 0;                 // DMRG_QOPS_PROF: raise the profiling verbosity of a run that was
                                            // launched without the driver argument (0 = leave it to the caller).
    long stack_budget_doubles = 128L << 20; // DMRG_QOPS_STACK_BUDGET: gather piece of the comp-S
                                            // stack-GEMM former (doubles); small values are
                                            // the multi-piece test lever.
    long su2_grow_batch = 50000;            // DMRG_QOPS_SU2_GROW_BATCH: recipe contributions per batch of the
                                            // spin-adapted device grow's complementary S (it scales as
                                            // externals × pairs of the block — the grow's dominant host
                                            // transient at large K); 0 = the whole recipe in one pass.
    int stash_park = 1;                     // DMRG_QOPS_STASH_PARK: park the grow source (the device stash of the
                                            // block being grown) in pinned host memory while the Davidson runs,
                                            // when the bond's matvec reads nothing from it; 0 = keep it.
    int ab_release = 1;                     // DMRG_QOPS_AB_RELEASE: free the A/B region before the Davidson when
                                            // no operand of the bond's matvec lives there (the complementary
                                            // block's A/B once its P/Q are formed); 0 = keep it.
    int dot_comp = 1;                       // DMRG_QOPS_DOT_COMP: couple the complementary block to its dot
                                            // through the block's P/Q of the dot's pairs (no normal pair
                                            // operator of that block in the matvec); 0 = through every
                                            // pair's A/B of the block.
    long compS_residual_budget = 0;         // DMRG_QOPS_COMPS_RESIDUAL_BUDGET: doubles of sources without a
                                            // device copy that the comp-S forming makes resident per call, and
                                            // that one per-entry executor piece may upload; 0 = 2 GB resident
                                            // and a quarter of the free device memory per piece (small values:
                                            // the test lever for the piecewise path).
    int su2_form_stack = 1;                 // DMRG_QOPS_SU2_FORM_STACK: the spin-adapted device forming of the
                                            // complementary factors as stacked GEMMs (one per factor class and
                                            // sector pair) where the stack is large enough, per-entry reductions
                                            // below; 2 = every stack as a GEMM (test mode); 0 = the per-entry
                                            // forming of the recipe, one reduction per (shell block, source
                                            // block) — the reference path.
    int gpu_dense = -1;                     // DMRG_QOPS_GPU_DENSE: run the decimation's ρ build and the White
                                            // prediction as device GEMM batches. -1 auto = when a call carries at
                                            // least kGpuDenseMinFlop of GEMM work (below that the host is faster and
                                            // the small gates stay on the bit-stable host path); 1 = always (test
                                            // mode); 2 = always + host self-check with a [gpudense] report; 0 = host
                                            // only.
    int sh_device = -1;                     // DMRG_QOPS_SH_DEVICE: complete the grow's projected S/H on the device
                                            // (rank-uniform slab regions + device allreduce; only this rank's owned S
                                            // keys and the replicated H come to the host, foreign S keys become
                                            // structural stubs) instead of downloading every partial and merging on
                                            // the host. -1/1 = on (multi-rank), 0 = host merge as before.
    int s_stackgemm = -1;                   // DMRG_QOPS_S_STACKGEMM: execute the fat comp-S contributions as
                                            // stack-GEMMs over the resident-region operator stacks instead of
    // per-contribution gather-reduce kernels. -1/1 = on, 0 = per-contribution kernels,
    // 2 = self-check (form both per slab, compare, keep the GEMM result).
    int dav_reserve_dim = -1;          // DMRG_QOPS_DAV_RESERVE_DIM: how many Krylov vectors the PLAN
                                       // reserves VRAM for (the residency and U/V budgets). -1 auto =
                                       // the runtime's own hard minimum (kDavMinSubspace): reserving the
                                       // full dav_maxdim (40) at plan time forced the rolling window at
                                       // exactly the expensive bonds — the per-apply re-forming — while
                                       // the runtime clamps its subspace into the REAL leftover VRAM
                                       // anyway (and releases the cre/des region first when even the
                                       // minimum does not fit), so the working subspace self-scales with
                                       // the system instead of a tuned constant. N > 0 = reserve N;
                                       // 0 = reserve the full dav_maxdim as before.
    int mv_overlap = 0;                // DMRG_QOPS_MV_OVERLAP: overlap the matvec's per-chunk zeta reduction
                                       // and memsets with the NEXT chunk's GEMMs (U/V ping-pong halves, the
                                       // reduction on its own stream, chunk order preserved -- bit-identical).
                                       // The plan halves the U/V chunk budget so the pair keeps the
                                       // single-buffer footprint. DEFAULT OFF: on a saturated device the
                                       // hidden kernels re-appear as GEMM slowdown (the work is conserved)
                                       // plus collective arrival skew; it wins only where the GEMMs leave
                                       // the device idle. 1 = on, 0/-1 = off.
    int gpu_eigh = -1;                 // DMRG_QOPS_GPU_EIGH: decimation eigensolves on the device. -1 auto =
                                       // sectors of dimension >= 1024 (the regime where cusolver clearly beats
                                       // the threaded host dsyevd, and no local gate reaches it -- the two
                                       // backends rotate degenerate subspaces differently, so flipping one
                                       // moves energies in the last digits); 1 = force from dimension 64 up
                                       // (the A/B + test mode); 0 = host only.
    int cd_release = -1;               // DMRG_QOPS_CD_RELEASE: hand the solve window's cre/des region to the
                                       // Davidson -- the matvec ctor copies its few region-resolved stored
                                       // operands into d_op (D2D) and frees the region, so this bond's U/V,
                                       // rolling window and promotions allocate against the real card; the
                                       // grow re-hydrates its own side on entry (half the solve volume).
                                       // -1 auto: engage when the region is >= 1/8 of the card (exactly when
                                       // it decides whether the Davidson fits); 1 always, 0 never.
    int cd_stream = -1;                // DMRG_QOPS_CD_STREAM: never hold the solve window's cre/des region as a
                                       // whole -- with a resident forming the matvec reads it once, slice by
                                       // slice, and the grow keeps only the cre its own pairs need. -1 auto:
                                       // when the region is >= 1/8 of the card; 1 always (several ranks), 0
                                       // never. A rolling forming falls back to the whole region.
    long cd_stream_slice = 256L << 20; // DMRG_QOPS_CD_STREAM_SLICE: doubles per streamed slice
    int ab_device = -1;                // DMRG_QOPS_AB_DEVICE: hydrate the frozen solve block's owned A/B
                                       // disk->device instead of disk->host (A/B host-offload + cd device
                                       // mode). The host store keeps its stubs: the hydration transient
                                       // leaves the host peak, and the per-call forming/matvec source
                                       // uploads collapse into one pinned stream per bond. -1 = auto (on),
                                       // 0 = host windows as before.
    int meas_ab_device = -1;           // DMRG_QOPS_MEAS_AB_DEVICE: the measurement sweep reads the A/B pairs
                                       // from the device window and B_ii from the grow stash, and hydrates
                                       // neither block on the host. -1 = auto (on), 0 = off.
    int pq_stored = 0;                 // DMRG_QOPS_PQ_STORED: 1 = mode A — the GPU grow also renormalizes the
                                       // complementary P/Q RECURSIVELY (pair-local; stored/serialized like
                                       // A/B; no per-bond forming and no forming communication — the many-node
                                       // mode). 0 = mode B (default) — base-only storage, P/Q formed on demand
                                       // at the consumer (smallest stores/disk). The CPU reference grow always
                                       // carries P/Q (it is the recursion oracle). Broadcast with the config.

    // --- MPI ------------------------------------------------------------------------------
    int device_mpi = -1;          // DMRG_QOPS_DEVICE_MPI: pass CUDA device pointers straight into the
                                  // MPI collectives (needs a CUDA-aware MPI). -1 = auto-detect
                                  // (MPIX_Query_cuda_support), 0 = force host staging, 1 = force device
    bool s_device_reduce = false; // DMRG_QOPS_S_DEVICE_REDUCE: force the matvec-S device-region
                                  // reduce without a device transport (host-staged allreduce —
                                  // test/CI knob). Normally auto: on when NCCL or CUDA-aware MPI
                                  // is up. Broadcast with the config — the flag selects between
                                  // two DIFFERENT collective sequences, so ranks must agree.

    // --- Out-of-core ----------------------------------------------------------------------
    bool async_ooc = false; // DMRG_QOPS_ASYNC_OOC: async write-back + prefetch worker threads
                            // (default synchronous paging)

    // --- Measurements -----------------------------------------------------------------------
    int measure_sweep = -1; // DMRG_QOPS_MEASURE_SWEEP: how the session evaluates observables on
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

// Device transient budget (doubles) of the on-demand forming paths: the P/Q wastack's per-group
// res pool, the P/Q resident output slab and the comp-S region slab. Each of those regions grows
// with the external-pair count × M², so at production bond dimension none of them may be
// materialized whole — they are formed, cross-rank completed and consumed one budget-sized slab at
// a time. One output block is the irreducible floor. DMRG_WASTACK_CHUNK overrides.
// Resolved: does the hydrated cre/des region store cre only (des resolved as its transpose)?
inline bool qops_cd_des_transposed() {
    return qops_cfg().cd_des_transposed != 0;
}
inline bool qops_ab_device_mode() {
    return qops_cfg().ab_device != 0;
}
inline bool qops_meas_ab_device_mode() {
    return qops_cfg().meas_ab_device != 0;
}

inline std::size_t qops_forming_budget_doubles() {
    return qops_cfg().wastack_chunk_doubles > 0 ? static_cast<std::size_t>(qops_cfg().wastack_chunk_doubles)
                                                : (std::size_t{256} << 20); // 2 GB
}

// Slab size of the matvec comp-S region (DMRG_COMPS_SLAB, doubles; falls back to the forming
// budget). Its completion collective is the largest single cost of a distributed sweep and the
// achievable rate depends strongly on the call size — measured at np=64 over 16 nodes, ~2 GB calls
// ran ~16 GB/s while ~0.6 GB calls ran ~5 GB/s. This knob varies that granularity WITHOUT changing
// the P/Q output slab (device residency) or the S/H merge buffer (host).
inline std::size_t qops_comps_slab_doubles() {
    return qops_cfg().comps_slab_doubles > 0 ? static_cast<std::size_t>(qops_cfg().comps_slab_doubles)
                                             : qops_forming_budget_doubles();
}

} // namespace dmrg
