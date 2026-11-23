// Central engine tuning configuration. Every knob lives here rather than in a scattered getenv()
// read, so one trivially-copyable struct fully determines the engine's plan/chunking
// decisions. This is a hard prerequisite for multi-process (MPI) runs: ranks whose environments
// differ would otherwise silently build different plans, and different chunk boundaries change
// the FP summation order — operators would become bit-divergent across ranks. An MPI driver
// broadcasts rank 0's RunOptions (which embeds this struct as plain bytes — no pointers, no
// strings) and every rank computes identical plans.
//
// Semantics: each field stores the raw override with a sentinel ("unset"); the consumer keeps
// its own default/adaptive resolution. from_env() fills the fields from the environment.
// This header is intentionally light (no engine types) so CUDA (.cu) and host (.cpp)
// translation units can both include it.
#pragma once

#include <cstddef> // std::size_t — the forming budget helper below
#include <string>
#include <vector>
namespace compop {

struct Config {
    // (The run's symmetry mode is not a tuning knob: it is RunOptions::sym — a property of the
    // problem, not of the engine's plan choices.)
    // --- Diagnostics ---------------------------------------------------------------------
    bool debug = false;      // COMPOP_DEBUG: warm-up sector-coverage lines + per-bond [PLAN]
                             // host-memory breakdown dumps
    int cd_device = -1;      // COMPOP_CD_DEVICE: distributed cre/des hydrate to the device region
                             // only (stub block pointers resolve through the GpuBondCtx chains; no
                             // foreign values ever enter host RAM — removes the cre/des share of the
                             // per-rank peak). -1 = auto (on whenever the cre/des distribution is
                             // active), 0 = kill switch (host hydration windows), 1 = force.
    bool rdm_verify = false; // COMPOP_RDM_VERIFY: evaluate every RDM element a second time
                             // through the per-element reference and report the largest
                             // deviation per bond (the grouped pass's correctness check; slow).
    int comm_skew = 0;       // COMPOP_COMM_SKEW: rendezvous before each blocking collective, so the
                             // ledger books the wait for the latest rank as skew instead of transfer.
    int crash_trace = -1;    // COMPOP_CRASH_TRACE: on a fatal signal report rank, phase and call
                             // stack before the default action. -1/1 = on, 0 = the launcher's report.
    long rdm_batch_mb = 0;   // COMPOP_RDM_BATCH_MB: device residual budget per batch of the
                             // grouped RDM sandwich (0 = auto: a quarter of the free memory, capped
                             // at 1 GB). Lower it to bound the footprint, raise it for fewer calls.
    int nan_check = 0;       // COMPOP_NAN_CHECK: after every device matvec, test σ for non-finite
                             // values and, on the first hit, scan Ψ, every operand (uploaded, formed,
                             // referenced in a resident region) and the U/V stages, report what holds
                             // the non-finite values (rank, family, formed/referenced, the GEMM that
                             // wrote them) and stop. The formed operator set is also scanned once per
                             // bond right after it is formed. Audit only — it reads every operand back.
    int poison_foreign = 0;  // COMPOP_POISON_FOREIGN (np>1): overwrite the values of
                             // foreign-owned stores with NaN after every grow — the distribution
                             // audit. A consumer that reads a foreign value poisons its result and
                             // the gates fail loudly, enumerating exactly the reads a distributed
                             // store must eliminate. Bit mask: 1 = cre/des, 2 = S, 3 = both. A
                             // family whose gates are poison-green is proven free of
                             // foreign-value reads — the precondition for actually dropping it.
    int cost_dump = 0;       // COMPOP_COST_DUMP: after every bond, append the matvec GEMM work of
                             // each of this rank's term keys (HTerm::cost_key, Σ over the bond's applies)
                             // to cost_r<rank>.tsv in the working directory — the input of an
                             // offline study of the term-to-rank map.
    int gemm_dump = 0;       // COMPOP_GEMM_DUMP: the sweep (counted from 1) whose matvec executors write
                             // their GEMM lists to gemm_s<sweep>_<f|b><bond>_r<rank>_<n>.gdump in the
                             // working directory, for compop_gemm_replay; COMPOP_GEMM_DUMP_BONDS and
                             // COMPOP_GEMM_DUMP_RANKS select bonds and ranks. 0 = off.
    bool net_probe = false;  // COMPOP_NET_PROBE: measure the machine's collective throughput
                             // (per-owner broadcasts vs allgather vs one big broadcast) before the
                             // first sweep and print an [net] report — the reference a measured
                             // exchange rate needs. Costs a few seconds and one scratch buffer.

    // --- Davidson eigensolver ------------------------------------------------------------
    int dav_maxdim = 40;        // COMPOP_DAV_MAXDIM: device-Davidson Krylov subspace cap.
                                // Also sizes the V/W VRAM reserve (2·maxdim·n doubles) the
                                // U/V budget subtracts. Floor of 8 applied at the consumer.
    bool host_davidson = false; // COMPOP_HOST_DAVIDSON: kill switch — force the host
                                // Davidson loop (device matvec per iteration, subspace on CPU)
    double dav_rtol = 1e-7;     // COMPOP_DAV_RTOL: residual-norm convergence threshold
                                // (host and device loops)
    double dav_rtol_warm = 0.0; // COMPOP_DAV_RTOL_WARM: looser rtol for the first
                                // dav_warm_sweeps sweeps (early sweeps refine the basis anyway —
                                // tight per-bond convergence there buys nothing but matvecs).
                                // 0 = off (every sweep uses dav_rtol).
    int dav_warm_sweeps = 0;    // COMPOP_DAV_WARM_SWEEPS: how many leading sweeps use
                                // dav_rtol_warm

    // --- Perturbative noise ----------------------------------------------------------------
    int noise_jitter = -1; // COMPOP_NOISE_JITTER: the guess jitter of a `noise` sweep. -1/1 = on
                           // (default), 0 = off: density enrichment only, block2's noise model.
                           // No effect on a sweep with noise 0.

    // --- Complementary-operator forming / matvec plan --------------------------------------
    long form_chunk_doubles = 0;    // COMPOP_FORM_CHUNK_DOUBLES: rolling forming-window budget
                                    // (doubles); <=0 = default (128 Mi doubles)
    int form_resident = -1;         // COMPOP_FORM_RESIDENT: -1 = adaptive VRAM fit,
                                    // 0 = force rolling, 1 = force resident
    long form_persist_doubles = -1; // COMPOP_FORM_PERSIST_DOUBLES: partial formed-residency budget
                                    // (doubles) in rolling mode; -1 = adaptive, 0 = disable
    bool no_compshell = false;      // COMPOP_NO_COMPSHELL: force the materialized host
                                    // comp-op build (GPU never forms) — A/B isolation knob
    long gpu_chunk_doubles = 0;     // COMPOP_GPU_CHUNK_DOUBLES: U/V chunk budget (doubles); <=0 =
                                    // adaptive. The explicit RunOptions.gpu_chunk_doubles
                                    // kwarg (set_chunk_budget) takes precedence over this.
    int plan_batch = 0;             // COMPOP_PLAN_BATCH: tps build batch size; <=0 = default
                                    // (32768). RunOptions.plan_batch takes precedence.
    int matvec_graph = -1;          // COMPOP_MATVEC_GRAPH: the device matvec issues each GEMM stage
                                    // of a chunk through a CUDA graph captured at the second apply
                                    // of a bond (same kernels, one launch instead of one host call
                                    // per batched GEMM). -1/1 = on, 0 = direct calls.
    // --- Device memory / chunk budgets -----------------------------------------------------
    int gpu_managed = -1;     // COMPOP_GPU_MANAGED: -1 = adaptive last-resort,
                              // 0 = force plain, 1 = force managed (unified) d_op
    int formpq_resident = -1; // COMPOP_FORMPQ_RESIDENT: on-demand P/Q forming output —
                              // -1 = adaptive VRAM fit, 0 = force host, 1 = force resident
    // COMPOP_OWNER_S_WEIGHT: matvec cost of one S key in opposite-spin pair terms, which the
    // balanced map offsets against the pairs of the blocks up to the middle (0 = S keys not counted).
    double owner_s_weight = 1.5;
    // COMPOP_S_SPLIT: split the matvec comp-S keys of a bond into parts by row sectors and place the
    // parts by cost: 0 = never, 1 = when the ranks outnumber the S keys of the bond, 2 = at every rank
    // count above one, -1 = 2 in SU(2) and 1 in U(1).
    int s_split = -1;
    // COMPOP_S_SPLIT_PARTS: with the split on, cut every comp-S key into at least this many parts
    // where its rows and the ranks allow (0 = by cost alone).
    int s_split_parts = 0;
    // COMPOP_DIST2D: the distribution of a run over its ranks: 0 = 1D (one map over all ranks),
    // 1 = 2D (the ranks as a grid of rows × columns, a row on one host).
    int dist2d = 0;
    // COMPOP_DIST2D_COLS: the columns of the 2D grid, P_c (0 = the ranks per host).
    int dist2d_cols = 0;
    // COMPOP_DIST2D_RANGES: the cut of the matvec by cells (dist2d = 2) over the columns: 0 = whole
    // sectors, 1 = a sector heavier than a column's share in row ranges, 2 = every sector of at
    // least P_c rows in P_c row ranges.
    int dist2d_ranges = 1;
    // COMPOP_DIST2D_COMPS: the completion of the device comp-S forming on a 2D grid of several
    // columns: 0 = the directed completion onto the hosts of the keys' consumers (as in 1D), 1 = by
    // columns (a reduce-scatter in every column and the row gather).
    int dist2d_comps = 0;
    // COMPOP_PQ_SCATTER: 1D completion of the P/Q forming: 0 = an all-reduce of every slab, 1 = a
    // reduce-scatter in equal chunks, each chunk's parts then sent to the outputs' owners (the column
    // path of the 2D grid at one column).
    int pq_scatter = 1;
    // COMPOP_S_INFLIGHT: slab completions the comp-S pipeline keeps in flight while forming the
    // next slab (2 = ping-pong). Deeper amortises rank-to-rank jitter in the forming at the cost of
    // one slab buffer per extra step. Bounded by gpu_region_max_inflight().
    int s_inflight = 2;
    long comps_slab_doubles = 0;     // COMPOP_COMPS_SLAB_DOUBLES: slab size (doubles) of the matvec comp-S
                                     // region — the unit of its completion collective. Separate
                                     // from the forming budget because it trades collective
                                     // bandwidth (bigger slabs = fewer, larger calls) against
                                     // device scratch only, while the forming budget also sizes
                                     // the P/Q output slab and the S/H merge's host buffer.
                                     // 0 = follow the forming budget.
    long wastack_chunk_doubles = 0;  // COMPOP_WASTACK_CHUNK_DOUBLES: per-group res-pool budget of the
                                     // W·Astack P/Q forming (doubles); <=0 = default (256 Mi)
    long grow_res_chunk_doubles = 0; // COMPOP_GROW_RES_CHUNK_DOUBLES: grow projection res-pool cap
                                     // (doubles); <=0 = default (256 Mi)
    long ab_stash_doubles = -1;      // COMPOP_AB_STASH_DOUBLES: resident A/B stash budget (doubles);
                                     // -1 = default (1 Gi doubles), 0 = disable the stash

    // --- P/Q storage mode ------------------------------------------------------------------
    // COMPOP_AB_OFFLOAD (tristate): host-offload of the A/B block stores. The grow spills the
    // freshly renormalized A/B to the pager's per-op file (background AbWriter) and keeps compact
    // diagonal stubs on the host; consumers use the device stash (fast path) or hydrate the
    // owned share back per bond (same bytes the OOC block load carried before the split).
    // −1 = auto (on whenever gpu && ooc && mode B — the offload is exact and bit-identical);
    // 0 = force off (kill switch); 1 = force on. The grown side's A/B live as stubs + device
    // stash + pager spill and never re-enter host RAM; the other half hydrates per bond.
    int ab_offload = -1;
    long ab_prefetch_bytes = -1;            // COMPOP_AB_PREFETCH_BYTES: under the A/B offload, read the next bond's
                                            // A/B spill into host memory while the bond before it runs. -1 auto (one
                                            // block's spill, at most half the host room the rank has left), 0 = off,
                                            // N = at most N bytes (the rest is read at the hydration).
    long form_cache_bytes = -1;             // COMPOP_FORM_CACHE_BYTES: pinned-host cache for the comp-op set
                                            // formed inside every apply (rolling residency). The set is a
                                            // pure function of the bond, so the first apply keeps a copy and
                                            // the later ones copy it back instead of re-forming. -1 auto
                                            // (a bounded default), 0 = off, N = byte budget. Chunks past the
                                            // budget re-form every apply.
    int prof_level_env = 0;                 // COMPOP_PROFILING: raise the profiling verbosity of a run that was
                                            // launched without the driver argument (0 = leave it to the caller).
    long stack_budget_doubles = 128L << 20; // COMPOP_STACK_BUDGET_DOUBLES: scratch of the comp-S
                                            // stack-GEMM former (weights, a gather piece and its
                                            // output; doubles); small values are the multi-piece
                                            // test lever.
    int stash_park = 1;                     // COMPOP_STASH_PARK: park the grow source (the device stash of the
                                            // block being grown) in pinned host memory while the Davidson runs,
                                            // when the bond's matvec reads nothing from it; 0 = keep it.
    int ab_release = 1;                     // COMPOP_AB_RELEASE: free the A/B region before the Davidson when
                                            // no operand of the bond's matvec lives there (the complementary
                                            // block's A/B once its P/Q are formed); 0 = keep it.
    long comps_residual_budget_doubles = 0; // COMPOP_COMPS_RESIDUAL_BUDGET_DOUBLES: doubles of sources without a
                                            // device copy that the comp-S forming makes resident per call, and
                                            // that one per-entry executor piece may upload; 0 = 2 GB resident
                                            // and a quarter of the free device memory per piece (small values:
                                            // the test lever for the piecewise path).
    int gpu_dense = -1;                     // COMPOP_GPU_DENSE: run the decimation's ρ build and the White
                                            // prediction as device GEMM batches. -1 auto = when a call carries at
                                            // least kGpuDenseMinFlop of GEMM work (below that the host is faster and
                                            // the small gates stay on the bit-stable host path); 1 = always (test
                                            // mode); 2 = always + host self-check with a [gpudense] report; 0 = host
                                            // only.
    int dav_reserve_dim = -1;               // COMPOP_DAV_RESERVE_DIM: how many Krylov vectors the plan
                                            // reserves VRAM for (the residency and U/V budgets). -1 auto =
                                            // the runtime's own hard minimum (kDavMinSubspace): reserving the
                                            // full dav_maxdim (40) at plan time would force the rolling window at
                                            // exactly the expensive bonds — the per-apply re-forming — while
                                            // the runtime clamps its subspace into the real leftover VRAM
                                            // anyway (and releases the cre/des region first when even the
                                            // minimum does not fit), so the working subspace self-scales with
                                            // the system instead of a tuned constant. N > 0 = reserve N;
                                            // 0 = reserve the full dav_maxdim.
    int gpu_eigh = -1;                      // COMPOP_GPU_EIGH: decimation eigensolves on the device. -1 auto =
                                            // sectors of dimension >= gpu_eigh_dim, one after the other on the
                                            // device beside the host eighs of the smaller ones (the two backends
                                            // rotate degenerate subspaces differently, so the threshold stays above
                                            // every local gate's sector size); 1 = force from dimension 64 up (the
                                            // A/B + test mode); 0 = host only.
    int gpu_eigh_dim = 256;                 // COMPOP_GPU_EIGH_DIM: the smallest sector dimension the automatic
                                            // mode solves on the device.
    int cd_release = -1;                    // COMPOP_CD_RELEASE: hand the solve window's cre/des region to the
                                            // Davidson -- the matvec ctor copies its few region-resolved stored
                                            // operands into d_op (D2D) and frees the region, so this bond's U/V,
                                            // rolling window and promotions allocate against the real card; the
                                            // grow re-hydrates its own side on entry (half the solve volume).
                                            // -1 auto: engage when the region is >= 1/8 of the card (exactly when
                                            // it decides whether the Davidson fits); 1 always, 0 never.
    int cd_stream = -1;                     // COMPOP_CD_STREAM: never hold the solve window's cre/des region as a
                                            // whole -- with a resident forming the matvec reads it once, slice by
                                            // slice, and the grow keeps only the cre its own pairs need. -1 auto:
                                            // when the region is >= 1/8 of the card; 1 always (several ranks), 0
                                            // never. A rolling forming falls back to the whole region.
    long cd_stream_slice = 256L << 20;      // COMPOP_CD_STREAM_SLICE: doubles per streamed slice
    int meas_ab_device = -1;                // COMPOP_MEAS_AB_DEVICE: the measurement sweep reads the A/B pairs
                                            // from the device window and B_ii from the grow stash, and hydrates
                                            // neither block on the host. -1 = auto (on), 0 = off.
    int device_mpi = -1;                    // COMPOP_DEVICE_MPI: pass CUDA device pointers straight into the
                                            // MPI collectives (needs a CUDA-aware MPI). -1 = auto-detect
                                            // (MPIX_Query_cuda_support), 0 = force host staging, 1 = force device
    bool s_device_reduce = false;           // COMPOP_S_DEVICE_REDUCE: force the matvec-S device-region
                                            // reduce without a device transport (host-staged allreduce —
                                            // test/CI knob). Normally auto: on when NCCL or CUDA-aware MPI
                                            // is up. Broadcast with the config — the flag selects between
                                            // two different collective sequences, so ranks must agree.

    int plan_strict = 0;      // COMPOP_PLAN_STRICT: 1 = a bond no mode fits stops the run at the sweep
                              // boundary (on the shapes the sweeps left), 0 = a warning
    double plan_safety = 1.0; // COMPOP_PLAN_SAFETY: the forecasts' figures are multiplied by this
    int plan_policy = 1;      // COMPOP_PLAN_POLICY: the device memory the decisions are made against: 1 = the
                              // run's capacity, measured once, and the bond forecast's resident sets; 0 = the
                              // baseline each component measures at its first call and the resident ledger

    // Every field from its environment variable COMPOP_<FIELD> (unset → the default above). The
    // engine itself only reads compop_cfg().
    static Config from_env();
};

// The descriptor of one Config field: its name (the tuning key; the environment variable is
// COMPOP_<NAME> in capitals), its type and its place in the struct. One table drives from_env,
// the Python `tuning` dict and the documentation check.
enum class ConfigType { Bool, Tristate, Int, Long, Double };
struct ConfigField {
    const char* name;
    ConfigType type;
    std::size_t offset;
};
const ConfigField* config_fields(std::size_t* count);
const ConfigField* config_field(const char* name); // nullptr when no field has this name
std::string config_env_name(const ConfigField& f);

// Environment variables the engine reads besides the Config fields (run options, scratch,
// diagnostics), so that the check below knows every COMPOP_* name.
const char* const* config_other_env(std::size_t* count);

// The COMPOP_* variables in the environment that name nothing the engine reads, and the DMRG_*
// variables (which do not configure it).
std::vector<std::string> config_unknown_env();
std::vector<std::string> config_legacy_env();

// The active configuration: during a run its context's (util/run_context.hpp), else the process's.
// run_dmrg publishes the run's configuration to the process at entry, so it stays active after the
// run; direct library calls (unit tests) that never enter the driver get a lazily-initialized
// from_env() default. compop_cfg_set writes the process's and the running run's.
const Config& compop_cfg();
void compop_cfg_set(const Config& c);

// Device transient budget (doubles) of the on-demand forming paths: the P/Q wastack's per-group
// res pool, the P/Q resident output slab and the comp-S region slab. Each of those regions grows
// with the external-pair count × M², so at production bond dimension none of them may be
// materialized whole — they are formed, cross-rank completed and consumed one budget-sized slab at
// a time. One output block is the irreducible floor. COMPOP_WASTACK_CHUNK_DOUBLES overrides.
inline std::size_t forming_budget_doubles(const Config& c) {
    return c.wastack_chunk_doubles > 0 ? static_cast<std::size_t>(c.wastack_chunk_doubles)
                                       : (std::size_t{256} << 20); // 2 GB
}

inline bool compop_meas_ab_device_mode() {
    return compop_cfg().meas_ab_device != 0;
}

} // namespace compop
