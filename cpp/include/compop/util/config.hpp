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

// The engine's tuning settings as one plain struct (no pointers, no strings), so rank 0's copy can
// be broadcast and every rank builds the same plans. A field holds the raw setting with a sentinel
// for unset; the consumer resolves the default. from_env() reads the fields from the environment.
// No engine types, so device and host sources can include it.
#pragma once

#include <cstddef> // std::size_t — the forming budget helper below
#include <string>
#include <vector>
namespace compop {

struct Config {
    // (The run's symmetry mode is not a tuning knob: it is RunOptions::sym — a property of the
    // problem, not of the engine's plan choices.)
    // --- Diagnostics ---------------------------------------------------------------------
    // COMPOP_DEBUG: print the debug lines (warm-up sector coverage, the plan's host memory per bond, bond energies, the
    // Davidson iterations of bond 0, the operator identity check).
    bool debug = false;
    // COMPOP_CD_DEVICE: hydrate a bond's distributed cre/des into a device region instead of host memory. -1 = on when
    // cre/des are distributed, 0 = host hydration, 1 = on.
    int cd_device = -1;
    // COMPOP_RDM_VERIFY: evaluate every RDM element a second time through the per-element reference and report the
    // largest deviation per bond (the grouped pass's correctness check; slow).
    bool rdm_verify = false;
    // COMPOP_COMM_SKEW: rendezvous before each blocking collective, so the ledger books the wait for the latest rank as
    // skew instead of transfer.
    int comm_skew = 0;
    // COMPOP_CRASH_TRACE: on a fatal signal report rank, phase and call stack before the default action. -1/1 = on, 0 =
    // the launcher's report.
    int crash_trace = -1;
    // COMPOP_RDM_BATCH_MB: device residual budget per batch of the grouped RDM sandwich (0 = auto: a quarter of the
    // free memory, capped at 1 GB). Lower it to bound the footprint, raise it for fewer calls.
    long rdm_batch_mb = 0;
    // COMPOP_NAN_CHECK: after every device matvec, test σ for non-finite values and, on the first hit, scan Ψ, every
    // operand (uploaded, formed, referenced in a resident region) and the U/V stages, report what holds the non-finite
    // values (rank, family, formed/referenced, the GEMM that wrote them) and stop. The formed operator set is also
    // scanned once per bond right after it is formed. Audit only — it reads every operand back.
    int nan_check = 0;
    // COMPOP_POISON_FOREIGN: above one rank, overwrite the values of the stores this rank does not own with NaN after
    // every grow, so that a read of a foreign value shows as NaN. Bit mask: 1 = cre/des, 2 = S, 3 = both, 0 = off.
    // Diagnostic.
    int poison_foreign = 0;
    // COMPOP_COST_DUMP: after every bond, append the matvec GEMM work of each of this rank's term keys
    // (HTerm::cost_key, Σ over the bond's applies) to cost_r<rank>.tsv in the working directory — the input of an
    // offline study of the term-to-rank map.
    int cost_dump = 0;
    // COMPOP_GEMM_DUMP: the sweep (counted from 1) whose matvec executors write their GEMM lists to
    // gemm_s<sweep>_<f|b><bond>_r<rank>_<n>.gdump in the working directory, the input of compop_gemm_replay.
    // COMPOP_GEMM_DUMP_BONDS and COMPOP_GEMM_DUMP_RANKS select bonds and ranks. 0 = off.
    int gemm_dump = 0;
    // COMPOP_NET_PROBE: before the first sweep, time a device all-reduce and a device broadcast of 1, 16 and 256 MiB
    // over the ranks and print an [net] report. Needs a device and more than one rank.
    bool net_probe = false;

    // --- Davidson eigensolver ------------------------------------------------------------
    // COMPOP_DAV_MAXDIM: the largest Davidson subspace, in vectors; at least the solver's minimum (8, or 3 per root).
    int dav_maxdim = 40;
    // COMPOP_HOST_DAVIDSON: keep the Davidson subspace in host memory; the matvec still runs on the device.
    bool host_davidson = false;
    // COMPOP_DAV_RTOL: residual-norm convergence threshold (host and device loops)
    double dav_rtol = 1e-6;
    // COMPOP_DAV_RTOL_WARM: looser rtol for the first dav_warm_sweeps sweeps (early sweeps refine the basis anyway —
    // tight per-bond convergence there buys nothing but matvecs). 0 = off (every sweep uses dav_rtol).
    double dav_rtol_warm = 0.0;
    // COMPOP_DAV_WARM_SWEEPS: how many leading sweeps use dav_rtol_warm
    int dav_warm_sweeps = 0;

    // --- Perturbative noise ----------------------------------------------------------------
    // COMPOP_NOISE_JITTER: the guess jitter of a `noise` sweep. -1/1 = on (default), 0 = off: density enrichment only,
    // block2's noise model. No effect on a sweep with noise 0.
    int noise_jitter = -1;

    // --- Complementary-operator forming / matvec plan --------------------------------------
    // COMPOP_FORM_CHUNK_DOUBLES: rolling forming-window budget (doubles); <=0 = default (128 Mi doubles)
    long form_chunk_doubles = 0;
    // COMPOP_FORM_RESIDENT: -1 = adaptive VRAM fit, 0 = force rolling, 1 = force resident
    int form_resident = -1;
    // COMPOP_FORM_PERSIST_DOUBLES: partial formed-residency budget (doubles) in rolling mode; -1 = adaptive, 0 =
    // disable
    long form_persist_doubles = -1;
    // COMPOP_NO_COMPSHELL: build the complementary operators on the host and upload them instead of forming them on the
    // device. A test switch.
    bool no_compshell = false;
    // COMPOP_GPU_CHUNK_DOUBLES: U/V chunk budget (doubles); <=0 = adaptive. The explicit RunOptions.gpu_chunk_doubles
    // kwarg (set_chunk_budget) takes precedence over this.
    long gpu_chunk_doubles = 0;
    // COMPOP_PLAN_BATCH: plan units per batch of the plan compiler; <= 0 = 32768. RunOptions.plan_batch takes
    // precedence.
    int plan_batch = 0;
    // COMPOP_MATVEC_GRAPH: the device matvec launches each GEMM stage of a chunk as a CUDA graph captured once per bond
    // (the same kernels, one launch instead of one host call per batched GEMM). -1/1 = on, 0 = direct calls.
    int matvec_graph = -1;
    // COMPOP_MV_WINDOWS: above one rank (U(1), q-group order, the device Davidson) the matvec runs in
    // output windows of whole q-groups: each window's input is all-gathered and its σ reduce-scattered
    // beside the GEMMs of the next window, and the Davidson holds no whole-length vector (1); 2 = the same at one rank
    // too (its collectives are copies); 0 = the whole input gathered and the whole partial σ reduce-scattered per
    // apply.
    int mv_windows = 1;
    // COMPOP_MV_WINDOW_DOUBLES: with mv_windows, the most σ doubles of one output window (a longer q-group
    // is a window of its own); 0 = an eighth of the two-site vector, at least 2^20 doubles.
    long mv_window_doubles = 0;
    // COMPOP_MV_WINDOW_LEAN: with mv_windows, 1 = the lean pipeline: the input windows share slots by
    // their live steps and the σ windows alternate between two buffers, so a rank waits each window
    // for the reduction two windows back on every rank; 0 = every window its own input slot and σ
    // place, all inputs gathered at the start of an apply and one wait for the other ranks per apply.
    int mv_window_lean = 0;
    // COMPOP_MV_WINDOW_CTAS: with mv_windows and NCCL, the most CTAs (SMs) of a collective the windowed
    // matvec runs beside its GEMMs, on a communicator of its own split from the run's; 0 = the run's
    // communicator, its CTAs not limited.
    int mv_window_ctas = 2;
    // --- Device memory / chunk budgets -----------------------------------------------------
    // COMPOP_GPU_MANAGED: -1 = adaptive last-resort, 0 = force plain, 1 = force managed (unified) d_op
    int gpu_managed = -1;
    // COMPOP_FORMPQ_RESIDENT: on-demand P/Q forming output — -1 = adaptive VRAM fit, 0 = force host, 1 = force resident
    int formpq_resident = -1;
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
    // 1 = 2D (the ranks as a grid of rows × columns, a row on one host), 2 = 2D with the matvec by
    // cells. The 2D grid is for U(1) runs.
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
    // COMPOP_PSI_QGROUP: the block order of the packed two-site vector (U(1)): 1 = q-group-major (the
    // blocks of one sys dot-extended label contiguous, the labels in (N, 2Sz) order), 0 = the canonical
    // order (per dot pair, then the sector pairs). The order changes the sums of the Davidson, so the
    // energies move in the last digits.
    int psi_qgroup = 1;
    // COMPOP_PSI_DIST: above one rank (U(1)), the two-site vector stays distributed after the solve: the
    // Davidson hands out this rank's row slices, a regroup sends every q-group to the rank that
    // decimates it, the prediction sends its output blocks to the next bond's owners and every rank
    // saves its own part of the warm start. The chain-end bonds stay whole. 0 = the whole vector on
    // every rank after each solve.
    int psi_dist = 1;
    // COMPOP_PSI_SPLIT: with psi_dist, the parts are the pieces of the q-groups of one contracted dot
    // state (c2 when the sys side is decimated, c1 for the env side), balanced by size over the ranks,
    // and the density pieces add on the sector owners (1); 0 = whole q-groups on the ranks that
    // decimate their sectors.
    int psi_split = 1;
    // COMPOP_DEC_GATHER: above one rank the decimation shares the sector owners' eigenvalues and kept
    // eigenvectors by an all-gather of each owner's part (1) instead of a sum of zero-padded buffers
    // over the ranks (0), half the volume.
    int dec_gather = 1;
    // COMPOP_CKPT_PARALLEL: above one rank the checkpoint's site files are written by all ranks, each a
    // share of the sites, when every rank sees the save's directory (1); 0 = rank 0 writes them all.
    int ckpt_parallel = 1;
    // COMPOP_ISO_ASYNC: out of core, the isometry of each grown block is written to the scratch in the
    // background (1) instead of before the bond goes on (0).
    int iso_async = 1;
    // COMPOP_PSI_GATHER_SHARE: a consumer that needs the whole distributed two-site vector on every
    // rank (the perturbative noise, the measurement visit) gathers it when it takes at most this share
    // of the host memory per rank; above, the run stops with an error naming the consumer.
    double psi_gather_share = 0.25;
    // COMPOP_PQ_SCATTER: 1D completion of the P/Q forming: 0 = an all-reduce of every slab, 1 = a
    // reduce-scatter in equal chunks, each chunk's parts then sent to the outputs' owners (the column
    // path of the 2D grid at one column).
    int pq_scatter = 1;
    // COMPOP_PQ_ROUND_DOUBLES: the source slices (doubles sent and received per rank, as bounded by the plan) that
    // one row exchange of the P/Q forming by columns carries: the slices of as many consecutive slabs as fit, so the
    // columns run their slabs between two exchanges without waiting for each other. -1 = half the forming slab budget,
    // 0 = one slab per exchange.
    long pq_round_doubles = -1;
    // COMPOP_PQ_CELLS_CUT: the cut of the P/Q forming by columns under the matvec by cells. 0 = the matvec's cut (a
    // column forms the rows it applies), 1 = by the forming volume of the rows, so that every column completes about
    // the same volume; each completed slab's rows then go within the row to the columns that apply them.
    int pq_cells_cut = 0;
    // COMPOP_PQ_WEIGHTS_DEVICE: the weights of the P/Q forming by columns gathered on the device from the row's
    // weight rows, uploaded once per forming group; 0 = built on the host and uploaded for every slab.
    int pq_weights_device = 1;
    // COMPOP_PQ_PACK_DEVICE: the source slices of the P/Q (and comp-S) forming by columns packed by one copy kernel
    // when every source is on the device; 0 = through the general resident executor.
    int pq_pack_device = 1;
    // COMPOP_S_INFLIGHT: slab completions the comp-S pipeline keeps in flight while forming the
    // next slab (2 = ping-pong). Deeper amortises rank-to-rank jitter in the forming at the cost of
    // one slab buffer per extra step. Bounded by gpu_region_max_inflight().
    int s_inflight = 2;
    // COMPOP_COMPS_SLAB_DOUBLES: doubles per slab of the matvec's complementary S region, the unit of its completion
    // collective. 0 = the forming budget (wastack_chunk_doubles).
    long comps_slab_doubles = 0;
    // COMPOP_WASTACK_CHUNK_DOUBLES: per-group res-pool budget of the W·Astack P/Q forming (doubles); <=0 = default (256
    // Mi)
    long wastack_chunk_doubles = 0;
    // COMPOP_GROW_RES_CHUNK_DOUBLES: grow projection res-pool cap (doubles); <=0 = default (256 Mi)
    long grow_res_chunk_doubles = 0;
    // COMPOP_GROW_S_MV: above one rank in U(1), the grow projects the complementary S of the grown block from the
    // matvec's completed S' of that half (kept through the solve on the ranks that hold it) instead of forming and
    // completing it again. 1 = on, 0 = off, 2 = off with a check: the run takes the old path and compares the kept S'
    // and its projection with the grow's ([grow-s-check] lines).
    int grow_s_mv = 1;
    // COMPOP_AB_STASH_DOUBLES: budget of the resident A/B stash, in doubles. -1 = 1 Gi doubles, or no limit but the
    // device with the A/B offload; 0 = no stash.
    long ab_stash_doubles = -1;

    // --- Residency, regions and device paths --------------------------------------------------
    // COMPOP_AB_OFFLOAD: keep the A/B stores off the host. The grow writes the renormalized A/B to
    // the pager's file and keeps diagonal stubs on the host; a consumer reads them from the device
    // stash or loads the owned share per bond. 0 = off; any other value = on when the run uses the
    // device and out-of-core storage, in either symmetry.
    int ab_offload = -1;
    // COMPOP_AB_SPILL_FP32: with the A/B offload, write the spilled A/B values as float and widen them to double when
    // they are read back. Halves the spill on disk; the operators keep float precision (about 7 digits). 0 = off.
    int ab_spill_fp32 = 0;
    // COMPOP_AB_PREFETCH_BYTES: with the A/B offload, read the next bond's A/B spill into host memory while the bond
    // before it runs. -1 = one block's spill, at most half the host memory the rank has left, 0 = off, N = at most N
    // bytes (the rest is read at the hydration).
    long ab_prefetch_bytes = -1;
    // COMPOP_FORM_CACHE_BYTES: host cache of the complementary operators that a rolling plan forms inside every apply.
    // The set is a function of the bond, so the first apply keeps a copy and the later ones copy it back instead of
    // forming it again. -1 = an eighth of this rank's share of the host's memory (8 GiB when it cannot be read), 0 =
    // off, N = bytes. Chunks past the budget are formed in every apply.
    long form_cache_bytes = -1;
    // COMPOP_PROFILING: raise the profiling verbosity of a run that was launched without the driver argument (0 = leave
    // it to the caller).
    int prof_level_env = 0;
    // COMPOP_STACK_BUDGET_DOUBLES: scratch of the comp-S stack-GEMM former (weights, a gather piece and its output;
    // doubles); small values are the multi-piece test lever.
    long stack_budget_doubles = 128L << 20;
    // COMPOP_HOST_BY_SLOT: the host matvec runs one task per U/V slot (row tiles of the heavy ones) instead of one
    // parallel loop per colour. 0 = the colour loops.
    int host_by_slot = 1;
    // COMPOP_STASH_PARK: move the grow source (the device stash of the block being grown) to host memory while the
    // Davidson runs, when the bond's matvec reads nothing from it. 0 = keep it on the device.
    int stash_park = 1;
    // COMPOP_AB_RELEASE: free the A/B region before the Davidson when no operand of the bond's matvec lives there (the
    // complementary block's A/B once its P/Q are formed); 0 = keep it.
    int ab_release = 1;
    // COMPOP_COMPS_RESIDUAL_BUDGET_DOUBLES: doubles of sources without a device copy that the comp-S forming makes
    // resident per call, and that one per-entry executor piece may upload; 0 = 2 GB resident and a quarter of the free
    // device memory per piece (small values: the test lever for the piecewise path).
    long comps_residual_budget_doubles = 0;
    // COMPOP_GPU_DENSE: run the density-matrix build of the decimation and the White prediction as device GEMM batches.
    // -1 = when a call carries at least kGpuDenseMinFlop of GEMM work, 1 = always, 2 = always and compare with the host
    // result ([gpudense] line), 0 = host.
    int gpu_dense = -1;
    // COMPOP_DAV_RESERVE_DIM: the number of Davidson vectors the bond plan reserves device memory for. -1 = the
    // solver's minimum (kDavMinSubspace); the solver then fits its subspace to the memory left. N > 0 = N vectors, 0 =
    // dav_maxdim.
    int dav_reserve_dim = -1;
    // COMPOP_GPU_EIGH: eigensolves of the decimation on the device. -1 = sectors of dimension gpu_eigh_dim and
    // above, 1 = from dimension 64, 0 = host. Host and device return different bases of a degenerate subspace, so the
    // choice moves energies in the last digits.
    int gpu_eigh = -1;
    // COMPOP_GPU_EIGH_DIM: the smallest sector dimension that gpu_eigh = -1 solves on the device.
    int gpu_eigh_dim = 256;
    // COMPOP_CD_RELEASE: free the cre/des region of a bond before its Davidson. The matvec executor first copies the
    // operands it reads from the region into its operator buffer; the grow fills the region again for its own side. -1
    // = when the region is at least 1/8 of the device memory or the bond plan asks for it, 1 = always, 0 = never.
    int cd_release = -1;
    // COMPOP_CD_STREAM: never hold the solve window's cre/des region as a whole -- with a resident forming the matvec
    // reads it once, slice by slice, and the grow keeps only the cre its own pairs need. -1 auto: when the region is >=
    // 1/8 of the card; 1 always (several ranks), 0 never. A rolling forming falls back to the whole region.
    int cd_stream = -1;
    // COMPOP_CD_STREAM_SLICE: doubles per streamed slice
    long cd_stream_slice = 256L << 20;
    // COMPOP_CD_GATHER: the streamed cre/des region reaches each rank as the cre operators it reads: those
    // more than a quarter of the ranks read by an all-gather, the others from their owners. 0 = every slice is the
    // whole cre union of both blocks, completed by an all-reduce.
    int cd_gather = 1;
    // COMPOP_CD_WINDOWS: with cd_gather under the matvec by cells, the complementary block's cre operators that the
    // forming reads reach each column only in the rows and columns of its cells (about 2/P_c of them), all-gathered in
    // the column; 0 = whole on every rank.
    int cd_windows = 1;
    // COMPOP_MEAS_AB_DEVICE: the measurement sweep reads the A/B pairs from the device window and B_ii from the grow
    // stash, and hydrates neither block on the host. -1 = auto (on), 0 = off.
    int meas_ab_device = -1;
    // COMPOP_DEVICE_MPI: pass CUDA device pointers straight into the MPI collectives (needs a CUDA-aware MPI). -1 =
    // auto-detect (MPIX_Query_cuda_support), 0 = force host staging, 1 = force device
    int device_mpi = -1;
    // COMPOP_S_DEVICE_REDUCE: complete the matvec's complementary S as a device region also without a device transport
    // (host-staged). Default: only with NCCL or MPI on device pointers. The ranks must agree, so it is broadcast with
    // the configuration.
    bool s_device_reduce = false;

    // COMPOP_PLAN_STRICT: 1 = a bond no mode fits stops the run at the sweep boundary (on the shapes the sweeps left),
    // 0 = a warning
    int plan_strict = 0;
    // COMPOP_PLAN_SAFETY: the forecasts' figures are multiplied by this
    double plan_safety = 1.0;
    // COMPOP_PLAN_POLICY: the device memory the decisions are made against: 1 = the run's capacity, measured once, and
    // the bond forecast's resident sets; 0 = the baseline each component measures at its first call and the resident
    // ledger
    int plan_policy = 1;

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

// Device budget (doubles) of the forming paths that work slab by slab: the pool of one group of
// the P/Q forming, the P/Q output slab and the slab of the complementary S region. One output block
// is the smallest unit. wastack_chunk_doubles, or 256 Mi doubles when that is not set.
inline std::size_t forming_budget_doubles(const Config& c) {
    return c.wastack_chunk_doubles > 0 ? static_cast<std::size_t>(c.wastack_chunk_doubles)
                                       : (std::size_t{256} << 20); // 2 GB
}

// Whether the measurement sweep reads A/B from the device (meas_ab_device != 0).
inline bool compop_meas_ab_device_mode() {
    return compop_cfg().meas_ab_device != 0;
}

} // namespace compop
