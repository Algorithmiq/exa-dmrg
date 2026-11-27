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

#include "compop/sweep/run_setup.hpp"

#include <unistd.h> // gethostname — the failing-node id in the device-selection error

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

#include "compop/backend/gpu_runtime.hpp" // gpu_available
#include "compop/backend/memory.hpp"
#include "compop/comm/gpu_layout.hpp" // the device a rank takes when the caller chose none
#include "compop/memory/capacity.hpp"
#include "compop/memory/query.hpp"
#include "compop/memory/report.hpp"
#include "compop/store/block_pager.hpp" // ooc_scratch_root — the capacity probe's scratch
#include "compop/sweep/caps.hpp"
#include "compop/util/bsprof.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/malloc_compat.hpp"
#include "compop/util/rssmark.hpp"

namespace compop {

std::unique_ptr<RunEnv> make_run_context(const FCIDUMP& fd, int n_sweeps, const RunOptions& opts_in) {
    auto env = std::make_unique<RunEnv>();
    // Activate the run's MPI communicator (mpi4py handle, or MPI_COMM_WORLD; a
    // 1-rank world is the serial case) and make rank 0's engine configuration
    // authoritative: the broadcast fields determine plan construction and FP
    // summation order, which must be identical on every rank. gpu_device /
    // scratch_dir / comm_f stay per-rank. Only the run's ranks take part; the
    // communicator of the process outside its runs stays as it is.
    const Comm& comm = compop_mpi_open(opts_in.comm_f);
    env->comm_scope.emplace(comm);
    const bool root = comm.root();
    // An unknown COMPOP_* variable is an error on every rank together; DMRG_* variables, which do
    // not configure the engine, are named once.
    {
        const std::vector<std::string> unknown = config_unknown_env();
        int bad = unknown.empty() ? 0 : 1;
        compop_allreduce_max(bad);
        if (bad) {
            std::string names;
            for (const std::string& n : unknown)
                names += " " + n;
            throw std::runtime_error("unknown engine settings in the environment:"
                                     + (names.empty() ? std::string(" (on another rank)") : names)
                                     + " (docs/content/docs/api.mdx lists the COMPOP_* names)");
        }
        static bool warned = false;
        const std::vector<std::string> legacy = config_legacy_env();
        if (root && !warned && !legacy.empty()) {
            warned = true;
            std::string names;
            for (const std::string& n : legacy)
                names += " " + n;
            std::fprintf(stderr,
                         "[compop] ignored environment variables (engine settings are COMPOP_*):%s\n",
                         names.c_str());
        }
    }
    mem_report_run_begin(comm.rank);
    RunOptions& opts = env->opts;
    opts = opts_in; // receives rank 0's broadcast fields below
    if (comm.size > 1) {
        struct Payload { // the rank-0-authoritative POD slice of RunOptions
            Config cfg;
            SymMode sym;
            bool gpu, ooc;
            int profiling;
            long gpu_chunk_doubles;
            int plan_batch, n_threads, warmup_bond;
            double e_conv;
            int e_conv_min_sweeps;
            int nroots, nweights; // nweights: the caller's count, which may exceed the array
            double weights[kMaxRoots];
        } b{opts.cfg,
            opts.sym,
            opts.gpu,
            opts.ooc,
            opts.profiling,
            opts.gpu_chunk_doubles,
            opts.plan_batch,
            opts.n_threads,
            opts.warmup_bond,
            opts.e_conv,
            opts.e_conv_min_sweeps,
            opts.nroots,
            static_cast<int>(opts.weights.size()),
            {}};
        std::copy_n(opts.weights.begin(), std::min<std::size_t>(opts.weights.size(), kMaxRoots), b.weights);
        compop_bcast_bytes(&b, sizeof b);
        opts.cfg = b.cfg;
        opts.sym = b.sym;
        opts.gpu = b.gpu;
        opts.ooc = b.ooc;
        opts.profiling = b.profiling;
        opts.gpu_chunk_doubles = b.gpu_chunk_doubles;
        opts.plan_batch = b.plan_batch;
        opts.n_threads = b.n_threads;
        opts.warmup_bond = b.warmup_bond;
        opts.e_conv = b.e_conv;
        opts.e_conv_min_sweeps = b.e_conv_min_sweeps;
        opts.nroots = b.nroots;
        // a count beyond the array keeps its length, so run_weights refuses it on every rank
        opts.weights.assign(b.weights, b.weights + std::min(b.nweights, kMaxRoots));
        opts.weights.resize(static_cast<std::size_t>(std::max(b.nweights, 0)), 0.0);
        // The noise schedule is not part of the POD payload.
        NoiseSchedule::share(opts.noise);
    }
    // The final sweep runs without noise: a longer schedule is cut to fit (rank-uniform, the
    // schedule is broadcast above).
    env->noise.emplace(opts.noise, n_sweeps, root);
    // Publish the tuning configuration process-wide before anything consults it.
    // From here on the engine takes its tuning from compop_cfg(). What this function reads from the
    // environment below (the allocator policy, the memory sampler) is per rank and enters no plan.
    compop_cfg_set(opts.cfg);
    // The symmetry mode for this run, from the broadcast config and the integrals: spin-adapted
    // labels need a spin-independent Hamiltonian, so unrestricted integrals and "su2" exclude each
    // other.
    if (opts.sym == SymMode::SU2 && fd.uhf)
        throw std::runtime_error("run_dmrg: sym=\"su2\" needs restricted integrals — the Hamiltonian of an "
                                 "unrestricted (UHF) FCIDUMP is not a spin scalar");
    if (opts.sym == SymMode::UHF_U1)
        throw std::runtime_error("run_dmrg: sym cannot be set to the unrestricted mode — the integrals "
                                 "decide that (an FCIDUMP with IUHF=1 selects it)");
    const SymmetryRules& sym =
        symmetry_rules(opts.sym == SymMode::SU2 ? SymMode::SU2 : (fd.uhf ? SymMode::UHF_U1 : SymMode::U1));
    require_caps(sym.kind, env->noise->given());
    // The distribution, 1D or the 2D grid, and its pair owner map on the sites of the run's symmetry.
    if (opts.cfg.dist2d < 0 || opts.cfg.dist2d > 2)
        throw std::runtime_error("[compop] dist2d = " + std::to_string(opts.cfg.dist2d)
                                 + ": 0 for the 1D distribution, 1 for the 2D grid, 2 for the 2D grid with "
                                   "the matvec by cells");
    if (opts.cfg.dist2d != 0 && sym.kind == SymMode::SU2)
        throw std::runtime_error("[compop] 2D distribution: the U(1) runs have it; a sym=\"su2\" run is 1D");
    if (opts.cfg.dist2d_ranges < 0 || opts.cfg.dist2d_ranges > 2)
        throw std::runtime_error("[compop] dist2d_ranges = " + std::to_string(opts.cfg.dist2d_ranges)
                                 + ": 0 for whole sectors, 1 for row ranges of the heavy sectors, 2 for row "
                                   "ranges of every sector");
    Dist1D& dist = opts.cfg.dist2d != 0 ? env->dist2d.emplace(sym,
                                                              comm,
                                                              opts.cfg.dist2d_cols,
                                                              opts.cfg.dist2d == 2,
                                                              opts.cfg.dist2d_ranges,
                                                              opts.cfg.dist2d_comps != 0)
                                        : env->dist1d.emplace(sym, comm);
    dist.install(fd.norb, opts.cfg.owner_s_weight);
    // Explicit CUDA device selection. Must precede the first CUDA call of the
    // process — the cuBLAS handle and the device pools pin the then-current
    // device (see backend/device.hpp).
    const bool mpi_gpu = opts.gpu && comm.size > 1;
    // A device left to the engine: one card per rank on each node, checked before it is selected.
    const bool device_chosen_here = opts.gpu_device == kGpuDeviceAuto;
    if (device_chosen_here)
        opts.gpu_device = compop_local_gpu_device();
    if (mpi_gpu)
        compop_check_one_gpu_per_rank(opts.gpu_device, device_chosen_here);
    int no_device = 0;
    char msg[384] = "";
    if (opts.gpu_device >= 0) {
        if (const char* err = gpu_set_device_error(opts.gpu_device)) {
            // Identify the failing host: on a large allocation this is typically one
            // broken node (driver/cgroup), and an anonymous warning cannot say which
            // one to exclude.
            char host[128] = "?";
            gethostname(host, sizeof host);
            const char* pid = std::getenv("SLURM_PROCID");
            std::snprintf(msg,
                          sizeof msg,
                          "[compop] selecting GPU %d failed on host %s (SLURM_PROCID=%s): %s "
                          "(visible devices: %d)",
                          opts.gpu_device,
                          host,
                          pid ? pid : "?",
                          err,
                          gpu_device_count());
            // GPU requested + multi-rank: a rank without its device silently demotes
            // the whole job to the CPU executor (use_gpu is an allreduce-min) — fail
            // loudly instead so the broken node is excluded rather than the job
            // burning its allocation on CPU.
            if (mpi_gpu)
                no_device = 1;
            else
                std::fprintf(stderr, "%s — using the default device\n", msg);
        }
    }
    // All ranks throw or none.
    if (comm.size > 1) {
        int any = no_device;
        compop_allreduce_max(any);
        if (any)
            throw std::runtime_error(no_device ? msg : "[compop] another rank could not select its CUDA device");
    }
    // A GPU the build has no code for fails at its first kernel: stop before the run, on every rank
    // (opts.gpu is the same on all of them, so every rank takes part in the reduction).
    {
        const char* uncovered = opts.gpu && gpu_available() ? gpu_capability_error() : nullptr;
        int any = uncovered ? 1 : 0;
        if (comm.size > 1)
            compop_allreduce_max(any);
        if (any)
            throw std::runtime_error(uncovered ? std::string("[compop] ") + uncovered
                                               : "[compop] the GPU of another rank has no code in this build");
    }
    if (opts.n_threads > 0)
        omp_set_num_threads(opts.n_threads); // else inherit OMP_NUM_THREADS
    // Bound host RSS against glibc arena retention. The per-bond transients (block payloads of the
    // OOC block lifecycle, plan staging, forming scratch) are built and freed every bond, but freed
    // arena chunks get pinned by interleaved younger live allocations, so neither the per-bond
    // malloc_trim nor glibc's own heuristics return them. The policy: a fixed M_MMAP_THRESHOLD of
    // 128 KB (which disables glibc's dynamic threshold), low enough to catch the sector-block
    // payloads — everything above it is mmap'd and munmap'd straight back to the OS on free. No
    // M_ARENA_MAX cap by default: it serializes the allocator under the OMP sections. Both are
    // env-overridable: COMPOP_MALLOC_MMAP_KB (0 = glibc default incl. its dynamic threshold),
    // COMPOP_MALLOC_ARENAS (0 = glibc default). glibc-only mallopt tunables: other allocators do
    // not expose them.
#if defined(__GLIBC__)
    {
        const char* mk = std::getenv("COMPOP_MALLOC_MMAP_KB");
        const long mmap_kb = mk ? std::atol(mk) : 128;
        if (mmap_kb > 0)
            mallopt(M_MMAP_THRESHOLD, static_cast<int>(mmap_kb) << 10);
        mallopt(M_TRIM_THRESHOLD, 16 << 20);
        const char* ar = std::getenv("COMPOP_MALLOC_ARENAS");
        const long arenas = ar ? std::atol(ar) : 0;
        if (arenas > 0)
            mallopt(M_ARENA_MAX, static_cast<int>(arenas));
    }
#endif
    // Host-memory sampler (util/rssmark.hpp): phase-attributed RSS peaks for the
    // sweep summary and the per-rank alarm/abort. COMPOP_RSS_ALARM_MB (default
    // 60000, 0 = off) prints an escalation line per 20 GB step; COMPOP_RSS_LIMIT_MB
    // (default off) ends the process with a diagnosis before the cgroup OOM
    // killer would — a kernel OOM kill leaves no trace of which rank grew where.
    // Sampled every COMPOP_RSS_SAMPLE_MS (default 100), so a limit needs only the
    // headroom one sample period of growth can add.
    {
        char host[128] = "?";
        gethostname(host, sizeof host);
        char tag[192];
        std::snprintf(tag, sizeof tag, "rank %d host %s", comm.rank, host);
        const char* a = std::getenv("COMPOP_RSS_ALARM_MB");
        const char* l = std::getenv("COMPOP_RSS_LIMIT_MB");
        const char* sp = std::getenv("COMPOP_RSS_SAMPLE_MS");
        rss_sampler_start(tag, a ? std::atol(a) : 60000L, l ? std::atol(l) : 0L, sp ? std::atoi(sp) : 100);
        // A fatal signal then names the rank, the phase and the call stack (COMPOP_CRASH_TRACE=0
        // leaves the launcher's default report).
        if (opts.cfg.crash_trace != 0)
            rss_install_crash_handler(tag);
        rss_phase_clear();
    }
    // Verbosity comes from the driver call; the environment can raise it, so a run that was
    // launched without the argument can still be asked for the per-bond diagnostics.
    env->prof = Profiler(std::max(opts.profiling, opts.cfg.prof_level_env), root);
    bsprof_snapshot(env->prof.cost_prev);
    // Opt-in device-resident block-sparse path (GpuExecutor matvec + GPU
    // renormalization). Falls back to the CPU block-sparse executor automatically
    // when no GPU is present, so the flag is safe to leave set (the CPU executor
    // is also the bit-exact verification oracle for the GPU path).
    bool use_gpu = opts.gpu && gpu_available();
    // Collective: the distributed grow (allgather inside the GPU grow) and the
    // Davidson protocol assume every rank takes the same CPU/GPU branch — a rank
    // without a usable device demotes all ranks to the CPU path instead of
    // deadlocking the collectives.
    if (comm.size > 1) {
        int g = use_gpu ? 1 : 0;
        compop_allreduce_min(g);
        use_gpu = g != 0;
    }
    env->dev.gpu = use_gpu;
    env->dev.index = opts.gpu_device;
    // NCCL device-collective transport: bootstrap a comm over the compop
    // communicator so the device-region reductions (comp-S + the σ-Davidson σ)
    // go over NVLink/GPUDirect instead of host-staged MPI.
    // Collective (all ranks in lockstep). GPU path + >1 rank only;
    // COMPOP_DEVICE_MPI=0 forces host staging (skips NCCL too). No-op without
    // NCCL.
    if (use_gpu && comm.size > 1 && opts.cfg.device_mpi != 0)
        compop_nccl_bootstrap(env->dist2d && env->dist2d->splits_axes());
    if (env->dist2d)
        env->dist2d->open_device_axes();
    if (comm.size > 1) {
        env->coll.transport = compop_nccl_available()  ? DeviceColl::Transport::Nccl
                              : compop_mpi_gpu_aware() ? DeviceColl::Transport::GpuAwareMpi
                                                       : DeviceColl::Transport::HostStaged;
        if (root)
            std::fprintf(stderr,
                         "[compop] MPI np=%d · GPU=%s · device collectives: %s\n",
                         comm.size,
                         use_gpu ? "on" : "off",
                         env->coll.name());
    }
    if (root && env->dist2d)
        std::fprintf(stderr, "[compop] 2D distribution: %s\n", env->dist2d->describe().c_str());
    // The memory the run may use, measured once before the warm-up (one collective above one rank).
    {
        CapacityProbe probe;
        probe.scratch = opts.scratch_dir.empty() ? ooc_scratch_root() : opts.scratch_dir;
        probe.sharing = compop_node_local_size();
        probe.ranks = comm.size;
        probe.unified = use_gpu && gpu_integrated();
        probe.numa_sharing = [](unsigned long long mask) { return compop_node_ranks_sharing(mask); };
        const Capacity cap = capacity_reduce(capacity_local(probe,
                                                            use_gpu ? mem_device_total() : 0,
                                                            use_gpu ? mem_device_free() : 0,
                                                            mem_ledger_total(MemKind::Device).now));
        env->mem.set_capacity(cap);
        env->mem.set_host_base(static_cast<std::size_t>(rss_vmrss_mb() * 1048576.0));
        mem_report_capacity(cap);
        if (root && env->prof.on())
            std::fprintf(stderr, "[mem-capacity] %s\n", mem_capacity_line(cap).c_str());
        if (root)
            if (const std::string w = mem_capacity_warning(cap); !w.empty())
                std::fprintf(stderr, "[mem-capacity] warning: %s\n", w.c_str());
    }
    env->ctx.reset(new RunContext{env->opts.cfg, sym, env->dev, comm, env->coll, dist, env->mem, env->prof, env->res});
    env->scope.emplace(*env->ctx, env->opts.cfg);
    return env;
}

void publish_profiling(const Profiler& prof) {
    bsprof_set_enabled(prof.on());
    cprof_set_enabled(prof.on());
    gpu_res_prof_set_enabled(prof.on());
    prof_set_level(prof.print_level());
}

} // namespace compop
