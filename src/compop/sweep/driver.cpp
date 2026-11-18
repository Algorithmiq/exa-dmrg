#include "compop/sweep/driver.hpp"
#include "compop/backend/memory.hpp"

#include "compop/sweep/solver_internal.hpp"
#include "compop/util/malloc_compat.hpp"

#include <unistd.h> // gethostname — the failing-node id in the device-selection error

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>

#include "compop/algebra/dotblocks.hpp" // build_env_dotblocks / materialize_env (warm-up)
#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp" // gpu_available
#include "compop/backend/transfer.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/gpu_layout.hpp" // the device a rank takes when the caller chose none
#include "compop/comm/mpi.hpp"        // communicator activation, σ-Allreduce, Ψ/options broadcast
#include "compop/core/coupled.hpp"    // couple/coupled_labels — the dot-extended basis of a block
#include "compop/core/linalg.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/symmetry.hpp" // SymModeScope — the run's symmetry mode   // host RSS peak attribution (shared with comp apply_bs)
#include "compop/decimate/renorm_bs.hpp" // BlockC, blockc_from_dense, predict_*_bs (block-sparse renorm)
#include "compop/heff/comp.hpp"
#include "compop/matvec/executor.hpp"    // gpu_bs_vram_peak_bytes()
#include "compop/measure/observable.hpp" // BondVisitor — the measurement sweep's observables
#include "compop/memory/capacity.hpp"
#include "compop/memory/forecast.hpp"
#include "compop/memory/report.hpp"
#include "compop/solver/bond_solve.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/store/async_ooc.hpp"   // async write-back + prefetch (arXiv:2311.02854 §3, Fig. 1c)
#include "compop/store/block_pager.hpp" // out-of-core renorm-block paging
#include "compop/store/renorm_block.hpp"
#include "compop/store/residency.hpp"
#include "compop/sweep/bond_step.hpp"
#include "compop/sweep/caps.hpp"
#include "compop/sweep/chain_store.hpp"
#include "compop/sweep/checkpoint.hpp"
#include "compop/sweep/convergence.hpp"
#include "compop/sweep/noise.hpp"
#include "compop/sweep/ops_u1.hpp"
#include "compop/sweep/retained.hpp"
#include "compop/sweep/start_state.hpp"
#include "compop/sweep/sweep_prof.hpp"
#include "compop/sweep/sweep_su2.hpp" // the spin-adapted sweep driver
#include "compop/sweep/warmup.hpp"
#include "compop/util/bsprof.hpp"
#include "compop/util/config.hpp" // compop_cfg_set — publish opts.cfg process-wide at run entry
#include "compop/util/cprof.hpp"
#include "compop/util/rssmark.hpp"

namespace compop {

// Per-sweep peak of the RESIDENT block-store split at a bond (Lb + Rb of the
// solve, THIS rank, doubles) — the capacity-planning figures of the sweep
// summary (profiling>=1; printed by prof_emit_summary, hence EXTERNAL linkage).
// DISTRIBUTED = A/B (+P/Q in mode A), the owned share that scales as K^2 M^2 /
// np. The cre/des + S + block-H bucket splits further under store distribution:
// the full cd/S values are the OWNER's share (~K M^2 / np), only the structural
// stubs (~K M) and H (~M^2) sit on every rank — the true per-rank floor that
// adding ranks cannot reduce. Without distribution (np=1, kill switch, CPU) the
// whole bucket is replicated (~K M^2). Stub shares recorded at the same peak
// bond.
double g_store_dist_peak = 0.0, g_store_repl_peak = 0.0;
double g_store_repl_cd = 0.0, g_store_repl_s = 0.0;
double g_store_stub_cd = 0.0, g_store_stub_s = 0.0;

namespace {

// Host resident-memory peak tracking lives in common/rssmark (sweep-local
// rss_peak_mb next to the monotonic VmHWM). Shared so the matvec plan build
// (comp_plan) can also mark the fh+plan transient.

// Sector-resolved eigenvector selection. A is symmetric and block-diagonal in
// the (N,2Sz) sectors of `qn` (a density matrix ΨΨᵀ/ΨᵀΨ, or a block
// Hamiltonian). We diagonalize EACH sector separately and keep the M extreme
// eigenvectors across all sectors (largest weight for a density matrix, lowest
// energy for H). Each kept column then lives entirely in ONE sector → the
// renormalized states carry a DEFINITE quantum number. This is essential for
// the block-sparse matvec: diagonalizing the full A instead would let LAPACK
// mix cross-sector-degenerate eigenvectors (e.g. the ±Sz sectors of a
// spin-symmetric ρ), corrupting the qn labels and the routing.
} // namespace
  // decimate_sys_bs bit-exactness test as the dense reference)
DenseMatrix sector_vecs(const DenseMatrix &A, const std::vector<SZ> &qn, int M, bool lowest) {
    const int n = A.rows();
    // group basis indices by quantum number
    std::vector<SZ> sq;
    std::vector<std::vector<int>> idx;
    for (int i = 0; i < n; ++i) {
        int s = -1;
        for (int k = 0; k < (int)sq.size(); ++k)
            if (sq[k] == qn[i]) {
                s = k;
                break;
            }
        if (s < 0) {
            s = (int)sq.size();
            sq.push_back(qn[i]);
            idx.emplace_back();
        }
        idx[s].push_back(i);
    }
    struct Pick {
        double val;
        int sec, col;
    };
    std::vector<Pick> picks;
    std::vector<DenseMatrix> Vs(sq.size());
    for (int s = 0; s < (int)sq.size(); ++s) {
        const auto &id = idx[s];
        const int d = (int)id.size();
        DenseMatrix sub(d, d, 0.0);
        for (int a = 0; a < d; ++a)
            for (int b = 0; b < d; ++b)
                sub(a, b) = A(id[a], id[b]);
        std::vector<double> w;
        eigh(sub, w, &Vs[s]); // ascending
        for (int k = 0; k < d; ++k)
            picks.push_back({w[k], s, k});
    }
    std::sort(picks.begin(), picks.end(), [&](const Pick &a, const Pick &b) {
        return lowest ? a.val < b.val : a.val > b.val;
    });
    const int keep = std::min(M, n);
    // Group the kept states by sector (stable) so the renormalized basis is
    // sector-CONTIGUOUS. The kept SET is unchanged (same M extreme eigenvectors)
    // — this is a basis permutation (energies invariant) that lets the dot-block
    // matvec use contiguous sector sub-blocks (no gather/scatter).
    std::stable_sort(picks.begin(), picks.begin() + keep, [](const Pick &a, const Pick &b) { return a.sec < b.sec; });
    DenseMatrix C(n, keep, 0.0);
    for (int c = 0; c < keep; ++c) {
        const Pick &p = picks[c];
        const auto &id = idx[p.sec];
        for (int a = 0; a < (int)id.size(); ++a)
            C(id[a], c) = Vs[p.sec](a, p.col);
    }
    return C;
}
namespace { // reopen internal-linkage helpers
// Warm-up truncation: no wavefunction yet, so we keep low-energy eigenstates of
// the block Hamiltonian. A naive "M globally-lowest" keeps states near the
// BLOCK's own energy minimum (≈ half-filling), which OVERSHOOTS the global
// target particle number for systems below half filling (e.g. 6-31G N2: target
// 39%) — the superblock's target (N,2Sz) sector then becomes unreachable
// (empty) and Davidson returns nothing. Fix (standard DMRG warm-up): a
// chemical- potential shift — keep the M lowest of (E − μ·N) with μ ≈ dE_min/dN
// at the proportional block filling n_target. The minimum of (E − μN) sits at
// n_target, so the kept states center on the target filling (with the natural
// curvature spread). Applied at EVERY warm-up step, this keeps the whole
// leftward-grown chain proportional instead of drifting up to half-filling.
} // namespace

DenseMatrix lowest_h_eigvecs(const DenseMatrix &H, int M, const std::vector<SZ> &qn, int n_target, int two_s_cap) {
    const int n = H.rows();
    // Lossless steps (n ≤ M) run through the SAME path with keep = n: the result
    // is the full sector-pure block-H eigenbasis — a real isometry, NOT the empty
    // "lossless marker" BlockC. The marker would make predict_forward/backward bail
    // out ("caller falls back"), so a run whose warm-up is entirely lossless would
    // have NO White transport in its first sweep: every bond would solve from a
    // random start, and the Davidson can lock onto an EXCITED state that the
    // following sweeps then reproduce self-consistently — the retained MPS (what
    // the measurements see) then disagrees with the reported best-bond energy.

    std::vector<SZ> sq;
    std::vector<std::vector<int>> idx;
    for (int i = 0; i < n; ++i) {
        int s = -1;
        for (int k = 0; k < (int)sq.size(); ++k)
            if (sq[k] == qn[i]) {
                s = k;
                break;
            }
        if (s < 0) {
            s = (int)sq.size();
            sq.push_back(qn[i]);
            idx.emplace_back();
        }
        idx[s].push_back(i);
    }
    struct Pick {
        double val;
        int sec, col;
    };
    std::vector<Pick> picks;
    std::vector<DenseMatrix> Vs(sq.size());
    std::map<int, double> emin; // lowest block-H eigenvalue per particle number N
    for (int s = 0; s < (int)sq.size(); ++s) {
        const auto &id = idx[s];
        const int d = (int)id.size();
        DenseMatrix sub(d, d, 0.0);
        for (int a = 0; a < d; ++a)
            for (int b = 0; b < d; ++b)
                sub(a, b) = H(id[a], id[b]);
        std::vector<double> w;
        eigh(sub, w, &Vs[s]);
        auto it = emin.find(sq[s].n);
        if (it == emin.end() || w[0] < it->second)
            emin[sq[s].n] = w[0];
        for (int k = 0; k < d; ++k)
            picks.push_back({w[k], s, k});
    }
    // μ = central-difference slope of E_min(N) around the N closest to n_target.
    double mu = 0.0;
    const std::vector<std::pair<int, double>> en(emin.begin(),
                                                 emin.end()); // sorted by N
    if (en.size() >= 2) {
        int c = 0;
        for (int i = 1; i < (int)en.size(); ++i)
            if (std::abs(en[i].first - n_target) < std::abs(en[c].first - n_target))
                c = i;
        const int lo = std::max(0, c - 1), hi = std::min((int)en.size() - 1, c + 1);
        if (hi > lo)
            mu = (en[hi].second - en[lo].second) / double(en[hi].first - en[lo].first);
    }
    // Coverage-first selection. A plain global (E − μN) cut COLLAPSES the kept
    // particle-number range to a single N sector at low M (even where the lossless
    // block spans several) → the wavefunction cannot represent the ground state's
    // block entanglement → local-minimum trap. Instead fill the basis ROUND-ROBIN
    // over particle numbers N (ordered by |N − n_target|), taking each N's
    // lowest-(E − μN) state in turn, so the kept basis spans the full N-range from
    // the first round. Within an N, states are taken in (E − μN) order (favouring
    // the relevant 2Sz). Sector-complete seed (NOT noise): legitimate block-H
    // eigenvectors, only SELECTED to preserve the particle-number spread.
    // The round-robin bucket is the particle number; within an N the states compete on energy (the
    // 2Sz sectors of an N in the Abelian labels — the relevant projection wins). In SU(2) mode a
    // multiplet whose spin exceeds two_s_cap is not a candidate at all: a block's lowest multiplets
    // at a given N can be high-spin (an open-shell fragment's Hund's-rule states), and a spin the
    // rest of the chain cannot balance to the target can never enter the wavefunction — keeping it
    // would spend the budget on dead weight and leave the target sector empty at the first bonds.
    auto score = [&](const Pick &p) { return p.val - mu * sq[p.sec].n; };
    auto bucket_of = [&](int sec) { return std::make_pair(sq[sec].n, 0); };
    std::map<std::pair<int, int>, std::vector<int>> byN; // bucket → pick indices, lowest-score first
    for (int i = 0; i < (int)picks.size(); ++i) {
        if (two_s_cap >= 0 && sym_mode() == SymMode::SU2 && sq[picks[i].sec].two_sz > two_s_cap)
            continue;
        byN[bucket_of(picks[i].sec)].push_back(i);
    }
    for (auto &kv : byN)
        std::sort(kv.second.begin(), kv.second.end(), [&](int a, int b) { return score(picks[a]) < score(picks[b]); });
    // SU(2): within an N the spins take turns — round r of the list holds the r-th lowest
    // multiplet of every S (S ascending), so a fragment whose lowest multiplets are all high-spin
    // still seeds the low spins the target needs, at every N and at every step of the chain (the
    // cap above only removes the spins that could never couple). The Abelian order is untouched.
    if (sym_mode() == SymMode::SU2)
        for (auto &kv : byN) {
            std::vector<int> &lst = kv.second;
            std::map<int, int> seen;                      // 2S → how many of that spin placed so far (= the round)
            std::vector<std::tuple<int, int, int>> keyed; // (round, 2S, original position)
            for (int pos = 0; pos < (int)lst.size(); ++pos) {
                const int two_s = sq[picks[lst[pos]].sec].two_sz;
                keyed.emplace_back(seen[two_s]++, two_s, pos);
            }
            std::sort(keyed.begin(), keyed.end());
            std::vector<int> re;
            re.reserve(lst.size());
            for (const auto &k : keyed)
                re.push_back(lst[std::get<2>(k)]);
            lst.swap(re);
        }
    std::vector<std::pair<int, int>> Norder; // buckets ordered by relevance |N − n_target|
    for (const auto &kv : byN)
        Norder.push_back(kv.first);
    std::sort(Norder.begin(), Norder.end(), [&](const std::pair<int, int> &a, const std::pair<int, int> &b) {
        const int da = std::abs(a.first - n_target), db = std::abs(b.first - n_target);
        if (da != db)
            return da < db;
        return a != b ? a < b : false;
    });
    const int keep = std::min(M, n);
    std::vector<int> chosen; // pick indices, round-robin over the buckets
    chosen.reserve(keep);
    std::map<std::pair<int, int>, int> cursor; // next unused index per bucket
    while ((int)chosen.size() < keep) {
        bool any = false;
        for (const std::pair<int, int> &N : Norder) {
            if ((int)chosen.size() >= keep)
                break;
            const std::vector<int> &lst = byN[N];
            int &c = cursor[N];
            if (c < (int)lst.size()) {
                chosen.push_back(lst[c++]);
                any = true;
            }
        }
        if (!any)
            break; // all N exhausted (keep ≤ n, so this only trips at full coverage)
    }
    std::stable_sort(chosen.begin(),
                     chosen.end(), // sector-contiguous kept basis
                     [&](int a, int b) { return picks[a].sec < picks[b].sec; });
    DenseMatrix C(n, (int)chosen.size(), 0.0);
    for (int c = 0; c < (int)chosen.size(); ++c) {
        const Pick &p = picks[chosen[c]];
        const auto &id = idx[p.sec];
        for (int a = 0; a < (int)id.size(); ++a)
            C(id[a], c) = Vs[p.sec](a, p.col);
    }
    return C;
}

namespace {

// Steady-clock wall seconds (phase timing).
double steady_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

} // namespace

RunResult run_dmrg(const FCIDUMP &fd,
                   int n_elec,
                   int two_sz,
                   int max_bond,
                   int n_sweeps,
                   const RunOptions &opts_in,
                   RetainedState *keep,
                   BondVisitor *measure) {
    const int K = fd.norb;
    const Integrals ints{&fd};
    // Activate the run's MPI communicator (mpi4py handle, or MPI_COMM_WORLD; a
    // 1-rank world is the serial case) and make rank 0's engine configuration
    // authoritative: the broadcast fields determine plan construction and FP
    // summation order, which must be IDENTICAL on every rank. gpu_device /
    // scratch_dir / comm_f stay per-rank.
    compop_mpi_set(opts_in.comm_f);
    const bool root = compop_mpi().rank == 0;
    // An unknown COMPOP_* variable is an error on every rank together; DMRG_* variables, which no
    // longer configure the engine, are named once.
    {
        const std::vector<std::string> unknown = config_unknown_env();
        int bad = unknown.empty() ? 0 : 1;
        compop_allreduce_max(bad);
        if (bad) {
            std::string names;
            for (const std::string &n : unknown)
                names += " " + n;
            throw std::runtime_error("unknown engine settings in the environment:"
                                     + (names.empty() ? std::string(" (on another rank)") : names)
                                     + " (docs/api.md lists the COMPOP_* names)");
        }
        static bool warned = false;
        const std::vector<std::string> legacy = config_legacy_env();
        if (root && !warned && !legacy.empty()) {
            warned = true;
            std::string names;
            for (const std::string &n : legacy)
                names += " " + n;
            std::fprintf(stderr,
                         "[compop] ignored environment variables (engine settings are COMPOP_*):%s\n",
                         names.c_str());
        }
    }
    mem_report_run_begin(compop_mpi().rank);
    RunOptions opts = opts_in; // local copy: receives rank 0's broadcast fields below
    if (compop_mpi().size > 1) {
        struct Payload { // the rank-0-authoritative POD slice of RunOptions
            Config cfg;
            SymMode sym;
            bool gpu, ooc;
            int profiling;
            long gpu_chunk_doubles;
            int plan_batch, n_threads, warmup_bond;
            double e_conv;
            int e_conv_min_sweeps;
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
            opts.e_conv_min_sweeps};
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
        // The noise schedule is not part of the POD payload.
        NoiseSchedule::share(opts.noise);
    }
    // The final sweep runs without noise: a longer schedule is cut to fit (rank-uniform, the
    // schedule is broadcast above).
    const NoiseSchedule noise(opts.noise, n_sweeps, root);
    // Publish the tuning configuration process-wide BEFORE anything consults it.
    // From here on the engine reads compop_cfg(), never the environment.
    compop_cfg_set(opts.cfg);
    Dist1D::install(K, opts.cfg.owner_s_weight);
    const Distribution &dist = dist_1d();
    // The symmetry mode for this run, from the broadcast config and the integrals: spin-adapted
    // labels need a spin-independent Hamiltonian, so unrestricted integrals and "su2" exclude each
    // other. Held for the run, restored on every exit path (the mode is process-global).
    if (opts.sym == SymMode::SU2 && fd.uhf)
        throw std::runtime_error("run_dmrg: sym=\"su2\" needs restricted integrals — the Hamiltonian of an "
                                 "unrestricted (UHF) FCIDUMP is not a spin scalar");
    if (opts.sym == SymMode::UHF_U1)
        throw std::runtime_error("run_dmrg: sym cannot be set to the unrestricted mode — the integrals "
                                 "decide that (an FCIDUMP with IUHF=1 selects it)");
    const SymModeScope sym_scope(opts.sym == SymMode::SU2 ? SymMode::SU2 : (fd.uhf ? SymMode::UHF_U1 : SymMode::U1));
    require_caps(sym_mode(), noise.given());
    // Explicit CUDA device selection. Must precede the first CUDA call of the
    // process — the cuBLAS handle and the device pools pin the then-current
    // device (see backend/device.hpp).
    const bool mpi_gpu = opts.gpu && compop_mpi().size > 1;
    // A device left to the engine: one card per rank on each node, checked before it is selected.
    const bool device_chosen_here = opts.gpu_device == kGpuDeviceAuto;
    if (device_chosen_here)
        opts.gpu_device = compop_local_gpu_device();
    if (mpi_gpu)
        compop_check_one_gpu_per_rank(opts.gpu_device, device_chosen_here);
    int no_device = 0;
    char msg[384] = "";
    if (opts.gpu_device >= 0) {
        if (const char *err = gpu_set_device_error(opts.gpu_device)) {
            // Identify the failing HOST: on a large allocation this is typically ONE
            // broken node (driver/cgroup), and an anonymous warning cannot say which
            // one to exclude.
            char host[128] = "?";
            gethostname(host, sizeof host);
            const char *pid = std::getenv("SLURM_PROCID");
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
            // the WHOLE job to the CPU executor (use_gpu is an allreduce-min) — fail
            // loudly instead so the broken node is excluded rather than the job
            // burning its allocation on CPU.
            if (mpi_gpu)
                no_device = 1;
            else
                std::fprintf(stderr, "%s — using the default device\n", msg);
        }
    }
    // All ranks throw or none.
    if (compop_mpi().size > 1) {
        int any = no_device;
        compop_allreduce_max(any);
        if (any)
            throw std::runtime_error(no_device ? msg : "[compop] another rank could not select its CUDA device");
    }
    if (opts.n_threads > 0)
        omp_set_num_threads(opts.n_threads); // else inherit OMP_NUM_THREADS
                                             // Bound host RSS against glibc arena retention. The per-bond transients
    // (block payloads of the OOC block lifecycle, plan staging, forming scratch —
    // GBs at high M) are built and freed EVERY bond, but freed arena chunks get
    // pinned by interleaved younger live allocations, so neither the per-bond
    // malloc_trim nor glibc's own heuristics return them — RSS then RATCHETS by
    // ~the transient size per bond (live `use` stays flat while the
    // freed-but-retained part climbs every bond, fatal at production scale).
    // The policy: a FIXED M_MMAP_THRESHOLD (disables glibc's dynamic ratchet)
    // low enough to catch the byte-dominant sector-block payloads — everything
    // above it is mmap'd and munmap'd straight back to the OS on free. 128 KB
    // covers the mid-M ramp blocks that 1 MB would leave in the arenas; it turns
    // the monotone per-bond retention climb into a bounded plateau at a
    // few-percent page-fault cost. An M_ARENA_MAX cap is not the default: it
    // buys little extra RSS over the threshold alone but serializes the allocator
    // under the OMP sections (the cost grows with threads/rank). Both knobs stay
    // env-overridable for tuning: COMPOP_MALLOC_MMAP_KB (0 = glibc default incl.
    // its dynamic ratchet), COMPOP_MALLOC_ARENAS (0 = glibc default). glibc-only
    // mallopt tunables: other allocators do not expose these knobs.
#if defined(__GLIBC__)
    {
        const char *mk = std::getenv("COMPOP_MALLOC_MMAP_KB");
        const long mmap_kb = mk ? std::atol(mk) : 128;
        if (mmap_kb > 0)
            mallopt(M_MMAP_THRESHOLD, static_cast<int>(mmap_kb) << 10);
        mallopt(M_TRIM_THRESHOLD, 16 << 20);
        const char *ar = std::getenv("COMPOP_MALLOC_ARENAS");
        const long arenas = ar ? std::atol(ar) : 0;
        if (arenas > 0)
            mallopt(M_ARENA_MAX, static_cast<int>(arenas));
    }
#endif
    // Host-memory sampler (common/rssmark): phase-attributed RSS peaks for the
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
        std::snprintf(tag, sizeof tag, "rank %d host %s", compop_mpi().rank, host);
        const char *a = std::getenv("COMPOP_RSS_ALARM_MB");
        const char *l = std::getenv("COMPOP_RSS_LIMIT_MB");
        const char *sp = std::getenv("COMPOP_RSS_SAMPLE_MS");
        rss_sampler_start(tag, a ? std::atol(a) : 60000L, l ? std::atol(l) : 0L, sp ? std::atoi(sp) : 100);
        // A fatal signal then names the rank, the phase and the call stack (COMPOP_CRASH_TRACE=0
        // leaves the launcher's default report).
        if (opts.cfg.crash_trace != 0)
            rss_install_crash_handler(tag);
        rss_phase_clear();
    }
    // Profiling verbosity (opts.profiling, Python-kwarg only): 1 = warmup + per-sweep summary
    // (mem/VRAM + a per-sweep timing tree), 2 = + per-bond blocks, 3 = + deep debug (hashes, arena
    // fragmentation, plan signatures). prof gates the per-phase timers/summaries; per_bond the bond
    // blocks; deep the diagnostic extras.
    // Verbosity comes from the driver call; the environment can raise it, so a run that was
    // launched without the argument can still be asked for the per-bond diagnostics.
    const int profiling = std::max(opts.profiling, compop_cfg().prof_level_env);
    const bool prof = profiling >= 1;             // timers run on every rank (cheap)
    const bool per_bond = root && profiling >= 2; // all PRINTS are rank-0-gated
    const bool deep = root && profiling >= 3;
    // Opt-in device-resident block-sparse path (GpuExecutor matvec + GPU
    // renormalization). Falls back to the CPU block-sparse executor automatically
    // when no GPU is present, so the flag is safe to leave set (the CPU executor
    // is also the bit-exact verification oracle for the GPU path).
    bool use_gpu = opts.gpu && gpu_available();
    // Collective: the distributed grow (allgather inside the GPU grow) and the
    // Davidson protocol assume every rank takes the SAME CPU/GPU branch — a rank
    // without a usable device demotes all ranks to the CPU path instead of
    // deadlocking the collectives.
    if (compop_mpi().size > 1) {
        int g = use_gpu ? 1 : 0;
        compop_allreduce_min(g);
        use_gpu = g != 0;
    }
    // NCCL device-collective transport: bootstrap a comm over the compop
    // communicator so the device-region reductions (comp-S + the σ-Davidson σ)
    // go over NVLink/GPUDirect instead of host-staged MPI.
    // Collective (all ranks in lockstep). GPU path + >1 rank only;
    // COMPOP_DEVICE_MPI=0 forces host staging (skips NCCL too). No-op without
    // NCCL.
    if (use_gpu && compop_mpi().size > 1 && compop_cfg().device_mpi != 0)
        compop_nccl_bootstrap();
    if (root && compop_mpi().size > 1) {
        const char *transport = compop_nccl_available()  ? "NCCL (NVLink/GPUDirect)"
                                : compop_mpi_gpu_aware() ? "CUDA-aware MPI (device-direct)"
                                                         : "host-staged MPI";
        std::fprintf(stderr,
                     "[compop] MPI np=%d · GPU=%s · device collectives: %s\n",
                     compop_mpi().size,
                     use_gpu ? "on" : "off",
                     transport);
    }
    // The memory the run may use, measured once before the warm-up (one collective above one rank).
    {
        CapacityProbe probe;
        probe.scratch = opts.scratch_dir.empty() ? ooc_scratch_root() : opts.scratch_dir;
        probe.sharing = compop_node_local_size();
        const Capacity cap = capacity_reduce(capacity_local(probe,
                                                            use_gpu ? gpu_total_vram_bytes() : 0,
                                                            use_gpu ? gpu_free_vram_bytes() : 0,
                                                            mem_ledger_total(MemKind::Device).now));
        mem_capacity_set(cap);
        mem_report_capacity(cap);
        if (root && prof)
            std::fprintf(stderr, "[mem-capacity] %s\n", mem_capacity_line(cap).c_str());
    }
    if (sym_mode() == SymMode::SU2) {
        // The spin-adapted sweep: its own driver over the coupled-basis pieces, with the same
        // retained-state and measurement contract as the Abelian one (the observables see the
        // bond objects UNCOUPLED, so the measurement passes are reused verbatim). The bond solve
        // and the grow run on the device when asked (the Abelian executor and fused projection on
        // the spin-adapted plan and recipe); above one rank the terms are distributed over
        // replicated blocks; out-of-core paging holds the bond's working set only.
        cprof_set_enabled(prof); // the phase buckets the spin-adapted sweep reports
        prof_set_level(root ? profiling : 0);
        SU2SweepOptions so;
        so.max_bond = max_bond;
        so.n_sweeps = n_sweeps;
        so.e_conv = opts.e_conv;
        so.e_conv_min_sweeps = opts.e_conv_min_sweeps;
        so.warmup_cap = opts.warmup_bond > 0 ? std::min(opts.warmup_bond, max_bond) : max_bond;
        so.dav_rtol = opts.cfg.dav_rtol;
        so.gpu = use_gpu;
        so.ooc = opts.ooc;
        so.scratch_dir = opts.scratch_dir;
        so.verbose = prof && root;
        so.summary = prof;
        so.keep = keep;
        so.measure = measure;
        so.measure_observables = measure != nullptr; // a measuring run wants ⟨S²⟩/entropies too
        const SU2SweepResult r = run_dmrg_su2(fd, n_elec, two_sz, so, dist);
        mem_report_run_end();
        rss_sampler_stop();
        RunResult res;
        res.energy = r.energy;
        res.discarded = r.discarded;
        res.sweeps = static_cast<int>(r.sweep_energies.size());
        res.converged = r.converged;
        if (res.sweeps >= 3)
            res.last_de = r.sweep_energies.back() - r.sweep_energies[static_cast<std::size_t>(res.sweeps) - 3];
        res.sweep_energies = r.sweep_energies;
        res.sweep_noise.assign(r.sweep_energies.size(), 0.0);
        res.last_bond_energies = r.bond_energies;
        res.states_kept = r.states_kept;
        if (keep) {
            keep->isometries_only = false;
            keep->uhf = fd.uhf;
            keep->order = opts.site_order;
            res.retained_bond = keep->psi_bond;
            res.retained_fwd = keep->psi_fwd;
        }
        return res;
    }
    // How the run starts: from scratch, or from the retained state in `keep` (a resume or a trial
    // start, start_state.hpp), which the run hands back through the same hook at return.
    const StartState start = StartState::of(keep, K, n_elec, two_sz, opts.ooc, n_sweeps);
    // Comp-op shells (comp_shell): on by default; the matvec executor forms the
    // comp-op values (the GPU in d_op, the host executor once per bond).
    // cfg.no_compshell forces the materialized build (comp-ops built on the
    // host) — same binary, so a single run toggles the forming in isolation
    // (build_comp / matvec cost + VRAM).
    const bool comp_shell = !opts.cfg.no_compshell;
    bsprof_set_enabled(prof);             // drive the fine-grained bs+GPU profiler from the
                                          // option, not the env
    cprof_set_enabled(prof);              // and the host construction profiler (grow/build breakdown)
    gpu_res_prof_set_enabled(prof);       // and the GROW's GPU device-time split (resident executor)
    prof_set_level(root ? profiling : 0); // shared level for the scattered per-bond markers
                                          // ([vram]/[COMPB]/[PLAN]...) — prints on rank 0 only
    const auto now = steady_now;          // wall-clock helper
    SweepTimers tim;                      // cumulative per-phase wall seconds (sweep_prof.hpp)
    const double t_all0 = prof ? now() : 0;

    auto complement = [&](int lo, int hi) { return complement_orbs(K, lo, hi); };
    // The chain's blocks (Lblk[k] = {0..k}, Rblk[k] = {k..K-1}), isometries and warm starts, out
    // of core on the pager with the A/B spill of the host offload (chain_store.hpp). A resume takes
    // over the retained pager, whose scratch holds the retained blocks, and the retained chains.
    ChainStore store(K, opts, root, prof, tim, start.retained() ? keep : nullptr);
    if (start.retained())
        store.adopt_chains(*keep, start.trial(), start.trial_sys());
    const bool use_ooc = store.ooc_on();
    // ---- Profiling summary (profiling>=1): a per-sweep / warm-up block with
    // mem/VRAM + a timing tree, printed by sweep_prof.cpp. The wrappers close
    // over the sweep state the printer cannot see: the ooc waits, the resident
    // block arrays and the scratch directory.
    auto take_snap = [&](ProfSnap &snap) { prof_take_snap(snap, tim, store.save_wait_s(), store.load_wait_s()); };
    // Called on EVERY rank (prof_emit_summary runs the per-rank mem gather + the
    // aggregate-GPU throughput allreduce as collectives, then prints on rank 0
    // only). scratch_mb walks this rank's scratch subdir; the summary sums the
    // per-rank sizes to the run's total footprint.
    auto emit_summary = [&](const char *label,
                            double energy,
                            const ProfSnap &a,
                            const ProfSnap &b,
                            double dw = std::numeric_limits<double>::quiet_NaN(),
                            double de = std::numeric_limits<double>::quiet_NaN(),
                            const char *energy_note = nullptr) {
        prof_emit_summary(label, energy, a, b, store.scratch_mb(), use_ooc, deep, dw, de, energy_note);
        // The scratch by kind of file (collective: every rank reaches the summary).
        store.scratch_by_kind(root);
    };
    // Distributed cre/des device region (cd_device mode): re-filled per bond by the bond build or
    // cd_window_open, resolved by EVERY GpuBondCtx chain as its last resort (compop_cd_ctx_set
    // below). Cleared on exit so no dangling process-wide pointer survives this run.
    GpuBondCtx cd_ctx;
    cd_ctx.set_mem_tag(MemTag::CdRegion);
    compop_cd_ctx_set(&cd_ctx);
    struct CdCtxClear {
        ~CdCtxClear() { compop_cd_ctx_set(nullptr); }
    } cd_ctx_clear;
    // Distributed cre/des in a frozen sweep or a trial warm-up: no solve opens the per-bond device
    // region, yet the grow's new-site cross terms and the RDM pass read foreign values. Device mode
    // opens the region the solve would open (the values stay on the GPU — the grow resolves them
    // there, the pass fetches single operators from it); the host fallback hydrates the full union
    // in place.
    auto cd_window_open = [&](RenormBlock *L, RenormBlock *R) {
        if (use_gpu && compop_cd_device_mode()) {
            compop_hydrate_cd_device(L, R, cd_ctx);
            compop_hydrate_cd_wait();
        }
        else {
            if (L)
                compop_hydrate_cd(*L, /*force_host=*/true);
            if (R)
                compop_hydrate_cd(*R, /*force_host=*/true);
        }
    };
    // The cre/des window of a trial warm-up grow from X onto site p. In device mode it is the
    // sweep's: the full region when it is small, else (compop_cd_prepare) only the operators the grow
    // reads, streamed slice by slice, since a full region of a large block does not fit the device.
    auto cd_grow_window_open = [&](RenormBlock &X, bool sysSide, int p) {
        if (use_gpu && compop_cd_device_mode()) {
            if (compop_cd_prepare(sysSide ? &X : nullptr, sysSide ? nullptr : &X, &X, p, cd_ctx))
                compop_cd_stream_run(static_cast<std::size_t>(std::max(1L, compop_cfg().cd_stream_slice)),
                                     [](const double *, std::size_t, std::size_t) {});
            else
                compop_hydrate_cd_wait();
        }
        else {
            cd_window_open(sysSide ? &X : nullptr, sysSide ? nullptr : &X);
        }
    };
    ProfSnap snap_run0; // baseline before the warm-up (all accumulators ≈ 0)
    if (prof)
        take_snap(snap_run0);

    mem_ledger_phase(MemPhase::Warmup);
    // The warm-up the start needs (warmup.hpp): a cold one derives each isometry from the block
    // Hamiltonian, capped at the seed dimension (RunOptions::warmup_bond, else max_bond), a trial
    // start takes its chain's.
    {
        BlockHSeeder cold(ints,
                          K,
                          n_elec,
                          opts.warmup_bond > 0 ? std::min(opts.warmup_bond, max_bond) : max_bond,
                          root && opts.cfg.debug,
                          prof,
                          tim);
        ChainSeeder chain;
        Warmup warmup(K, ints, store, use_gpu, prof, tim, cd_grow_window_open);
        if (warmup.run(start, start.trial() ? static_cast<WarmupSeeder &>(chain) : cold) && prof) {
            // ALL ranks (emit_summary runs collectives; only rank 0 prints). The warm-up is the
            // phase that runs out of memory or stalls at large M, so its summary doubles as the
            // progress marker.
            ProfSnap snap_w;
            take_snap(snap_w);
            emit_summary("Warmup", std::nan(""), snap_run0, snap_w);
        }
        warmup.finish();
    }

    // Two centre sites at (b, b+1): system {0..b-1}, env {b+2..K-1}; superblocks
    // sysSuper={0..b}, envSuper={b+1..K-1}. SVD of Ψ splits the b|b+1 bond.
    // Vacuum boundary block: the "L block" of bond 0 and the "R block" of bond
    // K-2, so the edge bonds run through the same dot-block path as the interior
    // (no separate edge kernel). Complementary ops for every orbital (a superset
    // of what any edge bond requests).
    const RenormBlock vac = init_vacuum_block(complement(-1, -1));

    // A measuring run is a FROZEN canonicalization sweep: the Davidson solve is skipped entirely
    // and Ψ is only TRANSPORTED, bond by bond, through its own freshly decimated isometries. The
    // decimation of the transported two-site state is exact (the retained MPS already has rank ≤
    // max_bond across every cut, so the discarded weight is roundoff) and yields the state's own
    // Schmidt basis — the blocks re-grown through it are basis-consistent with Ψ at every bond. The
    // visitor therefore measures the retained MPS itself, with no re-optimization and no additional
    // truncation (and no matvec cost). Both halves of a two-half measurement run (forward-retained
    // states transport back first) are frozen.
    const bool frozen = measure != nullptr;
    // The bond work of the run's symmetry, with the cross-bond device stash of the grown blocks'
    // A,B and the per-bond forming contexts (ops_u1.hpp).
    U1Ops ops(K,
              n_elec,
              two_sz,
              ints,
              fd.ecore,
              vac,
              opts,
              dist,
              use_gpu,
              comp_shell,
              prof,
              per_bond,
              frozen,
              store,
              cd_ctx,
              tim,
              cd_window_open);
    // The memory report reads the forecast of every bond; the run's end writes the last one.
    mem_report_set_forecast(&ops.forecast());
    struct ReportEnd {
        ~ReportEnd() { mem_report_run_end(); }
    } report_end;
    // This rank's scratch files by kind after a half sweep, into the report.
    auto report_disk = [&](int sweep, bool fwd) {
        if (!mem_report_on())
            return;
        std::size_t by[kScratchKinds];
        store.scratch_kind_bytes(by);
        mem_report_disk(sweep, fwd, by);
    };

    RunResult res;
    // The run's energies and its e_conv stop (convergence.hpp).
    ConvergenceMonitor conv(opts.e_conv, opts.e_conv_min_sweeps, start.mixed_first, n_sweeps, measure != nullptr);
    // Warm-start storage (store.warm): the converged two-site wavefunction at each bond, kept per
    // sweep DIRECTION (forward and backward visit a bond in different L/R bases) and reused as the
    // Davidson initial guess on the next sweep.
    // A fresh run starts forward; a resumed run continues the alternation of its state.
    const int dir0 = start.dir0;
    // Measurement-sweep contract (BondVisitor): the visitor runs on the run's LAST
    // sweep, which must be a forward half, and the run must not stop early — the
    // caller (the session's measurement sweep) sizes n_sweeps accordingly and
    // keeps e_conv off.
    if (measure && ((n_sweeps - 1 + dir0) % 2 != 0))
        throw std::runtime_error("run_dmrg: the measurement visitor requires the "
                                 "last sweep to be forward");
    if (measure && opts.e_conv > 0)
        throw std::runtime_error("run_dmrg: the measurement visitor requires e_conv off");
    // A retained state's warm starts and Ψ seed the first sweep.
    if (start.retained())
        start.seed(*keep, store, K);
    // Collective-throughput report (opt-in): the reference an exchange rate is
    // read against. Once per process, before the sweeps, so a killed diagnostic
    // run still has the numbers.
    if (opts.cfg.net_probe) {
        static bool probed = false;
        if (!probed) {
            probed = true;
            compop_net_probe();
        }
    }
    store.set_sweep_phase(); // from here, OOC disk I/O is the recurring (async-hidable) sweep traffic
    // The isometries of every half of a solving sweep, saved as it ends (checkpoint.hpp).
    const Checkpointer ckpt(frozen ? std::string() : opts.checkpoint_dir,
                            sym_mode(),
                            K,
                            SZ{n_elec, two_sz},
                            opts.site_order,
                            root,
                            prof);
    // The bond step of both directions (bond_step.hpp).
    BondStepConfig step_cfg;
    step_cfg.K = K;
    step_cfg.max_bond = max_bond;
    step_cfg.n_sweeps = n_sweeps;
    step_cfg.root = root;
    step_cfg.prof = prof;
    step_cfg.per_bond = per_bond;
    step_cfg.deep = deep;
    step_cfg.debug = opts.cfg.debug;
    step_cfg.use_gpu = use_gpu;
    BondStep step(step_cfg, ops, store, conv, ckpt, tim, res, measure);
    for (int sweep = 0; sweep < n_sweeps; ++sweep) {
        // Per-sweep Davidson threshold: the leading dav_warm_sweeps sweeps run at
        // the looser dav_rtol_warm (opt-in; 0 = off), the rest at dav_rtol (default
        // 1e-7).
        const double dav_rtol = (compop_cfg().dav_rtol_warm > 0 && sweep < compop_cfg().dav_warm_sweeps)
                                    ? compop_cfg().dav_rtol_warm
                                    : compop_cfg().dav_rtol;
        // Sweep-entry VRAM ledger (profiling>=2): what is HELD as the sweep begins — the figure
        // that decides whether the coming mid-chain bonds keep their formed sets resident. A
        // climb across sweeps here is a retention bug's first symptom.
        if (profiling >= 2 && use_gpu && root) {
            std::fprintf(stderr,
                         "  [vram3] sweep %d entry: free %.0f of %.0f MB · mv-pool %.0f · "
                         "scratch %.0f · staging %.0f · cd %.0f · ab %.0f · stash %.0f MB"
                         "\n",
                         sweep + 1,
                         gpu_free_vram_bytes() / 1048576.0,
                         gpu_total_vram_bytes() / 1048576.0,
                         gpu_bs_pool_bytes() / 1048576.0,
                         gpu_region_scratch_bytes() / 1048576.0,
                         gpu_hr_staging_bytes() / 1048576.0,
                         cd_ctx.resident_bytes() / 1048576.0,
                         store.ab_ctx().resident_bytes() / 1048576.0,
                         ops.stash_mb());
        }
        // Per-sweep summary: snapshot every accumulator at the sweep top; the delta at the bottom
        // (emit_summary) is THIS sweep's cost. Reads are cheap (once/sweep) — no perf impact.
        ProfSnap sw_a;
        if (prof)
            take_snap(sw_a);
        conv.begin_sweep(sweep);
        g_store_dist_peak = g_store_repl_peak = 0.0; // the block-store capacity figures
        g_store_repl_cd = g_store_repl_s = 0.0;
        g_store_stub_cd = g_store_stub_s = 0.0;
        rss_reset(); // peak-RSS-phase tracker (shared, common/rssmark)
        // ONE HALF-SWEEP per iteration, alternating direction (even = forward for a
        // fresh run; dir0 flips a resumed run) — the Block2/Focus sweep-counting
        // convention. Each half visits every bond once; energy, discarded weight
        // and timings are reported per half, labelled with its direction. A run may
        // end on EITHER chain end.
        const bool fwd_half = ((sweep + dir0) % 2 == 0);
        // The measurement visit runs only on the run's last sweep (a forward half,
        // see the guard).
        const bool measuring = measure && fwd_half && sweep == n_sweeps - 1;
        // Perturbative-noise amplitude of THIS sweep (rank-uniform, so the noise mix in the
        // decimation stays collective).
        // Frozen sweeps transport a finished state — never perturbed. Zero (or
        // schedule exhausted) leaves every path byte-identical.
        const double noise_lam = noise.at(sweep, frozen);
        ops.begin_sweep(dav_rtol, noise_lam, sweep); // the guess jitter uses the same amplitude
        step.half(Mirror(fwd_half, K), sweep, measuring, noise_lam);
        report_disk(sweep, fwd_half);
        const double sweep_dw = step.sweep_dw();
        // The sweep's energy against its same-direction predecessor and the stop decision
        // (collective).
        const bool converged = conv.end_sweep(noise_lam, sweep_dw);
        if (prof) { // per-half summary: ALL ranks (collectives inside); rank 0
                    // prints the tree
            const std::string label =
                NoiseSchedule::label(sweep, n_sweeps, fwd_half, noise_lam, opts.cfg.noise_jitter != 0);
            ProfSnap sw_b;
            take_snap(sw_b);
            // During an excluded (mixed-basis) resumed first sweep the run has no energy yet — the
            // sweep's own minimum is shown instead, and said so next to it: the two sides sit at
            // different bond dimensions there, so the effective Hamiltonian is not a projection of
            // H and its lowest eigenvalue is no upper bound. Such a sweep can print BELOW the
            // variational energy, and nothing else in the log would explain it.
            emit_summary(label.c_str(),
                         conv.summary_energy(),
                         sw_a,
                         sw_b,
                         sweep_dw,
                         conv.last_de(),
                         conv.mixed(sweep) ? "not variational: left and right bases sit at different bond "
                                             "dimensions until the resume completes"
                                           : nullptr);
        }
        if (converged) {
            conv.note_converged(n_sweeps, root);
            // The sweep-boundary trim below still runs via the loop exit path — break
            // here would skip it for the final sweep's transients, so trim first.
            malloc_trim_if_supported();
            break;
        }
        // Sweep-boundary trim (UNCONDITIONAL — outside the prof guard, so
        // production runs benefit too). Return the sweep's freed per-bond fh/grow
        // transients to the OS: without it the glibc arena RETAINS them and RSS
        // climbs sweep-over-sweep while only a fraction is live. The sweep boundary
        // is a low point (grow transients freed, little live), and malloc_trim
        // madvise-releases free pages across the WHOLE arena (not just the top), so
        // it reclaims the scattered block-sparse frees. Cheap (once per sweep).
        // Reclaim reported at profiling>=3.
        const double rss_before_trim = deep ? rss_vmrss_mb() : 0.0;
        malloc_trim_if_supported();
        if (deep)
            std::fprintf(stderr,
                         "    [debug] sweep-end RSS %.0f MB -> after malloc_trim %.0f MB "
                         "(drop = reclaimable per-bond churn)\n",
                         rss_before_trim,
                         rss_vmrss_mb());
    }
    RssPhase _teardown("run/teardown"); // names a fault in the run's own wind-down for the crash report
    store.ab_ctx().release_buffer();    // the last bond's A/B window (idle through measurement otherwise)
    conv.fill(res);
    // The final state sits at the END of the last EXECUTED sweep (early convergence stops before
    // n_sweeps - 1): bond K-2 after a forward half, bond 0 after a backward one.
    res.retained_fwd = res.sweeps > 0 && ((res.sweeps - 1 + dir0) % 2 == 0);
    res.retained_bond = res.retained_fwd ? K - 2 : 0;
    conv.warn_unconverged(n_sweeps, root);
    if (prof && root) { // compact run total (the per-sweep summaries above carry
                        // the breakdown)
        const double T_total = now() - t_all0;
        const double t_os = store.save_wait_s();
        const double t_ol = store.load_wait_s();
        std::fprintf(stderr, "\n################## Run total ##################\n");
        std::fprintf(stderr,
                     "  %d sweep(s) + warmup: %.1f s wall · final E %.10f Ha · "
                     "VmHWM %.0f MB\n",
                     res.sweeps,
                     T_total,
                     res.energy,
                     rss_vmhwm_mb());
        if (use_ooc)
            std::fprintf(stderr,
                         "  ooc async residual wait (not hidden behind compute): "
                         "save %.1f · load %.1f s "
                         "(%.0f%% of runtime)\n",
                         t_os,
                         t_ol,
                         T_total > 0 ? 100.0 * (t_os + t_ol) / T_total : 0.0);
        std::fflush(stderr);
    }
    rss_sampler_stop(); // the memory sampler thread ends with the run (atexit
                        // covers exception exits)
    // Session keep-hook: hand the end-of-run state to the caller instead of
    // tearing it down — the retained MPS (isometry chains + final bond-0 Ψ) and
    // the stored blocks (OOC scratch or RAM) back the on-demand measurements
    // (compop/session.hpp). Without a session everything unwinds at return as
    // before (the pager removes the scratch directory).
    if (keep) {
        keep->K = K;
        keep->n_elec = n_elec;
        keep->two_sz = two_sz;
        keep->max_bond = max_bond;
        keep->use_ooc = use_ooc;
        keep->vac = vac;
        keep->isometries_only = false; // the run rebuilt the blocks — a complete state again
        keep->trial_sys = false;
        keep->sym = SymMode::U1; // the labels; unrestricted integrals do not change them
        keep->uhf = fd.uhf;
        keep->order = opts.site_order;
        keep->psi_fwd = res.retained_fwd;
        keep->psi_bond = res.retained_bond;
        store.release(*keep, keep->psi_fwd, keep->psi_bond);
    }
    return res;
}

RunOptions RunOptions::from_env() {
    RunOptions o; // o.cfg is already environment-initialized (default member
                  // initializer)
    if (const char *e = std::getenv("COMPOP_SYM"))
        o.sym = sym_mode_from_name(e);
    const auto on = [](const char *name) {
        const char *e = std::getenv(name);
        return e && *e && std::strcmp(e, "0") != 0;
    };
    o.gpu = on("COMPOP_GPU");
    o.ooc = on("COMPOP_OOC");
    // profiling is a Python-kwarg-only knob (int 0-3) — intentionally NOT read
    // from the environment.
    if (const char *e = std::getenv("COMPOP_WARMUP_BOND"))
        o.warmup_bond = std::atoi(e);
    if (const char *e = std::getenv("COMPOP_E_CONV"))
        o.e_conv = std::atof(e);
    if (const char *e = std::getenv("COMPOP_GPU_DEVICE"))
        o.gpu_device = std::strcmp(e, "auto") == 0 ? kGpuDeviceAuto : std::atoi(e);
    // gpu_chunk_doubles / plan_batch / n_threads / scratch_dir stay at defaults
    // (0/0/0/""): the U/V and batch env overrides live in cfg
    // (COMPOP_GPU_CHUNK_DOUBLES / COMPOP_PLAN_BATCH), the thread count inherits
    // OMP_NUM_THREADS, and the pager resolves COMPOP_SCRATCH itself.
    return o;
}

RunResult run_dmrg(const FCIDUMP &fd, int n_elec, int two_sz, int max_bond, int n_sweeps) {
    return run_dmrg(fd, n_elec, two_sz, max_bond, n_sweeps, RunOptions::from_env());
}

} // namespace compop
