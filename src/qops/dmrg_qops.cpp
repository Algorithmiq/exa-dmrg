#include "qops/dmrg_qops.hpp"

#include <malloc.h>  // malloc_trim: return the warm-up's freed transient to the OS before the sweep

#include <algorithm>
#include <filesystem>  // per-sweep OOC scratch-directory size in the profiling summary
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>

#include "qops/bsprof.hpp"
#include "common/cprof.hpp"
#include "qops/cuda_comp.hpp"  // gpu_bs_vram_peak_bytes()
#include "common/cuda_runtime.hpp"  // cuda_available
#include "common/rssmark.hpp"       // host RSS peak attribution (shared with comp apply_bs)
#include "qops/cuda_gemm.hpp"
#include "common/linalg.hpp"
#include "common/matrix.hpp"
#include "qops/async_ooc.hpp"    // async write-back + prefetch (complementary-operator §3, Fig. 1c)
#include "qops/block_pager.hpp"  // out-of-core renorm-block paging
#include "qops/dotblocks.hpp"  // build_env_dotblocks / materialize_env / project_env_dotblocks (warm-up)
#include "qops/comp.hpp"
#include "qops/renorm_bs.hpp"  // BlockC, blockc_from_dense, predict_*_bs (block-sparse renorm)
#include "qops/qops.hpp"

// Drive BLAS threading explicitly. The one-time warm-up (the block-sparse grow_renorm_left_bs + the
// dense per-sector eigh of the block Hamiltonian, not OpenMP-parallelized) benefits from threaded
// BLAS, but the sweep pins BLAS to ONE thread because we parallelize the block-sparse grow/Krylov
// ourselves with OpenMP — threaded BLAS nested inside those regions would oversubscribe. OpenBLAS only
// (weak symbol: absent under a different BLAS → the call is a no-op). matrix.cpp pins to 1 at load; we
// bump it just for warm-up.
extern "C" void openblas_set_num_threads(int) __attribute__((weak));

namespace dmrg {

namespace {
inline void set_blas_threads(int n) { if (openblas_set_num_threads) openblas_set_num_threads(n); }

// Host resident-memory peak attribution (VmHWM value + which sub-phase drives it) lives in
// common/rssmark: rss_vmhwm_mb / rss_vmrss_mb / rss_mark / rss_peak_* / rss_reset / rss_set_ops_snapshot.
// Shared so the matvec (comp apply_bs) can also mark the fh+plan transient — the true peak the coarse
// per-phase sampling missed (peak-RSS < VmHWM).

// --- Host-memory attribution (DMRG_QOPS_MEM): per-bond byte breakdown of the dominant ---
// host structures, to pin down what scales the RAM at high M. All counts are STORED doubles
// (block-sparse footprint, BlockSparseOp::elems()); ×8 = bytes.
struct RbB { std::size_t cd = 0, A = 0, B = 0, P = 0, Q = 0, S = 0, H = 0;
             std::size_t total() const { return cd + A + B + P + Q + S + H; } };
RbB renorm_doubles(const RenormBlock& X) {  // a persistent renorm block (OOC-paged across bonds)
    RbB r;
    for (const auto& cs : X.cre) for (const auto& o : cs) r.cd += o.elems();
    for (const auto& cs : X.des) for (const auto& o : cs) r.cd += o.elems();
    for (const auto& kv : X.A.m) r.A += kv.second.elems();
    for (const auto& kv : X.B.m) r.B += kv.second.elems();
    for (const auto& kv : X.P.m) r.P += kv.second.elems();
    for (const auto& kv : X.Q.m) r.Q += kv.second.elems();
    for (const auto& kv : X.S.m) r.S += kv.second.elems();
    r.H = X.H.elems();
    return r;
}
std::size_t dotop_doubles(const DotOp& o) {  // one dot-extended operator (16 block-sparse dot-blocks)
    std::size_t n = 0;
    for (const auto& b : o.blk) n += b.elems();
    for (const auto& f : o.facs) n += f.block.elems() + f.dot.data().size();
    return n;
}
template <class DotOps>  // SysDotOps / EnvDotOps share field names → one template covers both
std::size_t dotops_doubles(const DotOps& s) {
    std::size_t n = dotop_doubles(s.H);
    for (const auto& kv : s.cre) n += dotop_doubles(kv.second);
    for (const auto& kv : s.S)   n += dotop_doubles(kv.second);
    for (const auto& kv : s.A)   n += dotop_doubles(kv.second);
    for (const auto& kv : s.B)   n += dotop_doubles(kv.second);
    for (const auto& kv : s.P)   n += dotop_doubles(kv.second);
    for (const auto& kv : s.Q)   n += dotop_doubles(kv.second);
    return n;
}

// --- [MEMTOT] full host-memory composition (the [MEM] line covers only operators). The question:
// is the host footprint per-bond (fh + Davidson subspace → OOC-friendly, fits a fat node) or
// per-all-bonds (resident operators/warm-starts/BlockC that OOC does NOT page down → the wall)? ---
std::size_t dbv_doubles(const DotBlockVec& v) {
    std::size_t n = 0;
    for (const BlockVec& b : v.blk) n += static_cast<std::size_t>(b.stored());
    return n;
}
std::size_t blockc_doubles(const BlockC& c) {
    std::size_t n = 0;
    for (const BlockSparseOp& s : c.slice) n += s.elems();
    return n;
}
double g_dav_peak_doubles = 0.0;  // peak Davidson subspace (Σ V + Σ W stored), reset/reported per sweep
double g_fh_peak_doubles = 0.0;   // peak per-bond fh (dot-extended matvec operators), reset/reported per sweep


// Block-sparse Davidson: identical algorithm to davidson_ground, but the wavefunction and the
// whole Krylov subspace are DotBlockVec (only the target-sector blocks exist — the mask is
// structural, hence free). matvec = CompBatched::apply_bs; `diag` is the preconditioner diagonal
// as a DotBlockVec with the SAME canonical block structure. This is the RAM win: the subspace
// holds the wavefunction block-sparse instead of dense 4M_L×4M_R. Psi is the warm-start guess
// (canonical structure, possibly zero → randomized) and receives the converged vector.
double davidson_ground_bs(const std::function<DotBlockVec(const DotBlockVec&)>& matvec,
                          const DotBlockVec& diag, DotBlockVec& Psi, int max_it = 120) {
    // The caller passes a guess already in the matvec's canonical block structure (or empty), so
    // every subspace vector shares one structure and the index-aligned dot/axpy stay valid.
    DotBlockVec v = Psi;
    auto randomize = [&] {
        unsigned long sd = 12345;
        for (auto& blk : v.blk)
            for (auto& bk : blk.blocks)
                for (double& x : bk.m.data()) {
                    sd ^= sd << 13; sd ^= sd >> 7; sd ^= sd << 17;
                    x = (sd % 20001) / 10000.0 - 1.0;
                }
    };
    double nr = norm(v);
    if (nr < 1e-300) { randomize(); nr = norm(v); }  // stale/empty guess
    if (nr < 1e-300) { Psi = v; return 1e18; }        // empty in-sector (no blocks)
    scal(v, 1.0 / nr);

    std::vector<DotBlockVec> V, W;
    const double rtol = 1e-7;
    const int maxdim = 40;
    double lam = 0.0;
    DotBlockVec x, Hx;
    const bool prof = bsprof_on();
    for (int it = 0; it < max_it; ++it) {
        DotBlockVec w = matvec(v);  // pack/H2D/gemm/kern/D2H/unpack timed inside (BsProf)
        const double tk = prof ? bsprof_now() : 0.0;  // matvec done → Krylov (host) work starts
        const auto add_kry = [&] { if (prof) bsprof_add(BsPhase::Krylov, bsprof_now() - tk); };
        V.push_back(v);
        W.push_back(w);
        const int k = static_cast<int>(V.size());
        if (prof) {  // track the peak Davidson subspace footprint (V+W) for [MEMTOT]
            std::size_t sub = 0;
            for (const DotBlockVec& vv : V) sub += dbv_doubles(vv);
            for (const DotBlockVec& ww : W) sub += dbv_doubles(ww);
            if (static_cast<double>(sub) > g_dav_peak_doubles) g_dav_peak_doubles = static_cast<double>(sub);
        }
        DenseMatrix Hss(k, k, 0.0);
        // k² independent inner products (distinct Hss(i,j) → no race). Parallelize the outer pair
        // only once there is enough work for the team (k²≥16); below that the inner dot's own
        // 16-way parallelism does the job (and nested regions would just serialize).
#pragma omp parallel for collapse(2) schedule(static) if (k >= 4)
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j) Hss(i, j) = dot(V[i], W[j]);
        std::vector<double> ev;
        DenseMatrix S;
        eigh(Hss, ev, &S);
        lam = ev[0];
        x = V[0]; scal(x, S(0, 0));
        Hx = W[0]; scal(Hx, S(0, 0));
        for (int i = 1; i < k; ++i) { axpy(x, S(i, 0), V[i]); axpy(Hx, S(i, 0), W[i]); }
        DotBlockVec r = Hx;
        axpy(r, -lam, x);  // r = H·x − λ·x
        const double rn = norm(r);
        // Converge on the true residual only. The |Δλ| early-stop (used by the dense Davidson) can
        // false-plateau here: block-sparse arithmetic builds the Krylov subspace slightly
        // differently and λ can stall for one step above the ground state, locking onto an excited
        // state — which then corrupts the decimation and the whole sweep.
        if (rn < rtol) { add_kry(); break; }
        // Diagonal preconditioner t = r / (diag − λ); t and diag share the canonical structure.
        DotBlockVec t = r;
#pragma omp parallel for schedule(dynamic, 1)  // distinct t.blk[bi] → no race
        for (int bi = 0; bi < 16; ++bi)
            for (std::size_t b = 0; b < t.blk[bi].blocks.size(); ++b) {
                auto& td = t.blk[bi].blocks[b].m.data();
                const auto& dd = diag.blk[bi].blocks[b].m.data();
                for (std::size_t e = 0; e < td.size(); ++e) {
                    double den = dd[e] - lam;
                    if (std::fabs(den) < 1e-6) den = den < 0 ? -1e-6 : 1e-6;
                    td[e] /= den;
                }
            }
        if (k >= maxdim) { V.clear(); W.clear(); V.push_back(x); W.push_back(Hx); }  // restart
        for (int pass = 0; pass < 2; ++pass)  // modified Gram–Schmidt, twice
            for (const auto& u : V) { const double c = dot(t, u); axpy(t, -c, u); }
        const double tn = norm(t);
        if (tn < 1e-12) { add_kry(); break; }
        scal(t, 1.0 / tn);
        v = t;
        add_kry();
    }
    Psi = x;
    return lam;
}

// Sector-resolved eigenvector selection. A is symmetric and block-diagonal in the
// (N,2Sz) sectors of `qn` (a density matrix ΨΨᵀ/ΨᵀΨ, or a block Hamiltonian). We
// diagonalize EACH sector separately and keep the M extreme eigenvectors across all
// sectors (largest weight for a density matrix, lowest energy for H). Each kept
// column then lives entirely in ONE sector → the renormalized states carry a DEFINITE
// quantum number. This is essential for the block-sparse matvec: diagonalizing the
// full A instead would let LAPACK mix cross-sector-degenerate eigenvectors (e.g. the
// ±Sz sectors of a spin-symmetric ρ), corrupting the qn labels and the routing.
}  // namespace (sector_vecs has external linkage: declared in dmrg_qops.hpp, used by the
   // decimate_sys_bs bit-exactness test as the dense reference)
DenseMatrix sector_vecs(const DenseMatrix& A, const std::vector<SZ>& qn, int M,
                        bool lowest) {
    const int n = A.rows();
    // group basis indices by quantum number
    std::vector<SZ> sq;
    std::vector<std::vector<int>> idx;
    for (int i = 0; i < n; ++i) {
        int s = -1;
        for (int k = 0; k < (int)sq.size(); ++k) if (sq[k] == qn[i]) { s = k; break; }
        if (s < 0) { s = (int)sq.size(); sq.push_back(qn[i]); idx.emplace_back(); }
        idx[s].push_back(i);
    }
    struct Pick { double val; int sec, col; };
    std::vector<Pick> picks;
    std::vector<DenseMatrix> Vs(sq.size());
    for (int s = 0; s < (int)sq.size(); ++s) {
        const auto& id = idx[s];
        const int d = (int)id.size();
        DenseMatrix sub(d, d, 0.0);
        for (int a = 0; a < d; ++a)
            for (int b = 0; b < d; ++b) sub(a, b) = A(id[a], id[b]);
        std::vector<double> w;
        eigh(sub, w, &Vs[s]);  // ascending
        for (int k = 0; k < d; ++k) picks.push_back({w[k], s, k});
    }
    std::sort(picks.begin(), picks.end(), [&](const Pick& a, const Pick& b) {
        return lowest ? a.val < b.val : a.val > b.val;
    });
    const int keep = std::min(M, n);
    // Group the kept states by sector (stable) so the renormalized basis is
    // sector-CONTIGUOUS. The kept SET is unchanged (same M extreme eigenvectors) — this
    // is a basis permutation (energies invariant) that lets the dot-block matvec use
    // contiguous sector sub-blocks (no gather/scatter).
    std::stable_sort(picks.begin(), picks.begin() + keep,
                     [](const Pick& a, const Pick& b) { return a.sec < b.sec; });
    DenseMatrix C(n, keep, 0.0);
    for (int c = 0; c < keep; ++c) {
        const Pick& p = picks[c];
        const auto& id = idx[p.sec];
        for (int a = 0; a < (int)id.size(); ++a) C(id[a], c) = Vs[p.sec](a, p.col);
    }
    return C;
}
namespace {  // reopen internal-linkage helpers
// Warm-up truncation: no wavefunction yet, so we keep low-energy eigenstates of the block
// Hamiltonian. A naive "M globally-lowest" keeps states near the BLOCK's own energy minimum
// (≈ half-filling), which OVERSHOOTS the global target particle number for systems below half
// filling (e.g. 6-31G N2: target 39%) — the superblock's target (N,2Sz) sector then becomes
// unreachable (empty) and Davidson returns nothing. Fix (standard DMRG warm-up): a chemical-
// potential shift — keep the M lowest of (E − μ·N) with μ ≈ dE_min/dN at the proportional block
// filling n_target. The minimum of (E − μN) sits at n_target, so the kept states center on the
// target filling (with the natural curvature spread). Applied at EVERY warm-up step, this keeps
// the whole leftward-grown chain proportional instead of drifting up to half-filling.
DenseMatrix lowest_h_eigvecs(const DenseMatrix& H, int M, const std::vector<SZ>& qn, int n_target) {
    const int n = H.rows();
    if (n <= M) return DenseMatrix();  // keep all (lossless)

    std::vector<SZ> sq;
    std::vector<std::vector<int>> idx;
    for (int i = 0; i < n; ++i) {
        int s = -1;
        for (int k = 0; k < (int)sq.size(); ++k) if (sq[k] == qn[i]) { s = k; break; }
        if (s < 0) { s = (int)sq.size(); sq.push_back(qn[i]); idx.emplace_back(); }
        idx[s].push_back(i);
    }
    struct Pick { double val; int sec, col; };
    std::vector<Pick> picks;
    std::vector<DenseMatrix> Vs(sq.size());
    std::map<int, double> emin;  // lowest block-H eigenvalue per particle number N
    for (int s = 0; s < (int)sq.size(); ++s) {
        const auto& id = idx[s];
        const int d = (int)id.size();
        DenseMatrix sub(d, d, 0.0);
        for (int a = 0; a < d; ++a)
            for (int b = 0; b < d; ++b) sub(a, b) = H(id[a], id[b]);
        std::vector<double> w;
        eigh(sub, w, &Vs[s]);
        auto it = emin.find(sq[s].n);
        if (it == emin.end() || w[0] < it->second) emin[sq[s].n] = w[0];
        for (int k = 0; k < d; ++k) picks.push_back({w[k], s, k});
    }
    // μ = central-difference slope of E_min(N) around the N closest to n_target.
    double mu = 0.0;
    const std::vector<std::pair<int, double>> en(emin.begin(), emin.end());  // sorted by N
    if (en.size() >= 2) {
        int c = 0;
        for (int i = 1; i < (int)en.size(); ++i)
            if (std::abs(en[i].first - n_target) < std::abs(en[c].first - n_target)) c = i;
        const int lo = std::max(0, c - 1), hi = std::min((int)en.size() - 1, c + 1);
        if (hi > lo) mu = (en[hi].second - en[lo].second) / double(en[hi].first - en[lo].first);
    }
    // Coverage-first selection. A plain global (E − μN) cut COLLAPSES the kept particle-number
    // range to a single N sector at low M (measured: benzene CAS(8,8) M=12 keeps env N[7,7] where
    // the lossless block spans N[5,9]) → the wavefunction cannot represent the ground state's
    // block entanglement → local-minimum trap. Instead fill the basis ROUND-ROBIN over particle
    // numbers N (ordered by |N − n_target|), taking each N's lowest-(E − μN) state in turn, so the
    // kept basis spans the full N-range from the first round. Within an N, states are taken in
    // (E − μN) order (favouring the relevant 2Sz). Sector-complete seed (NOT noise): legitimate
    // block-H eigenvectors, only SELECTED to preserve the particle-number spread.
    auto score = [&](const Pick& p) { return p.val - mu * sq[p.sec].n; };
    std::map<int, std::vector<int>> byN;  // particle number N → pick indices, lowest-score first
    for (int i = 0; i < (int)picks.size(); ++i) byN[sq[picks[i].sec].n].push_back(i);
    for (auto& kv : byN)
        std::sort(kv.second.begin(), kv.second.end(),
                  [&](int a, int b) { return score(picks[a]) < score(picks[b]); });
    std::vector<int> Norder;  // particle numbers ordered by relevance |N − n_target|
    for (const auto& kv : byN) Norder.push_back(kv.first);
    std::sort(Norder.begin(), Norder.end(), [&](int a, int b) {
        const int da = std::abs(a - n_target), db = std::abs(b - n_target);
        return da != db ? da < db : a < b;
    });
    const int keep = std::min(M, n);
    std::vector<int> chosen;  // pick indices, round-robin over N
    chosen.reserve(keep);
    std::map<int, int> cursor;  // next unused index per N
    while ((int)chosen.size() < keep) {
        bool any = false;
        for (int N : Norder) {
            if ((int)chosen.size() >= keep) break;
            const std::vector<int>& lst = byN[N];
            int& c = cursor[N];
            if (c < (int)lst.size()) { chosen.push_back(lst[c++]); any = true; }
        }
        if (!any) break;  // all N exhausted (keep ≤ n, so this only trips at full coverage)
    }
    std::stable_sort(chosen.begin(), chosen.end(),  // sector-contiguous kept basis
                     [&](int a, int b) { return picks[a].sec < picks[b].sec; });
    DenseMatrix C(n, (int)chosen.size(), 0.0);
    for (int c = 0; c < (int)chosen.size(); ++c) {
        const Pick& p = picks[chosen[c]];
        const auto& id = idx[p.sec];
        for (int a = 0; a < (int)id.size(); ++a) C(id[a], c) = Vs[p.sec](a, p.col);
    }
    return C;
}

}  // namespace

double run_dmrg_qops(const FCIDUMP& fd, int n_elec, int two_sz, int max_bond,
                     int n_sweeps, const QopsOptions& opts) {
    const int K = fd.norb;
    const Integrals ints{&fd};
    if (opts.n_threads > 0) omp_set_num_threads(opts.n_threads);  // else inherit OMP_NUM_THREADS
    // Bound host RSS against glibc arena retention. The per-bond build_comp transient (fh — tens of GB
    // at high M: ~25 GB at benzene M=2000, ~43 GB at M=3000) is built and freed EVERY bond, but glibc's
    // DYNAMIC mmap threshold ratchets up as large blocks are freed (it bets on reuse), so freed operator
    // blocks fall back into the arena and accumulate instead of returning to the OS — RSS ran ~2× the
    // live working set (M=2000: VmHWM 99 GB vs 47 GB accounted; M=3000: 198 vs 90 GB). Pinning a FIXED
    // M_MMAP_THRESHOLD disables that ratchet: every block above it is mmap'd and munmap'd straight back
    // to the OS on free. 1 MB catches the byte-dominant operator blocks (d_max² sector blocks) while the
    // many tiny block-sparse pieces stay in the arena; M_TRIM_THRESHOLD returns the arena top eagerly.
    mallopt(M_MMAP_THRESHOLD, 1 << 20);
    mallopt(M_TRIM_THRESHOLD, 16 << 20);
    // OFF by default: capping the glibc arena count (M_ARENA_MAX) was measured to NOT reduce the retention
    // (A100 M=1500: at-peak retained 6.5→6.2 GB unchanged) — so the ~6 GB is INTRA-arena fragmentation of
    // the tiny block-sparse frees, not multi-arena proliferation, and consolidating arenas does not help
    // (and risks alloc-lock contention in the OMP-parallel build/grow). Kept as opt-in knobs for experiments:
    // DMRG_QOPS_ARENAS caps the arena count; DMRG_QOPS_MMAP_KB lowers the mmap threshold so more small blocks
    // return to the OS on free (fewer stay in the arena) at the cost of more mmap/munmap syscalls.
    if (const char* e = std::getenv("DMRG_QOPS_ARENAS")) { const int v = std::atoi(e); if (v > 0) mallopt(M_ARENA_MAX, v); }
    if (const char* e = std::getenv("DMRG_QOPS_MMAP_KB")) { const long kb = std::atol(e); if (kb > 0) mallopt(M_MMAP_THRESHOLD, static_cast<int>(kb << 10)); }
    // Profiling verbosity (opts.profiling, Python-kwarg only): 1 = warmup + per-sweep summary
    // (mem/VRAM + a per-sweep timing tree), 2 = + per-bond blocks, 3 = + deep debug (hashes, arena
    // fragmentation, plan signatures). prof gates the per-phase timers/summaries; per_bond the bond
    // blocks; deep the diagnostic extras.
    const int profiling = opts.profiling;
    const bool prof = profiling >= 1;
    const bool per_bond = profiling >= 2;
    const bool deep = profiling >= 3;
    // Opt-in device-resident block-sparse path (GpuCompBs matvec + GPU renormalization). Falls back
    // to the CPU block-sparse executor automatically when no GPU is present, so the flag is safe to
    // leave set (the CPU executor is also the bit-exact verification oracle for the GPU path).
    const bool use_gpu = opts.gpu && cuda_available();
    // Stage 3 comp-op device forming (comp_shell): on by default on the GPU path. DMRG_COMP_NO_COMPSHELL=1
    // forces the materialized build (comp-ops built + uploaded on the host, GPU never forms) — same binary,
    // so an A100 A/B toggles Stage 3 in isolation (build_comp / matvec forming cost + VRAM).
    const bool comp_shell = use_gpu && std::getenv("DMRG_COMP_NO_COMPSHELL") == nullptr;
    bsprof_set_enabled(prof);   // drive the fine-grained bs+GPU profiler from the option, not the env
    cprof_set_enabled(prof);    // and the host construction profiler (grow/build breakdown)
    gpu_res_prof_set_enabled(prof);  // and the GROW's GPU device-time split (resident executor)
    prof_set_level(profiling);  // shared level so the scattered per-bond markers gate at >=2 / >=3
    auto now = [] {
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double T_warm = 0, T_build = 0, T_mv = 0, T_decimate = 0, T_grow = 0, T_predict = 0;
    // formPQ executor share (the wastack runs inside gpu_resident_batched_gemm, whose g_res
    // brackets are GLOBAL — without this capture they pollute the GROW row's GPU/IO split and
    // formPQ itself has no split). [h2d, gemm, kern, d2h, host-prep] + its GEMM flops.
    double T_fpq_rg[5] = {0, 0, 0, 0, 0}, T_fpq_flops = 0;
    double T_build_comp = 0, T_build_batched = 0;  // split of T_build (complementary-op build vs specs)
    double T_ooc_save = 0, T_ooc_load = 0;  // out-of-core disk I/O (the wait that async would hide)
    const double t_all0 = prof ? now() : 0;

    // complementary operators are kept for the FULL complement of a block.
    auto complement = [&](int lo, int hi) {
        std::vector<int> v;
        for (int o = 0; o < K; ++o) if (o < lo || o > hi) v.push_back(o);
        return v;
    };
    // Lblk[k] = renormalized block {0..k}; Rblk[k] = block {k..K-1}.
    std::vector<RenormBlock> Lblk(K), Rblk(K);
    // Snapshot the accounted resident operators (Σ over all blocks) on demand, so rss_mark can
    // record operators-AT-the-peak (vs the end-of-sweep [MEMTOT] number) — to tell whether the
    // peak RSS is operators or an uncounted transient.
    rss_set_ops_snapshot([&]() -> double {
        std::size_t d = 0;
        for (int i = 0; i < K; ++i) d += renorm_doubles(Lblk[i]).total() + renorm_doubles(Rblk[i]).total();
        return d * 8.0 / 1048576.0;
    });
    // Decompose the resident operators AT the RSS peak: WHICH Lblk/Rblk are resident + their sizes + the
    // family split (cd/A/B/P/Q/S/H). Pins the "18 GB operators at the grow peak" — too many resident blocks
    // (OOC not paging) vs a few genuinely-live big ones (X+Y) vs a family (P,Q) dominating.
    rss_set_detail_snapshot([&]() -> std::string {
        RbB tot;
        std::string blocks;
        int nres = 0;
        char buf[48];
        auto MB = [](std::size_t d) { return d * 8.0 / 1048576.0; };
        for (int i = 0; i < K; ++i)
            for (int side = 0; side < 2; ++side) {
                const RbB r = renorm_doubles(side ? Rblk[i] : Lblk[i]);
                if (r.total() == 0) continue;  // paged out
                ++nres;
                tot.cd += r.cd; tot.A += r.A; tot.B += r.B; tot.P += r.P;
                tot.Q += r.Q; tot.S += r.S; tot.H += r.H;
                std::snprintf(buf, sizeof(buf), " %c%d=%.0f", side ? 'R' : 'L', i, MB(r.total()));
                blocks += buf;
            }
        char hdr[256];
        std::snprintf(hdr, sizeof(hdr),
                      "%d resident: cd=%.0f A=%.0f B=%.0f P=%.0f Q=%.0f S=%.0f H=%.0f MB |",
                      nres, MB(tot.cd), MB(tot.A), MB(tot.B), MB(tot.P), MB(tot.Q), MB(tot.S), MB(tot.H));
        return std::string(hdr) + blocks;
    });
    // Block-sparse migration (C2.4): in the block-sparse path the truncation matrices are stored
    // block-sparse (BlockC) instead of dense, and the wavefunction stays a DotBlockVec end-to-end
    // (no dense Ψ). grow_renorm/truncate_block still take a transient dense C (densified locally).
    std::vector<BlockC> CsysBc(K), CenvBc(K);

    // Out-of-core paging (complementary-operator's async out-of-core operator streaming, SPEC §design — here the
    // synchronous variant). In the block-sparse path, page the renormalized blocks to disk so only
    // a sliding window (~2-3 blocks: the carried system/environment block + one transient load) is
    // resident — peak RAM O(1 bond) instead of O(K). Opt-in via DMRG_QOPS_OOC; the dense path and
    // the default in-memory behaviour are untouched (the helpers below are no-ops when off). The
    // truncation matrices (CsysBc/CenvBc) and warm-start guesses stay in RAM for now (stream later
    // if still bound). Invariant: a block is freed only AFTER it is saved, and ensure*() reloads on
    // demand — so over-eviction only costs a reload, never a correctness bug.
    const bool use_ooc = opts.ooc;
    std::unique_ptr<BlockPager> pager;
    std::unique_ptr<AsyncOoc> ooc;  // async write-back + prefetch (complementary-operator §3, Fig. 1c) — hides the disk wait
    if (use_ooc) {
        pager = std::make_unique<BlockPager>(opts.scratch_dir.empty() ? ooc_scratch_root()
                                                                       : opts.scratch_dir);
        // async ON only with DMRG_QOPS_ASYNC_OOC (default OFF → synchronous fallback = the pre-async
        // behaviour that completed at ~32GB). The async path OOM'd at benzene M=1500 — under debug via the
        // per-bond [OOCDBG] ready/pending counts below. Declared AFTER Lblk/Rblk+pager → destroyed first,
        // so ~AsyncOoc drains the queue while the borrowed blocks are still alive.
        ooc = std::make_unique<AsyncOoc>(*pager, std::getenv("DMRG_QOPS_ASYNC_OOC") != nullptr);
    }
    // Async OOC (complementary-operator §3): save() enqueues a background write-back (the block stays resident until freeL/R,
    // which wait_saved() only for the residual not already hidden behind the next bond's compute); ensure()
    // returns a prefetched block (moved out) or falls back to a sync load. The [OOC] wait totals come from
    // the engine's residual save/load waits (what async could NOT hide), not the full I/O. sweep_phase flips
    // true just before the sweep loop; warm-up writes are attributed to T_warm.
    bool sweep_phase = false;
    auto saveL = [&](int i) { if (use_ooc) ooc->save('L', i, Lblk[i]); };
    auto saveR = [&](int i) { if (use_ooc) ooc->save('R', i, Rblk[i]); };
    auto freeL = [&](int i) { if (use_ooc) { ooc->wait_saved('L', i); Lblk[i] = RenormBlock(); } };
    auto freeR = [&](int i) { if (use_ooc) { ooc->wait_saved('R', i); Rblk[i] = RenormBlock(); } };
    auto ensureL = [&](int i) -> RenormBlock& {
        if (use_ooc && Lblk[i].dim() == 0) Lblk[i] = ooc->ensure('L', i);
        return Lblk[i];
    };
    auto ensureR = [&](int i) -> RenormBlock& {
        if (use_ooc && Rblk[i].dim() == 0) Rblk[i] = ooc->ensure('R', i);
        return Rblk[i];
    };
    // The MPS/renorm side of OOC (complementary-operator streams the operator/MPS abstraction, SPEC): the BlockC
    // truncation matrices. The just-built CsysBc[b] / CenvBc[b+1] stays resident through grow +
    // predict, then is persisted (the other sweep direction reloads it) and freed; the cross-bond
    // predict input loads a fresh copy. save/load timed into T_ooc_* like the blocks.
    auto saveFreeCs = [&](int b) {
        if (!use_ooc) return;
        const double t = prof ? now() : 0; pager->save_blockc("Cs", b, CsysBc[b]);
        if (prof && sweep_phase) T_ooc_save += now() - t;
        CsysBc[b] = BlockC();
    };
    auto saveFreeCe = [&](int b) {
        if (!use_ooc) return;
        const double t = prof ? now() : 0; pager->save_blockc("Ce", b, CenvBc[b]);
        if (prof && sweep_phase) T_ooc_save += now() - t;
        CenvBc[b] = BlockC();
    };
    // Fresh copy of a truncation matrix from disk for the cross-bond predict input. A never-built
    // entry (the un-truncated init edge block, e.g. CenvBc[K-1]) has no file → return empty BlockC,
    // matching the default-empty in-memory entry (predict treats it as lossless → no prediction).
    auto loadCe = [&](int b) {
        if (!pager->has("Ce", b)) return BlockC();
        const double t = prof ? now() : 0; BlockC c = pager->load_blockc("Ce", b);
        if (prof && sweep_phase) T_ooc_load += now() - t;
        return c;
    };
    auto loadCs = [&](int b) {
        if (!pager->has("Cs", b)) return BlockC();
        const double t = prof ? now() : 0; BlockC c = pager->load_blockc("Cs", b);
        if (prof && sweep_phase) T_ooc_load += now() - t;
        return c;
    };

    // ---- Profiling summary (profiling>=1): a per-sweep / warmup block with mem/VRAM + a timing tree.
    // ProfSnap captures every cumulative accumulator at a point in time; emit_summary prints the DELTA
    // between two snapshots, so each block shows ONLY that sweep's (or the warmup's) cost. The tree is
    // top-phase → sub-phases, with an exact GPU/CPU/IO split line where the phase mixes resources.
    struct ProfSnap {
        double wall = 0, build = 0, mv = 0, dec = 0, grow = 0, pred = 0, os = 0, ol = 0;
        double bs[11] = {0}, rg[5] = {0}, hp[7] = {0};
        double mvf = 0, gwf = 0;  // cumulative FP64 GEMM flops: matvec (GpuCompBs) / grow (resident executor)
        double fpq[5] = {0}, fpqf = 0;  // formPQ's executor share of rg[] / gwf (grow de-pollution)
        double b_sys = 0, b_env = 0, b_cS = 0, b_cPQ = 0, b_asm = 0, b_fpq = 0, b_fp1 = 0;
        double cs_bs = 0, cs_rec = 0, cs_mat = 0, cq_bs = 0, cq_mat = 0;  // forming sub-splits
        double g_proj = 0, g_fq = 0, g_fp = 0, g_con = 0;
        double g_recipe = 0, g_fexec = 0, g_fmerge = 0, g_fctx = 0, g_funpack = 0;  // gpu_proj internals
    };
    auto take_snap = [&](ProfSnap& s) {
        s.wall = now();
        s.build = T_build; s.mv = T_mv; s.dec = T_decimate; s.grow = T_grow; s.pred = T_predict;
        s.os = use_ooc ? ooc->save_wait_s() : T_ooc_save;
        s.ol = use_ooc ? ooc->load_wait_s() : T_ooc_load;
        bsprof_snapshot(s.bs); gpu_res_prof_seconds(s.rg); gpu_res_prof_hpsplit(s.hp);
        s.mvf = gpu_comp_gemm_flops(); s.gwf = gpu_res_gemm_flops();
        for (int i = 0; i < 5; ++i) s.fpq[i] = T_fpq_rg[i];
        s.fpqf = T_fpq_flops;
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
    };
    // Per-sweep OOC scratch-directory size (sum of the paged block files) — the on-disk footprint OOC trades
    // host RAM for. 0 when OOC is off. Walked once per summary (cheap vs a sweep).
    auto ooc_dir_mb = [&]() -> double {
        if (!use_ooc || !pager) return 0.0;
        std::error_code ec;
        double mb = 0.0;
        for (std::filesystem::recursive_directory_iterator it(pager->dir(), ec), end; !ec && it != end; ++it)
            if (it->is_regular_file(ec)) mb += static_cast<double>(it->file_size(ec)) / 1048576.0;
        return mb;
    };
    auto emit_summary = [&](const char* label, double energy, const ProfSnap& a, const ProfSnap& b) {
        auto dl = [](double x, double y) { return y - x > 0.0 ? y - x : 0.0; };  // clamped delta
        auto MBd = [](std::size_t dd) { return dd * 8.0 / 1048576.0; };
        std::size_t rOps = 0;
        for (int i = 0; i < K; ++i) rOps += renorm_doubles(Lblk[i]).total() + renorm_doubles(Rblk[i]).total();
        std::fprintf(stderr, "\n################## %s summary ##################\n", label);
        if (!std::isnan(energy)) std::fprintf(stderr, "  Energy       %.10f Ha\n", energy);
        std::fprintf(stderr,
                     "  Host RAM     sweep-peak %.0f MB · VmHWM %.0f MB   "
                     "[resident-ops %.0f · fh-peak %.0f · davidson-peak %.0f MB]\n",
                     rss_peak_mb(), rss_vmhwm_mb(), MBd(rOps),
                     MBd(static_cast<std::size_t>(g_fh_peak_doubles)),
                     MBd(static_cast<std::size_t>(g_dav_peak_doubles)));
        // op-pool peak = the meaningful operator VRAM (total peak is dominated by the dynamic U/V budget).
        std::fprintf(stderr, "  VRAM         op-pool peak %.0f MB · total peak %.0f MB\n",
                     gpu_bs_op_peak_bytes() / 1048576.0, gpu_bs_vram_peak_bytes() / 1048576.0);
        if (use_ooc) std::fprintf(stderr, "  OOC scratch  %.0f MB on disk\n", ooc_dir_mb());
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
        // formPQ (M3b on-demand block-P/Q forming): the wastack executor's device brackets are
        // captured per-scope (T_fpq_rg) so this row gets a real GPU/IO/CPU split — and the grow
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
        // gemm row with achieved FP64 throughput (P6): delta flops / gemm seconds. Paper reference:
        // 13-15 TFLOPS on an A100 (FP64 tensor cores) — if we sit far below, chase math mode/batching.
        {
            char tf[32] = "";
            const double df = dl(a.mvf, b.mvf);
            if (mv_gemm > 0.05 && df > 0) std::snprintf(tf, sizeof(tf), "(%.2f TFLOPS)", df / 1e12 / mv_gemm);
            if (mv_gemm > 0.05) row(2, "gemm", "[GPU]", mv_gemm, tf);
        }
        kid(2, "kern", "[GPU]", mv_kern);
        kid(2, "transfer", "[IO]", mv_xfer);
        // host split from the bsprof buckets (Pack/Unpack/Krylov + the once-per-bond plan/ctor
        // phases) — the 280 s "host" blob at M=3000 was unattributed without these rows.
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
        // grow [GPU·CPU·IO] — renormalization; sub-phases as children (gpu_proj's internals nested one deeper),
        // resource split echoed inline on the header (device gemm+kern / transfer / host-prep)
        const double d_grow = dl(a.grow, b.grow);
        const double g_proj = dl(a.g_proj, b.g_proj), g_fq = dl(a.g_fq, b.g_fq),
                     g_fp = dl(a.g_fp, b.g_fp), g_con = dl(a.g_con, b.g_con);
        // De-pollute: the executor counters are global — subtract formPQ's captured share so
        // this row shows the GROW's own device/transfer time only.
        auto nz = [](double x) { return x > 0.0 ? x : 0.0; };
        const double gr_gpu = nz(dl(a.rg[1], b.rg[1]) + dl(a.rg[2], b.rg[2]) - f_gemm - f_kern),
                     gr_xfer = nz(dl(a.rg[0], b.rg[0]) + dl(a.rg[3], b.rg[3]) - f_h2d - f_d2h);
        split(sbuf, sizeof(sbuf), gr_gpu, gr_xfer, d_grow);
        {  // P6: grow GEMM throughput appended to the resource split (rg[1] = the executor's gemm s)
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
    };
    ProfSnap snap_run0;  // baseline before the warm-up (all accumulators ≈ 0)
    if (prof) take_snap(snap_run0);

    // Warm-up: build all right blocks by growing leftward from {K-1}, capping each
    // freshly grown (4*M) block back to M via the block-Hamiltonian low-energy basis.
    // This keeps the warm-up O(M) instead of the intractable lossless 4^(K-k). This is the dense
    // path (not yet OpenMP-parallelized), so let BLAS use threads here; the sweep resets it to 1.
    set_blas_threads(omp_get_max_threads());
    const double tw0 = prof ? now() : 0;
    Rblk[K - 1] = init_renorm_block(K - 1, ints, complement(K - 1, K - 1));
    saveR(K - 1);  // OOC: persist every R block; the sweep reloads them on demand
    const bool dbg_warm = std::getenv("DMRG_QOPS_DEBUG") != nullptr;
    // Warm-up seed dimension cap (DMRG_QOPS_WARMUP_BD / QopsOptions::warmup_bond). The warm-up is only
    // a seed for the first sweep, so capping it below max_bond avoids the lossless "knee" block whose
    // cost is ∝dim² (~10 GB at dim 1024, intractable at 4096) without changing the final (variational)
    // energy — the sweep refines the basis to max_bond regardless. 0 = use max_bond (no cap).
    const int warmup_cap = opts.warmup_bond > 0 ? std::min(opts.warmup_bond, max_bond) : max_bond;
    for (int k = K - 2; k >= 1; --k) {
        // Target block filling proportional to the global target: block {k..K-1} has (K-k) of the K
        // orbitals, so n_target = round(n_elec·(K-k)/K). Keeps the warm-up chain proportional.
        const int n_target = (int)std::lround(double(n_elec) * (K - k) / K);
        const RenormBlock& Xr = ensureR(k + 1);
        std::vector<SZ> rawqn;  // freshly-grown (untruncated) 4M-basis QN — only for the [DBG] line
        int rawdim = 0;
        // Warm-up grows R leftward and caps each block to the seed dimension. Build ONLY the block
        // Hamiltonian (only_h — one operator, not the full O(K²) qops set, Eq. 19), densify it for the
        // per-sector eigh (decimation is on CPU per the paper, §3 "the decimation step is simply done on
        // CPU"), derive the chemical-potential basis C, then grow via the fused grow_renorm_left_bs
        // (build + per-operator Cᵀ·O·C projection, Eqs. 15-18, so the full 4M-dim operator set is never
        // materialized). Covers both truncating (4·dim > cap) and lossless (4·dim ≤ cap) steps: a lossless
        // C keeps all 4·dim states but is non-empty, so the fused build still runs.
        double tp = prof ? now() : 0;  // attribute the warm-up to the same phase timers as the sweep, so
        const EnvDotOps Hs = build_env_dotblocks(Xr, k, ints, complement(k, K - 1),  // its summary tree reads
                                                 /*with_factors=*/false, /*sys_normal=*/true,  // the same way
                                                 /*both=*/true, /*only_h=*/true);
        if (prof) { T_build += now() - tp; tp = now(); }
        const DenseMatrix Cd = lowest_h_eigvecs(materialize_env(Hs.H), warmup_cap, Hs.qn, n_target);
        CenvBc[k] = blockc_from_dense(Cd, Hs.qn, Xr.dim(), /*sysSide=*/false);
        if (prof) { T_decimate += now() - tp; tp = now(); }
        Rblk[k] = grow_renorm_left_bs(Xr, k, ints, complement(k, K - 1), CenvBc[k]);
        if (prof) T_grow += now() - tp;
        if (dbg_warm) { rawqn = Hs.qn; rawdim = static_cast<int>(Hs.qn.size()); }
        if (dbg_warm) {  // warm-up sector-coverage diagnostic
            auto nrange = [](const std::vector<SZ>& qn) {
                int lo = 1 << 30, hi = -(1 << 30);
                for (const SZ& q : qn) { lo = std::min(lo, q.n); hi = std::max(hi, q.n); }
                return std::pair<int, int>{lo, hi};
            };
            const auto [rlo, rhi] = nrange(rawqn);
            const auto [klo, khi] = nrange(Rblk[k].qn);
            std::fprintf(stderr,
                         "[DBG] Rblk[%2d]={%2d..%d} raw dim=%5d N[%d,%d] -> kept dim=%4d N[%d,%d]\n",
                         k, k, K - 1, rawdim, rlo, rhi, Rblk[k].dim(), klo, khi);
        }
        saveR(k);
        freeR(k + 1);  // predecessor done (on disk); keep only the freshly grown Rblk[k] resident
        saveFreeCe(k);  // OOC: persist the warm-up truncation matrix; forward predict reloads it
    }
    Lblk[0] = init_renorm_block(0, ints, complement(0, 0));
    saveL(0);
    freeL(0);   // loaded on demand at forward bond 1
    freeR(1);   // last warm-up block, on disk; the sweep loads R blocks on demand
    if (prof) {
        T_warm += now() - tw0;
        // The warm-up is the phase that OOMs / stalls at large M, so its summary doubles as the "not
        // stuck" progress marker (mem/VRAM is the key info here — the limiter at high bond dimension).
        ProfSnap snap_w;
        take_snap(snap_w);
        emit_summary("Warmup", std::nan(""), snap_run0, snap_w);
    }
    // Return the warm-up's freed-but-retained heap to the OS before the sweep: the warm-up is a clean
    // phase boundary (its grow transients are freed, little is live), so malloc_trim reclaims them
    // (measured ~5.6 GB → 0.27 GB at benzene M=1000) and the sweep starts at its true floor instead of
    // inheriting the warm-up high-water. (Per-bond trim DURING the sweep does not help — there the
    // freed memory is fragmented among the live operators and cannot be returned to the OS.)
    malloc_trim(0);
    set_blas_threads(1);  // sweep: our OpenMP parallelizes grow/Krylov; keep BLAS single-threaded

    // Two centre sites at (b, b+1): system {0..b-1}, env {b+2..K-1}; superblocks
    // sysSuper={0..b}, envSuper={b+1..K-1}. SVD of Ψ splits the b|b+1 bond.
    // Vacuum boundary block: the "L block" of bond 0 and the "R block" of bond K-2, so the
    // edge bonds run through the same complementary-operator dot-block path as the interior (no separate edge
    // kernel). Complementary ops for every orbital (a superset of what any edge bond requests).
    const RenormBlock vac = init_vacuum_block(complement(-1, -1));

    // G1 (no grow operator round-trip): a 2-slot device-resident ping-pong. Each GPU grow KEEPS its output
    // block's A,B resident in one slot; the NEXT grow REFERENCES it as the projection source instead of
    // re-staging+re-uploading them (the staging-concat the complementary-operator model eliminates by keeping renormalized
    // operators on the GPU). g1prev = the slot holding the last-grown block; g1prevBond = its block index
    // (a valid source only for the immediately-adjacent grow in the chain — reset at each sweep-half
    // boundary where the chain breaks, and whenever a stash did not fit the VRAM budget). Buffers persist
    // across sweeps (reused). The idle stash sits resident through the intervening Davidson; at M=1500 on a
    // 64 GB A100 the two ~5 GB slots fit under the ~26 GB matvec peak (the adaptive U/V budget sees the
    // reduced free VRAM and sizes down automatically).
    GpuBondCtx g1slot[2];
    // D1a (formPQ ctx-resident, step 1): the on-demand block-P/Q forming uploads the comp
    // side's A/B sources and forms P/Q on the device anyway — keep that upload as a PERSISTENT
    // per-bond ctx and register the freshly formed P/Q blocks in it too, so the matvec ctor
    // REFERENCES all of them instead of re-uploading ~GBs into d_op (ctorAlloc). Host copies
    // stay for now (step 2 = diag shells drops them). Released right after each solve.
    GpuBondCtx formpq_ctx;
    // D2: the formed block-P/Q live DEVICE-resident in their own ctxs (one each — alloc_resident
    // would clobber a shared buffer); the host store holds diag shells only. Chain at solve:
    // qout → pout → formpq_ctx(A/B) → G1 stash. Released after each solve; the stale shells are
    // CLEARED then (device data gone — a later consumer must re-form).
    GpuBondCtx formpq_pout, formpq_qout;
    RenormBlock* formpq_blk = nullptr;
    GpuBondCtx* g1prev = nullptr;
    int g1prevBond = -100, g1fill = 0;
    auto g1_reset = [&] { g1prev = nullptr; g1prevBond = -100; };
    // (P4) The intervening bond MATVEC also references the stash: its borrow-facs point at the
    // same stored host blocks the stash registered — set_op_ctx below. Declared BEFORE solve so
    // the lambda captures them.


    // Solve the two-site problem at bond b → fills psiBv (the block-sparse two-site wavefunction)
    // and the superblock qn vectors. Edge bonds use the vacuum boundary block, so EVERY bond runs
    // through the same complementary-operator dot-block path (no separate edge kernel).
    auto solve = [&](int b, DotBlockVec& psiBv, std::vector<SZ>& qL,
                     std::vector<SZ>& qR) -> double {
        // 1:1 complementary-operator four-separate-operator matvec (arXiv:2311.02854, Eq. 5/7/9-13):
        // build-once/apply-many, batched per-symmetry-block O^R / O^L GEMMs, no 4M
        // materialization. Edge bonds use the vacuum boundary block, so EVERY bond runs
        // through this one path. Dynamic NC/CN: normal 2-index ops on the shorter block.
        const bool sys_normal = (b + 1) <= (K - 1 - b);
        const RenormBlock& Lb = (b == 0) ? vac : ensureL(b - 1);   // OOC: load from disk if paged out
        const RenormBlock& Rb = (b == K - 2) ? vac : ensureR(b + 2);  // (load timed into T_ooc_load)
        const double tb0 = prof ? now() : 0;  // start build timing AFTER the OOC loads
        // M3b: the grow no longer forms/stores the complementary P,Q (they never hit the host
        // block, the serializer or the OOC scratch — that halves the stored-block bytes again
        // and removes the grow's host-streamed formP/formQ). Form the COMP side's block-level
        // P,Q here on demand from its A,B (device GEMM; the normal side never needs them).
        // Timed INSIDE the build bracket + its own summary row (build/formPQ).
        {
            CProfScope _fpq("build/formPQ");
            double _fpq0[5] = {0, 0, 0, 0, 0}, _fpqf0 = 0;
            if (prof) { gpu_res_prof_seconds(_fpq0); _fpqf0 = gpu_res_gemm_flops(); }
            struct FpqCapture {  // scope guard: covers every early path out of the block
                bool on;
                double (&acc)[5];
                double& fl;
                double (&t0)[5];
                double f0;
                ~FpqCapture() {
                    if (!on) return;
                    double t1[5];
                    gpu_res_prof_seconds(t1);
                    for (int i = 0; i < 5; ++i) acc[i] += t1[i] - t0[i];
                    fl += gpu_res_gemm_flops() - f0;
                }
            } _fpqcap{prof, T_fpq_rg, T_fpq_flops, _fpq0, _fpqf0};
            auto ensure_pq = [&](RenormBlock& X, std::vector<int> ext) {
                if (!X.P.m.empty() || !X.Q.m.empty() || X.e.orbs.empty() || ext.empty()) return;
                if (use_gpu) {
                    // Upload the A/B sources ONCE, shared by the P and the Q forming — with
                    // ctx=nullptr each wastack would re-stream them from pageable host memory
                    // through the res pool (the dominant cost of the old grow-side forming).
                    // The ctx is the PERSISTENT per-bond one (D1a): after forming, the P/Q
                    // blocks are added too, and the matvec ctor references everything in it.
                    formpq_ctx.reset();
                    std::vector<const double*> cb;
                    std::vector<int> cs;
                    auto addops = [&](const OpStore<std::array<int, 4>>& S) {
                        for (const auto& kv : S.m)
                            for (int x = 0; x < kv.second.nblocks(); ++x) {
                                cb.push_back(kv.second.blk[x].data().data());
                                cs.push_back(static_cast<int>(kv.second.blk[x].data().size()));
                            }
                    };
                    addops(X.A);
                    addops(X.B);
                    formpq_ctx.add(cb, cs);
                    X.P = form_comp_P_gpu(X, ints, ext, &formpq_ctx, &formpq_pout);
                    X.Q = form_comp_Q_gpu(X, ints, ext, &formpq_ctx, &formpq_qout);
                    formpq_blk = &X;  // for the stale-shell clear at release
                    // Classic fallback (VRAM backoff): real host P/Q → D1a references instead.
                    cb.clear();
                    cs.clear();
                    if (formpq_pout.empty()) addops(X.P);
                    if (formpq_qout.empty()) addops(X.Q);
                    if (!cb.empty()) formpq_ctx.add(cb, cs);  // incremental finalize uploads the tail
                } else {
                    X.P = form_comp_P(X, ints, ext);
                    X.Q = form_comp_Q(X, ints, ext);
                }
            };
            // The async OOC save reads the block BY REFERENCE — wait out a pending save of
            // this block before mutating it (wait_saved is a no-op when nothing is pending).
            if (sys_normal) {
                if (b != K - 2) {
                    if (use_ooc) ooc->wait_saved('R', b + 2);
                    ensure_pq(ensureR(b + 2), complement(b + 2, K - 1));
                }
            } else if (b != 0) {
                if (use_ooc) ooc->wait_saved('L', b - 1);
                ensure_pq(ensureL(b - 1), complement(0, b - 1));
            }
        }
        // comp_shell (see its definition above): on the device path, build the complementary-op facs as
        // shells (structure + diagonal only) — the GPU forms their full values in d_op, so build_comp skips
        // the O(K³·M²) host bs_axpy consolidation. Safe because the device matvec (GpuCompBs) reads the
        // formed d_op blocks and the Davidson preconditioner (diagonal_bs) reads only operator diagonals,
        // which the shell keeps. CPU path (or DMRG_COMP_NO_COMPSHELL) materializes fully.
        CompH fh = build_comp(Lb, b, Rb, b + 1, ints, n_elec, two_sz, sys_normal, comp_shell);
        qL = fh.sys.qn;
        qR = fh.env.qn;
        if (prof) {  // [MEMTOT]: peak per-bond fh (dot-extended matvec operators) this sweep
            const std::size_t fhd = dotops_doubles(fh.sys) + dotops_doubles(fh.env);
            if (static_cast<double>(fhd) > g_fh_peak_doubles) g_fh_peak_doubles = static_cast<double>(fhd);
            rss_mark("build_comp", b);
        }
        if (per_bond) {  // per-bond block: renorm-block sizes (with units) + the fh matvec-operator footprint
            auto MB = [](std::size_t d) { return d * 8.0 / 1048576.0; };
            const RbB L = renorm_doubles(Lb), R = renorm_doubles(Rb);
            const std::size_t fs = dotops_doubles(fh.sys), fe = dotops_doubles(fh.env);
            std::fprintf(stderr, "\n##### Bond %d #####   ML %d · MR %d · %s\n",
                         b, fh.ML, fh.MR, sys_normal ? "sys-normal(NC)" : "env-normal(CN)");
            std::fprintf(stderr,
                "  L block  %6.0f MB   [cd %.0f · A %.0f · B %.0f · P %.0f · Q %.0f · S %.0f · H %.0f MB]\n",
                MB(L.total()), MB(L.cd), MB(L.A), MB(L.B), MB(L.P), MB(L.Q), MB(L.S), MB(L.H));
            std::fprintf(stderr, "  R block  %6.0f MB\n", MB(R.total()));
            std::fprintf(stderr, "  fh ops   %6.0f MB   [sys %.0f · env %.0f MB]\n", MB(fs + fe), MB(fs), MB(fe));
        }
        const double tbf = prof ? now() : 0;  // boundary: build_comp done → CompBatched::build
        CompBatched plan;  // built once per bond, reused across Davidson iterations
        plan.build(std::move(fh));
        if (prof) rss_mark("compb_plan", b);
        plan.set_use_gpu(use_gpu);
        plan.set_chunk_budget(opts.gpu_chunk_doubles);  // <=0 → env/adaptive (handled in comp.cpp)
        plan.set_plan_batch(opts.plan_batch);
        // P4 increment 1: reference the G1 stash in the MATVEC too. The stash holds the
        // predecessor grow's output A,B — which IS this bond's stored Lb/Rb A,B (forward bond b
        // reads Lblk[b-1], stashed by grow(b-1) ⇒ g1prevBond == b-1; backward bond b reads
        // Rblk[b+2], stashed by the previous backward grow ⇒ g1prevBond == b+2). The borrow-facs
        // (S1) make the plan's operand pointers the stored blocks' host pointers = the stash's
        // registry keys, so GpuCompBs references the resident device copies instead of uploading
        // ~GBs of A,B per bond. A non-matching stash simply yields no registry hits (harmless);
        // formed (shell) blocks never consult the ctx (is_formed guard). The stash's device
        // buffer stays alive through the Davidson (released only inside the NEXT grow).
        const GpuBondCtx* g1ok = (use_gpu && g1prev && (g1prevBond == b - 1 || g1prevBond == b + 2))
                                     ? g1prev : nullptr;
        if (use_gpu && (!formpq_ctx.empty() || !formpq_pout.empty() || !formpq_qout.empty())) {
            // D1a/D2 chain: resident block-Q → block-P → uploaded A/B sources → G1 A,B stash.
            // Empty heads fall through to their parent in device()/has().
            formpq_ctx.set_parent(g1ok);
            formpq_pout.set_parent(&formpq_ctx);
            formpq_qout.set_parent(&formpq_pout);
            plan.set_op_ctx(&formpq_qout);
        } else {
            plan.set_op_ctx(g1ok);
        }
        if (prof) {
            const double tnow = now();
            T_build_comp += tbf - tb0;
            T_build_batched += tnow - tbf;
            T_build += tnow - tb0;
        }
        const double tm0 = prof ? now() : 0;
        // Fully block-sparse Davidson (the paper's eigensolver, §2.1): the wavefunction (DotBlockVec)
        // AND the diagonal preconditioner (diagonal_bs) are block-sparse — no dense Ψ, no dense 4M×4M
        // diagonal. The σ-vector matvec (apply_bs, Eqs. 9-13) is the GPU-able part; the subspace algebra
        // (Rayleigh-Ritz, residual, Gram-Schmidt) is on CPU, as in the paper (§3, "the rest part ...
        // serial part of the Davidson diagonalization ... executed only on CPU"). psiBv carries the
        // prediction/cross-sweep guess in and the converged vector out; the sector restriction is
        // structural (only target-sector blocks exist), so no explicit mask is needed.
        const DotBlockVec dvDiag = plan.diagonal_bs();
        // Canonicalize the guess to THIS bond's block structure (dim-checked): a stale cross-sweep
        // guess lives in a different basis and must be dropped, not mis-shaped.
        psiBv = match_structure(psiBv, dvDiag);
        const auto mvbs = [&](const DotBlockVec& v) { return plan.apply_bs(v); };
        // P5/RC4: on the GPU run the WHOLE Davidson on the device (V/W resident, σ never
        // round-trips, no per-iteration pack/unpack). NaN ⇒ device path unavailable (VRAM/kill
        // switch/CPU build) → the host loop below, unchanged.
        double e = use_gpu ? plan.davidson_bs_gpu(dvDiag, psiBv)
                           : std::numeric_limits<double>::quiet_NaN();
        if (std::isnan(e)) e = davidson_ground_bs(mvbs, dvDiag, psiBv);
        if (prof) { T_mv += now() - tm0; rss_mark("matvec/davidson", b); }
        return e;
    };

    double best = 1e18;
    // Warm-start storage: the converged two-site wavefunction at each bond, kept per sweep
    // DIRECTION (forward and backward visit a bond in different L/R bases) and reused as the
    // Davidson initial guess on the next sweep (block-sparse DotBlockVec).
    std::vector<DotBlockVec> guessFbv(K), guessBbv(K);
    // Warm-start streaming: load a bond's cross-sweep guess at the top of its iteration, save+free it
    // at the bottom (it is only reused by the same bond/direction one sweep later). tag Gf/Gb.
    auto loadGf = [&](int b) {
        if (!use_ooc || !pager->has("Gf", b)) return;
        const double t = prof ? now() : 0; guessFbv[b] = pager->load_dotvec("Gf", b);
        if (prof) T_ooc_load += now() - t;
    };
    auto saveFreeGf = [&](int b) {
        if (!use_ooc) return;
        const double t = prof ? now() : 0; pager->save_dotvec("Gf", b, guessFbv[b]);
        if (prof) T_ooc_save += now() - t;
        guessFbv[b] = DotBlockVec();
    };
    auto loadGb = [&](int b) {
        if (!use_ooc || !pager->has("Gb", b)) return;
        const double t = prof ? now() : 0; guessBbv[b] = pager->load_dotvec("Gb", b);
        if (prof) T_ooc_load += now() - t;
    };
    auto saveFreeGb = [&](int b) {
        if (!use_ooc) return;
        const double t = prof ? now() : 0; pager->save_dotvec("Gb", b, guessBbv[b]);
        if (prof) T_ooc_save += now() - t;
        guessBbv[b] = DotBlockVec();
    };
    sweep_phase = true;  // from here, OOC disk I/O is the recurring (async-hidable) sweep traffic
    for (int sweep = 0; sweep < n_sweeps; ++sweep) {
        // Per-sweep summary: snapshot every accumulator at the sweep top; the delta at the bottom
        // (emit_summary) is THIS sweep's cost. Reads are cheap (once/sweep) — no perf impact.
        ProfSnap sw_a;
        if (prof) take_snap(sw_a);
        g_dav_peak_doubles = 0.0;  // reset the per-sweep Davidson-subspace + fh peaks
        g_fh_peak_doubles = 0.0;
        rss_reset();  // peak-RSS-phase tracker (shared, common/rssmark)
        // forward (b = 0 .. K-2): solve each bond, grow the left block L[b] (b≥1).
        DotBlockVec predBv;     // White prediction for the current bond (from the previous one)
        g1_reset();  // G1: the L-block chain starts fresh (Lblk[0] is the warm-up block, not GPU-grown)
        for (int b = 0; b <= K - 2; ++b) {
            loadGf(b);  // OOC: reload this bond's cross-sweep warm-start from disk
            // P1: prefetch the NEXT bond's env block BEFORE this bond's solve — the load overlaps
            // the FULL bond (build + Davidson + decimate + grow), not just decimate/grow/predict.
            // This bond's own ensureR(b+2) was queued at bond b-1, so FIFO keeps it first.
            if (use_ooc && b <= K - 4) ooc->prefetch('R', b + 3);
            DotBlockVec& psiBv = guessFbv[b];
            if (!predBv.empty()) psiBv = predBv;  // prediction beats stale guess
            std::vector<SZ> qL, qR;
            best = std::min(best, solve(b, psiBv, qL, qR) + fd.ecore);
            // D1a/D2: the resident comp A/B+P/Q die with the solve; shells whose device data
            // is gone are cleared so a later consumer re-forms (the stale-shell trap).
            if (formpq_blk) {
                if (!formpq_pout.empty()) formpq_blk->P.m.clear();
                if (!formpq_qout.empty()) formpq_blk->Q.m.clear();
                formpq_blk = nullptr;
            }
            formpq_ctx.release_buffer();
            formpq_pout.release_buffer();
            formpq_qout.release_buffer();
            if (b <= K - 3) freeR(b + 2);  // OOC: env block was only needed during solve()
            if (b >= 1) {
                double t0 = prof ? now() : 0;
                // Decimation: per-sector ρ_sys = Ψ Ψᵀ → BlockC (no dense ρ, no dense C). On CPU, as in
                // the paper (§3, "the decimation step is simply done on CPU").
                const int ML = (int)qL.size() / 4, MR = (int)qR.size() / 4;
                CsysBc[b] = decimate_sys_bs(psiBv, ML, MR, qL, max_bond);
                if (prof) { T_decimate += now() - t0; t0 = now(); }
                // Renormalization (Eqs. 15-18): grow the system block by site b and project Cᵀ·O·C per
                // operator (no dense 4M materialization). On the GPU when use_gpu, else CPU — bit-faithful.
                if (use_gpu) {
                    // G1: reference Lblk[b-1]'s resident A,B (if the previous grow stashed them) as the
                    // projection source; KEEP Lblk[b]'s A,B resident in the other ping-pong slot.
                    const GpuBondCtx* in = (g1prevBond == b - 1) ? g1prev : nullptr;
                    GpuBondCtx* out = &g1slot[g1fill];
                    // M2b: the projection pass is X=Lblk[b-1]'s LAST host reader (it is on disk since
                    // its own saveL and its sources are on the device) — free the ~O(K²M²) host copy
                    // mid-grow instead of holding old X next to the fully-built Y (the X+Y coexistence
                    // was the VmHWM: 2 × ~39 GB at M=3000). Release the consumed G1 in-slot at the same
                    // point so no stale host-ptr keys can false-hit blocks Y allocates at reused addresses.
                    Lblk[b] = grow_renorm_bs_gpu(ensureL(b - 1), b, ints, complement(0, b), CsysBc[b], in, out,
                                                 [&] {
                                                     if (in) g1prev->release_buffer();
                                                     freeL(b - 1);
                                                 },
                                                 /*form_pq=*/false);  // M3b: formed on demand at the consumer
                    if (!out->empty()) {
                        g1prev = out;
                        g1prevBond = b;
                        g1fill ^= 1;
                        g1slot[g1fill].release_buffer();  // free the just-consumed predecessor slot: only the
                    } else {                              // new stash stays resident through the next Davidson
                        g1_reset();  // stash did not fit the VRAM budget → next grow uploads its sources
                    }
                } else {
                    Lblk[b] = grow_renorm_bs(ensureL(b - 1), b, ints, complement(0, b), CsysBc[b]);
                }
                if (prof) { T_grow += now() - t0; rss_mark("grow", b); }
                if (deep && use_ooc)  // leak probe (profiling=3): growing counts over bonds = a prefetch not ensure'd / save not freed
                    std::fprintf(stderr, "    [debug] ooc b=%d ready=%zu pending-saves=%zu\n",
                                 b, ooc->ready_count(), ooc->pending_saves());
                saveL(b);      // OOC: persist the freshly grown system block (carried into bond b+1)
                freeL(b - 1);  // predecessor done this sweep (on disk)
            }
            const double tp0 = prof ? now() : 0;
            // White wavefunction transformation: project the converged Ψ into the next bond's basis as
            // a near-exact Davidson guess (block-sparse; harmless if wrong — Davidson reconverges).
            const bool can = (b >= 1 && b + 2 <= K - 1);
            if (!can) predBv = DotBlockVec();
            else if (use_ooc) { const BlockC ce = loadCe(b + 2); predBv = predict_forward_bs(psiBv, CsysBc[b], ce); }
            else predBv = predict_forward_bs(psiBv, CsysBc[b], CenvBc[b + 2]);
            if (prof) T_predict += now() - tp0;
            if (b >= 1) saveFreeCs(b);  // OOC: persist CsysBc[b] (backward predict reloads it), free RAM
            saveFreeGf(b);              // OOC: persist this bond's converged warm-start, free RAM
            // Per-bond trim (VmHWM): the bond's freed transients (OOC deserialization, fap
            // downloads, plan build) are RETAINED by the glibc arena and accumulated the 34 GB
            // (M=1500) / 135 GB (M=3000) host peak — while the live set is now tiny (measured
            // in-use 124 MB vs retained 28.4 GB after the fh kill; the old "per-bond trim does
            // not help" note predates it, when 35 GB of live fh fragmented the arena). Cheap
            // (one madvise walk per bond) and returns the churn before it stacks.
            malloc_trim(0);
        }
        // backward (b = K-2 .. 0): grow the right block R[b+1] (b ≤ K-3).
        // OOC: free the last forward system block (Lblk[K-2], a full ~M block). Forward saved it to
        // disk; backward only ever loads Lblk[b-1] (b ≤ K-2 → index ≤ K-3) via ensureL, so Lblk[K-2]
        // would otherwise sit resident+unused for the whole backward half. Freeing it here also avoids
        // the forward→backward "two full L blocks at once" spike (it dies before backward loads K-3).
        freeL(K - 2);
        // P1: the first backward bond (K-2) reads ensureL(K-3) — start that load now.
        if (use_ooc && K - 3 >= 0) ooc->prefetch('L', K - 3);
        predBv = DotBlockVec();
        g1_reset();  // G1: the R-block chain starts fresh for the backward half (chain broke at the turn)
        for (int b = K - 2; b >= 0; --b) {
            loadGb(b);  // OOC: reload this bond's cross-sweep warm-start from disk
            // P1: prefetch the NEXT backward bond's sys block BEFORE this bond's solve (see forward).
            if (use_ooc && b >= 2) ooc->prefetch('L', b - 2);
            DotBlockVec& psiBv = guessBbv[b];
            if (!predBv.empty()) psiBv = predBv;
            std::vector<SZ> qL, qR;
            best = std::min(best, solve(b, psiBv, qL, qR) + fd.ecore);
            if (formpq_blk) {  // D1a/D2 (see forward)
                if (!formpq_pout.empty()) formpq_blk->P.m.clear();
                if (!formpq_qout.empty()) formpq_blk->Q.m.clear();
                formpq_blk = nullptr;
            }
            formpq_ctx.release_buffer();
            formpq_pout.release_buffer();
            formpq_qout.release_buffer();
            if (b >= 1) freeL(b - 1);  // OOC: sys block was only needed during solve() (backward grow uses R)
            if (b <= K - 3) {
                double t0 = prof ? now() : 0;
                // Decimation: per-sector ρ_env = Ψᵀ Ψ → BlockC (no dense ρ, no dense C). On CPU (paper §3).
                const int ML = (int)qL.size() / 4, MR = (int)qR.size() / 4;
                CenvBc[b + 1] = decimate_env_bs(psiBv, ML, MR, qR, max_bond);
                if (prof) { T_decimate += now() - t0; t0 = now(); }
                // Renormalization (Eqs. 15-18): grow the env block leftward by site b+1, project Cᵀ·O·C
                // per operator. On the GPU when use_gpu, else CPU — bit-faithful to grow_renorm_left_bs.
                if (use_gpu) {
                    // G1: X = Rblk[b+2] (the previous backward grow's output). Reference its resident A,B
                    // as the projection source; keep the just-grown Rblk[b+1]'s A,B in the other slot.
                    const GpuBondCtx* in = (g1prevBond == b + 2) ? g1prev : nullptr;
                    GpuBondCtx* out = &g1slot[g1fill];
                    // M2b: free X=Rblk[b+2]'s host copy right after the projection (see the forward loop).
                    Rblk[b + 1] = grow_renorm_left_bs_gpu(ensureR(b + 2), b + 1, ints,
                                                          complement(b + 1, K - 1), CenvBc[b + 1], in, out,
                                                          [&] {
                                                              if (in) g1prev->release_buffer();
                                                              freeR(b + 2);
                                                          },
                                                          /*form_pq=*/false);  // M3b (see forward)
                    if (!out->empty()) {
                        g1prev = out;
                        g1prevBond = b + 1;
                        g1fill ^= 1;
                        g1slot[g1fill].release_buffer();  // free the just-consumed predecessor slot
                    } else {
                        g1_reset();
                    }
                } else {
                    Rblk[b + 1] = grow_renorm_left_bs(ensureR(b + 2), b + 1, ints,
                                                      complement(b + 1, K - 1), CenvBc[b + 1]);
                }
                if (prof) { T_grow += now() - t0; rss_mark("grow", b); }
                if (deep && use_ooc)  // leak probe (profiling=3): growing counts over bonds = a prefetch not ensure'd / save not freed
                    std::fprintf(stderr, "    [debug] ooc b=%d ready=%zu pending-saves=%zu\n",
                                 b, ooc->ready_count(), ooc->pending_saves());
                saveR(b + 1);  // OOC: persist the freshly grown env block (carried into bond b-1)
                freeR(b + 2);  // predecessor done this sweep (on disk)
            }
            const double tp0 = prof ? now() : 0;
            // White wavefunction transformation (backward): block-sparse near-exact Davidson guess.
            const bool can = (b - 1 >= 1 && b + 1 <= K - 1);
            if (!can) predBv = DotBlockVec();
            else if (use_ooc) {  // CsysBc[b-1] forward-saved; CenvBc[b+1] resident if just grown,
                                 // else (b==K-2) the warm-up block on disk → load.
                const BlockC cs = loadCs(b - 1);
                if (b <= K - 3) predBv = predict_backward_bs(psiBv, cs, CenvBc[b + 1]);
                else { const BlockC ce = loadCe(b + 1); predBv = predict_backward_bs(psiBv, cs, ce); }
            } else predBv = predict_backward_bs(psiBv, CsysBc[b - 1], CenvBc[b + 1]);
            if (prof) T_predict += now() - tp0;
            if (b <= K - 3) saveFreeCe(b + 1);  // OOC: persist CenvBc[b+1] (forward predict reloads it)
            saveFreeGb(b);                      // OOC: persist this bond's converged warm-start, free RAM
            malloc_trim(0);                     // per-bond trim (see the forward loop)
        }
        // OOC: free the last backward env block (Rblk[1], grown at b=0, a full ~M block). The NEXT forward
        // half only ever loads Rblk[b+2] (b ≥ 0 → index ≥ 2) via ensureR, so Rblk[1] would otherwise sit
        // resident+unused through the whole forward half (measured: benzene M=2000 [MEMPEAK] R1≈19 GB pinned
        // at the forward grow peak). Mirror of freeL(K-2) before the backward half. Backward saved it to disk
        // (saveR(1)), so a hypothetical later reader still resolves via ensureR (OOC reload); freeing only
        // drops the resident copy.
        freeR(1);
        // P1: the next sweep's first forward bond (0) reads ensureR(2) — start that load now.
        if (use_ooc && sweep + 1 < n_sweeps && K - 1 >= 2) ooc->prefetch('R', 2);
        if (prof) {  // per-sweep summary: mem/VRAM + this-sweep timing tree (deltas since sw_a)
            char label[24];
            std::snprintf(label, sizeof(label), "Sweep %d/%d", sweep + 1, n_sweeps);
            ProfSnap sw_b;
            take_snap(sw_b);
            emit_summary(label, best, sw_a, sw_b);
        }
        // Sweep-boundary trim (UNCONDITIONAL — outside the prof guard, so production runs benefit too). Return
        // the sweep's freed per-bond fh/grow transients to the OS: without it the glibc arena RETAINS them and
        // RSS climbs sweep-over-sweep (benzene M=2000: VmHWM 67→91→100GB, sweep-end fordblks≈49GB while only
        // ~14GB is live). The sweep boundary is a low point (grow transients freed, little live), and
        // malloc_trim madvise-releases free pages across the WHOLE arena (not just the top), so it reclaims
        // the scattered block-sparse frees. Cheap (once per sweep). Reclaim reported at profiling>=3.
        const double rss_before_trim = deep ? rss_vmrss_mb() : 0.0;
        malloc_trim(0);
        if (deep)
            std::fprintf(stderr, "    [debug] sweep-end RSS %.0f MB -> after malloc_trim %.0f MB "
                         "(drop = reclaimable per-bond churn)\n", rss_before_trim, rss_vmrss_mb());
    }
    if (prof) {  // compact run total (the per-sweep summaries above carry the breakdown)
        const double T_total = now() - t_all0;
        const double t_os = use_ooc ? ooc->save_wait_s() : T_ooc_save;
        const double t_ol = use_ooc ? ooc->load_wait_s() : T_ooc_load;
        std::fprintf(stderr, "\n################## Run total ##################\n");
        std::fprintf(stderr, "  %d sweep(s) + warmup: %.1f s wall · final E %.10f Ha · VmHWM %.0f MB\n",
                     n_sweeps, T_total, best, rss_vmhwm_mb());
        if (use_ooc)
            std::fprintf(stderr,
                         "  ooc async residual wait (not hidden behind compute): save %.1f · load %.1f s "
                         "(%.0f%% of runtime)\n",
                         t_os, t_ol, T_total > 0 ? 100.0 * (t_os + t_ol) / T_total : 0.0);
        std::fflush(stderr);
    }
    return best;
}

QopsOptions QopsOptions::from_env() {
    QopsOptions o;
    o.gpu = std::getenv("DMRG_QOPS_GPU") != nullptr;
    o.ooc = std::getenv("DMRG_QOPS_OOC") != nullptr;
    // profiling is a Python-kwarg-only knob (int 0-3) — intentionally NOT read from the environment.
    if (const char* e = std::getenv("DMRG_QOPS_WARMUP_BD")) o.warmup_bond = std::atoi(e);
    // gpu_chunk_doubles / plan_batch / n_threads / scratch_dir stay at defaults (0/0/0/"") so
    // comp.cpp + the pager keep reading their own DMRG_COMP_* / OMP_NUM_THREADS / DMRG_QOPS_SCRATCH
    // env vars — the legacy env-driven behaviour the test suite relies on.
    return o;
}

double run_dmrg_qops(const FCIDUMP& fd, int n_elec, int two_sz, int max_bond, int n_sweeps) {
    return run_dmrg_qops(fd, n_elec, two_sz, max_bond, n_sweeps, QopsOptions::from_env());
}

}  // namespace dmrg
