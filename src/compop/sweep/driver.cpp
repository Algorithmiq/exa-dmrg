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
#include <filesystem> // per-sweep OOC scratch-directory size in the profiling summary
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>

#include "compop/algebra/dotblocks.hpp" // build_env_dotblocks / materialize_env (warm-up)
#include "compop/api/session.hpp"       // SessionState — the keep-hook of the compute-then-measure flow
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
#include "compop/matvec/gpu_comp.hpp" // gpu_bs_vram_peak_bytes()
#include "compop/measure/measure.hpp" // compop_measurements_reset — observables publish via the session pass
#include "compop/memory/forecast.hpp"
#include "compop/store/async_ooc.hpp"   // async write-back + prefetch (arXiv:2311.02854 §3, Fig. 1c)
#include "compop/store/block_pager.hpp" // out-of-core renorm-block paging
#include "compop/store/renorm_block.hpp"
#include "compop/store/residency.hpp"
#include "compop/store/serialize.hpp" // write/read_dotblockvec — the warm starts rank 0 hands to the others
#include "compop/sweep/sweep_prof.hpp"
#include "compop/sweep/sweep_su2.hpp" // the spin-adapted sweep driver
#include "compop/util/bsprof.hpp"
#include "compop/util/config.hpp" // compop_cfg_set — publish opts.cfg process-wide at run entry
#include "compop/util/cprof.hpp"
#include "compop/util/rssmark.hpp"

// Drive BLAS threading explicitly. The one-time warm-up (the block-sparse
// grow_renorm_left_bs + the dense per-sector eigh of the block Hamiltonian, not
// OpenMP-parallelized) benefits from threaded BLAS, but the sweep pins BLAS to
// ONE thread because we parallelize the block-sparse grow/Krylov ourselves with
// OpenMP — threaded BLAS nested inside those regions would oversubscribe.
// OpenBLAS only (weak symbol: absent under a different BLAS → the call is a
// no-op). matrix.cpp pins to 1 at load; we bump it just for warm-up.
extern "C" void openblas_set_num_threads(int) __attribute__((weak));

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
inline void set_blas_threads(int n) {
    if (openblas_set_num_threads)
        openblas_set_num_threads(n);
}

// Host resident-memory peak tracking lives in common/rssmark (sweep-local
// rss_peak_mb next to the monotonic VmHWM). Shared so the matvec plan build
// (comp_plan) can also mark the fh+plan transient.

// Per-sweep footprint peaks fed into the profiling summary (helpers in
// sweep_prof.hpp).
double g_dav_peak_doubles = 0.0; // peak Davidson subspace (Σ V + Σ W stored), reset/reported per sweep
double g_fh_peak_doubles = 0.0;  // peak per-bond fh (dot-extended matvec
                                 // operators), reset/reported per sweep
int g_bond_dav_iters = 0;        // last bond's Davidson iteration count (the [bondT] line)
double g_last_dw = std::numeric_limits<double>::quiet_NaN(); // compop_last_dw()
int g_last_sweeps = 0;         // compop_last_sweeps(): sweeps the most recent run executed
bool g_last_converged = false; // compop_last_converged(): e_conv criterion met (false if off)

// COMPOP_COST_DUMP: append this bond's matvec GEMM work per term key (Quad::key) to
// cost_r<rank>.tsv: sweep, direction, bond, key, flops. Keys -1 and -2 carry the rank's measured
// matvec GEMM and kernel seconds of the bond (bsprof, profiling >= 1).
void cost_dump_bond(int sweep, char dir, int b) {
    if (!compop_cfg().cost_dump)
        return;
    static double prev[kBsPhases] = {};
    double now[kBsPhases];
    bsprof_snapshot(now);
    std::vector<std::pair<int, double>> kf = gpu_comp_take_key_flops();
    std::sort(kf.begin(), kf.end());
    kf.push_back({-1, now[2] - prev[2]});
    kf.push_back({-2, now[3] - prev[3]});
    std::copy(now, now + kBsPhases, prev);
    const std::string name = "cost_r" + std::to_string(compop_mpi().rank) + ".tsv";
    if (FILE *f = std::fopen(name.c_str(), "a")) {
        for (const auto &e : kf)
            std::fprintf(f, "%d\t%c\t%d\t%d\t%.6e\n", sweep, dir, b, e.first, e.second);
        std::fclose(f);
    }
}

// Flatten-pack a DotBlockVec's block data (the canonical structure is identical
// on every rank), run `op` on the contiguous buffer, and scatter back. Carrier
// of the two multi-rank vector collectives below.
template <class Op>
void pack_apply_unpack(DotBlockVec &v, Op &&op) {
    std::size_t n = 0;
    for (const BlockVec &bv : v.blk)
        for (const BlockVec::Blk &b : bv.blocks)
            n += b.m.data().size();
    if (!n)
        return;
    std::vector<double> buf(n);
    std::size_t off = 0;
    for (BlockVec &bv : v.blk)
        for (BlockVec::Blk &b : bv.blocks) {
            std::copy(b.m.data().begin(), b.m.data().end(), buf.begin() + off);
            off += b.m.data().size();
        }
    op(buf);
    off = 0;
    for (BlockVec &bv : v.blk)
        for (BlockVec::Blk &b : bv.blocks) {
            std::copy(buf.begin() + off, buf.begin() + off + b.m.data().size(), b.m.data().begin());
            off += b.m.data().size();
        }
}

} // namespace

// Sum a rank-partial σ across ranks, in place (the µ-terms are
// rank-distributed, so each rank's matvec yields a partial σ). No-op with a
// 1-rank communicator. Ψ-sized, so it goes through the device transport when
// one is up (pinned staging + NVLink/GPUDirect): the containerized host MPI
// moves these buffers through shared-memory copy-in/copy-out at a fraction of
// that rate, and this runs once per bond for the diagonal plus once per
// iteration on the host matvec path.
void allreduce_dbv(DotBlockVec &v) {
    if (compop_mpi().size <= 1)
        return;
    pack_apply_unpack(v, [](std::vector<double> &b) {
        if (compop_nccl_available())
            gpu_allreduce_host_region(b.data(), b.size());
        else
            compop_allreduce_sum(b.data(), b.size());
    });
}

// Broadcast rank 0's vector to all ranks, in place (makes rank 0's converged Ψ
// authoritative). Ψ-sized — same transport reasoning as allreduce_dbv.
void bcast_dbv(DotBlockVec &v) {
    if (compop_mpi().size <= 1)
        return;
    pack_apply_unpack(v, [](std::vector<double> &b) { compop_bcast_bytes(b.data(), b.size() * sizeof(double)); });
}

// Block-sparse Davidson eigensolver: the wavefunction and the
// whole Krylov subspace are DotBlockVec (only the target-sector blocks exist —
// the mask is structural, hence free). matvec = CompBatched::apply_bs; `diag`
// is the preconditioner diagonal as a DotBlockVec with the SAME canonical block
// structure. This is the RAM win: the subspace holds the wavefunction
// block-sparse instead of dense 4M_L×4M_R. Psi is the warm-start guess
// (canonical structure, possibly zero → randomized) and receives the converged
// vector.

double davidson_ground_bs(const std::function<DotBlockVec(const DotBlockVec &)> &matvec,
                          const DotBlockVec &diag,
                          DotBlockVec &Psi,
                          int max_it,
                          double rtol,
                          bool trace) {
    // The caller passes a guess already in the matvec's canonical block structure
    // (or empty), so every subspace vector shares one structure and the
    // index-aligned dot/axpy stay valid.
    DotBlockVec v = Psi;
    auto randomize = [&] {
        unsigned long sd = 12345;
        for (auto &blk : v.blk)
            for (auto &bk : blk.blocks)
                for (double &x : bk.m.data()) {
                    sd ^= sd << 13;
                    sd ^= sd >> 7;
                    sd ^= sd << 17;
                    x = (sd % 20001) / 10000.0 - 1.0;
                }
    };
    double nr = norm(v);
    if (nr < 1e-300) {
        // Cold start (no transported guess): the lowest-DIAGONAL basis state plus a
        // small random admixture. A plain fixed-pattern random start can carry
        // near-zero overlap with the low eigenstates and CONVERGE Davidson onto an
        // excited root (residual < rtol, and every later sweep reproduces that state
        // self-consistently — the retained MPS the measurements see then disagrees
        // with the reported best-bond energy). The lowest diagonal entry is the
        // target state's dominant determinant, so the spike guarantees O(1)
        // overlap; the random admixture keeps every sector represented.
        randomize();
        scal(v, 1e-3);
        int mcc = -1;
        std::size_t mb = 0, me = 0;
        double mv = std::numeric_limits<double>::max();
        for (int cc = 0; cc < n_dot_pairs(); ++cc)
            for (std::size_t bi = 0; bi < diag.blk[cc].blocks.size(); ++bi) {
                const auto &dd = diag.blk[cc].blocks[bi].m.data();
                for (std::size_t e = 0; e < dd.size(); ++e)
                    if (dd[e] < mv) {
                        mv = dd[e];
                        mcc = cc;
                        mb = bi;
                        me = e;
                    }
            }
        if (mcc >= 0)
            v.blk[mcc].blocks[mb].m.data()[me] += 1.0;
        nr = norm(v);
    }
    if (nr < 1e-300) {
        Psi = v;
        return 1e18;
    } // empty in-sector (no blocks)
    scal(v, 1.0 / nr);

    std::vector<DotBlockVec> V, W;
    const int maxdim = std::max(compop_cfg().dav_maxdim, kDavMinSubspace);
    double lam = 0.0;
    DotBlockVec x, Hx;
    const bool prof = bsprof_on();
    int it_done = 0;
    for (int it = 0; it < max_it; ++it) {
        it_done = it + 1;
        DotBlockVec w = matvec(v);                   // pack/H2D/gemm/kern/D2H/unpack timed inside (BsProf)
        const double tk = prof ? bsprof_now() : 0.0; // matvec done → Krylov (host) work starts
        const auto add_kry = [&] {
            if (prof)
                bsprof_add(BsPhase::Krylov, bsprof_now() - tk);
        };
        V.push_back(v);
        W.push_back(w);
        const int k = static_cast<int>(V.size());
        if (prof) { // track the peak Davidson subspace footprint (V+W) for [MEMTOT]
            std::size_t sub = 0;
            for (const DotBlockVec &vv : V)
                sub += dbv_doubles(vv);
            for (const DotBlockVec &ww : W)
                sub += dbv_doubles(ww);
            if (static_cast<double>(sub) > g_dav_peak_doubles)
                g_dav_peak_doubles = static_cast<double>(sub);
        }
        DenseMatrix Hss(k, k, 0.0);
        // k² independent inner products (distinct Hss(i,j) → no race). Parallelize
        // the outer pair only once there is enough work for the team (k²≥16); below
        // that the inner dot's own 16-way parallelism does the job (and nested
        // regions would just serialize).
#pragma omp parallel for collapse(2) schedule(static) if (k >= 4)
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j)
                Hss(i, j) = dot(V[i], W[j]);
        std::vector<double> ev;
        DenseMatrix S;
        eigh(Hss, ev, &S);
        lam = ev[0];
        x = V[0];
        scal(x, S(0, 0));
        Hx = W[0];
        scal(Hx, S(0, 0));
        for (int i = 1; i < k; ++i) {
            axpy(x, S(i, 0), V[i]);
            axpy(Hx, S(i, 0), W[i]);
        }
        DotBlockVec r = Hx;
        axpy(r, -lam, x); // r = H·x − λ·x
        double rn = norm(r);
        // Multi-rank: the matvec Allreduce makes W identical on every rank, so rn
        // matches; the broadcast pins the stop decision against last-digit
        // cross-rank drift (no-op serially).
        compop_bcast_double(rn);
        if (trace)
            std::fprintf(stderr, "  [DAV] it=%d k=%d lam=%.10f rn=%.3e\n", it, k, lam, rn);
        // Converge on the true residual only. A |Δλ| early-stop can
        // false-plateau here: λ can stall for one step above the ground state,
        // locking onto an excited state — which then corrupts the decimation and
        // the whole sweep.
        if (rn < rtol) {
            add_kry();
            break;
        }
        // Diagonal preconditioner t = r / (diag − λ); t and diag share the
        // canonical structure.
        DotBlockVec t = r;
#pragma omp parallel for schedule(dynamic, 1) // distinct t.blk[bi] → no race
        for (int bi = 0; bi < n_dot_pairs(); ++bi)
            for (std::size_t b = 0; b < t.blk[bi].blocks.size(); ++b) {
                auto &td = t.blk[bi].blocks[b].m.data();
                const auto &dd = diag.blk[bi].blocks[b].m.data();
                for (std::size_t e = 0; e < td.size(); ++e) {
                    double den = dd[e] - lam;
                    if (std::fabs(den) < 1e-6)
                        den = den < 0 ? -1e-6 : 1e-6;
                    td[e] /= den;
                }
            }
        if (k >= maxdim) {
            V.clear();
            W.clear();
            V.push_back(x);
            W.push_back(Hx);
        } // restart
        for (int pass = 0; pass < 2; ++pass) // modified Gram–Schmidt, twice
            for (const auto &u : V) {
                const double c = dot(t, u);
                axpy(t, -c, u);
            }
        double tn = norm(t);
        compop_bcast_double(tn); // rank-synchronized breakdown decision (see rn above)
        if (tn < 1e-12) {
            if (trace)
                std::fprintf(stderr, "  [DAV] BREAKDOWN tn=%.3e rn=%.3e\n", tn, rn);
            add_kry();
            break;
        }
        scal(t, 1.0 / tn);
        v = t;
        // Multi-rank: pin the NEW Krylov vector to rank 0's bits. Per-rank
        // last-digit noise (e.g. the device-formed preconditioner diagonal's atomic
        // reductions) would otherwise let the subspaces drift apart — the
        // Allreduced σ then mixes matvecs of DIFFERENT vectors, a feedback that
        // amplifies the drift exponentially. One Bcast per iteration keeps V
        // bit-identical on every rank.
        bcast_dbv(v);
        add_kry();
    }
    Psi = x;
    g_bond_dav_iters = it_done;
    return lam;
}

namespace {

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

// All orbitals OUTSIDE {lo..hi} — complementary operators are kept for the full
// complement of a block. lo=-1,hi=-1 yields every orbital (the vacuum block's
// complement).
std::vector<int> complement_orbs(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi)
            v.push_back(o);
    return v;
}

// Steady-clock wall seconds (phase timing).
double steady_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Shared per-run state the bond solve reads/mutates — the EXPLICIT context that
// makes solve_bond a free function instead of a driver closure. This is the MPI
// seam: solve_bond (build → plan → Davidson at one bond) is the unit a rank
// executes; its term list is distributed across ranks with an ordered
// σ-reduction per Davidson iteration.
struct SweepCtx {
    // Problem/topology and run modes (immutable through the run).
    int K, n_elec, two_sz;
    const Integrals &ints;
    const RenormBlock &vac; // vacuum boundary block: edge bonds run through the same path
    const RunOptions &opts;
    bool use_gpu, comp_shell, use_ooc, prof, per_bond;
    // Renormalized block arrays (+ the async OOC front-end when paging is on).
    std::vector<RenormBlock> &Lblk;
    std::vector<RenormBlock> &Rblk;
    AsyncOoc *ooc; // null when !use_ooc
    // Device-resident forming chain of the CURRENT bond. solve_bond fills and references these;
    // the driver's formpq_release frees them after each solve (and clears stale P/Q shells via
    // formpq_blk).
    GpuBondCtx &formpq_ctx;
    GpuBondCtx &formpq_pout;
    GpuBondCtx &formpq_qout;
    RenormBlock *&formpq_blk;
    // Cross-bond resident A,B stash: the previous grow's output slot (see stash_advance).
    GpuBondCtx *&g1prev;
    GpuBondCtx &cd_ctx; // per-bond distributed cre/des device region (cd_device mode)
    GpuBondCtx &ab_ctx; // per-bond frozen-side owned A/B device region
    int &g1prevBond;
    SweepTimers &tim; // cumulative per-phase wall seconds (profiling)
    // This sweep's Davidson residual threshold (the driver resolves cfg.dav_rtol /
    // dav_rtol_warm per sweep; default 1e-7).
    double dav_rtol = 1e-7;
    // This sweep's perturbative-noise amplitude (opts.noise[sweep], rank-uniform)
    // and a seed folded into the deterministic guess jitter so successive sweeps
    // perturb differently.
    double noise_lam = 0.0;
    int noise_seed = 0;
    // The grow that follows this bond's solve: +1 grows L(b-1) by site b, -1 grows R(b+2) by site
    // b+1, 0 none. A streamed cre/des region keeps the cre that grow reads.
    int grow_dir = 0;
    // The bond's predicted device sets, compared at its end with the ledger's phase peaks.
    MemForecast forecast;

    // OOC-aware block access: reload a paged-out block on demand (mirrors the
    // driver's ensureL/ensureR closures, which the warm-up needs before this
    // context exists).
    RenormBlock &ensureL(int i) {
        if (use_ooc && Lblk[i].dim() == 0)
            Lblk[i] = ooc->ensure('L', i);
        return Lblk[i];
    }
    RenormBlock &ensureR(int i) {
        if (use_ooc && Rblk[i].dim() == 0)
            Rblk[i] = ooc->ensure('R', i);
        return Rblk[i];
    }
};

// Form the missing block-level P,Q of block X on demand from its A,B (Eqs.
// 22-24), for the comp-side block of the current bond (`ext` = the complement
// orbitals). The grow does not form/store P,Q (they never hit the host block,
// the serializer or the OOC scratch — that halves the stored-block bytes and
// removes the grow's host-streamed forming); they are formed here, right before
// the matvec build, on the device when use_gpu. No-op if X already has P/Q (or
// is the vacuum/edge block).
void ensure_block_pq(SweepCtx &c, RenormBlock &X, const std::vector<int> &ext, const GpuBondCtx *stash) {
    // Reuse only a COMPLETE P/Q pair (recursion-grown or a kept host forming). A
    // half store (one family present) is re-formed as a unit — see
    // formpq_release's paired clear.
    if ((!X.P.m.empty() && !X.Q.m.empty()) || X.e.orbs.empty() || ext.empty())
        return;
    if (c.use_gpu) {
        // The scratch trim and the executor-pool release run at the top of the bond, not here,
        // ahead of the cre/des hydration (see solve_bond): both synchronise the device,
        // and issued after the hydration's asynchronous collective they would block the host on it.
        // Upload the A/B sources ONCE, shared by the P and the Q forming — with ctx=nullptr
        // each wastack would re-stream them from pageable host memory through the res pool.
        // The ctx is the PERSISTENT per-bond one: after forming, the P/Q blocks are added too,
        // and the matvec ctor references everything in it.
        // A/B host-offload: STUB blocks have no host bytes to upload — they stay resident in
        // the predecessor grow's device stash (`stash`, chained as the ctx parent below), which
        // the driver keeps alive exactly while the block is stubbed.
        c.formpq_ctx.reset();
        std::vector<const double *> cb;
        std::vector<int> cs;
        auto addops = [&](const OpStore<std::array<int, 4>> &S) {
            for (const auto &kv : S.m) {
                if (kv.second.shell())
                    continue; // stub → resident in `stash`, nothing to upload
                for (int x = 0; x < kv.second.nblocks(); ++x) {
                    cb.push_back(kv.second.blk[x].data().data());
                    cs.push_back(static_cast<int>(kv.second.blk[x].data().size()));
                }
            }
        };
        addops(X.A);
        addops(X.B);
        c.formpq_ctx.add(cb, cs);
        c.formpq_ctx.set_parent(stash); // stub A/B sources resolve through the chain
        X.P = form_comp_P_gpu(X, c.ints, ext, &c.formpq_ctx, &c.formpq_pout);
        X.Q = form_comp_Q_gpu(X, c.ints, ext, &c.formpq_ctx, &c.formpq_qout);
        c.formpq_blk = &X; // for the stale-shell clear at release
        // Classic fallback (VRAM backoff): real host P/Q → referenced from the ctx
        // instead.
        cb.clear();
        cs.clear();
        if (c.formpq_pout.empty())
            addops(X.P);
        if (c.formpq_qout.empty())
            addops(X.Q);
        if (!cb.empty())
            c.formpq_ctx.add(cb, cs); // incremental finalize uploads the tail
    }
    else {
        X.P = form_comp_P(X, c.ints, ext);
        X.Q = form_comp_Q(X, c.ints, ext);
    }
    if (c.use_gpu)
        // The forming's per-group transient scratch can reach tens of GB at a CN
        // bond (the comp side is the BIG block there). Keep the cache only at
        // comp-S-region size — retaining a monster region through the sweep starves
        // the matvec/Davidson of VRAM.
        gpu_region_scratch_trim(std::size_t(4) << 30);
    if (c.prof) { // mode-B accounting: the P/Q bytes a stored-P/Q run would carry
                  // instead
        // Count OWNED pairs only, so the cross-rank sum in the [pqform] line counts
        // each pair ONCE: the resident owned-only path holds only owned pairs, but
        // the CPU path and the non-resident GPU fallback replicate the completed
        // P/Q on every rank.
        const int rank = compop_mpi().rank;
        auto owned = [&](const std::array<int, 4> &k) {
            return compop_pair_owner(k[0] * 2 + k[2], k[1] * 2 + k[3]) == rank;
        };
        std::size_t d = 0; // VIRTUAL doubles — resident-mode diag shells count their full block
        for (const auto &kv : X.P.m)
            if (owned(kv.first))
                d += kv.second.velems();
        for (const auto &kv : X.Q.m)
            if (owned(kv.first))
                d += kv.second.velems();
        c.tim.fpq_stored_doubles += static_cast<double>(d);
    }
}

// Solve the two-site problem at bond b → fills psiBv (the block-sparse two-site
// wavefunction) and the superblock qn vectors, returns the Davidson
// ground-state energy (without ecore). Four-operator matvec (arXiv:2311.02854,
// Eq. 5/7/9-13): build-once/apply-many, batched per-symmetry-block O^R / O^L
// GEMMs, no 4M materialization. Edge bonds use the vacuum boundary block, so
// EVERY bond runs through this one path (no separate edge kernel). Dynamic
// NC/CN: normal 2-index ops on the shorter block.
double solve_bond(SweepCtx &c, int b, DotBlockVec &psiBv, std::vector<SZ> &qL, std::vector<SZ> &qR) {
    const bool sys_normal = (b + 1) <= (c.K - 1 - b);
    rss_phase_push("plan"); // bond preparation through plan.build: hydration, P/Q forming, fh, plan
    // Distributed cre/des: the dot-extension facs (2-index dot pairs, the P/Q extension) borrow
    // stored cre/des host pointers across ownership, so the SOLVE runs inside a hydration window
    // — full values in RAM for the two current blocks, stubs at rest everywhere else (the pager
    // holds the localized state; nothing hydrated reaches disk). Closed after the solve; the
    // grow opens its own window on its source block. The boundary vac needs none.
    // Distributed cre/des window for this bond. Device mode (default): both blocks hydrate into
    // ONE device region, the host stores stay stubs for good — the cre/des share leaves the host
    // peak entirely. Host mode (cd_device=0 kill switch): in-place windows as above. Audit
    // bit 16 skips the solve window to map host-side readers.
    // The bond's device housekeeping first: the previous grow's executor pool (uploaded operands,
    // res/out scratch) is dead weight from here on, and a region the preceding grow/compS left
    // cached (M²-scaled) must not sit captive while this bond's forming allocates its context —
    // the forming's resident vote must see the VRAM it can really use. Both frees synchronise the
    // whole device, so they run BEFORE the cre/des hydration issues its asynchronous collective:
    // after it, they would block the host on that collective and on every rank still arriving,
    // and that wait would land inside the P/Q forming instead of being covered by it.
    if (c.use_gpu) {
        gpu_res_release_buffers();
        gpu_region_scratch_trim(std::size_t(4) << 30);
    }
    if (c.use_gpu && !(compop_cfg().poison_foreign & 16)) {
        if (compop_cd_device_mode()) {
            const RenormBlock *Lp = (b == 0) ? nullptr : &c.ensureL(b - 1);
            const RenormBlock *Rp = (b == c.K - 2) ? nullptr : &c.ensureR(b + 2);
            CProfScope _h("bond/hydrate_cd"); // the solve window's cre/des region, disk->device
            const RenormBlock *gs = c.grow_dir > 0 ? Lp : (c.grow_dir < 0 ? Rp : nullptr);
            compop_cd_prepare(Lp, Rp, gs, c.grow_dir > 0 ? b : (c.grow_dir < 0 ? b + 1 : -1), c.cd_ctx);
        }
        else {
            if (b != 0)
                compop_hydrate_cd(c.ensureL(b - 1));
            if (b != c.K - 2)
                compop_hydrate_cd(c.ensureR(b + 2));
        }
    }
    const RenormBlock &Lb = (b == 0) ? c.vac : c.ensureL(b - 1);       // OOC: load from disk if paged
    const RenormBlock &Rb = (b == c.K - 2) ? c.vac : c.ensureR(b + 2); // (load timed into T_ooc_load)
    arrival_mark(kArrStart);
    const double tb0 = c.prof ? steady_now() : 0; // start build timing AFTER the OOC loads
    // Free the PREVIOUS bond's matvec device pool (d_op + U/V — idle since its
    // Davidson ended) BEFORE this bond's build: the P/Q forming and the comp-S
    // region reduce are the per-bond VRAM peaks and must not compete with a stale
    // pool. The pool re-allocates lazily at THIS
    // bond's matvec ctor; the d_op budget reserve survives the release.
    if (c.use_gpu)
        gpu_bs_release_matvec_buffers();
    // A/B stash validity — the predecessor grow's device-resident A/B output IS
    // this bond's stored Lb/Rb A/B (see the plan-side comment below). Computed
    // BEFORE the P/Q forming: under the A/B host-offload the comp side's stubs
    // resolve against this stash during the forming, and build_comp's comp-S
    // device forming resolves its stored sources against it too.
    const GpuBondCtx *g1ok =
        (c.use_gpu && c.g1prev && (c.g1prevBond == b - 1 || c.g1prevBond == b + 2)) ? c.g1prev : nullptr;
    // The same stash is the source of this bond's grow: the matvec may park it for the solve
    // (compop_park_stash_set); the driver brings it back before the grow.
    compop_park_stash_set(g1ok ? c.g1prev : nullptr);
    // Form the COMP side's block-level P,Q on demand from its A,B (the normal
    // side never needs them). Timed INSIDE the build bracket + its own summary
    // row (build/formPQ).
    {
        CProfScope _fpq("build/formPQ");
        mem_ledger_phase(MemPhase::FormPQ);
        double _fpq0[5] = {0, 0, 0, 0, 0}, _fpqf0 = 0;
        if (c.prof) {
            gpu_res_prof_seconds(_fpq0);
            _fpqf0 = gpu_res_gemm_flops();
        }
        struct FpqCapture { // scope guard: covers every early path out of the block
            bool on;
            double (&acc)[5];
            double &fl;
            double (&t0)[5];
            double f0;
            ~FpqCapture() {
                if (!on)
                    return;
                double t1[5];
                gpu_res_prof_seconds(t1);
                for (int i = 0; i < 5; ++i)
                    acc[i] += t1[i] - t0[i];
                fl += gpu_res_gemm_flops() - f0;
            }
        } _fpqcap{c.prof, c.tim.fpq_rg, c.tim.fpq_flops, _fpq0, _fpqf0};
        // The async OOC save reads the block BY REFERENCE — wait out a pending save
        // of this block before mutating it (wait_saved is a no-op when nothing is
        // pending).
        if (c.use_gpu) {
            c.forecast.add(MemTag::CdRegion, c.cd_ctx.resident_bytes(), MemPhase::Hydrate, MemPhase::Predict);
            c.forecast.add(MemTag::AbRegion, c.ab_ctx.resident_bytes(), MemPhase::Hydrate, MemPhase::Predict);
            c.forecast.add(MemTag::Stash, g1ok ? g1ok->resident_bytes() : 0, MemPhase::Hydrate, MemPhase::Grow);
        }
        // The formed P and Q of the complementary block, resident from the forming through the solve.
        auto forecast_pq = [&](const RenormBlock &X, const std::vector<int> &ext) {
            if (c.use_gpu)
                c.forecast.add(
                    MemTag::FormedPQ,
                    (comp_pq_resident_doubles(X, ext, true) + comp_pq_resident_doubles(X, ext, false)) * sizeof(double),
                    MemPhase::FormPQ,
                    MemPhase::Davidson);
        };
        if (sys_normal) {
            if (b != c.K - 2) {
                if (c.use_ooc) {
                    CProfScope _w("formPQ/ooc-wait");
                    c.ooc->wait_saved('R', b + 2);
                }
                forecast_pq(c.ensureR(b + 2), complement_orbs(c.K, b + 2, c.K - 1));
                ensure_block_pq(c, c.ensureR(b + 2), complement_orbs(c.K, b + 2, c.K - 1), g1ok);
            }
        }
        else if (b != 0) {
            if (c.use_ooc) {
                CProfScope _w("formPQ/ooc-wait");
                c.ooc->wait_saved('L', b - 1);
            }
            forecast_pq(c.ensureL(b - 1), complement_orbs(c.K, 0, b - 1));
            ensure_block_pq(c, c.ensureL(b - 1), complement_orbs(c.K, 0, b - 1), g1ok);
        }
    }
    // comp_shell (see run_dmrg): on the device path, build the
    // complementary-op facs as shells (structure + diagonal only) — the GPU forms
    // their full values in d_op, so build_comp skips the O(K³·M²) host bs_axpy
    // consolidation. Safe because the device matvec (GpuCompBs) reads the formed
    // d_op blocks and the Davidson preconditioner (diagonal_bs) reads only
    // operator diagonals, which the shell keeps. CPU path (or cfg.no_compshell)
    // materializes fully. The resident executor's device brackets are captured
    // around build_comp (its only executor user is the comp-S device forming) →
    // the compS-form-gpu row gets its own GPU/IO/CPU split and the grow row
    // subtracts the same share (the counters are global — like formPQ's capture).
    double _cs0[5] = {0, 0, 0, 0, 0}, _csf0 = 0;
    if (c.prof) {
        gpu_res_prof_seconds(_cs0);
        _csf0 = gpu_res_gemm_flops();
    }
    // The cre/des region's values are first read here (the comp-S forming resolves its cre/des
    // sources against it): a hydration issued asynchronously at the top of the bond is completed
    // now, after the P/Q forming it ran beside.
    compop_hydrate_cd_wait();
    mem_ledger_phase(MemPhase::CompS);
    CompH fh = build_comp(Lb, b, Rb, b + 1, c.ints, c.n_elec, c.two_sz, sys_normal, c.comp_shell, g1ok);
    if (c.prof) {
        double _cs1[5];
        gpu_res_prof_seconds(_cs1);
        for (int i = 0; i < 5; ++i)
            c.tim.csf_rg[i] += _cs1[i] - _cs0[i];
        c.tim.csf_flops += gpu_res_gemm_flops() - _csf0;
    }
    qL = fh.sys.qn;
    qR = fh.env.qn;
    if (c.prof) { // track the peak per-bond fh (dot-extended matvec operators)
                  // this sweep
        const std::size_t fhd = dotops_doubles(fh.sys) + dotops_doubles(fh.env);
        if (static_cast<double>(fhd) > g_fh_peak_doubles)
            g_fh_peak_doubles = static_cast<double>(fhd);
        rss_mark();
    }
    if (c.prof) { // per-sweep peak of the resident block-store split (the
                  // capacity figures)
        const RbB L = renorm_doubles(Lb), R = renorm_doubles(Rb);
        const double dist = static_cast<double>(L.A + L.B + L.P + L.Q + R.A + R.B + R.P + R.Q);
        const double repl = static_cast<double>(L.cd + L.S + L.H + R.cd + R.S + R.H);
        if (dist > g_store_dist_peak)
            g_store_dist_peak = dist;
        if (repl > g_store_repl_peak) {
            g_store_repl_peak = repl;
            g_store_repl_cd = static_cast<double>(L.cd + R.cd);
            g_store_repl_s = static_cast<double>(L.S + R.S);
            g_store_stub_cd = static_cast<double>(L.cd_stub + R.cd_stub);
            g_store_stub_s = static_cast<double>(L.s_stub + R.s_stub);
        }
    }
    if (c.per_bond) { // per-bond block: renorm-block sizes (with units) + the fh
                      // matvec-operator footprint
        auto MB = [](std::size_t d) { return d * 8.0 / 1048576.0; };
        const RbB L = renorm_doubles(Lb), R = renorm_doubles(Rb);
        const std::size_t fs = dotops_doubles(fh.sys), fe = dotops_doubles(fh.env);
        std::fprintf(stderr,
                     "\n##### Bond %d #####   ML %d · MR %d · %s\n",
                     b,
                     fh.ML,
                     fh.MR,
                     sys_normal ? "sys-normal(NC)" : "env-normal(CN)");
        std::fprintf(stderr,
                     "  L block  %6.0f MB   [cd %.0f · A %.0f · B %.0f · P %.0f · "
                     "Q %.0f · S %.0f · H %.0f MB]\n",
                     MB(L.total()),
                     MB(L.cd),
                     MB(L.A),
                     MB(L.B),
                     MB(L.P),
                     MB(L.Q),
                     MB(L.S),
                     MB(L.H));
        std::fprintf(stderr, "  R block  %6.0f MB\n", MB(R.total()));
        std::fprintf(stderr, "  fh ops   %6.0f MB   [sys %.0f · env %.0f MB]\n", MB(fs + fe), MB(fs), MB(fe));
    }
    CompBatched plan; // built once per bond, reused across Davidson iterations
    mem_ledger_phase(MemPhase::Matvec);
    plan.build(std::move(fh));
    if (c.prof)
        rss_mark();
    rss_phase_pop();
    plan.set_use_gpu(c.use_gpu);
    plan.set_chunk_budget(c.opts.gpu_chunk_doubles); // <=0 → cfg/adaptive (handled in comp_plan)
    plan.set_plan_batch(c.opts.plan_batch);
    // Reference the A,B stash in the MATVEC too. The stash holds the predecessor
    // grow's output A,B — which IS this bond's stored Lb/Rb A,B (forward bond b
    // reads Lblk[b-1], stashed by grow(b-1) ⇒ g1prevBond == b-1; backward bond b
    // reads Rblk[b+2], stashed by the previous backward grow ⇒ g1prevBond ==
    // b+2). The borrow-facs make the plan's operand pointers the stored blocks'
    // host pointers = the stash's registry keys, so GpuCompBs references the
    // resident device copies instead of uploading ~GBs of A,B per bond. A
    // non-matching stash simply yields no registry hits (harmless); formed
    // (shell) blocks never consult the ctx (is_formed guard). The stash's device
    // buffer stays alive through the Davidson (released only inside the NEXT
    // grow).
    if (c.use_gpu && (!c.formpq_ctx.empty() || !c.formpq_pout.empty() || !c.formpq_qout.empty())) {
        // Resident-ctx chain: block-Q → block-P → uploaded A/B sources → the A,B
        // stash. Empty heads fall through to their parent in device()/has().
        c.formpq_ctx.set_parent(g1ok);
        c.formpq_pout.set_parent(&c.formpq_ctx);
        c.formpq_qout.set_parent(&c.formpq_pout);
        plan.set_op_ctx(&c.formpq_qout);
    }
    else {
        plan.set_op_ctx(g1ok);
    }
    if (c.use_gpu) {
        // The forming scratch (comp-S and P/Q slabs) has done its work for this bond; the grow
        // re-allocates it after the solve. Freed here, it goes to U/V and the Davidson instead of
        // sitting idle through the solve.
        gpu_region_scratch_trim(0);
        // Ledger for the plan (see gpu_bs_set_external_resident_bytes): every resident device
        // buffer outside the pool that stays through the solve window. The cre/des region counts
        // only when it SURVIVES the solve — under the release policy the matvec ctor frees it
        // right after copying its operands, and reserving it anyway would leave that VRAM idle
        // for the whole bond instead of handing it to U/V and the formed set. The plan's own
        // arming (residency decided by the region's size) subtracts it a second time there.
        const std::size_t cd_b = c.cd_ctx.resident_bytes();
        const bool cd_freed = compop_mpi().size > 1 && compop_cfg().cd_release != 0 && cd_b
                              && (compop_cfg().cd_release == 1 || cd_b * 8 >= gpu_total_vram_bytes());
        gpu_bs_set_external_resident_bytes(c.formpq_qout.resident_bytes() + c.formpq_pout.resident_bytes()
                                           + c.formpq_ctx.resident_bytes() + (cd_freed ? 0 : cd_b)
                                           + c.ab_ctx.resident_bytes() + (g1ok ? g1ok->resident_bytes() : 0)
                                           + gpu_region_scratch_bytes() + compop_cd_stream_reserve_bytes());
    }
    if (c.use_gpu && c.per_bond) {
        // [vram2]: the RESIDENT device buffers that live OUTSIDE the executor g_res
        // pool — the [vram] "pool-peak" only counts d_op/U/V, so it misses these.
        // Their sum is the "consumed − pool-peak" gap. At np>1 the P/Q are
        // owner-sliced but these coexist with the matvec d_op; this line attributes
        // exactly where the non-pool VRAM goes (formpq resident P/Q, the hydrated
        // cre/des region, the A/B stash, the process-lifetime forming scratch and
        // the host-collective staging). The cd region is the per-bond ~4·K·M²·fill
        // one that does NOT shrink with the rank count — the figure to watch when
        // scaling K or M.
        auto MB = [](std::size_t b) { return b / 1048576.0; };
        const double v2[9] = {MB(c.formpq_qout.resident_bytes()),
                              MB(c.formpq_pout.resident_bytes()),
                              MB(c.formpq_ctx.resident_bytes()),
                              MB(c.cd_ctx.resident_bytes()),
                              MB(c.ab_ctx.resident_bytes()),
                              MB(g1ok ? g1ok->resident_bytes() : 0),
                              MB(gpu_region_scratch_bytes()),
                              MB(gpu_hr_staging_bytes()),
                              MB(gpu_free_vram_bytes())};
        sweep_vram2_note(v2); // the sweep report prints the per-component peak
        std::fprintf(stderr,
                     "  [vram2] formpq qout=%.0f pout=%.0f ctx=%.0f · cd-region=%.0f · ab-region=%.0f · "
                     "A/B-stash=%.0f · region-scratch=%.0f · host-stage=%.0f MB · free=%.0f MB\n",
                     v2[0],
                     v2[1],
                     v2[2],
                     v2[3],
                     v2[4],
                     v2[5],
                     v2[6],
                     v2[7],
                     v2[8]);
        // [ledger]: the booked allocations by tag (now/peak GiB since the previous line) against
        // the device memory in use; the difference is what the ledger does not book (the CUDA
        // context, library handles and their workspaces).
        const double gib = 1073741824.0;
        const MemLedgerCell dev = mem_ledger_total(MemKind::Device);
        std::fprintf(stderr,
                     "  [ledger] device %.2f GiB booked (peak %.2f) of %.2f in use · %s · pinned %.2f · managed "
                     "%.2f\n",
                     dev.now / gib,
                     dev.peak / gib,
                     (gpu_total_vram_bytes() - gpu_free_vram_bytes()) / gib,
                     mem_ledger_summary(MemKind::Device).c_str(),
                     mem_ledger_total(MemKind::Pinned).now / gib,
                     mem_ledger_total(MemKind::Managed).now / gib);
        mem_ledger_reset_peaks();
    }
    if (c.prof)
        c.tim.build += steady_now() - tb0;
    const double tm0 = c.prof ? steady_now() : 0;
    // Fully block-sparse Davidson (the paper's eigensolver, §2.1): the
    // wavefunction (DotBlockVec) AND the diagonal preconditioner (diagonal_bs)
    // are block-sparse — no dense Ψ, no dense 4M×4M diagonal. The σ-vector matvec
    // (apply_bs, Eqs. 9-13) is the GPU-able part; the subspace algebra
    // (Rayleigh-Ritz, residual, Gram-Schmidt) is on CPU, as in the paper (§3,
    // "the rest part ... serial part of the Davidson diagonalization ... executed
    // only on CPU"). psiBv carries the prediction/cross-sweep guess in and the
    // converged vector out; the sector restriction is structural (only
    // target-sector blocks exist), so no explicit mask is needed. COMPOP_RSS_TRACE:
    // per-bond host-residency attribution — VmRSS plus the ψ-sized object
    // footprints at each stage of the solve (rank 0). The host peak at scale is
    // dominated by ψ-SIZED objects (each ~M²·fill doubles), so what matters is
    // how many coexist.
    const bool rss_trace = std::getenv("COMPOP_RSS_TRACE") && compop_mpi().rank == 0;
    auto rmb = [](const DotBlockVec &v) { return dbv_doubles(v) * 8.0 / 1048576.0; };
    // in-use = live malloc bytes (real residency), retained = freed but kept in
    // the arenas (fragmentation malloc_trim could not return); mmap'd big blocks
    // show in neither.
    auto heap_line = [](char *buf, std::size_t n) { malloc_summary(buf, n); };
    char hb[96];
    if (rss_trace) {
        heap_line(hb, sizeof hb);
        std::fprintf(stderr, "[rss] b=%d entry rss=%.0fMB psi=%.0fMB %s\n", b, rss_vmrss_mb(), rmb(psiBv), hb);
    }
    rss_phase_push("davidson"); // diagonal + Krylov solve (the device plan build
                                // lands inside)
    DotBlockVec dvDiag = plan.diagonal_bs();
    if (c.use_gpu)
        c.forecast.add(MemTag::Davidson,
                       dav_device_bytes(std::max(compop_cfg().dav_maxdim, 8),
                                        static_cast<int>(dvDiag.stored()),
                                        compop_mpi().size),
                       MemPhase::Davidson,
                       MemPhase::Davidson);
    // Multi-rank: the diagonal is term-sliced like the matvec (each contribution counted once
    // globally) and has to be summed before it can precondition anything. Its BLOCK STRUCTURE is
    // rank-uniform already, so the uses that only read the structure (canonicalizing the guess)
    // need no completion, and the device solver completes the values itself into the slice it
    // preconditions with. Only the host loop needs the whole sum on the host — completed lazily
    // below, on the path that actually takes it.
    bool diag_summed = false;
    const auto complete_diag = [&] {
        if (diag_summed)
            return;
        CProfScope _dg("mv/diag-reduce");
        allreduce_dbv(dvDiag);
        diag_summed = true;
    };
    if (compop_mpi().size > 1 && !(c.use_gpu && !compop_cfg().host_davidson))
        complete_diag();
    if (rss_trace)
        std::fprintf(stderr, "[rss] b=%d diag  rss=%.0fMB diag=%.0fMB\n", b, rss_vmrss_mb(), rmb(dvDiag));
    // Canonicalize the guess to THIS bond's block structure (dim-checked): a
    // stale cross-sweep guess lives in a different basis and must be dropped, not
    // mis-shaped.
    const double seed_n0 = c.opts.cfg.debug ? norm(psiBv) : 0.0;
    psiBv = match_structure(psiBv, dvDiag);
    // A guess that match_structure ANNIHILATED (a stale layout, only roundoff
    // debris survived) must not seed the Davidson: normalizing the debris starts
    // the solve from an effectively random direction that can converge to a
    // stable wrong fixed point. Zero it — both Davidson paths (host and device
    // share the xorshift fallback) then re-seed deterministically. A genuine
    // transported guess has norm ≈ 1 and never trips this.
    const double seed_n1 = norm(psiBv);
    if (seed_n1 > 0.0 && seed_n1 < 1e-8)
        scal(psiBv, 0.0);
    if (c.opts.cfg.debug && compop_mpi().rank == 0 && seed_n0 > 1e-8 && seed_n1 < 0.5 * seed_n0)
        std::fprintf(stderr, "  [SEED-DROP] b=%d guess norm %.3e -> %.3e (stale layout)\n", b, seed_n0, seed_n1);
    // Perturbative guess jitter (the Davidson half of the trap): a
    // transported guess that is an (almost) exact EXCITED eigenvector of this
    // bond's H_eff has residual ≈ 0 — the Davidson accepts it without ever
    // expanding toward the lower root (even at a LOSSLESS bond, whose two-site
    // space is the full CI space, the sweep can stay above the exact ground
    // state; no ρ-side noise can fix a solve that never moves). A
    // deterministic, sector-conserving jitter of the guess breaks that: every
    // element of the existing canonical blocks gets a hash-indexed offset
    // (splitmix64 — reproducible, no RNG state, identical on every rank), scaled
    // to noise_lam of the guess norm. The residual is then nonzero, the subspace
    // expands, and the Davidson minimum is free to leave the root.
    // cfg.noise_jitter = 0 drops this half and leaves the decimation's density
    // enrichment alone (block2's noise model), so the two halves can be told apart.
    // The jitter conserves only (N, 2Sz), not the total spin.
    if (c.noise_lam > 0.0 && seed_n1 > 1e-8 && c.opts.cfg.noise_jitter != 0) {
        std::uint64_t h = 0x9e3779b97f4a7c15ULL ^ (static_cast<std::uint64_t>(b) << 20)
                          ^ (static_cast<std::uint64_t>(c.noise_seed) << 40);
        std::size_t nel = 0;
        for (int cc = 0; cc < n_dot_pairs(); ++cc)
            for (const BlockVec::Blk &blk : psiBv.blk[cc].blocks)
                nel += blk.m.data().size();
        const double amp = c.noise_lam * seed_n1 / std::sqrt(static_cast<double>(nel ? nel : 1));
        for (int cc = 0; cc < n_dot_pairs(); ++cc)
            for (BlockVec::Blk &blk : psiBv.blk[cc].blocks)
                for (double &v : blk.m.data()) {
                    h += 0x9e3779b97f4a7c15ULL; // splitmix64
                    std::uint64_t z = h;
                    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                    z ^= z >> 31;
                    v += amp * (static_cast<double>(z >> 11) * 0x1.0p-52 - 1.0);
                }
    }
    // Multi-rank: apply_bs covers only this rank's µ-term slice → partial σ,
    // summed here.
    const auto mvbs = [&](const DotBlockVec &v) {
        DotBlockVec w = plan.apply_bs(v);
        allreduce_dbv(w);
        return w;
    };
    // On the GPU run the WHOLE Davidson on the device (V/W resident; σ round-trips only for the
    // multi-rank Allreduce). NaN ⇒ device path unavailable (VRAM / kill switch / CPU build) →
    // the host loop below. Under MPI the device-vs-host decision is COLLECTIVE (davidson_bs_gpu
    // votes internally), so every rank must enter the call — including CPU-only ranks.
    double e = (c.use_gpu || compop_mpi().size > 1) ? plan.davidson_bs_gpu(dvDiag,
                                                                           psiBv,
                                                                           /*max_it=*/120,
                                                                           c.dav_rtol,
                                                                           /*diag_partial=*/!diag_summed)
                                                    : std::numeric_limits<double>::quiet_NaN();
    const bool device_solved = !std::isnan(e);
    if (device_solved)
        g_bond_dav_iters = gpu_davidson_last_iters();
    else {
        // A/B host-offload: with A/B stubs in play the HOST executor would read
        // stub bytes as operator values (the plan's op_data points at them) —
        // corrupt silently. The offload requires the device path end-to-end; fail
        // loudly instead.
        if (Lb.ab_stub || Rb.ab_stub)
            throw std::runtime_error("compop: host Davidson fallback at a bond with A/B stubs (ab_offload) "
                                     "— "
                                     "rerun with COMPOP_AB_OFFLOAD=0 or free more VRAM");
        complete_diag(); // the host loop preconditions with the whole sum
        e = davidson_ground_bs(mvbs,
                               dvDiag,
                               psiBv,
                               /*max_it=*/120,
                               c.dav_rtol,
                               /*trace=*/c.opts.cfg.debug && b == 0);
    }
    if (compop_mpi().size > 1) {
        // Make rank 0's converged Ψ and energy authoritative: decimation, grow and
        // prediction then run on bit-identical data on every rank, so per-solve FP
        // drift across ranks can never accumulate across bonds (the
        // replicated-operator model depends on this). The device Davidson already
        // returns the same bits on every rank (its answer is the all-gather of the
        // ranks' slices), so only the host loop's per-rank result is broadcast.
        if (!device_solved) {
            CProfScope _pb("mv/psi-bcast");
            bcast_dbv(psiBv);
        }
        compop_bcast_double(e);
    }
    if (c.prof) {
        c.tim.mv += steady_now() - tm0;
        rss_mark();
    }
    rss_phase_pop();
    if (rss_trace) {
        heap_line(hb, sizeof hb);
        std::fprintf(stderr,
                     "[rss] b=%d dav   rss=%.0fMB psi=%.0fMB diag=%.0fMB %s\n",
                     b,
                     rss_vmrss_mb(),
                     rmb(psiBv),
                     rmb(dvDiag),
                     hb);
    }
    // The solve's hydration windows stay open: the grow consumes one of the two
    // blocks next and reuses its window (cd_hydrated); the driver closes both
    // right after the grow.
    compop_park_stash_set(nullptr);
    return e;
}

} // namespace

std::vector<double> fit_noise_schedule(const std::vector<double> &noise, int n_sweeps, bool cut) {
    for (const double x : noise)
        if (!std::isfinite(x) || x < 0.0) {
            std::string got;
            for (const double y : noise) {
                char buf[32];
                std::snprintf(buf, sizeof buf, "%g", y);
                got += (got.empty() ? "" : ", ") + std::string(buf);
            }
            throw std::invalid_argument("noise amplitudes must be finite and >= 0; got [" + got + "]");
        }
    const std::size_t room = static_cast<std::size_t>(std::max(0, n_sweeps - 1));
    if (noise.size() <= room)
        return noise;
    if (!cut)
        throw std::invalid_argument(
            "noise schedule has " + std::to_string(noise.size()) + " entries but only " + std::to_string(n_sweeps)
            + " sweeps will run, so the final sweep would be noisy and its retained MPS is not the variational "
              "optimum of its own basis. Shorten the schedule or raise n_sweeps.");
    return std::vector<double>(noise.begin(), noise.begin() + static_cast<std::ptrdiff_t>(room));
}

double compop_last_dw() {
    return g_last_dw;
}
int compop_last_sweeps() {
    return g_last_sweeps;
}
bool compop_last_converged() {
    return g_last_converged;
}

double run_dmrg(const FCIDUMP &fd,
                int n_elec,
                int two_sz,
                int max_bond,
                int n_sweeps,
                const RunOptions &opts_in,
                SessionState *keep,
                MeasureHook *measure) {
    const int K = fd.norb;
    compop_measurements_reset(); // the run's measurement pass publishes fresh
                                 // results (or none)
    g_last_dw = std::numeric_limits<double>::quiet_NaN();
    g_last_sweeps = 0;
    g_last_converged = false;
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
        // The noise schedule is not part of the POD payload — broadcast it
        // separately (the per-sweep λ must be rank-uniform: the noise mix is a
        // collective in the decimation).
        long nn = static_cast<long>(opts.noise.size());
        compop_bcast_bytes(&nn, sizeof nn);
        opts.noise.resize(static_cast<std::size_t>(nn));
        if (nn)
            compop_bcast_bytes(opts.noise.data(), static_cast<std::size_t>(nn) * sizeof(double));
    }
    // The final sweep runs without noise: a longer schedule is cut to fit (rank-uniform, the
    // schedule is broadcast above).
    const bool noise_given = !opts.noise.empty();
    {
        const std::size_t given = opts.noise.size();
        opts.noise = fit_noise_schedule(opts.noise, n_sweeps, /*cut=*/true);
        static bool noted = false;
        if (root && !noted && opts.noise.size() < given) {
            noted = true;
            std::fprintf(stderr,
                         "[compop] noise: %zu entries do not fit %d sweeps, using the first %zu (the final sweep "
                         "runs without noise)\n",
                         given,
                         n_sweeps,
                         opts.noise.size());
        }
    }
    // Publish the tuning configuration process-wide BEFORE anything consults it.
    // From here on the engine reads compop_cfg(), never the environment.
    compop_cfg_set(opts.cfg);
    compop_owner_map_setup(K, opts.cfg.owner_s_weight);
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
    // Opt-in device-resident block-sparse path (GpuCompBs matvec + GPU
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
    if (sym_mode() == SymMode::SU2) {
        // The spin-adapted sweep: its own driver over the coupled-basis pieces, with the same
        // retained-state and measurement-hook contract as the Abelian one (the hook sees the
        // bond objects UNCOUPLED, so the measurement passes are reused verbatim). The bond solve
        // and the grow run on the device when asked (the Abelian executor and fused projection on
        // the spin-adapted plan and recipe); above one rank the terms are distributed over
        // replicated blocks; out-of-core paging holds the bond's working set only.
        if (noise_given)
            throw std::runtime_error("run_dmrg: the perturbative-noise schedule is not available in "
                                     "SU(2) mode yet");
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
        so.measure_observables = measure != nullptr; // the hook's passes want ⟨S²⟩/entropies too
        const SU2SweepResult r = run_dmrg_su2(fd, n_elec, two_sz, so);
        rss_sampler_stop();
        if (keep)
            keep->isometries_only = false;
        g_last_dw = r.discarded;
        g_last_sweeps = static_cast<int>(r.sweep_energies.size());
        g_last_converged = r.converged;
        return r.energy;
    }
    // RESUME mode: `keep` doubles as the INPUT when it already holds a retained
    // state — the run then starts from that MPS instead of the warm-up (the
    // session's project(): re-decimating to a DIFFERENT max_bond at every bond of
    // the first sweep IS the bond-dimension projection, up or down; the remaining
    // sweeps re-optimize in the new basis). The retained chains/pager are moved
    // in below and handed back through the same keep hook at return.
    const bool resume = keep && keep->valid();
    // A trial start is a resume whose retained operator blocks are void because the
    // Hamiltonian changed under them. Only the isometry chain carries over, so the
    // warm-up still runs — it takes each CenvBc[k] instead of deriving it, and
    // grow_renorm_left_bs below rebuilds Rblk against the new `ints`.
    const bool trial_start = resume && keep->isometries_only;
    // A trial start from the system chain (a save after a forward half) rebuilds the left blocks
    // instead and starts with a backward half.
    const bool trial_sys = trial_start && keep->trial_sys;
    if (resume) {
        if (keep->K != K || keep->n_elec != n_elec || keep->two_sz != two_sz)
            throw std::runtime_error("run_dmrg: retained MPS belongs to a different system");
        if (keep->use_ooc != opts.ooc)
            throw std::runtime_error("run_dmrg: retained MPS has a different OOC mode");
        if (n_sweeps < 1)
            throw std::runtime_error("run_dmrg: resume needs n_sweeps >= 1");
        if (trial_start && static_cast<int>((trial_sys ? keep->CsysBc : keep->CenvBc).size()) != K)
            throw std::runtime_error("run_dmrg: a trial start needs a full-length isometry chain");
    }
    // A plain resume's first sweep solves in mixed bases — the side it re-decimates
    // first is already at the new max_bond while the other is still in the old one —
    // so its bond energies are not variational and must not set the sweep minimum.
    // A trial start rebuilt the whole environment chain, so its sweep 0 counts.
    const bool mixed_first = resume && !trial_start;
    // Comp-op device forming (comp_shell): on by default on the GPU path.
    // cfg.no_compshell forces the materialized build (comp-ops built + uploaded
    // on the host, GPU never forms) — same binary, so a single run toggles the
    // forming in isolation (build_comp / matvec cost + VRAM).
    const bool comp_shell = use_gpu && !opts.cfg.no_compshell;
    bsprof_set_enabled(prof);             // drive the fine-grained bs+GPU profiler from the
                                          // option, not the env
    cprof_set_enabled(prof);              // and the host construction profiler (grow/build breakdown)
    gpu_res_prof_set_enabled(prof);       // and the GROW's GPU device-time split (resident executor)
    prof_set_level(root ? profiling : 0); // shared level for the scattered per-bond markers
                                          // ([vram]/[COMPB]/[PLAN]...) — prints on rank 0 only
    const auto now = steady_now;          // wall-clock helper (shared with solve_bond)
    SweepTimers tim;                      // cumulative per-phase wall seconds (sweep_prof.hpp)
    const double t_all0 = prof ? now() : 0;

    auto complement = [&](int lo, int hi) { return complement_orbs(K, lo, hi); };
    // Lblk[k] = renormalized block {0..k}; Rblk[k] = block {k..K-1}.
    std::vector<RenormBlock> Lblk(K), Rblk(K);
    // The truncation matrices are stored block-sparse (BlockC) and the
    // wavefunction stays a DotBlockVec end-to-end (no dense Ψ);
    // grow_renorm/truncate_block take a transient dense C (densified locally).
    std::vector<BlockC> CsysBc(K), CenvBc(K);

    // Out-of-core paging (the paper's out-of-core operator streaming,
    // arXiv:2311.02854 §3). Page the renormalized blocks to disk so only a
    // sliding window (~2-3 blocks: the carried system/environment block + one
    // transient load) is resident — peak RAM O(1 bond) instead of O(K). Opt-in
    // via COMPOP_OOC (the helpers below are no-ops when off). The truncation
    // matrices (CsysBc/CenvBc) and warm-start guesses stay in RAM.
    // Invariant: a block is freed only AFTER it is saved, and
    // ensure*() reloads on demand — so over-eviction only costs a reload, never a
    // correctness bug.
    const bool use_ooc = opts.ooc;
    std::unique_ptr<BlockPager> pager;
    std::unique_ptr<AsyncOoc> ooc; // async write-back + prefetch (paper Fig. 1c) — hides the disk wait
    if (use_ooc) {
        if (resume) { // the retained blocks live in the OLD pager's scratch — reuse
                      // it
            pager = std::move(keep->pager);
            ooc = std::move(keep->ooc);
        }
        else {
            pager = std::make_unique<BlockPager>(opts.scratch_dir.empty() ? ooc_scratch_root() : opts.scratch_dir);
            pager->share_root_entries();
            // Declared AFTER Lblk/Rblk+pager → destroyed first, so ~AsyncOoc drains
            // its queue while the borrowed blocks are still alive.
            ooc = std::make_unique<AsyncOoc>(*pager);
        }
    }
    if (resume) {           // adopt the retained chains (stale entries are overwritten
                            // before any read, exactly as in a continuing multi-sweep run)
        if (!trial_start) { // same Hamiltonian: blocks and both chains carry over
            Lblk = std::move(keep->Lblk);
            Rblk = std::move(keep->Rblk);
            CsysBc = std::move(keep->CsysBc);
        }
        else {
            // These were renormalized against the previous Hamiltonian, so keeping them
            // would mix two Hamiltonians into one energy. Released here, not at the
            // handoff, so the rebuild never holds two chains at once. The other side's
            // chain stays empty: sweep 0 builds it as a fresh run does.
            keep->Lblk.clear();
            keep->Rblk.clear();
            if (trial_sys) {
                CsysBc = std::move(keep->CsysBc);
                keep->CenvBc.clear();
            }
            else {
                keep->CsysBc.clear();
            }
        }
        if (!trial_sys)
            CenvBc = std::move(keep->CenvBc);
    }
    // A/B host-offload (config.hpp ab_offload, AUTO-ON): the grow spills the
    // freshly renormalized A/B to the pager (AbWriter, background) and keeps
    // diagonal stubs on the host backed by the device stash; the grown side's
    // stubs are consumed device-resident through solve + next grow (never
    // hydrated), the other half hydrates per bond. Exact and bit-identical.
    // Requires the pager (ooc) and the GPU grow.
    const bool ab_off = use_ooc && opts.gpu && opts.cfg.ab_offload != 0;
    std::unique_ptr<AbWriter> abw;
    if (ab_off) {
        abw = std::make_unique<AbWriter>(*pager);
        if (root)
            std::fprintf(stderr, "[compop] A/B host-offload: ON (stubs + pager spill)\n");
    }
    // Frozen-side A/B device window: hydrate the solve bond's
    // non-stash side disk->device instead of disk->host. The host store keeps its stubs, so the
    // hydration transient leaves the host peak, and every consumer (P/Q forming, comp-S forming,
    // the matvec plan) references ONE resident copy through the process-wide fallback instead of
    // re-staging the share per call. Falls back to the host window per bond when the region would
    // crowd the matvec pool (free-VRAM check in hydrate_ab_bond).
    const bool ab_device = ab_off && compop_cd_device_mode();
    GpuBondCtx ab_ctx;
    ab_ctx.set_mem_tag(MemTag::AbRegion);
    compop_ab_ctx_set(&ab_ctx);
    struct AbCtxClear {
        ~AbCtxClear() { compop_ab_ctx_set(nullptr); }
    } ab_ctx_clear;
    if (ab_device && root)
        std::fprintf(stderr, "[compop] A/B device window: ON\n");
    // Hydrate a block's A/B stubs from the pager spill (no-op for full blocks / when the device
    // stash covers the block — the caller passes that knowledge; the spill write must land first).
    auto hydrate_ab = [&](RenormBlock &X, char side, int idx, bool stash_covered) {
        if (!X.ab_stub || stash_covered)
            return;
        const double t0 = prof ? steady_now() : 0;
        abw->wait(side, idx);       // the spill write must land first
        ooc->wait_saved(side, idx); // the async block save reads X by reference —
                                    // no mutation under its feet (sync mode: no-op)
        pager->load_ab(side, idx, X);
        if (prof)
            tim.ooc_load += steady_now() - t0;
    };
    // The rank's owned A/B share of one block (VIRTUAL doubles) -- exactly what spill_ab wrote to
    // the pager, so it sizes the device window the spill stream will fill.
    auto ab_owned_doubles = [&](const RenormBlock &X) {
        const int np = compop_mpi().size, rk = compop_mpi().rank;
        std::size_t d = 0;
        for (const auto *st : {&X.A, &X.B})
            for (const auto &kv : st->m) {
                const std::array<int, 4> &k = kv.first;
                if (np > 1 && compop_pair_owner(k[0] * 2 + k[2], k[1] * 2 + k[3]) != rk)
                    continue;
                d += kv.second.velems();
            }
        return d;
    };
    // One bond's A/B window, both sides at once. Device mode streams the spill files straight
    // into the region (host stays stubs); the fallback (VRAM pressure, CPU path, one rank)
    // hydrates in place. The previous bond's window is released here either way.
    int ab_win_r = -100; // the R block whose owned A/B share is in the window, else -100
    auto hydrate_ab_bond = [&](RenormBlock *L, int li, bool covL, RenormBlock *R, int ri, bool covR) {
        CProfScope _ab("ooc/ab-load");
        RenormBlock *w[2] = {(L && L->ab_stub && !covL) ? L : nullptr, (R && R->ab_stub && !covR) ? R : nullptr};
        const char ws[2] = {'L', 'R'};
        const int wi[2] = {li, ri};
        ab_ctx.release_buffer();
        ab_win_r = -100;
        if (!w[0] && !w[1])
            return;
        bool dev = ab_device;
        std::size_t total = 0;
        if (dev) {
            for (int s = 0; s < 2; ++s)
                if (w[s])
                    total += ab_owned_doubles(*w[s]);
            // The grow stash's reserve: the matvec's retained d_op slot + a U/V floor. When the
            // window would eat into that, this bond runs the host path -- correct either way.
            const std::size_t freeB = gpu_bs_clean_free_bytes();
            const std::size_t need = (total + gpu_bs_dop_slot_doubles() + (std::size_t{128} << 20)) * sizeof(double);
            if (total == 0 || freeB == 0 || need > freeB)
                dev = false;
        }
        if (!dev) {
            for (int s = 0; s < 2; ++s)
                if (w[s])
                    hydrate_ab(*w[s], ws[s], wi[s], false);
            return;
        }
        const double t0 = prof ? steady_now() : 0;
        ab_ctx.alloc_resident(total);
        std::size_t cur = 0;
        for (int s = 0; s < 2; ++s)
            if (w[s]) {
                abw->wait(ws[s], wi[s]);       // the spill write must land first
                ooc->wait_saved(ws[s], wi[s]); // no mutation under the async block save
                cur = pager->load_ab_device(ws[s], wi[s], *w[s], ab_ctx, ab_ctx.stash_buffer(), cur);
            }
        if (cur != total)
            throw std::runtime_error("hydrate_ab_bond: the A/B spill stream does not match the owned share");
        if (w[1])
            ab_win_r = ri;
        if (prof)
            tim.ooc_load += steady_now() - t0;
    };
    // Async OOC (paper §3): save() enqueues a background write-back (the block stays resident until freeL/R,
    // which wait_saved() only for the residual not already hidden behind the next bond's compute); ensure()
    // returns a prefetched block (moved out) or falls back to a sync load. The [OOC] wait totals come from
    // the engine's residual save/load waits (what async could NOT hide), not the full I/O. sweep_phase flips
    // true just before the sweep loop (warm-up disk writes are excluded from the sweep OOC rows).
    bool sweep_phase = false;
    // COMPOP_RSS_TRACE: the bond's host-memory peaks by phase (rank 0) — the
    // sampler's attribution, so a within-phase transient shows up here with its
    // name even when no mark point sees it.
    const bool rss_trace = std::getenv("COMPOP_RSS_TRACE") && root;
    auto rss_bond_peaks_line = [&](int b) {
        if (!rss_trace)
            return;
        const RssPeaks pk = rss_phase_peaks_bond();
        std::string line;
        for (std::size_t i = 0; i < pk.size() && i < 6; ++i) {
            char e[160];
            std::snprintf(e, sizeof e, "%s%s %.0f", i ? " · " : "", pk[i].first.c_str(), pk[i].second);
            line += e;
        }
        std::fprintf(stderr, "[rss] b=%d peaks(MB): %s\n", b, line.c_str());
    };
    auto saveL = [&](int i) {
        if (use_ooc)
            ooc->save('L', i, Lblk[i]);
    };
    auto saveR = [&](int i) {
        if (use_ooc)
            ooc->save('R', i, Rblk[i]);
    };
    auto freeL = [&](int i) {
        if (!use_ooc)
            return;
        ooc->wait_saved('L', i);
        compop_purge_block_keys(Lblk[i]); // heap addresses recycle — no stale registry keys
        Lblk[i] = RenormBlock();
    };
    auto freeR = [&](int i) {
        if (!use_ooc)
            return;
        ooc->wait_saved('R', i);
        compop_purge_block_keys(Rblk[i]);
        Rblk[i] = RenormBlock();
    };
    // A block of the opposite side is read by one bond of a half (the solve's environment or
    // system block), and the half that follows grows that side anew, so its files go as soon as
    // that bond is done. The one-orbital edge blocks L[0] and R[K-1] are never re-grown and stay.
    auto dropBlock = [&](char side, int i) {
        if (!use_ooc || (side == 'L' && i <= 0) || (side == 'R' && i >= K - 1))
            return;
        ooc->wait_saved(side, i);
        if (abw)
            abw->wait(side, i);
        pager->remove(side, i);
    };
    auto ensureL = [&](int i) -> RenormBlock & {
        if (use_ooc && Lblk[i].dim() == 0)
            Lblk[i] = ooc->ensure('L', i);
        return Lblk[i];
    };
    auto ensureR = [&](int i) -> RenormBlock & {
        if (use_ooc && Rblk[i].dim() == 0)
            Rblk[i] = ooc->ensure('R', i);
        return Rblk[i];
    };
    // The MPS/renorm side of OOC: the BlockC
    // truncation matrices. The just-built CsysBc[b] / CenvBc[b+1] stays resident
    // through grow + predict, then is persisted (the other sweep direction
    // reloads it) and freed; the cross-bond predict input loads a fresh copy.
    // save/load timed into T_ooc_* like the blocks.
    // Warm-start wavefunctions are the same on every rank (each bond's Ψ is), so only rank 0 keeps
    // them on disk. A load is collective: rank 0 reads the entry and hands its bytes to the others.
    auto saveGuess = [&](const char *tag, int b, const DotBlockVec &v) {
        if (compop_mpi().rank == 0)
            pager->save_dotvec(tag, b, v);
    };
    auto loadGuess = [&](const char *tag, int b, DotBlockVec &out) {
        const bool root0 = compop_mpi().rank == 0;
        int have = root0 && pager->has(tag, b) ? 1 : 0;
        if (compop_mpi().size > 1)
            compop_bcast_bytes(&have, sizeof have);
        if (!have)
            return false;
        if (compop_mpi().size == 1) {
            out = pager->load_dotvec(tag, b);
            return true;
        }
        std::string bytes;
        if (root0) {
            std::ostringstream os;
            write_dotblockvec(os, pager->load_dotvec(tag, b));
            bytes = os.str();
        }
        long long nb = static_cast<long long>(bytes.size());
        compop_bcast_bytes(&nb, sizeof nb);
        bytes.resize(static_cast<std::size_t>(nb));
        compop_bcast_bytes(bytes.data(), bytes.size());
        std::istringstream is(bytes);
        out = read_dotblockvec(is);
        return true;
    };
    auto saveFreeCs = [&](int b) {
        if (!use_ooc)
            return;
        const double t = prof ? now() : 0;
        pager->save_blockc("Cs", b, CsysBc[b]);
        if (prof && sweep_phase)
            tim.ooc_save += now() - t;
        CsysBc[b] = BlockC();
    };
    auto saveFreeCe = [&](int b) {
        if (!use_ooc)
            return;
        const double t = prof ? now() : 0;
        pager->save_blockc("Ce", b, CenvBc[b]);
        if (prof && sweep_phase)
            tim.ooc_save += now() - t;
        CenvBc[b] = BlockC();
    };
    // Fresh copy of a truncation matrix from disk for the cross-bond predict
    // input. A never-built entry (the un-truncated init edge block, e.g.
    // CenvBc[K-1]) has no file → return empty BlockC, matching the default-empty
    // in-memory entry (predict treats it as lossless → no prediction).
    auto loadCe = [&](int b) {
        if (!pager->has("Ce", b))
            return BlockC();
        const double t = prof ? now() : 0;
        BlockC c = pager->load_blockc("Ce", b);
        if (prof && sweep_phase)
            tim.ooc_load += now() - t;
        return c;
    };
    auto loadCs = [&](int b) {
        if (!pager->has("Cs", b))
            return BlockC();
        const double t = prof ? now() : 0;
        BlockC c = pager->load_blockc("Cs", b);
        if (prof && sweep_phase)
            tim.ooc_load += now() - t;
        return c;
    };

    // ---- Profiling summary (profiling>=1): a per-sweep / warm-up block with
    // mem/VRAM + a timing tree, printed by sweep_prof.cpp. The wrappers close
    // over the sweep state the printer cannot see: the ooc waits, the resident
    // block arrays and the scratch directory.
    auto take_snap = [&](ProfSnap &snap) {
        prof_take_snap(snap,
                       tim,
                       use_ooc ? ooc->save_wait_s() : tim.ooc_save,
                       use_ooc ? ooc->load_wait_s() : tim.ooc_load);
    };
    // Per-sweep OOC scratch-directory size (the on-disk footprint OOC trades host
    // RAM for). 0 when OOC is off. Walked once per summary (cheap vs a sweep).
    auto ooc_dir_mb = [&]() -> double {
        if (!use_ooc || !pager)
            return 0.0;
        std::error_code ec;
        double mb = 0.0;
        for (std::filesystem::recursive_directory_iterator it(pager->dir(), ec), end; !ec && it != end; ++it)
            if (it->is_regular_file(ec))
                mb += static_cast<double>(it->file_size(ec)) / 1048576.0;
        return mb;
    };
    // Called on EVERY rank (prof_emit_summary runs the per-rank mem gather + the
    // aggregate-GPU throughput allreduce as collectives, then prints on rank 0
    // only). ooc_dir_mb walks this rank's scratch subdir; the summary sums the
    // per-rank sizes to the run's total footprint.
    auto emit_summary = [&](const char *label,
                            double energy,
                            const ProfSnap &a,
                            const ProfSnap &b,
                            double dw = std::numeric_limits<double>::quiet_NaN(),
                            double de = std::numeric_limits<double>::quiet_NaN(),
                            const char *energy_note = nullptr) {
        prof_emit_summary(label, energy, a, b, ooc_dir_mb(), use_ooc, deep, dw, de, energy_note);
        // The scratch by kind of file: renormalized blocks (blk_*), their spilled A/B (ab_*), the
        // truncation matrices (Cs/Ce) and the warm-start wavefunctions (Gf/Gb) — summed over the
        // ranks, and the largest rank's. Collective (every rank reaches the summary).
        if (use_ooc && pager) {
            double kb[5] = {0, 0, 0, 0, 0};
            std::error_code ec;
            for (std::filesystem::directory_iterator it(pager->dir(), ec), end; !ec && it != end; ++it) {
                if (!it->is_regular_file(ec))
                    continue;
                const std::string f = it->path().filename().string();
                const int k = f.rfind("blk_", 0) == 0                              ? 0
                              : f.rfind("ab_", 0) == 0                             ? 1
                              : (f.rfind("Cs_", 0) == 0 || f.rfind("Ce_", 0) == 0) ? 2
                              : (f.rfind("Gf_", 0) == 0 || f.rfind("Gb_", 0) == 0) ? 3
                                                                                   : 4;
                kb[k] += static_cast<double>(it->file_size(ec)) / 1e9;
            }
            double ks[5], km[5];
            std::copy(kb, kb + 5, ks);
            std::copy(kb, kb + 5, km);
            compop_allreduce_sum(ks, 5);
            compop_allreduce_max_doubles(km, 5);
            if (root)
                std::fprintf(stderr,
                             "  OOC scratch by kind, GB (all ranks / largest rank): blocks %.0f/%.1f · A/B spill "
                             "%.0f/%.1f · truncation %.0f/%.1f · warm starts %.0f/%.1f · other %.0f/%.1f\n",
                             ks[0],
                             km[0],
                             ks[1],
                             km[1],
                             ks[2],
                             km[2],
                             ks[3],
                             km[3],
                             ks[4],
                             km[4]);
        }
    };
    // Distributed cre/des device region (cd_device mode): re-filled per bond by solve_bond or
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
    // Warm-up: build all right blocks by growing leftward from {K-1}, capping
    // each freshly grown (4*M) block back to M via the block-Hamiltonian
    // low-energy basis. This keeps the warm-up O(M) instead of the intractable
    // lossless 4^(K-k). This is the dense path (not OpenMP-parallelized), so
    // let BLAS use threads here; the sweep resets it to 1. A plain resume skips it
    // entirely — the retained state already carries the full block chain. A trial
    // start runs it, rebuilding the blocks, but takes the isometries.
    // A trial start from a system chain is the mirror image: the left blocks are grown rightward
    // from {0} with the supplied isometries, as the forward sweep grows them, and the run starts
    // backward at bond K-2, which reads L[K-3] and the init block {K-1}.
    if (trial_sys) {
        set_blas_threads(omp_get_max_threads());
        Lblk[0] = init_renorm_block(0, ints, complement(0, 0));
        saveL(0);
        for (int k = 1; k <= K - 3; ++k) {
            double tp = prof ? now() : 0;
            if (use_ooc)
                CsysBc[k] = loadCs(k);
            RenormBlock &X = ensureL(k - 1);
            if (CsysBc[k].empty())
                throw std::runtime_error("run_dmrg: the trial chain is missing the isometry at site "
                                         + std::to_string(k));
            if (CsysBc[k].blockDim != X.dim() || !CsysBc[k].sysSide)
                throw std::runtime_error("run_dmrg: trial chain isometry at site " + std::to_string(k) + " is "
                                         + (CsysBc[k].sysSide ? "sys-side" : "env-side")
                                         + " with blockDim=" + std::to_string(CsysBc[k].blockDim)
                                         + ", expected sys-side blockDim=" + std::to_string(X.dim()));
            if (prof) {
                tim.decimate += now() - tp;
                tp = now();
            }
            if (use_gpu) {
                // As the forward sweep grows: this rank keeps its own A/B only (spilled to the
                // pager, stubs in the block) and the P/Q are left to the consuming bond.
                if (ab_off && X.ab_stub)
                    hydrate_ab(X, 'L', k - 1, false);
                cd_grow_window_open(X, /*sysSide=*/true, k);
                compop_purge_block_keys(Lblk[k]);
                std::vector<std::pair<std::array<int, 5>, BlockSparseOp>> spill;
                Lblk[k] = grow_renorm_bs_gpu(X,
                                             k,
                                             ints,
                                             complement(0, k),
                                             CsysBc[k],
                                             nullptr,
                                             nullptr,
                                             {},
                                             /*form_pq=*/false,
                                             ab_off ? &spill : nullptr);
                compop_localize_stores(X);
                compop_cd_stream_end();
                compop_cd_region_release();
                if (ab_off && !spill.empty())
                    abw->submit('L', k, std::move(spill));
            }
            else {
                Lblk[k] = grow_renorm_bs(X, k, ints, complement(0, k), CsysBc[k], /*form_pq=*/false);
            }
            if (prof)
                tim.grow += now() - tp;
            saveL(k);
            freeL(k - 1);
            saveFreeCs(k); // OOC: persist the isometry; the backward predict reloads it
        }
        Rblk[K - 1] = init_renorm_block(K - 1, ints, complement(K - 1, K - 1));
        saveR(K - 1);
        freeR(K - 1); // loaded on demand at backward bond K-3
        freeL(K - 3); // last warm-up block, on disk; the sweep loads L blocks on demand
        if (prof) {   // ALL ranks (emit_summary runs collectives; only rank 0 prints)
            ProfSnap snap_w;
            take_snap(snap_w);
            emit_summary("Warmup", std::nan(""), snap_run0, snap_w);
        }
    }
    if (!resume || (trial_start && !trial_sys)) {
        set_blas_threads(omp_get_max_threads());
        Rblk[K - 1] = init_renorm_block(K - 1, ints, complement(K - 1, K - 1));
        saveR(K - 1); // OOC: persist every R block; the sweep reloads them on demand
        const bool dbg_warm = root && opts.cfg.debug;
        // Warm-up seed dimension cap (COMPOP_WARMUP_BOND /
        // RunOptions::warmup_bond). The warm-up is only a seed for the first
        // sweep, so capping it below max_bond avoids the lossless "knee" block
        // whose cost grows ∝dim², without changing the final (variational) energy —
        // the sweep refines the basis to max_bond regardless. 0 = use max_bond (no
        // cap).
        const int warmup_cap = opts.warmup_bond > 0 ? std::min(opts.warmup_bond, max_bond) : max_bond;
        for (int k = K - 2; k >= 1; --k) {
            // Target block filling proportional to the global target: block {k..K-1}
            // has (K-k) of the K orbitals, so n_target = round(n_elec·(K-k)/K). Keeps
            // the warm-up chain proportional.
            const int n_target = (int)std::lround(double(n_elec) * (K - k) / K);
            const RenormBlock &Xr = ensureR(k + 1);
            std::vector<SZ> rawqn; // freshly-grown (untruncated) 4M-basis QN — only
                                   // for the [DBG] line
            int rawdim = 0;
            // Warm-up grows R leftward and caps each block to the seed dimension.
            // Build ONLY the block Hamiltonian (only_h — one operator, not the full
            // O(K²) compop set, Eq. 19), densify it for the per-sector eigh (decimation
            // is on CPU per the paper, §3 "the decimation step is simply done on
            // CPU"), derive the chemical-potential basis C, then grow by the recipes
            // (grow_renorm_left_bs: each operator formed from Xr's stored operators and
            // projected Cᵀ·O·C on its own, Eqs. 15-18, so the full 4M-dim operator set
            // is never materialized). Covers both truncating (4·dim > cap) and
            // lossless (4·dim ≤ cap) steps: a lossless C keeps all 4·dim states but is
            // non-empty, so the recipe grow still runs.
            double tp = prof ? now() : 0; // attribute the warm-up to the same phase
                                          // timers as the sweep, so
            if (trial_start) {            // its summary tree reads
                // Take the supplied isometry instead of deriving one from this
                // Hamiltonian's block-H eigenbasis. Skipping build_env_dotblocks +
                // lowest_h_eigvecs is what makes a trial warm-up cheaper than a cold one.
                if (use_ooc)
                    CenvBc[k] = loadCe(k);
                // The chain is self-consistent by construction (CenvBc[k].blockDim ==
                // CenvBc[k+1].keptDim, 4 at the K-1 edge), so a mismatch means the chain
                // does not belong to this run. Hard error, not a silent renormalization
                // against the wrong basis.
                if (CenvBc[k].empty())
                    throw std::runtime_error("run_dmrg: the trial chain is missing the isometry at site "
                                             + std::to_string(k));
                if (CenvBc[k].blockDim != Xr.dim() || CenvBc[k].sysSide)
                    throw std::runtime_error("run_dmrg: trial chain isometry at site " + std::to_string(k) + " is "
                                             + (CenvBc[k].sysSide ? "sys-side" : "env-side")
                                             + " with blockDim=" + std::to_string(CenvBc[k].blockDim)
                                             + ", expected env-side blockDim=" + std::to_string(Xr.dim()));
            }
            else {
                const EnvDotOps Hs = build_env_dotblocks(Xr,
                                                         k,
                                                         ints,
                                                         /*with_factors=*/false,
                                                         /*with_pairs=*/false,
                                                         /*only_h=*/true);
                if (prof) {
                    tim.build += now() - tp;
                    tp = now();
                }
                // The warm-up step is dense by design: one (4·dim)² matrix per orbital,
                // eigen-decomposed whole. dim is the warm-up cap, so an unset warmup_bond
                // makes it the production bond dimension — 10 GB of matrix and an O((4M)³)
                // eigensolve per orbital. Fail with the reason instead of thrashing.
                if (const std::size_t dd = static_cast<std::size_t>(4 * Xr.dim())) {
                    const double gb = static_cast<double>(dd) * dd * sizeof(double) / 1e9;
                    if (gb > 8.0) {
                        char msg[256];
                        std::snprintf(msg,
                                      sizeof msg,
                                      "[compop] warm-up: the dense H fold at orbital %d would be %.1f "
                                      "GB "
                                      "(4·dim = %zu) — set warmup_bond (a few hundred) so the "
                                      "warm-up "
                                      "truncates before the main sweeps grow the bond dimension",
                                      k,
                                      gb,
                                      dd);
                        throw std::runtime_error(msg);
                    }
                }
                // Multi-rank: the H fold above is partial (off-owner contributions are
                // zero-weighted), so complete it — every rank must derive the same basis.
                DenseMatrix Hd = materialize_env(Hs.H);
                compop_allreduce_sum(Hd.data().data(), Hd.data().size());
                const DenseMatrix Cd = lowest_h_eigvecs(Hd, warmup_cap, Hs.qn, n_target);
                CenvBc[k] = blockc_from_dense(Cd, Hs.qn, Xr.dim(), /*sysSide=*/false);
                if (dbg_warm) {
                    rawqn = Hs.qn;
                    rawdim = static_cast<int>(Hs.qn.size());
                }
            }
            if (prof) {
                tim.decimate += now() - tp;
                tp = now();
            }
            if (use_gpu && trial_start) {
                // A trial start takes its isometries from the chain, so no step needs the grown
                // block's full operators (a cold start builds the next step's block Hamiltonian
                // from them). It grows as the backward sweep does: this rank keeps its own A/B
                // only (spilled to the pager, stubs in the block) and the P/Q are left to the
                // consuming bond, so the warm-up blocks take the scratch the sweep's blocks take.
                RenormBlock &X = ensureR(k + 1);
                if (ab_off && X.ab_stub)
                    hydrate_ab(X, 'R', k + 1, false);
                cd_grow_window_open(X, /*sysSide=*/false, k);
                compop_purge_block_keys(Rblk[k]);
                std::vector<std::pair<std::array<int, 5>, BlockSparseOp>> spill;
                Rblk[k] = grow_renorm_left_bs_gpu(X,
                                                  k,
                                                  ints,
                                                  complement(k, K - 1),
                                                  CenvBc[k],
                                                  nullptr,
                                                  nullptr,
                                                  {},
                                                  /*form_pq=*/false,
                                                  ab_off ? &spill : nullptr);
                compop_localize_stores(X);
                compop_cd_stream_end();
                compop_cd_region_release();
                if (ab_off && !spill.empty())
                    abw->submit('R', k, std::move(spill));
            }
            else {
                // A cold warm-up grows on the host on both paths. The blocks carry no P/Q: the
                // consuming bond forms them from A/B (ensure_block_pq), on the device on the GPU path.
                Rblk[k] = grow_renorm_left_bs(Xr, k, ints, complement(k, K - 1), CenvBc[k], /*form_pq=*/false);
            }
            if (prof)
                tim.grow += now() - tp;
            if (dbg_warm && !rawqn.empty()) { // warm-up sector-coverage diagnostic
                                              // (derived sites only)
                auto nrange = [](const std::vector<SZ> &qn) {
                    int lo = 1 << 30, hi = -(1 << 30);
                    for (const SZ &q : qn) {
                        lo = std::min(lo, q.n);
                        hi = std::max(hi, q.n);
                    }
                    return std::pair<int, int>{lo, hi};
                };
                const auto [rlo, rhi] = nrange(rawqn);
                const auto [klo, khi] = nrange(Rblk[k].qn);
                std::fprintf(stderr,
                             "[DBG] Rblk[%2d]={%2d..%d} raw dim=%5d N[%d,%d] -> kept "
                             "dim=%4d N[%d,%d]\n",
                             k,
                             k,
                             K - 1,
                             rawdim,
                             rlo,
                             rhi,
                             Rblk[k].dim(),
                             klo,
                             khi);
            }
            saveR(k);
            freeR(k + 1);  // predecessor done (on disk); keep only the freshly grown
                           // Rblk[k] resident
            saveFreeCe(k); // OOC: persist the warm-up truncation matrix; forward
                           // predict reloads it
        }
        Lblk[0] = init_renorm_block(0, ints, complement(0, 0));
        saveL(0);
        freeL(0);   // loaded on demand at forward bond 1
        freeR(1);   // last warm-up block, on disk; the sweep loads R blocks on demand
        if (prof) { // ALL ranks (emit_summary runs collectives; only rank 0 prints)
            // The warm-up is the phase that OOMs / stalls at large M, so its summary
            // doubles as the "not stuck" progress marker (mem/VRAM is the key info
            // here — the limiter at high bond dimension).
            ProfSnap snap_w;
            take_snap(snap_w);
            emit_summary("Warmup", std::nan(""), snap_run0, snap_w);
        }
    } // if (!resume)
    // Return the warm-up's freed-but-retained heap to the OS before the sweep:
    // the warm-up is a clean phase boundary (its grow transients are freed,
    // little is live), so malloc_trim reclaims them and the sweep starts at its
    // true floor instead of inheriting the warm-up high-water.
    malloc_trim_if_supported();
    set_blas_threads(1); // sweep: our OpenMP parallelizes grow/Krylov; keep BLAS
                         // single-threaded

    // Two centre sites at (b, b+1): system {0..b-1}, env {b+2..K-1}; superblocks
    // sysSuper={0..b}, envSuper={b+1..K-1}. SVD of Ψ splits the b|b+1 bond.
    // Vacuum boundary block: the "L block" of bond 0 and the "R block" of bond
    // K-2, so the edge bonds run through the same dot-block path as the interior
    // (no separate edge kernel). Complementary ops for every orbital (a superset
    // of what any edge bond requests).
    const RenormBlock vac = init_vacuum_block(complement(-1, -1));

    // Cross-bond resident A,B reuse: a 2-slot device-resident ping-pong. Each GPU
    // grow KEEPS its output block's A,B resident in one slot; the NEXT grow
    // REFERENCES it as the projection source instead of re-staging + re-uploading
    // (renormalized operators stay on the GPU across bonds). g1prev = the slot
    // holding the last-grown block; g1prevBond = its block index (a valid source
    // only for the immediately-adjacent grow in the chain — reset at each
    // sweep-half boundary where the chain breaks, and whenever a stash did not
    // fit the VRAM budget). Buffers persist across sweeps. The idle stash sits
    // resident through the intervening Davidson (the adaptive U/V budget sees the
    // reduced free VRAM and sizes down automatically).
    GpuBondCtx g1slot[2];
    for (GpuBondCtx &g : g1slot)
        g.set_mem_tag(MemTag::Stash);
    // The on-demand block-P/Q forming uploads the comp side's A/B sources and
    // forms P/Q on the device anyway — keep that upload as a PERSISTENT per-bond
    // ctx and register the freshly formed P/Q blocks in it too, so the matvec
    // ctor REFERENCES all of them instead of re-uploading ~GBs into d_op.
    // Released right after each solve.
    GpuBondCtx formpq_ctx;
    // The formed block-P/Q live DEVICE-resident in their own ctxs (one each —
    // alloc_resident would clobber a shared buffer); the host store holds diag
    // shells only. Chain at solve: qout → pout → formpq_ctx(A/B) → the A,B stash.
    // Released after each solve; the stale shells are CLEARED then (device data
    // gone — a later consumer must re-form).
    GpuBondCtx formpq_pout, formpq_qout;
    formpq_ctx.set_mem_tag(MemTag::BondCtx); // the forming's sources; the outputs are FormedPQ
    formpq_pout.set_mem_tag(MemTag::FormedPQ);
    formpq_qout.set_mem_tag(MemTag::FormedPQ);
    RenormBlock *formpq_blk = nullptr;
    GpuBondCtx *g1prev = nullptr;
    int g1prevBond = -100, g1fill = 0;
    // Chain break: ALSO release both slots' device buffers + registries. Under
    // the A/B offload the registries key STUB host pointers — the blocks they
    // belong to are freed at the same boundary (freeL/freeR at the half end), so
    // a surviving registry could false-hit a malloc-recycled address on the next
    // half's first lookups.
    auto g1_reset = [&] {
        g1prev = nullptr;
        g1prevBond = -100;
        g1slot[0].release_buffer();
        g1slot[1].release_buffer();
    };
    // Per-bond release of the forming ctxs: the resident comp A/B+P/Q die with
    // the solve; shells whose device data is gone are CLEARED so a later consumer
    // re-forms (the stale-shell trap).
    auto formpq_release = [&] {
        if (formpq_blk) {
            // Clear BOTH stores when EITHER went device-resident: the release kills
            // the device data, and ensure_block_pq's reuse check treats P/Q as a unit
            // — a mixed release (e.g. P host-formed/kept, Q resident/cleared) would
            // leave a HALF store that the reuse check mistakes for complete
            // (missing-key crash at the next build).
            // The allocation, not the registry: a rank owning no output registers nothing.
            if (formpq_pout.resident_base() || formpq_qout.resident_base()) {
                formpq_blk->P.m.clear();
                formpq_blk->Q.m.clear();
            }
            formpq_blk = nullptr;
        }
        formpq_ctx.release_buffer();
        formpq_pout.release_buffer();
        formpq_qout.release_buffer();
    };
    // Advance the A,B ping-pong after a GPU grow: keep the fresh stash for the
    // next grow and free the consumed predecessor slot, or reset the chain when
    // the stash did not fit the VRAM budget.
    auto stash_advance = [&](GpuBondCtx *out, int bond) {
        if (!out->empty()) {
            g1prev = out;
            g1prevBond = bond;
            g1fill ^= 1;
            g1slot[g1fill].release_buffer(); // only the new stash stays resident
                                             // through the next Davidson
        }
        else {
            g1_reset(); // next grow uploads its sources
        }
    };
    // The explicit bond-solve context: everything solve_bond reads/mutates (including the A,B
    // stash, whose borrow-facs the matvec references via set_op_ctx). The two sweep loops below
    // call solve_bond(sctx, b, ...) — the free-function seam an MPI rank will execute on its
    // term subset.
    SweepCtx sctx{K,           n_elec,     two_sz,   ints,   vac,    opts,       use_gpu,    comp_shell,
                  use_ooc,     prof,       per_bond, Lblk,   Rblk,   ooc.get(),  formpq_ctx, formpq_pout,
                  formpq_qout, formpq_blk, g1prev,   cd_ctx, ab_ctx, g1prevBond, tim};

    double best = 1e18;
    // Energy-convergence criterion (opts.e_conv > 0 = active): the run stops
    // early once the per-sweep energy (min over the sweep's bonds) moves less than
    // e_conv between two sweeps of the SAME DIRECTION; if it never does within
    // n_sweeps, a warning is printed after the loop.
    //
    // Same direction, not consecutive: a sweep energy is a minimum over that half's
    // bond solves, and the bond-energy profile along the chain is U-shaped — a bond
    // at either chain end carries the truncation error of one side only (the other
    // block is short enough to be exact), a bond in the middle carries both. The two
    // ends are not equally deep, so a forward half (ending at one end) and a backward
    // half (ending at the other) minimize over different floors. Once a half's gain
    // drops below that end-to-end difference, the half ending at the shallower end
    // can never better the other's minimum and reports its inherited hand-off value
    // — dE reads exactly 0 on a state that is still improving. Comparing halves that
    // end at the SAME chain end cancels the difference exactly.
    //
    // A noisy sweep can never satisfy the criterion: both endpoints must be clean,
    // since a perturbed sweep's energy is not a converged variational number.
    // Stopping there would retain a perturbed state and silently truncate the noise
    // schedule. A resumed run's first sweep is excluded for the same reason — it
    // solves in mixed bases and its energies are not variational.
    const double e_conv = opts.e_conv;
    const int e_conv_min_sweeps = opts.e_conv_min_sweeps;
    std::vector<double> sweep_e_hist;                          // per-sweep minima, indexed by sweep
    std::vector<double> noise_lam_hist;                        // and the amplitude each ran at
    double last_de = std::numeric_limits<double>::quiet_NaN(); // last sweep's dE (for the
                                                               // warning)
    bool converged = false;
    int last_sweep = -1; // index of the last EXECUTED sweep (early stop ends
                         // before n_sweeps-1)
    // Warm-start storage: the converged two-site wavefunction at each bond, kept
    // per sweep DIRECTION (forward and backward visit a bond in different L/R
    // bases) and reused as the Davidson initial guess on the next sweep
    // (block-sparse DotBlockVec).
    std::vector<DotBlockVec> guessFbv(K), guessBbv(K);
    // A trial start drops the cross-sweep warm starts: they were converged against
    // the previous Hamiltonian at bonds whose L-side basis no longer exists.
    // solve_bond would dim-check and discard most of them anyway.
    if (resume && !trial_start && !use_ooc && static_cast<int>(keep->guessF.size()) == K) {
        // In-RAM warm starts of the retained run (with OOC they come from the pager
        // instead).
        guessFbv = std::move(keep->guessF);
        guessBbv = std::move(keep->guessB);
    }
    // Sweep-direction offset: a fresh run starts forward; a resumed run starts
    // opposite to the half its retained state ended on, continuing the alternation.
    // A trial start begins forward from bond 0 — its warm-up rebuilt the env chain
    // right-to-left and left the sys chain empty, a fresh run's configuration — or,
    // from a system chain, backward from bond K-2 after rebuilding the left blocks.
    const int dir0 = ((resume && !trial_start && keep->psi_fwd) || trial_sys) ? 1 : 0;
    // Measurement-sweep contract (MeasureHook): the hook fires on the run's LAST
    // sweep, which must be a forward half, and the run must not stop early — the
    // caller (the session's measurement sweep) sizes n_sweeps accordingly and
    // keeps e_conv off.
    if (measure && ((n_sweeps - 1 + dir0) % 2 != 0))
        throw std::runtime_error("run_dmrg: the measurement hook requires the "
                                 "last sweep to be forward");
    if (measure && opts.e_conv > 0)
        throw std::runtime_error("run_dmrg: the measurement hook requires e_conv off");
    // Seed the resumed run's first bond with the retained converged Ψ — exact in the
    // current bases, since it was saved at that bond. Later bonds are seeded by the
    // White prediction chain; a stale cross-sweep guess is dim-checked and dropped
    // in solve_bond. A trial start restarts forward from bond 0, so it can only use
    // a Ψ already sitting there; that one is structurally valid because bond 0's L
    // side is the Hamiltonian-independent init block and its R side was rebuilt from
    // the same isometries. Its values are the previous Hamiltonian's, which is fine
    // for a guess.
    if (resume && (!trial_start || keep->psi_bond == 0)) {
        const bool start_fwd = dir0 == 0;
        const char *gtag = start_fwd ? "Gf" : "Gb";
        const int gb = start_fwd ? 0 : K - 2;
        if (use_ooc)
            saveGuess(gtag, gb, keep->psi0); // loadG picks it up at the first bond
        else
            (start_fwd ? guessFbv : guessBbv)[static_cast<std::size_t>(gb)] = std::move(keep->psi0);
    }
    if (resume)
        keep->psi0 = DotBlockVec(); // consumed above, or unusable at this end — drop it
    // Warm-start streaming: load a bond's cross-sweep guess at the top of its
    // iteration, save+free it at the bottom (it is only reused by the same
    // bond/direction one sweep later). tag Gf/Gb.
    auto loadG = [&](const char *tag, std::vector<DotBlockVec> &g, int b) {
        if (!use_ooc)
            return;
        const double t = prof ? now() : 0;
        loadGuess(tag, b, g[b]);
        if (prof)
            tim.ooc_load += now() - t;
    };
    auto saveFreeG = [&](const char *tag, std::vector<DotBlockVec> &g, int b) {
        if (!use_ooc)
            return;
        const double t = prof ? now() : 0;
        saveGuess(tag, b, g[b]);
        if (prof)
            tim.ooc_save += now() - t;
        g[b] = DotBlockVec();
    };
    // Per-bond timing line (profiling>=2): deltas of the cumulative phase timers
    // around one bond iteration, printed as one [bondT] row — so a
    // walltime-killed run's partial log still shows exactly WHERE the time went,
    // bond by bond (the per-sweep summary never prints then).
    double bond_dw = std::numeric_limits<double>::quiet_NaN(); // this bond's decimation DW
    double bond_e = std::numeric_limits<double>::quiet_NaN();  // this bond's solve energy
    double sweep_dw = 0.0;                                     // max discarded weight over this sweep's decimations
    struct BondSnap {
        double w, b, m, d, g, p, os, ol, ms;
    };
    auto bond_snap = [&]() -> BondSnap {
        return {now(),
                tim.build,
                tim.mv,
                tim.decimate,
                tim.grow,
                tim.predict,
                use_ooc ? ooc->save_wait_s() : tim.ooc_save,
                use_ooc ? ooc->load_wait_s() : tim.ooc_load,
                tim.measure};
    };
    auto bond_line = [&](char dir, int b, const BondSnap &a) {
        if (!per_bond)
            return;
        const BondSnap z = bond_snap();
        char dwbuf[24] = "";
        if (!std::isnan(bond_dw))
            std::snprintf(dwbuf, sizeof(dwbuf), " · dw %.2e", bond_dw);
        char ebuf[32] = ""; // solve energy (incl. ecore); a state JUMP between bonds is the
                            // wrong-root signature (frozen halves solve nothing → omitted)
        if (!std::isnan(bond_e))
            std::snprintf(ebuf, sizeof(ebuf), " · E %.10f", bond_e);
        char mbuf[32] = ""; // the measurement hook, when one is attached to this bond
        if (z.ms - a.ms > 0.0)
            std::snprintf(mbuf, sizeof(mbuf), " · measure %.1f", z.ms - a.ms);
        std::fprintf(stderr,
                     "  [bondT] %c b=%d  wall %.1f s · build %.1f · matvec %.1f (%d its) · "
                     "decimate %.1f · grow %.1f · predict %.1f · ooc-wait %.1f%s%s%s\n",
                     dir,
                     b,
                     z.w - a.w,
                     z.b - a.b,
                     z.m - a.m,
                     g_bond_dav_iters,
                     z.d - a.d,
                     z.g - a.g,
                     z.p - a.p,
                     (z.os - a.os) + (z.ol - a.ol),
                     mbuf,
                     dwbuf,
                     ebuf);
    };
    // Measurement-sweep hook dispatch (see MeasureHook in driver.hpp): measure this bond's
    // freshly converged Ψ against the live blocks, basis-consistent by construction. Under the
    // A/B offload a stubbed block is read where the solve sweep reads it (meas_ab_device): L's
    // B_ii off the grow stash, R's pairs in the A/B window. Otherwise it is hydrated on the host.
    // Hydrating L replaces the stub allocations, so the stash chain is reset first and the next
    // grow uploads from the host values. R is a transient (freed after the hook), hydrated only
    // for a hook that reads it (needs_env_ab); load_ab purges its replaced stub pointers from the
    // device table.
    int cd_window_bond = -100; // bond whose measurement hook opened the window (its grow reuses it)
    auto measure_bond = [&](int b, const DotBlockVec &psiBv, const BlockC *cs) {
        const double m0 = prof ? now() : 0;
        const bool on_dev = ab_off && use_gpu && compop_meas_ab_device_mode();
        const bool l_dev = on_dev && b >= 1 && g1prev && !g1prev->empty() && g1prevBond == b - 1;
        if (ab_off && b >= 1 && Lblk[b - 1].ab_stub && !l_dev) {
            g1_reset();
            hydrate_ab(ensureL(b - 1), 'L', b - 1, false);
        }
        if (ab_off && b <= K - 3 && measure->needs_env_ab()) {
            RenormBlock &R = ensureR(b + 2);
            if (R.ab_stub && !(on_dev && ab_win_r == b + 2))
                hydrate_ab(R, 'R', b + 2, false);
        }
        measure->sys_stash = l_dev ? g1prev : nullptr;
        // Distributed cre/des: the frozen sweep never runs solve_bond, so no window is open —
        // open it for both blocks (the 2-RDM's single elementary ops sit on either side); the
        // re-grow behind the hook reuses it.
        cd_window_open(b != 0 ? &ensureL(b - 1) : nullptr, b != K - 2 ? &ensureR(b + 2) : nullptr);
        cd_window_bond = b;
        const RenormBlock &Lb = (b == 0) ? vac : ensureL(b - 1);
        const RenormBlock &Rb = (b == K - 2) ? vac : ensureR(b + 2);
        if (prof)
            tim.meas_hyd += now() - m0;
        {
            RssPhase _mb("measure/bond");
            mem_ledger_phase(MemPhase::Measure);
            measure->bond(psiBv, Lb, Rb, b, cs);
        } // named for the crash report
        if (b <= K - 3)
            freeR(b + 2); // deferred from the post-solve point (see the loop)
        if (prof)
            tim.measure += now() - m0;
    };
    // Perturbative-noise channel collection (see NoiseSource in
    // renorm_bs.hpp): this rank's OWNED operators of the block being decimated —
    // the integral-weighted S and pair A/B carry H's structure; cre/des open the
    // ±1-particle sectors; H the within-sector rotations. Owner keys match the
    // stores' distribution, so under distribution exactly the entries with
    // complete local values are picked (stubs are additionally skipped in the
    // mix).
    auto noise_ops = [&](const RenormBlock &X, NoiseSource &ns, double lam) {
        ns.secs = &X.secs;
        ns.lambda = lam;
        const int rank_ = compop_mpi().rank;
        for (std::size_t a2 = 0; a2 < X.cre.size(); ++a2)
            for (int sp = 0; sp < 2; ++sp) {
                if (compop_s_term_owner(X.e.orbs[a2], sp) != rank_)
                    continue;
                ns.ops.push_back(&X.cre[a2][sp]);
                ns.ops.push_back(&X.des[a2][sp]);
            }
        for (const auto &kv : X.S.m)
            if (compop_s_term_owner(kv.first[0], kv.first[1]) == rank_)
                ns.ops.push_back(&kv.second);
        for (const auto &kv : X.A.m)
            if (compop_pair_owner(kv.first[0] * 2 + kv.first[2], kv.first[1] * 2 + kv.first[3]) == rank_)
                ns.ops.push_back(&kv.second);
        for (const auto &kv : X.B.m)
            if (compop_pair_owner(kv.first[0] * 2 + kv.first[2], kv.first[1] * 2 + kv.first[3]) == rank_)
                ns.ops.push_back(&kv.second);
        if (rank_ == 0)
            ns.ops.push_back(&X.H);
    };
    // A hooked run is a FROZEN canonicalization sweep: the Davidson solve is
    // skipped entirely and Ψ is only TRANSPORTED, bond by bond, through its own
    // freshly decimated isometries. The decimation of the transported two-site
    // state is exact (the retained MPS already has rank ≤ max_bond across every
    // cut, so the discarded weight is roundoff) and yields the state's own
    // Schmidt basis — the blocks re-grown through it are basis-consistent with Ψ
    // at every bond. The hook therefore measures the retained MPS itself, with no
    // re-optimization and no additional truncation (and no matvec cost). Both
    // halves of a two-half measurement run (forward-retained states transport
    // back first) are frozen.
    const bool frozen = measure != nullptr;
    // Frozen-mode replacement for solve_bond's outputs: the dot-extended
    // superblock QN lists (the same conventions the block builders use: sys =
    // X⊗dot, env = dot⊗X).
    auto frozen_qn = [&](int b, const DotBlockVec &psiBv, std::vector<SZ> &qL, std::vector<SZ> &qR) {
        if (psiBv.empty())
            throw std::runtime_error("run_dmrg: frozen measurement transport lost the state");
        const RenormBlock &Lb = (b == 0) ? vac : ensureL(b - 1);
        const RenormBlock &Rb = (b == K - 2) ? vac : ensureR(b + 2);
        qL = coupled_labels(couple(Lb.qn, /*sysSide=*/true));
        qR = coupled_labels(couple(Rb.qn, /*sysSide=*/false));
    };
    // The trivial edge isometry (the single-site init blocks were never
    // truncated): the frozen transport crosses the chain ends exactly with it
    // (the optimizer never predicts there — it re-solves instead).
    auto edge_bc = [&](bool sysSide) {
        const int nd = n_dot_states();
        DenseMatrix I(nd, nd, 0.0);
        std::vector<SZ> qn;
        for (int a = 0; a < nd; ++a) {
            I(a, a) = 1.0;
            qn.push_back(dot_qn(a));
        }
        return blockc_from_dense(I, qn, /*blockDim=*/1, sysSide);
    };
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
    sweep_phase = true; // from here, OOC disk I/O is the recurring
                        // (async-hidable) sweep traffic
    for (int sweep = 0; sweep < n_sweeps; ++sweep) {
        // Per-sweep Davidson threshold: the leading dav_warm_sweeps sweeps run at
        // the looser dav_rtol_warm (opt-in; 0 = off), the rest at dav_rtol (default
        // 1e-7).
        sctx.dav_rtol = (compop_cfg().dav_rtol_warm > 0 && sweep < compop_cfg().dav_warm_sweeps)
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
                         ab_ctx.resident_bytes() / 1048576.0,
                         g1prev ? g1prev->resident_bytes() / 1048576.0 : 0.0);
        }
        // Per-sweep summary: snapshot every accumulator at the sweep top; the delta at the bottom
        // (emit_summary) is THIS sweep's cost. Reads are cheap (once/sweep) — no perf impact.
        ProfSnap sw_a;
        if (prof)
            take_snap(sw_a);
        sweep_dw = 0.0; // per-sweep max discarded weight (reported next to the energy)
        // Frozen (measurement) halves solve nothing — carry the retained energy for
        // the logs.
        double sweep_e = frozen ? best : std::numeric_limits<double>::infinity();
        g_dav_peak_doubles = 0.0; // reset the per-sweep Davidson-subspace + fh peaks
        g_fh_peak_doubles = 0.0;
        g_store_dist_peak = g_store_repl_peak = 0.0; // + the block-store capacity figures
        g_store_repl_cd = g_store_repl_s = 0.0;
        g_store_stub_cd = g_store_stub_s = 0.0;
        rss_reset(); // peak-RSS-phase tracker (shared, common/rssmark)
        // ONE HALF-SWEEP per iteration, alternating direction (even = forward for a
        // fresh run; dir0 flips a resumed run) — the Block2/Focus sweep-counting
        // convention. Each half visits every bond once; energy, discarded weight
        // and timings are reported per half, labelled with its direction. A run may
        // end on EITHER chain end.
        const bool fwd_half = ((sweep + dir0) % 2 == 0);
        // The measurement hook fires only on the run's last sweep (a forward half,
        // see the guard).
        const bool measuring = measure && fwd_half && sweep == n_sweeps - 1;
        // Perturbative-noise amplitude of THIS sweep (opts.noise, broadcast →
        // rank-uniform, so the noise mix in the decimation stays collective).
        // Frozen sweeps transport a finished state — never perturbed. Zero (or
        // schedule exhausted) leaves every path byte-identical.
        const double noise_lam = (!frozen && sweep < static_cast<int>(opts.noise.size())) ? opts.noise[sweep] : 0.0;
        sctx.noise_lam = noise_lam; // the guess jitter in solve_bond uses the same amplitude
        sctx.noise_seed = sweep;
        DotBlockVec predBv; // White prediction for the current bond (from the previous one)
        g1_reset();         // the block chain starts fresh each half (the seed block is not
                            // GPU-grown)
        if (fwd_half) {
            // forward (b = 0 .. K-2): solve each bond, grow the left block L[b]
            // (b≥1).
            for (int b = 0; b <= K - 2; ++b) {
                bond_dw = std::numeric_limits<double>::quiet_NaN(); // set by this
                                                                    // bond's decimation
                rss_set_bond(b);
                mem_ledger_end_bond();
                sctx.forecast.clear();
                mem_ledger_phase(MemPhase::Hydrate);
                bond_e = std::numeric_limits<double>::quiet_NaN(); // set by this bond's
                                                                   // solve
                const BondSnap bsnap = bond_snap();
                // OOC: reload this bond's cross-sweep warm-start from disk — skipped
                // when the White prediction overwrites it below anyway (one disk load
                // saved per interior bond). Frozen mode: only the half's FIRST bond may
                // seed from the store (the retained Ψ); every later bond must receive
                // the transported state (guarded in frozen_qn).
                if (predBv.empty() && (!frozen || b == 0))
                    loadG("Gf", guessFbv, b);
                // Prefetch the NEXT bond's env block BEFORE this bond's solve — the
                // load overlaps the FULL bond (build + Davidson + decimate + grow), not
                // just decimate/grow/predict. This bond's own ensureR(b+2) was queued
                // at bond b-1, so FIFO keeps it first.
                if (use_ooc && b <= K - 4)
                    ooc->prefetch('R', b + 3);
                DotBlockVec &psiBv = guessFbv[b];
                if (!predBv.empty())
                    psiBv = predBv; // prediction beats stale guess
                if (ab_off) {
                    // Hydrate the bond's A/B unless the device stash covers them: the
                    // just-grown side (L(b-1), stashed by grow(b-1)) keeps its stubs —
                    // every consumer (the matvec plan, the P/Q forming, the next grow's
                    // projection) reads the resident device copies. THIS is the offload's
                    // RAM saving: the grown side's A/B never re-enter host memory. The
                    // other side (R, grown in the previous backward half) has no live
                    // stash → hydrated per bond (a bounded transient, freed at freeR).
                    RssPhase _h("hydrate");
                    const bool covL = g1prev && !g1prev->empty() && g1prevBond == b - 1;
                    hydrate_ab_bond(b >= 1 ? &ensureL(b - 1) : nullptr,
                                    b - 1,
                                    covL,
                                    b <= K - 3 ? &ensureR(b + 2) : nullptr,
                                    b + 2,
                                    false);
                }
                std::vector<SZ> qL, qR;
                if (frozen) {
                    frozen_qn(b, psiBv, qL,
                              qR); // no solve — Ψ is the transported retained state
                }
                else {
                    arrival_mark(kArrPre);
                    sctx.grow_dir = b >= 1 ? 1 : 0;
                    const double eb = solve_bond(sctx, b, psiBv, qL, qR) + fd.ecore;
                    bond_e = eb;
                    if (opts.cfg.debug && root)
                        std::fprintf(stderr, "  [E] F s=%d b=%d eb=%.10f\n", sweep, b, eb);
                    // The first resumed sweep solves in mixed bases, so its energies are not
                    // valid for the new bond dimension and are excluded from the returned
                    // minimum (unless it is the only sweep). See `mixed_first` above.
                    if (!(mixed_first && sweep == 0 && n_sweeps > 1))
                        best = std::min(best, eb);
                    sweep_e = std::min(sweep_e, eb);
                }
                formpq_release();
                // Measuring: the R block must stay live for the hook — freeR moves into
                // measure_bond.
                if (!measuring && b <= K - 3)
                    freeR(b + 2); // OOC: env block only needed by solve()
                if (b >= 1) {
                    double t0 = prof ? now() : 0;
                    // Decimation: per-sector ρ_sys = Ψ Ψᵀ → BlockC (no dense ρ, no dense
                    // C). On CPU, as in the paper (§3, "the decimation step is simply
                    // done on CPU").
                    const int ML = (int)qL.size() / n_dot_states(), MR = (int)qR.size() / n_dot_states();
                    // Perturbative noise: mix the per-channel densities of the
                    // CONSUMED left block's owned operators into ρ_sys — the
                    // integral-weighted S and pair A/B are what point the injected
                    // directions along H (see NoiseSource). Owner-partitioned like every
                    // store consumer: under distribution exactly the owned entries hold
                    // complete values (foreign stubs are skipped defensively); the mix
                    // allreduces across ranks.
                    rss_phase_push("decimate");
                    mem_ledger_phase(MemPhase::Decimate);
                    NoiseSource ns;
                    if (noise_lam > 0.0)
                        noise_ops(ensureL(b - 1), ns, noise_lam);
                    CsysBc[b] = decimate_sys_bs(psiBv, ML, MR, qL, max_bond, &bond_dw, ns.lambda > 0.0 ? &ns : nullptr);
                    sweep_dw = std::max(sweep_dw, bond_dw);
                    rss_phase_pop();
                    if (prof) {
                        tim.decimate += now() - t0;
                        t0 = now();
                    }
                    if (measuring)
                        measure_bond(b, psiBv, &CsysBc[b]);
                    if (prof && measuring)
                        t0 = now(); // keep the grow timer clean of the hook
                    // Renormalization (Eqs. 15-18): grow the system block by site b and
                    // project Cᵀ·O·C per operator (no dense 4M materialization). On the
                    // GPU when use_gpu, else CPU — bit-faithful.
                    rss_phase_push("grow");
                    mem_ledger_phase(MemPhase::Grow);
                    compop_purge_block_keys(Lblk[b]); // the prior sweep's block dies on assignment below
                    if (use_gpu) {
                        // Reference Lblk[b-1]'s resident A,B (if the previous grow stashed
                        // them) as the projection source; KEEP Lblk[b]'s A,B resident in
                        // the other ping-pong slot.
                        const GpuBondCtx *in = (g1prevBond == b - 1) ? g1prev : nullptr;
                        // Offload safety net: a stubbed X without a live stash cannot feed
                        // the projection (host bytes are diag-only) — hydrate first.
                        // Unreachable in the steady sweep (stub ⇔ the stash that produced
                        // it is still g1prev).
                        if (ab_off && Lblk[b - 1].ab_stub && !in)
                            hydrate_ab(ensureL(b - 1), 'L', b - 1, false);
                        if (in && g1prev->parked()) {        // parked for the solve: back for the projection
                            gpu_bs_release_matvec_buffers(); // the matvec is done — its pool goes first
                            g1prev->unpark();
                        }
                        GpuBondCtx *out = &g1slot[g1fill];
                        // The projection pass is X=Lblk[b-1]'s LAST host reader (it is on
                        // disk since its own saveL and its sources are on the device) —
                        // free the ~O(K²M²) host copy mid-grow instead of holding old X
                        // next to the fully-built Y (the X+Y coexistence dominates the host
                        // peak otherwise). Release the consumed in-slot at the same point
                        // so no stale host-ptr keys can false-hit blocks Y allocates at
                        // reused addresses.
                        std::vector<std::pair<std::array<int, 5>, BlockSparseOp>> spill;
                        // Distributed cre/des: the grow's new-site cross terms read foreign values —
                        // open the hydration window on the consumed block (freed right after). In
                        // device mode this is a no-op because the SOLVE's device region covers the
                        // grow — but a frozen (measurement) sweep never solves, so the window is
                        // opened here (or was, by this bond's measurement hook): without it the
                        // re-grown blocks' cross terms (A_kp ← cre_k) form from stub bytes, which the
                        // energy never sees but every R-side pair element of the 2-RDM reads.
                        if (!frozen)
                            compop_hydrate_cd(ensureL(b - 1));
                        else if (cd_window_bond != b)
                            cd_window_open(&ensureL(b - 1), nullptr);
                        Lblk[b] = grow_renorm_bs_gpu(
                            ensureL(b - 1),
                            b,
                            ints,
                            complement(0, b),
                            CsysBc[b],
                            in,
                            out,
                            [&] {
                                if (in)
                                    g1prev->release_buffer();
                                freeL(b - 1);
                            },
                            /*form_pq=*/false, // P,Q formed on demand at the consumer
                            ab_off ? &spill : nullptr);
                        compop_localize_stores(Lblk[b - 1]); // close the windows (no-op if freed)
                        if (b != K - 2)
                            compop_localize_stores(Rblk[b + 2]);
                        stash_advance(out, b);
                        // Stream the spilled A/B to the pager in the background (the block
                        // keeps stubs; one job in flight — the transient never stacks
                        // across bonds).
                        if (ab_off && !spill.empty())
                            abw->submit('L', b, std::move(spill));
                    }
                    else {
                        Lblk[b] = grow_renorm_bs(ensureL(b - 1),
                                                 b,
                                                 ints,
                                                 complement(0, b),
                                                 CsysBc[b],
                                                 /*form_pq=*/false); // P,Q formed on demand
                    }
                    if (prof) {
                        tim.grow += now() - t0;
                        rss_mark();
                    }
                    if (std::getenv("COMPOP_RSS_TRACE") && root)
                        std::fprintf(stderr,
                                     "[rss] b=%d grow  rss=%.0fMB psi=%.0fMB pred=%.0fMB\n",
                                     b,
                                     rss_vmrss_mb(),
                                     dbv_doubles(psiBv) * 8.0 / 1048576.0,
                                     dbv_doubles(predBv) * 8.0 / 1048576.0);
                    if (deep && use_ooc) // leak probe (profiling=3): growing counts over bonds =
                                         // a prefetch not ensure'd / save not freed
                        std::fprintf(stderr,
                                     "    [debug] ooc b=%d ready=%zu pending-saves=%zu\n",
                                     b,
                                     ooc->ready_count(),
                                     ooc->pending_saves());
                    saveL(b);     // OOC: persist the freshly grown system block (carried into
                                  // bond b+1)
                    freeL(b - 1); // predecessor done this sweep (on disk)
                    rss_phase_pop();
                }
                else if (measuring) {
                    measure_bond(0, psiBv,
                                 nullptr); // bond 0: no decimation — edge isometry
                }
                const double tp0 = prof ? now() : 0;
                rss_phase_push("predict");
                mem_ledger_phase(MemPhase::Predict);
                // White wavefunction transformation: project the converged Ψ into the
                // next bond's basis as a near-exact Davidson guess (block-sparse;
                // harmless if wrong — Davidson reconverges). The untruncated chain
                // edges use the identity isometry, for the OPTIMIZER too: skipping the
                // edge bonds would leave their next solve to a STALE cross-sweep guess
                // whose sector layout the re-grown opposite side no longer matches —
                // match_structure then zeroes it and the edge Davidson starts from
                // noise, converging to a stable wrong fixed point that poisons the edge
                // decimation — invisible in the reported energy, because a too-HIGH
                // bond energy never sets the sweep minimum, but fatal for a low-M
                // resume (the down-projection re-optimization gets trapped in the
                // poisoned basis).
                if (b == K - 2)
                    predBv = DotBlockVec(); // the half ends here
                else {
                    const BlockC cs = (b == 0) ? edge_bc(/*sysSide=*/true) : CsysBc[b];
                    const BlockC ce =
                        (b + 2 >= K - 1) ? edge_bc(/*sysSide=*/false) : (use_ooc ? loadCe(b + 2) : CenvBc[b + 2]);
                    predBv = predict_forward_bs(psiBv, cs, ce);
                    if (opts.cfg.debug && root && !psiBv.empty() && (predBv.empty() || norm(predBv) < 1e-12))
                        std::fprintf(stderr,
                                     "  [PRED-EMPTY] F s=%d b=%d->%d  structural=%d cs.empty=%d "
                                     "ce.empty=%d in-norm=%.3e\n",
                                     sweep,
                                     b,
                                     b + 1,
                                     predBv.empty() ? 1 : 0,
                                     cs.empty() ? 1 : 0,
                                     ce.empty() ? 1 : 0,
                                     norm(psiBv));
                }
                if (prof)
                    tim.predict += now() - tp0;
                rss_phase_pop();
                rss_bond_peaks_line(b);
                if (b >= 1)
                    saveFreeCs(b); // OOC: persist CsysBc[b] (backward predict reloads
                                   // it), free RAM
                // Half hand-off: a following backward half STARTS at this bond with
                // unchanged bases (bond K-2's bases were last touched at bond K-3), so
                // the converged Ψ is its exact seed — the cross-sweep "Gb" entry is a
                // full sweep staler and its sys-side sector layout no longer matches
                // after this half's re-grows.
                if (b == K - 2) {
                    if (use_ooc)
                        saveGuess("Gb", K - 2, psiBv);
                    else
                        guessBbv[K - 2] = psiBv;
                }
                saveFreeG("Gf", guessFbv,
                          b); // OOC: persist this bond's converged warm-start, free RAM
                // Per-bond trim: the bond's freed transients (OOC deserialization, fap
                // downloads, plan build) would otherwise be RETAINED by the glibc arena
                // and stack into a host peak that dwarfs the tiny live set. Cheap (one
                // madvise walk per bond) and returns the churn before it accumulates.
                arrival_mark(kArrSave);
                malloc_trim_if_supported();
                arrival_mark(kArrTrim);
                cost_dump_bond(sweep, 'F', b);
                dropBlock('R', b + 2);
                if (use_gpu && sctx.per_bond)
                    std::fprintf(stderr,
                                 "  [mem-forecast] b=%d predicted/measured GiB: %s\n",
                                 b,
                                 mem_forecast_line(sctx.forecast, MemPhase::Hydrate, MemPhase::Grow).c_str());
                bond_line('F', b, bsnap);
            }
            // End of the forward half. OOC: free the last system block (Lblk[K-2], a
            // full ~M block) — a following backward half only ever loads Lblk[b-1]
            // (index ≤ K-3) via ensureL, so it would sit resident+unused otherwise
            // (and freeing avoids the turn's "two full L blocks at once" spike).
            // Prefetch the next half's first read (ensureL(K-3)) when one follows.
            freeL(K - 2);
            if (use_ooc && sweep + 1 < n_sweeps && K - 3 >= 0)
                ooc->prefetch('L', K - 3);
            // Checkpoint: after a forward half every system isometry belongs to this sweep.
            if (!opts.checkpoint_dir.empty() && !frozen && root) {
                const double t = prof ? now() : 0;
                write_isometry_dir(opts.checkpoint_dir, K, n_elec, two_sz, /*sys=*/true, opts.site_order, [&](int k) {
                    return use_ooc ? loadCs(k) : CsysBc[static_cast<std::size_t>(k)];
                });
                if (prof)
                    std::fprintf(stderr,
                                 "  [checkpoint] system isometries saved to %s (%.1f s)\n",
                                 opts.checkpoint_dir.c_str(),
                                 now() - t);
            }
        }
        else {
            // backward (b = K-2 .. 0): solve each bond, grow the right block R[b+1]
            // (b ≤ K-3).
            for (int b = K - 2; b >= 0; --b) {
                bond_dw = std::numeric_limits<double>::quiet_NaN();
                rss_set_bond(b);
                mem_ledger_end_bond();
                sctx.forecast.clear();
                mem_ledger_phase(MemPhase::Hydrate);
                bond_e = std::numeric_limits<double>::quiet_NaN();
                const BondSnap bsnap = bond_snap();
                if (predBv.empty() && (!frozen || b == K - 2))
                    loadG("Gb", guessBbv, b); // see forward
                // Prefetch the NEXT backward bond's sys block BEFORE this bond's solve
                // (see forward).
                if (use_ooc && b >= 2)
                    ooc->prefetch('L', b - 2);
                DotBlockVec &psiBv = guessBbv[b];
                if (!predBv.empty())
                    psiBv = predBv;
                if (ab_off) { // mirror of the forward hydration (see there)
                    RssPhase _h("hydrate");
                    const bool covR = g1prev && !g1prev->empty() && g1prevBond == b + 2;
                    hydrate_ab_bond(b >= 1 ? &ensureL(b - 1) : nullptr,
                                    b - 1,
                                    false,
                                    b <= K - 3 ? &ensureR(b + 2) : nullptr,
                                    b + 2,
                                    covR);
                }
                std::vector<SZ> qL, qR;
                if (frozen) {
                    frozen_qn(b, psiBv, qL,
                              qR); // no solve — frozen transport (see the forward loop)
                }
                else {
                    arrival_mark(kArrPre);
                    sctx.grow_dir = b <= K - 3 ? -1 : 0;
                    const double eb = solve_bond(sctx, b, psiBv, qL, qR) + fd.ecore;
                    bond_e = eb;
                    if (opts.cfg.debug && root)
                        std::fprintf(stderr, "  [E] B s=%d b=%d eb=%.10f\n", sweep, b, eb);
                    if (!(mixed_first && sweep == 0 && n_sweeps > 1)) // mixed-basis sweep — see forward
                        best = std::min(best, eb);
                    sweep_e = std::min(sweep_e, eb);
                }
                formpq_release();
                if (b >= 1)
                    freeL(b - 1); // OOC: sys block was only needed during solve()
                                  // (backward grow uses R)
                if (b <= K - 3) {
                    double t0 = prof ? now() : 0;
                    // Decimation: per-sector ρ_env = Ψᵀ Ψ → BlockC (no dense ρ, no dense
                    // C). On CPU (paper §3).
                    const int ML = (int)qL.size() / n_dot_states(), MR = (int)qR.size() / n_dot_states();
                    // Perturbative noise, env mirror: the CONSUMED right block's owned
                    // channels (see the forward loop).
                    rss_phase_push("decimate");
                    mem_ledger_phase(MemPhase::Decimate);
                    NoiseSource ns;
                    if (noise_lam > 0.0)
                        noise_ops(ensureR(b + 2), ns, noise_lam);
                    CenvBc[b + 1] =
                        decimate_env_bs(psiBv, ML, MR, qR, max_bond, &bond_dw, ns.lambda > 0.0 ? &ns : nullptr);
                    sweep_dw = std::max(sweep_dw, bond_dw);
                    rss_phase_pop();
                    if (prof) {
                        tim.decimate += now() - t0;
                        t0 = now();
                    }
                    // Renormalization (Eqs. 15-18): grow the env block leftward by site
                    // b+1, project Cᵀ·O·C per operator. On the GPU when use_gpu, else CPU
                    // — bit-faithful to grow_renorm_left_bs.
                    rss_phase_push("grow");
                    mem_ledger_phase(MemPhase::Grow);
                    compop_purge_block_keys(Rblk[b + 1]); // the prior sweep's block dies on assignment below
                    if (use_gpu) {
                        // X = Rblk[b+2] (the previous backward grow's output). Reference
                        // its resident A,B as the projection source; keep the just-grown
                        // Rblk[b+1]'s A,B in the other slot.
                        const GpuBondCtx *in = (g1prevBond == b + 2) ? g1prev : nullptr;
                        if (ab_off && Rblk[b + 2].ab_stub && !in) // safety net (see the forward loop)
                            hydrate_ab(ensureR(b + 2), 'R', b + 2, false);
                        if (in && g1prev->parked()) {        // parked for the solve: back for the projection
                            gpu_bs_release_matvec_buffers(); // the matvec is done — its pool goes first
                            g1prev->unpark();
                        }
                        GpuBondCtx *out = &g1slot[g1fill];
                        // Free X=Rblk[b+2]'s host copy right after the projection (see the
                        // forward loop).
                        std::vector<std::pair<std::array<int, 5>, BlockSparseOp>> spill;
                        // See the forward loop: frozen sweeps have no solve region — the backward
                        // TRANSPORT half has no measure hook either, so this is its only window.
                        if (!frozen)
                            compop_hydrate_cd(ensureR(b + 2));
                        else
                            cd_window_open(nullptr, &ensureR(b + 2)); // see the forward loop
                        Rblk[b + 1] = grow_renorm_left_bs_gpu(
                            ensureR(b + 2),
                            b + 1,
                            ints,
                            complement(b + 1, K - 1),
                            CenvBc[b + 1],
                            in,
                            out,
                            [&] {
                                if (in)
                                    g1prev->release_buffer();
                                freeR(b + 2);
                            },
                            /*form_pq=*/false, // P,Q formed on demand
                            ab_off ? &spill : nullptr);
                        compop_localize_stores(Rblk[b + 2]); // close the windows (no-op if freed)
                        if (b != 0)
                            compop_localize_stores(Lblk[b - 1]);
                        stash_advance(out, b + 1);
                        if (ab_off && !spill.empty())
                            abw->submit('R', b + 1, std::move(spill));
                    }
                    else {
                        Rblk[b + 1] = grow_renorm_left_bs(ensureR(b + 2),
                                                          b + 1,
                                                          ints,
                                                          complement(b + 1, K - 1),
                                                          CenvBc[b + 1],
                                                          /*form_pq=*/false); // P,Q formed on demand
                    }
                    if (prof) {
                        tim.grow += now() - t0;
                        rss_mark();
                    }
                    if (deep && use_ooc) // leak probe (profiling=3): growing counts over bonds =
                                         // a prefetch not ensure'd / save not freed
                        std::fprintf(stderr,
                                     "    [debug] ooc b=%d ready=%zu pending-saves=%zu\n",
                                     b,
                                     ooc->ready_count(),
                                     ooc->pending_saves());
                    saveR(b + 1); // OOC: persist the freshly grown env block (carried
                                  // into bond b-1)
                    freeR(b + 2); // predecessor done this sweep (on disk)
                    rss_phase_pop();
                }
                const double tp0 = prof ? now() : 0;
                rss_phase_push("predict");
                mem_ledger_phase(MemPhase::Predict);
                // White wavefunction transformation (backward): block-sparse near-exact
                // Davidson guess. Mirror of the forward case — identity isometries at
                // the untruncated chain edges, for the optimizer too (see the forward
                // loop: a skipped edge prediction leaves the edge solve to an
                // annihilated stale guess).
                if (b == 0)
                    predBv = DotBlockVec(); // the half ends here
                else {
                    const BlockC cs =
                        (b - 1 == 0) ? edge_bc(/*sysSide=*/true) : (use_ooc ? loadCs(b - 1) : CsysBc[b - 1]);
                    const BlockC ce = (b + 1 >= K - 1) ? edge_bc(/*sysSide=*/false) : CenvBc[b + 1];
                    predBv = predict_backward_bs(psiBv, cs, ce);
                }
                if (prof)
                    tim.predict += now() - tp0;
                rss_phase_pop();
                rss_bond_peaks_line(b);
                if (b <= K - 3)
                    saveFreeCe(b + 1); // OOC: persist CenvBc[b+1] (forward predict reloads it)
                // Half hand-off (mirror of the forward loop's, and the frozen half's Gf
                // seed): a following forward half starts at THIS bond with unchanged
                // bases — the converged (frozen: transported) Ψ is its exact seed; the
                // cross-sweep "Gf" entry is a full sweep staler.
                if (b == 0) {
                    if (use_ooc)
                        saveGuess("Gf", 0, psiBv);
                    else
                        guessFbv[0] = psiBv;
                }
                saveFreeG("Gb", guessBbv,
                          b); // OOC: persist this bond's converged warm-start, free RAM
                arrival_mark(kArrSave);
                malloc_trim_if_supported(); // per-bond trim (see the forward loop)
                arrival_mark(kArrTrim);
                cost_dump_bond(sweep, 'B', b);
                dropBlock('L', b - 1);
                if (use_gpu && sctx.per_bond)
                    std::fprintf(stderr,
                                 "  [mem-forecast] b=%d predicted/measured GiB: %s\n",
                                 b,
                                 mem_forecast_line(sctx.forecast, MemPhase::Hydrate, MemPhase::Grow).c_str());
                bond_line('B', b, bsnap);
            }
            // End of the backward half. Free Rblk[1] (a following forward half only
            // loads Rblk[b+2], index ≥ 2) and prefetch the next half's first read
            // (ensureR(2)).
            freeR(1);
            if (use_ooc && sweep + 1 < n_sweeps && K - 1 >= 2)
                ooc->prefetch('R', 2);
            // Checkpoint: after a backward half every environment isometry belongs to this sweep.
            if (!opts.checkpoint_dir.empty() && !frozen && root) {
                const double t = prof ? now() : 0;
                write_isometry_dir(opts.checkpoint_dir, K, n_elec, two_sz, /*sys=*/false, opts.site_order, [&](int k) {
                    return use_ooc ? loadCe(k) : CenvBc[static_cast<std::size_t>(k)];
                });
                if (prof)
                    std::fprintf(stderr,
                                 "  [checkpoint] environment isometries saved to %s (%.1f s)\n",
                                 opts.checkpoint_dir.c_str(),
                                 now() - t);
            }
        }
        // Energy difference vs the previous sweep (NaN on the first) and the
        // convergence decision. The bond energies are rank-synchronized (the
        // Davidson broadcast pins every rank to rank 0's vectors), but the stop
        // decision is still allreduced defensively — diverging ranks would deadlock
        // in the collectives of the next sweep.
        sweep_e_hist.push_back(sweep_e);
        noise_lam_hist.push_back(noise_lam);
        // Sweep s against its same-direction predecessor s-2 (see e_conv above), and whether
        // that pair may be believed: both endpoints noise-free, neither a resumed run's
        // mixed-basis first sweep. noise_lam is rank-uniform by construction (opts.noise is
        // broadcast), so this keeps the stop decision collective.
        auto settled = [&](int s) {
            if (s < 2)
                return false;
            const std::size_t i = static_cast<std::size_t>(s), j = i - 2;
            if (noise_lam_hist[i] != 0.0 || noise_lam_hist[j] != 0.0)
                return false;
            if (mixed_first && j == 0 && n_sweeps > 1)
                return false;
            return std::fabs(sweep_e_hist[i] - sweep_e_hist[j]) < e_conv;
        };
        const double de = sweep >= 2 ? sweep_e - sweep_e_hist[static_cast<std::size_t>(sweep) - 2]
                                     : std::numeric_limits<double>::quiet_NaN();
        last_de = de;
        last_sweep = sweep;
        // BOTH directions must have settled, not just the one this sweep happens to be. The
        // two directions are interleaved sequences over different chain ends; one can stand
        // still for a sweep while the other is still descending, and a run that stops on
        // whichever it happens to end on certifies half the state.
        int conv = (e_conv > 0 && sweep + 1 >= e_conv_min_sweeps && settled(sweep) && settled(sweep - 1)) ? 1 : 0;
        compop_allreduce_min(conv);
        converged = conv != 0;
        g_last_dw = sweep_dw; // the LAST sweep's max pairs with the returned energy
        if (prof) {           // per-half summary: ALL ranks (collectives inside); rank 0
                              // prints the tree
            char label[64];
            // The noise amplitude is part of the label: a perturbed sweep's energy
            // and dw are not final-quality figures, and that must be visible in the
            // output, so that a questionable number is flagged.
            // A jitter-gated sweep (cfg.noise_jitter = 0) perturbs only the density —
            // say so, so an A/B log states which half ran instead of relying on the
            // launcher environment.
            if (noise_lam > 0.0)
                std::snprintf(label,
                              sizeof(label),
                              "Sweep %d/%d (%s, noise %.0e%s)",
                              sweep + 1,
                              n_sweeps,
                              fwd_half ? "forward" : "backward",
                              noise_lam,
                              opts.cfg.noise_jitter == 0 ? ", rho-only" : "");
            else
                std::snprintf(label,
                              sizeof(label),
                              "Sweep %d/%d (%s)",
                              sweep + 1,
                              n_sweeps,
                              fwd_half ? "forward" : "backward");
            ProfSnap sw_b;
            take_snap(sw_b);
            // During an excluded (mixed-basis) resumed first sweep `best` is still unset — show
            // the sweep's own minimum instead, and say so next to it: the two sides sit at
            // different bond dimensions there, so the effective Hamiltonian is not a projection of
            // H and its lowest eigenvalue is no upper bound. Such a sweep can print BELOW the
            // variational energy, and nothing else in the log would explain it.
            const bool mixed_sweep = mixed_first && sweep == 0 && n_sweeps > 1;
            emit_summary(label,
                         std::min(best, sweep_e),
                         sw_a,
                         sw_b,
                         sweep_dw,
                         de,
                         mixed_sweep ? "not variational: left and right bases sit at different bond "
                                       "dimensions until the resume completes"
                                     : nullptr);
        }
        if (converged) {
            if (root)
                std::fprintf(stderr,
                             "[compop] converged after sweep %d/%d: |dE| = %.3e < e_conv = %.3e\n",
                             sweep + 1,
                             n_sweeps,
                             std::fabs(de),
                             e_conv);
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
    ab_ctx.release_buffer();            // the last bond's A/B window (idle through measurement otherwise)
    g_last_sweeps = last_sweep + 1;
    g_last_converged = converged;
    if (e_conv > 0 && !converged && root) {
        if (std::isnan(last_de)) // no same-direction pair ran — no energy difference exists
            std::fprintf(stderr,
                         "[compop] WARNING: energy convergence (e_conv = %.3e) not verifiable "
                         "with %d sweep(s) — both directions are compared against their own "
                         "predecessor, so it needs at least 4\n",
                         e_conv,
                         n_sweeps);
        else
            std::fprintf(stderr,
                         "[compop] WARNING: energy NOT converged after %d sweeps: |dE| = %.3e "
                         ">= e_conv = %.3e\n",
                         n_sweeps,
                         std::fabs(last_de),
                         e_conv);
    }
    if (prof && root) { // compact run total (the per-sweep summaries above carry
                        // the breakdown)
        const double T_total = now() - t_all0;
        const double t_os = use_ooc ? ooc->save_wait_s() : tim.ooc_save;
        const double t_ol = use_ooc ? ooc->load_wait_s() : tim.ooc_load;
        std::fprintf(stderr, "\n################## Run total ##################\n");
        std::fprintf(stderr,
                     "  %d sweep(s) + warmup: %.1f s wall · final E %.10f Ha · "
                     "VmHWM %.0f MB\n",
                     last_sweep + 1,
                     T_total,
                     best,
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
        // The final state sits at the END of the last EXECUTED sweep (early
        // convergence stops before n_sweeps - 1): bond K-2 after a forward half,
        // bond 0 after a backward one.
        keep->psi_fwd = last_sweep >= 0 && ((last_sweep + dir0) % 2 == 0);
        keep->psi_bond = keep->psi_fwd ? K - 2 : 0;
        const char *gtag = keep->psi_fwd ? "Gf" : "Gb";
        std::vector<DotBlockVec> &gvec = keep->psi_fwd ? guessFbv : guessBbv;
        const bool loaded = use_ooc && pager && loadGuess(gtag, keep->psi_bond, keep->psi0);
        if (!loaded && !gvec.empty())
            keep->psi0 = std::move(gvec[static_cast<std::size_t>(keep->psi_bond)]);
        if (!use_ooc) { // retain the warm starts for a later resume (OOC: on the
                        // pager)
            keep->guessF = std::move(guessFbv);
            keep->guessB = std::move(guessBbv);
        }
        keep->Lblk = std::move(Lblk);
        keep->Rblk = std::move(Rblk);
        keep->CsysBc = std::move(CsysBc);
        keep->CenvBc = std::move(CenvBc);
        keep->ooc = std::move(ooc);
        keep->pager = std::move(pager);
    }
    return best;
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

double run_dmrg(const FCIDUMP &fd, int n_elec, int two_sz, int max_bond, int n_sweeps) {
    return run_dmrg(fd, n_elec, two_sz, max_bond, n_sweeps, RunOptions::from_env());
}

} // namespace compop
