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
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>

#include "qops/bsprof.hpp"
#include "common/cprof.hpp"
#include "sweep_prof.hpp"
#include "qops/cuda_comp.hpp"  // gpu_bs_vram_peak_bytes()
#include "common/cuda_runtime.hpp"  // cuda_available
#include "common/rssmark.hpp"       // host RSS peak attribution (shared with comp apply_bs)
#include "qops/cuda_gemm.hpp"
#include "common/linalg.hpp"
#include "common/matrix.hpp"
#include "qops/async_ooc.hpp"    // async write-back + prefetch (arXiv:2311.02854 §3, Fig. 1c)
#include "qops/block_pager.hpp"  // out-of-core renorm-block paging
#include "qops/config.hpp"       // qops_cfg_set — publish opts.cfg process-wide at run entry
#include "qops/mpi.hpp"          // communicator activation, σ-Allreduce, Ψ/options broadcast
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

// Host resident-memory peak tracking lives in common/rssmark (sweep-local rss_peak_mb next to the
// monotonic VmHWM). Shared so the matvec plan build (comp_plan) can also mark the fh+plan transient.

// Per-sweep footprint peaks fed into the profiling summary (helpers in sweep_prof.hpp).
double g_dav_peak_doubles = 0.0;  // peak Davidson subspace (Σ V + Σ W stored), reset/reported per sweep
double g_fh_peak_doubles = 0.0;   // peak per-bond fh (dot-extended matvec operators), reset/reported per sweep


// Flatten-pack a DotBlockVec's block data (the canonical structure is identical on every rank),
// run `op` on the contiguous buffer, and scatter back. Carrier of the two multi-rank vector
// collectives below.
template <class Op>
void pack_apply_unpack(DotBlockVec& v, Op&& op) {
    std::size_t n = 0;
    for (const BlockVec& bv : v.blk)
        for (const BlockVec::Blk& b : bv.blocks) n += b.m.data().size();
    if (!n) return;
    std::vector<double> buf(n);
    std::size_t off = 0;
    for (BlockVec& bv : v.blk)
        for (BlockVec::Blk& b : bv.blocks) {
            std::copy(b.m.data().begin(), b.m.data().end(), buf.begin() + off);
            off += b.m.data().size();
        }
    op(buf);
    off = 0;
    for (BlockVec& bv : v.blk)
        for (BlockVec::Blk& b : bv.blocks) {
            std::copy(buf.begin() + off, buf.begin() + off + b.m.data().size(),
                      b.m.data().begin());
            off += b.m.data().size();
        }
}

// Sum a rank-partial σ across ranks, in place (the µ-terms are rank-distributed, so each rank's
// matvec yields a partial σ). No-op with a 1-rank communicator.
void allreduce_dbv(DotBlockVec& v) {
    if (qops_mpi().size <= 1) return;
    pack_apply_unpack(v, [](std::vector<double>& b) { qops_allreduce_sum(b.data(), b.size()); });
}

// Broadcast rank 0's vector to all ranks, in place (makes rank 0's converged Ψ authoritative).
void bcast_dbv(DotBlockVec& v) {
    if (qops_mpi().size <= 1) return;
    pack_apply_unpack(
        v, [](std::vector<double>& b) { qops_bcast_bytes(b.data(), b.size() * sizeof(double)); });
}

// Block-sparse Davidson eigensolver: the wavefunction and the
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
        double rn = norm(r);
        // Multi-rank: the matvec Allreduce makes W identical on every rank, so rn matches; the
        // broadcast pins the stop decision against last-digit cross-rank drift (no-op serially).
        qops_bcast_double(rn);
        // Converge on the true residual only. A |Δλ| early-stop can
        // false-plateau here: λ can stall for one step above the ground state, locking onto an excited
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
        double tn = norm(t);
        qops_bcast_double(tn);  // rank-synchronized breakdown decision (see rn above)
        if (tn < 1e-12) { add_kry(); break; }
        scal(t, 1.0 / tn);
        v = t;
        // Multi-rank: pin the NEW Krylov vector to rank 0's bits. Per-rank last-digit noise
        // (e.g. the device-formed preconditioner diagonal's atomic reductions) would otherwise
        // let the subspaces drift apart — the Allreduced σ then mixes matvecs of DIFFERENT
        // vectors, a feedback that amplifies the drift exponentially. One Bcast per iteration
        // keeps V bit-identical on every rank.
        bcast_dbv(v);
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

// All orbitals OUTSIDE {lo..hi} — complementary operators are kept for the full complement of a
// block. lo=-1,hi=-1 yields every orbital (the vacuum block's complement).
std::vector<int> complement_orbs(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi) v.push_back(o);
    return v;
}

// Steady-clock wall seconds (phase timing).
double steady_now() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Shared per-run state the bond solve reads/mutates — the EXPLICIT context that makes solve_bond
// a free function instead of a driver closure. This is the MPI seam: solve_bond (build → plan →
// Davidson at one bond) is the unit a rank executes; the planned parallel axis distributes its
// term list across ranks with an ordered σ-reduction per Davidson iteration (see
// local/MPI-READINESS.md).
struct SweepCtx {
    // Problem/topology and run modes (immutable through the run).
    int K, n_elec, two_sz;
    const Integrals& ints;
    const RenormBlock& vac;  // vacuum boundary block: edge bonds run through the same path
    const QopsOptions& opts;
    bool use_gpu, comp_shell, use_ooc, prof, per_bond;
    // Renormalized block arrays (+ the async OOC front-end when paging is on).
    std::vector<RenormBlock>& Lblk;
    std::vector<RenormBlock>& Rblk;
    AsyncOoc* ooc;  // null when !use_ooc
    // Device-resident forming chain of the CURRENT bond. solve_bond fills and references these;
    // the driver's formpq_release frees them after each solve (and clears stale P/Q shells via
    // formpq_blk).
    GpuBondCtx& formpq_ctx;
    GpuBondCtx& formpq_pout;
    GpuBondCtx& formpq_qout;
    RenormBlock*& formpq_blk;
    // Cross-bond resident A,B stash: the previous grow's output slot (see stash_advance).
    GpuBondCtx*& g1prev;
    int& g1prevBond;
    SweepTimers& tim;  // cumulative per-phase wall seconds (profiling)

    // OOC-aware block access: reload a paged-out block on demand (mirrors the driver's
    // ensureL/ensureR closures, which the warm-up needs before this context exists).
    RenormBlock& ensureL(int i) {
        if (use_ooc && Lblk[i].dim() == 0) Lblk[i] = ooc->ensure('L', i);
        return Lblk[i];
    }
    RenormBlock& ensureR(int i) {
        if (use_ooc && Rblk[i].dim() == 0) Rblk[i] = ooc->ensure('R', i);
        return Rblk[i];
    }
};

// Form the missing block-level P,Q of block X on demand from its A,B (Eqs. 22-24), for the
// comp-side block of the current bond (`ext` = the complement orbitals). The grow does not
// form/store P,Q (they never hit the host block, the serializer or the OOC scratch — that halves
// the stored-block bytes and removes the grow's host-streamed forming); they are formed here,
// right before the matvec build, on the device when use_gpu. No-op if X already has P/Q (or is
// the vacuum/edge block).
void ensure_block_pq(SweepCtx& c, RenormBlock& X, const std::vector<int>& ext) {
    // Reuse only a COMPLETE P/Q pair (recursion-grown or a kept host forming). A half store
    // (one family present) is re-formed as a unit — see formpq_release's paired clear.
    if ((!X.P.m.empty() && !X.Q.m.empty()) || X.e.orbs.empty() || ext.empty()) return;
    if (c.use_gpu) {
        // Upload the A/B sources ONCE, shared by the P and the Q forming — with ctx=nullptr
        // each wastack would re-stream them from pageable host memory through the res pool.
        // The ctx is the PERSISTENT per-bond one: after forming, the P/Q blocks are added too,
        // and the matvec ctor references everything in it.
        c.formpq_ctx.reset();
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
        c.formpq_ctx.add(cb, cs);
        X.P = form_comp_P_gpu(X, c.ints, ext, &c.formpq_ctx, &c.formpq_pout);
        X.Q = form_comp_Q_gpu(X, c.ints, ext, &c.formpq_ctx, &c.formpq_qout);
        c.formpq_blk = &X;  // for the stale-shell clear at release
        // Classic fallback (VRAM backoff): real host P/Q → referenced from the ctx instead.
        cb.clear();
        cs.clear();
        if (c.formpq_pout.empty()) addops(X.P);
        if (c.formpq_qout.empty()) addops(X.Q);
        if (!cb.empty()) c.formpq_ctx.add(cb, cs);  // incremental finalize uploads the tail
    } else {
        X.P = form_comp_P(X, c.ints, ext);
        X.Q = form_comp_Q(X, c.ints, ext);
    }
}

// Solve the two-site problem at bond b → fills psiBv (the block-sparse two-site wavefunction)
// and the superblock qn vectors, returns the Davidson ground-state energy (without ecore).
// Four-operator matvec (arXiv:2311.02854, Eq. 5/7/9-13): build-once/apply-many, batched
// per-symmetry-block O^R / O^L GEMMs, no 4M materialization. Edge bonds use the vacuum boundary
// block, so EVERY bond runs through this one path (no separate edge kernel). Dynamic NC/CN:
// normal 2-index ops on the shorter block.
double solve_bond(SweepCtx& c, int b, DotBlockVec& psiBv, std::vector<SZ>& qL,
                  std::vector<SZ>& qR) {
    const bool sys_normal = (b + 1) <= (c.K - 1 - b);
    const RenormBlock& Lb = (b == 0) ? c.vac : c.ensureL(b - 1);      // OOC: load from disk if paged
    const RenormBlock& Rb = (b == c.K - 2) ? c.vac : c.ensureR(b + 2);  // (load timed into T_ooc_load)
    const double tb0 = c.prof ? steady_now() : 0;  // start build timing AFTER the OOC loads
    // Form the COMP side's block-level P,Q on demand from its A,B (the normal side never needs
    // them). Timed INSIDE the build bracket + its own summary row (build/formPQ).
    {
        CProfScope _fpq("build/formPQ");
        double _fpq0[5] = {0, 0, 0, 0, 0}, _fpqf0 = 0;
        if (c.prof) { gpu_res_prof_seconds(_fpq0); _fpqf0 = gpu_res_gemm_flops(); }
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
        } _fpqcap{c.prof, c.tim.fpq_rg, c.tim.fpq_flops, _fpq0, _fpqf0};
        // The async OOC save reads the block BY REFERENCE — wait out a pending save of this
        // block before mutating it (wait_saved is a no-op when nothing is pending).
        if (sys_normal) {
            if (b != c.K - 2) {
                if (c.use_ooc) { CProfScope _w("formPQ/ooc-wait"); c.ooc->wait_saved('R', b + 2); }
                ensure_block_pq(c, c.ensureR(b + 2), complement_orbs(c.K, b + 2, c.K - 1));
            }
        } else if (b != 0) {
            if (c.use_ooc) { CProfScope _w("formPQ/ooc-wait"); c.ooc->wait_saved('L', b - 1); }
            ensure_block_pq(c, c.ensureL(b - 1), complement_orbs(c.K, 0, b - 1));
        }
    }
    // A/B stash validity — the predecessor grow's device-resident A/B output IS this bond's
    // stored Lb/Rb A/B (see the plan-side comment below). Computed HERE because build_comp's
    // comp-S device forming resolves its stored sources against it too (no per-bond source H2D).
    const GpuBondCtx* g1ok =
        (c.use_gpu && c.g1prev && (c.g1prevBond == b - 1 || c.g1prevBond == b + 2)) ? c.g1prev
                                                                                    : nullptr;
    // comp_shell (see run_dmrg_qops): on the device path, build the complementary-op facs as
    // shells (structure + diagonal only) — the GPU forms their full values in d_op, so build_comp
    // skips the O(K³·M²) host bs_axpy consolidation. Safe because the device matvec (GpuCompBs)
    // reads the formed d_op blocks and the Davidson preconditioner (diagonal_bs) reads only
    // operator diagonals, which the shell keeps. CPU path (or cfg.no_compshell) materializes fully.
    // The resident executor's device brackets are captured around build_comp (its only executor
    // user is the comp-S device forming) → the compS-form-gpu row gets its own GPU/IO/CPU split
    // and the grow row subtracts the same share (the counters are global — like formPQ's capture).
    double _cs0[5] = {0, 0, 0, 0, 0}, _csf0 = 0;
    if (c.prof) { gpu_res_prof_seconds(_cs0); _csf0 = gpu_res_gemm_flops(); }
    CompH fh = build_comp(Lb, b, Rb, b + 1, c.ints, c.n_elec, c.two_sz, sys_normal, c.comp_shell,
                          g1ok);
    if (c.prof) {
        double _cs1[5];
        gpu_res_prof_seconds(_cs1);
        for (int i = 0; i < 5; ++i) c.tim.csf_rg[i] += _cs1[i] - _cs0[i];
        c.tim.csf_flops += gpu_res_gemm_flops() - _csf0;
    }
    qL = fh.sys.qn;
    qR = fh.env.qn;
    if (c.prof) {  // track the peak per-bond fh (dot-extended matvec operators) this sweep
        const std::size_t fhd = dotops_doubles(fh.sys) + dotops_doubles(fh.env);
        if (static_cast<double>(fhd) > g_fh_peak_doubles) g_fh_peak_doubles = static_cast<double>(fhd);
        rss_mark();
    }
    if (c.per_bond) {  // per-bond block: renorm-block sizes (with units) + the fh matvec-operator footprint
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
    CompBatched plan;  // built once per bond, reused across Davidson iterations
    plan.build(std::move(fh));
    if (c.prof) rss_mark();
    plan.set_use_gpu(c.use_gpu);
    plan.set_chunk_budget(c.opts.gpu_chunk_doubles);  // <=0 → cfg/adaptive (handled in comp_plan)
    plan.set_plan_batch(c.opts.plan_batch);
    // Reference the A,B stash in the MATVEC too. The stash holds the predecessor grow's output
    // A,B — which IS this bond's stored Lb/Rb A,B (forward bond b reads Lblk[b-1], stashed by
    // grow(b-1) ⇒ g1prevBond == b-1; backward bond b reads Rblk[b+2], stashed by the previous
    // backward grow ⇒ g1prevBond == b+2). The borrow-facs make the plan's operand pointers the
    // stored blocks' host pointers = the stash's registry keys, so GpuCompBs references the
    // resident device copies instead of uploading ~GBs of A,B per bond. A non-matching stash
    // simply yields no registry hits (harmless); formed (shell) blocks never consult the ctx
    // (is_formed guard). The stash's device buffer stays alive through the Davidson (released
    // only inside the NEXT grow).
    if (c.use_gpu && (!c.formpq_ctx.empty() || !c.formpq_pout.empty() || !c.formpq_qout.empty())) {
        // Resident-ctx chain: block-Q → block-P → uploaded A/B sources → the A,B stash.
        // Empty heads fall through to their parent in device()/has().
        c.formpq_ctx.set_parent(g1ok);
        c.formpq_pout.set_parent(&c.formpq_ctx);
        c.formpq_qout.set_parent(&c.formpq_pout);
        plan.set_op_ctx(&c.formpq_qout);
    } else {
        plan.set_op_ctx(g1ok);
    }
    if (c.use_gpu && c.per_bond) {
        // [vram2]: the RESIDENT device buffers that live OUTSIDE the executor g_res pool — the
        // [vram] "pool-peak" only counts d_op/U/V, so it misses these. Their sum is the "consumed −
        // pool-peak" gap. At np>1 the P/Q are owner-sliced but these coexist with the matvec d_op;
        // this line attributes exactly where the non-pool VRAM goes (formpq resident P/Q, the A/B
        // stash, the process-lifetime forming scratch, and the host-collective staging).
        auto MB = [](std::size_t b) { return b / 1048576.0; };
        std::fprintf(stderr,
            "  [vram2] formpq qout=%.0f pout=%.0f ctx=%.0f · A/B-stash=%.0f · region-scratch=%.0f · "
            "host-stage=%.0f MB · free=%.0f MB\n",
            MB(c.formpq_qout.resident_bytes()), MB(c.formpq_pout.resident_bytes()),
            MB(c.formpq_ctx.resident_bytes()), MB(g1ok ? g1ok->resident_bytes() : 0),
            MB(gpu_region_scratch_bytes()), MB(gpu_hr_staging_bytes()), MB(gpu_free_vram_bytes()));
    }
    if (c.prof) c.tim.build += steady_now() - tb0;
    const double tm0 = c.prof ? steady_now() : 0;
    // Fully block-sparse Davidson (the paper's eigensolver, §2.1): the wavefunction (DotBlockVec)
    // AND the diagonal preconditioner (diagonal_bs) are block-sparse — no dense Ψ, no dense 4M×4M
    // diagonal. The σ-vector matvec (apply_bs, Eqs. 9-13) is the GPU-able part; the subspace
    // algebra (Rayleigh-Ritz, residual, Gram-Schmidt) is on CPU, as in the paper (§3, "the rest
    // part ... serial part of the Davidson diagonalization ... executed only on CPU"). psiBv
    // carries the prediction/cross-sweep guess in and the converged vector out; the sector
    // restriction is structural (only target-sector blocks exist), so no explicit mask is needed.
    DotBlockVec dvDiag = plan.diagonal_bs();
    // Multi-rank: the diagonal is term-sliced like the matvec (each contribution counted once
    // globally) — sum the partials so every rank preconditions with the full diagonal.
    allreduce_dbv(dvDiag);
    // Canonicalize the guess to THIS bond's block structure (dim-checked): a stale cross-sweep
    // guess lives in a different basis and must be dropped, not mis-shaped.
    psiBv = match_structure(psiBv, dvDiag);
    // Multi-rank: apply_bs covers only this rank's µ-term slice → partial σ, summed here.
    const auto mvbs = [&](const DotBlockVec& v) {
        DotBlockVec w = plan.apply_bs(v);
        allreduce_dbv(w);
        return w;
    };
    // On the GPU run the WHOLE Davidson on the device (V/W resident; σ round-trips only for the
    // multi-rank Allreduce). NaN ⇒ device path unavailable (VRAM / kill switch / CPU build) →
    // the host loop below. Under MPI the device-vs-host decision is COLLECTIVE (davidson_bs_gpu
    // votes internally), so every rank must enter the call — including CPU-only ranks.
    double e = (c.use_gpu || qops_mpi().size > 1)
                   ? plan.davidson_bs_gpu(dvDiag, psiBv)
                   : std::numeric_limits<double>::quiet_NaN();
    if (std::isnan(e)) e = davidson_ground_bs(mvbs, dvDiag, psiBv);
    if (qops_mpi().size > 1) {
        // Make rank 0's converged Ψ and energy authoritative: decimation, grow and prediction
        // then run on bit-identical data on every rank, so per-solve FP drift across ranks can
        // never accumulate across bonds (the replicated-operator model depends on this).
        bcast_dbv(psiBv);
        qops_bcast_double(e);
    }
    if (c.prof) { c.tim.mv += steady_now() - tm0; rss_mark(); }
    return e;
}

}  // namespace

double run_dmrg_qops(const FCIDUMP& fd, int n_elec, int two_sz, int max_bond,
                     int n_sweeps, const QopsOptions& opts_in) {
    const int K = fd.norb;
    const Integrals ints{&fd};
    // Activate the run's MPI communicator (mpi4py handle, or MPI_COMM_WORLD; a 1-rank world is
    // the serial case) and make rank 0's engine configuration authoritative: the broadcast
    // fields determine plan construction and FP summation order, which must be IDENTICAL on
    // every rank. gpu_device / scratch_dir / comm_f stay per-rank.
    qops_mpi_set(opts_in.comm_f);
    const bool root = qops_mpi().rank == 0;
    QopsOptions opts = opts_in;  // local copy: receives rank 0's broadcast fields below
    if (qops_mpi().size > 1) {
        struct Payload {  // the rank-0-authoritative POD slice of QopsOptions
            QopsConfig cfg;
            bool gpu, ooc;
            int profiling;
            long gpu_chunk_doubles;
            int plan_batch, n_threads, warmup_bond;
        } b{opts.cfg,        opts.gpu,       opts.ooc,       opts.profiling,
            opts.gpu_chunk_doubles, opts.plan_batch, opts.n_threads, opts.warmup_bond};
        qops_bcast_bytes(&b, sizeof b);
        opts.cfg = b.cfg;
        opts.gpu = b.gpu;
        opts.ooc = b.ooc;
        opts.profiling = b.profiling;
        opts.gpu_chunk_doubles = b.gpu_chunk_doubles;
        opts.plan_batch = b.plan_batch;
        opts.n_threads = b.n_threads;
        opts.warmup_bond = b.warmup_bond;
    }
    // Publish the tuning configuration process-wide BEFORE anything consults it. From here on
    // the engine reads qops_cfg(), never the environment.
    qops_cfg_set(opts.cfg);
    // Explicit CUDA device selection. Must precede the first CUDA call of the process — the
    // cuBLAS handle and the device pools pin the then-current device (see cuda_gemm.hpp).
    if (opts.gpu_device >= 0 && !gpu_set_device(opts.gpu_device))
        std::fprintf(stderr, "[qops] warning: cudaSetDevice(%d) failed — using the default device\n",
                     opts.gpu_device);
    if (opts.n_threads > 0) omp_set_num_threads(opts.n_threads);  // else inherit OMP_NUM_THREADS
    // Bound host RSS against glibc arena retention. The per-bond build_comp transient (fh — tens
    // of GB at high M) is built and freed EVERY bond, but glibc's DYNAMIC mmap threshold ratchets
    // up as large blocks are freed (it bets on reuse), so freed operator blocks fall back into the
    // arena and accumulate instead of returning to the OS — RSS then runs a multiple of the live
    // working set. Pinning a FIXED M_MMAP_THRESHOLD disables that ratchet: every block above it is
    // mmap'd and munmap'd straight back to the OS on free. 1 MB catches the byte-dominant operator
    // blocks (d_max² sector blocks) while the many tiny block-sparse pieces stay in the arena;
    // M_TRIM_THRESHOLD returns the arena top eagerly.
    mallopt(M_MMAP_THRESHOLD, 1 << 20);
    mallopt(M_TRIM_THRESHOLD, 16 << 20);
    // Profiling verbosity (opts.profiling, Python-kwarg only): 1 = warmup + per-sweep summary
    // (mem/VRAM + a per-sweep timing tree), 2 = + per-bond blocks, 3 = + deep debug (hashes, arena
    // fragmentation, plan signatures). prof gates the per-phase timers/summaries; per_bond the bond
    // blocks; deep the diagnostic extras.
    const int profiling = opts.profiling;
    const bool prof = profiling >= 1;             // timers run on every rank (cheap)
    const bool per_bond = root && profiling >= 2; // all PRINTS are rank-0-gated
    const bool deep = root && profiling >= 3;
    // Opt-in device-resident block-sparse path (GpuCompBs matvec + GPU renormalization). Falls back
    // to the CPU block-sparse executor automatically when no GPU is present, so the flag is safe to
    // leave set (the CPU executor is also the bit-exact verification oracle for the GPU path).
    bool use_gpu = opts.gpu && cuda_available();
    // Collective: the distributed grow (allgather inside the GPU grow) and the Davidson protocol
    // assume every rank takes the SAME CPU/GPU branch — a rank without a usable device demotes
    // all ranks to the CPU path instead of deadlocking the collectives.
    if (qops_mpi().size > 1) {
        int g = use_gpu ? 1 : 0;
        qops_allreduce_min(g);
        use_gpu = g != 0;
    }
    // NCCL device-collective transport (MPI.md §4.1 Stufe 1): bootstrap a comm over the qops
    // communicator so the device-region reductions (comp-S §4.1-2 + the σ-Davidson σ) go over
    // NVLink/GPUDirect instead of host-staged MPI. Collective (all ranks in lockstep). GPU path +
    // >1 rank only; DMRG_QOPS_DEVICE_MPI=0 forces host staging (skips NCCL too). No-op without NCCL.
    if (use_gpu && qops_mpi().size > 1 && qops_cfg().device_mpi != 0) qops_nccl_bootstrap();
    if (root && qops_mpi().size > 1) {
        const char* transport = qops_nccl_available()  ? "NCCL (NVLink/GPUDirect)"
                                : qops_mpi_cuda_aware() ? "CUDA-aware MPI (device-direct)"
                                                        : "host-staged MPI";
        std::fprintf(stderr, "[qops] MPI np=%d · GPU=%s · device collectives: %s\n",
                     qops_mpi().size, use_gpu ? "on" : "off", transport);
    }
    // Comp-op device forming (comp_shell): on by default on the GPU path. cfg.no_compshell forces
    // the materialized build (comp-ops built + uploaded on the host, GPU never forms) — same
    // binary, so a single run toggles the forming in isolation (build_comp / matvec cost + VRAM).
    const bool comp_shell = use_gpu && !opts.cfg.no_compshell;
    bsprof_set_enabled(prof);   // drive the fine-grained bs+GPU profiler from the option, not the env
    cprof_set_enabled(prof);    // and the host construction profiler (grow/build breakdown)
    gpu_res_prof_set_enabled(prof);  // and the GROW's GPU device-time split (resident executor)
    prof_set_level(root ? profiling : 0);  // shared level for the scattered per-bond markers
                                           // ([vram]/[COMPB]/[PLAN]...) — prints on rank 0 only
    const auto now = steady_now;  // wall-clock helper (shared with solve_bond)
    SweepTimers tim;  // cumulative per-phase wall seconds (sweep_prof.hpp)
    const double t_all0 = prof ? now() : 0;

    auto complement = [&](int lo, int hi) { return complement_orbs(K, lo, hi); };
    // Lblk[k] = renormalized block {0..k}; Rblk[k] = block {k..K-1}.
    std::vector<RenormBlock> Lblk(K), Rblk(K);
    // The truncation matrices are stored block-sparse (BlockC) and the wavefunction stays a
    // DotBlockVec end-to-end (no dense Ψ); grow_renorm/truncate_block take a transient dense C
    // (densified locally).
    std::vector<BlockC> CsysBc(K), CenvBc(K);

    // Out-of-core paging (the paper's out-of-core operator streaming, arXiv:2311.02854 §3).
    // Page the renormalized blocks to disk so only
    // a sliding window (~2-3 blocks: the carried system/environment block + one transient load) is
    // resident — peak RAM O(1 bond) instead of O(K). Opt-in via DMRG_QOPS_OOC; the dense path and
    // the default in-memory behaviour are untouched (the helpers below are no-ops when off). The
    // truncation matrices (CsysBc/CenvBc) and warm-start guesses stay in RAM for now (stream later
    // if still bound). Invariant: a block is freed only AFTER it is saved, and ensure*() reloads on
    // demand — so over-eviction only costs a reload, never a correctness bug.
    const bool use_ooc = opts.ooc;
    std::unique_ptr<BlockPager> pager;
    std::unique_ptr<AsyncOoc> ooc;  // async write-back + prefetch (paper Fig. 1c) — hides the disk wait
    if (use_ooc) {
        pager = std::make_unique<BlockPager>(opts.scratch_dir.empty() ? ooc_scratch_root()
                                                                       : opts.scratch_dir);
        // async ON only with cfg.async_ooc (default OFF → synchronous fallback). Declared
        // AFTER Lblk/Rblk+pager → destroyed first, so ~AsyncOoc drains its queue while the
        // borrowed blocks are still alive.
        ooc = std::make_unique<AsyncOoc>(*pager, opts.cfg.async_ooc);
    }
    // Async OOC (paper §3): save() enqueues a background write-back (the block stays resident until freeL/R,
    // which wait_saved() only for the residual not already hidden behind the next bond's compute); ensure()
    // returns a prefetched block (moved out) or falls back to a sync load. The [OOC] wait totals come from
    // the engine's residual save/load waits (what async could NOT hide), not the full I/O. sweep_phase flips
    // true just before the sweep loop (warm-up disk writes are excluded from the sweep OOC rows).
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
    // The MPS/renorm side of OOC: the BlockC
    // truncation matrices. The just-built CsysBc[b] / CenvBc[b+1] stays resident through grow +
    // predict, then is persisted (the other sweep direction reloads it) and freed; the cross-bond
    // predict input loads a fresh copy. save/load timed into T_ooc_* like the blocks.
    auto saveFreeCs = [&](int b) {
        if (!use_ooc) return;
        const double t = prof ? now() : 0; pager->save_blockc("Cs", b, CsysBc[b]);
        if (prof && sweep_phase) tim.ooc_save += now() - t;
        CsysBc[b] = BlockC();
    };
    auto saveFreeCe = [&](int b) {
        if (!use_ooc) return;
        const double t = prof ? now() : 0; pager->save_blockc("Ce", b, CenvBc[b]);
        if (prof && sweep_phase) tim.ooc_save += now() - t;
        CenvBc[b] = BlockC();
    };
    // Fresh copy of a truncation matrix from disk for the cross-bond predict input. A never-built
    // entry (the un-truncated init edge block, e.g. CenvBc[K-1]) has no file → return empty BlockC,
    // matching the default-empty in-memory entry (predict treats it as lossless → no prediction).
    auto loadCe = [&](int b) {
        if (!pager->has("Ce", b)) return BlockC();
        const double t = prof ? now() : 0; BlockC c = pager->load_blockc("Ce", b);
        if (prof && sweep_phase) tim.ooc_load += now() - t;
        return c;
    };
    auto loadCs = [&](int b) {
        if (!pager->has("Cs", b)) return BlockC();
        const double t = prof ? now() : 0; BlockC c = pager->load_blockc("Cs", b);
        if (prof && sweep_phase) tim.ooc_load += now() - t;
        return c;
    };

    // ---- Profiling summary (profiling>=1): a per-sweep / warm-up block with mem/VRAM + a timing
    // tree, printed by sweep_prof.cpp. The wrappers close over the sweep state the printer cannot
    // see: the ooc waits, the resident block arrays and the scratch directory.
    auto take_snap = [&](ProfSnap& snap) {
        prof_take_snap(snap, tim, use_ooc ? ooc->save_wait_s() : tim.ooc_save,
                       use_ooc ? ooc->load_wait_s() : tim.ooc_load);
    };
    // Per-sweep OOC scratch-directory size (the on-disk footprint OOC trades host RAM for).
    // 0 when OOC is off. Walked once per summary (cheap vs a sweep).
    auto ooc_dir_mb = [&]() -> double {
        if (!use_ooc || !pager) return 0.0;
        std::error_code ec;
        double mb = 0.0;
        for (std::filesystem::recursive_directory_iterator it(pager->dir(), ec), end; !ec && it != end; ++it)
            if (it->is_regular_file(ec)) mb += static_cast<double>(it->file_size(ec)) / 1048576.0;
        return mb;
    };
    // Called on EVERY rank (prof_emit_summary runs the per-rank mem gather + the aggregate-GPU
    // throughput allreduce as collectives, then prints on rank 0 only). ooc_dir_mb walks this
    // rank's scratch subdir — only rank 0's value is printed, so skip the walk off-root.
    auto emit_summary = [&](const char* label, double energy, const ProfSnap& a, const ProfSnap& b) {
        prof_emit_summary(label, energy, a, b, root ? ooc_dir_mb() : 0.0, use_ooc, deep);
    };
    ProfSnap snap_run0;  // baseline before the warm-up (all accumulators ≈ 0)
    if (prof) take_snap(snap_run0);

    // Warm-up: build all right blocks by growing leftward from {K-1}, capping each
    // freshly grown (4*M) block back to M via the block-Hamiltonian low-energy basis.
    // This keeps the warm-up O(M) instead of the intractable lossless 4^(K-k). This is the dense
    // path (not yet OpenMP-parallelized), so let BLAS use threads here; the sweep resets it to 1.
    set_blas_threads(omp_get_max_threads());
    Rblk[K - 1] = init_renorm_block(K - 1, ints, complement(K - 1, K - 1));
    saveR(K - 1);  // OOC: persist every R block; the sweep reloads them on demand
    const bool dbg_warm = root && opts.cfg.debug;
    // Warm-up seed dimension cap (DMRG_QOPS_WARMUP_BD / QopsOptions::warmup_bond). The warm-up is only
    // a seed for the first sweep, so capping it below max_bond avoids the lossless "knee" block whose
    // cost grows ∝dim², without changing the final (variational)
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
        if (prof) { tim.build += now() - tp; tp = now(); }
        // Multi-rank: the H fold above is PARTIAL (zero-weighted off-owner contributions in
        // the builders) — complete the dense matrix so every rank derives the identical basis.
        DenseMatrix Hd = materialize_env(Hs.H);
        qops_allreduce_sum(Hd.data().data(), Hd.data().size());
        const DenseMatrix Cd = lowest_h_eigvecs(Hd, warmup_cap, Hs.qn, n_target);
        CenvBc[k] = blockc_from_dense(Cd, Hs.qn, Xr.dim(), /*sysSide=*/false);
        if (prof) { tim.decimate += now() - tp; tp = now(); }
        Rblk[k] = grow_renorm_left_bs(Xr, k, ints, complement(k, K - 1), CenvBc[k]);
        if (prof) tim.grow += now() - tp;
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
    if (prof) {  // ALL ranks (emit_summary runs collectives; only rank 0 prints)
        // The warm-up is the phase that OOMs / stalls at large M, so its summary doubles as the "not
        // stuck" progress marker (mem/VRAM is the key info here — the limiter at high bond dimension).
        ProfSnap snap_w;
        take_snap(snap_w);
        emit_summary("Warmup", std::nan(""), snap_run0, snap_w);
    }
    // Return the warm-up's freed-but-retained heap to the OS before the sweep: the warm-up is a
    // clean phase boundary (its grow transients are freed, little is live), so malloc_trim reclaims
    // them and the sweep starts at its true floor instead of inheriting the warm-up high-water.
    malloc_trim(0);
    set_blas_threads(1);  // sweep: our OpenMP parallelizes grow/Krylov; keep BLAS single-threaded

    // Two centre sites at (b, b+1): system {0..b-1}, env {b+2..K-1}; superblocks
    // sysSuper={0..b}, envSuper={b+1..K-1}. SVD of Ψ splits the b|b+1 bond.
    // Vacuum boundary block: the "L block" of bond 0 and the "R block" of bond K-2, so the
    // edge bonds run through the same dot-block path as the interior (no separate edge kernel).
    // Complementary ops for every orbital (a superset of what any edge bond requests).
    const RenormBlock vac = init_vacuum_block(complement(-1, -1));

    // Cross-bond resident A,B reuse: a 2-slot device-resident ping-pong. Each GPU grow KEEPS its
    // output block's A,B resident in one slot; the NEXT grow REFERENCES it as the projection source
    // instead of re-staging + re-uploading (renormalized operators stay on the GPU across bonds).
    // g1prev = the slot holding the last-grown block; g1prevBond = its block index (a valid source
    // only for the immediately-adjacent grow in the chain — reset at each sweep-half boundary where
    // the chain breaks, and whenever a stash did not fit the VRAM budget). Buffers persist across
    // sweeps. The idle stash sits resident through the intervening Davidson (the adaptive U/V
    // budget sees the reduced free VRAM and sizes down automatically).
    GpuBondCtx g1slot[2];
    // The on-demand block-P/Q forming uploads the comp side's A/B sources and forms P/Q on the
    // device anyway — keep that upload as a PERSISTENT per-bond ctx and register the freshly
    // formed P/Q blocks in it too, so the matvec ctor REFERENCES all of them instead of
    // re-uploading ~GBs into d_op. Released right after each solve.
    GpuBondCtx formpq_ctx;
    // The formed block-P/Q live DEVICE-resident in their own ctxs (one each — alloc_resident
    // would clobber a shared buffer); the host store holds diag shells only. Chain at solve:
    // qout → pout → formpq_ctx(A/B) → the A,B stash. Released after each solve; the stale shells
    // are CLEARED then (device data gone — a later consumer must re-form).
    GpuBondCtx formpq_pout, formpq_qout;
    RenormBlock* formpq_blk = nullptr;
    GpuBondCtx* g1prev = nullptr;
    int g1prevBond = -100, g1fill = 0;
    auto g1_reset = [&] { g1prev = nullptr; g1prevBond = -100; };
    // Per-bond release of the forming ctxs: the resident comp A/B+P/Q die with the solve; shells
    // whose device data is gone are CLEARED so a later consumer re-forms (the stale-shell trap).
    auto formpq_release = [&] {
        if (formpq_blk) {
            // Clear BOTH stores when EITHER went device-resident: the release kills the device
            // data, and ensure_block_pq's reuse check treats P/Q as a unit — a mixed release
            // (e.g. P host-formed/kept, Q resident/cleared) would leave a HALF store that the
            // reuse check mistakes for complete (missing-key crash at the next build).
            if (!formpq_pout.empty() || !formpq_qout.empty()) {
                formpq_blk->P.m.clear();
                formpq_blk->Q.m.clear();
            }
            formpq_blk = nullptr;
        }
        formpq_ctx.release_buffer();
        formpq_pout.release_buffer();
        formpq_qout.release_buffer();
    };
    // Advance the A,B ping-pong after a GPU grow: keep the fresh stash for the next grow and free
    // the consumed predecessor slot, or reset the chain when the stash did not fit the VRAM budget.
    auto stash_advance = [&](GpuBondCtx* out, int bond) {
        if (!out->empty()) {
            g1prev = out;
            g1prevBond = bond;
            g1fill ^= 1;
            g1slot[g1fill].release_buffer();  // only the new stash stays resident through the next Davidson
        } else {
            g1_reset();  // next grow uploads its sources
        }
    };
    // The explicit bond-solve context: everything solve_bond reads/mutates (including the A,B
    // stash, whose borrow-facs the matvec references via set_op_ctx). The two sweep loops below
    // call solve_bond(sctx, b, ...) — the free-function seam an MPI rank will execute on its
    // term subset.
    SweepCtx sctx{K,          n_elec,      two_sz,      ints,        vac,      opts,
                  use_gpu,    comp_shell,  use_ooc,     prof,        per_bond,
                  Lblk,       Rblk,        ooc.get(),
                  formpq_ctx, formpq_pout, formpq_qout, formpq_blk,
                  g1prev,     g1prevBond,  tim};

    double best = 1e18;
    // Warm-start storage: the converged two-site wavefunction at each bond, kept per sweep
    // DIRECTION (forward and backward visit a bond in different L/R bases) and reused as the
    // Davidson initial guess on the next sweep (block-sparse DotBlockVec).
    std::vector<DotBlockVec> guessFbv(K), guessBbv(K);
    // Warm-start streaming: load a bond's cross-sweep guess at the top of its iteration, save+free
    // it at the bottom (it is only reused by the same bond/direction one sweep later). tag Gf/Gb.
    auto loadG = [&](const char* tag, std::vector<DotBlockVec>& g, int b) {
        if (!use_ooc || !pager->has(tag, b)) return;
        const double t = prof ? now() : 0;
        g[b] = pager->load_dotvec(tag, b);
        if (prof) tim.ooc_load += now() - t;
    };
    auto saveFreeG = [&](const char* tag, std::vector<DotBlockVec>& g, int b) {
        if (!use_ooc) return;
        const double t = prof ? now() : 0;
        pager->save_dotvec(tag, b, g[b]);
        if (prof) tim.ooc_save += now() - t;
        g[b] = DotBlockVec();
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
        g1_reset();  // the L-block chain starts fresh (Lblk[0] is the warm-up block, not GPU-grown)
        for (int b = 0; b <= K - 2; ++b) {
            // OOC: reload this bond's cross-sweep warm-start from disk — skipped when the White
            // prediction overwrites it below anyway (one disk load saved per interior bond).
            if (predBv.empty()) loadG("Gf", guessFbv, b);
            // Prefetch the NEXT bond's env block BEFORE this bond's solve — the load overlaps
            // the FULL bond (build + Davidson + decimate + grow), not just decimate/grow/predict.
            // This bond's own ensureR(b+2) was queued at bond b-1, so FIFO keeps it first.
            if (use_ooc && b <= K - 4) ooc->prefetch('R', b + 3);
            DotBlockVec& psiBv = guessFbv[b];
            if (!predBv.empty()) psiBv = predBv;  // prediction beats stale guess
            std::vector<SZ> qL, qR;
            best = std::min(best, solve_bond(sctx, b, psiBv, qL, qR) + fd.ecore);
            formpq_release();
            if (b <= K - 3) freeR(b + 2);  // OOC: env block was only needed during solve()
            if (b >= 1) {
                double t0 = prof ? now() : 0;
                // Decimation: per-sector ρ_sys = Ψ Ψᵀ → BlockC (no dense ρ, no dense C). On CPU, as in
                // the paper (§3, "the decimation step is simply done on CPU").
                const int ML = (int)qL.size() / 4, MR = (int)qR.size() / 4;
                CsysBc[b] = decimate_sys_bs(psiBv, ML, MR, qL, max_bond);
                if (prof) { tim.decimate += now() - t0; t0 = now(); }
                // Renormalization (Eqs. 15-18): grow the system block by site b and project Cᵀ·O·C per
                // operator (no dense 4M materialization). On the GPU when use_gpu, else CPU — bit-faithful.
                if (use_gpu) {
                    // Reference Lblk[b-1]'s resident A,B (if the previous grow stashed them) as the
                    // projection source; KEEP Lblk[b]'s A,B resident in the other ping-pong slot.
                    const GpuBondCtx* in = (g1prevBond == b - 1) ? g1prev : nullptr;
                    GpuBondCtx* out = &g1slot[g1fill];
                    // The projection pass is X=Lblk[b-1]'s LAST host reader (it is on disk since its
                    // own saveL and its sources are on the device) — free the ~O(K²M²) host copy
                    // mid-grow instead of holding old X next to the fully-built Y (the X+Y
                    // coexistence dominates the host peak otherwise). Release the consumed in-slot at
                    // the same point so no stale host-ptr keys can false-hit blocks Y allocates at
                    // reused addresses.
                    Lblk[b] = grow_renorm_bs_gpu(ensureL(b - 1), b, ints, complement(0, b), CsysBc[b], in, out,
                                                 [&] {
                                                     if (in) g1prev->release_buffer();
                                                     freeL(b - 1);
                                                 },
                                                 /*form_pq=*/false);  // P,Q formed on demand at the consumer
                    stash_advance(out, b);
                } else {
                    Lblk[b] = grow_renorm_bs(ensureL(b - 1), b, ints, complement(0, b), CsysBc[b]);
                }
                if (prof) { tim.grow += now() - t0; rss_mark(); }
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
            if (prof) tim.predict += now() - tp0;
            if (b >= 1) saveFreeCs(b);  // OOC: persist CsysBc[b] (backward predict reloads it), free RAM
            saveFreeG("Gf", guessFbv, b);  // OOC: persist this bond's converged warm-start, free RAM
            // Per-bond trim: the bond's freed transients (OOC deserialization, fap downloads,
            // plan build) would otherwise be RETAINED by the glibc arena and stack into a host
            // peak that dwarfs the tiny live set. Cheap (one madvise walk per bond) and returns
            // the churn before it accumulates.
            malloc_trim(0);
        }
        // backward (b = K-2 .. 0): grow the right block R[b+1] (b ≤ K-3).
        // OOC: free the last forward system block (Lblk[K-2], a full ~M block). Forward saved it to
        // disk; backward only ever loads Lblk[b-1] (b ≤ K-2 → index ≤ K-3) via ensureL, so Lblk[K-2]
        // would otherwise sit resident+unused for the whole backward half. Freeing it here also avoids
        // the forward→backward "two full L blocks at once" spike (it dies before backward loads K-3).
        freeL(K - 2);
        // The first backward bond (K-2) reads ensureL(K-3) — start that load now.
        if (use_ooc && K - 3 >= 0) ooc->prefetch('L', K - 3);
        predBv = DotBlockVec();
        g1_reset();  // the R-block chain starts fresh for the backward half (chain broke at the turn)
        for (int b = K - 2; b >= 0; --b) {
            if (predBv.empty()) loadG("Gb", guessBbv, b);  // see the forward loop
            // Prefetch the NEXT backward bond's sys block BEFORE this bond's solve (see forward).
            if (use_ooc && b >= 2) ooc->prefetch('L', b - 2);
            DotBlockVec& psiBv = guessBbv[b];
            if (!predBv.empty()) psiBv = predBv;
            std::vector<SZ> qL, qR;
            best = std::min(best, solve_bond(sctx, b, psiBv, qL, qR) + fd.ecore);
            formpq_release();
            if (b >= 1) freeL(b - 1);  // OOC: sys block was only needed during solve() (backward grow uses R)
            if (b <= K - 3) {
                double t0 = prof ? now() : 0;
                // Decimation: per-sector ρ_env = Ψᵀ Ψ → BlockC (no dense ρ, no dense C). On CPU (paper §3).
                const int ML = (int)qL.size() / 4, MR = (int)qR.size() / 4;
                CenvBc[b + 1] = decimate_env_bs(psiBv, ML, MR, qR, max_bond);
                if (prof) { tim.decimate += now() - t0; t0 = now(); }
                // Renormalization (Eqs. 15-18): grow the env block leftward by site b+1, project Cᵀ·O·C
                // per operator. On the GPU when use_gpu, else CPU — bit-faithful to grow_renorm_left_bs.
                if (use_gpu) {
                    // X = Rblk[b+2] (the previous backward grow's output). Reference its resident A,B
                    // as the projection source; keep the just-grown Rblk[b+1]'s A,B in the other slot.
                    const GpuBondCtx* in = (g1prevBond == b + 2) ? g1prev : nullptr;
                    GpuBondCtx* out = &g1slot[g1fill];
                    // Free X=Rblk[b+2]'s host copy right after the projection (see the forward loop).
                    Rblk[b + 1] = grow_renorm_left_bs_gpu(ensureR(b + 2), b + 1, ints,
                                                          complement(b + 1, K - 1), CenvBc[b + 1], in, out,
                                                          [&] {
                                                              if (in) g1prev->release_buffer();
                                                              freeR(b + 2);
                                                          },
                                                          /*form_pq=*/false);  // P,Q formed on demand
                    stash_advance(out, b + 1);
                } else {
                    Rblk[b + 1] = grow_renorm_left_bs(ensureR(b + 2), b + 1, ints,
                                                      complement(b + 1, K - 1), CenvBc[b + 1]);
                }
                if (prof) { tim.grow += now() - t0; rss_mark(); }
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
            if (prof) tim.predict += now() - tp0;
            if (b <= K - 3) saveFreeCe(b + 1);  // OOC: persist CenvBc[b+1] (forward predict reloads it)
            saveFreeG("Gb", guessBbv, b);      // OOC: persist this bond's converged warm-start, free RAM
            malloc_trim(0);                     // per-bond trim (see the forward loop)
        }
        // OOC: free the last backward env block (Rblk[1], grown at b=0, a full ~M block). The NEXT forward
        // half only ever loads Rblk[b+2] (b ≥ 0 → index ≥ 2) via ensureR, so Rblk[1] would otherwise sit
        // resident+unused through the whole forward half, pinned at the forward grow peak.
        // Mirror of freeL(K-2) before the backward half. Backward saved it to disk
        // (saveR(1)), so a hypothetical later reader still resolves via ensureR (OOC reload); freeing only
        // drops the resident copy.
        freeR(1);
        // The next sweep's first forward bond (0) reads ensureR(2) — start that load now.
        if (use_ooc && sweep + 1 < n_sweeps && K - 1 >= 2) ooc->prefetch('R', 2);
        if (prof) {  // per-sweep summary: ALL ranks (collectives inside); rank 0 prints the tree
            char label[24];
            std::snprintf(label, sizeof(label), "Sweep %d/%d", sweep + 1, n_sweeps);
            ProfSnap sw_b;
            take_snap(sw_b);
            emit_summary(label, best, sw_a, sw_b);
        }
        // Sweep-boundary trim (UNCONDITIONAL — outside the prof guard, so production runs benefit
        // too). Return the sweep's freed per-bond fh/grow transients to the OS: without it the
        // glibc arena RETAINS them and RSS climbs sweep-over-sweep while only a fraction is live.
        // The sweep boundary is a low point (grow transients freed, little live), and
        // malloc_trim madvise-releases free pages across the WHOLE arena (not just the top), so it reclaims
        // the scattered block-sparse frees. Cheap (once per sweep). Reclaim reported at profiling>=3.
        const double rss_before_trim = deep ? rss_vmrss_mb() : 0.0;
        malloc_trim(0);
        if (deep)
            std::fprintf(stderr, "    [debug] sweep-end RSS %.0f MB -> after malloc_trim %.0f MB "
                         "(drop = reclaimable per-bond churn)\n", rss_before_trim, rss_vmrss_mb());
    }
    if (prof && root) {  // compact run total (the per-sweep summaries above carry the breakdown)
        const double T_total = now() - t_all0;
        const double t_os = use_ooc ? ooc->save_wait_s() : tim.ooc_save;
        const double t_ol = use_ooc ? ooc->load_wait_s() : tim.ooc_load;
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
    QopsOptions o;  // o.cfg is already environment-initialized (default member initializer)
    o.gpu = std::getenv("DMRG_QOPS_GPU") != nullptr;
    o.ooc = std::getenv("DMRG_QOPS_OOC") != nullptr;
    // profiling is a Python-kwarg-only knob (int 0-3) — intentionally NOT read from the environment.
    if (const char* e = std::getenv("DMRG_QOPS_WARMUP_BD")) o.warmup_bond = std::atoi(e);
    if (const char* e = std::getenv("DMRG_QOPS_DEVICE")) o.gpu_device = std::atoi(e);
    // gpu_chunk_doubles / plan_batch / n_threads / scratch_dir stay at defaults (0/0/0/""): the
    // U/V and batch env overrides live in cfg (DMRG_COMP_GPU_CHUNK / DMRG_COMP_PLAN_BATCH), the
    // thread count inherits OMP_NUM_THREADS, and the pager resolves DMRG_QOPS_SCRATCH itself.
    return o;
}

double run_dmrg_qops(const FCIDUMP& fd, int n_elec, int two_sz, int max_bond, int n_sweeps) {
    return run_dmrg_qops(fd, n_elec, two_sz, max_bond, n_sweeps, QopsOptions::from_env());
}

}  // namespace dmrg
