// The host Davidson on DotBlockVec and the two multi-rank vector collectives of the host solve.
#include "compop/solver/davidson_host.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <limits>
#include <vector>

#include "compop/backend/transfer.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/coupled.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/matrix.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/util/bsprof.hpp"
#include "compop/util/config.hpp"

namespace compop {

namespace {

int g_last_iters = 0; // iterations of the most recent davidson_ground_bs solve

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

int davidson_host_last_iters() {
    return g_last_iters;
}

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
    g_last_iters = it_done;
    return lam;
}

} // namespace compop
