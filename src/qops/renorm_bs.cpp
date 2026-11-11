#include "qops/renorm_bs.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <utility>

#include "common/cprof.hpp"   // dec/rho|eigh|share|assemble — the decimate sub-splits
#include "common/linalg.hpp"  // eigh (per-sector density-matrix diagonalization)
#include "qops/config.hpp"    // qops_cfg().debug — [DEC] sector-coverage diagnostic
#include "qops/coupled.hpp"   // DotLayout — the flat index of a (block state, dot state) pair
#include "qops/cuda_gemm.hpp" // qops_nccl_available / gpu_allreduce_host_region — (ws,Vs) share
#include "qops/mpi.hpp"       // MPI: distribute the per-sector density build + eigh (F3)

namespace dmrg {

namespace {
using BMap = std::map<std::pair<int, int>, DenseMatrix>; // (row-start, col-start) → dense block
// Packed allreduce of a DotBlockVec — the completion of a rank-partitioned prediction. The block
// structure is rank-uniform by construction there (every rank enumerates every block; only the
// VALUES are one producer's), so the flat layout is identical everywhere and the sum adds zeros
// except at the producer.
void allreduce_dbv_flat(DotBlockVec& v) {
    std::size_t n = 0;
    for (const BlockVec& bv : v.blk)
        for (const BlockVec::Blk& b : bv.blocks)
            n += b.m.data().size();
    if (!n)
        return;
    std::vector<double> buf(n);
    std::size_t off = 0;
    for (const BlockVec& bv : v.blk)
        for (const BlockVec::Blk& b : bv.blocks) {
            std::copy(b.m.data().begin(), b.m.data().end(), buf.begin() + static_cast<long>(off));
            off += b.m.data().size();
        }
    if (qops_nccl_available())
        gpu_allreduce_host_region(buf.data(), n); // device transport
    else
        qops_allreduce_sum(buf.data(), n);
    off = 0;
    for (BlockVec& bv : v.blk)
        for (BlockVec::Blk& b : bv.blocks) {
            const std::size_t len = b.m.data().size();
            std::copy(buf.begin() + static_cast<long>(off),
                      buf.begin() + static_cast<long>(off + len),
                      b.m.data().begin());
            off += len;
        }
}

void acc_block(BMap& M, std::pair<int, int> key, const DenseMatrix& P) {
    auto it = M.find(key);
    if (it == M.end()) {
        M.emplace(key, P);
        return;
    }
    auto& d = it->second.data();
    const auto& s = P.data();
    for (std::size_t n = 0; n < d.size(); ++n)
        d[n] += s[n];
}

// Device dense GEMM batches (GpuDenseBatch) for the ρ build and the prediction: the host BLAS runs
// these as a handful of large single-threaded GEMMs per rank once the sectors/blocks are
// owner-partitioned, so they do not shrink with the rank count. The batch runs where its GEMM work
// is worth the transfer (auto threshold), keeping small systems on the bit-stable host path.
constexpr double kGpuDenseMinFlop = 1e8;
bool gpu_dense_wanted(double flops) {
    const int mode = qops_cfg().gpu_dense;
    if (mode == 0)
        return false;
    if (mode > 0)
        return true;
    return flops >= kGpuDenseMinFlop;
}
// Self-check mode (DMRG_QOPS_GPU_DENSE=2): the host path runs as well and the worst deviation is
// reported — the device result is kept.
bool gpu_dense_selfcheck() {
    return qops_cfg().gpu_dense == 2;
}
void set_gpu_dense_mode(int mode) {
    QopsConfig c = qops_cfg();
    c.gpu_dense = mode;
    qops_cfg_set(c);
}
void gpu_dense_report(const char* what, double maxabs, double maxref) {
    std::fprintf(stderr, "[gpudense] %s self-check: max|dev-host| %.3e (max|host| %.3e)\n", what, maxabs, maxref);
}
double dense_maxabs(const DenseMatrix& a, const DenseMatrix& b) {
    double m = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        m = std::max(m, std::abs(a.data()[n] - b.data()[n]));
    return m;
}
double dense_maxref(const DenseMatrix& a) {
    double m = 0.0;
    for (double x : a.data())
        m = std::max(m, std::abs(x));
    return m;
}

// dense slice a of C: the rows of the dot-extended basis at dot state a. [blockDim × keptDim]
DenseMatrix dense_slice(const DenseMatrix& C, int a, const DotLayout& lay) {
    DenseMatrix S(lay.blockDim, C.cols(), 0.0);
    for (int x = 0; x < lay.blockDim; ++x) {
        const int row = lay.flat(x, a);
        for (int m = 0; m < C.cols(); ++m)
            S(x, m) = C(row, m);
    }
    return S;
}
} // namespace

BlockC blockc_from_dense(const DenseMatrix& C, const std::vector<SZ>& qn, int blockDim, bool sysSide) {
    const DotLayout lay{n_dot_states(), blockDim, sysSide};
    BlockC bc;
    bc.blockDim = blockDim;
    bc.keptDim = C.cols();
    bc.sysSide = sysSide;
    if (C.rows() == 0 || C.cols() == 0)
        return bc; // lossless / empty

    // Old block-basis QN: the dot-|0> slice, whose dot label is (0,0).
    std::vector<SZ> blockQN(blockDim);
    for (int x = 0; x < blockDim; ++x)
        blockQN[x] = qn[static_cast<std::size_t>(lay.flat(x, 0))];
    // Kept-state QN = dominant (largest |·|) row of each column (== sector_vecs' sector-pure column).
    std::vector<SZ> keptQN(C.cols());
    for (int m = 0; m < C.cols(); ++m) {
        int best = 0;
        double bw = -1.0;
        for (int r = 0; r < C.rows(); ++r)
            if (std::fabs(C(r, m)) > bw) {
                bw = std::fabs(C(r, m));
                best = r;
            }
        keptQN[m] = qn[best];
    }
    bc.blockSecs = sector_ranges(blockQN);
    bc.keptSecs = sector_ranges(keptQN);

    // Slice a couples block sector q to kept sector q + q_dot(a) → shift braS.q − ketS.q = −q_dot(a).
    for (int a = 0; a < n_dot_states(); ++a)
        bc.slice[a] = to_blocksparse(dense_slice(C, a, lay), bc.blockSecs, bc.keptSecs, {u1_sym(SZ{0, 0} - dot_qn(a))});
    return bc;
}

DenseMatrix BlockC::to_dense() const {
    if (keptDim == 0)
        return DenseMatrix();
    const DotLayout lay{n_dot_states(), blockDim, sysSide};
    DenseMatrix C(lay.dim(), keptDim, 0.0);
    for (int a = 0; a < n_dot_states(); ++a) {
        const DenseMatrix S = slice[a].to_dense(blockSecs, blockDim, keptSecs, keptDim);
        for (int x = 0; x < blockDim; ++x) {
            const int row = lay.flat(x, a);
            for (int m = 0; m < keptDim; ++m)
                C(row, m) = S(x, m);
        }
    }
    return C;
}

namespace {
// Group basis indices by DISTINCT QN (the dot-extended QN is NOT sector-contiguous), mirroring
// sector_vecs: sq[s] = the QN, idx[s] = its basis indices (ascending), sec_of[i]/pos[i] = the
// sector and intra-sector position of index i. ρ is block-DIAGONAL in this grouping.
struct QnGroups {
    std::vector<SZ> sq;
    std::vector<std::vector<int>> idx;
    std::vector<int> sec_of, pos;
};
QnGroups group_by_qn(const std::vector<SZ>& qn) {
    QnGroups g;
    const int n = static_cast<int>(qn.size());
    g.sec_of.assign(n, -1);
    g.pos.assign(n, -1);
    for (int i = 0; i < n; ++i) {
        int s = -1;
        for (int k = 0; k < (int)g.sq.size(); ++k)
            if (g.sq[k] == qn[i]) {
                s = k;
                break;
            }
        if (s < 0) {
            s = (int)g.sq.size();
            g.sq.push_back(qn[i]);
            g.idx.emplace_back();
        }
        g.sec_of[i] = s;
        g.pos[i] = (int)g.idx[s].size();
        g.idx[s].push_back(i);
    }
    return g;
}

// Deterministic sector→rank assignment for the distributed decimation (F3): largest sectors
// first (cost ∝ eigh's d³), each to the least-loaded rank, ties by sector index — identical on
// every rank (the dims come from the replicated Ψ/qn). All-rank-0 at np=1.
std::vector<int> decimate_owners(const QnGroups& g) {
    const int np = qops_mpi().size;
    const int nsec = static_cast<int>(g.sq.size());
    std::vector<int> owner(nsec, 0);
    if (np <= 1)
        return owner;
    std::vector<int> order(nsec);
    for (int s = 0; s < nsec; ++s)
        order[s] = s;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (g.idx[a].size() != g.idx[b].size())
            return g.idx[a].size() > g.idx[b].size();
        return a < b;
    });
    std::vector<long long> load(np, 0);
    for (int s : order) {
        int best = 0;
        for (int r = 1; r < np; ++r)
            if (load[r] < load[best])
                best = r;
        owner[s] = best;
        const long long d = static_cast<long long>(g.idx[s].size());
        load[best] += d * d * d;
    }
    return owner;
}

// Per-sector eigh of the (block-diagonal) ρ blocks → BlockC of the M largest-weight eigenvectors,
// assembled directly into the dot-slices (no dense C). Mirrors sector_vecs' keep/sort rule exactly.
BlockC decimate_core(std::vector<DenseMatrix>& rhoB,
                     const QnGroups& g,
                     const std::vector<SZ>& qn,
                     int blockDim,
                     bool sysSide,
                     int M,
                     const std::vector<int>& owner,
                     double* dw) {
    const int n = static_cast<int>(qn.size());
    const int nsec = static_cast<int>(g.sq.size());
    const int rank = qops_mpi().rank, np = qops_mpi().size;
    struct Pick {
        double val;
        int sec, col;
    };
    std::vector<Pick> picks;
    std::vector<DenseMatrix> Vs(nsec);
    // Per-sector eigh, parallel over sectors: sectors are independent, each eigh runs
    // single-threaded (BLAS is pinned to 1 thread during sweeps) — deterministic per sector, and
    // picks are assembled sequentially below in the original (s, k) order → bit-identical.
    // MPI (F3): each rank eighs only its OWNED sectors (owner[]); the flat Allreduce below then
    // shares every sector's (ws, Vs) so the selection + assembly stay replicated and identical
    // (each sector computed by exactly one rank → no cross-rank eigenbasis ambiguity).
    std::vector<std::vector<double>> ws(nsec);
    {
        CProfScope _e("dec/eigh");
        // Two tiers (measured @BD=3000 np=4: dec/eigh 74 s ≈ ONE dominant sector — a d³ owner split
        // cannot divide a single dsyev, and BLAS is pinned to 1 thread): the LARGE sectors run
        // sequentially with the process's full thread count inside LAPACK, the many small ones keep
        // the sector-parallel loop over 1-thread eighs. Deterministic for a fixed thread count; the
        // 512 threshold is where threaded dsyev clearly beats the parallel-loop slot it would occupy.
        constexpr int kBigDim = 512;
        // Device tier (DMRG_QOPS_GPU_EIGH): the dominant sectors go to cusolver -- same ascending
        // order and column convention as the host dsyevd, but a different backend rotates
        // degenerate subspaces differently, so the auto threshold starts above every local gate's
        // sector size. gpu_eigh returning false (no device, solver failure) falls back per sector.
        const int eig_mode = qops_cfg().gpu_eigh;
        const int gpu_dim =
            eig_mode == 0 ? std::numeric_limits<int>::max() : (eig_mode == 1 ? 64 : 1024); // 1 = force (A/B + tests)
        // The force mode pulls the big-tier boundary down with it: a sector must LEAVE the
        // parallel small-eigh loop to reach the device branch at all.
        const int big_cut = std::min(kBigDim, gpu_dim);
        std::vector<int> small;
        blas_set_threads(omp_get_max_threads());
        for (int s = 0; s < nsec; ++s) {
            if (owner[s] != rank)
                continue;
            const int d = static_cast<int>(g.idx[s].size());
            if (d < big_cut) {
                small.push_back(s);
                continue;
            }
            bool done = false;
            if (d >= gpu_dim) {
                ws[s].assign(d, 0.0);
                Vs[s] = DenseMatrix(d, d, 0.0);
                std::vector<double> vcol(static_cast<std::size_t>(d) * d);
                if (gpu_eigh(d, rhoB[s].data().data(), ws[s].data(), vcol.data())) {
                    DenseMatrix& V = Vs[s]; // column-major -> the host convention V(i,j) = v[i + j*d]
                    for (int j = 0; j < d; ++j)
                        for (int i = 0; i < d; ++i)
                            V(i, j) = vcol[static_cast<std::size_t>(j) * d + i];
                    done = true;
                    if (qops_cfg().debug)
                        std::fprintf(stderr, "[dec] gpu eigh d=%d\n", d);
                }
            }
            if (!done)
                eigh(rhoB[s], ws[s], &Vs[s]); // ascending
        }
        blas_set_threads(1);
#pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < static_cast<int>(small.size()); ++k) {
            const int s = small[k];
            eigh(rhoB[s], ws[s], &Vs[s]); // ascending
        }
    }
    if (np > 1) {
        // Share (ws, Vs) via flat Allreduce: the per-sector dims are rank-uniform (replicated
        // Ψ/qn), so a rank fills its owned sectors' slots, zeros the rest, and one sum completes
        // both arrays on every rank. Sizes are the eigh square (d²), below the distributed cube.
        // This bracket is also the F3 rendezvous: dec/share ≈ transfer + wait on the slowest
        // rank's ρ+eigh (the owner split balances d³, not the d²·M density share).
        CProfScope _s("dec/share");
        std::vector<std::size_t> woff(nsec + 1, 0), voff(nsec + 1, 0);
        for (int s = 0; s < nsec; ++s) {
            const std::size_t d = g.idx[s].size();
            woff[s + 1] = woff[s] + d;
            voff[s + 1] = voff[s] + d * d;
        }
        std::vector<double> wbuf(woff[nsec], 0.0), vbuf(voff[nsec], 0.0);
        for (int s = 0; s < nsec; ++s)
            if (owner[s] == rank) {
                std::copy(ws[s].begin(), ws[s].end(), wbuf.begin() + woff[s]);
                std::copy(Vs[s].data().begin(), Vs[s].data().end(), vbuf.begin() + voff[s]);
            }
        // Same transport gate as qops_allreduce_bsops: NVLink beats the containerized host MPI.
        if (qops_nccl_available()) {
            gpu_allreduce_host_region(wbuf.data(), wbuf.size());
            gpu_allreduce_host_region(vbuf.data(), vbuf.size());
        }
        else {
            qops_allreduce_sum(wbuf.data(), wbuf.size());
            qops_allreduce_sum(vbuf.data(), vbuf.size());
        }
        for (int s = 0; s < nsec; ++s)
            if (owner[s] != rank) { // fill the sectors this rank did not compute
                const int d = static_cast<int>(g.idx[s].size());
                ws[s].assign(wbuf.begin() + woff[s], wbuf.begin() + woff[s + 1]);
                Vs[s] = DenseMatrix(d, d, 0.0);
                std::copy(vbuf.begin() + voff[s], vbuf.begin() + voff[s + 1], Vs[s].data().begin());
            }
    }
    CProfScope _a("dec/assemble"); // replicated: selection + BlockC slices (to fn end)
    for (int s = 0; s < nsec; ++s)
        for (int k = 0; k < (int)ws[s].size(); ++k)
            picks.push_back({ws[s][k], s, k});
    std::sort(picks.begin(), picks.end(), [](const Pick& a, const Pick& b) { return a.val > b.val; }); // largest weight
    const int keep = std::min(M, n);
    if (dw) {
        // Discarded weight = the trace share NOT kept (all values replicated after the share
        // above, so every rank reports the identical number). Tiny negative eigenvalues are
        // ΨΨ† roundoff — clamp the ratio at 0.
        double tot = 0.0, kept_w = 0.0;
        for (int i = 0; i < static_cast<int>(picks.size()); ++i) {
            tot += picks[i].val;
            if (i < keep)
                kept_w += picks[i].val;
        }
        *dw = tot > 0.0 ? std::max(0.0, (tot - kept_w) / tot) : 0.0;
    }
    if (qops_cfg().debug && rank == 0) {
        // [DEC] sector-coverage diagnostic (companion of the [DBG] warm-up lines): per particle
        // number N, kept/total state counts and the ρ-weight share — shows when a truncation
        // drops whole N sectors (the low-M local-minimum trap).
        std::map<int, std::pair<int, double>> tot, kpt; // N → (count, ρ-weight)
        for (int i = 0; i < (int)picks.size(); ++i) {
            const int N = g.sq[picks[i].sec].n;
            tot[N].first++;
            tot[N].second += picks[i].val;
            if (i < keep) {
                kpt[N].first++;
                kpt[N].second += picks[i].val;
            }
        }
        std::fprintf(stderr, "[DEC] %s n=%d keep=%d |", sysSide ? "sys" : "env", n, keep);
        for (const auto& [N, t] : tot) {
            const auto k = kpt.count(N) ? kpt[N] : std::pair<int, double>{0, 0.0};
            std::fprintf(stderr, " N%d:%d/%d w=%.2e/%.2e", N, k.first, t.first, k.second, t.second);
        }
        std::fprintf(stderr, "\n");
    }
    std::stable_sort(picks.begin(), picks.begin() + keep, [](const Pick& a, const Pick& b) {
        return a.sec < b.sec;
    }); // sector-contiguous

    std::vector<SZ> keptQN(keep);
    std::vector<int> colSec(keep), colEig(keep);
    for (int c = 0; c < keep; ++c) {
        keptQN[c] = g.sq[picks[c].sec];
        colSec[c] = picks[c].sec;
        colEig[c] = picks[c].col;
    }
    const DotLayout lay{n_dot_states(), blockDim, sysSide};
    std::vector<SZ> blockQN(blockDim);
    for (int x = 0; x < blockDim; ++x)
        blockQN[x] = qn[static_cast<std::size_t>(lay.flat(x, 0))];

    BlockC bc;
    bc.blockDim = blockDim;
    bc.keptDim = keep;
    bc.sysSide = sysSide;
    bc.blockSecs = sector_ranges(blockQN);
    bc.keptSecs = sector_ranges(keptQN);
    // Slice a couples block sector q to kept sector q + q_dot(a). Build each (block-sec, kept-sec)
    // block directly from the sector eigenvectors: row x → its dot-extended index, whose
    // intra-sector position indexes V[sector]. No dense (dot-extended)×M_kept C ever exists.
    for (int a = 0; a < n_dot_states(); ++a) {
        BlockSparseOp& sl = bc.slice[a];
        for (int ki = 0; ki < (int)bc.keptSecs.size(); ++ki) {
            const SecRange& ks = bc.keptSecs[ki];
            const int s = colSec[ks.start]; // qL-sector of this kept-sec (all its cols share it)
            for (int pi = 0; pi < (int)bc.blockSecs.size(); ++pi) {
                const SecRange& ps = bc.blockSecs[pi];
                if (!(ps.q + dot_qn(a) == ks.q))
                    continue; // QN selection (= to_blocksparse rule)
                DenseMatrix blk(ps.len, ks.len, 0.0);
                for (int x = 0; x < ps.len; ++x) {
                    const int i4 = lay.flat(ps.start + x, a);
                    if (g.sec_of[i4] != s)
                        continue; // defensive (QN match ⇒ always in sector s)
                    const int loc = g.pos[i4];
                    for (int y = 0; y < ks.len; ++y)
                        blk(x, y) = Vs[s](loc, colEig[ks.start + y]);
                }
                sl.bra.push_back(pi);
                sl.ket.push_back(ki);
                sl.blk.push_back(std::move(blk));
            }
        }
    }
    return bc;
}
} // namespace

namespace {

// Perturbative-noise density (see NoiseSource in renorm_bs.hpp): Σ over this rank's channels O
// of the sys/env trace of (O ⊗ 1)|Ψ⟩ — the same per-sector accumulation as the ψ density
// build, with each ψ block replaced by its O-transform (sys moves rows, env moves columns to
// O's bra sector; the dot indices ride along untouched). Built into FULL per-sector matrices on
// every rank (the channel set is owner-partitioned), allreduced in fixed order, normalized, and
// added to ρ with weight λ by the sector owners. The channel loop, the block enumeration and
// the reduction order are all fixed → deterministic.
void mix_noise_density(std::vector<DenseMatrix>& rhoB,
                       const DotBlockVec& psi,
                       const QnGroups& g,
                       const std::vector<int>& owner,
                       const DotLayout& lay,
                       const NoiseSource& noise) {
    const bool sysSide = lay.sysSide;
    const int Mblk = lay.blockDim;
    const std::vector<SecRange>& secs = *noise.secs;
    std::vector<int> sec_of_start(static_cast<std::size_t>(Mblk), -1);
    for (int i = 0; i < static_cast<int>(secs.size()); ++i)
        if (secs[i].start < Mblk)
            sec_of_start[static_cast<std::size_t>(secs[i].start)] = i;
    std::vector<DenseMatrix> nB(g.sq.size());
    for (int s = 0; s < static_cast<int>(g.sq.size()); ++s)
        nB[s] = DenseMatrix(static_cast<int>(g.idx[s].size()), static_cast<int>(g.idx[s].size()), 0.0);
    // Per channel: transform Ψ (independent GEMMs, parallel — each w entry written exactly
    // once), then accumulate the density SECTOR-GROUPED in the ψ-ρ build's pattern: a task's
    // target sector is unique, so sectors run concurrently with NO races, and within a sector
    // the original enumeration order is kept → bit-identical for any thread count. The channel
    // loop itself stays serial (per-channel densities, no cross-channel terms; the transient w
    // stays one channel large).
    struct WBlk {
        int r0, c0;
        const DenseMatrix* om;
        const DenseMatrix* pm;
        DenseMatrix m;
    };
    for (const BlockSparseOp* op : noise.ops) {
        if (!op || op->shell() || op->nblocks() == 0)
            continue;
        // w = (O ⊗ 1)Ψ per dot slice: sys transforms the row (block) index, env the column.
        std::array<std::vector<WBlk>, 16> w;
        std::vector<std::pair<int, int>> flat; // (cc, index) — the parallel transform worklist
        for (int cc = 0; cc < n_dot_pairs(); ++cc)
            for (const BlockVec::Blk& b : psi.blk[cc].blocks) {
                const int bsec = sysSide ? sec_of_start[static_cast<std::size_t>(b.r0)]
                                         : sec_of_start[static_cast<std::size_t>(b.c0)];
                if (bsec < 0)
                    continue;
                for (int k = 0; k < op->nblocks(); ++k) {
                    if (op->ket[static_cast<std::size_t>(k)] != bsec)
                        continue;
                    const int osec = op->bra[static_cast<std::size_t>(k)];
                    const int st = secs[static_cast<std::size_t>(osec)].start;
                    flat.emplace_back(cc, static_cast<int>(w[cc].size()));
                    w[cc].push_back({sysSide ? st : b.r0,
                                     sysSide ? b.c0 : st,
                                     &op->blk[static_cast<std::size_t>(k)],
                                     &b.m,
                                     DenseMatrix()});
                }
            }
#pragma omp parallel for schedule(dynamic, 4)
        for (long i = 0; i < static_cast<long>(flat.size()); ++i) {
            WBlk& e = w[flat[static_cast<std::size_t>(i)].first]
                       [static_cast<std::size_t>(flat[static_cast<std::size_t>(i)].second)];
            e.m = sysSide ? matmul(*e.om, *e.pm) : matmul(*e.pm, transpose(*e.om));
        }
        // Density accumulation, sector-grouped (per-op: no cross-operator terms).
        struct Task {
            const WBlk *ba, *bb;
            int ca, cb;
        };
        std::vector<std::vector<Task>> bySec(g.sq.size());
        if (sysSide) {
            for (int c2 = 0; c2 < n_dot_states(); ++c2)
                for (int c1 = 0; c1 < n_dot_states(); ++c1)
                    for (int c1p = 0; c1p < n_dot_states(); ++c1p)
                        for (const WBlk& ba : w[dot_pair(c1, c2)])
                            for (const WBlk& bb : w[dot_pair(c1p, c2)]) {
                                if (ba.c0 != bb.c0 || ba.m.cols() != bb.m.cols())
                                    continue;
                                bySec[g.sec_of[lay.flat(ba.r0, c1)]].push_back({&ba, &bb, c1, c1p});
                            }
        }
        else {
            for (int c1 = 0; c1 < n_dot_states(); ++c1)
                for (int c2 = 0; c2 < n_dot_states(); ++c2)
                    for (int c2p = 0; c2p < n_dot_states(); ++c2p)
                        for (const WBlk& ba : w[dot_pair(c1, c2)])
                            for (const WBlk& bb : w[dot_pair(c1, c2p)]) {
                                if (ba.r0 != bb.r0 || ba.m.rows() != bb.m.rows())
                                    continue;
                                bySec[g.sec_of[lay.flat(ba.c0, c2)]].push_back({&ba, &bb, c2, c2p});
                            }
        }
#pragma omp parallel for schedule(dynamic, 1)
        for (int s = 0; s < static_cast<int>(g.sq.size()); ++s) {
            for (const Task& t : bySec[s]) {
                const DenseMatrix P =
                    sysSide ? matmul(t.ba->m, transpose(t.bb->m)) : matmul(transpose(t.ba->m), t.bb->m);
                for (int a = 0; a < P.rows(); ++a)
                    for (int b2 = 0; b2 < P.cols(); ++b2) {
                        const int row = lay.flat(sysSide ? t.ba->r0 + a : t.ba->c0 + a, t.ca);
                        const int col = lay.flat(sysSide ? t.bb->r0 + b2 : t.bb->c0 + b2, t.cb);
                        if (s != g.sec_of[col])
                            continue;
                        nB[s](g.pos[row], g.pos[col]) += P(a, b2);
                    }
            }
        }
    }
    // Complete across ranks (op sets are owner-partitioned), normalize to λ·tr(ρ_ψ) = λ·⟨Ψ|Ψ⟩,
    // and let each sector's OWNER mix it in (only owner sectors are eigendecomposed).
    if (qops_mpi().size > 1) {
        std::size_t tot = 0;
        for (const DenseMatrix& m : nB)
            tot += m.data().size();
        std::vector<double> buf(tot);
        std::size_t o = 0;
        for (const DenseMatrix& m : nB) {
            std::copy(m.data().begin(), m.data().end(), buf.begin() + static_cast<long>(o));
            o += m.data().size();
        }
        qops_allreduce_sum(buf.data(), buf.size());
        o = 0;
        for (DenseMatrix& m : nB) {
            std::copy(buf.begin() + static_cast<long>(o),
                      buf.begin() + static_cast<long>(o + m.data().size()),
                      m.data().begin());
            o += m.data().size();
        }
    }
    double tr_n = 0, tr_psi = 0;
    for (int s = 0; s < static_cast<int>(g.sq.size()); ++s)
        for (int i = 0; i < nB[s].rows(); ++i)
            tr_n += nB[s](i, i);
    for (int cc = 0; cc < n_dot_pairs(); ++cc)
        for (const BlockVec::Blk& b : psi.blk[cc].blocks)
            for (const double v : b.m.data())
                tr_psi += v * v;
    if (tr_n <= 0.0)
        return; // no operator produced weight — nothing to mix
    const double fac = noise.lambda * tr_psi / tr_n;
    const int rank = qops_mpi().rank;
    for (int s = 0; s < static_cast<int>(g.sq.size()); ++s) {
        if (owner[s] != rank)
            continue;
        for (int i = 0; i < nB[s].rows(); ++i)
            for (int j = 0; j < nB[s].cols(); ++j)
                rhoB[s](i, j) += fac * nB[s](i, j);
    }
}

} // namespace

BlockC decimate_sys_bs(const DotBlockVec& psi,
                       int ML,
                       int MR,
                       const std::vector<SZ>& qn,
                       int M,
                       double* dw,
                       const NoiseSource* noise) {
    (void)MR;
    const DotLayout lay{n_dot_states(), ML, /*sysSide=*/true};
    const QnGroups g = group_by_qn(qn);                // over the dot-extended sys basis
    const std::vector<int> owner = decimate_owners(g); // F3: sector→rank (all 0 at np=1)
    const int rank = qops_mpi().rank;
    std::vector<DenseMatrix> rhoB(g.sq.size());
    for (int s = 0; s < (int)g.sq.size(); ++s)
        rhoB[s] = DenseMatrix((int)g.idx[s].size(), (int)g.idx[s].size(), 0.0);
    // ρ_sys((l,c1),(l',c1')) = Σ_{c2,r} Ψ Ψ, contracting the env index — routed into per-sector
    // blocks (block-diagonal in qn). Same arithmetic as density_sys, no dense 4M_L×4M_L matrix.
    // Parallel ρ build: every (c1,c1p,ba,bb) task writes EXACTLY ONE sector s (an L-sector
    // × fixed c1 has one extended QN, and block-diagonality forces col-sector == row-sector), so
    // tasks grouped by sector run concurrently with NO races; within a sector the tasks keep the
    // original enumeration order → per-element FP accumulation order is unchanged → bit-identical.
    // The GEMMs (the D³ part) run inside the sector-parallel loop; BLAS stays 1-thread per call.
    struct Task {
        const BlockVec::Blk *ba, *bb;
        int c1, c1p;
    };
    std::vector<std::vector<Task>> bySec(g.sq.size());
    {
        CProfScope _r("dec/rho");
        for (int c2 = 0; c2 < n_dot_states(); ++c2)
            for (int c1 = 0; c1 < n_dot_states(); ++c1)
                for (int c1p = 0; c1p < n_dot_states(); ++c1p) {
                    const BlockVec& A = psi.blk[dot_pair(c1, c2)];
                    const BlockVec& B = psi.blk[dot_pair(c1p, c2)];
                    for (const BlockVec::Blk& ba : A.blocks)
                        for (const BlockVec::Blk& bb : B.blocks) {
                            if (ba.c0 != bb.c0)
                                continue; // same R-block sector (contracted r)
                            bySec[g.sec_of[lay.flat(ba.r0, c1)]].push_back({&ba, &bb, c1, c1p});
                        }
                }
        // Device path: every owned sector's tasks as one GEMM batch straight into the sector
        // matrices — a task's rows (r0+a)·4+c1 map to consecutive sector positions (the four dot
        // states carry distinct QNs, so no other state interleaves), hence each product is a
        // contiguous sub-block accumulate at (pos[row0], pos[col0]) with ldc = the sector dim.
        double flops = 0.0;
        for (int s = 0; s < (int)g.sq.size(); ++s)
            if (owner[s] == rank)
                for (const Task& t : bySec[s])
                    flops += 2.0 * t.ba->m.rows() * t.bb->m.rows() * t.ba->m.cols();
        if (gpu_dense_wanted(flops)) {
            GpuDenseBatch gb;
            std::vector<int> rid(g.sq.size(), -1);
            for (int s = 0; s < (int)g.sq.size(); ++s) {
                if (owner[s] != rank)
                    continue;
                const int dim = rhoB[s].rows();
                rid[s] = gb.out(static_cast<std::size_t>(dim) * dim);
                for (const Task& t : bySec[s]) {
                    const int La = t.ba->m.rows(), Lb = t.bb->m.rows(), K = t.ba->m.cols();
                    const int pr = g.pos[lay.flat(t.ba->r0, t.c1)], pc = g.pos[lay.flat(t.bb->r0, t.c1p)];
                    gb.gemm(gb.host(t.ba->m.data().data(), t.ba->m.data().size()),
                            false,
                            K,
                            gb.host(t.bb->m.data().data(), t.bb->m.data().size()),
                            true,
                            K,
                            La,
                            Lb,
                            K,
                            rid[s],
                            static_cast<long>(pr) * dim + pc,
                            dim,
                            1.0);
                }
            }
            gb.run();
            for (int s = 0; s < (int)g.sq.size(); ++s)
                if (rid[s] >= 0)
                    gb.download(rid[s], rhoB[s].data().data(), rhoB[s].data().size());
            if (gpu_dense_selfcheck()) {
                double ma = 0.0, mr = 0.0;
                for (int s = 0; s < (int)g.sq.size(); ++s) {
                    if (rid[s] < 0)
                        continue;
                    DenseMatrix ref(rhoB[s].rows(), rhoB[s].cols(), 0.0);
                    for (const Task& t : bySec[s]) {
                        const DenseMatrix P = matmul(t.ba->m, transpose(t.bb->m));
                        for (int a = 0; a < P.rows(); ++a)
                            for (int b = 0; b < P.cols(); ++b)
                                ref(g.pos[lay.flat(t.ba->r0 + a, t.c1)], g.pos[lay.flat(t.bb->r0 + b, t.c1p)]) +=
                                    P(a, b);
                    }
                    ma = std::max(ma, dense_maxabs(ref, rhoB[s]));
                    mr = std::max(mr, dense_maxref(ref));
                }
                gpu_dense_report("rho(sys)", ma, mr);
            }
        }
        else {
#pragma omp parallel for schedule(dynamic, 1)
            for (int s = 0; s < (int)g.sq.size(); ++s) {
                if (owner[s] != rank)
                    continue; // F3: build only this rank's sectors' ρ (eigh'd here too)
                for (const Task& t : bySec[s]) {
                    const DenseMatrix P = matmul(t.ba->m, transpose(t.bb->m)); // L_a × L_b
                    for (int a = 0; a < P.rows(); ++a)
                        for (int b = 0; b < P.cols(); ++b) {
                            const int row = lay.flat(t.ba->r0 + a, t.c1);
                            const int col = lay.flat(t.bb->r0 + b, t.c1p);
                            if (s != g.sec_of[col])
                                continue; // block-diagonal (always true)
                            rhoB[s](g.pos[row], g.pos[col]) += P(a, b);
                        }
                }
            }
        }
    }
    if (noise && noise->lambda > 0.0 && noise->secs) { // COLLECTIVE when active (rank-uniform λ)
        CProfScope _n("dec/noise");
        mix_noise_density(rhoB, psi, g, owner, lay, *noise);
    }
    return decimate_core(rhoB, g, qn, ML, /*sysSide=*/true, M, owner, dw);
}

BlockC decimate_env_bs(const DotBlockVec& psi,
                       int ML,
                       int MR,
                       const std::vector<SZ>& qn,
                       int M,
                       double* dw,
                       const NoiseSource* noise) {
    (void)ML;
    const DotLayout lay{n_dot_states(), MR, /*sysSide=*/false};
    const QnGroups g = group_by_qn(qn);                // over the dot-extended env basis
    const std::vector<int> owner = decimate_owners(g); // F3: sector→rank (all 0 at np=1)
    const int rank = qops_mpi().rank;
    std::vector<DenseMatrix> rhoB(g.sq.size());
    for (int s = 0; s < (int)g.sq.size(); ++s)
        rhoB[s] = DenseMatrix((int)g.idx[s].size(), (int)g.idx[s].size(), 0.0);
    // ρ_env((c2,r),(c2',r')) = Σ_{l,c1} Ψ Ψ, contracting the sys index — per-sector blocks.
    // Parallel ρ build, sector-grouped tasks (see decimate_sys_bs — bit-identical order).
    struct Task {
        const BlockVec::Blk *ba, *bb;
        int c2, c2p;
    };
    std::vector<std::vector<Task>> bySec(g.sq.size());
    {
        CProfScope _r("dec/rho");
        for (int c1 = 0; c1 < n_dot_states(); ++c1)
            for (int c2 = 0; c2 < n_dot_states(); ++c2)
                for (int c2p = 0; c2p < n_dot_states(); ++c2p) {
                    const BlockVec& A = psi.blk[dot_pair(c1, c2)];
                    const BlockVec& B = psi.blk[dot_pair(c1, c2p)];
                    for (const BlockVec::Blk& ba : A.blocks)
                        for (const BlockVec::Blk& bb : B.blocks) {
                            if (ba.r0 != bb.r0)
                                continue; // same L-block sector (contracted l)
                            bySec[g.sec_of[lay.flat(ba.c0, c2)]].push_back({&ba, &bb, c2, c2p});
                        }
                }
        // Device path (see decimate_sys_bs): rows c2·MR + c0 + a are consecutive sector positions.
        double flops = 0.0;
        for (int s = 0; s < (int)g.sq.size(); ++s)
            if (owner[s] == rank)
                for (const Task& t : bySec[s])
                    flops += 2.0 * t.ba->m.cols() * t.bb->m.cols() * t.ba->m.rows();
        if (gpu_dense_wanted(flops)) {
            GpuDenseBatch gb;
            std::vector<int> rid(g.sq.size(), -1);
            for (int s = 0; s < (int)g.sq.size(); ++s) {
                if (owner[s] != rank)
                    continue;
                const int dim = rhoB[s].rows();
                rid[s] = gb.out(static_cast<std::size_t>(dim) * dim);
                for (const Task& t : bySec[s]) {
                    const int Ra = t.ba->m.cols(), Rb = t.bb->m.cols(), K = t.ba->m.rows();
                    const int pr = g.pos[lay.flat(t.ba->c0, t.c2)], pc = g.pos[lay.flat(t.bb->c0, t.c2p)];
                    gb.gemm(gb.host(t.ba->m.data().data(), t.ba->m.data().size()),
                            true,
                            Ra,
                            gb.host(t.bb->m.data().data(), t.bb->m.data().size()),
                            false,
                            Rb,
                            Ra,
                            Rb,
                            K,
                            rid[s],
                            static_cast<long>(pr) * dim + pc,
                            dim,
                            1.0);
                }
            }
            gb.run();
            for (int s = 0; s < (int)g.sq.size(); ++s)
                if (rid[s] >= 0)
                    gb.download(rid[s], rhoB[s].data().data(), rhoB[s].data().size());
            if (gpu_dense_selfcheck()) {
                double ma = 0.0, mr = 0.0;
                for (int s = 0; s < (int)g.sq.size(); ++s) {
                    if (rid[s] < 0)
                        continue;
                    DenseMatrix ref(rhoB[s].rows(), rhoB[s].cols(), 0.0);
                    for (const Task& t : bySec[s]) {
                        const DenseMatrix P = matmul(transpose(t.ba->m), t.bb->m);
                        for (int a = 0; a < P.rows(); ++a)
                            for (int b = 0; b < P.cols(); ++b)
                                ref(g.pos[lay.flat(t.ba->c0 + a, t.c2)], g.pos[lay.flat(t.bb->c0 + b, t.c2p)]) +=
                                    P(a, b);
                    }
                    ma = std::max(ma, dense_maxabs(ref, rhoB[s]));
                    mr = std::max(mr, dense_maxref(ref));
                }
                gpu_dense_report("rho(env)", ma, mr);
            }
        }
        else {
#pragma omp parallel for schedule(dynamic, 1)
            for (int s = 0; s < (int)g.sq.size(); ++s) {
                if (owner[s] != rank)
                    continue; // F3: build only this rank's sectors' ρ
                for (const Task& t : bySec[s]) {
                    const DenseMatrix P = matmul(transpose(t.ba->m), t.bb->m); // R_a × R_b
                    for (int a = 0; a < P.rows(); ++a)
                        for (int b = 0; b < P.cols(); ++b) {
                            const int row = lay.flat(t.ba->c0 + a, t.c2);
                            const int col = lay.flat(t.bb->c0 + b, t.c2p);
                            if (s != g.sec_of[col])
                                continue;
                            rhoB[s](g.pos[row], g.pos[col]) += P(a, b);
                        }
                }
            }
        }
    }
    if (noise && noise->lambda > 0.0 && noise->secs) { // COLLECTIVE when active (rank-uniform λ)
        CProfScope _n("dec/noise");
        mix_noise_density(rhoB, psi, g, owner, lay, *noise);
    }
    return decimate_core(rhoB, g, qn, MR, /*sysSide=*/false, M, owner, dw);
}

// Multi-rank ownership of the prediction's 16 output dot-blocks: round-robin, so the assignment is
// rank-uniform and every block has exactly one producer. The prediction is a pure function of Ψ and
// the two truncation matrices, so every rank used to compute the SAME 16 blocks of M³-class GEMMs
// per bond — a cost that does not shrink with the rank count. Non-producers fill their blocks with
// zeros of the right shape (the structure must stay rank-uniform for the packed completion, and
// stage 2 reads the intermediate's dimensions), and one allreduce completes the result: adding zeros
// is exact, so the values are bit-identical to the replicated computation.
int predict_owner(int a, int b) {
    const int np = qops_mpi().size;
    return np <= 1 ? qops_mpi().rank : (dot_pair(a, b)) % np;
}

DotBlockVec predict_forward_bs(const DotBlockVec& psi, const BlockC& Csys, const BlockC& Cenv) {
    DotBlockVec out;
    if (Csys.empty() || Cenv.empty())
        return out; // lossless → caller falls back
    const int rank = qops_mpi().rank;
    bool needG[4] = {false, false, false, false}; // the c1' rows this rank produces
    for (int c1p = 0; c1p < n_dot_states(); ++c1p)
        for (int c2p = 0; c2p < n_dot_states(); ++c2p)
            if (predict_owner(c1p, c2p) == rank)
                needG[c1p] = true;

    // The two stages as ONE device batch when the work warrants it: stage 1 writes the G blocks
    // as device outputs, stage 2 reads them there (no round-trip), only σ comes down. Non-owned
    // blocks stay zero-shaped on the host exactly as in the host path.
    double flops = 0.0;
    for (int c1p = 0; c1p < n_dot_states(); ++c1p)
        for (int c1 = 0; c1 < n_dot_states(); ++c1) {
            const BlockSparseOp& S = Csys.slice[c1];
            const BlockVec& P = psi.blk[dot_pair(c1, c1p)];
            if (!needG[c1p])
                continue;
            for (int o = 0; o < S.nblocks(); ++o)
                for (const BlockVec::Blk& pb : P.blocks)
                    if (pb.r0 == Csys.blockSecs[S.bra[o]].start)
                        flops += 2.0 * S.blk[o].cols() * pb.m.cols() * S.blk[o].rows();
        }
    const bool dev = gpu_dense_wanted(flops * 2.0); // stage 2 is of the same order
    GpuDenseBatch gb;

    // Stage 1: G[c1'](Lnew, Rold) = Σ_{c1} Csys_c1ᵀ · Ψ[c1*4+c1'].  (contract the old sys sector)
    std::array<BMap, 4> G;
    std::array<std::map<std::pair<int, int>, int>, 4> Gid; // device-path: G block → batch output
    for (int c1p = 0; c1p < n_dot_states(); ++c1p)
        for (int c1 = 0; c1 < n_dot_states(); ++c1) {
            const BlockSparseOp& S = Csys.slice[c1];
            const BlockVec& P = psi.blk[dot_pair(c1, c1p)];
            for (int o = 0; o < S.nblocks(); ++o) {
                const int loStart = Csys.blockSecs[S.bra[o]].start; // old L sector
                const int lnStart = Csys.keptSecs[S.ket[o]].start;  // new (kept) L sector
                for (const BlockVec::Blk& pb : P.blocks)
                    if (pb.r0 == loStart) {
                        const int rows = S.blk[o].cols(), cols = pb.m.cols(), K = S.blk[o].rows();
                        if (!needG[c1p] || !dev) {
                            acc_block(G[c1p],
                                      {lnStart, pb.c0},
                                      needG[c1p] ? matmul(transpose(S.blk[o]), pb.m) : DenseMatrix(rows, cols, 0.0));
                            continue;
                        }
                        const std::pair<int, int> key{lnStart, pb.c0};
                        auto it = Gid[c1p].find(key);
                        if (it == Gid[c1p].end()) {
                            it = Gid[c1p].emplace(key, gb.out(static_cast<std::size_t>(rows) * cols)).first;
                            G[c1p].emplace(key, DenseMatrix(rows, cols, 0.0)); // shape holder
                        }
                        gb.gemm(gb.host(S.blk[o].data().data(), S.blk[o].data().size()),
                                true,
                                rows,
                                gb.host(pb.m.data().data(), pb.m.data().size()),
                                false,
                                cols,
                                rows,
                                cols,
                                K,
                                it->second,
                                0,
                                cols,
                                1.0);
                    }
            }
        }

    // Stage 2: σ[c1'*4+c2'](Lnew, Renew) = G[c1'] · Cenv_c2'ᵀ.  (expand the old env sector)
    struct OutRef {
        int c, key_r, key_c;
        int id;
    };
    std::vector<OutRef> outs;
    for (int c1p = 0; c1p < n_dot_states(); ++c1p)
        for (int c2p = 0; c2p < n_dot_states(); ++c2p) {
            const BlockSparseOp& E = Cenv.slice[c2p];
            const bool mine = predict_owner(c1p, c2p) == rank;
            BMap acc;
            std::map<std::pair<int, int>, int> aid;
            for (const auto& [key, Gm] : G[c1p])
                for (int o = 0; o < E.nblocks(); ++o) {
                    const int reStart = Cenv.blockSecs[E.bra[o]].start; // new env sector
                    const int roStart = Cenv.keptSecs[E.ket[o]].start;  // old env sector (kept)
                    if (roStart != key.second)
                        continue;
                    const int rows = Gm.rows(), cols = E.blk[o].rows(), K = E.blk[o].cols();
                    if (!mine || !dev) {
                        acc_block(acc,
                                  {key.first, reStart},
                                  mine ? matmul(Gm, transpose(E.blk[o])) : DenseMatrix(rows, cols, 0.0));
                        continue;
                    }
                    const std::pair<int, int> okey{key.first, reStart};
                    auto it = aid.find(okey);
                    if (it == aid.end()) {
                        it = aid.emplace(okey, gb.out(static_cast<std::size_t>(rows) * cols)).first;
                        acc.emplace(okey, DenseMatrix(rows, cols, 0.0));
                        outs.push_back({dot_pair(c1p, c2p), okey.first, okey.second, it->second});
                    }
                    gb.gemm(Gid[c1p].at(key),
                            false,
                            Gm.cols(),
                            gb.host(E.blk[o].data().data(), E.blk[o].data().size()),
                            true,
                            K,
                            rows,
                            cols,
                            K,
                            it->second,
                            0,
                            cols,
                            1.0);
                }
            for (auto& [key, m] : acc)
                out.blk[dot_pair(c1p, c2p)].blocks.push_back({key.first, key.second, std::move(m)});
        }
    if (dev && !outs.empty()) {
        gb.run();
        for (const OutRef& r : outs)
            for (BlockVec::Blk& b : out.blk[r.c].blocks)
                if (b.r0 == r.key_r && b.c0 == r.key_c) {
                    gb.download(r.id, b.m.data().data(), b.m.data().size());
                    break;
                }
        if (gpu_dense_selfcheck()) { // host recomputation of this rank's blocks (before the share)
            set_gpu_dense_mode(0);
            const DotBlockVec ref = predict_forward_bs(psi, Csys, Cenv);
            set_gpu_dense_mode(2);
            double ma = 0.0, mr = 0.0;
            for (const OutRef& r : outs)
                for (const BlockVec::Blk& b : out.blk[r.c].blocks)
                    if (b.r0 == r.key_r && b.c0 == r.key_c)
                        for (const BlockVec::Blk& rb : ref.blk[r.c].blocks)
                            if (rb.r0 == b.r0 && rb.c0 == b.c0) {
                                ma = std::max(ma, dense_maxabs(rb.m, b.m));
                                mr = std::max(mr, dense_maxref(rb.m));
                            }
            gpu_dense_report("predict(fwd)", ma, mr);
        }
    }
    if (qops_mpi().size > 1) {
        CProfScope _p("pred/share");
        allreduce_dbv_flat(out);
    }
    return out;
}

DotBlockVec predict_backward_bs(const DotBlockVec& psi, const BlockC& Csys, const BlockC& Cenv) {
    DotBlockVec out;
    if (Csys.empty() || Cenv.empty())
        return out;
    const int rank = qops_mpi().rank;
    bool needH[4] = {false, false, false, false}; // the c1 columns this rank produces
    for (int c1pp = 0; c1pp < n_dot_states(); ++c1pp)
        for (int c1 = 0; c1 < n_dot_states(); ++c1)
            if (predict_owner(c1pp, c1) == rank)
                needH[c1] = true;

    // Device batch (mirror of predict_forward_bs): stage 1 outputs H device-resident, stage 2
    // reads them there; only σ comes down.
    double flops = 0.0;
    for (int c1 = 0; c1 < n_dot_states(); ++c1)
        for (int c2 = 0; c2 < n_dot_states(); ++c2) {
            if (!needH[c1])
                continue;
            const BlockSparseOp& E = Cenv.slice[c2];
            const BlockVec& P = psi.blk[dot_pair(c1, c2)];
            for (const BlockVec::Blk& pb : P.blocks)
                for (int o = 0; o < E.nblocks(); ++o)
                    if (pb.c0 == Cenv.blockSecs[E.bra[o]].start)
                        flops += 2.0 * pb.m.rows() * E.blk[o].cols() * pb.m.cols();
        }
    const bool dev = gpu_dense_wanted(flops * 2.0);
    GpuDenseBatch gb;

    // Stage 1: H[c1](Lold, Rnew) = Σ_{c2} Ψ[c1*4+c2] · Cenv_c2.  (contract the old env sector)
    std::array<BMap, 4> H;
    std::array<std::map<std::pair<int, int>, int>, 4> Hid;
    for (int c1 = 0; c1 < n_dot_states(); ++c1)
        for (int c2 = 0; c2 < n_dot_states(); ++c2) {
            const BlockSparseOp& E = Cenv.slice[c2];
            const BlockVec& P = psi.blk[dot_pair(c1, c2)];
            for (const BlockVec::Blk& pb : P.blocks)
                for (int o = 0; o < E.nblocks(); ++o) {
                    const int roStart = Cenv.blockSecs[E.bra[o]].start; // old env sector
                    const int rnStart = Cenv.keptSecs[E.ket[o]].start;  // new (kept) env sector
                    if (pb.c0 != roStart)
                        continue;
                    const int rows = pb.m.rows(), cols = E.blk[o].cols(), K = pb.m.cols();
                    if (!needH[c1] || !dev) {
                        acc_block(H[c1],
                                  {pb.r0, rnStart},
                                  needH[c1] ? matmul(pb.m, E.blk[o]) : DenseMatrix(rows, cols, 0.0));
                        continue;
                    }
                    const std::pair<int, int> key{pb.r0, rnStart};
                    auto it = Hid[c1].find(key);
                    if (it == Hid[c1].end()) {
                        it = Hid[c1].emplace(key, gb.out(static_cast<std::size_t>(rows) * cols)).first;
                        H[c1].emplace(key, DenseMatrix(rows, cols, 0.0)); // shape holder
                    }
                    gb.gemm(gb.host(pb.m.data().data(), pb.m.data().size()),
                            false,
                            K,
                            gb.host(E.blk[o].data().data(), E.blk[o].data().size()),
                            false,
                            cols,
                            rows,
                            cols,
                            K,
                            it->second,
                            0,
                            cols,
                            1.0);
                }
        }

    // Stage 2: σ[c1''*4 + c1](Lnew, Rnew) = Csys_c1'' · H[c1].  (expand the old sys sector; the old
    // sys dot c1 becomes the new env dot c2'.)
    struct OutRef {
        int c, key_r, key_c;
        int id;
    };
    std::vector<OutRef> outs;
    for (int c1pp = 0; c1pp < n_dot_states(); ++c1pp)
        for (int c1 = 0; c1 < n_dot_states(); ++c1) {
            const BlockSparseOp& S = Csys.slice[c1pp];
            const bool mine = predict_owner(c1pp, c1) == rank;
            BMap acc;
            std::map<std::pair<int, int>, int> aid;
            for (const auto& [key, Hm] : H[c1])
                for (int o = 0; o < S.nblocks(); ++o) {
                    const int lnStart = Csys.blockSecs[S.bra[o]].start; // new sys sector
                    const int loStart = Csys.keptSecs[S.ket[o]].start;  // old sys sector (kept)
                    if (loStart != key.first)
                        continue;
                    const int rows = S.blk[o].rows(), cols = Hm.cols(), K = Hm.rows();
                    if (!mine || !dev) {
                        acc_block(acc,
                                  {lnStart, key.second},
                                  mine ? matmul(S.blk[o], Hm) : DenseMatrix(rows, cols, 0.0));
                        continue;
                    }
                    const std::pair<int, int> okey{lnStart, key.second};
                    auto it = aid.find(okey);
                    if (it == aid.end()) {
                        it = aid.emplace(okey, gb.out(static_cast<std::size_t>(rows) * cols)).first;
                        acc.emplace(okey, DenseMatrix(rows, cols, 0.0));
                        outs.push_back({dot_pair(c1pp, c1), okey.first, okey.second, it->second});
                    }
                    gb.gemm(gb.host(S.blk[o].data().data(), S.blk[o].data().size()),
                            false,
                            K,
                            Hid[c1].at(key),
                            false,
                            cols,
                            rows,
                            cols,
                            K,
                            it->second,
                            0,
                            cols,
                            1.0);
                }
            for (auto& [key, m] : acc)
                out.blk[dot_pair(c1pp, c1)].blocks.push_back({key.first, key.second, std::move(m)});
        }
    if (dev && !outs.empty()) {
        gb.run();
        for (const OutRef& r : outs)
            for (BlockVec::Blk& b : out.blk[r.c].blocks)
                if (b.r0 == r.key_r && b.c0 == r.key_c) {
                    gb.download(r.id, b.m.data().data(), b.m.data().size());
                    break;
                }
        if (gpu_dense_selfcheck()) { // host recomputation of this rank's blocks (before the share)
            set_gpu_dense_mode(0);
            const DotBlockVec ref = predict_backward_bs(psi, Csys, Cenv);
            set_gpu_dense_mode(2);
            double ma = 0.0, mr = 0.0;
            for (const OutRef& r : outs)
                for (const BlockVec::Blk& b : out.blk[r.c].blocks)
                    if (b.r0 == r.key_r && b.c0 == r.key_c)
                        for (const BlockVec::Blk& rb : ref.blk[r.c].blocks)
                            if (rb.r0 == b.r0 && rb.c0 == b.c0) {
                                ma = std::max(ma, dense_maxabs(rb.m, b.m));
                                mr = std::max(mr, dense_maxref(rb.m));
                            }
            gpu_dense_report("predict(bwd)", ma, mr);
        }
    }
    if (qops_mpi().size > 1) {
        CProfScope _p("pred/share");
        allreduce_dbv_flat(out);
    }
    return out;
}

} // namespace dmrg
