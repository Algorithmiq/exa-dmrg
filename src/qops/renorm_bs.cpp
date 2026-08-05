#include "qops/renorm_bs.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <utility>

#include "common/cprof.hpp"    // dec/rho|eigh|share|assemble — the decimate sub-splits
#include "common/linalg.hpp"  // eigh (per-sector density-matrix diagonalization)
#include "qops/config.hpp"     // qops_cfg().debug — [DEC] sector-coverage diagnostic
#include "qops/cuda_gemm.hpp"  // qops_nccl_available / gpu_allreduce_host_region — (ws,Vs) share
#include "qops/mpi.hpp"       // MPI: distribute the per-sector density build + eigh (F3)

namespace dmrg {

namespace {
using BMap = std::map<std::pair<int, int>, DenseMatrix>;  // (row-start, col-start) → dense block
void acc_block(BMap& M, std::pair<int, int> key, const DenseMatrix& P) {
    auto it = M.find(key);
    if (it == M.end()) { M.emplace(key, P); return; }
    auto& d = it->second.data();
    const auto& s = P.data();
    for (std::size_t n = 0; n < d.size(); ++n) d[n] += s[n];
}

// dense slice a of C: sys → C(l*4+a, m); env → C(a*blockDim+r, m). [blockDim × keptDim]
DenseMatrix dense_slice(const DenseMatrix& C, int a, int blockDim, bool sysSide) {
    DenseMatrix S(blockDim, C.cols(), 0.0);
    for (int x = 0; x < blockDim; ++x) {
        const int row = sysSide ? (x * 4 + a) : (a * blockDim + x);
        for (int m = 0; m < C.cols(); ++m) S(x, m) = C(row, m);
    }
    return S;
}
}  // namespace

BlockC blockc_from_dense(const DenseMatrix& C, const std::vector<SZ>& qn, int blockDim,
                         bool sysSide) {
    BlockC bc;
    bc.blockDim = blockDim;
    bc.keptDim = C.cols();
    bc.sysSide = sysSide;
    if (C.rows() == 0 || C.cols() == 0) return bc;  // lossless / empty

    // Old block-basis QN (the dot-|0> slice a=0): sys row l*4, env row r.
    std::vector<SZ> blockQN(blockDim);
    for (int x = 0; x < blockDim; ++x) blockQN[x] = sysSide ? qn[x * 4] : qn[x];
    // Kept-state QN = dominant (largest |·|) row of each column (== sector_vecs' sector-pure column).
    std::vector<SZ> keptQN(C.cols());
    for (int m = 0; m < C.cols(); ++m) {
        int best = 0;
        double bw = -1.0;
        for (int r = 0; r < C.rows(); ++r)
            if (std::fabs(C(r, m)) > bw) { bw = std::fabs(C(r, m)); best = r; }
        keptQN[m] = qn[best];
    }
    bc.blockSecs = sector_ranges(blockQN);
    bc.keptSecs = sector_ranges(keptQN);

    // Slice a couples block sector q to kept sector q + q_dot(a) → shift braS.q − ketS.q = −q_dot(a).
    for (int a = 0; a < 4; ++a)
        bc.slice[a] = to_blocksparse(dense_slice(C, a, blockDim, sysSide), bc.blockSecs,
                                     bc.keptSecs, {SZ{0, 0} - kSiteQN[a]});
    return bc;
}

DenseMatrix BlockC::to_dense() const {
    if (keptDim == 0) return DenseMatrix();
    DenseMatrix C(4 * blockDim, keptDim, 0.0);
    for (int a = 0; a < 4; ++a) {
        const DenseMatrix S = slice[a].to_dense(blockSecs, blockDim, keptSecs, keptDim);
        for (int x = 0; x < blockDim; ++x) {
            const int row = sysSide ? (x * 4 + a) : (a * blockDim + x);
            for (int m = 0; m < keptDim; ++m) C(row, m) = S(x, m);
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
            if (g.sq[k] == qn[i]) { s = k; break; }
        if (s < 0) { s = (int)g.sq.size(); g.sq.push_back(qn[i]); g.idx.emplace_back(); }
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
    if (np <= 1) return owner;
    std::vector<int> order(nsec);
    for (int s = 0; s < nsec; ++s) order[s] = s;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (g.idx[a].size() != g.idx[b].size()) return g.idx[a].size() > g.idx[b].size();
        return a < b;
    });
    std::vector<long long> load(np, 0);
    for (int s : order) {
        int best = 0;
        for (int r = 1; r < np; ++r)
            if (load[r] < load[best]) best = r;
        owner[s] = best;
        const long long d = static_cast<long long>(g.idx[s].size());
        load[best] += d * d * d;
    }
    return owner;
}

// Per-sector eigh of the (block-diagonal) ρ blocks → BlockC of the M largest-weight eigenvectors,
// assembled directly into the dot-slices (no dense C). Mirrors sector_vecs' keep/sort rule exactly.
BlockC decimate_core(std::vector<DenseMatrix>& rhoB, const QnGroups& g, const std::vector<SZ>& qn,
                     int blockDim, bool sysSide, int M, const std::vector<int>& owner,
                     double* dw) {
    const int n = static_cast<int>(qn.size());
    const int nsec = static_cast<int>(g.sq.size());
    const int rank = qops_mpi().rank, np = qops_mpi().size;
    struct Pick { double val; int sec, col; };
    std::vector<Pick> picks;
    std::vector<DenseMatrix> Vs(nsec);
    // Per-sector eigh, parallel over sectors: sectors are independent, each eigh runs
    // single-threaded (BLAS is pinned to 1 thread during sweeps) — deterministic per sector, and
    // picks are assembled sequentially below in the original (s, k) order → bit-identical.
    // MPI (F3): each rank eighs only its OWNED sectors (owner[]); the flat Allreduce below then
    // shares every sector's (ws, Vs) so the selection + assembly stay replicated and identical
    // (each sector computed by exactly one rank → no cross-rank eigenbasis ambiguity).
    std::vector<std::vector<double>> ws(nsec);
    { CProfScope _e("dec/eigh");
      // Two tiers (measured @BD=3000 np=4: dec/eigh 74 s ≈ ONE dominant sector — a d³ owner split
      // cannot divide a single dsyev, and BLAS is pinned to 1 thread): the LARGE sectors run
      // sequentially with the process's full thread count inside LAPACK, the many small ones keep
      // the sector-parallel loop over 1-thread eighs. Deterministic for a fixed thread count; the
      // 512 threshold is where threaded dsyev clearly beats the parallel-loop slot it would occupy.
      constexpr int kBigDim = 512;
      std::vector<int> small;
      blas_set_threads(omp_get_max_threads());
      for (int s = 0; s < nsec; ++s) {
          if (owner[s] != rank) continue;
          if (static_cast<int>(g.idx[s].size()) >= kBigDim) eigh(rhoB[s], ws[s], &Vs[s]);  // ascending
          else small.push_back(s);
      }
      blas_set_threads(1);
#pragma omp parallel for schedule(dynamic, 1)
      for (int k = 0; k < static_cast<int>(small.size()); ++k) {
          const int s = small[k];
          eigh(rhoB[s], ws[s], &Vs[s]);  // ascending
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
        } else {
            qops_allreduce_sum(wbuf.data(), wbuf.size());
            qops_allreduce_sum(vbuf.data(), vbuf.size());
        }
        for (int s = 0; s < nsec; ++s)
            if (owner[s] != rank) {  // fill the sectors this rank did not compute
                const int d = static_cast<int>(g.idx[s].size());
                ws[s].assign(wbuf.begin() + woff[s], wbuf.begin() + woff[s + 1]);
                Vs[s] = DenseMatrix(d, d, 0.0);
                std::copy(vbuf.begin() + voff[s], vbuf.begin() + voff[s + 1], Vs[s].data().begin());
            }
    }
    CProfScope _a("dec/assemble");  // replicated: selection + BlockC slices (to fn end)
    for (int s = 0; s < nsec; ++s)
        for (int k = 0; k < (int)ws[s].size(); ++k) picks.push_back({ws[s][k], s, k});
    std::sort(picks.begin(), picks.end(),
              [](const Pick& a, const Pick& b) { return a.val > b.val; });  // largest weight
    const int keep = std::min(M, n);
    if (dw) {
        // Discarded weight = the trace share NOT kept (all values replicated after the share
        // above, so every rank reports the identical number). Tiny negative eigenvalues are
        // ΨΨ† roundoff — clamp the ratio at 0.
        double tot = 0.0, kept_w = 0.0;
        for (int i = 0; i < static_cast<int>(picks.size()); ++i) {
            tot += picks[i].val;
            if (i < keep) kept_w += picks[i].val;
        }
        *dw = tot > 0.0 ? std::max(0.0, (tot - kept_w) / tot) : 0.0;
    }
    if (qops_cfg().debug && rank == 0) {
        // [DEC] sector-coverage diagnostic (companion of the [DBG] warm-up lines): per particle
        // number N, kept/total state counts and the ρ-weight share — shows when a truncation
        // drops whole N sectors (the low-M local-minimum trap).
        std::map<int, std::pair<int, double>> tot, kpt;  // N → (count, ρ-weight)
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
            std::fprintf(stderr, " N%d:%d/%d w=%.2e/%.2e", N, k.first, t.first, k.second,
                         t.second);
        }
        std::fprintf(stderr, "\n");
    }
    std::stable_sort(picks.begin(), picks.begin() + keep,
                     [](const Pick& a, const Pick& b) { return a.sec < b.sec; });  // sector-contiguous

    std::vector<SZ> keptQN(keep);
    std::vector<int> colSec(keep), colEig(keep);
    for (int c = 0; c < keep; ++c) {
        keptQN[c] = g.sq[picks[c].sec];
        colSec[c] = picks[c].sec;
        colEig[c] = picks[c].col;
    }
    std::vector<SZ> blockQN(blockDim);
    for (int x = 0; x < blockDim; ++x) blockQN[x] = qn[sysSide ? x * 4 : x];

    BlockC bc;
    bc.blockDim = blockDim;
    bc.keptDim = keep;
    bc.sysSide = sysSide;
    bc.blockSecs = sector_ranges(blockQN);
    bc.keptSecs = sector_ranges(keptQN);
    // Slice a couples block sector q to kept sector q + q_dot(a). Build each (block-sec, kept-sec)
    // block directly from the sector eigenvectors: row x → 4M-index (sys: (l)*4+a, env: a*M_b+r),
    // whose intra-sector position indexes V[sector]. No dense 4M×M_kept C ever exists.
    for (int a = 0; a < 4; ++a) {
        BlockSparseOp& sl = bc.slice[a];
        for (int ki = 0; ki < (int)bc.keptSecs.size(); ++ki) {
            const SecRange& ks = bc.keptSecs[ki];
            const int s = colSec[ks.start];  // qL-sector of this kept-sec (all its cols share it)
            for (int pi = 0; pi < (int)bc.blockSecs.size(); ++pi) {
                const SecRange& ps = bc.blockSecs[pi];
                if (!(ps.q + kSiteQN[a] == ks.q)) continue;  // QN selection (= to_blocksparse rule)
                DenseMatrix blk(ps.len, ks.len, 0.0);
                for (int x = 0; x < ps.len; ++x) {
                    const int i4 = sysSide ? (ps.start + x) * 4 + a : a * blockDim + (ps.start + x);
                    if (g.sec_of[i4] != s) continue;  // defensive (QN match ⇒ always in sector s)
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
}  // namespace

BlockC decimate_sys_bs(const DotBlockVec& psi, int ML, int MR, const std::vector<SZ>& qn, int M,
                       double* dw) {
    (void)MR;
    const QnGroups g = group_by_qn(qn);  // over the 4*ML dot-extended sys basis
    const std::vector<int> owner = decimate_owners(g);  // F3: sector→rank (all 0 at np=1)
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
    struct Task { const BlockVec::Blk *ba, *bb; int c1, c1p; };
    std::vector<std::vector<Task>> bySec(g.sq.size());
    { CProfScope _r("dec/rho");
      for (int c2 = 0; c2 < 4; ++c2)
          for (int c1 = 0; c1 < 4; ++c1)
              for (int c1p = 0; c1p < 4; ++c1p) {
                  const BlockVec& A = psi.blk[c1 * 4 + c2];
                  const BlockVec& B = psi.blk[c1p * 4 + c2];
                  for (const BlockVec::Blk& ba : A.blocks)
                      for (const BlockVec::Blk& bb : B.blocks) {
                          if (ba.c0 != bb.c0) continue;  // same R-block sector (contracted r)
                          bySec[g.sec_of[ba.r0 * 4 + c1]].push_back({&ba, &bb, c1, c1p});
                      }
              }
#pragma omp parallel for schedule(dynamic, 1)
      for (int s = 0; s < (int)g.sq.size(); ++s) {
          if (owner[s] != rank) continue;  // F3: build only this rank's sectors' ρ (eigh'd here too)
          for (const Task& t : bySec[s]) {
              const DenseMatrix P = matmul(t.ba->m, transpose(t.bb->m));  // L_a × L_b
              for (int a = 0; a < P.rows(); ++a)
                  for (int b = 0; b < P.cols(); ++b) {
                      const int row = (t.ba->r0 + a) * 4 + t.c1;
                      const int col = (t.bb->r0 + b) * 4 + t.c1p;
                      if (s != g.sec_of[col]) continue;  // block-diagonal (always true)
                      rhoB[s](g.pos[row], g.pos[col]) += P(a, b);
                  }
          }
      }
    }
    return decimate_core(rhoB, g, qn, ML, /*sysSide=*/true, M, owner, dw);
}

BlockC decimate_env_bs(const DotBlockVec& psi, int ML, int MR, const std::vector<SZ>& qn, int M,
                       double* dw) {
    (void)ML;
    const QnGroups g = group_by_qn(qn);  // over the 4*MR dot-extended env basis
    const std::vector<int> owner = decimate_owners(g);  // F3: sector→rank (all 0 at np=1)
    const int rank = qops_mpi().rank;
    std::vector<DenseMatrix> rhoB(g.sq.size());
    for (int s = 0; s < (int)g.sq.size(); ++s)
        rhoB[s] = DenseMatrix((int)g.idx[s].size(), (int)g.idx[s].size(), 0.0);
    // ρ_env((c2,r),(c2',r')) = Σ_{l,c1} Ψ Ψ, contracting the sys index — per-sector blocks.
    // Parallel ρ build, sector-grouped tasks (see decimate_sys_bs — bit-identical order).
    struct Task { const BlockVec::Blk *ba, *bb; int c2, c2p; };
    std::vector<std::vector<Task>> bySec(g.sq.size());
    { CProfScope _r("dec/rho");
      for (int c1 = 0; c1 < 4; ++c1)
          for (int c2 = 0; c2 < 4; ++c2)
              for (int c2p = 0; c2p < 4; ++c2p) {
                  const BlockVec& A = psi.blk[c1 * 4 + c2];
                  const BlockVec& B = psi.blk[c1 * 4 + c2p];
                  for (const BlockVec::Blk& ba : A.blocks)
                      for (const BlockVec::Blk& bb : B.blocks) {
                          if (ba.r0 != bb.r0) continue;  // same L-block sector (contracted l)
                          bySec[g.sec_of[c2 * MR + ba.c0]].push_back({&ba, &bb, c2, c2p});
                      }
              }
#pragma omp parallel for schedule(dynamic, 1)
      for (int s = 0; s < (int)g.sq.size(); ++s) {
          if (owner[s] != rank) continue;  // F3: build only this rank's sectors' ρ
          for (const Task& t : bySec[s]) {
              const DenseMatrix P = matmul(transpose(t.ba->m), t.bb->m);  // R_a × R_b
              for (int a = 0; a < P.rows(); ++a)
                  for (int b = 0; b < P.cols(); ++b) {
                      const int row = t.c2 * MR + t.ba->c0 + a;
                      const int col = t.c2p * MR + t.bb->c0 + b;
                      if (s != g.sec_of[col]) continue;
                      rhoB[s](g.pos[row], g.pos[col]) += P(a, b);
                  }
          }
      }
    }
    return decimate_core(rhoB, g, qn, MR, /*sysSide=*/false, M, owner, dw);
}

DotBlockVec predict_forward_bs(const DotBlockVec& psi, const BlockC& Csys, const BlockC& Cenv) {
    DotBlockVec out;
    if (Csys.empty() || Cenv.empty()) return out;  // lossless → caller falls back

    // Stage 1: G[c1'](Lnew, Rold) = Σ_{c1} Csys_c1ᵀ · Ψ[c1*4+c1'].  (contract the old sys sector)
    std::array<BMap, 4> G;
    for (int c1p = 0; c1p < 4; ++c1p)
        for (int c1 = 0; c1 < 4; ++c1) {
            const BlockSparseOp& S = Csys.slice[c1];
            const BlockVec& P = psi.blk[c1 * 4 + c1p];
            for (int o = 0; o < S.nblocks(); ++o) {
                const int loStart = Csys.blockSecs[S.bra[o]].start;  // old L sector
                const int lnStart = Csys.keptSecs[S.ket[o]].start;   // new (kept) L sector
                for (const BlockVec::Blk& pb : P.blocks)
                    if (pb.r0 == loStart)
                        acc_block(G[c1p], {lnStart, pb.c0}, matmul(transpose(S.blk[o]), pb.m));
            }
        }

    // Stage 2: σ[c1'*4+c2'](Lnew, Renew) = G[c1'] · Cenv_c2'ᵀ.  (expand the old env sector)
    for (int c1p = 0; c1p < 4; ++c1p)
        for (int c2p = 0; c2p < 4; ++c2p) {
            const BlockSparseOp& E = Cenv.slice[c2p];
            BMap acc;
            for (const auto& [key, Gm] : G[c1p])
                for (int o = 0; o < E.nblocks(); ++o) {
                    const int reStart = Cenv.blockSecs[E.bra[o]].start;  // new env sector
                    const int roStart = Cenv.keptSecs[E.ket[o]].start;   // old env sector (kept)
                    if (roStart == key.second)
                        acc_block(acc, {key.first, reStart}, matmul(Gm, transpose(E.blk[o])));
                }
            for (auto& [key, m] : acc)
                out.blk[c1p * 4 + c2p].blocks.push_back({key.first, key.second, std::move(m)});
        }
    return out;
}

DotBlockVec predict_backward_bs(const DotBlockVec& psi, const BlockC& Csys, const BlockC& Cenv) {
    DotBlockVec out;
    if (Csys.empty() || Cenv.empty()) return out;

    // Stage 1: H[c1](Lold, Rnew) = Σ_{c2} Ψ[c1*4+c2] · Cenv_c2.  (contract the old env sector)
    std::array<BMap, 4> H;
    for (int c1 = 0; c1 < 4; ++c1)
        for (int c2 = 0; c2 < 4; ++c2) {
            const BlockSparseOp& E = Cenv.slice[c2];
            const BlockVec& P = psi.blk[c1 * 4 + c2];
            for (const BlockVec::Blk& pb : P.blocks)
                for (int o = 0; o < E.nblocks(); ++o) {
                    const int roStart = Cenv.blockSecs[E.bra[o]].start;  // old env sector
                    const int rnStart = Cenv.keptSecs[E.ket[o]].start;   // new (kept) env sector
                    if (pb.c0 == roStart)
                        acc_block(H[c1], {pb.r0, rnStart}, matmul(pb.m, E.blk[o]));
                }
        }

    // Stage 2: σ[c1''*4 + c1](Lnew, Rnew) = Csys_c1'' · H[c1].  (expand the old sys sector; the old
    // sys dot c1 becomes the new env dot c2'.)
    for (int c1pp = 0; c1pp < 4; ++c1pp)
        for (int c1 = 0; c1 < 4; ++c1) {
            const BlockSparseOp& S = Csys.slice[c1pp];
            BMap acc;
            for (const auto& [key, Hm] : H[c1])
                for (int o = 0; o < S.nblocks(); ++o) {
                    const int lnStart = Csys.blockSecs[S.bra[o]].start;  // new sys sector
                    const int loStart = Csys.keptSecs[S.ket[o]].start;   // old sys sector (kept)
                    if (loStart == key.first)
                        acc_block(acc, {lnStart, key.second}, matmul(S.blk[o], Hm));
                }
            for (auto& [key, m] : acc)
                out.blk[c1pp * 4 + c1].blocks.push_back({key.first, key.second, std::move(m)});
        }
    return out;
}

}  // namespace dmrg
