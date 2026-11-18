#include "compop/sweep/sweep_su2.hpp"
#include "compop/backend/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>

#include "compop/api/session.hpp" // SessionState — the retained state the session hands in
#include "compop/backend/gpu_runtime.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/executor.hpp" // gpu_bs_*_peak_bytes — the device peaks of the summary
#include "compop/matvec/plan_su2.hpp"
#include "compop/measure/observable.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/solver/davidson_host.hpp"
#include "compop/state/uncouple_su2.hpp"
#include "compop/store/block_pager.hpp"
#include "compop/sweep/solver_internal.hpp"
#include "compop/sweep/sweep_prof.hpp" // renorm_doubles — the store sizes of the summary
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/rssmark.hpp"

namespace compop {
namespace {

std::vector<double> flat(const DotBlockVec& v) {
    std::vector<double> out;
    for (const BlockVec& bv : v.blk)
        for (const BlockVec::Blk& b : bv.blocks)
            out.insert(out.end(), b.m.data().begin(), b.m.data().end());
    return out;
}

void unflat(DotBlockVec& v, const std::vector<double>& x) {
    std::size_t k = 0;
    for (BlockVec& bv : v.blk)
        for (BlockVec::Blk& b : bv.blocks)
            for (double& e : b.m.data())
                e = x[k++];
}

// The lowest eigenpair of the bond Hamiltonian by dense assembly (σ of every unit vector).
double ground(const SU2Heff& h, DotBlockVec& psi, const Distribution& dist) {
    psi = canonical_psi_su2(h);
    const int dim = static_cast<int>(flat(psi).size());
    if (dim == 0)
        throw std::runtime_error("run_dmrg_su2: the target sector is empty at this bond");
    DenseMatrix H(dim, dim, 0.0);
    std::vector<double> e(static_cast<std::size_t>(dim), 0.0);
    for (int k = 0; k < dim; ++k) {
        std::fill(e.begin(), e.end(), 0.0);
        e[static_cast<std::size_t>(k)] = 1.0;
        unflat(psi, e);
        DotBlockVec sig = apply_su2(h, psi, dist);
        allreduce_dbv(sig, dist);
        const std::vector<double> col = flat(sig);
        for (int r = 0; r < dim; ++r)
            H(r, k) = col[static_cast<std::size_t>(r)];
    }
    std::vector<double> w(static_cast<std::size_t>(dim));
    DenseMatrix V;
    eigh(H, w, &V);
    int best = 0;
    for (int i = 1; i < dim; ++i)
        if (w[static_cast<std::size_t>(i)] < w[static_cast<std::size_t>(best)])
            best = i;
    for (int r = 0; r < dim; ++r)
        e[static_cast<std::size_t>(r)] = V(r, best);
    unflat(psi, e);
    return w[static_cast<std::size_t>(best)];
}

// The reduced density matrix of one side over the coupled entries, per coupled sector (its rows are
// multiplets: ρ^red = Σ c cᵀ, no multiplicity weights), diagonalized per sector; the M largest
// eigenvalues over all sectors are kept. Returns the isometry as a BlockC over the dot-extended
// coupled basis (sector-pure columns, the lossless identity's shape).
BlockC decimate_su2(const DotBlockVec& psi,
                    const CoupledBasis& cb,
                    const std::vector<SecRange>& blockSecs,
                    bool sysSide,
                    int M,
                    double* discarded) {
    // kept-side coupled sectors (label order) and the entry → (sector, offset) map
    const BlockC I = blockc_identity_su2(cb, blockSecs);
    std::map<int, std::pair<int, int>> where; // entry start → (kept sector, offset)
    for (int s = 0; s < static_cast<int>(I.keptSecs.size()); ++s)
        for (const CoupledEntry& en : cb.e)
            if (en.q == I.keptSecs[static_cast<std::size_t>(s)].q)
                where[en.start] = {s, en.start - I.keptSecs[static_cast<std::size_t>(s)].start};
    std::vector<DenseMatrix> rho;
    for (const SecRange& ks : I.keptSecs)
        rho.emplace_back(ks.len, ks.len, 0.0);
    // ρ_sys(e, e') = Σ_{env} Ψ(e, env) Ψ(e', env)ᵀ over blocks sharing the env entry (and the
    // kept sector); ρ_env likewise over the sys entry.
    std::vector<const BlockVec::Blk*> blocks;
    for (const BlockVec& bv : psi.blk)
        for (const BlockVec::Blk& b : bv.blocks)
            blocks.push_back(&b);
    for (const BlockVec::Blk* a : blocks)
        for (const BlockVec::Blk* b : blocks) {
            const int ka = sysSide ? a->r0 : a->c0, kb = sysSide ? b->r0 : b->c0; // kept-side entries
            const int oa = sysSide ? a->c0 : a->r0, ob = sysSide ? b->c0 : b->r0; // contracted entries
            if (oa != ob)
                continue;
            const auto [sa, offa] = where.at(ka);
            const auto [sb, offb] = where.at(kb);
            if (sa != sb)
                continue;
            const DenseMatrix P = sysSide ? matmul(a->m, transpose(b->m)) : matmul(transpose(a->m), b->m);
            for (int r = 0; r < P.rows(); ++r)
                for (int c = 0; c < P.cols(); ++c)
                    rho[static_cast<std::size_t>(sa)](offa + r, offb + c) += P(r, c);
        }
    // eigendecomposition per sector, global selection of the M largest multiplet weights
    struct Pick {
        double lam;
        int sec, col;
    };
    std::vector<Pick> picks;
    std::vector<DenseMatrix> vecs(rho.size());
    double total = 0.0;
    for (int s = 0; s < static_cast<int>(rho.size()); ++s) {
        std::vector<double> w(static_cast<std::size_t>(rho[static_cast<std::size_t>(s)].rows()));
        eigh(rho[static_cast<std::size_t>(s)], w, &vecs[static_cast<std::size_t>(s)]);
        for (int c = 0; c < static_cast<int>(w.size()); ++c) {
            picks.push_back({w[static_cast<std::size_t>(c)], s, c});
            total += w[static_cast<std::size_t>(c)];
        }
    }
    std::stable_sort(picks.begin(), picks.end(), [](const Pick& x, const Pick& y) { return x.lam > y.lam; });
    const int keep = std::min<int>(M, static_cast<int>(picks.size()));
    double kept_w = 0.0;
    std::vector<std::vector<int>> cols(rho.size());
    for (int i = 0; i < keep; ++i) {
        kept_w += picks[static_cast<std::size_t>(i)].lam;
        cols[static_cast<std::size_t>(picks[static_cast<std::size_t>(i)].sec)].push_back(
            picks[static_cast<std::size_t>(i)].col);
    }
    if (discarded)
        *discarded = total > 0.0 ? std::max(0.0, 1.0 - kept_w / total) : 0.0;
    // the isometry: per kept sector the selected eigenvectors; entries' rows of it per slice block
    BlockC C = I;
    C.keptSecs.clear();
    int start = 0;
    std::vector<int> newsec(rho.size(), -1);
    for (int s = 0; s < static_cast<int>(rho.size()); ++s) {
        if (cols[static_cast<std::size_t>(s)].empty())
            continue;
        std::sort(cols[static_cast<std::size_t>(s)].begin(), cols[static_cast<std::size_t>(s)].end());
        newsec[static_cast<std::size_t>(s)] = static_cast<int>(C.keptSecs.size());
        C.keptSecs.push_back(SecRange{I.keptSecs[static_cast<std::size_t>(s)].q,
                                      start,
                                      static_cast<int>(cols[static_cast<std::size_t>(s)].size())});
        start += static_cast<int>(cols[static_cast<std::size_t>(s)].size());
    }
    C.keptDim = start;
    for (int a = 0; a < n_dot_states(); ++a) {
        BlockSparseOp& sl = C.slice[static_cast<std::size_t>(a)];
        BlockSparseOp out;
        for (int b = 0; b < sl.nblocks(); ++b) {
            const int s = sl.ket[static_cast<std::size_t>(b)];
            if (newsec[static_cast<std::size_t>(s)] < 0)
                continue;
            const DenseMatrix& e = sl.blk[static_cast<std::size_t>(b)]; // the identity's entry rows
            int off = -1;
            for (int c = 0; c < e.cols() && off < 0; ++c)
                if (e(0, c) == 1.0)
                    off = c;
            const std::vector<int>& cs = cols[static_cast<std::size_t>(s)];
            DenseMatrix m(e.rows(), static_cast<int>(cs.size()), 0.0);
            for (int r = 0; r < e.rows(); ++r)
                for (int c = 0; c < static_cast<int>(cs.size()); ++c)
                    m(r, c) = vecs[static_cast<std::size_t>(s)](off + r, cs[static_cast<std::size_t>(c)]);
            out.bra.push_back(sl.bra[static_cast<std::size_t>(b)]);
            out.ket.push_back(newsec[static_cast<std::size_t>(s)]);
            out.blk.push_back(std::move(m));
        }
        sl = std::move(out);
    }
    return C;
}

std::vector<int> externals_of(int K, const std::vector<int>& inside) {
    std::vector<int> out;
    for (int o = 0; o < K; ++o)
        if (std::find(inside.begin(), inside.end(), o) == inside.end())
            out.push_back(o);
    return out;
}

// Entry lookup by flat start offset, and the kept-sector index of a label.
struct Entries {
    std::map<int, int> by_start;
    explicit Entries(const CoupledBasis& cb) {
        for (int i = 0; i < static_cast<int>(cb.e.size()); ++i)
            by_start[cb.e[static_cast<std::size_t>(i)].start] = i;
    }
    const CoupledEntry& at(const CoupledBasis& cb, int start) const {
        return cb.e[static_cast<std::size_t>(by_start.at(start))];
    }
};

int sector_of(const std::vector<SecRange>& secs, const SZ& q) {
    for (int s = 0; s < static_cast<int>(secs.size()); ++s)
        if (secs[static_cast<std::size_t>(s)].q == q)
            return s;
    return -1;
}

// The kept-sector block of a BlockC for (block sector, dot) → kept sector, or nullptr.
const DenseMatrix* cblock(const BlockC& C, int dot, int bsec, int ksec) {
    const BlockSparseOp& sl = C.slice[static_cast<std::size_t>(dot)];
    for (int b = 0; b < sl.nblocks(); ++b)
        if (sl.bra[static_cast<std::size_t>(b)] == bsec && sl.ket[static_cast<std::size_t>(b)] == ksec)
            return &sl.blk[static_cast<std::size_t>(b)];
    return nullptr;
}

// A block Hamiltonian's dense matrix over the block's multiplets (block-diagonal in the sectors).
DenseMatrix dense_h(const RenormBlock& Y) {
    return Y.H.to_dense(Y.secs, Y.dim(), Y.secs, Y.dim());
}

// A sector-pure dense isometry over the lossless coupled basis (rows = the identity isometry's
// multiplets, columns sector-contiguous) as a BlockC over the coupled entries.
BlockC blockc_from_columns(const BlockC& I, const DenseMatrix& Cd, const std::vector<SZ>& qn) {
    BlockC C = I;
    C.keptSecs.clear();
    // kept sectors from the columns' labels (the dominant row's label, columns are sector-pure)
    std::vector<int> col_sec; // column → old kept sector index (I.keptSecs)
    for (int c = 0; c < Cd.cols(); ++c) {
        int best = 0;
        for (int r = 1; r < Cd.rows(); ++r)
            if (std::fabs(Cd(r, c)) > std::fabs(Cd(best, c)))
                best = r;
        col_sec.push_back(sector_of(I.keptSecs, qn[static_cast<std::size_t>(best)]));
    }
    std::vector<std::vector<int>> cols(I.keptSecs.size());
    for (int c = 0; c < Cd.cols(); ++c)
        cols[static_cast<std::size_t>(col_sec[static_cast<std::size_t>(c)])].push_back(c);
    std::vector<int> newsec(I.keptSecs.size(), -1);
    int start = 0;
    for (int s = 0; s < static_cast<int>(I.keptSecs.size()); ++s) {
        if (cols[static_cast<std::size_t>(s)].empty())
            continue;
        newsec[static_cast<std::size_t>(s)] = static_cast<int>(C.keptSecs.size());
        C.keptSecs.push_back(SecRange{I.keptSecs[static_cast<std::size_t>(s)].q,
                                      start,
                                      static_cast<int>(cols[static_cast<std::size_t>(s)].size())});
        start += static_cast<int>(cols[static_cast<std::size_t>(s)].size());
    }
    C.keptDim = start;
    for (int a = 0; a < n_dot_states(); ++a) {
        BlockSparseOp& sl = C.slice[static_cast<std::size_t>(a)];
        BlockSparseOp out;
        for (int b = 0; b < sl.nblocks(); ++b) {
            const int s = sl.ket[static_cast<std::size_t>(b)];
            if (newsec[static_cast<std::size_t>(s)] < 0)
                continue;
            const DenseMatrix& e = sl.blk[static_cast<std::size_t>(b)]; // the identity's entry rows
            int off = -1;
            for (int c = 0; c < e.cols() && off < 0; ++c)
                if (e(0, c) == 1.0)
                    off = c;
            const int row0 = I.keptSecs[static_cast<std::size_t>(s)].start + off;
            const std::vector<int>& cs = cols[static_cast<std::size_t>(s)];
            DenseMatrix m(e.rows(), static_cast<int>(cs.size()), 0.0);
            for (int r = 0; r < e.rows(); ++r)
                for (int c = 0; c < static_cast<int>(cs.size()); ++c)
                    m(r, c) = Cd(row0 + r, cs[static_cast<std::size_t>(c)]);
            out.bra.push_back(sl.bra[static_cast<std::size_t>(b)]);
            out.ket.push_back(newsec[static_cast<std::size_t>(s)]);
            out.blk.push_back(std::move(m));
        }
        sl = std::move(out);
    }
    return C;
}

int states_of(const RenormBlock& X) {
    int n = 0;
    for (const SecRange& s : X.secs)
        n += s.len * mult(s.q);
    return n;
}

// The phases of the resource summary: cprof buckets, indented where they nest in the one above.
struct SummaryPhase {
    const char* label;
    const char* bucket;
};
constexpr SummaryPhase kSummaryPhases[] = {
    {"warm-up", "su2/warmup"},
    {"build_heff", "su2/build_heff"},
    {"solve", "su2/solve"},
    {"  plan", "su2/solve/plan"},
    {"  upload+form", "su2/solve/upload+form"},
    {"  davidson", "su2/solve/davidson"},
    {"  davidson (host)", "su2/solve/davidson-host"},
    {"decimate+grow", "su2/decimate+grow"},
    {"  grow recipe", "su2/grow/recipe"},
    {"  grow device", "su2/grow/device"},
    {"  grow host", "su2/grow/host"},
    {"predict", "su2/predict"},
    {"measure", "su2/uncouple+measure"},
};
constexpr int kNumSummaryPhases = static_cast<int>(sizeof(kSummaryPhases) / sizeof(kSummaryPhases[0]));

// The stores of the largest bond of a section: the two blocks the bond read, per family.
struct BondStores {
    RbB L, R;
    std::size_t total() const { return L.total() + R.total(); }
};

// A section's resource accounting (the warm-up, a sweep, the measurement pass): opened with the
// section, fed every bond's blocks, closed by the summary.
struct SectionMeter {
    double t0 = 0.0;
    double phase0[kNumSummaryPhases] = {};
    BondStores peak;
    void open() {
        rss_reset();
        t0 = cprof_now();
        for (int i = 0; i < kNumSummaryPhases; ++i)
            phase0[i] = cprof_get(kSummaryPhases[i].bucket);
        peak = BondStores();
    }
    void bond(const RenormBlock& L, const RenormBlock& R) {
        BondStores b{renorm_doubles(L), renorm_doubles(R)};
        if (b.total() > peak.total())
            peak = b;
    }
    // Collective: every rank contributes its peaks, rank 0 prints.
    void summary(const char* label) const {
        const auto& mpi = compop_mpi();
        const double mb = 1.0 / 1048576.0, d2mb = 8.0 * mb;
        const RbB& L = peak.L;
        const RbB& R = peak.R;
        constexpr int kLoc = 12;
        const double loc[kLoc] = {rss_peak_mb(),
                                  rss_vmhwm_mb(),
                                  gpu_bs_op_peak_bytes() * mb,
                                  gpu_bs_vram_peak_bytes() * mb,
                                  L.total() * d2mb,
                                  R.total() * d2mb,
                                  (L.cd + R.cd) * d2mb,
                                  (L.A + R.A) * d2mb,
                                  (L.B + R.B) * d2mb,
                                  (L.P + R.P + L.Q + R.Q) * d2mb,
                                  (L.S + R.S) * d2mb,
                                  (L.H + R.H) * d2mb};
        std::vector<double> all(static_cast<std::size_t>(kLoc) * mpi.size);
        compop_gather_double(loc, kLoc, all.data());
        if (mpi.rank != 0)
            return;
        std::fprintf(stderr, "\n################## SU(2) %s summary ##################\n", label);
        for (int r = 0; r < mpi.size; ++r) {
            const double* a = &all[static_cast<std::size_t>(kLoc) * r];
            std::fprintf(stderr,
                         "  Rank %d: Host RAM peak %.0f MB · VmHWM %.0f MB   device op-pool peak %.0f MB · "
                         "total peak %.0f MB\n",
                         r,
                         a[0],
                         a[1],
                         a[2],
                         a[3]);
        }
        const RssPeaks ph = rss_phase_peaks_sweep();
        if (!ph.empty()) {
            std::string line;
            char buf[160];
            for (std::size_t i = 0; i < ph.size() && i < 6; ++i) {
                std::snprintf(buf, sizeof buf, "%s%s %.0f MB", i ? " · " : "", ph[i].first.c_str(), ph[i].second);
                line += buf;
            }
            std::fprintf(stderr, "  Host RAM peak by phase (rank 0): %s\n", line.c_str());
        }
        std::fprintf(stderr,
                     "  Block stores (largest bond, rank 0): L %.0f MB + R %.0f MB = cre/des %.0f · A %.0f · "
                     "B %.0f · P/Q %.0f · S %.0f · H %.0f MB\n",
                     all[4],
                     all[5],
                     all[6],
                     all[7],
                     all[8],
                     all[9],
                     all[10],
                     all[11]);
        std::fprintf(stderr, "  Timings (wall %.1f s)\n", cprof_now() - t0);
        for (int i = 0; i < kNumSummaryPhases; ++i) {
            const double d = cprof_get(kSummaryPhases[i].bucket) - phase0[i];
            if (d >= 0.05)
                std::fprintf(stderr, "    %-22s %8.1f s\n", kSummaryPhases[i].label, d);
        }
        std::fflush(stderr);
    }
};
} // namespace

DotBlockVec predict_forward_su2(const DotBlockVec& psi,
                                const SU2Heff& cur,
                                const BlockC& Csys,
                                const BlockC& Cenv_next,
                                const SU2Heff& next) {
    // Ψ(e1 = (l, c1, S_sys), e2 = (c2, r, S_env)) → the new bond's Ψ'(e1' = (l', c2, S_sys'),
    // e2' = (c2', r', S_R)):  l' = the kept sector of e1 (C_sys inside S_sys), r = the old R
    // block's sector, which the next env isometry expands into (c2', r') inside S_R = q_r, and the
    // dot c2 changes sides:  F3(S_sys, s_c2, S_sys', S_R, S, S_env).
    const Entries iL(cur.cbL), iR(cur.cbR);
    DotBlockVec out = canonical_psi_su2(next);
    std::map<std::pair<int, int>, DenseMatrix*> dst;
    for (BlockVec& bv : out.blk)
        for (BlockVec::Blk& b : bv.blocks)
            dst[{b.r0, b.c0}] = &b.m;
    for (const BlockVec& bv : psi.blk)
        for (const BlockVec::Blk& pb : bv.blocks) {
            const CoupledEntry& e1 = iL.at(cur.cbL, pb.r0);
            const CoupledEntry& e2 = iR.at(cur.cbR, pb.c0);
            const int ks = sector_of(Csys.keptSecs, e1.q); // the new L sector carries S_sys
            const DenseMatrix* Cs = ks >= 0 ? cblock(Csys, e1.dot, e1.bsec, ks) : nullptr;
            if (!Cs)
                continue;
            const DenseMatrix G = matmul(transpose(*Cs), pb.m);            // (l' × r)
            const SZ& qR = cur.Rsecs[static_cast<std::size_t>(e2.bsec)].q; // S_R
            // the old R sector, in the next env's coupled basis: entries (c2', r') with label q_R
            for (const CoupledEntry& o2 : next.cbR.e) {
                if (!(o2.q == qR))
                    continue;
                const int ksR = sector_of(Cenv_next.keptSecs, qR);
                const DenseMatrix* Ce = ksR >= 0 ? cblock(Cenv_next, o2.dot, o2.bsec, ksR) : nullptr;
                if (!Ce)
                    continue;
                // Ce: (old R sector r' rows? no — Cenv_next maps (r' block sector, c2') → kept sector S_R):
                // its block is (len(r') × len(kept S_R)); the kept S_R multiplets are the old R sector r.
                const DenseMatrix Hm = matmul(G, transpose(*Ce)); // (l' × r')
                for (const CoupledEntry& o1 : next.cbL.e) {
                    if (o1.bsec != ks || o1.dot != e2.dot)
                        continue;
                    const double f =
                        f3(e1.q.two_sz, dot_qn(e2.dot).two_sz, o1.q.two_sz, qR.two_sz, cur.target.two_sz, e2.q.two_sz);
                    if (f == 0.0)
                        continue;
                    auto it = dst.find({o1.start, o2.start});
                    if (it == dst.end())
                        continue;
                    for (std::size_t k = 0; k < Hm.data().size(); ++k)
                        it->second->data()[k] += f * Hm.data()[k];
                }
            }
        }
    return out;
}

DotBlockVec predict_backward_su2(const DotBlockVec& psi,
                                 const SU2Heff& cur,
                                 const BlockC& Cenv,
                                 const BlockC& Csys_prev,
                                 const SU2Heff& prev) {
    // Mirror image: the env side is decimated, the sys dot c1 changes sides. The old L block's
    // sector l is expanded by the previous sys isometry into (l'', c1'') inside S_L = q_l, the new
    // env is (c1, r'') with S_env' from F3(S_L, s_c1, S_sys, S_env, S, S_env').
    const Entries iL(cur.cbL), iR(cur.cbR);
    DotBlockVec out = canonical_psi_su2(prev);
    std::map<std::pair<int, int>, DenseMatrix*> dst;
    for (BlockVec& bv : out.blk)
        for (BlockVec::Blk& b : bv.blocks)
            dst[{b.r0, b.c0}] = &b.m;
    for (const BlockVec& bv : psi.blk)
        for (const BlockVec::Blk& pb : bv.blocks) {
            const CoupledEntry& e1 = iL.at(cur.cbL, pb.r0);
            const CoupledEntry& e2 = iR.at(cur.cbR, pb.c0);
            const int ke = sector_of(Cenv.keptSecs, e2.q);
            const DenseMatrix* Ce = ke >= 0 ? cblock(Cenv, e2.dot, e2.bsec, ke) : nullptr;
            if (!Ce)
                continue;
            const DenseMatrix G = matmul(pb.m, *Ce); // (l × r'')  r'' = the new R sector (label S_env)
            const SZ& qL = cur.Lsecs[static_cast<std::size_t>(e1.bsec)].q; // S_L
            for (const CoupledEntry& o1 : prev.cbL.e) {
                if (!(o1.q == qL))
                    continue;
                const int ksL = sector_of(Csys_prev.keptSecs, qL);
                const DenseMatrix* Cs = ksL >= 0 ? cblock(Csys_prev, o1.dot, o1.bsec, ksL) : nullptr;
                if (!Cs)
                    continue;
                const DenseMatrix Hm = matmul(*Cs, G); // (l'' × r'')
                for (const CoupledEntry& o2 : prev.cbR.e) {
                    if (o2.bsec != ke || o2.dot != e1.dot)
                        continue;
                    // ⟨((S_L s_c1) S_sys, S_env) S | (S_L, (s_c1 S_env) S_env') S⟩ = F3 with the roles
                    // (S_sys ↔ S_L, S_R ↔ S_env): the same 6j read from the other side.
                    const double f =
                        f3(qL.two_sz, dot_qn(e1.dot).two_sz, e1.q.two_sz, e2.q.two_sz, cur.target.two_sz, o2.q.two_sz);
                    if (f == 0.0)
                        continue;
                    auto it = dst.find({o1.start, o2.start});
                    if (it == dst.end())
                        continue;
                    for (std::size_t k = 0; k < Hm.data().size(); ++k)
                        it->second->data()[k] += f * Hm.data()[k];
                }
            }
        }
    return out;
}

SU2SweepResult run_dmrg_su2(const FCIDUMP& fd, int n_elec, int two_s, int max_bond, int n_sweeps) {
    SU2SweepOptions o;
    o.max_bond = max_bond;
    o.n_sweeps = n_sweeps;
    o.dense_solve = true;
    o.warmup_cap = 1 << 30; // lossless warm-up
    return run_dmrg_su2(fd, n_elec, two_s, o);
}

SU2SweepResult run_dmrg_su2(const FCIDUMP& fd,
                            int n_elec,
                            int two_s,
                            const SU2SweepOptions& o,
                            const Distribution& dist) {
    const SymModeScope scope(SymMode::SU2);
    const Integrals ints{&fd};
    const int K = fd.norb;
    if (K < 4)
        throw std::runtime_error("run_dmrg_su2: at least four orbitals");
    const int max_bond = o.max_bond;
    const int cap = o.warmup_cap > 0 ? o.warmup_cap : max_bond;
    const SZ target{n_elec, two_s};
    const bool verbose = o.verbose || std::getenv("COMPOP_SU2_VERBOSE");
    // P'/Q' are never stored; the consumers form them from A^k/B^k on demand.
    const bool pq_rec = false;
    auto grow_to = [&](const RenormBlock& X,
                       int p,
                       const std::vector<int>& orbs_after,
                       bool sysSide,
                       const BlockC* C,
                       const std::function<void()>& release_source = {}) {
        const std::vector<int> ext = externals_of(K, orbs_after);
        if (C)
            return grow_su2(X, p, ints, ext, *C, sysSide, pq_rec, o.gpu, /*form_pq=*/false, false, release_source);
        const CoupledBasis cb = couple(X.secs, X.dim(), sysSide);
        return grow_su2(X, p, ints, ext, blockc_identity_su2(cb, X.secs), sysSide, pq_rec, o.gpu, false);
    };
    // Warm-up: blocks from both ends; a step whose lossless block would exceed the cap is
    // truncated to the block Hamiltonian's low-energy multiplets, chosen round-robin over the
    // particle numbers around the proportional filling (the U(1) warm-up's rule).
    // Only the lossless block's basis and Hamiltonian choose the kept multiplets, so a step that
    // truncates grows that block's H alone and the full store once, through the chosen isometry.
    auto warm_grow = [&](const RenormBlock& X, int p, const std::vector<int>& orbs_after, bool sysSide) {
        const BlockC lossless = blockc_identity_su2(couple(X.secs, X.dim(), sysSide), X.secs);
        if (lossless.keptDim <= cap)
            return grow_to(X, p, orbs_after, sysSide, &lossless);
        const RenormBlock full =
            grow_su2(X, p, ints, externals_of(K, orbs_after), lossless, sysSide, pq_rec, o.gpu, false, /*h_only=*/true);
        const int n_target = static_cast<int>(std::lround(double(n_elec) * orbs_after.size() / K));
        // the rest of the chain (K − |block| orbitals) carries at most one unpaired electron per
        // orbital, so a block spin beyond 2S_target + that count can never couple to the target
        const int two_s_cap = two_s + (K - static_cast<int>(orbs_after.size()));
        const DenseMatrix Cd = lowest_h_eigvecs(dense_h(full), cap, full.qn, n_target, two_s_cap);
        const CoupledBasis cb = couple(X.secs, X.dim(), sysSide);
        const BlockC C = blockc_from_columns(blockc_identity_su2(cb, X.secs), Cd, full.qn);
        if (verbose) { // the kept multiplets per (N, 2S) — the seed's sector coverage
            std::string cov;
            char buf[48];
            for (const SecRange& s : C.keptSecs) {
                std::snprintf(buf, sizeof buf, " (%d,%d):%d", s.q.n, s.q.two_sz, s.len);
                cov += buf;
            }
            std::fprintf(stderr,
                         "[su2] warm-up %s block of %zu orbitals: %d of %d multiplets kept, n_target %d, sectors%s\n",
                         sysSide ? "sys" : "env",
                         orbs_after.size(),
                         C.keptDim,
                         full.dim(),
                         n_target,
                         cov.c_str());
        }
        return grow_to(X, p, orbs_after, sysSide, &C);
    };
    // Blocks: L[k] = {0..k}, R[k] = {k..K-1}; the chain edges are the vacuum block, so every bond
    // b = 0..K-2 is the regular (L[b-1] | b | b+1 | R[b+2]) two-site problem — the U(1) driver's
    // bond numbering, which the measurement passes index by.
    std::vector<RenormBlock> L(K), R(K);
    std::vector<BlockC> CL(K), CR(K); // the isometry that produced L[k] / R[k] (empty = lossless/init)
    // A retained state replaces the warm-up: its environment chain IS a right-canonical MPS of
    // this chain. `isometries_only` (the restart path) keeps only the isometries — the blocks
    // were renormalized against different integrals — and rebuilds the blocks through them.
    const bool resume = o.keep && o.keep->valid() && !o.keep->isometries_only;
    const bool trial = o.keep && o.keep->valid() && o.keep->isometries_only;
    if ((resume || trial) && o.keep->sym != SymMode::SU2)
        throw std::runtime_error("run_dmrg_su2: the retained state was built in the Abelian mode — "
                                 "a spin-adapted run cannot resume from it");
    if (resume && o.keep->use_ooc != o.ooc)
        throw std::runtime_error("run_dmrg_su2: the retained state was built with a different out-of-core setting");
    // Out-of-core: every grown block is written through to the pager as it is made, so the pager
    // always holds the whole chain; a block is evicted (emptied) when the sweep moves past it and
    // reloaded on demand. An empty block in L/R means "on the pager". A resumed run inherits the
    // retained state's pager, whose scratch holds its chain.
    std::unique_ptr<BlockPager> pager;
    if (o.ooc) {
        if (resume && o.keep->pager)
            pager = std::move(o.keep->pager);
        else
            pager = std::make_unique<BlockPager>(o.scratch_dir.empty() ? ooc_scratch_root() : o.scratch_dir);
    }
    auto saveL = [&](int k) {
        if (pager)
            pager->save('L', k, L[static_cast<std::size_t>(k)]);
    };
    auto saveR = [&](int k) {
        if (pager)
            pager->save('R', k, R[static_cast<std::size_t>(k)]);
    };
    auto freeL = [&](int k) {
        if (pager && k >= 0 && k < K)
            L[static_cast<std::size_t>(k)] = RenormBlock();
    };
    auto freeR = [&](int k) {
        if (pager && k >= 0 && k < K)
            R[static_cast<std::size_t>(k)] = RenormBlock();
    };
    auto ensureL = [&](int k) -> RenormBlock& {
        RenormBlock& X = L[static_cast<std::size_t>(k)];
        if (pager && X.dim() == 0)
            X = pager->load('L', k);
        return X;
    };
    auto ensureR = [&](int k) -> RenormBlock& {
        RenormBlock& X = R[static_cast<std::size_t>(k)];
        if (pager && X.dim() == 0)
            X = pager->load('R', k);
        return X;
    };
    std::vector<int> all(K);
    for (int q = 0; q < K; ++q)
        all[static_cast<std::size_t>(q)] = q;
    const RenormBlock vac = init_vacuum_block(all);
    auto Lof = [&](int b) -> const RenormBlock& { return b == 0 ? vac : ensureL(b - 1); };
    auto Rof = [&](int b) -> const RenormBlock& { return b == K - 2 ? vac : ensureR(b + 2); };
    SectionMeter meter; // the resource summary's accounting (o.summary)
    if (resume) {
        R = o.keep->Rblk;
        CR = o.keep->CenvBc;
        L = o.keep->Lblk;
        CL = o.keep->CsysBc;
        R.resize(static_cast<std::size_t>(K));
        L.resize(static_cast<std::size_t>(K));
        CR.resize(static_cast<std::size_t>(K));
        CL.resize(static_cast<std::size_t>(K));
    }
    else {
        L[0] = init_renorm_block(0, ints, externals_of(K, {0}));
        saveL(0);
        R[K - 1] = init_renorm_block(K - 1, ints, externals_of(K, {K - 1}));
        saveR(K - 1);
        if (o.summary)
            meter.open();
        {
            CProfScope _tw("su2/warmup");
            for (int k = K - 2; k >= 2; --k) {
                std::vector<int> orbs;
                for (int q = k; q < K; ++q)
                    orbs.push_back(q);
                if (trial) {
                    // take the retained isometry at this site; the block is rebuilt through it
                    const BlockC& C = o.keep->CenvBc[static_cast<std::size_t>(k)];
                    if (C.empty() || C.blockDim != ensureR(k + 1).dim())
                        throw std::runtime_error("run_dmrg_su2: the trial chain's isometry at site " + std::to_string(k)
                                                 + " does not fit the rebuilt block");
                    R[k] = grow_to(ensureR(k + 1), k, orbs, false, &C);
                    CR[k] = C;
                }
                else {
                    R[k] = warm_grow(ensureR(k + 1), k, orbs, false);
                }
                if (o.summary)
                    meter.bond(ensureR(k + 1), R[k]);
                saveR(k);
                freeR(k + 1); // the sweep reloads it when it gets there
            }
        }
        if (o.summary)
            meter.summary("Warm-up");
    }
    SU2SweepResult res;
    if (verbose)
        std::fprintf(stderr,
                     "[compop] sym=SU(2) · K=%d N=%d 2S=%d · M=%d multiplets · bond solve and grow on the %s\n",
                     K,
                     n_elec,
                     two_s,
                     max_bond,
                     o.gpu && gpu_available() ? "device" : "host");
    DotBlockVec guess;      // the transported guess for the next bond (empty = cold start)
    DotBlockVec last_state; // the last solved two-site state and where it sat
    int last_bond_solved = 0;
    bool last_forward = false;
    const int nb = K - 1;
    // A device run builds each bond's complementary factors as shells the device forms (no host
    // materialization); such a Hamiltonian has no host fallback.
    const bool device_forming = o.gpu && gpu_available() && !o.dense_solve;
    auto heff = [&](const RenormBlock& Lb, int c1, const RenormBlock& Rb, int c2) {
        CProfScope _t("su2/build_heff");
        return build_heff_su2(Lb, c1, Rb, c2, ints, target, device_forming, dist);
    };
    // The next bond's Hamiltonian, built for the prediction of its guess: the next bond reads the
    // same two blocks, so it takes this one over instead of building it again (null = build it).
    std::unique_ptr<SU2Heff> next_h;
    auto take_heff = [&](const RenormBlock& Lb, int b, const RenormBlock& Rb) {
        std::unique_ptr<SU2Heff> h = std::move(next_h);
        if (!h)
            h.reset(new SU2Heff(heff(Lb, b, Rb, b + 1)));
        return h;
    };
    auto solve = [&](const SU2Heff& h, DotBlockVec& psi, const DotBlockVec& transported) {
        CProfScope _t("su2/solve");
        if (o.dense_solve)
            return ground(h, psi, dist) + fd.ecore;
        const DotBlockVec diag = diagonal_su2(h);
        psi = transported.empty() ? canonical_psi_su2(h) : match_structure(transported, canonical_psi_su2(h));
        if (psi.empty()) // the target sector is unreachable at this bond: the sentinel, no solve
            return 1e18;
        // Above one rank the terms are distributed: each rank's application is a partial σ that
        // is summed (the device loop sums inside), and rank 0's converged state and energy are
        // made authoritative so every rank decimates and grows bit-identical blocks.
        double e;
        bool solved = false;
        if (o.gpu) { // the device Davidson on the plan of this bond; NaN = unavailable → host
            e = davidson_su2_gpu(h, diag, psi, 120, o.dav_rtol, dist);
            solved = !std::isnan(e);
            if (!solved && h.shells)
                throw std::runtime_error("run_dmrg_su2: the device bond solve is unavailable and the bond's "
                                         "operators are device-formed — rerun on the host (gpu=False)");
        }
        if (!solved) {
            // the host solve runs the bond's compiled plan (built once) with BLAS — the same
            // GEMM chains the device runs, not the per-chain reference application
            std::unique_ptr<SU2DevicePlan> d;
            {
                CProfScope _t("su2/solve/plan");
                d = std::make_unique<SU2DevicePlan>(make_plan_su2(h, 0, dist));
            }
            const HostPlanExec exec(d->plan);
            CProfScope _t("su2/solve/davidson-host");
            e = davidson_ground_bs(
                [&](const DotBlockVec& v) {
                    DotBlockVec w = d->unpack(exec.apply(d->pack(v)));
                    allreduce_dbv(w, dist);
                    return w;
                },
                diag,
                psi,
                dist,
                120,
                o.dav_rtol);
        }
        if (dist.distributed()) {
            bcast_dbv(psi, dist);
            dist.authoritative(e);
        }
        return e + fd.ecore;
    };
    // decimate the sys side of bond b and grow L[b]; return the isometry
    auto grow_sys = [&](int b, const DotBlockVec& psi, const SU2Heff& h, double* dw) {
        CProfScope _t("su2/decimate+grow");
        mem_ledger_phase(MemPhase::Decimate);
        const BlockC C = decimate_su2(psi, h.cbL, Lof(b).secs, true, max_bond, dw);
        std::vector<int> orbs;
        for (int q = 0; q <= b; ++q)
            orbs.push_back(q);
        // out of core the source block L[b-1] is on the pager: it leaves host memory as soon as the
        // device holds its operators, so it and the grown block do not coexist on the host
        mem_ledger_phase(MemPhase::Grow);
        L[static_cast<std::size_t>(b)] = grow_to(Lof(b), b, orbs, true, &C, [&] { freeL(b - 1); });
        CL[static_cast<std::size_t>(b)] = C;
        saveL(b);
        return C;
    };
    auto grow_env = [&](int b, const DotBlockVec& psi, const SU2Heff& h, double* dw) {
        CProfScope _t("su2/decimate+grow");
        mem_ledger_phase(MemPhase::Decimate);
        const BlockC C = decimate_su2(psi, h.cbR, Rof(b).secs, false, max_bond, dw);
        std::vector<int> orbs;
        for (int q = b + 1; q < K; ++q)
            orbs.push_back(q);
        mem_ledger_phase(MemPhase::Grow);
        R[static_cast<std::size_t>(b + 1)] = grow_to(Rof(b), b + 1, orbs, false, &C, [&] { freeR(b + 2); });
        CR[static_cast<std::size_t>(b + 1)] = C;
        saveR(b + 1);
        return C;
    };
    for (int sweep = 0; sweep < o.n_sweeps; ++sweep) {
        const double t_sweep = cprof_now();
        if (o.summary)
            meter.open();
        double emin = 0.0, dwmax = 0.0;
        int mult_sweep = 0, states_sweep = 0; // the largest bond block of this sweep, in both currencies
        bool first = true;
        const bool forward = sweep % 2 == 0;
        res.bond_energies.clear();
        for (int step = 0; step < nb; ++step) {
            const int b = forward ? step : nb - 1 - step;
            trace_bond_mark(sweep, forward, b);
            const double t_bond = cprof_now();
            const RenormBlock& Lb = Lof(b);
            const RenormBlock& Rb = Rof(b);
            if (o.summary)
                meter.bond(Lb, Rb);
            // the bond's block sizes, taken now: out of core the grow below releases its source block
            const int l_mult = Lb.dim(), l_states = states_of(Lb), r_mult = Rb.dim(), r_states = states_of(Rb);
            mem_ledger_end_bond();
            mem_ledger_phase(MemPhase::Matvec);
            const std::unique_ptr<SU2Heff> hptr = take_heff(Lb, b, Rb);
            const SU2Heff& h = *hptr;
            DotBlockVec psi;
            const DotBlockVec transported = std::move(guess); // consumed by this bond's solve
            guess = DotBlockVec();
            const double e = solve(h, psi, transported);
            res.bond_energies.push_back(e);
            last_state = psi;
            last_bond_solved = b;
            last_forward = forward;
            if (first || e < emin)
                emin = e;
            first = false;
            double dw = 0.0;
            const bool last_step = step == nb - 1;
            if (forward) {
                const BlockC C = grow_sys(b, psi, h, &dw);
                if (!last_step && !o.dense_solve) {
                    const BlockC& Ce = CR[static_cast<std::size_t>(b + 2)]; // R[b+2] = (b+2) ⊗ R[b+3]
                    if (!Ce.empty() && b + 2 < K - 1) {
                        next_h.reset(new SU2Heff(heff(ensureL(b), b + 1, Rof(b + 1), b + 2)));
                        mem_ledger_phase(MemPhase::Predict);
                        CProfScope _t("su2/predict");
                        guess = predict_forward_su2(psi, h, C, Ce, *next_h);
                    }
                }
            }
            else {
                const BlockC C = grow_env(b, psi, h, &dw);
                if (!last_step && !o.dense_solve) {
                    const BlockC& Cs = CL[static_cast<std::size_t>(b - 1)]; // L[b-1] = L[b-2] ⊗ (b-1)
                    if (!Cs.empty() && b - 1 > 0) {
                        next_h.reset(new SU2Heff(heff(Lof(b - 1), b - 1, ensureR(b + 1), b)));
                        mem_ledger_phase(MemPhase::Predict);
                        CProfScope _t("su2/predict");
                        guess = predict_backward_su2(psi, h, C, Cs, *next_h);
                    }
                }
            }
            if (o.check_prediction && !guess.empty()) { // a guess produced at THIS step, for the next bond
                const SU2Heff hg =
                    forward ? build_heff_su2(ensureL(b), b + 1, Rof(b + 1), b + 2, ints, target, false, dist)
                            : build_heff_su2(Lof(b - 1), b - 1, ensureR(b + 1), b, ints, target, false, dist);
                const double nn = dot(guess, guess);
                DotBlockVec hgg = apply_su2(hg, guess, dist);
                allreduce_dbv(hgg, dist);
                const double q = dot(guess, hgg) / nn + fd.ecore;
                res.prediction_error = std::max(res.prediction_error, std::fabs(q - e));
                if (verbose)
                    std::fprintf(stderr, "[su2]   guess: norm² %.12f  Rayleigh %.12f  (bond E %.12f)\n", nn, q, e);
            }
            if (verbose)
                std::fprintf(stderr,
                             "[su2] sweep %d bond %d: L %d (%d states)  R %d (%d states)  E = %.12f  dw %.2e  it %d  "
                             "%.1f s\n",
                             sweep,
                             b,
                             l_mult,
                             l_states,
                             r_mult,
                             r_states,
                             e,
                             dw,
                             o.gpu ? gpu_davidson_last_iters() : -1,
                             cprof_now() - t_bond);
            dwmax = std::max(dwmax, dw);
            res.states_kept = std::max(res.states_kept, std::max(l_states, r_states));
            mult_sweep = std::max(mult_sweep, std::max(l_mult, r_mult));
            states_sweep = std::max(states_sweep, std::max(l_states, r_states));
            // out of core: the working set moves on — this bond's blocks are reloaded on the way back
            freeL(b - 1);
            freeR(b + 2);
        }
        res.sweep_energies.push_back(emin);
        res.energy = emin;
        res.discarded = dwmax;
        if (verbose) // the bond dimension in both currencies: multiplets kept and the states they span
            std::fprintf(stderr,
                         "[compop] Sweep %d/%d (%s): E = %.10f  dw = %.2e  M = %d multiplets (%d states)  %.1f s\n",
                         sweep + 1,
                         o.n_sweeps,
                         forward ? "forward" : "backward",
                         emin,
                         dwmax,
                         mult_sweep,
                         states_sweep,
                         cprof_now() - t_sweep);
        if (o.summary) {
            char label[64];
            std::snprintf(label,
                          sizeof label,
                          "Sweep %d/%d (%s)",
                          sweep + 1,
                          o.n_sweeps,
                          forward ? "forward" : "backward");
            meter.summary(label);
            sweep_ledger_phase_report();
        }
        // Each direction against its own predecessor, and BOTH must have settled —
        // consecutive halves end at opposite chain ends, whose bond-energy floors differ, and
        // one direction can stand still while the other descends (see run_dmrg).
        auto settled = [&](int s) {
            return s >= 2
                   && std::fabs(res.sweep_energies[static_cast<std::size_t>(s)]
                                - res.sweep_energies[static_cast<std::size_t>(s) - 2])
                          < o.e_conv;
        };
        if (o.e_conv > 0.0 && sweep + 1 >= o.e_conv_min_sweeps && settled(sweep) && settled(sweep - 1)) {
            res.converged = true;
            if (verbose)
                std::fprintf(stderr,
                             "[compop] converged after sweep %d/%d (both directions settled to %.1e)\n",
                             sweep + 1,
                             o.n_sweeps,
                             o.e_conv);
            break;
        }
        guess = DotBlockVec(); // the sweep turns around: the first bond of the next sweep starts cold
        next_h.reset();
    }
    if (o.measure_rdm || o.measure_observables || o.measure) {
        // One more forward pass, a frozen canonicalization of the state: the first bond holds it
        // (the last sweep's own state when that sweep ended there, solved otherwise) and every
        // later bond receives it TRANSPORTED through the pass's freshly decimated isometries,
        // without a solve, so every bond measures the same state. The decimation of a transported
        // state is exact: its environment part lies in the span of the environment chain, which
        // has at most max_bond multiplets across every cut. A bond without an isometry to
        // transport through (a chain that never swept backward) is solved instead.
        // Each bond hands the M = S component of its state, with the two blocks uncoupled to the
        // Abelian labels, to the U(1) engine's measurement passes (their bond index is this
        // loop's b). Uncoupling is what makes them reusable verbatim: they read a two-site state
        // and the block's stored operators, and both exist in the Abelian representation of the
        // M = S component.
        std::unique_ptr<Rdm12> rdm;
        if (o.measure_rdm) // the grouped sandwich on the device in a device run (the uncoupled blocks are plain host
                           // blocks)
            rdm = std::make_unique<Rdm12>(K, o.gpu && gpu_available());
        std::unique_ptr<SpinEntropy> meas;
        if (o.measure_observables)
            meas = std::make_unique<SpinEntropy>(K, /*uhf=*/false);
        DotBlockVec g;
        if (last_bond_solved == 0 && !last_forward)
            g = last_state;
        DotBlockVec last_psi;
        int last_bond = 0;
        if (o.summary)
            meter.open();
        for (int b = 0; b < nb; ++b) {
            trace_bond_mark(-1, /*fwd=*/true, b);
            const RenormBlock& Lb = Lof(b);
            const RenormBlock& Rb = Rof(b);
            if (o.summary)
                meter.bond(Lb, Rb);
            mem_ledger_end_bond();
            mem_ledger_phase(MemPhase::Matvec);
            const std::unique_ptr<SU2Heff> hptr = take_heff(Lb, b, Rb);
            const SU2Heff& h = *hptr;
            DotBlockVec psi;
            if (g.empty())
                solve(h, psi, g);
            else
                psi = std::move(g);
            CProfScope _tu("su2/uncouple+measure");
            const RenormBlock Lu = uncouple_block(Lb), Ru = uncouple_block(Rb);
            const DotBlockVec pu = uncouple_psi(psi, h.cbL, h.cbR, Lb.secs, Rb.secs, Lu, Ru, target);
            {
                const SymModeScope u1(SymMode::U1);
                const BondContext bc{pu, Lu, Ru, b};
                if (rdm)
                    rdm->enumerate(bc);
                if (meas)
                    meas->enumerate(bc);
                if (o.measure)
                    o.measure->bond(bc);
            }
            last_psi = psi;
            last_bond = b;
            g = DotBlockVec();
            if (b + 1 < nb) {
                double dw = 0.0;
                const BlockC C = grow_sys(b, psi, h, &dw);
                const BlockC& Ce = CR[static_cast<std::size_t>(b + 2)]; // up to the edge site's own
                if (!Ce.empty() && !o.dense_solve) {
                    next_h.reset(new SU2Heff(heff(ensureL(b), b + 1, Rof(b + 1), b + 2)));
                    g = predict_forward_su2(psi, h, C, Ce, *next_h);
                }
                freeL(b - 1);
                freeR(b + 2);
            }
        }
        if (o.summary)
            meter.summary("Measurement pass");
        res.psi_last = std::move(last_psi);
        res.psi_bond = last_bond;
        const SymModeScope u1(SymMode::U1);
        if (rdm) {
            rdm->finish();
            res.rdm = std::move(rdm->result());
        }
        if (meas) {
            meas->finish();
            const Measurements& m = compop_measurements();
            res.s2 = m.s2;
            res.orbital_entropy = m.orbital_entropy;
            res.spin_orbital_entropy = m.spin_orbital_entropy;
        }
    }
    if (verbose) {
        std::fprintf(stderr, "[compop] SU(2) run: host peak VmHWM %.0f MB\n", rss_vmhwm_mb());
        if (cprof_on())
            cprof_print(); // the phase buckets of this run, descending
    }
    if (o.keep) {
        // Retain the chain the measurements read: the environment chain (a right-canonical MPS of
        // this Hamiltonian) plus the system chain and the final state.
        SessionState& st = *o.keep;
        st.K = K;
        st.n_elec = n_elec;
        st.two_sz = two_s;
        st.max_bond = max_bond;
        st.use_ooc = o.ooc;
        st.pager = std::move(pager); // with OOC the chain lives in this scratch (empty blocks below)
        st.sym = SymMode::SU2;
        st.isometries_only = false;
        st.Lblk = L;
        st.Rblk = R;
        st.CsysBc = CL;
        st.CenvBc = CR;
        st.psi0 = res.psi_last.empty() ? last_state : res.psi_last;
        st.psi_bond = res.psi_last.empty() ? last_bond_solved : res.psi_bond;
        st.psi_fwd = last_forward;
        st.guessF.clear();
        st.guessB.clear();
    }
    return res;
}

bool session_is_su2(const SessionState& st) {
    return st.sym == SymMode::SU2;
}

} // namespace compop
