#include "compop/sweep/ops_su2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/memory.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/matvec/plan_su2.hpp"
#include "compop/measure/abelian_view.hpp"
#include "compop/memory/planner.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/solver/bond_solve.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/solver/davidson_host.hpp"
#include "compop/state/uncouple_su2.hpp"
#include "compop/sweep/bond_memory.hpp"
#include "compop/sweep/solver_internal.hpp"
#include "compop/sweep/sweep_prof.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/profiler.hpp"

namespace compop {
namespace {

// Adds the wall seconds of its scope to `acc` (null: nothing).
class WallTimer {
public:
    explicit WallTimer(double* acc) : acc_(acc), t0_(acc ? cprof_now() : 0.0) {}
    ~WallTimer() {
        if (acc_)
            *acc_ += cprof_now() - t0_;
    }
    WallTimer(const WallTimer&) = delete;
    WallTimer& operator=(const WallTimer&) = delete;

private:
    double* acc_;
    double t0_;
};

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
        throw std::runtime_error("run_dmrg: the SU(2) target sector is empty at this bond");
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
// eigenvalues over all sectors are kept. Several roots add their reduced densities with their
// weights, root after root. Returns the isometry as a BlockC over the dot-extended coupled basis
// (sector-pure columns, the lossless identity's shape).
BlockC decimate_su2(const StateBlock& psi,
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
    psi.validate();
    for (int root = 0; root < psi.nroots(); ++root) {
        const double w = psi.weight(root);
        std::vector<const BlockVec::Blk*> blocks;
        for (const BlockVec& bv : psi.root(root).blk)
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
                        rho[static_cast<std::size_t>(sa)](offa + r, offb + c) += w * P(r, c);
            }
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

} // namespace

int su2_state_count(const RenormBlock& X) {
    int n = 0;
    for (const SecRange& s : X.secs)
        n += s.len * mult(s.q);
    return n;
}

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

Su2Ops::Su2Ops(const RunContext& ctx,
               const Integrals& ints,
               int K,
               SZ target,
               double ecore,
               int warmup_cap,
               bool dense,
               bool verbose,
               ChainStore& store)
    : SymmetryOps(ctx.sym),
      ctx_(ctx),
      ints_(ints),
      store_(store),
      K_(K),
      target_(target),
      ecore_(ecore),
      cap_(warmup_cap),
      gpu_(ctx.dev.gpu),
      dense_(dense),
      verbose_(verbose),
      // A device run builds each bond's complementary factors as shells the device forms (no host
      // materialization); such a Hamiltonian has no host fallback.
      device_forming_(ctx.dev.gpu && gpu_available() && !dense),
      dist_(ctx.dist) {
    std::vector<int> all(K);
    for (int q = 0; q < K; ++q)
        all[static_cast<std::size_t>(q)] = q;
    vac_ = init_vacuum_block(all);
}

SweepCaps Su2Ops::caps() const {
    return sweep_caps(SymMode::SU2);
}

void Su2Ops::free_l(int k) {
    if (k >= 0 && k < K_)
        store_.free_l(k);
}

void Su2Ops::free_r(int k) {
    if (k >= 0 && k < K_)
        store_.free_r(k);
}

void Su2Ops::save_block(bool sys, int k) {
    if (sys)
        save_l(k);
    else
        save_r(k);
}

void Su2Ops::free_block(bool sys, int k) {
    if (sys)
        free_l(k);
    else
        free_r(k);
}

SU2Heff Su2Ops::build_heff(const RenormBlock& Lb, int c1, const RenormBlock& Rb, int c2) const {
    CProfScope _t("su2/build_heff");
    return build_heff_su2(Lb, c1, Rb, c2, ints_, target_, sys_normal_at(c1, K_), device_forming_, dist_);
}

RenormBlock Su2Ops::grow_to(const RenormBlock& X,
                            int p,
                            const std::vector<int>& orbs_after,
                            bool sys,
                            const BlockC* C,
                            const std::function<void()>& release_source) const {
    // P'/Q' are never stored; the consumers form them from A^k/B^k on demand.
    const bool pq_rec = false;
    const std::vector<int> ext = externals_of(K_, orbs_after);
    if (C)
        return grow_su2(X, p, ints_, ext, *C, sys, pq_rec, gpu_, /*form_pq=*/false, false, release_source);
    const CoupledBasis cb = couple(X.secs, X.dim(), sys);
    return grow_su2(X, p, ints_, ext, blockc_identity_su2(cb, X.secs), sys, pq_rec, gpu_, false);
}

void Su2Ops::init_ends() {
    store_.Lblk[0] = init_renorm_block(0, ints_, externals_of(K_, {0}));
    save_l(0);
    store_.Rblk[static_cast<std::size_t>(K_ - 1)] = init_renorm_block(K_ - 1, ints_, externals_of(K_, {K_ - 1}), 'R');
    save_r(K_ - 1);
}

// A step whose lossless block would exceed the cap is truncated to the block Hamiltonian's
// low-energy multiplets, chosen round-robin over the particle numbers around the proportional
// filling (the U(1) warm-up's rule). Only the lossless block's basis and Hamiltonian choose the kept
// multiplets, so a step that truncates grows that block's H alone and the full store once, through
// the chosen isometry.
void Su2Ops::warm_env(int k, const BlockC* given) {
    std::vector<int> orbs;
    for (int q = k; q < K_; ++q)
        orbs.push_back(q);
    const RenormBlock& X = ensure_r(k + 1);
    RenormBlock& Y = store_.Rblk[static_cast<std::size_t>(k)];
    // The step's phases are timed into the sweep's timers, as the Abelian warm-up's are.
    SweepTimers& tim = ctx_.prof.tim;
    const bool prof = ctx_.prof.on();
    if (given) {
        WallTimer _tg(prof ? &tim.grow : nullptr);
        Y = grow_to(X, k, orbs, false, given);
        store_.CenvBc[static_cast<std::size_t>(k)] = *given;
        return;
    }
    const BlockC lossless = blockc_identity_su2(couple(X.secs, X.dim(), false), X.secs);
    if (lossless.keptDim <= cap_) {
        WallTimer _tg(prof ? &tim.grow : nullptr);
        Y = grow_to(X, k, orbs, false, &lossless);
        store_.CenvBc[static_cast<std::size_t>(k)] = lossless;
        return;
    }
    const RenormBlock full = [&] {
        WallTimer _tg(prof ? &tim.grow : nullptr);
        return grow_su2(X, k, ints_, externals_of(K_, orbs), lossless, false, false, gpu_, false, /*h_only=*/true);
    }();
    const int n_target = static_cast<int>(std::lround(double(target_.n) * orbs.size() / K_));
    // the rest of the chain (K − |block| orbitals) carries at most one unpaired electron per
    // orbital, so a block spin beyond 2S_target + that count can never couple to the target
    const int two_s_cap = target_.two_sz + (K_ - static_cast<int>(orbs.size()));
    const BlockC C = [&] {
        WallTimer _td(prof ? &tim.decimate : nullptr);
        const DenseMatrix Cd = lowest_h_eigvecs(dense_h(full), cap_, full.qn, n_target, two_s_cap);
        const CoupledBasis cb = couple(X.secs, X.dim(), false);
        return blockc_from_columns(blockc_identity_su2(cb, X.secs), Cd, full.qn);
    }();
    if (verbose_) { // the kept multiplets per (N, 2S) — the seed's sector coverage
        std::string cov;
        char buf[48];
        for (const SecRange& s : C.keptSecs) {
            std::snprintf(buf, sizeof buf, " (%d,%d):%d", s.q.n, s.q.two_sz, s.len);
            cov += buf;
        }
        std::fprintf(stderr,
                     "[su2] warm-up %s block of %zu orbitals: %d of %d multiplets kept, n_target %d, sectors%s\n",
                     "env",
                     orbs.size(),
                     C.keptDim,
                     full.dim(),
                     n_target,
                     cov.c_str());
    }
    WallTimer _tg(prof ? &tim.grow : nullptr);
    Y = grow_to(X, k, orbs, false, &C);
    store_.CenvBc[static_cast<std::size_t>(k)] = C;
}

bool Su2Ops::warmup(const StartState& start, const WarmupStep& step) {
    if (start.kind == StartKind::Resume)
        return false;
    init_ends();
    CProfScope _tw("su2/warmup");
    const auto fits = [](const BlockC& C, bool sys, const RenormBlock& X, int k) {
        if (C.empty() || C.sysSide != sys || C.blockDim != X.dim())
            throw std::runtime_error("run_dmrg: the trial chain's isometry at site " + std::to_string(k)
                                     + " does not fit the rebuilt block");
    };
    if (start.trial_sys()) {
        // The system chain's blocks, rebuilt through its isometries; the run starts backward.
        for (int k = 1; k <= K_ - 3; ++k) {
            const BlockC C = store_.isometry(/*sys=*/true, k);
            fits(C, true, ensure_l(k - 1), k);
            warm_sys(k, C);
            if (step)
                step(ensure_l(k - 1), store_.Lblk[static_cast<std::size_t>(k)]);
            save_l(k);
            free_l(k - 1);
            store_.save_free_cs(k); // the backward prediction reloads it
        }
        free_r(K_ - 1); // loaded on demand at backward bond K-3
        free_l(K_ - 3); // the last warm-up block, on disk; the sweep loads L blocks on demand
        return true;
    }
    for (int k = K_ - 2; k >= 1; --k) {
        if (start.trial()) {
            const BlockC C = store_.isometry(/*sys=*/false, k);
            fits(C, false, ensure_r(k + 1), k);
            warm_env(k, &C);
        }
        else {
            warm_env(k, nullptr);
        }
        if (step)
            step(ensure_r(k + 1), store_.Rblk[static_cast<std::size_t>(k)]);
        save_r(k);
        free_r(k + 1);          // the sweep reloads it when it gets there
        store_.save_free_ce(k); // the forward prediction reloads it
    }
    free_l(0); // loaded on demand at forward bond 1
    free_r(1); // the last warm-up block, on disk; the sweep loads R blocks on demand
    return true;
}

void Su2Ops::warm_sys(int k, const BlockC& C) {
    std::vector<int> orbs;
    for (int q = 0; q <= k; ++q)
        orbs.push_back(q);
    WallTimer _tg(ctx_.prof.on() ? &ctx_.prof.tim.grow : nullptr);
    store_.Lblk[static_cast<std::size_t>(k)] = grow_to(ensure_l(k - 1), k, orbs, true, &C);
    store_.CsysBc[static_cast<std::size_t>(k)] = C;
}

void Su2Ops::shape_of(int b, const StateBlock& psi, BondShape& s) {
    if (psi.empty())
        throw std::runtime_error("run_dmrg: frozen measurement transport lost the state");
    build(b, 0, s);
}

void Su2Ops::measure(int b, const StateBlock& psi, const BlockC* cs, const BondVisitor& visit) {
    const bool prof = ctx_.prof.on();
    const double m0 = prof ? cprof_now() : 0.0;
    {
        CProfScope _tu("su2/uncouple+measure");
        ctx_.mem.phase(MemPhase::Measure);
        const AbelianBond ab = abelian_view(psi, cur_->cbL, cur_->cbR, left_of(b), right_of(b), target_);
        // The isometry the bond's L block grows through, over the uncoupled bases: the identity at
        // the chain end.
        BlockC ucs;
        if (visit.needs().isometry && b <= K_ - 3)
            ucs = uncouple(cs ? *cs : edge_isometry(/*sys=*/true));
        visit_abelian(ctx_, visit, ab, b, ucs.empty() ? nullptr : &ucs);
    }
    if (b <= K_ - 3)
        free_r(b + 2); // deferred from the post-solve point
    if (prof)
        ctx_.prof.tim.measure += cprof_now() - m0;
}

void Su2Ops::begin_bond() {
    forecast_.clear();
    ctx_.mem.set_bond_forecast(nullptr);
    ctx_.mem.clear_solve_plan();
}

void Su2Ops::build(int b, int grow_dir, BondShape& s) {
    WallTimer _tb(ctx_.prof.on() ? &ctx_.prof.tim.build : nullptr);
    grow_dir_ = grow_dir;
    if (gpu_) {
        // What the previous bond left goes before this bond's build: its grow's executor pool and
        // its matvec pool.
        Su2BondIn in;
        in.staging_pinned = mem_ledger_get(MemTag::Staging, MemKind::Pinned).now;
        in.carry_exec = mem_ledger_get(MemTag::ExecPool, MemKind::Device).now;
        in.carry_op = mem_ledger_get(MemTag::OpPool, MemKind::Device).now;
        in.carry_work = mem_ledger_get(MemTag::MatvecWork, MemKind::Device).now;
        in.carry_window = mem_ledger_get(MemTag::FormWindow, MemKind::Device).now;
        forecast_su2_bond(in, forecast_);
        ctx_.mem.set_bond_forecast(&forecast_);
        gpu_res_release_buffers();
        gpu_bs_release_matvec_buffers();
    }
    ctx_.mem.phase(MemPhase::Matvec);
    // The next bond's Hamiltonian, built for the prediction of its guess, reads the same two blocks:
    // it is taken over instead of built again.
    cur_ = std::move(next_);
    if (!cur_)
        cur_.reset(new SU2Heff(build_heff(left_of(b), b, right_of(b), b + 1)));
    // The blocks' sectors as the Hamiltonian holds them (a carried one built them from its blocks);
    // their operator fill is not looked at, so the estimates count every allowed pair.
    BlockShape Ls, Rs;
    Ls.side = 'L';
    Rs.side = 'R';
    for (int q = 0; q < b; ++q)
        Ls.orbs.push_back(q);
    for (int q = b + 2; q < K_; ++q)
        Rs.orbs.push_back(q);
    Ls.secs = cur_->Lsecs;
    Rs.secs = cur_->Rsecs;
    s = bond_shape(b, K_, std::move(Ls), std::move(Rs), target_, dist_.size(), grow_dir);
    s.sys_coupled = &cur_->cbL;
    s.env_coupled = &cur_->cbR;
    if (ctx_.prof.on()) // the sweep's block-store peaks
        store_peaks_note(ctx_.prof.store, left_of(b), right_of(b));
}

std::vector<double> Su2Ops::solve(int b, StateBlock& psi) {
    fit_roots(psi, weights());
    return solve_roots(b, psi);
}

std::vector<double> Su2Ops::solve_roots(int /*b*/, StateBlock& roots) {
    WallTimer _tm(ctx_.prof.on() ? &ctx_.prof.tim.mv : nullptr);
    CProfScope _t("su2/solve");
    const SU2Heff& h = *cur_;
    const int k = roots.nroots();
    std::vector<DotBlockVec> transported(static_cast<std::size_t>(k));
    for (int i = 0; i < k; ++i) {
        transported[static_cast<std::size_t>(i)] = std::move(roots.root(i));
        roots.root(i) = DotBlockVec();
    }
    if (dense_) {
        if (k > 1)
            throw std::logic_error("run_dmrg: the dense SU(2) test solve holds one root");
        return {ground(h, roots.root(0), dist_) + ecore_};
    }
    SU2Matvec mv(h, dist_);
    const DotBlockVec diag = [&] {
        CProfScope _d("mv/diagonal");
        return mv.diagonal();
    }();
    if (ctx_.mem.bond_forecast() == &forecast_)
        forecast_davidson(std::max(ctx_.cfg.dav_maxdim, dav_min_subspace(k)),
                          static_cast<int>(diag.stored()),
                          dist_.size(),
                          forecast_,
                          k,
                          k);
    const DotBlockVec canonical = canonical_psi_su2(h);
    for (int i = 0; i < k; ++i) {
        roots.root(i) = std::move(transported[static_cast<std::size_t>(i)]);
        match_guess(roots.root(i), canonical);
    }
    if (canonical.empty()) // the target sector is unreachable at this bond: the sentinel, no solve
        return std::vector<double>(static_cast<std::size_t>(k), 1e18);
    // Above one rank the terms are distributed: each rank's application and diagonal are partials
    // the Davidson completes, its converged state is the same on every rank and rank 0's energy is
    // made authoritative, so every rank decimates and grows bit-identical blocks.
    mv.set_device(gpu_ && gpu_available());
    BondSolveOptions so;
    so.rtol = rtol_;
    so.attempt_device = gpu_;
    if (h.shells)
        so.host_refusal = "run_dmrg: the SU(2) device bond solve is unavailable and the bond's operators are "
                          "device-formed — rerun on the host (gpu=False)";
    so.device_scope = "su2/solve/davidson";
    so.host_scope = "su2/solve/davidson-host";
    so.mem = gpu_ ? &ctx_.mem : nullptr;
    const BondSolveResult solved = bond_solve(mv, diag, roots, dist_, so);
    // a bond that does not grow keeps its matvec pool until the next bond's build
    if (ctx_.mem.bond_forecast() == &forecast_ && grow_dir_ == 0)
        for (MemTag t : {MemTag::OpPool, MemTag::MatvecWork, MemTag::FormWindow})
            forecast_.extend(t, MemPhase::Matvec, MemPhase::Predict);
    ctx_.prof.bond_iterations = solved.iterations;
    theta_next_ = solved.theta_next + ecore_;
    std::vector<double> e = solved.energies;
    for (double& x : e)
        x += ecore_;
    return e;
}

BlockC
Su2Ops::decimate(int /*b*/, bool sys, const StateBlock& psi, const BondShape& s, int M, double* dw, double /*lam*/) {
    return decimate_su2(psi, sys ? *s.sys_coupled : *s.env_coupled, sys ? s.L.secs : s.R.secs, sys, M, dw);
}

// Out of core the source block is on the pager: it leaves host memory as soon as the device holds
// its operators, so it and the grown block do not coexist on the host; its device copies, which the
// rest of the grow reads, keep their keys. The caller writes the grown block through (save_block).
void Su2Ops::grow(int b, bool sys, const BlockC& C) {
    if (ctx_.mem.bond_forecast() == &forecast_) { // the grow's sets, before it allocates them
        const RenormBlock& X = sys ? left_of(b) : right_of(b);
        std::size_t iso = 0; // the isometry, and the source's identity and parity per sector
        for (const BlockSparseOp& o : C.slice)
            iso += o.velems();
        for (const SecRange& r : X.secs)
            iso += 2 * static_cast<std::size_t>(r.len) * static_cast<std::size_t>(r.len);
        forecast_su2_grow(renorm_doubles(X).total(), iso, plan_grow_res_budget(PlannerKnobs::of(ctx_.cfg)), forecast_);
    }
    std::vector<int> orbs;
    if (sys) {
        for (int q = 0; q <= b; ++q)
            orbs.push_back(q);
        RenormBlock Y = grow_to(left_of(b), b, orbs, true, &C, [&] {
            if (b >= 1)
                store_.free_l(b - 1);
        });
        store_.Lblk[static_cast<std::size_t>(b)] = std::move(Y);
        if (&C != &store_.CsysBc[static_cast<std::size_t>(b)])
            store_.CsysBc[static_cast<std::size_t>(b)] = C;
    }
    else {
        for (int q = b + 1; q < K_; ++q)
            orbs.push_back(q);
        RenormBlock Y = grow_to(right_of(b), b + 1, orbs, false, &C, [&] {
            if (b + 2 < K_)
                store_.free_r(b + 2);
        });
        store_.Rblk[static_cast<std::size_t>(b + 1)] = std::move(Y);
        if (&C != &store_.CenvBc[static_cast<std::size_t>(b + 1)])
            store_.CenvBc[static_cast<std::size_t>(b + 1)] = C;
    }
}

StateBlock Su2Ops::predict(int b, bool fwd, const StateBlock& psi, const BlockC& cs, const BlockC& ce) {
    {
        WallTimer _tb(ctx_.prof.on() ? &ctx_.prof.tim.build : nullptr);
        if (fwd)
            next_.reset(new SU2Heff(build_heff(ensure_l(b), b + 1, right_of(b + 1), b + 2)));
        else
            next_.reset(new SU2Heff(build_heff(left_of(b - 1), b - 1, ensure_r(b + 1), b)));
    }
    ctx_.mem.phase(MemPhase::Predict);
    CProfScope _t("su2/predict");
    StateBlock out;
    out.weights = psi.weights;
    for (const DotBlockVec& r : psi.roots)
        out.roots.push_back(fwd ? predict_forward_su2(r, *cur_, cs, ce, *next_)
                                : predict_backward_su2(r, *cur_, ce, cs, *next_));
    return out;
}

// The identity of the vacuum block extended by the centre site: the isometry of the untruncated
// single-site block at a chain end.
BlockC Su2Ops::edge_isometry(bool sys) const {
    return blockc_identity_su2(couple(vac_.secs, vac_.dim(), sys), vac_.secs);
}

double Su2Ops::guess_energy(int b, bool fwd, const DotBlockVec& g) {
    const int c1 = fwd ? b + 1 : b - 1;
    const bool nc = sys_normal_at(c1, K_);
    const SU2Heff hg = fwd ? build_heff_su2(ensure_l(b), c1, right_of(c1), c1 + 1, ints_, target_, nc, false, dist_)
                           : build_heff_su2(left_of(c1), c1, ensure_r(b + 1), b, ints_, target_, nc, false, dist_);
    const double nn = dot(g, g);
    DotBlockVec hgg = apply_su2(hg, g, dist_);
    allreduce_dbv(hgg, dist_);
    return dot(g, hgg) / nn + ecore_;
}

} // namespace compop
