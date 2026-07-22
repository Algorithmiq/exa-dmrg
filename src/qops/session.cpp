// QopsSession — see session.hpp. compute() delegates to the sweep driver with the keep hook;
// the measurement pass re-visits every bond FORWARD from the retained bond-0 state, transporting
// Ψ with the STORED isometries (the same White transformation the sweeps use) and measuring
// against the STORED L blocks — the (Cs chain, L blocks) pair is self-consistent by
// construction (both were written together by the last forward half), so the pass measures the
// MPS those isometries define; like the in-run measurement, this sits at the state's own
// convergence level. The chain edges (the un-truncated single-site init blocks) use trivial
// identity isometries.
#include "qops/session.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "qops/blocksparse.hpp"  // kSiteQN — the trivial edge-isometry quantum numbers
#include "qops/mpi.hpp"
#include "qops/mpi_ops.hpp"      // qops_allreduce_bsops — A/B completion for the MPI RDM pass

namespace dmrg {

QopsSession::QopsSession(FCIDUMP fd, int n_elec, int two_sz, QopsOptions opts)
    : fd_(std::move(fd)),
      opts_(std::move(opts)),
      n_elec_(n_elec),
      two_sz_(two_sz),
      dw_(std::numeric_limits<double>::quiet_NaN()) {}

double QopsSession::compute(int max_bond, int n_sweeps, int warmup_bond, double e_conv) {
    cleanup();  // at most ONE retained MPS — drop the previous state (and its scratch) first
    QopsOptions o = opts_;
    o.warmup_bond = warmup_bond;
    o.e_conv = e_conv;
    const double e = run_dmrg_qops(fd_, n_elec_, two_sz_, max_bond, n_sweeps, o, &st_);
    dw_ = qops_last_dw();  // the final sweep's max — pairs with `e` for extrapolation
    sweeps_done_ = qops_last_sweeps();
    converged_ = qops_last_converged();
    return e;
}

double QopsSession::project(int max_bond, int n_sweeps, double e_conv) {
    if (!st_.valid() || st_.psi0.empty())
        throw std::runtime_error("QopsSession: no retained MPS — call compute() first");
    if (n_sweeps < 1) throw std::runtime_error("QopsSession: project needs n_sweeps >= 1");
    measured_ = false;  // the projected state replaces the measured one
    meas_ = Measurements();
    rdm_done_ = false;
    rdm_ = RdmResults();
    QopsOptions o = opts_;
    o.e_conv = e_conv;
    // st_ holds a valid state → run_dmrg_qops RESUMES from it (skips the warm-up, starts in the
    // direction the retained state ended on, re-decimates to the new max_bond) and re-retains.
    const double e = run_dmrg_qops(fd_, n_elec_, two_sz_, max_bond, n_sweeps, o, &st_);
    dw_ = qops_last_dw();
    sweeps_done_ = qops_last_sweeps();
    converged_ = qops_last_converged();
    return e;
}

namespace {
// Trivial identity isometry of a chain-edge superblock (vacuum ⊗ dot, or dot ⊗ vacuum): the
// single-site init blocks are never decimated, so no BlockC was stored for them — the mapping
// onto the init block's basis is the 4×4 identity (the init basis is the site basis).
BlockC edge_blockc(bool sysSide) {
    DenseMatrix I4(4, 4, 0.0);
    for (int i = 0; i < 4; ++i) I4(i, i) = 1.0;
    const std::vector<SZ> qn = {kSiteQN[0], kSiteQN[1], kSiteQN[2], kSiteQN[3]};
    return blockc_from_dense(I4, qn, /*blockDim=*/1, sysSide);
}

double vn_entropy(std::vector<double> ev) {  // von-Neumann entropy of a spectrum (nats)
    double S = 0.0;
    for (double p : ev)
        if (p > 1e-15) S -= p * std::log(p);
    return S;
}
double binary_entropy(double p) {
    double S = 0.0;
    if (p > 1e-15) S -= p * std::log(p);
    if (1.0 - p > 1e-15) S -= (1.0 - p) * std::log(1.0 - p);
    return S;
}
}  // namespace

std::vector<double> QopsSession::mutual_information(bool spin_orbital) {
    ensure_rdm();
    const int K = st_.K;
    auto d2 = [&](const std::vector<double>& g, int p, int q, int r, int s) {
        return g[((static_cast<std::size_t>(p) * K + q) * K + r) * K + s];
    };
    if (spin_orbital) {
        // Two-SPIN-orbital RDMs assemble EXACTLY from the 1-/2-RDMs: in a fixed (N, 2Sz) sector
        // the 4×4 pair matrix is diagonal except the single-occupation off-diagonal γ^σ_pq (only
        // for equal spins). Eigenvalues: ⟨nn⟩, 1−n_u−n_v+⟨nn⟩, and the 2×2 block
        // [[n_u−⟨nn⟩, γ],[γ, n_v−⟨nn⟩]].
        const int n = 2 * K;
        std::vector<double> I(static_cast<std::size_t>(n) * n, 0.0);
        auto occ = [&](int p, int sp) {
            const std::vector<double>& d = sp == 0 ? rdm_.dm1a : rdm_.dm1b;
            return d[static_cast<std::size_t>(p) * K + p];
        };
        auto nn = [&](int p, int sp, int q, int sq) {  // ⟨n_{pσ} n_{qτ}⟩
            if (sp == 0 && sq == 0) return d2(rdm_.dm2aa, p, p, q, q);
            if (sp == 1 && sq == 1) return d2(rdm_.dm2bb, p, p, q, q);
            return sp == 0 ? d2(rdm_.dm2ab, p, p, q, q) : d2(rdm_.dm2ab, q, q, p, p);
        };
        for (int u = 0; u < n; ++u)
            for (int v = u + 1; v < n; ++v) {
                const int p = u / 2, sp = u % 2, q = v / 2, sq = v % 2;
                const double nu = occ(p, sp), nv = occ(q, sq), w = nn(p, sp, q, sq);
                double g = 0.0;
                if (sp == sq && p != q) {
                    const std::vector<double>& d = sp == 0 ? rdm_.dm1a : rdm_.dm1b;
                    g = d[static_cast<std::size_t>(p) * K + q];
                }
                const double a = nu - w, bqv = nv - w;
                const double h = 0.5 * (a + bqv), det = std::sqrt(0.25 * (a - bqv) * (a - bqv) + g * g);
                const double S2 = vn_entropy({w, 1.0 - nu - nv + w, h + det, h - det});
                const double mi = 0.5 * (binary_entropy(nu) + binary_entropy(nv) - S2);
                I[static_cast<std::size_t>(u) * n + v] = mi;
                I[static_cast<std::size_t>(v) * n + u] = mi;
            }
        return I;
    }
    // ---- Spatial: two-orbital RDMs via the aux-transition pass (rdm.hpp). The pass must run
    // FORWARD (its aux recursion grows the L side), so a forward-ending run's state is first
    // transported silently back to bond 0.
    ensure_measured();  // S1 per spatial orbital (the dot-probability pass)
    auto loadCs = [&](int b) -> BlockC {
        if (!st_.use_ooc) return st_.CsysBc[static_cast<std::size_t>(b)];
        return st_.pager->load_blockc("Cs", b);
    };
    auto loadCe = [&](int b) -> BlockC {
        if (!st_.use_ooc) return st_.CenvBc[static_cast<std::size_t>(b)];
        return st_.pager->load_blockc("Ce", b);
    };
    auto check = [](const DotBlockVec& psi) {
        if (psi.empty())
            throw std::runtime_error("QopsSession: MPS transport failed (missing isometry)");
    };
    DotBlockVec psi = st_.psi0;
    if (st_.psi_fwd) {
        for (int b = K - 2; b >= 1; --b) {
            const BlockC cs = (b == 1) ? edge_blockc(/*sysSide=*/true) : loadCs(b - 1);
            const BlockC ce = (b + 1 <= K - 2) ? loadCe(b + 1) : edge_blockc(/*sysSide=*/false);
            psi = predict_backward_bs(psi, cs, ce);
            check(psi);
        }
    }
    SpatialMiPass pass(K);
    for (int b = 0; b <= K - 2; ++b) {
        // Cs[b] carries the transport to bond b+1 AND the aux absorption of orbital b.
        BlockC cs;
        if (b < K - 2) cs = (b == 0) ? edge_blockc(/*sysSide=*/true) : loadCs(b);
        pass.bond(psi, load_L(b), b, b < K - 2 ? &cs : nullptr);
        if (b < K - 2) {
            const BlockC ce = (b + 2 <= K - 2) ? loadCe(b + 2) : edge_blockc(/*sysSide=*/false);
            psi = predict_forward_bs(psi, cs, ce);
            check(psi);
        }
    }
    const std::vector<double> S2 = pass.finish();
    std::vector<double> I(static_cast<std::size_t>(K) * K, 0.0);
    for (int p = 0; p < K; ++p)
        for (int qq = p + 1; qq < K; ++qq) {
            const double s1p = meas_.orbital_entropy[static_cast<std::size_t>(p)];
            const double s1q = meas_.orbital_entropy[static_cast<std::size_t>(qq)];
            const double mi = 0.5 * (s1p + s1q - S2[static_cast<std::size_t>(p) * K + qq]);
            I[static_cast<std::size_t>(p) * K + qq] = mi;
            I[static_cast<std::size_t>(qq) * K + p] = mi;
        }
    return I;
}

void QopsSession::cleanup() {
    st_ = SessionState();  // ooc drains, then the pager removes the scratch directory
    measured_ = false;
    meas_ = Measurements();
    rdm_done_ = false;
    rdm_ = RdmResults();
}

double QopsSession::measure_s2() {
    ensure_measured();
    return meas_.s2;
}

std::vector<double> QopsSession::orbital_entropy() {
    ensure_measured();
    return meas_.orbital_entropy;
}

std::vector<double> QopsSession::spin_orbital_entropy() {
    ensure_measured();
    return meas_.spin_orbital_entropy;
}

const RenormBlock& QopsSession::load_L(int b) {
    if (b == 0) return st_.vac;
    if (!st_.use_ooc) return st_.Lblk[static_cast<std::size_t>(b - 1)];
    scratch_blk_ = st_.ooc->ensure('L', b - 1);  // transient — replaced at the next load
    // A/B host-offload: the stored block carries stubs — hydrate from the pager spill (the
    // measurement/RDM passes read B/A values).
    if (scratch_blk_.ab_stub) st_.pager->load_ab('L', b - 1, scratch_blk_);
    return scratch_blk_;
}

const RenormBlock& QopsSession::load_R(int b) {
    if (b == st_.K - 2) return st_.vac;
    if (!st_.use_ooc) return st_.Rblk[static_cast<std::size_t>(b + 2)];
    scratch_blk_ = st_.ooc->ensure('R', b + 2);
    if (scratch_blk_.ab_stub) st_.pager->load_ab('R', b + 2, scratch_blk_);
    return scratch_blk_;
}

void QopsSession::walk_bonds(const std::function<void(const DotBlockVec&, int)>& visit) {
    if (!st_.valid() || st_.psi0.empty())
        throw std::runtime_error("QopsSession: no retained MPS — call compute() first");
    const int K = st_.K;

    // Isometry access, OOC-transparent. Loaded copies are per-bond transients.
    auto loadCs = [&](int b) -> BlockC {
        if (!st_.use_ooc) return st_.CsysBc[static_cast<std::size_t>(b)];
        return st_.pager->load_blockc("Cs", b);
    };
    auto loadCe = [&](int b) -> BlockC {
        if (!st_.use_ooc) return st_.CenvBc[static_cast<std::size_t>(b)];
        return st_.pager->load_blockc("Ce", b);
    };
    auto check = [](const DotBlockVec& psi) {
        if (psi.empty())
            throw std::runtime_error("QopsSession: MPS transport failed (missing isometry)");
    };
    DotBlockVec psi = st_.psi0;
    visit(psi, st_.psi_bond);
    if (!st_.psi_fwd) {
        // Retained at bond 0 (backward-ending run) → transport FORWARD: Ψ_b = the White
        // transformation of Ψ_{b-1} through (Cs[b-1], Ce[b+1]) — the driver's own prediction
        // chain; the chain edges use the trivial identity isometries.
        for (int b = 1; b <= K - 2; ++b) {
            const BlockC cs = (b == 1) ? edge_blockc(/*sysSide=*/true) : loadCs(b - 1);
            const BlockC ce = (b + 1 <= K - 2) ? loadCe(b + 1) : edge_blockc(/*sysSide=*/false);
            psi = predict_forward_bs(psi, cs, ce);
            check(psi);
            visit(psi, b);
        }
    } else {
        // Retained at bond K-2 (forward-ending run) → transport BACKWARD: Ψ_{b-1} =
        // predict_backward_bs(Ψ_b, Cs[b-1], Ce[b+1]). The Cs chain is FRESH from the run's last
        // (forward) half — consistent with the stored L blocks the measurement reads.
        for (int b = K - 2; b >= 1; --b) {
            const BlockC cs = (b == 1) ? edge_blockc(/*sysSide=*/true) : loadCs(b - 1);
            const BlockC ce = (b + 1 <= K - 2) ? loadCe(b + 1) : edge_blockc(/*sysSide=*/false);
            psi = predict_backward_bs(psi, cs, ce);
            check(psi);
            visit(psi, b - 1);
        }
    }
}

void QopsSession::ensure_measured() {
    if (measured_) return;
    MeasureSweep meas(true, st_.K, fd_.uhf);
    walk_bonds([&](const DotBlockVec& psi, int b) { meas.bond(psi, load_L(b), b); });
    meas.finish();  // completes the cross-rank partials, publishes + logs (rank 0)
    meas_ = qops_measurements();
    measured_ = true;
}

void QopsSession::ensure_rdm() {
    if (rdm_done_) return;
    // Multi-rank: the A/B stores are OWNED-SHARE, and an RDM element may pair an L-side and an
    // R-side 2-op factor with DIFFERENT owners — no single rank could evaluate it from its
    // share. Complete each visited block's A/B stores by the rank-ordered union merge (the key
    // sets are rank-uniform with foreign pairs EMPTY, so each pair is non-empty on exactly one
    // rank and the merge reproduces the serial store bit-for-bit); every rank then runs the
    // identical serial element kernel on identical data. Completion works on per-bond COPIES —
    // the retained stores stay owned-share (an in-place merge would also double values if a
    // block were ever merged twice). Collective: every rank must call the RDM entry points.
    const bool mpi = qops_mpi().size > 1;
    auto complete_ab = [&](RenormBlock& X) {
        // Exactly ONE contribution per pair: GPU-grown stores are owned-share (foreign pairs
        // empty), but warm-up/init blocks are REPLICATED — merging those directly would sum
        // each pair np times. Dropping every non-owned entry first makes both store kinds
        // uniform: the merge reproduces the owner's op, i.e. the serial store, bit-for-bit.
        const int rank = qops_mpi().rank;
        auto drop_foreign = [&](OpStore<std::array<int, 4>>& S) {
            for (auto& kv : S.m)
                if (qops_pair_owner(kv.first[0] * 2 + kv.first[2],
                                    kv.first[1] * 2 + kv.first[3]) != rank)
                    kv.second = BlockSparseOp();
        };
        drop_foreign(X.A);
        drop_foreign(X.B);
        std::vector<BlockSparseOp*> ops;
        for (auto& kv : X.A.m) ops.push_back(&kv.second);
        for (auto& kv : X.B.m) ops.push_back(&kv.second);
        qops_allreduce_bsops(ops);
    };
    RdmPass pass(st_.K);
    walk_bonds([&](const DotBlockVec& psi, int b) {
        // load_R first: load_L and load_R share the OOC scratch slot, and RdmPass reads both —
        // hold the R block in a local copy for the bond.
        RenormBlock Rb = load_R(b);  // copy (transient under OOC anyway)
        if (mpi) {
            complete_ab(Rb);
            RenormBlock Lb = load_L(b);  // copy — completion must not touch the retained store
            complete_ab(Lb);
            pass.bond(psi, Lb, Rb, b);
            return;
        }
        pass.bond(psi, load_L(b), Rb, b);
    });
    rdm_ = pass.finish();
    rdm_done_ = true;
}

const RdmResults& QopsSession::rdms() {
    ensure_rdm();
    return rdm_;
}

double QopsSession::measure_s2_ovlp(const std::vector<double>& ab_ovlp) {
    ensure_rdm();
    const int K = st_.K;
    if (static_cast<int>(ab_ovlp.size()) != K * K)
        throw std::runtime_error("QopsSession: ab_ovlp must be norb x norb");
    // Port of pyscf's fci.spin_op.spin_square_general with orthonormal α / β sets:
    // ovlpaa = ovlpbb = 1, ovlpab = W, ovlpba = Wᵀ.
    const std::vector<double>&daa = rdm_.dm2aa, &dab = rdm_.dm2ab, &dbb = rdm_.dm2bb;
    auto at = [&](const std::vector<double>& g, int p, int q, int r, int s) {
        return g[((static_cast<std::size_t>(p) * K + q) * K + r) * K + s];
    };
    auto W = [&](int i, int j) { return ab_ovlp[static_cast<std::size_t>(i) * K + j]; };
    double na = 0.0, nb = 0.0;
    for (int p = 0; p < K; ++p) {
        na += rdm_.dm1a[static_cast<std::size_t>(p) * K + p];
        nb += rdm_.dm1b[static_cast<std::size_t>(p) * K + p];
    }
    double ssz = 0.0;
    for (int p = 0; p < K; ++p)
        for (int r = 0; r < K; ++r)
            ssz += at(daa, p, p, r, r) - 2.0 * at(dab, p, p, r, r) + at(dbb, p, p, r, r);
    ssz = 0.25 * ssz + 0.25 * (na + nb);
    // ssxy = ½ [ Σ dm2baab[i,j,k,l]·ovlpba[i,j]·ovlpab[k,l]
    //          + Σ dm2abba[i,j,k,l]·ovlpab[i,j]·ovlpba[k,l] + n_α + n_β ]
    // with dm2abba[i,j,k,l] = −dm2ab[i,l,k,j] and dm2baab[i,j,k,l] = −dm2ab[k,j,i,l].
    double sxy = 0.0;
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j)
            for (int kk = 0; kk < K; ++kk)
                for (int l = 0; l < K; ++l) {
                    sxy -= at(dab, kk, j, i, l) * W(j, i) * W(kk, l);  // baab · ovlpba · ovlpab
                    sxy -= at(dab, i, l, kk, j) * W(i, j) * W(l, kk);  // abba · ovlpab · ovlpba
                }
    const double ssxy = 0.5 * (sxy + na + nb);
    return ssz + ssxy;
}

}  // namespace dmrg
