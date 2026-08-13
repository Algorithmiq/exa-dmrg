#include "qops/qops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "common/cprof.hpp"
#include "common/site.hpp"
#include "qops/cuda_gemm.hpp"  // GpuBondCtx (per-bond device-resident A,B for the P,Q forming)
#include "qops/dotblocks.hpp"
#include "qops/mpi.hpp"        // qops_pair_owner / allgather — distributed-grow A/B replication
#include "qops/serialize.hpp"  // write_bsop/read_bsop — the A/B allgather wire format
#include "qops/mpi_ops.hpp"    // qops_allreduce_bsops — S/H partial completion
#include "qops/config.hpp"     // qops_cfg — pq_stored (mode-A recursive P/Q)

namespace dmrg {

namespace {

// Embed a single-site 4x4 operator at local position `pos` of an m-site block:
// parity P on sites to the left (Jordan-Wigner string), the operator at `pos`,
// identity to the right. Site 0 is the most significant tensor factor. Matches
// build_full_hamiltonian so the two agree when the block spans all orbitals.
DenseMatrix embed(const DenseMatrix& op, int pos, int m, const DenseMatrix& P,
                  const DenseMatrix& I) {
    DenseMatrix full;
    bool started = false;
    for (int j = 0; j < m; ++j) {
        const DenseMatrix& f = (j < pos) ? P : (j == pos ? op : I);
        if (!started) {
            full = f;
            started = true;
        } else {
            full = kron(full, f);
        }
    }
    return full;
}

void add_scaled(DenseMatrix& dst, const DenseMatrix& src, double s) {
    for (std::size_t n = 0; n < dst.data().size(); ++n)
        dst.data()[n] += s * src.data()[n];
}

}  // namespace

ExplicitBlock build_explicit_block(const std::vector<int>& orbs) {
    const int m = static_cast<int>(orbs.size());
    if (m < 1 || m > 6)
        throw std::runtime_error("build_explicit_block: block size out of range");

    const SiteOperators so = make_site_operators();
    const DenseMatrix I = so.identity.to_dense();
    const DenseMatrix P = so.parity.to_dense();
    const std::array<DenseMatrix, 2> cre_site = {so.cre_up.to_dense(),
                                                 so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> des_site = {so.des_up.to_dense(),
                                                 so.des_dn.to_dense()};

    ExplicitBlock blk;
    blk.orbs = orbs;
    blk.dim = 1 << (2 * m);  // 4^m
    blk.des.resize(m);
    blk.cre.resize(m);
    for (int i = 0; i < m; ++i)
        for (int s = 0; s < 2; ++s) {
            blk.des[i][s] = embed(des_site[s], i, m, P, I);
            blk.cre[i][s] = embed(cre_site[s], i, m, P, I);
        }
    return blk;
}

ExplicitBlock grow_block(const ExplicitBlock& L, int new_orb,
                         const std::vector<int>* NL_in) {
    const SiteOperators so = make_site_operators();
    const std::array<DenseMatrix, 2> sc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> sd = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Isite = so.identity.to_dense();

    // Parity operator P^L = diag((-1)^N) on the left block. For a truncated/renormalized
    // L the basis index is not an occupation pattern, so the caller passes the correct
    // (qn-derived) particle numbers; otherwise fall back to decoding the index.
    const std::vector<int> NL = NL_in ? *NL_in : block_particle_numbers(L);
    DenseMatrix PL(L.dim, L.dim, 0.0);
    for (int i = 0; i < L.dim; ++i) PL(i, i) = (NL[i] & 1) ? -1.0 : 1.0;

    ExplicitBlock S;
    S.orbs = L.orbs;
    S.orbs.push_back(new_orb);
    const int nl = L.nloc();
    S.dim = L.dim * 4;
    S.des.resize(nl + 1);
    S.cre.resize(nl + 1);
    for (int i = 0; i < nl; ++i)
        for (int s = 0; s < 2; ++s) {
            S.des[i][s] = kron(L.des[i][s], Isite);  // a_iσ^L ⊗ I
            S.cre[i][s] = kron(L.cre[i][s], Isite);
        }
    for (int s = 0; s < 2; ++s) {
        S.des[nl][s] = kron(PL, sd[s]);  // P^L ⊗ a_pσ
        S.cre[nl][s] = kron(PL, sc[s]);
    }
    return S;
}

DenseMatrix block_hamiltonian(const ExplicitBlock& blk, const Integrals& ints) {
    const int m = blk.nloc();
    const int dim = blk.dim;
    DenseMatrix H(dim, dim, 0.0);

    // One-electron: Σ_{ij,σ} h_ij^σ a†_iσ a_jσ.
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j)
            for (int s = 0; s < 2; ++s) {
                const double hij = ints.h(blk.orbs[i], blk.orbs[j], s);
                if (hij != 0.0) add_scaled(H, matmul(blk.cre[i][s], blk.des[j][s]), hij);
            }

    // Two-electron: ½ Σ_{ijkl,στ} (ij|kl)^{στ} a†_iσ a†_kτ a_lτ a_jσ. e1 pair (i,j) → spin σ, e2 pair
    // (k,l) → spin τ. Precompute D[k][l][τ] = a†_kτ a_lτ, then G_{στ} = Σ_kl (ij|kl)^{στ}·D[k][l][τ].
    std::vector<DenseMatrix> D(static_cast<std::size_t>(m) * m * 2);
    auto Didx = [&](int k, int l, int t) { return (k * m + l) * 2 + t; };
    for (int k = 0; k < m; ++k)
        for (int l = 0; l < m; ++l)
            for (int t = 0; t < 2; ++t)
                D[Didx(k, l, t)] = matmul(blk.cre[k][t], blk.des[l][t]);

    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    DenseMatrix G(dim, dim, 0.0);
                    bool any = false;
                    for (int k = 0; k < m; ++k)
                        for (int l = 0; l < m; ++l) {
                            const double v = ints.v(blk.orbs[i], blk.orbs[j], blk.orbs[k],
                                                    blk.orbs[l], s, t);
                            if (v == 0.0) continue;
                            add_scaled(G, D[Didx(k, l, t)], v);
                            any = true;
                        }
                    if (any) add_scaled(H, matmul(matmul(blk.cre[i][s], G), blk.des[j][s]), 0.5);
                }

    return H;
}

std::vector<int> block_particle_numbers(const ExplicitBlock& blk) {
    const int m = blk.nloc();
    std::vector<int> N(blk.dim, 0);
    for (int idx = 0; idx < blk.dim; ++idx) {
        int n = 0;
        for (int j = 0; j < m; ++j)
            n += kSiteN[(idx >> (2 * (m - 1 - j))) & 3];
        N[idx] = n;
    }
    return N;
}

DenseMatrix comp_S(const ExplicitBlock& X, const Integrals& ints, int i,
                   int sigma) {
    DenseMatrix S(X.dim, X.dim, 0.0);
    const int m = X.nloc();
    // ½ Σ_{j∈X} h_ij^σ a_jσ
    for (int j = 0; j < m; ++j) {
        const double h = ints.h(i, X.orbs[j], sigma);
        if (h != 0.0) add_scaled(S, X.des[j][sigma], 0.5 * h);
    }
    // Σ_{jkl∈X,τ} (ij|kl)^{στ} a†_kτ a_lτ a_jσ. e1 pair (i,j) → σ, e2 pair (k,l) → τ.
    for (int j = 0; j < m; ++j)
        for (int k = 0; k < m; ++k)
            for (int l = 0; l < m; ++l)
                for (int t = 0; t < 2; ++t) {
                    const double v = ints.v(i, X.orbs[j], X.orbs[k], X.orbs[l], sigma, t);
                    if (v == 0.0) continue;
                    add_scaled(S, matmul(matmul(X.cre[k][t], X.des[l][t]), X.des[j][sigma]), v);
                }
    return S;
}

DenseMatrix comp_P(const ExplicitBlock& X, const Integrals& ints, int i, int j,
                   int s, int t) {
    DenseMatrix P(X.dim, X.dim, 0.0);
    const int m = X.nloc();
    // P_ij^{στ} = ½ Σ_{kl∈X} (ik|jl) a_lτ a_kσ. The ½ (flat, NOT KY09's (1−½δ_στ))
    // is correct for our UNRESTRICTED i,j,σ,τ sum: each operator pair is counted
    // twice — via (i,j,σ,τ) and (j,i,τ,σ) — so ½+½=1 for both σ=τ and σ≠τ.
    // (ik|jl)^{στ}: a_lτ a_kσ ⇒ e1 pair (i,k) → σ=s, e2 pair (j,l) → τ=t.
    for (int k = 0; k < m; ++k)
        for (int l = 0; l < m; ++l) {
            const double v = ints.v(i, X.orbs[k], j, X.orbs[l], s, t);
            if (v == 0.0) continue;
            add_scaled(P, matmul(X.des[l][t], X.des[k][s]), 0.5 * v);
        }
    return P;
}

DenseMatrix comp_Q(const ExplicitBlock& X, const Integrals& ints, int i, int j,
                   int s, int t) {
    DenseMatrix Q(X.dim, X.dim, 0.0);
    const int m = X.nloc();
    // δ_στ Σ_{kl∈X,λ} (ij|kl) a†_kλ a_lλ   (Coulomb, spin-summed). The δ_στ (pairs
    // only with the equal-spin B^{σσ}) is required for the unrestricted Σ_{στ}
    // B^{στ}⊗Q^{στ} assembly in SZ; the σ≠τ B's pair with the exchange term only.
    // Coulomb (ij|kl)^{σλ}: e1 pair (i,j) → σ=s, e2 pair (k,l) → the B^{λλ} spin λ.
    if (s == t)
        for (int k = 0; k < m; ++k)
            for (int l = 0; l < m; ++l)
                for (int lam = 0; lam < 2; ++lam) {
                    const double v = ints.v(i, j, X.orbs[k], X.orbs[l], s, lam);
                    if (v != 0.0) add_scaled(Q, matmul(X.cre[k][lam], X.des[l][lam]), v);
                }
    // − Σ_{kl∈X} (il|kj)^{στ} a†_kτ a_lσ  (exchange): e1 pair (i,l) → σ=s, e2 pair (k,j) → τ=t.
    for (int k = 0; k < m; ++k)
        for (int l = 0; l < m; ++l) {
            const double v = ints.v(i, X.orbs[l], X.orbs[k], j, s, t);
            if (v == 0.0) continue;
            add_scaled(Q, matmul(X.cre[k][t], X.des[l][s]), -v);
        }
    return Q;
}

// ===========================  Renormalized blocks  =========================

namespace {

// O' = Cᵀ O C  (truncate). Empty C (rows==0) → keep O unchanged (lossless).
DenseMatrix trunc(const DenseMatrix& O, const DenseMatrix& C) {
    if (C.rows() == 0) return O;
    return matmul(matmul(transpose(C), O), C);
}

// Kept-state quantum numbers of a truncation C: column m gets the QN of its dominant
// (largest |C(r,m)|) raw component r. rowQn holds one QN per row of C. Valid because the
// kept columns are sector-pure (sector_vecs / decimate output).
std::vector<SZ> dominant_qn(const DenseMatrix& C, const std::vector<SZ>& rowQn) {
    std::vector<SZ> qn(C.cols());
    for (int m = 0; m < C.cols(); ++m) {
        int best = 0;
        double bw = -1.0;
        for (int r = 0; r < C.rows(); ++r)
            if (std::fabs(C(r, m)) > bw) { bw = std::fabs(C(r, m)); best = r; }
        qn[m] = rowQn[best];
    }
    return qn;
}

}  // namespace

RenormBlock init_renorm_block(int orb, const Integrals& ints,
                              const std::vector<int>& externals) {
    RenormBlock B;
    B.e = build_explicit_block({orb});
    B.qn = {kSiteQN[0], kSiteQN[1], kSiteQN[2], kSiteQN[3]};
    B.setbasis();
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            // Base-only store (KY09 §III.A): same-orbital keys — A canonical iff s<t
            // (A^{ss}_ii = 0), B iff s<=t.
            if (s < t) B.A.set({orb, orb, s, t}, matmul(B.e.cre[0][s], B.e.cre[0][t]));
            if (s <= t) B.B.set({orb, orb, s, t}, matmul(B.e.cre[0][s], B.e.des[0][t]));
        }
    for (int i : externals) {
        for (int s = 0; s < 2; ++s) B.S.set({i, s}, comp_S(B.e, ints, i, s));
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    // Base-only store: P antisymmetric like A (strict), Q paired like B.
                    if (i * 2 + s < j * 2 + t) B.P.set({i, j, s, t}, comp_P(B.e, ints, i, j, s, t));
                    if (i * 2 + s <= j * 2 + t) B.Q.set({i, j, s, t}, comp_Q(B.e, ints, i, j, s, t));
                }
    }
    B.H = to_blocksparse(block_hamiltonian(B.e, ints), B.secs, B.secs, {SZ(0, 0)});
    // Block-sparse renormalized site operators (from this 1-orbital block's dense explicit ops).
    B.cre.resize(B.e.nloc());
    B.des.resize(B.e.nloc());
    for (int i = 0; i < B.e.nloc(); ++i)
        for (int s = 0; s < 2; ++s) {
            B.cre[i][s] = to_blocksparse(B.e.cre[i][s], B.secs, B.secs, {dq_cre(s)});
            // des = cre^T invariant (see RenormBlock): bit-identical to extracting e.des
            // (both copy the same dense values), and it lets the serializer skip des.
            B.des[i][s] = bs_transpose(B.cre[i][s]);
        }
    return B;
}

// Empty (vacuum) block: dimension 1, the |0> state, no orbitals. Used as the boundary
// "L block" of bond 0 (sys = vacuum ⊗ dot c1) and "R block" of bond K-2 (env = dot c2 ⊗
// vacuum), so the edge bonds become regular build_sys/env_dotblocks calls and the matvec
// covers every bond uniformly. All block operators vanish (empty orbital sums): H=0,
// and the complementary S/P/Q are 1×1 zeros for every external orbital (no a,A,B — the block
// has no orbitals). build_sys/env_dotblocks then add only the dot-site contributions.
RenormBlock init_vacuum_block(const std::vector<int>& externals) {
    RenormBlock B;
    B.e.orbs = {};   // no orbitals
    B.e.dim = 1;     // the vacuum state |0>
    B.qn = {SZ(0, 0)};
    B.setbasis();
    const DenseMatrix zero(1, 1, 0.0);
    for (int i : externals) {
        for (int s = 0; s < 2; ++s) B.S.set({i, s}, zero);
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    B.P.set({i, j, s, t}, zero);
                    B.Q.set({i, j, s, t}, zero);
                }
    }
    B.H = to_blocksparse(zero, B.secs, B.secs, {SZ(0, 0)});  // 1×1 zero; cre/des empty (no orbitals)
    return B;
}

namespace {

// Multi-rank completion of the grow's PARTIAL S/H: the grow paths assemble S/H from owned
// contribution subsets only (the CPU/dense builders via zero-weighted off-owner calls, the GPU
// grow via filter_sh_recipe); the rank-ordered union merge completes every S_p and H
// identically on every rank (the paper's "communication of Ŝp and Ĥ"). No-op at 1 rank.
void allreduce_grow_sh(RenormBlock& Y) {
    if (qops_mpi().size <= 1) return;
    std::vector<BlockSparseOp*> ops;
    for (auto& kv : Y.S.m) ops.push_back(&kv.second);
    ops.push_back(&Y.H);
    qops_allreduce_bsops(ops);
}

// Distribution audit (DMRG_QOPS_POISON_FOREIGN, np>1): overwrite the VALUES of every cre/des/S
// entry whose (orbital, spin) this rank does not own (qops_s_term_owner — the key a distributed
// store would use) with NaN, right after the block is completed. A consumer that reads a foreign
// VALUE poisons its result and the gates fail loudly — enumerating exactly the reads a
// distributed store must eliminate or transport. Structure (keys, dims, Δq) is untouched: it
// stays replicated under distribution, and the rank-uniform recipe/region enumeration and the
// zero-weight completion slots depend on it. A/B are already owned-share; H stays replicated.
// Resolved distribution mask (config.hpp dist_stores): auto = distribute everything the audit
// has cleared. Applies only to the truncating GPU grow — lossless/warm-up blocks are small and
// stay replicated.
int dist_stores_mask() {
    const int d = qops_cfg().dist_stores;
    if (qops_mpi().size <= 1) return 0;
    return d < 0 ? 3 : d;  // auto: everything the audit has cleared (S + cre/des)
}

// Distributed store split: foreign-owned entries drop their VALUES and keep a structural stub
// (keys, dims, diagonal) — the rank-uniform recipe/region enumeration reads only structure, and
// every value consumer is owner-aligned (proven by the DMRG_QOPS_POISON_FOREIGN audit). The
// owner keeps the full operator; the union of owners reconstructs everything.
void distribute_stores(RenormBlock& Y) {
    const int mask = dist_stores_mask();
    if (!mask) return;
    if (mask & 1)
        for (std::size_t a = 0; a < Y.e.orbs.size(); ++a)
            for (int s = 0; s < 2; ++s)
                if (qops_s_term_owner(Y.e.orbs[a], s) != qops_mpi().rank) {
                    if (a < Y.cre.size()) bs_to_stub(Y.cre[a][s]);
                    if (a < Y.des.size()) bs_to_stub(Y.des[a][s]);
                }
    if (mask & 2)
        for (auto& kv : Y.S.m)
            if (qops_s_term_owner(kv.first[0], kv.first[1]) != qops_mpi().rank)
                bs_to_stub(kv.second);
}

void poison_foreign_ops(RenormBlock& Y) {
    if (!qops_cfg().poison_foreign || qops_mpi().size <= 1) return;
    if (qops_cfg().debug)
        std::fprintf(stderr, "[poison] rank %d: block nloc=%zu M=%d mask=%d\n", qops_mpi().rank,
                     Y.e.orbs.size(), Y.dim(), qops_cfg().poison_foreign);
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    auto fill = [&](BlockSparseOp& op) {
        for (DenseMatrix& b : op.blk)
            std::fill(b.data().begin(), b.data().end(), qnan);
    };
    // Device mode: foreign cre/des are stubs whose only bytes are the bs_to_stub diagonals of
    // OFF-diagonal blocks — semantically dead, and provably result-inert (the device run equals
    // the host-window run exactly). Poisoning them just trips legitimate structural copies, so
    // the cd audit is a no-op here; the device design's sharp audit is the stub solve itself.
    if ((qops_cfg().poison_foreign & 1) && !qops_cd_device_mode())
        for (std::size_t a = 0; a < Y.e.orbs.size(); ++a)
            for (int s = 0; s < 2; ++s)
                if (qops_s_term_owner(Y.e.orbs[a], s) != qops_mpi().rank) {
                    // Sub-masks 4/8 poison only cre / only des — the audit's bisection knobs.
                    const int pf = qops_cfg().poison_foreign;
                    if (a < Y.cre.size() && !(pf & 8)) fill(Y.cre[a][s]);
                    if (a < Y.des.size() && !(pf & 4)) fill(Y.des[a][s]);
                }
    if (qops_cfg().poison_foreign & 2)
        for (auto& kv : Y.S.m)
            if (qops_s_term_owner(kv.first[0], kv.first[1]) != qops_mpi().rank) fill(kv.second);
}

}  // namespace

// Transient rehydration of the distributed cre/des for a consumer window that needs foreign
// VALUES (the grow's new-site cross terms; the measurement/RDM passes): each entry's owner
// broadcasts its full operator, receivers restore the values in place; des is rebuilt as the
// transpose (the grow's own invariant), halving the wire volume. The pager copy was saved in the
// localized state, so nothing hydrated ever reaches disk. Collective when active — the mask and
// the audit flag decide identically on every rank.
void qops_hydrate_cd(RenormBlock& X, bool force_host) {
    const bool audit = (qops_cfg().poison_foreign & 1) != 0;
    if (qops_mpi().size <= 1 || X.dim() == 0 || !((dist_stores_mask() & 1) || audit)) return;
    // Device mode: the per-bond device region covers every executor read — no host window. The
    // measurement hook forces the host path (its passes read host values element-wise).
    if (!force_host && qops_cd_device_mode()) return;
    if (X.cd_hydrated) return;  // window already open (the solve's window feeds the grow)

    CProfScope _h("grow/hydrate_cd");
    // ONE packed collective, NO serialization: the block STRUCTURE (keys, dims) is rank-uniform —
    // stubs keep it — so the slot layout is computable locally and only the raw VALUES move.
    // Owners memcpy their blocks into the layout, a single region sum (device collective over
    // NVLink when NCCL is up; disjoint slots + zeros = an exact broadcast) completes it, and the
    // receivers memcpy back — rebuilding des as the transpose (the grow's own invariant, halving
    // the wire). The earlier write_bsop/stringstream round-trip copied every window several times
    // through host memory and dominated the hydration cost at scale.
    const std::size_t ne = X.e.orbs.size() * 2;
    std::vector<std::size_t> off(ne + 1, 0);
    for (std::size_t i = 0; i < ne; ++i) {
        std::size_t n = 0;
        if (i / 2 < X.cre.size()) {
            const BlockSparseOp& op = X.cre[i / 2][i & 1];
            for (int x = 0; x < op.nblocks(); ++x)
                n += static_cast<std::size_t>(op.brows(x)) * op.bcols(x);
        }
        off[i + 1] = off[i] + n;
    }
    if (off[ne] == 0) { X.cd_hydrated = true; return; }
    std::vector<double> region(off[ne], 0.0);
#pragma omp parallel for schedule(dynamic, 1)
    for (long ii = 0; ii < static_cast<long>(ne); ++ii) {
        const std::size_t i = static_cast<std::size_t>(ii);
        if (i / 2 >= X.cre.size()) continue;
        if (qops_s_term_owner(X.e.orbs[i / 2], static_cast<int>(i & 1)) != qops_mpi().rank)
            continue;
        const BlockSparseOp& op = X.cre[i / 2][i & 1];  // owner's copy is FULL
        std::size_t o = off[i];
        for (int x = 0; x < op.nblocks(); ++x) {
            const std::size_t n = op.blk[x].data().size();
            std::memcpy(region.data() + o, op.blk[x].data().data(), n * sizeof(double));
            o += n;
        }
    }
    if (qops_nccl_available()) gpu_allreduce_host_region(region.data(), region.size());
    else qops_allreduce_sum(region.data(), region.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (long ii = 0; ii < static_cast<long>(ne); ++ii) {
        const std::size_t i = static_cast<std::size_t>(ii);
        if (i / 2 >= X.cre.size()) continue;
        const std::size_t a = i / 2;
        const int s2 = static_cast<int>(i & 1);
        if (qops_s_term_owner(X.e.orbs[a], s2) == qops_mpi().rank) continue;
        BlockSparseOp& op = X.cre[a][s2];
        std::size_t o = off[i];
        std::vector<const double*> dying;  // replaced stub vectors — scrub their registry keys
        for (int x = 0; x < op.nblocks(); ++x) {
            const int r = op.brows(x), c = op.bcols(x);
            DenseMatrix m(r, c, 0.0);
            std::memcpy(m.data().data(), region.data() + o,
                        static_cast<std::size_t>(r) * c * sizeof(double));
            if (!op.blk[static_cast<std::size_t>(x)].data().empty())
                dying.push_back(op.blk[static_cast<std::size_t>(x)].data().data());
            op.blk[static_cast<std::size_t>(x)] = std::move(m);
            o += static_cast<std::size_t>(r) * c;
        }
        op.vrows.clear();  // full again — no longer a stub
        op.vcols.clear();
        if (a < X.des.size()) {
            for (const DenseMatrix& b : X.des[a][s2].blk)
                if (!b.data().empty()) dying.push_back(b.data().data());
            X.des[a][s2] = bs_transpose(op);
        }
        qops_gpu_purge_host_keys(dying);
    }
    X.cd_hydrated = true;

}

// Resolved cd-device mode: hydrate the distributed cre/des into a DEVICE region instead of the
// host stores. Auto = on whenever the cre/des distribution is active (the whole point of the
// distribution is removing the foreign values from host RAM); 0 = host windows as before.
bool qops_cd_device_mode() {
    const int d = qops_cfg().cd_device;
    if (!(dist_stores_mask() & 1)) return false;
    return d < 0 ? true : d != 0;  // auto = ON (validated end to end; 0 = host windows)
}

// Device-side hydration of BOTH solve blocks into one per-bond region (cuda_gemm.hpp
// qops_cd_ctx_set): rank-uniform slot layout from the stub structure (cre slots then des slots
// per entry), owners H2D their full cre blocks, ONE region sum completes the union, a device
// transpose derives every des block from its cre block, and the STUB block pointers are
// registered — every GpuBondCtx chain resolves them as its last resort, so the matvec plan and
// the grow executor read the region while the host stores stay stubs for good. alloc_resident
// re-zeroes the region and clears the registry, so one call per bond covers both blocks.
void qops_hydrate_cd_device(const RenormBlock* A, const RenormBlock* B, GpuBondCtx& cd) {
    if (const char* cr = std::getenv("CD_REG"))
        if (std::strcmp(cr, "skip") == 0) return;  // debug: no region at all (pure stub solve)
    const RenormBlock* bl[2] = {A, B};
    // Layout pass (rank-uniform: stub dims are the true dims).
    struct Slot { const double* host; std::size_t off, n; };
    std::vector<Slot> reg;
    std::vector<std::array<long, 4>> tsegs;
    struct Fill { const double* host; std::size_t off, n; bool owned; };
    std::vector<Fill> fills;
    std::size_t tot = 0;
    for (const RenormBlock* Xp : bl) {
        if (!Xp || Xp->dim() == 0) continue;
        const RenormBlock& X = *Xp;
        for (std::size_t a = 0; a < X.cre.size() && a < X.e.orbs.size(); ++a)
            for (int sp = 0; sp < 2; ++sp) {
                const BlockSparseOp& cre = X.cre[a][sp];
                const bool owned =
                    qops_s_term_owner(X.e.orbs[a], sp) == qops_mpi().rank;
                const BlockSparseOp* des = a < X.des.size() ? &X.des[a][sp] : nullptr;
                for (int x = 0; x < cre.nblocks(); ++x) {
                    const std::size_t n =
                        static_cast<std::size_t>(cre.brows(x)) * cre.bcols(x);
                    if (!n) continue;
                    const std::size_t co = tot;
                    reg.push_back({cre.blk[x].data().data(), co, n});
                    if (owned) fills.push_back({cre.blk[x].data().data(), co, n, true});
                    tot += n;
                    if (des && x < des->nblocks()) {
                        reg.push_back({des->blk[x].data().data(), tot, n});
                        tsegs.push_back({static_cast<long>(co), static_cast<long>(tot),
                                         cre.brows(x), cre.bcols(x)});
                        tot += n;
                    }
                }
            }
    }
    cd.alloc_resident(tot);  // zeroes + clears the registry (fresh bond)
    if (!tot) return;
    double* base = cd.resident_base();
    for (const Fill& f : fills) gpu_region_h2d(base, f.off, f.host, f.n);
    gpu_allreduce_region(base, tot);  // disjoint owner slots + zeros = exact broadcast
    gpu_region_transpose(base, tsegs);
    // Debug bisection (CD_REG=cre|des): register only one family's pointers — the other falls
    // back to the host-upload path, isolating which family's consumption breaks.
    const char* creg = std::getenv("CD_REG");
    for (std::size_t i = 0; i < reg.size(); ++i) {
        if (creg) {
            const bool is_des = (i & 1) != 0;  // layout interleaves cre, des per block
            if (std::strcmp(creg, "off") == 0) continue;  // region built, nothing resolved
            if (std::strcmp(creg, "cre") == 0 && is_des) continue;
            if (std::strcmp(creg, "des") == 0 && !is_des) continue;
        }
        cd.register_resident(reg[i].host, reg[i].off);
    }
    if (std::getenv("CD_VERIFY")) {
        // Region content check (collective): rebuild the expected region on the HOST — owners
        // memcpy their full cre values into their slots, one host allreduce completes the union,
        // des slots are transposed locally — then compare against the device region download.
        // The stub stores are never touched, so the checked bond still runs off the region.
        std::vector<double> exp(tot, 0.0);
        for (const Fill& f : fills) std::memcpy(exp.data() + f.off, f.host, f.n * sizeof(double));
        qops_allreduce_sum(exp.data(), exp.size());
        for (const auto& t : tsegs) {  // des slot = transpose of the cre slot (row-major r x c)
            const long r = t[2], c = t[3];
            for (long i = 0; i < r; ++i)
                for (long j = 0; j < c; ++j)
                    exp[static_cast<std::size_t>(t[1]) + static_cast<std::size_t>(j * r + i)] =
                        exp[static_cast<std::size_t>(t[0]) + static_cast<std::size_t>(i * c + j)];
        }
        std::vector<double> back(tot);
        gpu_region_download(back.data(), cd.resident_base(), tot);
        int bad = 0;
        for (std::size_t i = 0; i < reg.size(); ++i) {
            double md = 0;
            for (std::size_t e = 0; e < reg[i].n; ++e)
                md = std::max(md, std::abs(back[reg[i].off + e] - exp[reg[i].off + e]));
            if (md > 1e-12 && bad < 12) {
                ++bad;
                std::fprintf(stderr,
                             "[cd-verify] rank %d slot %zu (%s) off=%zu n=%zu maxdiff=%.3e\n",
                             qops_mpi().rank, i, (i & 1) ? "des" : "cre", reg[i].off, reg[i].n, md);
            }
        }
        if (bad)
            std::fprintf(stderr, "[cd-verify] rank %d: %d mismatched slots of %zu\n",
                         qops_mpi().rank, bad, reg.size());
    }
    if (std::getenv("CD_REG")) {  // full-region NaN scan (post allreduce + transpose)
        std::vector<double> back(tot);
        gpu_region_download(back.data(), cd.resident_base(), tot);
        std::size_t nan = 0, zero = 0;
        for (double v : back) {
            if (std::isnan(v)) ++nan;
            if (v == 0.0) ++zero;
        }
        std::fprintf(stderr, "[cd-dev] rank %d region scan: %zu doubles, nan=%zu zero=%zu\n",
                     qops_mpi().rank, tot, nan, zero);
    }
    if (qops_cfg().debug) {  // region self-check: owner slots must round-trip exactly
        int bad = 0, checked = 0;
        std::vector<double> back;
        for (const Fill& f : fills) {
            if (checked >= 8) break;
            back.assign(f.n, 0.0);
            gpu_region_download(back.data(), cd.resident_base() + f.off, f.n);
            for (std::size_t e = 0; e < f.n; ++e)
                if (back[e] != f.host[e]) { ++bad; break; }
            ++checked;
        }
        std::fprintf(stderr, "[cd-dev] rank %d region check: %d/%d owner slots mismatch\n",
                     qops_mpi().rank, bad, checked);
    }
    if (qops_cfg().debug)
        std::fprintf(stderr, "[cd-dev] rank %d: region %.1f MB, %zu blocks registered, %zu owner slots\n",
                     qops_mpi().rank, tot * 8.0 / 1e6, reg.size(), fills.size());
}

// Scrub every stored block-data pointer of a dying RenormBlock from the live GPU registries
// (cuda_gemm.hpp qops_gpu_purge_host_keys). The OOC driver frees whole blocks mid-run, so their
// heap addresses recycle into later blocks; a stale registry entry would then resolve the new
// block's data to another operator's device values — silently.
void qops_purge_block_keys(const RenormBlock& X) {
    if (X.dim() == 0) return;
    std::vector<const double*> ks;
    auto addop = [&](const BlockSparseOp& op) {
        for (const DenseMatrix& b : op.blk)
            if (!b.data().empty()) ks.push_back(b.data().data());
    };
    for (const auto& pr : X.cre) { addop(pr[0]); addop(pr[1]); }
    for (const auto& pr : X.des) { addop(pr[0]); addop(pr[1]); }
    for (const auto& kv : X.A.m) addop(kv.second);
    for (const auto& kv : X.B.m) addop(kv.second);
    for (const auto& kv : X.P.m) addop(kv.second);
    for (const auto& kv : X.Q.m) addop(kv.second);
    for (const auto& kv : X.S.m) addop(kv.second);
    addop(X.H);
    qops_gpu_purge_host_keys(ks);
}

// Close a hydration window: foreign values fall back to NaN (audit) and stubs (distribution), so
// reads outside the window stay loud. Idempotent; no-op when neither mode is active.
void qops_localize_stores(RenormBlock& X) {
    if (X.dim() == 0) return;
    poison_foreign_ops(X);
    distribute_stores(X);
    X.cd_hydrated = false;
}

namespace {

// Shared body of the dense grow_renorm / grow_renorm_left (see qops.hpp for the algebra).
// S is the dot-extended operator set (SysDotOps / EnvDotOps — identical member layout);
// sysSide selects the C dot-slice row formula (sys: x*4+a, dot least significant; env:
// a*Dx+x, dot most significant) and the lossless materialization.
template <class DotOpsT>
RenormBlock grow_renorm_project(const DotOpsT& S, int Dx, const DenseMatrix& C, bool sysSide) {
    const bool lossless = (C.rows() == 0);
    const int Mnew = lossless ? 4 * Dx : C.cols();

    std::array<DenseMatrix, 4> Ca;  // dot-slices of C (see above)
    if (!lossless)
        for (int a = 0; a < 4; ++a) {
            Ca[a] = DenseMatrix(Dx, Mnew, 0.0);
            for (int x = 0; x < Dx; ++x)
                for (int m = 0; m < Mnew; ++m)
                    Ca[a](x, m) = C(sysSide ? x * 4 + a : a * Dx + x, m);
        }
    // Factored truncation O_Y = Σ_{a,b} C_aᵀ O_{ab} C_b — equals Cᵀ·(4·dim operator)·C
    // bit-for-bit but never materializes the 4·dim operator.
    auto trunc_dot = [&](const DotOp& O) -> DenseMatrix {
        if (lossless) return sysSide ? materialize(O) : materialize_env(O);
        DenseMatrix R(Mnew, Mnew, 0.0);
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) {
                if (!O.has(a, b)) continue;
                const DenseMatrix blk = O.dense(a, b);
                add_scaled(R, matmul(transpose(Ca[a]), matmul(blk, Ca[b])), 1.0);
            }
        return R;
    };

    RenormBlock Y;
    Y.e.orbs = S.orbs;
    Y.e.dim = Mnew;
    Y.qn = lossless ? S.qn : dominant_qn(C, S.qn);  // lossless: superblock (X ⊗ site) quanta
    Y.setbasis();  // sector ranges of the renormalized basis (set before storing ops)

    const int nloc = static_cast<int>(S.orbs.size());
    Y.cre.resize(nloc);  // block-sparse renormalized site ops (e.cre/des stay empty: no dense store)
    Y.des.resize(nloc);
    for (int a = 0; a < nloc; ++a) {
        const int g = S.orbs[a];
        for (int s = 0; s < 2; ++s) {
            Y.cre[a][s] = to_blocksparse(trunc_dot(S.cre.at({g, s})), Y.secs, Y.secs, {dq_cre(s)});
            Y.des[a][s] = bs_transpose(Y.cre[a][s]);  // des = cre† (truncation commutes with ᵀ)
        }
    }
    for (const auto& kv : S.A) Y.A.set(kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.B) Y.B.set(kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.P) Y.P.set(kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.Q) Y.Q.set(kv.first, trunc_dot(kv.second));
    for (const auto& kv : S.S) Y.S.set(kv.first, trunc_dot(kv.second));
    Y.H = to_blocksparse(trunc_dot(S.H), Y.secs, Y.secs, {SZ(0, 0)});
    { CProfScope _t("grow/mpi_reduceSH"); allreduce_grow_sh(Y); }  // MPI S/H completion (no-op serially)
    return Y;
}

}  // namespace

RenormBlock grow_renorm(const RenormBlock& X, int p, const Integrals& ints,
                        const std::vector<int>& externals, const DenseMatrix& C) {
    const SysDotOps S = build_sys_dotblocks(X, p, ints, externals, /*with_factors=*/false,
                                            /*sys_normal=*/true, /*both=*/true);
    return grow_renorm_project(S, X.dim(), C, /*sysSide=*/true);
}

RenormBlock grow_renorm_left(const RenormBlock& X, int p, const Integrals& ints,
                             const std::vector<int>& externals, const DenseMatrix& C) {
    const EnvDotOps S = build_env_dotblocks(X, p, ints, externals, /*with_factors=*/false,
                                            /*sys_normal=*/true, /*both=*/true);
    return grow_renorm_project(S, X.dim(), C, /*sysSide=*/false);
}

namespace {
// (The block-sparse per-operator projection trunc_dot_bs is declared in dotblocks.hpp and
// defined in dotblocks.cpp, next to the fused-grow build path that calls it per operator.)

// Project ALL entries of a SysDotOps/EnvDotOps operator map (key -> DotOp) through C in parallel,
// then insert the block-sparse results serially (std::map insertion is not thread-safe). The
// per-operator trunc_dot_bs projections are independent and BLAS is pinned to one thread, so this
// OpenMP loop is where grow's parallelism comes from. schedule(dynamic) balances uneven operators.
template <class SrcMap, class DstStore>
void project_map_bs(const SrcMap& src, DstStore& dst, const BlockC& C) {
    using Entry = typename SrcMap::value_type;  // std::pair<const Key, DotOp>
    std::vector<const Entry*> ents;
    ents.reserve(src.size());
    for (const Entry& e : src) ents.push_back(&e);
    std::vector<BlockSparseOp> out(ents.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < static_cast<long>(ents.size()); ++i)
        out[i] = trunc_dot_bs(ents[i]->second, C);
    for (std::size_t i = 0; i < ents.size(); ++i) dst.set(ents[i]->first, std::move(out[i]));
}
// Expand kept-basis sector ranges to a per-state QN vector (sector_ranges(qn) == keptSecs again,
// since sector_vecs leaves the kept columns sector-contiguous).
std::vector<SZ> qn_from_secs(const std::vector<SecRange>& secs, int dim) {
    std::vector<SZ> qn(dim);
    for (const SecRange& s : secs)
        for (int i = 0; i < s.len; ++i) qn[s.start + i] = s.q;
    return qn;
}
}  // namespace

RenormBlock grow_renorm_bs(const RenormBlock& X, int p, const Integrals& ints,
                           const std::vector<int>& externals, const BlockC& C) {
    if (C.empty())  // lossless (warm-up, block dim ≤ max_bond): dense grow_renorm, ops stored bs
        return grow_renorm(X, p, ints, externals, DenseMatrix());
    // FUSED build+project (the full 4·M dot-extended operator set is never materialized — it is
    // the dominant per-bond host transient at large M): set up Y's kept basis, then
    // build_sys_dotblocks projects each operator into Y the moment it is built. Y.orbs =
    // X.orbs ∪ {p} (sys dot p last), matching build_sys_dotblocks's internal orb order so the
    // cre/des index alignment is correct.
    RenormBlock Y;
    Y.e.orbs = X.e.orbs;
    Y.e.orbs.push_back(p);
    Y.e.dim = C.keptDim;
    Y.qn = qn_from_secs(C.keptSecs, C.keptDim);  // sector_ranges(Y.qn) == C.keptSecs
    Y.setbasis();
    {
        CProfScope _c("grow/construct");  // build + per-operator project, fused
        build_sys_dotblocks(X, p, ints, externals, /*with_factors=*/false,
                            /*sys_normal=*/true, /*both=*/true, &C, &Y);
    }
    { CProfScope _t("grow/mpi_reduceSH"); allreduce_grow_sh(Y); }  // MPI S/H completion (no-op serially)
    return Y;
}

RenormBlock grow_renorm_left_bs(const RenormBlock& X, int p, const Integrals& ints,
                                const std::vector<int>& externals, const BlockC& C) {
    if (C.empty()) return grow_renorm_left(X, p, ints, externals, DenseMatrix());
    // FUSED build+project (see grow_renorm_bs): Y.orbs = {p} ∪ X.orbs (env dot p first), matching
    // build_env_dotblocks's internal orb order for cre/des index alignment.
    RenormBlock Y;
    Y.e.orbs = X.e.orbs;
    Y.e.orbs.insert(Y.e.orbs.begin(), p);
    Y.e.dim = C.keptDim;
    Y.qn = qn_from_secs(C.keptSecs, C.keptDim);
    Y.setbasis();
    {
        CProfScope _c("grow/construct");  // build + per-operator project, fused
        build_env_dotblocks(X, p, ints, externals, /*with_factors=*/false,
                            /*sys_normal=*/true, /*both=*/true, /*only_h=*/false, &C, &Y);
    }
    { CProfScope _t("grow/mpi_reduceSH"); allreduce_grow_sh(Y); }  // MPI S/H completion (no-op serially)
    return Y;
}

namespace {

// Map each host A,B block of Y to its device offset in the resident stash (filled by the GPU
// projection's keep-loop, keyed {family,k0..3,bra,ket} in `layout`), so (a) this bond's P,Q
// forming and (b) the NEXT grow's projection REFERENCE the device-resident A,B instead of
// re-uploading them. Only A,B are stashed — they are the P,Q forming inputs and the bulk of
// the re-upload traffic. Bit-identical to uploading from the host (same bytes).
void register_ops_resident(const RenormBlock& Y,
                           const std::map<std::array<int, 7>, std::size_t>& layout,
                           GpuBondCtx& ctx) {
    auto reg = [&](int fam, const OpStore<std::array<int, 4>>& S) {
        for (const auto& kv : S.m) {
            const std::array<int, 4>& k = kv.first;
            const BlockSparseOp& op = kv.second;
            for (int x = 0; x < op.nblocks(); ++x) {
                auto it = layout.find({fam, k[0], k[1], k[2], k[3], op.bra[x], op.ket[x]});
                if (it != layout.end()) ctx.register_resident(op.blk[x].data().data(), it->second);
            }
        }
    };
    reg(1, Y.A);
    reg(2, Y.B);
    if (qops_cfg().pq_stored) {  // mode A: the recursive P/Q are stashed too (matvec operands)
        reg(5, Y.P);
        reg(6, Y.Q);
    }
}

// Shared body of grow_renorm_bs_gpu / grow_renorm_left_bs_gpu (contract in qops.hpp):
// device projection of ALL families directly from X's stored qops, take-out into the
// RenormBlock, A,B residency registration, optional on-device P,Q forming.
// The A/B host-offload step of the GPU grow: move the real operators into *spill (the caller's
// AbWriter streams them to disk), keep compact diagonal stubs in the block (the resident-stash
// registration happens on the stub pointers afterwards). Runs BEFORE register_ops_resident.
// GATED ON THE STASH: an op is stubbed ONLY when the device stash holds it (its blocks are in
// `layout` — all-or-nothing per grow, see the STASH_BUDGET decision) — every consumer of a stub
// (the matvec plan, the P/Q forming, the next grow's projection) reads the resident device copy,
// never host bytes. A grow whose stash did not fit keeps full host A/B (no spill, no saving —
// graceful degradation, never corruption).
void spill_ab(RenormBlock& Y, std::vector<std::pair<std::array<int, 5>, BlockSparseOp>>& spill,
              const std::map<std::array<int, 7>, std::size_t>& layout) {
    if (layout.empty()) return;  // stash skipped (VRAM budget) → keep full host A/B
    auto one = [&](int fam, OpStore<std::array<int, 4>>& S) {
        for (auto& kv : S.m) {
            if (kv.second.nblocks() == 0) continue;  // foreign/empty pairs have nothing to spill
            spill.emplace_back(std::array<int, 5>{fam, kv.first[0], kv.first[1], kv.first[2],
                                                  kv.first[3]},
                               kv.second);        // copy of the full op goes to disk
            bs_to_stub(kv.second);                // the block keeps the stub
        }
    };
    one(1, Y.A);
    one(2, Y.B);
    Y.ab_stub = true;
}

RenormBlock grow_renorm_gpu(const RenormBlock& X, int p, const Integrals& ints,
                            const std::vector<int>& externals, const BlockC& C,
                            const GpuBondCtx* in_ctx, GpuBondCtx* out_ctx,
                            const std::function<void()>& on_sources_done, bool form_pq,
                            bool sysSide,
                            std::vector<std::pair<std::array<int, 5>, BlockSparseOp>>* ab_spill) {
    if (out_ctx) out_ctx->reset();  // clear stale ping-pong contents FIRST, so even the early-return
                                    // (lossless) path leaves out_ctx empty ⇒ the caller sees no valid stash
    if (C.empty())  // lossless (warm-up): no truncation → dense grow (CPU, ops stored bs)
        return sysSide ? grow_renorm(X, p, ints, externals, DenseMatrix())
                       : grow_renorm_left(X, p, ints, externals, DenseMatrix());
    RenormBlock Y;
    Y.e.orbs = X.e.orbs;
    if (sysSide)
        Y.e.orbs.push_back(p);  // sys dot p last: X.orbs ∪ {p}
    else
        Y.e.orbs.insert(Y.e.orbs.begin(), p);  // env dot p first: {p} ∪ X.orbs
    Y.e.dim = C.keptDim;
    Y.qn = qn_from_secs(C.keptSecs, C.keptDim);
    Y.setbasis();
    const int nloc = static_cast<int>(Y.e.orbs.size());
    Y.cre.resize(nloc);
    Y.des.resize(nloc);
    // The projection leaves the just-formed A,B DEVICE-resident in abctx (for the P,Q forming
    // and the next grow); it READS in_ctx (the predecessor block's resident A,B) instead of
    // re-uploading them. abctx is the caller's out_ctx (persists to the next grow) when given,
    // else a local (dies here).
    GpuBondCtx local_abctx;
    GpuBondCtx& abctx = out_ctx ? *out_ctx : local_abctx;  // reset above; refilled by the projection
    std::map<std::array<int, 7>, std::size_t> ab_layout;
    std::map<std::array<int, 5>, BlockSparseOp> R;
    {
        CProfScope _t("grow/gpu_proj");
        // ab_spill ⇒ the offload is active: lift the stash's perf budget (the stash gates the spill).
        R = sysSide ? form_project_all_sys_gpu(X, p, ints, externals, C, &abctx, &ab_layout, in_ctx,
                                               ab_spill != nullptr)
                    : form_project_all_env_gpu(X, p, ints, externals, C, &abctx, &ab_layout, in_ctx,
                                               ab_spill != nullptr);
    }
    // X's host data is fully consumed by the projection (everything below reads R / Y / abctx);
    // let the caller free the old block NOW instead of holding it next to the fully-built Y.
    if (on_sources_done) on_sources_done();
    auto take = [&](std::array<int, 5> k) {
        auto it = R.find(k);
        return it != R.end() ? std::move(it->second) : BlockSparseOp();
    };
    for (int a = 0; a < nloc; ++a)
        for (int s = 0; s < 2; ++s) {
            Y.cre[a][s] = take({0, Y.e.orbs[a], s, 0, 0});
            Y.des[a][s] = bs_transpose(Y.cre[a][s]);
        }
    for (int gi : Y.e.orbs)
        for (int gj : Y.e.orbs)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    // Base-only store (KY09 §III.A): the recipes emit only the canonical half.
                    if (gi * 2 + s < gj * 2 + t) Y.A.set({gi, gj, s, t}, take({1, gi, gj, s, t}));
                    if (gi * 2 + s <= gj * 2 + t) Y.B.set({gi, gj, s, t}, take({2, gi, gj, s, t}));
                }
    for (int i : externals)
        for (int s = 0; s < 2; ++s) Y.S.set({i, s}, take({3, i, s, 0, 0}));
    Y.H = take({4, 0, 0, 0, 0});
    if (qops_cfg().pq_stored)  // mode A: the recursive P/Q outputs (families 5/6), owned share
        for (int gi : externals)
            for (int gj : externals)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        if (gi * 2 + s < gj * 2 + t) Y.P.set({gi, gj, s, t}, take({5, gi, gj, s, t}));
                        if (gi * 2 + s <= gj * 2 + t) Y.Q.set({gi, gj, s, t}, take({6, gi, gj, s, t}));
                    }
    // Renormalize the stored complementary qops P,Q (Eq. 19). P,Q are LINEAR in A,B (Eqs. 22-23),
    // so renormalizing them (Eqs. 15-18) equals forming them from the already-renormalized A,B —
    // the W·Astack GEMM on the GPU. The A,B it reads are the device-resident copies
    // (register_ops_resident) → no GPU→host→GPU round-trip. Bit-identical to the direct
    // Eqs.-15-18 projection; P,Q stay STORED qops.
    // Offload: stub the stash-covered A/B first (spill_ab is layout-gated), THEN register — the
    // registry keys must be the STUB pointers (they are what every later consumer looks up). The
    // stub allocations outlive the registry: the driver releases the slot's registrations at the
    // same points it frees the block (on_sources_done / the half-boundary g1_reset), so a
    // recycled address can never false-hit a live registry.
    if (ab_spill) { CProfScope _t("grow/ab_spill"); spill_ab(Y, *ab_spill, ab_layout); }
    register_ops_resident(Y, ab_layout, abctx);
    if (form_pq) {
        { CProfScope _t("grow/gpu_formP"); Y.P = form_comp_P_gpu(Y, ints, externals, &abctx); }
        { CProfScope _t("grow/gpu_formQ"); Y.Q = form_comp_Q_gpu(Y, ints, externals, &abctx); }
    }
    // Multi-rank: complete the partial S/H (contribution-distributed). The A/B stores stay
    // OWNED-SHARE — every consumer is ownership-aligned (terms, forming sources, the next
    // grow's same-pair inputs); foreign pairs keep their empty entries.
    { CProfScope _t("grow/mpi_reduceSH"); allreduce_grow_sh(Y); }
    poison_foreign_ops(Y);
    distribute_stores(Y);
    return Y;
}


}  // namespace

RenormBlock grow_renorm_bs_gpu(const RenormBlock& X, int p, const Integrals& ints,
                               const std::vector<int>& externals, const BlockC& C,
                               const GpuBondCtx* in_ctx, GpuBondCtx* out_ctx,
                               const std::function<void()>& on_sources_done, bool form_pq,
                               std::vector<std::pair<std::array<int, 5>, BlockSparseOp>>* ab_spill) {
    return grow_renorm_gpu(X, p, ints, externals, C, in_ctx, out_ctx, on_sources_done, form_pq,
                           /*sysSide=*/true, ab_spill);
}

RenormBlock grow_renorm_left_bs_gpu(const RenormBlock& X, int p, const Integrals& ints,
                                    const std::vector<int>& externals, const BlockC& C,
                                    const GpuBondCtx* in_ctx, GpuBondCtx* out_ctx,
                                    const std::function<void()>& on_sources_done, bool form_pq,
                                    std::vector<std::pair<std::array<int, 5>, BlockSparseOp>>* ab_spill) {
    return grow_renorm_gpu(X, p, ints, externals, C, in_ctx, out_ctx, on_sources_done, form_pq,
                           /*sysSide=*/false, ab_spill);
}

// Project a pre-built EnvDotOps through C → the renormalized (truncated) block. Shared by the sweep
// (grow_renorm_left_bs) and the block-sparse warm-up (which builds S once, derives C from S.H, then
// reuses this). All operators stay block-sparse (Cᵀ·O·C via trunc_dot_bs) — no dense intermediate.
RenormBlock project_env_dotblocks(const EnvDotOps& S, const BlockC& C) {
    const int Mnew = C.keptDim;
    RenormBlock Y;
    Y.e.orbs = S.orbs;
    Y.e.dim = Mnew;
    Y.qn = qn_from_secs(C.keptSecs, Mnew);
    Y.setbasis();

    const int nloc = static_cast<int>(S.orbs.size());
    Y.cre.resize(nloc);  // store the block-sparse projection DIRECTLY (no dense intermediate)
    Y.des.resize(nloc);
#pragma omp parallel for schedule(dynamic, 1)  // distinct Y.cre[a]/Y.des[a]; S.cre.at = const read
    for (int a = 0; a < nloc; ++a) {
        const int g = S.orbs[a];
        for (int s = 0; s < 2; ++s) {
            Y.cre[a][s] = trunc_dot_bs(S.cre.at({g, s}), C);
            Y.des[a][s] = bs_transpose(Y.cre[a][s]);
        }
    }
    project_map_bs(S.A, Y.A, C);  // each Cᵀ·O·C projection runs in parallel (see project_map_bs)
    project_map_bs(S.B, Y.B, C);
    project_map_bs(S.P, Y.P, C);
    project_map_bs(S.Q, Y.Q, C);
    project_map_bs(S.S, Y.S, C);
    Y.H = trunc_dot_bs(S.H, C);
    { CProfScope _t("grow/mpi_reduceSH"); allreduce_grow_sh(Y); }  // MPI S/H completion (no-op serially)
    return Y;
}

RenormBlock truncate_block(const RenormBlock& B, const DenseMatrix& C) {
    if (C.rows() == 0) return B;  // lossless
    RenormBlock Y;
    Y.e.orbs = B.e.orbs;
    Y.e.dim = C.cols();
    Y.qn = dominant_qn(C, B.qn);  // kept-state QN: dominant component of each kept column
    Y.setbasis();  // sector ranges of the truncated basis (set before storing ops)
    // Project the block-sparse site ops via dense Cᵀ O C (densify B's ops on read), store block-sparse.
    Y.des.resize(B.e.nloc());
    Y.cre.resize(B.e.nloc());
    for (int i = 0; i < B.e.nloc(); ++i)
        for (int s = 0; s < 2; ++s) {
            Y.cre[i][s] = to_blocksparse(trunc(B.cred(i, s), C), Y.secs, Y.secs, {dq_cre(s)});
            // des = cre^T is a global invariant (every producer constructs it that way);
            // deriving it here too — instead of independently projecting desd — keeps the
            // invariant exact so the serializer can regenerate des on load.
            Y.des[i][s] = bs_transpose(Y.cre[i][s]);
        }
    for (const auto& kv : B.A.m) Y.A.set(kv.first, trunc(B.A.at(kv.first), C));
    for (const auto& kv : B.B.m) Y.B.set(kv.first, trunc(B.B.at(kv.first), C));
    for (const auto& kv : B.P.m) Y.P.set(kv.first, trunc(B.P.at(kv.first), C));
    for (const auto& kv : B.Q.m) Y.Q.set(kv.first, trunc(B.Q.at(kv.first), C));
    for (const auto& kv : B.S.m) Y.S.set(kv.first, trunc(B.S.at(kv.first), C));
    Y.H = to_blocksparse(trunc(B.Hd(), C), Y.secs, Y.secs, {SZ(0, 0)});
    return Y;
}

}  // namespace dmrg
