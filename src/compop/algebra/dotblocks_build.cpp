// Host dot-block construction: the shared factor-insert primitives (addf_ref/addf_shell,
// dot_eq, bs_block), the dense reassembly gates (materialize/materialize_env), and the two
// host builders build_sys_dotblocks / build_env_dotblocks (block, factor, fused-grow and
// shell modes). Consumers: the matvec build (comp_build.cpp), the CPU grow (renorm_block.cpp) and
// the warm-up (driver.cpp).
#include "compop/algebra/dotblocks.hpp"
#include "compop/core/coupled.hpp" // couple/coupled_labels — the dot-extended basis of a block

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/comm/mpi.hpp" // compop_pair_owner — the multi-rank S/H partial weights
#include "compop/core/site.hpp"
#include "compop/decimate/renorm_bs.hpp" // BlockC (fused-grow projection target)
#include "compop/util/cprof.hpp"

namespace compop {

// (addf_impl lives in dotblocks_internal.hpp — a template shared across operand kinds,
// kept in the header so the builders below instantiate it for owned and moved operands.)

// Borrow-fac insert (factor mode only): the fac REFERENCES the stored operator instead of
// bs_axpy-copying it — the trivial single-term facs (identity/dot-extensions of stored compop)
// would otherwise be the bulk of the per-bond fh bytes AND the build/sys+env host time. The
// consumers read through Fac::ref()/ptr() and multiply by Fac::coeff, so a borrow is
// value-identical to an owned copy. B must outlive the CompH/plan (stored RenormBlock ops, or the
// build's Y.IX/Y.PX).
void addf_ref(DotOp& O,
              const BlockSparseOp& B,
              const DenseMatrix& D,
              double coeff,
              const std::vector<SecRange>& secs,
              int M) {
    if (O.secs.empty()) {
        O.secs = secs;
        O.M = M;
    }
    Fac nf;
    nf.src = &B;
    nf.dot = D;
    nf.coeff = coeff;
    O.facs.push_back(std::move(nf));
}

// Borrow whose operand carries an open (-1)^{N_L} ket scale (see Fac::oddL): the caller has
// already folded the oP column scale into D and any PX·op = ±op·PX commutation sign into coeff.
void addf_ref_oddL(DotOp& O,
                   const BlockSparseOp& B,
                   const DenseMatrix& D,
                   double coeff,
                   const std::vector<SecRange>& secs,
                   int M) {
    if (O.secs.empty()) {
        O.secs = secs;
        O.M = M;
    }
    Fac nf;
    nf.src = &B;
    nf.dot = D;
    nf.coeff = coeff;
    nf.oddL = true;
    O.facs.push_back(std::move(nf));
}

// Shell contribution WITHOUT materializing the operand. In shell mode a fac keeps only
// the block STRUCTURE + the diagonal, so materializing full bs_diag_mul_* /
// bs_transpose products as the addf operand — O(K³) block copies whose data the shell throws
// away — would be pure waste. This inserts the contribution
// straight from the STORED source block: structure = src's (bra,ket), swapped when transposed;
// diagonal += coeff · sign(sector) · diag(src). The JW parity PX is ±1 per sector, so on a
// diagonal (bra==ket) block a left/right parity product contributes one constant sign — and a
// left+right pair squares to +1 (netpar = parL XOR parR). diag(srcᵀ) == diag(src). Values and
// accumulation order are identical to bs_axpy_shell(materialized product) → bit-identical.
void addf_shell(DotOp& O,
                const BlockSparseOp& src,
                const DenseMatrix& D,
                double coeff,
                bool transpose,
                bool netpar,
                const std::vector<SecRange>& secs,
                int M) {
    if (O.secs.empty()) {
        O.secs = secs;
        O.M = M;
    }
    Fac* tgt = nullptr;
    for (Fac& f : O.facs)
        if (!f.src && dot_eq(f.dot, D)) {
            tgt = &f;
            break;
        }
    if (!tgt) {
        Fac nf;
        nf.dot = D;
        nf.coeff = 1.0;
        O.facs.push_back(std::move(nf));
        tgt = &O.facs.back();
    }
    BlockSparseOp& dst = tgt->block;
    for (int s = 0; s < src.nblocks(); ++s) {
        const int bra = transpose ? src.ket[s] : src.bra[s];
        const int ket = transpose ? src.bra[s] : src.ket[s];
        const int r = transpose ? src.bcols(s) : src.brows(s);
        const int c = transpose ? src.brows(s) : src.bcols(s);
        int found = -1;
        for (int d = 0; d < dst.nblocks(); ++d)
            if (dst.bra[d] == bra && dst.ket[d] == ket) {
                found = d;
                break;
            }
        if (found < 0) {
            dst.bra.push_back(bra);
            dst.ket.push_back(ket);
            dst.blk.emplace_back(std::min(r, c), 1, 0.0); // compact shell (diagonal-only)
            dst.vrows.push_back(r);
            dst.vcols.push_back(c);
            found = dst.nblocks() - 1;
        }
        // Zero-weight contributions (non-owned under MPI) create the shell STRUCTURE above but
        // must not touch the source values: the read would add exactly zero, and a distributed
        // store does not hold foreign values at all.
        if (bra == ket && coeff != 0.0) { // diagonal sector → the signed diagonal (preconditioner)
            const double sign = netpar ? ((secs[bra].q.n & 1) ? -1.0 : 1.0) : 1.0;
            DenseMatrix& d = dst.blk[found];
            const DenseMatrix& m = src.blk[s];
            const int n = std::min(d.rows(), std::min(r, c));
            // Shell SOURCE (ctx-resident block-P/Q): the host block IS the diagonal (len×1) —
            // read m(i,0); the diagonal is transpose-invariant, so `transpose` needs no swap.
            if (src.shell())
                for (int i = 0; i < n; ++i)
                    d(i, 0) += coeff * sign * m(i, 0);
            else
                for (int i = 0; i < n; ++i)
                    d(i, 0) += coeff * sign * m(i, i);
        }
    }
}

int loc(const RenormBlock& X, int g) {
    for (int a = 0; a < X.e.nloc(); ++a)
        if (X.e.orbs[a] == g)
            return a;
    return -1;
}

// Exact value-equality of two dot matrices. The dots within one operator's factor list are
// produced by identical matmul()/site-op calls, so factors that share a dot are BIT-identical
// — exact equality is the correct, robust merge key (no tolerance needed).
bool dot_eq(const DenseMatrix& a, const DenseMatrix& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols())
        return false;
    const std::vector<double>& da = a.data();
    const std::vector<double>& db = b.data();
    for (std::size_t i = 0; i < da.size(); ++i)
        if (da[i] != db[i])
            return false;
    return true;
}

// Factor lists are merged by dot ON INSERT (see addf_impl) — Σ_k c_k·B_k ⊗ D = (Σ_k c_k·B_k) ⊗ D,
// collapsing the ~k (P/Q) and ~k² (S) factors that share a dot to one factor per distinct dot, which
// keeps the matvec term count (build_comp's emit iterates .facs) at O(K²).

// (BSBlock is declared in dotblocks_internal.hpp.)
BSBlock bs_block(const RenormBlock& X) {
    BSBlock b;
    b.M = X.dim();
    b.secs = sector_ranges(X.qn);
    std::vector<double> ones(b.M, 1.0), par(b.M);
    for (int i = 0; i < b.M; ++i)
        par[i] = (X.qn[i].n & 1) ? -1.0 : 1.0;
    b.IX = bs_diag(ones, b.secs);
    b.PX = bs_diag(par, b.secs);
    // H and the site cre/des are ALREADY block-sparse on RenormBlock (over X.secs == b.secs) — read
    // them directly, no dense round-trip (X.e.cre/des are empty for renormalized blocks).
    b.Hp = &X.H;
    const int nl = X.e.nloc();
    b.crep.resize(nl);
    b.desp.resize(nl);
    for (int a = 0; a < nl; ++a)
        for (int s = 0; s < 2; ++s) {
            b.crep[a][s] = &X.cre[a][s];
            b.desp[a][s] = &X.des[a][s];
        }
    return b;
}

DenseMatrix materialize(const DotOp& O) { // sys: dot least significant (index x*4+a)
    const int M = O.M;
    const DotLayout lay{n_dot_states(), M, /*sysSide=*/true};
    DenseMatrix F(lay.dim(), lay.dim(), 0.0);
    for (int a = 0; a < n_dot_states(); ++a)
        for (int b = 0; b < n_dot_states(); ++b) {
            if (!O.has(a, b))
                continue;
            const DenseMatrix blk = O.dense(a, b);
            for (int x = 0; x < M; ++x)
                for (int y = 0; y < M; ++y)
                    F(lay.flat(x, a), lay.flat(y, b)) = blk(x, y);
        }
    return F;
}

DenseMatrix materialize_env(const DotOp& O) { // env: dot most significant (index c*M+r)
    const int M = O.M;
    DenseMatrix F(4 * M, 4 * M, 0.0);
    for (int c = 0; c < n_dot_states(); ++c)
        for (int d = 0; d < n_dot_states(); ++d) {
            if (!O.has(c, d))
                continue;
            const DenseMatrix blk = O.dense(c, d);
            for (int r = 0; r < M; ++r)
                for (int rp = 0; rp < M; ++rp)
                    F(c * M + r, d * M + rp) = blk(r, rp);
        }
    return F;
}

EnvDotOps build_env_dotblocks(const RenormBlock& X,
                              int p,
                              const Integrals& ints,
                              const std::vector<int>& externals,
                              bool with_factors,
                              bool sys_normal,
                              bool both,
                              bool only_h,
                              const BlockC* projC,
                              RenormBlock* projOut,
                              bool keep_h_fold,
                              bool skip_pq,
                              bool comp_shell,
                              bool skip_s) {
    const BSBlock bx = bs_block(X);
    const bool fuse = projC != nullptr;        // project+free each operator on build (no full 4M-dim set)
    const bool borrow = with_factors && !fuse; // factor (matvec) build → borrow-facs
    // Owner gates, MATVEC BUILD ONLY (the fused grow path projects these operators — it is their
    // producer, not a consumer). The matvec's term list is owner-sliced (CompBatched::build keeps
    // exactly the terms whose pair this rank owns), so a foreign pair's dot-extended P/Q can never
    // enter this rank's µ slice: building it is O(K·k) shell reductions per pair per bond of
    // provably dead work, on every rank. The pre-created empty entries keep the downstream .at()
    // resolvable — an empty operand simply emits no Quads. Same reasoning for skip_s (see the
    // header): at np>1 the host comp-S facs are replaced wholesale by the device-formed ones.
    const bool own_pq = !fuse && compop_mpi().size > 1;
    const bool drop_s = skip_s && !fuse;
    auto addf = [&](DotOp& O, auto&& B, const DenseMatrix& D, double c) {
        addf_impl(O, std::forward<decltype(B)>(B), D, c, with_factors, bx.secs, bx.M);
    };
    // Borrow variant for the trivial single-term facs: B must be a STORED operator of X (or Y.IX/PX
    // below) — NOT a bx.* local or a computed product. Falls back to the copying addf outside the
    // factor build so the grow/materialize (blk[16]) paths are untouched.
    auto addr = [&](DotOp& O, const BlockSparseOp& B, const DenseMatrix& D, double c) {
        if (borrow)
            addf_ref(O, B, D, c, bx.secs, bx.M);
        else
            addf_impl(O, B, D, c, with_factors, bx.secs, bx.M);
    };
    // Product contribution (see build_sys_dotblocks): shell mode skips the product
    // materialization entirely (env order needs only the transpose case — parity sits in the dot).
    auto adds = [&](DotOp& O, const BlockSparseOp& src, const DenseMatrix& D, double c, bool tr, bool parL, bool parR) {
        if (O.shell_mode) {
            addf_shell(O, src, D, c, tr, parL != parR, bx.secs, bx.M);
            return;
        }
        // MPI zero-weight fast path (non-owned S contribution): keep the block structure, skip
        // the transpose + parity + axpy. Equivalent to the c==0 path below (×0 zeroes the
        // parity anyway), O(nblocks) not O(M²). Never taken at np=1 (shwp≡1).
        if (c == 0.0) {
            addf_struct(O, src, D, tr, bx.secs, bx.M);
            return;
        }
        BlockSparseOp B = tr ? bs_transpose(src) : src;
        if (parL)
            B = bs_diag_mul_left(bx.PX, B);
        if (parR)
            B = bs_diag_mul_right(B, bx.PX);
        addf_impl(O, std::move(B), D, c, with_factors, bx.secs, bx.M);
    };
    // Finalize a freshly built keyed dot-operator: fused → project Cᵀ·O·C into the pre-created
    // *projOut slot (block-sparse, M-dim) and let the local 4M-dim O die; else move it into the
    // build's own EnvDotOps map. Both write a DISTINCT, pre-created slot → safe from the parallel
    // construction loop. pre4 pre-creates the matching slot (serial, before the loop).
    auto put4 = [&](std::map<std::array<int, 4>, DotOp>& raw,
                    OpStore<std::array<int, 4>>* proj,
                    const std::array<int, 4>& k,
                    DotOp&& O) {
        if (fuse)
            proj->m.at(k) = trunc_dot_bs(O, *projC);
        else
            raw.at(k) = std::move(O);
    };
    auto pre4 =
        [&](std::map<std::array<int, 4>, DotOp>& raw, OpStore<std::array<int, 4>>* proj, const std::array<int, 4>& k) {
            if (fuse)
                proj->m[k];
            else
                raw[k];
        };
    auto put2 = [&](std::map<std::array<int, 2>, DotOp>& raw,
                    OpStore<std::array<int, 2>>* proj,
                    const std::array<int, 2>& k,
                    DotOp&& O) {
        if (fuse)
            proj->m.at(k) = trunc_dot_bs(O, *projC);
        else
            raw.at(k) = std::move(O);
    };
    auto pre2 =
        [&](std::map<std::array<int, 2>, DotOp>& raw, OpStore<std::array<int, 2>>* proj, const std::array<int, 2>& k) {
            if (fuse)
                proj->m[k];
            else
                raw[k];
        };
    const SiteOperators so = make_site_operators();
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const DenseMatrix oI = so.identity.to_dense();
    const int M = bx.M;
    const std::vector<int>& Sorb = X.e.orbs;
    // Multi-rank S/H partial assembly: 2-index-sourced contributions keep their weight only on
    // the pair's OWNER rank, replicated-sourced ones only on rank 0 — as ZERO-WEIGHT calls, so
    // the fac/block structure stays identical on every rank and the order-based rank merges
    // (build_comp's S merge, allreduce_grow_sh, the warm-up's dense-H Allreduce) can complete
    // the values. Exactly 1.0 at one rank — the serial path is bit-identical (×1.0).
    const double shw0 = (compop_mpi().size == 1 || compop_mpi().rank == 0) ? 1.0 : 0.0;
    auto shwp = [](int m1, int m2) {
        return (compop_mpi().size == 1 || compop_pair_owner(m1, m2) == compop_mpi().rank) ? 1.0 : 0.0;
    };
    // Source-owner weight for contributions whose operand is a distributed single-orbital/S store
    // entry (orbital, spin): the entry's owner carries the value, every other rank keeps the
    // zero-weight structure. Aligning contribution to store ownership is what lets the foreign
    // values disappear from host RAM; rank-0-keyed shw0 stays only for truly replicated sources
    // (IX/PX/H). Exactly 1.0 at one rank — the serial path is bit-identical.
    auto shws = [](int orb, int sp) {
        return (compop_mpi().size == 1 || compop_s_term_owner(orb, sp) == compop_mpi().rank) ? 1.0 : 0.0;
    };

    EnvDotOps Y;
    Y.M = M;
    Y.orbs = Sorb;
    Y.orbs.insert(Y.orbs.begin(), p);
    Y.qn = coupled_labels(couple(X.qn, /*sysSide=*/false));
    // Heap-owned once (ADDRESS-STABLE across the Y/CompH moves — a direct member would relocate
    // on return-by-value/move and dangle every borrow); borrow-fac targets.
    if (borrow) {
        Y.IX = std::make_shared<BlockSparseOp>(bx.IX);
        Y.PX = std::make_shared<BlockSparseOp>(bx.PX);
    }
    // Borrow-safe operand refs: in the factor build point at storage that outlives the CompH
    // (X's stored ops — bx.cre/des/H are verbatim copies of them — and *Y.IX). Outside it, bx.
    const BlockSparseOp& rIX = borrow ? *Y.IX : bx.IX;
    auto rcre = [&](int a, int s) -> const BlockSparseOp& { return borrow ? X.cre[a][s] : bx.cre(a, s); };
    auto rdes = [&](int a, int s) -> const BlockSparseOp& { return borrow ? X.des[a][s] : bx.des(a, s); };

    // only_h builds just the block Hamiltonian below (for the warm-up's truncation C) — skip the
    // cre/A/B/P/Q/S families entirely. (H uses bx.cre and X's operators, not Y's families, so this
    // is safe.) cre is still built for the full path because H's projection does not need it.
    // --- normal a† (cre): a†_p = I_X ⊗ a†_p ; a†_i = o_P ⊗ a†_i^X (p-parity left) ---
    if (!only_h) {
        for (int s = 0; s < 2; ++s)
            addr(Y.cre[{p, s}], rIX, oc[s], 1.0);
        for (int i : Sorb)
            for (int s = 0; s < 2; ++s)
                addr(Y.cre[{i, s}], rcre(loc(X, i), s), oP, 1.0);
    }

    // --- normal A=a†a†, B=a†a (i,j ∈ {p}∪X). Only when env is the SHORTER (normal) block. ---
    // Pre-create entries (serial), then fill in parallel via .at() (no map mutation, distinct DotOps).
    if (!only_h && (!sys_normal || both)) {
        CProfScope _r("dot/normalAB");
        const int no = static_cast<int>(Y.orbs.size());
        OpStore<std::array<int, 4>>*pA = fuse ? &projOut->A : nullptr, *pB = fuse ? &projOut->B : nullptr;
        // Base-only storage (KY09 §III.A) in the matvec/factor build (with_factors && !fuse): store
        // only the canonical half (μ=2·orb+spin). A is antisymmetric (A_ji^ts=−A_ij^st, A_ii=0) → keep
        // μ_i<μ_j; B is hermitian-paired (B_ji^ts=B_ij^st†) → keep μ_i≤μ_j (diagonal = number op). The
        // partners are regenerated in build_comp (A_qp⊗P_qp ≡ A_pq⊗P_pq ⇒ ×2; B_qp⊗Q_qp ≡ (B_pq⊗Q_pq)†
        // ⇒ h.c.). NOT in the fused/materialized grow path — the RenormBlock recursion + H-assembly
        // still read non-canonical A/B from the full block.
        // Base-only storage is GLOBAL — every consumer regenerates the
        // partner (fetch_A/fetch_B sign/transpose, the coupling's ×2/h.c. emission, the H
        // folds' swapped-pair iteration), so the grow/fused paths store canonical-only too.
        const bool dedup = true;
        auto lt = [&](int gi, int gj, int s, int t) { return (gi * 2 + s) < (gj * 2 + t); };
        auto le = [&](int gi, int gj, int s, int t) { return (gi * 2 + s) <= (gj * 2 + t); };
        for (int gi : Y.orbs)
            for (int gj : Y.orbs)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        if (!dedup || lt(gi, gj, s, t))
                            pre4(Y.A, pA, {gi, gj, s, t});
                        if (!dedup || le(gi, gj, s, t))
                            pre4(Y.B, pB, {gi, gj, s, t});
                    }
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (int gii = 0; gii < no; ++gii)
            for (int gjj = 0; gjj < no; ++gjj) {
                const int gi = Y.orbs[gii], gj = Y.orbs[gjj];
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const bool ip = (gi == p), jp = (gj == p);
                        const bool wantA = !dedup || lt(gi, gj, s, t);
                        const bool wantB = !dedup || le(gi, gj, s, t);
                        DotOp A, B;       // local — projected+freed (fuse) or moved into the map below
                        if (!ip && !jp) { // env order: parity in the DOT → all pure borrows
                            if (wantA)
                                addr(A, X.A.m.at({gi, gj, s, t}), oI, 1.0);
                            if (wantB)
                                addr(B, X.B.m.at({gi, gj, s, t}), oI, 1.0);
                        }
                        else if (ip && !jp) {
                            if (wantA)
                                addr(A, rcre(loc(X, gj), t), matmul(oc[s], oP), 1.0);
                            if (wantB)
                                addr(B, rdes(loc(X, gj), t), matmul(oc[s], oP), 1.0);
                        }
                        else if (!ip && jp) {
                            if (wantA)
                                addr(A, rcre(loc(X, gi), s), matmul(oP, oc[t]), 1.0);
                            if (wantB)
                                addr(B, rcre(loc(X, gi), s), matmul(oP, oa[t]), 1.0);
                        }
                        else {
                            if (wantA)
                                addr(A, rIX, matmul(oc[s], oc[t]), 1.0);
                            if (wantB)
                                addr(B, rIX, matmul(oc[s], oa[t]), 1.0);
                        }
                        if (wantA)
                            put4(Y.A, pA, {gi, gj, s, t}, std::move(A));
                        if (wantB)
                            put4(Y.B, pB, {gi, gj, s, t}, std::move(B));
                    }
            }
    }

    // --- complementary P, Q (external i,j) — only when env is the complementary block.
    // skip_pq ⇒ formed from A,B by the caller (P,Q are linear in A,B — Eqs. 22-23). ---
    if (!only_h && (sys_normal || both) && !skip_pq) {
        CProfScope _r("dot/complementaryPQ");
        const int ne = static_cast<int>(externals.size());
        OpStore<std::array<int, 4>>*pP = fuse ? &projOut->P : nullptr, *pQ = fuse ? &projOut->Q : nullptr;
        // Base-only storage (KY09 §III.A), matvec/factor build only: P is antisymmetric like A
        // (P_ji^τσ=−P_ij^στ, P_ii=0) → μ_i<μ_j; Q is hermitian-paired like B (Q_ji^τσ=Q_ij^στ†) → μ_i≤μ_j.
        // Base-only storage is GLOBAL — every consumer regenerates the
        // partner (fetch_A/fetch_B sign/transpose, the coupling's ×2/h.c. emission, the H
        // folds' swapped-pair iteration), so the grow/fused paths store canonical-only too.
        const bool dedup = true;
        auto lt = [&](int i, int j, int s, int t) { return (i * 2 + s) < (j * 2 + t); };
        auto le = [&](int i, int j, int s, int t) { return (i * 2 + s) <= (j * 2 + t); };
        for (int i : externals)
            for (int j : externals)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) { // pre-create
                        if (!dedup || lt(i, j, s, t))
                            pre4(Y.P, pP, {i, j, s, t});
                        if (!dedup || le(i, j, s, t))
                            pre4(Y.Q, pQ, {i, j, s, t});
                    }
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (int ii = 0; ii < ne; ++ii)
            for (int jj = 0; jj < ne; ++jj) {
                const int i = externals[ii], j = externals[jj];
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const bool wantP = !dedup || lt(i, j, s, t);
                        const bool wantQ = !dedup || le(i, j, s, t);
                        if (!wantP && !wantQ)
                            continue;
                        if (own_pq && compop_pair_owner(i * 2 + s, j * 2 + t) != compop_mpi().rank)
                            continue; // foreign pair: sliced out of this rank's terms (see own_pq)
                        DotOp P;      // local — projected+freed (fuse) or moved into the map below
                        if (wantP) {
                            addr(P, X.P.m.at({i, j, s, t}), oI, 1.0); // trivial (borrowed, uploaded)
                            P.shell_mode = comp_shell; // the reductions below are GPU-formed → shell them
                            for (int l : Sorb) {       // k=p
                                const double v = ints.v(i, p, j, l, s, t);
                                if (v != 0.0)
                                    addf(P, bx.des(loc(X, l), t), matmul(oP, oa[s]), 0.5 * v);
                            }
                            for (int k : Sorb) { // l=p
                                const double v = ints.v(i, k, j, p, s, t);
                                if (v != 0.0)
                                    addf(P, bx.des(loc(X, k), s), matmul(oa[t], oP), 0.5 * v);
                            }
                            const double v = ints.v(i, p, j, p, s, t);
                            if (v != 0.0)
                                addf(P, bx.IX, matmul(oa[t], oa[s]), 0.5 * v);
                        }

                        DotOp Q; // local — projected+freed (fuse) or moved into the map below
                        if (wantQ) {
                            addr(Q, X.Q.m.at({i, j, s, t}), oI, 1.0); // trivial (borrowed, uploaded)
                            Q.shell_mode = comp_shell; // the reductions below are GPU-formed → shell them
                            if (s == t)
                                for (int lam = 0; lam < 2; ++lam) {
                                    for (int l : Sorb) { // k=p
                                        const double v = ints.v(i, j, p, l, s, lam);
                                        if (v != 0.0)
                                            addf(Q, bx.des(loc(X, l), lam), matmul(oc[lam], oP), v);
                                    }
                                    for (int k : Sorb) { // l=p
                                        const double v = ints.v(i, j, k, p, s, lam);
                                        if (v != 0.0)
                                            addf(Q, bx.cre(loc(X, k), lam), matmul(oP, oa[lam]), v);
                                    }
                                    const double vpp = ints.v(i, j, p, p, s, lam);
                                    if (vpp != 0.0)
                                        addf(Q, bx.IX, matmul(oc[lam], oa[lam]), vpp);
                                }
                            for (int l : Sorb) { // exchange k=p
                                const double v = ints.v(i, l, p, j, s, t);
                                if (v != 0.0)
                                    addf(Q, bx.des(loc(X, l), s), matmul(oc[t], oP), -v);
                            }
                            for (int k : Sorb) { // exchange l=p
                                const double v = ints.v(i, p, k, j, s, t);
                                if (v != 0.0)
                                    addf(Q, bx.cre(loc(X, k), t), matmul(oP, oa[s]), -v);
                            }
                            const double v2 = ints.v(i, p, p, j, s, t);
                            if (v2 != 0.0)
                                addf(Q, bx.IX, matmul(oc[t], oa[s]), -v2);
                        }
                        if (wantP)
                            put4(Y.P, pP, {i, j, s, t}, std::move(P));
                        if (wantQ)
                            put4(Y.Q, pQ, {i, j, s, t}, std::move(Q));
                    }
            }
    }

    // --- complementary S (external i): S is ODD → all-in-X part carries o_P. ---
    if (!only_h) {
        CProfScope _r("dot/complementaryS");
        const int ne = static_cast<int>(externals.size());
        OpStore<std::array<int, 2>>* pS = fuse ? &projOut->S : nullptr;
        for (int i : externals)
            for (int s = 0; s < 2; ++s)
                pre2(Y.S, pS, {i, s}); // pre-create; parallel loop uses .at()
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (int ii = 0; ii < ne; ++ii)
            for (int s = 0; s < 2; ++s) {
                if (drop_s)
                    continue; // the facs would be replaced wholesale (see drop_s)
                const int i = externals[ii];
                DotOp O; // local — projected+freed (fuse) or moved into the map below
                // ALL comp-S facs are GPU-formed (comp_S_recipe_env mirrors this loop) → shell them.
                // (The odd-h.c. output parity rides as the per-GEMM sign — see CompBatched::build —
                // so a zero shell never needs a column-scaled host copy.)
                // At np>1 these shell facs are DISCARDED + replaced by the device-formed S
                // (build_comp → build_comp_S_facs_env_gpu, owner-filtered + rank-merged), so the
                // ~O(K³) host bs_axpy materialization is skipped on EVERY rank (not just serially).
                O.shell_mode = comp_shell;
                addf(O, X.S.m.at({i, s}), oP, shws(i, s));
                const double hip = ints.h(i, p, s);
                if (hip != 0.0)
                    addf(O, bx.IX, oa[s], 0.5 * hip * shw0);
                for (int t = 0; t < 2; ++t) {
                    // Base-only store (KY09 §III.A): canonical hits keep the plain addf path (byte-identical);
                    // transpose partners ride adds' tr path (operand-anchored: parity AFTER transpose).
                    for (int gk : Sorb)
                        for (int gl : Sorb) { // j=p
                            const double v = ints.v(i, p, gk, gl, s, t);
                            if (v == 0.0)
                                continue;
                            const Fetched2 f = fetch_B(X, {gk, gl, t, t});
                            if (!f.op)
                                continue;
                            const double w = v * shwp(gk * 2 + t, gl * 2 + t);
                            if (f.tr)
                                adds(O, *f.op, oa[s], w, true, false, false);
                            else
                                addf(O, *f.op, oa[s], w);
                        }
                    for (int gj : Sorb)
                        for (int gl : Sorb) { // k=p
                            const double v = ints.v(i, gj, p, gl, s, t);
                            if (v == 0.0)
                                continue;
                            const Fetched2 f = fetch_A(X, {gj, gl, s, t});
                            if (f.op)
                                adds(O, *f.op, oc[t], v * f.sign * shwp(gj * 2 + s, gl * 2 + t), true, false, false);
                        }
                    for (int gj : Sorb)
                        for (int gk : Sorb) { // l=p
                            const double v = ints.v(i, gj, gk, p, s, t);
                            if (v == 0.0)
                                continue;
                            const Fetched2 f = fetch_B(X, {gk, gj, t, s});
                            if (!f.op)
                                continue;
                            const double w = -v * shwp(gk * 2 + t, gj * 2 + s);
                            if (f.tr)
                                adds(O, *f.op, oa[t], w, true, false, false);
                            else
                                addf(O, *f.op, oa[t], w);
                        }
                    for (int gj : Sorb) { // {k,l}=p
                        const double v = ints.v(i, gj, p, p, s, t);
                        if (v != 0.0)
                            addf(O, bx.des(loc(X, gj), s), matmul(matmul(oc[t], oa[t]), oP), v * shws(gj, s));
                    }
                    for (int gl : Sorb) { // {j,k}=p
                        const double v = ints.v(i, p, p, gl, s, t);
                        if (v != 0.0)
                            addf(O, bx.des(loc(X, gl), t), matmul(matmul(oc[t], oP), oa[s]), v * shws(gl, t));
                    }
                    for (int gk : Sorb) { // {j,l}=p
                        const double v = ints.v(i, p, gk, p, s, t);
                        if (v != 0.0)
                            addf(O, bx.cre(loc(X, gk), t), matmul(matmul(oP, oa[t]), oa[s]), v * shws(gk, t));
                    }
                    const double vppp = ints.v(i, p, p, p, s, t);
                    if (vppp != 0.0)
                        addf(O, bx.IX, matmul(matmul(oc[t], oa[t]), oa[s]), vppp * shw0);
                }
                put2(Y.S, pS, {i, s}, std::move(O));
            }
    }

    // --- block Hamiltonian (mirror grow_renorm_left rH). ---
    {
        const ExplicitBlock dp = build_explicit_block({p});
        // The two H head facs ARE the matvec's whole H operator (the coupling is unfolded into
        // Quads there) and its terms have no completion merge — keep them FULL in the matvec
        // build; only the grow paths (merged by allreduce_grow_sh) take the partial weight.
        const double hw = (with_factors && !fuse) ? 1.0 : shw0;
        addr(Y.H, rIX, block_hamiltonian(dp, ints), hw); // h_c2 (centre-site Hamiltonian)
        addr(Y.H, borrow ? X.H : bx.H(), oI, hw);        // H^Rb (single renormalized matrix)
        // c2<->Rb internal coupling (cre.S, S_p, A.comp_P, B.comp_Q) — env mirror of the sys relocation.
        // In the MATVEC build (with_factors && !fuse) it is NOT folded into Y.H; build_comp emits it as
        // explicit Quads reusing Rb's STORED cre/S/A/B as O^R (disk-streamable). Fused-grow / dense
        // materialize keep folding it here.
        if (!(with_factors && !fuse) || keep_h_fold) { // keep_h_fold: full folded H as facs (GPU grow)
            for (int gi : Sorb)
                for (int s = 0; s < 2; ++s) {
                    const DenseMatrix dotS = matmul(oP, comp_S(dp, ints, gi, s));
                    addf(Y.H, bx.cre(loc(X, gi), s), dotS, shws(gi, s));
                    addf(Y.H, bs_transpose(bx.cre(loc(X, gi), s)), transpose(dotS), shws(gi, s));
                }
            for (int s = 0; s < 2; ++s) {
                const DenseMatrix dotU = matmul(dp.cre[0][s], oP);
                addf(Y.H, X.S.m.at({p, s}), dotU, shws(p, s));
                addf(Y.H, bs_transpose(X.S.m.at({p, s})), transpose(dotU), shws(p, s));
            }
            for (int gi : Sorb)
                for (int gj : Sorb)
                    for (int s = 0; s < 2; ++s)
                        for (int t = 0; t < 2; ++t) {
                            // Base-only store (KY09 §III.A): A partner = sign (same matrix); the B h.c.
                            // is covered by the swapped-pair iteration; a fetched B-transpose is
                            // materialized transiently (grow/materialize path, one block at a time).
                            const double w2 = shwp(gi * 2 + s, gj * 2 + t);
                            const Fetched2 fa = fetch_A(X, {gi, gj, s, t});
                            if (fa.op) {
                                const DenseMatrix Pd = comp_P(dp, ints, gi, gj, s, t);
                                addf(Y.H, *fa.op, Pd, fa.sign * w2);
                                addf(Y.H, bs_transpose(*fa.op), transpose(Pd), fa.sign * w2);
                            }
                            const Fetched2 fb = fetch_B(X, {gi, gj, s, t});
                            if (fb.op) {
                                const DenseMatrix Qd = comp_Q(dp, ints, gi, gj, s, t);
                                if (fb.tr)
                                    addf(Y.H, bs_transpose(*fb.op), Qd, w2);
                                else
                                    addf(Y.H, *fb.op, Qd, w2);
                            }
                        }
        }
    }
    // (Factor lists are merged by dot on insert — see addf_impl — so .facs never exceeds
    // O(distinct dots) = O(K²) and no O(K³) pre-consolidation list is ever materialized.)

    // Fused grow: project the small remaining families (cre/des — built into the local Y above —
    // and the single block Hamiltonian H) into *projOut, mirroring project_env_dotblocks. A/B/P/Q/S
    // were already projected per operator. Y (the EnvDotOps) holds only cre + H here; it dies on return.
    if (fuse) {
        const int nloc = static_cast<int>(Y.orbs.size());
        projOut->cre.resize(nloc);
        projOut->des.resize(nloc);
        for (int a = 0; a < nloc; ++a) {
            const int g = Y.orbs[a];
            for (int s = 0; s < 2; ++s) {
                projOut->cre[a][s] = trunc_dot_bs(Y.cre.at({g, s}), *projC);
                projOut->des[a][s] = bs_transpose(projOut->cre[a][s]);
            }
        }
        projOut->H = trunc_dot_bs(Y.H, *projC);
    }
    return Y;
}

SysDotOps build_sys_dotblocks(const RenormBlock& X,
                              int p,
                              const Integrals& ints,
                              const std::vector<int>& externals,
                              bool with_factors,
                              bool sys_normal,
                              bool both,
                              const BlockC* projC,
                              RenormBlock* projOut,
                              bool keep_h_fold,
                              bool skip_pq,
                              bool comp_shell,
                              bool skip_s) {
    const BSBlock bx = bs_block(X);
    const bool fuse = projC != nullptr;        // project+free each operator on build (see build_env_dotblocks)
    const bool borrow = with_factors && !fuse; // factor (matvec) build → borrow-facs
    // Owner gates, MATVEC BUILD ONLY (the fused grow path projects these operators — it is their
    // producer, not a consumer). The matvec's term list is owner-sliced (CompBatched::build keeps
    // exactly the terms whose pair this rank owns), so a foreign pair's dot-extended P/Q can never
    // enter this rank's µ slice: building it is O(K·k) shell reductions per pair per bond of
    // provably dead work, on every rank. The pre-created empty entries keep the downstream .at()
    // resolvable — an empty operand simply emits no Quads. Same reasoning for skip_s (see the
    // header): at np>1 the host comp-S facs are replaced wholesale by the device-formed ones.
    const bool own_pq = !fuse && compop_mpi().size > 1;
    const bool drop_s = skip_s && !fuse;
    auto addf = [&](DotOp& O, auto&& B, const DenseMatrix& D, double c) {
        addf_impl(O, std::forward<decltype(B)>(B), D, c, with_factors, bx.secs, bx.M);
    };
    // Borrow variant for the trivial single-term facs (see build_env_dotblocks).
    auto addr = [&](DotOp& O, const BlockSparseOp& B, const DenseMatrix& D, double c) {
        if (borrow)
            addf_ref(O, B, D, c, bx.secs, bx.M);
        else
            addf_impl(O, B, D, c, with_factors, bx.secs, bx.M);
    };
    // Product contribution: src transformed by transpose/left-parity/right-parity. In shell
    // mode the product is NEVER materialized (addf_shell reads structure + signed diagonal straight
    // from src — the O(K³) product copies would dominate build.sys); otherwise (CPU oracle,
    // grow) build the product explicitly, in a fixed operation order.
    auto adds = [&](DotOp& O, const BlockSparseOp& src, const DenseMatrix& D, double c, bool tr, bool parL, bool parR) {
        if (O.shell_mode) {
            addf_shell(O, src, D, c, tr, parL != parR, bx.secs, bx.M);
            return;
        }
        // MPI zero-weight fast path (non-owned S contribution): keep the block structure, skip
        // the transpose + parity + axpy. Equivalent to the c==0 path below (×0 zeroes the
        // parity anyway), O(nblocks) not O(M²). Never taken at np=1 (shwp≡1).
        if (c == 0.0) {
            addf_struct(O, src, D, tr, bx.secs, bx.M);
            return;
        }
        BlockSparseOp B = tr ? bs_transpose(src) : src;
        if (parL)
            B = bs_diag_mul_left(bx.PX, B);
        if (parR)
            B = bs_diag_mul_right(B, bx.PX);
        addf_impl(O, std::move(B), D, c, with_factors, bx.secs, bx.M);
    };
    auto put4 = [&](std::map<std::array<int, 4>, DotOp>& raw,
                    OpStore<std::array<int, 4>>* proj,
                    const std::array<int, 4>& k,
                    DotOp&& O) {
        if (fuse)
            proj->m.at(k) = trunc_dot_bs(O, *projC);
        else
            raw.at(k) = std::move(O);
    };
    auto pre4 =
        [&](std::map<std::array<int, 4>, DotOp>& raw, OpStore<std::array<int, 4>>* proj, const std::array<int, 4>& k) {
            if (fuse)
                proj->m[k];
            else
                raw[k];
        };
    auto put2 = [&](std::map<std::array<int, 2>, DotOp>& raw,
                    OpStore<std::array<int, 2>>* proj,
                    const std::array<int, 2>& k,
                    DotOp&& O) {
        if (fuse)
            proj->m.at(k) = trunc_dot_bs(O, *projC);
        else
            raw.at(k) = std::move(O);
    };
    auto pre2 =
        [&](std::map<std::array<int, 2>, DotOp>& raw, OpStore<std::array<int, 2>>* proj, const std::array<int, 2>& k) {
            if (fuse)
                proj->m[k];
            else
                raw[k];
        };
    const SiteOperators so = make_site_operators();
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Idot = so.identity.to_dense();
    const DenseMatrix oP = so.parity.to_dense(); // c1 JW parity dot (the oddL borrow identity)
    const int M = bx.M;
    const std::vector<int>& Sorb = X.e.orbs;
    // Multi-rank S/H partial assembly: 2-index-sourced contributions keep their weight only on
    // the pair's OWNER rank, replicated-sourced ones only on rank 0 — as ZERO-WEIGHT calls, so
    // the fac/block structure stays identical on every rank and the order-based rank merges
    // (build_comp's S merge, allreduce_grow_sh, the warm-up's dense-H Allreduce) can complete
    // the values. Exactly 1.0 at one rank — the serial path is bit-identical (×1.0).
    const double shw0 = (compop_mpi().size == 1 || compop_mpi().rank == 0) ? 1.0 : 0.0;
    auto shwp = [](int m1, int m2) {
        return (compop_mpi().size == 1 || compop_pair_owner(m1, m2) == compop_mpi().rank) ? 1.0 : 0.0;
    };
    // Source-owner weight for contributions whose operand is a distributed single-orbital/S store
    // entry (orbital, spin): the entry's owner carries the value, every other rank keeps the
    // zero-weight structure. Aligning contribution to store ownership is what lets the foreign
    // values disappear from host RAM; rank-0-keyed shw0 stays only for truly replicated sources
    // (IX/PX/H). Exactly 1.0 at one rank — the serial path is bit-identical.
    auto shws = [](int orb, int sp) {
        return (compop_mpi().size == 1 || compop_s_term_owner(orb, sp) == compop_mpi().rank) ? 1.0 : 0.0;
    };

    SysDotOps Y;
    Y.M = M;
    Y.orbs = Sorb;
    Y.orbs.push_back(p);
    Y.qn = coupled_labels(couple(X.qn, /*sysSide=*/true));
    // Heap-owned once (address-stable across Y/CompH moves; see build_env_dotblocks).
    if (borrow) {
        Y.IX = std::make_shared<BlockSparseOp>(bx.IX);
        Y.PX = std::make_shared<BlockSparseOp>(bx.PX);
    }
    // Borrow-safe operand refs (see build_env_dotblocks): X's stored ops / *Y.IX / *Y.PX.
    const BlockSparseOp& rIX = borrow ? *Y.IX : bx.IX;
    const BlockSparseOp& rPX = borrow ? *Y.PX : bx.PX;
    auto rcre = [&](int a, int s) -> const BlockSparseOp& { return borrow ? X.cre[a][s] : bx.cre(a, s); };

    // --- normal a† (cre): a†_i^X ⊗ I (i∈X) ; P^X ⊗ a†_p (new site, block parity) ---
    for (int i : Sorb)
        for (int s = 0; s < 2; ++s)
            addr(Y.cre[{i, s}], rcre(loc(X, i), s), Idot, 1.0);
    for (int s = 0; s < 2; ++s)
        addr(Y.cre[{p, s}], rPX, oc[s], 1.0);

    // --- normal A=a†a†, B=a†a (i,j ∈ X ∪ {p}) — only when sys is the normal block ---
    // Pre-create the map entries (serial), then fill them in parallel: each (gi,gj,s,t) writes its
    // OWN DotOp, and .at() does not modify the map, so concurrent .at()+write is data-race-free.
    // collapse(2) over the orbital pair gives ~no^2 work units; BLAS is pinned to one thread.
    if (sys_normal || both) {
        CProfScope _r("dot/normalAB");
        const int no = static_cast<int>(Y.orbs.size());
        OpStore<std::array<int, 4>>*pA = fuse ? &projOut->A : nullptr, *pB = fuse ? &projOut->B : nullptr;
        // Base-only storage (KY09 §III.A): see build_env_dotblocks. A antisymmetric → μ_i<μ_j; B
        // hermitian-paired → μ_i≤μ_j. Matvec/factor build only; build_comp regenerates the partners.
        // Base-only storage is GLOBAL — every consumer regenerates the
        // partner (fetch_A/fetch_B sign/transpose, the coupling's ×2/h.c. emission, the H
        // folds' swapped-pair iteration), so the grow/fused paths store canonical-only too.
        const bool dedup = true;
        auto lt = [&](int gi, int gj, int s, int t) { return (gi * 2 + s) < (gj * 2 + t); };
        auto le = [&](int gi, int gj, int s, int t) { return (gi * 2 + s) <= (gj * 2 + t); };
        for (int gi : Y.orbs)
            for (int gj : Y.orbs)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        if (!dedup || lt(gi, gj, s, t))
                            pre4(Y.A, pA, {gi, gj, s, t});
                        if (!dedup || le(gi, gj, s, t))
                            pre4(Y.B, pB, {gi, gj, s, t});
                    }
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (int gii = 0; gii < no; ++gii)
            for (int gjj = 0; gjj < no; ++gjj) {
                const int gi = Y.orbs[gii], gj = Y.orbs[gjj];
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const bool ip = (gi == p), jp = (gj == p);
                        const bool wantA = !dedup || lt(gi, gj, s, t);
                        const bool wantB = !dedup || le(gi, gj, s, t);
                        DotOp A, B;       // local — projected+freed (fuse) or moved into the map below
                        if (!ip && !jp) { // pure stored-op extensions → borrows
                            if (wantA)
                                addr(A, X.A.m.at({gi, gj, s, t}), Idot, 1.0);
                            if (wantB)
                                addr(B, X.B.m.at({gi, gj, s, t}), Idot, 1.0);
                        }
                        else if (!ip && jp) {
                            // Matvec build: pure BORROW — op·PX becomes the fac's open (-1)^{N_L}
                            // ket scale (oddL) with the oP column scale folded into the dot; the
                            // grow/materialize paths keep the explicit product (their consumers
                            // read block values directly and their sources are always full).
                            if (borrow && compop_cd_device_mode()) {
                                if (wantA)
                                    addf_ref_oddL(A, bx.cre(loc(X, gi), s), oc[t], 1.0, bx.secs, bx.M);
                                if (wantB)
                                    addf_ref_oddL(B, bx.cre(loc(X, gi), s), oa[t], 1.0, bx.secs, bx.M);
                            }
                            else {
                                if (wantA)
                                    addf(A, bs_diag_mul_right(bx.cre(loc(X, gi), s), bx.PX), oc[t], 1.0);
                                if (wantB)
                                    addf(B, bs_diag_mul_right(bx.cre(loc(X, gi), s), bx.PX), oa[t], 1.0);
                            }
                        }
                        else if (ip && !jp) {
                            // PX·cre = −cre·PX and PX·des = −des·PX (odd ΔN): the commutation
                            // sign rides in coeff, the rest is the same borrow identity.
                            if (borrow && compop_cd_device_mode()) {
                                if (wantA)
                                    addf_ref_oddL(A, bx.cre(loc(X, gj), t), oc[s], -1.0, bx.secs, bx.M);
                                if (wantB)
                                    addf_ref_oddL(B, bx.des(loc(X, gj), t), oc[s], -1.0, bx.secs, bx.M);
                            }
                            else {
                                if (wantA)
                                    addf(A, bs_diag_mul_left(bx.PX, bx.cre(loc(X, gj), t)), oc[s], 1.0);
                                if (wantB)
                                    addf(B, bs_diag_mul_left(bx.PX, bx.des(loc(X, gj), t)), oc[s], 1.0);
                            }
                        }
                        else {
                            if (wantA)
                                addr(A, rIX, matmul(oc[s], oc[t]), 1.0);
                            if (wantB)
                                addr(B, rIX, matmul(oc[s], oa[t]), 1.0);
                        }
                        if (wantA)
                            put4(Y.A, pA, {gi, gj, s, t}, std::move(A));
                        if (wantB)
                            put4(Y.B, pB, {gi, gj, s, t}, std::move(B));
                    }
            }
    }

    // --- complementary P, Q (external i,j). Only when the sys is the LONGER (complementary)
    // block (paired with the env normal A,B). skip_pq ⇒ formed from A,B by the caller (P,Q are linear in A,B — Eqs.
    // 22-23). ---
    if ((!sys_normal || both) && !skip_pq) {
        CProfScope _r("dot/complementaryPQ");
        const int ne = static_cast<int>(externals.size());
        OpStore<std::array<int, 4>>*pP = fuse ? &projOut->P : nullptr, *pQ = fuse ? &projOut->Q : nullptr;
        // Base-only storage (KY09 §III.A), matvec/factor build only: P antisymmetric → μ_i<μ_j, Q
        // hermitian-paired → μ_i≤μ_j (see build_env_dotblocks for the algebra).
        // Base-only storage is GLOBAL — every consumer regenerates the
        // partner (fetch_A/fetch_B sign/transpose, the coupling's ×2/h.c. emission, the H
        // folds' swapped-pair iteration), so the grow/fused paths store canonical-only too.
        const bool dedup = true;
        auto lt = [&](int i, int j, int s, int t) { return (i * 2 + s) < (j * 2 + t); };
        auto le = [&](int i, int j, int s, int t) { return (i * 2 + s) <= (j * 2 + t); };
        for (int i : externals)
            for (int j : externals)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) { // pre-create
                        if (!dedup || lt(i, j, s, t))
                            pre4(Y.P, pP, {i, j, s, t});
                        if (!dedup || le(i, j, s, t))
                            pre4(Y.Q, pQ, {i, j, s, t});
                    }
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (int ii = 0; ii < ne; ++ii)
            for (int jj = 0; jj < ne; ++jj) {
                const int i = externals[ii], j = externals[jj];
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const bool wantP = !dedup || lt(i, j, s, t);
                        const bool wantQ = !dedup || le(i, j, s, t);
                        if (!wantP && !wantQ)
                            continue;
                        if (own_pq && compop_pair_owner(i * 2 + s, j * 2 + t) != compop_mpi().rank)
                            continue; // foreign pair: sliced out of this rank's terms (see own_pq)
                        DotOp P;      // local — projected+freed (fuse) or moved into the map below
                        if (wantP) {
                            addr(P, X.P.m.at({i, j, s, t}), Idot, 1.0); // trivial (borrowed, uploaded)
                            P.shell_mode = comp_shell; // the reductions below are GPU-formed → shell them
                            for (int gk : Sorb) {      // l=p
                                const double v = ints.v(i, gk, j, p, s, t);
                                if (v != 0.0)
                                    adds(P, bx.des(loc(X, gk), s), oa[t], 0.5 * v, false, true, false);
                            }
                            for (int gl : Sorb) { // k=p
                                const double v = ints.v(i, p, j, gl, s, t);
                                if (v != 0.0)
                                    adds(P, bx.des(loc(X, gl), t), oa[s], 0.5 * v, false, false, true);
                            }
                            const double v = ints.v(i, p, j, p, s, t);
                            if (v != 0.0)
                                addf(P, bx.IX, matmul(oa[t], oa[s]), 0.5 * v);
                        }

                        DotOp Q; // local — projected+freed (fuse) or moved into the map below
                        if (wantQ) {
                            addr(Q, X.Q.m.at({i, j, s, t}), Idot, 1.0); // trivial (borrowed, uploaded)
                            Q.shell_mode = comp_shell; // the reductions below are GPU-formed → shell them
                            if (s == t)
                                for (int lam = 0; lam < 2; ++lam) {
                                    for (int gl : Sorb) { // k=p
                                        const double v = ints.v(i, j, p, gl, s, lam);
                                        if (v != 0.0)
                                            adds(Q, bx.des(loc(X, gl), lam), oc[lam], v, false, true, false);
                                    }
                                    for (int gk : Sorb) { // l=p
                                        const double v = ints.v(i, j, gk, p, s, lam);
                                        if (v != 0.0)
                                            adds(Q, bx.cre(loc(X, gk), lam), oa[lam], v, false, false, true);
                                    }
                                    const double vpp = ints.v(i, j, p, p, s, lam);
                                    if (vpp != 0.0)
                                        addf(Q, bx.IX, matmul(oc[lam], oa[lam]), vpp);
                                }
                            for (int gl : Sorb) { // exchange k=p
                                const double v = ints.v(i, gl, p, j, s, t);
                                if (v != 0.0)
                                    adds(Q, bx.des(loc(X, gl), s), oc[t], -v, false, true, false);
                            }
                            for (int gk : Sorb) { // exchange l=p
                                const double v = ints.v(i, p, gk, j, s, t);
                                if (v != 0.0)
                                    adds(Q, bx.cre(loc(X, gk), t), oa[s], -v, false, false, true);
                            }
                            const double v2 = ints.v(i, p, p, j, s, t);
                            if (v2 != 0.0)
                                addf(Q, bx.IX, matmul(oc[t], oa[s]), -v2);
                        }
                        if (wantP)
                            put4(Y.P, pP, {i, j, s, t}, std::move(P));
                        if (wantQ)
                            put4(Y.Q, pQ, {i, j, s, t}, std::move(Q));
                    }
            }
    }

    // --- complementary S (external i), mirroring grow_renorm's rS recursion. ---
    {
        CProfScope _r("dot/complementaryS");
        const int ne = static_cast<int>(externals.size());
        OpStore<std::array<int, 2>>* pS = fuse ? &projOut->S : nullptr;
        for (int i : externals)
            for (int s = 0; s < 2; ++s)
                pre2(Y.S, pS, {i, s}); // pre-create; parallel loop uses .at()
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (int ii = 0; ii < ne; ++ii)
            for (int s = 0; s < 2; ++s) {
                if (drop_s)
                    continue; // the facs would be replaced wholesale (see drop_s)
                const int i = externals[ii];
                DotOp O; // local — projected+freed (fuse) or moved into the map below
                // At np>1 discarded + replaced by the device-formed S (build_comp_S_facs_sys_gpu,
                // owner-filtered + rank-merged) — see the env comp-S loop / build_comp's S merge.
                O.shell_mode = comp_shell;
                addf(O, X.S.m.at({i, s}), Idot, shws(i, s));
                const double hip = ints.h(i, p, s);
                if (hip != 0.0)
                    addf(O, bx.PX, oa[s], 0.5 * hip * shw0);
                for (int t = 0; t < 2; ++t) {
                    // Base-only store (KY09 §III.A): adds is operand-anchored (transpose FIRST, then parity)
                    // → a fetched B-transpose just XORs tr; parL/parR stay; A partner = sign.
                    for (int gk : Sorb)
                        for (int gl : Sorb) {
                            const double v = ints.v(i, p, gk, gl, s, t);
                            if (v == 0.0)
                                continue;
                            const Fetched2 f = fetch_B(X, {gk, gl, t, t});
                            if (f.op)
                                adds(O, *f.op, oa[s], v * shwp(gk * 2 + t, gl * 2 + t), f.tr, false, true);
                        }
                    for (int gj : Sorb)
                        for (int gl : Sorb) {
                            const double v = ints.v(i, gj, p, gl, s, t);
                            if (v == 0.0)
                                continue;
                            const Fetched2 f = fetch_A(X, {gj, gl, s, t});
                            if (f.op)
                                adds(O, *f.op, oc[t], v * f.sign * shwp(gj * 2 + s, gl * 2 + t), true, true, false);
                        }
                    for (int gj : Sorb)
                        for (int gk : Sorb) {
                            const double v = ints.v(i, gj, gk, p, s, t);
                            if (v == 0.0)
                                continue;
                            const Fetched2 f = fetch_B(X, {gk, gj, t, s});
                            if (f.op)
                                adds(O, *f.op, oa[t], -v * shwp(gk * 2 + t, gj * 2 + s), f.tr, true, false);
                        }
                    for (int gj : Sorb) {
                        const double v = ints.v(i, gj, p, p, s, t);
                        if (v != 0.0)
                            addf(O, bx.des(loc(X, gj), s), matmul(oc[t], oa[t]), v * shws(gj, s));
                    }
                    for (int gl : Sorb) {
                        const double v = ints.v(i, p, p, gl, s, t);
                        if (v != 0.0)
                            adds(O, bx.des(loc(X, gl), t), matmul(oc[t], oa[s]), v * shws(gl, t), false, true, true);
                    }
                    for (int gk : Sorb) {
                        const double v = ints.v(i, p, gk, p, s, t);
                        if (v != 0.0)
                            addf(O, bx.cre(loc(X, gk), t), matmul(oa[t], oa[s]), v * shws(gk, t));
                    }
                    const double vppp = ints.v(i, p, p, p, s, t);
                    if (vppp != 0.0)
                        addf(O, bx.PX, matmul(matmul(oc[t], oa[t]), oa[s]), vppp * shw0);
                }
                put2(Y.S, pS, {i, s}, std::move(O));
            }
    }

    // --- block Hamiltonian, mirroring grow_renorm's rH. ---
    {
        const ExplicitBlock dp = build_explicit_block({p});
        const double hw = (with_factors && !fuse) ? 1.0 : shw0; // see the env H heads
        addr(Y.H, borrow ? X.H : bx.H(), Idot, hw);             // H^Lb (single renormalized matrix)
        addr(Y.H, rIX, block_hamiltonian(dp, ints), hw);        // h_c1 (centre-site Hamiltonian)
        // Lb<->c1 internal coupling (cre.S, S_p, A.comp_P, B.comp_Q). Relocation: in the
        // MATVEC build (with_factors && !fuse) it is NOT folded into Y.H — build_comp emits it as explicit
        // Quads that REUSE Lb's STORED cre/S/A/B as O^L (disk-streamable; no copy/transpose/parity-scale)
        // with the c1 comp dots + parity carried by the odd flag / dot. So the matvec Y.H is just the two
        // facs above (single-matrix H + site H). Fused-grow (fuse) and dense-materialize (with_factors==false)
        // keep folding it here — they renormalize Y.H into the next block / compare to the dense Hd().
        if (!(with_factors && !fuse) || keep_h_fold) { // keep_h_fold: full folded H as facs (GPU grow)
            for (int gi : Sorb)
                for (int s = 0; s < 2; ++s) {
                    // Owner-gated BEFORE the product: bs_diag_mul materializes from the operand,
                    // and a foreign entry holds no values (stub under distribution).
                    if (shws(gi, s) == 0.0) {
                        addf(Y.H, bx.cre(loc(X, gi), s), comp_S(dp, ints, gi, s), 0.0);
                        addf(Y.H, bs_transpose(bx.cre(loc(X, gi), s)), transpose(comp_S(dp, ints, gi, s)), 0.0);
                        continue;
                    }
                    const BlockSparseOp Dcre = bs_diag_mul_right(bx.cre(loc(X, gi), s), bx.PX); // pcols(cre)
                    const DenseMatrix Sd = comp_S(dp, ints, gi, s);
                    addf(Y.H, Dcre, Sd, 1.0);
                    addf(Y.H, bs_transpose(Dcre), transpose(Sd), 1.0);
                }
            for (int s = 0; s < 2; ++s) {
                const DenseMatrix& dc = dp.cre[0][s];
                if (shws(p, s) == 0.0) { // owner-gated before the product (see the cre fold above)
                    addf(Y.H, X.S.m.at({p, s}), dc, 0.0);
                    addf(Y.H, bs_transpose(X.S.m.at({p, s})), transpose(dc), 0.0);
                    continue;
                }
                const BlockSparseOp Dsp = bs_diag_mul_right(X.S.m.at({p, s}), bx.PX); // pcols(S_p)
                addf(Y.H, Dsp, dc, -1.0);
                addf(Y.H, bs_transpose(Dsp), transpose(dc), -1.0);
            }
            for (int gi : Sorb)
                for (int gj : Sorb)
                    for (int s = 0; s < 2; ++s)
                        for (int t = 0; t < 2; ++t) {
                            // Base-only store (KY09 §III.A): A partner = sign (same matrix); the B h.c.
                            // is covered by the swapped-pair iteration; a fetched B-transpose is
                            // materialized transiently (grow/materialize path, one block at a time).
                            const double w2 = shwp(gi * 2 + s, gj * 2 + t);
                            const Fetched2 fa = fetch_A(X, {gi, gj, s, t});
                            if (fa.op) {
                                const DenseMatrix Pd = comp_P(dp, ints, gi, gj, s, t);
                                addf(Y.H, *fa.op, Pd, fa.sign * w2);
                                addf(Y.H, bs_transpose(*fa.op), transpose(Pd), fa.sign * w2);
                            }
                            const Fetched2 fb = fetch_B(X, {gi, gj, s, t});
                            if (fb.op) {
                                const DenseMatrix Qd = comp_Q(dp, ints, gi, gj, s, t);
                                if (fb.tr)
                                    addf(Y.H, bs_transpose(*fb.op), Qd, w2);
                                else
                                    addf(Y.H, *fb.op, Qd, w2);
                            }
                        }
        }
    }

    // (Factor lists are merged by dot on insert — see addf_impl — so .facs never exceeds
    // O(distinct dots) = O(K²) and no O(K³) pre-consolidation list is ever materialized.)

    // Fused grow: project the small remaining families (cre/des built into Y above, and H) into
    // *projOut; A/B/P/Q/S were already projected per operator. Y holds only cre + H here. (sys: the
    // dot p is the LAST orbital — Y.orbs = X.orbs ∪ {p} — matching projOut->cre's index order.)
    if (fuse) {
        const int nloc = static_cast<int>(Y.orbs.size());
        projOut->cre.resize(nloc);
        projOut->des.resize(nloc);
        for (int a = 0; a < nloc; ++a) {
            const int g = Y.orbs[a];
            for (int s = 0; s < 2; ++s) {
                projOut->cre[a][s] = trunc_dot_bs(Y.cre.at({g, s}), *projC);
                projOut->des[a][s] = bs_transpose(projOut->cre[a][s]);
            }
        }
        projOut->H = trunc_dot_bs(Y.H, *projC);
    }
    return Y;
}

} // namespace compop
