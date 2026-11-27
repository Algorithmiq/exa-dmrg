// Copyright 2026 Algorithmiq
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Host dot-block construction: the shared factor-insert primitives (addf_ref, dot_eq, bs_block),
// the dense reassembly gates (materialize/materialize_env, expand_dot_blocks), and the two host
// builders build_sys_dotblocks / build_env_dotblocks of the normal families and H (block and factor
// modes). Consumers: the matvec build (comp_build.cpp), the dense grow (renorm_block.cpp) and the
// warm-up's block Hamiltonian (sweep/warmup.cpp).
#include "compop/algebra/dotblocks.hpp"
#include "compop/core/coupled.hpp" // couple/coupled_labels — the dot-extended basis of a block
#include "compop/dist/distribution.hpp"

#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/site.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

// (addf_impl lives in dotblocks_internal.hpp — a template shared across operand kinds,
// kept in the header so the builders below instantiate it for owned and moved operands.)

// Borrowed factor (factor mode only): references the stored operator B and keeps the scalar in
// coeff. The consumers read through Fac::ref()/ptr() and multiply by Fac::coeff, so a borrowed
// factor has the values of an owned copy. B must outlive the factor list and the plan built from it
// (the stored operators of a RenormBlock, or the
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

namespace {
// The dot-transfer blocks (block mode) are a U(1) form: an SU(2) block is built as factors only.
void require_u1_blocks(const SymmetryRules& rules, bool with_factors) {
    if (!with_factors && rules.spin_adapted())
        throw std::runtime_error("compop: the dot-transfer block build "
                                 + std::string("is not available in SU(2) mode yet"));
}
} // namespace

int loc(const RenormBlock& X, int g) {
    for (int a = 0; a < X.e.nloc(); ++a)
        if (X.e.orbs[a] == g)
            return a;
    return -1;
}

// Exact value-equality of two dot matrices. The dots within one operator's factor list are
// produced by identical matmul()/site-op calls, so factors that share a dot are bit-identical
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
    b.IX.id.set(make_op_id(X.id, Fam::IX, kViewPlain));
    b.PX.id.set(make_op_id(X.id, Fam::PX, kViewPlain));
    // H and the site cre/des are already block-sparse on RenormBlock (over X.secs == b.secs) — read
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
    const DotLayout lay{DotOp::kDots, M, /*sysSide=*/true};
    DenseMatrix F(lay.dim(), lay.dim(), 0.0);
    for (int a = 0; a < DotOp::kDots; ++a)
        for (int b = 0; b < DotOp::kDots; ++b) {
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
    for (int c = 0; c < DotOp::kDots; ++c)
        for (int d = 0; d < DotOp::kDots; ++d) {
            if (!O.has(c, d))
                continue;
            const DenseMatrix blk = O.dense(c, d);
            for (int r = 0; r < M; ++r)
                for (int rp = 0; rp < M; ++rp)
                    F(c * M + r, d * M + rp) = blk(r, rp);
        }
    return F;
}

void expand_dot_blocks(DotOp& O) {
    for (const Fac& f : O.facs) {
        if (f.oddL)
            throw std::runtime_error("expand_dot_blocks: a factor with an open block parity");
        for (int a = 0; a < DotOp::kDots; ++a)
            for (int b = 0; b < DotOp::kDots; ++b) {
                const double d = f.dot(a, b);
                if (d != 0.0)
                    bs_axpy(O.blk[DotOp::slot(a, b)], f.ref(), f.coeff * d);
            }
    }
    O.facs.clear();
}

EnvDotOps build_env_dotblocks(const RunContext& run,
                              const RenormBlock& X,
                              int p,
                              const Integrals& ints,
                              bool with_factors,
                              bool with_pairs,
                              bool only_h,
                              bool keep_h_fold) {
    require_u1_blocks(run.sym, with_factors);
    const BSBlock bx = bs_block(X);
    const bool borrow = with_factors; // factor (matvec) build → borrow-facs
    auto addf = [&](DotOp& O, auto&& B, const DenseMatrix& D, double c) {
        addf_impl(O, std::forward<decltype(B)>(B), D, c, with_factors, bx.secs, bx.M);
    };
    // Borrow variant for the trivial single-term facs: B must be a stored operator of X (or Y.IX/PX
    // below) — not a bx.* local or a computed product. Falls back to the copying addf outside the
    // factor build so the grow/materialize (blk[16]) paths are untouched.
    auto addr = [&](DotOp& O, const BlockSparseOp& B, const DenseMatrix& D, double c) {
        if (borrow)
            addf_ref(O, B, D, c, bx.secs, bx.M);
        else
            addf_impl(O, B, D, c, with_factors, bx.secs, bx.M);
    };
    const SiteOperators so = make_site_operators();
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const DenseMatrix oI = so.identity.to_dense();
    const int M = bx.M;
    const std::vector<int>& Sorb = X.e.orbs;
    // Multi-rank H partial assembly: 2-index-sourced contributions keep their weight only on
    // the pair's owner rank, replicated-sourced ones only on rank 0 — as zero-weight calls, so
    // the fac/block structure stays identical on every rank and the rank merges
    // (allreduce_grow_sh, the warm-up's dense-H Allreduce) can complete the values. Exactly 1.0
    // at one rank — the serial path is bit-identical (×1.0).
    const Distribution& dist = run.dist;
    const double shw0 = (dist.size() == 1 || dist.rank() == 0) ? 1.0 : 0.0;
    auto shwp = [&dist](int m1, int m2) {
        return (dist.size() == 1 || dist.pair_owner(m1, m2) == dist.rank()) ? 1.0 : 0.0;
    };
    // Source-owner weight for contributions whose operand is a distributed single-orbital/S store
    // entry (orbital, spin): the entry's owner carries the value, every other rank keeps the
    // zero-weight structure. Aligning contribution to store ownership is what lets the foreign
    // values disappear from host RAM; rank-0-keyed shw0 stays only for truly replicated sources
    // (IX/PX/H). Exactly 1.0 at one rank — the serial path is bit-identical.
    auto shws = [&dist](int orb, int sp) {
        return (dist.size() == 1 || dist.s_key_owner(orb, sp) == dist.rank()) ? 1.0 : 0.0;
    };

    EnvDotOps Y;
    Y.M = M;
    Y.orbs = Sorb;
    Y.orbs.insert(Y.orbs.begin(), p);
    Y.qn = coupled_labels(couple(run.sym, X.qn, /*sysSide=*/false));
    // Heap-owned once (address-stable across the Y/CompH moves — a direct member would relocate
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
    // cre/A/B families entirely. (H uses bx.cre and X's operators, not Y's families, so this
    // is safe.) cre is still built for the full path because H's projection does not need it.
    // --- normal a† (cre): a†_p = I_X ⊗ a†_p ; a†_i = o_P ⊗ a†_i^X (p-parity left) ---
    if (!only_h) {
        for (int s = 0; s < 2; ++s)
            addr(Y.cre[{p, s}], rIX, oc[s], 1.0);
        for (int i : Sorb)
            for (int s = 0; s < 2; ++s)
                addr(Y.cre[{i, s}], rcre(loc(X, i), s), oP, 1.0);
    }

    // --- normal A=a†a†, B=a†a (i,j ∈ {p}∪X). ---
    // Pre-create entries (serial), then fill in parallel via .at() (no map mutation, distinct DotOps).
    if (!only_h && with_pairs) {
        CProfScope _r("dot/normalAB");
        const int no = static_cast<int>(Y.orbs.size());
        // Base-only storage (KY09 §III.A): store only the canonical half (μ=2·orb+spin). A is
        // antisymmetric (A_ji^ts=−A_ij^st, A_ii=0) → keep μ_i<μ_j; B is hermitian-paired
        // (B_ji^ts=B_ij^st†) → keep μ_i≤μ_j (diagonal = number op). Every consumer regenerates the
        // partner (build_comp: A_qp⊗P_qp ≡ A_pq⊗P_pq ⇒ ×2, B_qp⊗Q_qp ≡ (B_pq⊗Q_pq)† ⇒ h.c.;
        // fetch_A/fetch_B sign/transpose; the H folds' swapped-pair iteration).
        const bool dedup = true;
        auto lt = [&](int gi, int gj, int s, int t) { return (gi * 2 + s) < (gj * 2 + t); };
        auto le = [&](int gi, int gj, int s, int t) { return (gi * 2 + s) <= (gj * 2 + t); };
        for (int gi : Y.orbs)
            for (int gj : Y.orbs)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        if (!dedup || lt(gi, gj, s, t))
                            Y.A[{gi, gj, s, t}];
                        if (!dedup || le(gi, gj, s, t))
                            Y.B[{gi, gj, s, t}];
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
                        DotOp A, B;       // local, moved into the pre-created entry below
                        if (!ip && !jp) { // env order: parity in the dot → all pure borrows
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
                            Y.A.at({gi, gj, s, t}) = std::move(A);
                        if (wantB)
                            Y.B.at({gi, gj, s, t}) = std::move(B);
                    }
            }
    }

    // --- block Hamiltonian (mirror grow_renorm_left rH). ---
    {
        const ExplicitBlock dp = build_explicit_block({p});
        // The two H head facs are the matvec's whole H operator (the coupling is unfolded into
        // terms there) and its terms have no completion merge — keep them full in the matvec
        // build; only the dense grow and the warm-up H (both completed across ranks) take the
        // partial weight.
        const double hw = with_factors ? 1.0 : shw0;
        addr(Y.H, rIX, block_hamiltonian(dp, ints), hw); // h_c2 (centre-site Hamiltonian)
        addr(Y.H, borrow ? X.H : bx.H(), oI, hw);        // H^Rb (single renormalized matrix)
        // c2<->Rb internal coupling (cre.S, S_p, A.comp_P, B.comp_Q) — env mirror of the sys relocation.
        // In the matvec build (with_factors) it is not folded into Y.H; build_comp emits it as
        // explicit terms reusing Rb's stored cre/S/A/B as O^R (disk-streamable). The dense
        // materialize keeps folding it here.
        if (!with_factors || keep_h_fold) { // keep_h_fold: full folded H as facs (GPU grow)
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
                            const Fetched2 fa = fetch_A(run.sym, X, {gi, gj, s, t});
                            if (fa.op) {
                                const DenseMatrix Pd = comp_P(dp, ints, gi, gj, s, t);
                                addf(Y.H, *fa.op, Pd, fa.sign * w2);
                                addf(Y.H, bs_transpose(*fa.op), transpose(Pd), fa.sign * w2);
                            }
                            const Fetched2 fb = fetch_B(run.sym, X, {gi, gj, s, t});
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
    return Y;
}

SysDotOps build_sys_dotblocks(const RunContext& run,
                              const RenormBlock& X,
                              int p,
                              const Integrals& ints,
                              bool with_factors,
                              bool with_pairs,
                              bool keep_h_fold) {
    require_u1_blocks(run.sym, with_factors);
    const BSBlock bx = bs_block(X);
    const bool borrow = with_factors; // factor (matvec) build → borrow-facs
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
    const SiteOperators so = make_site_operators();
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Idot = so.identity.to_dense();
    const DenseMatrix oP = so.parity.to_dense(); // c1 JW parity dot (the oddL borrow identity)
    const int M = bx.M;
    const std::vector<int>& Sorb = X.e.orbs;
    // Multi-rank H partial assembly: 2-index-sourced contributions keep their weight only on
    // the pair's owner rank, replicated-sourced ones only on rank 0 — as zero-weight calls, so
    // the fac/block structure stays identical on every rank and the rank merges
    // (allreduce_grow_sh, the warm-up's dense-H Allreduce) can complete the values. Exactly 1.0
    // at one rank — the serial path is bit-identical (×1.0).
    const Distribution& dist = run.dist;
    const double shw0 = (dist.size() == 1 || dist.rank() == 0) ? 1.0 : 0.0;
    auto shwp = [&dist](int m1, int m2) {
        return (dist.size() == 1 || dist.pair_owner(m1, m2) == dist.rank()) ? 1.0 : 0.0;
    };
    // Source-owner weight for contributions whose operand is a distributed single-orbital/S store
    // entry (orbital, spin): the entry's owner carries the value, every other rank keeps the
    // zero-weight structure. Aligning contribution to store ownership is what lets the foreign
    // values disappear from host RAM; rank-0-keyed shw0 stays only for truly replicated sources
    // (IX/PX/H). Exactly 1.0 at one rank — the serial path is bit-identical.
    auto shws = [&dist](int orb, int sp) {
        return (dist.size() == 1 || dist.s_key_owner(orb, sp) == dist.rank()) ? 1.0 : 0.0;
    };

    SysDotOps Y;
    Y.M = M;
    Y.orbs = Sorb;
    Y.orbs.push_back(p);
    Y.qn = coupled_labels(couple(run.sym, X.qn, /*sysSide=*/true));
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

    // --- normal A=a†a†, B=a†a (i,j ∈ X ∪ {p}) ---
    // Pre-create the map entries (serial), then fill them in parallel: each (gi,gj,s,t) writes its
    // own DotOp, and .at() does not modify the map, so concurrent .at()+write is data-race-free.
    // collapse(2) over the orbital pair gives ~no^2 work units; BLAS is pinned to one thread.
    if (with_pairs) {
        CProfScope _r("dot/normalAB");
        const int no = static_cast<int>(Y.orbs.size());
        // Base-only storage (KY09 §III.A): A antisymmetric → μ_i<μ_j; B hermitian-paired → μ_i≤μ_j.
        // Every consumer regenerates the partner (see build_env_dotblocks).
        const bool dedup = true;
        auto lt = [&](int gi, int gj, int s, int t) { return (gi * 2 + s) < (gj * 2 + t); };
        auto le = [&](int gi, int gj, int s, int t) { return (gi * 2 + s) <= (gj * 2 + t); };
        for (int gi : Y.orbs)
            for (int gj : Y.orbs)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        if (!dedup || lt(gi, gj, s, t))
                            Y.A[{gi, gj, s, t}];
                        if (!dedup || le(gi, gj, s, t))
                            Y.B[{gi, gj, s, t}];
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
                        DotOp A, B;       // local, moved into the pre-created entry below
                        if (!ip && !jp) { // pure stored-op extensions → borrows
                            if (wantA)
                                addr(A, X.A.m.at({gi, gj, s, t}), Idot, 1.0);
                            if (wantB)
                                addr(B, X.B.m.at({gi, gj, s, t}), Idot, 1.0);
                        }
                        else if (!ip && jp) {
                            // Matvec build: pure borrow — op·PX becomes the fac's open (-1)^{N_L}
                            // ket scale (oddL) with the oP column scale folded into the dot; the
                            // grow/materialize paths keep the explicit product (their consumers
                            // read block values directly and their sources are always full).
                            if (borrow && cd_device_mode(run.cfg, run.comm.size)) {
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
                            if (borrow && cd_device_mode(run.cfg, run.comm.size)) {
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
                            Y.A.at({gi, gj, s, t}) = std::move(A);
                        if (wantB)
                            Y.B.at({gi, gj, s, t}) = std::move(B);
                    }
            }
    }

    // --- block Hamiltonian, mirroring grow_renorm's rH. ---
    {
        const ExplicitBlock dp = build_explicit_block({p});
        const double hw = with_factors ? 1.0 : shw0;     // see the env H heads
        addr(Y.H, borrow ? X.H : bx.H(), Idot, hw);      // H^Lb (single renormalized matrix)
        addr(Y.H, rIX, block_hamiltonian(dp, ints), hw); // h_c1 (centre-site Hamiltonian)
        // Lb<->c1 internal coupling (cre.S, S_p, A.comp_P, B.comp_Q). Relocation: in the
        // matvec build (with_factors) it is not folded into Y.H — build_comp emits it as explicit
        // terms that reuse Lb's stored cre/S/A/B as O^L (disk-streamable; no copy/transpose/parity-scale)
        // with the c1 comp dots + parity carried by the odd flag / dot. So the matvec Y.H is just the two
        // facs above (single-matrix H + site H). The dense materialize (with_factors==false) keeps
        // folding it here — it renormalizes Y.H into the next block / compares to the dense Hd().
        if (!with_factors || keep_h_fold) { // keep_h_fold: full folded H as facs (GPU grow)
            for (int gi : Sorb)
                for (int s = 0; s < 2; ++s) {
                    // Owner-gated before the product: bs_diag_mul materializes from the operand,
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
                            const Fetched2 fa = fetch_A(run.sym, X, {gi, gj, s, t});
                            if (fa.op) {
                                const DenseMatrix Pd = comp_P(dp, ints, gi, gj, s, t);
                                addf(Y.H, *fa.op, Pd, fa.sign * w2);
                                addf(Y.H, bs_transpose(*fa.op), transpose(Pd), fa.sign * w2);
                            }
                            const Fetched2 fb = fetch_B(run.sym, X, {gi, gj, s, t});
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

    return Y;
}

} // namespace compop
