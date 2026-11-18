#include "compop/heff/matvec_su2.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/explicit_su2.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/util/config.hpp"

namespace compop {
namespace {

// Reduce a side's recipe into its factor lists and keep them alive in h.ops; return the DotOps
// by (family, key) as indices into h.ops.
struct SideOps {
    std::map<std::pair<int, std::array<int, 4>>, int> idx;
};

SideOps reduce_side(SU2Heff& h,
                    const RenormBlock& X,
                    int p,
                    const Integrals& ints,
                    const std::vector<int>& externals,
                    bool sysSide,
                    bool device_forming,
                    const std::vector<char>& live) {
    // the identity/parity operands live as long as the Hamiltonian: borrowed factors and the
    // forming recipe point into them
    h.keep.push_back(std::make_shared<BSBlock>(bs_block(X)));
    const BSBlock& bx = *h.keep.back();
    // Only what the terms read: the sys side carries the normal pairs A^k/B^k (no P'/Q'), the env
    // side the complementary P'^k/Q'^k (no A^k/B^k); both carry cre, S' and H.
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_normal_recipe_su2(X, p, bx, sysSide, recipe, dots, /*with_pairs=*/sysSide);
    comp_S_recipe_su2(X, p, ints, externals, bx, sysSide, recipe, dots);
    comp_H_recipe_su2(X, p, ints, bx, sysSide, recipe, dots);
    if (!sysSide)
        comp_PQ_recipe_su2(X, p, ints, externals, bx, sysSide, recipe, dots);
    auto ops = reduce_recipe(recipe,
                             dots,
                             bx.secs,
                             bx.M,
                             /*shells=*/device_forming,
                             /*forms=*/nullptr,
                             device_forming ? &h.stacks : nullptr,
                             device_forming ? &live : nullptr);
    SideOps out;
    for (auto& [fk, O] : ops) {
        out.idx[fk] = static_cast<int>(h.ops.size());
        h.ops.push_back(std::move(O));
    }
    return out;
}

const DotOp* find(const SU2Heff& h, const SideOps& s, int fam, const std::array<int, 4>& key) {
    const auto it = s.idx.find({fam, key});
    return it == s.idx.end() ? nullptr : &h.ops[static_cast<std::size_t>(it->second)];
}

} // namespace

SU2Heff build_heff_su2(const RenormBlock& L,
                       int c1,
                       const RenormBlock& R,
                       int c2,
                       const Integrals& ints,
                       SZ target,
                       bool device_forming,
                       const Distribution& dist) {
    SU2Heff h;
    h.target = target;
    h.shells = device_forming;
    h.Lsecs = L.secs;
    h.Rsecs = R.secs;
    h.cbL = couple(L.secs, L.dim(), /*sysSide=*/true);
    h.cbR = couple(R.secs, R.dim(), /*sysSide=*/false);
    std::vector<int> sysExt = {c2};
    for (int o : R.e.orbs)
        sysExt.push_back(o);
    std::vector<int> envExt = L.e.orbs;
    envExt.push_back(c1);
    // The block sectors a wavefunction of the target reaches (a device-formed shell needs no
    // other block: no term reads it).
    std::vector<char> liveL(L.secs.size(), 0), liveR(R.secs.size(), 0);
    for (const CoupledEntry& a : h.cbL.e)
        for (const CoupledEntry& b : h.cbR.e)
            if (in_target_su2(a, b, target)) {
                liveL[static_cast<std::size_t>(a.bsec)] = 1;
                liveR[static_cast<std::size_t>(b.bsec)] = 1;
            }
    // The two dot-extended blocks as factor lists (every family the bond needs).
    const SideOps S = reduce_side(h, L, c1, ints, sysExt, /*sysSide=*/true, device_forming, liveL);
    const SideOps E = reduce_side(h, R, c2, ints, envExt, /*sysSide=*/false, device_forming, liveR);
    std::vector<int> sysOrbs = L.e.orbs;
    sysOrbs.push_back(c1);
    std::vector<int> envOrbs = R.e.orbs;
    envOrbs.insert(envOrbs.begin(), c2);

    // One µ-term per (sys factor, env factor) pair, coupled to a scalar: coefficient = the two
    // factor coefficients (the Hamiltonian scalars are folded into the complementary operators);
    // with_hc adds the literal-transpose partner. The identity on a side (H ⊗ 1, 1 ⊗ H) is a
    // null operator with an identity dot.
    auto emit = [&](const DotOp* sf, const DotOp* ef, int k, double sign, bool env_odd, bool with_hc) {
        if (!sf || !ef)
            return;
        for (const Fac& s : sf->facs)
            for (const Fac& e : ef->facs) {
                SU2Term t;
                t.OL = s.ptr();
                t.D1 = &s.dot;
                t.D2 = &e.dot;
                t.OR = e.ptr();
                t.coeff = sign * s.coeff * e.coeff;
                t.kL = s.two_k_src;
                t.kC1 = s.two_k_dot;
                t.kSys = s.two_k_out;
                t.kC2 = e.two_k_dot;
                t.kR = e.two_k_src;
                t.kEnv = e.two_k_out;
                t.swapL = s.hc_pair;
                t.swapR = e.hc_pair;
                if (t.kSys != k || t.kEnv != k)
                    throw std::runtime_error("build_heff_su2: factor rank does not match the term's coupled rank");
                t.env_odd = env_odd;
                h.terms.push_back(t);
                if (with_hc) {
                    t.hc = true;
                    h.terms.push_back(t);
                }
            }
    };
    // H_sys ⊗ 1 and 1 ⊗ H_env
    if (const DotOp* HS = find(h, S, 4, {0, 0, 0, 0}))
        for (const Fac& s : HS->facs) {
            SU2Term t;
            t.OL = s.ptr();
            t.D1 = &s.dot;
            t.coeff = s.coeff;
            t.kL = s.two_k_src;
            t.kC1 = s.two_k_dot;
            t.swapL = s.hc_pair;
            h.terms.push_back(t);
        }
    if (const DotOp* HE = find(h, E, 4, {0, 0, 0, 0}))
        for (const Fac& e : HE->facs) {
            SU2Term t;
            t.D2 = &e.dot;
            t.OR = e.ptr();
            t.coeff = e.coeff;
            t.kC2 = e.two_k_dot;
            t.kR = e.two_k_src;
            t.swapR = e.hc_pair;
            h.terms.push_back(t);
        }
    // Σ_{i ∈ sys} [a†_i ⊗ S'_i(env)]⁰ + transpose ; Σ_{i ∈ env} [S'_i(sys) ⊗ a†_i]⁰ + transpose
    for (int i : sysOrbs)
        emit(find(h, S, 0, {i, 0, 0, 0}), find(h, E, 3, {i, 0, 0, 0}), 1, 1.0, /*env_odd=*/true, true);
    for (int i : envOrbs)
        emit(find(h, S, 3, {i, 0, 0, 0}), find(h, E, 0, {i, 0, 0, 0}), 1, 1.0, /*env_odd=*/true, true);
    // Σ_{ij ∈ sys, ordered} Σ_k [A^k_ij ⊗ P'^k_ij(env)]⁰ + transpose, [B^k_ij ⊗ Q'^k_ij(env)]⁰ + transpose.
    // The stores are base-only (i <= j); the (j, i) term is the (i, j) one with both partners'
    // signs (A: (−1)^k each, P: (−1)^k each → +1; B/Q: adjoints → the transpose partner, which the
    // with_hc emission of the canonical term already is). Diagonal i = j: once, B·Q with its
    // partner, A·P (rank 0) with its partner.
    for (int i : sysOrbs)
        for (int j : sysOrbs) {
            if (i > j)
                continue;
            for (const int k : {0, 2}) {
                const double mult = (i == j) ? 1.0 : 2.0; // the (j, i) term equals the (i, j) one
                if (!(k == 2 && i == j))
                    emit(find(h, S, 1, {i, j, k, 0}), find(h, E, 5, {i, j, k, 0}), k, mult, false, true);
                emit(find(h, S, 2, {i, j, k, 0}), find(h, E, 6, {i, j, k, 0}), k, mult, false, true);
            }
        }
    // the term partition: round-robin over the (rank-uniform) list
    for (std::size_t t = 0; t < h.terms.size(); ++t)
        h.terms[t].owner = dist.position_owner(static_cast<long long>(t));
    return h;
}

namespace {

// Entry lookup by flat start offset.
struct EntryIndex {
    std::map<int, int> by_start;
    explicit EntryIndex(const CoupledBasis& cb) {
        for (int i = 0; i < static_cast<int>(cb.e.size()); ++i)
            by_start[cb.e[static_cast<std::size_t>(i)].start] = i;
    }
    const CoupledEntry& at(const CoupledBasis& cb, int start) const {
        return cb.e[static_cast<std::size_t>(by_start.at(start))];
    }
};

// Does the pair (sys entry, env entry) belong to the target sector?
} // namespace

bool in_target_su2(const CoupledEntry& a, const CoupledEntry& b, const SZ& target) {
    for (const SZ& q : fuse(a.q, b.q))
        if (q == target)
            return true;
    return false;
}

namespace {
bool in_target(const CoupledEntry& a, const CoupledEntry& b, const SZ& target) {
    return in_target_su2(a, b, target);
}
} // namespace

std::vector<EffBlock> effective_blocks_su2(const SU2Term& t, bool sysSide, const std::vector<SecRange>& secs) {
    const BlockSparseOp* O = sysSide ? t.OL : t.OR;
    const bool adjoint = sysSide ? t.trL : t.trR;
    const int two_k = sysSide ? t.kL : t.kR;
    std::vector<EffBlock> out;
    if (!O) {
        for (int s = 0; s < static_cast<int>(secs.size()); ++s) {
            const int n = secs[static_cast<std::size_t>(s)].len;
            out.push_back({s, s, nullptr, false, 1.0, n, n});
        }
        return out;
    }
    for (int b = 0; b < O->nblocks(); ++b) {
        const int sb = O->bra[static_cast<std::size_t>(b)], sk = O->ket[static_cast<std::size_t>(b)];
        const int rows = secs[static_cast<std::size_t>(sb)].len, cols = secs[static_cast<std::size_t>(sk)].len;
        // the adjoint tensor: bs_adjoint's block (bra = sk, ket = sb) = c_adj(S_sk, S_sb, k) · mᵀ;
        // the literal transpose (hc) transposes once more — an even count is the stored layout
        const double c =
            adjoint
                ? c_adj(secs[static_cast<std::size_t>(sk)].q.two_sz, secs[static_cast<std::size_t>(sb)].q.two_sz, two_k)
                : 1.0;
        const bool tr = adjoint != t.hc;
        out.push_back(
            {tr ? sk : sb, tr ? sb : sk, &O->blk[static_cast<std::size_t>(b)], tr, c, rows, cols, O->shell()});
    }
    return out;
}

double chain_weight_su2(const SU2Heff& h,
                        const SU2Term& t,
                        const CoupledEntry& e1,
                        const CoupledEntry& e2,
                        const CoupledEntry& o1,
                        const CoupledEntry& o2,
                        int lb,
                        int lk,
                        int rb,
                        int rk) {
    auto dot = [&](const DenseMatrix* D, int a, int b) {
        if (!D)
            return a == b ? 1.0 : 0.0;
        return t.hc ? (*D)(b, a) : (*D)(a, b);
    };
    const double d1 = dot(t.D1, o1.dot, e1.dot);
    const double d2 = dot(t.D2, o2.dot, e2.dot);
    if (d1 == 0.0 || d2 == 0.0)
        return 0.0;
    // Recoupling scalars of the UNTRANSPOSED chain: a side whose data is transposed (hc, or an
    // hc_pair factor) takes the swapped labels; f2 and the JW ket follow the cross hc.
    const SZ &lbq = h.Lsecs[static_cast<std::size_t>(lb)].q, &lkq = h.Lsecs[static_cast<std::size_t>(lk)].q,
             &rbq = h.Rsecs[static_cast<std::size_t>(rb)].q, &rkq = h.Rsecs[static_cast<std::size_t>(rk)].q;
    const bool sL = t.hc != t.swapL, sR = t.hc != t.swapR;
    const double f1s = sL ? block_dot_factor(t.kL, t.kC1, t.kSys, lkq, lbq, e1.dot, o1.dot, e1.q, o1.q, true)
                          : block_dot_factor(t.kL, t.kC1, t.kSys, lbq, lkq, o1.dot, e1.dot, o1.q, e1.q, true);
    const double f1e = sR ? block_dot_factor(t.kR, t.kC2, t.kEnv, rkq, rbq, e2.dot, o2.dot, e2.q, o2.q, false)
                          : block_dot_factor(t.kR, t.kC2, t.kEnv, rbq, rkq, o2.dot, e2.dot, o2.q, e2.q, false);
    const double f2 = t.hc ? term_factor(t.kSys, e1.q, o1.q, e2.q, o2.q, h.target)
                           : term_factor(t.kSys, o1.q, e1.q, o2.q, e2.q, h.target);
    const double jw = t.env_odd && (t.hc ? o1 : e1).q.is_odd() ? -1.0 : 1.0;
    return t.coeff * d1 * d2 * f1s * f1e * f2 * jw;
}

DotBlockVec canonical_psi_su2(const SU2Heff& h) {
    DotBlockVec v;
    for (const CoupledEntry& a : h.cbL.e)
        for (const CoupledEntry& b : h.cbR.e)
            if (in_target(a, b, h.target))
                v.blk[dot_pair(a.dot, b.dot)].blocks.push_back({a.start, b.start, DenseMatrix(a.len, b.len, 0.0)});
    return v;
}

DotBlockVec apply_su2(const SU2Heff& h, const DotBlockVec& psi, const Distribution& dist) {
    if (h.shells)
        throw std::runtime_error("apply_su2: the Hamiltonian's complementary factors are device-formed shells — "
                                 "it has no host values to apply");
    const EntryIndex iL(h.cbL), iR(h.cbR);
    DotBlockVec sig = canonical_psi_su2(h);
    // output block lookup: (sys start, env start) → block
    std::map<std::pair<int, int>, DenseMatrix*> out;
    for (BlockVec& bv : sig.blk)
        for (BlockVec::Blk& b : bv.blocks)
            out[{b.r0, b.c0}] = &b.m;

    const int rank = dist.rank();
    for (const SU2Term& t : h.terms) {
        if (t.owner != rank)
            continue;
        // The operator on each side as effective blocks (adjoint / literal transpose applied),
        // materialized per block here — the reference path; the device plan reads the same view.
        auto materialize = [](const std::vector<EffBlock>& eb, const std::vector<SecRange>& secs) {
            std::vector<std::tuple<int, int, DenseMatrix>> bl;
            for (const EffBlock& b : eb) {
                if (!b.m) {
                    const int n = secs[static_cast<std::size_t>(b.bra)].len;
                    DenseMatrix I(n, n, 0.0);
                    for (int x = 0; x < n; ++x)
                        I(x, x) = 1.0;
                    bl.emplace_back(b.bra, b.ket, std::move(I));
                    continue;
                }
                DenseMatrix m = b.tr ? transpose(*b.m) : *b.m;
                for (double& x : m.data())
                    x *= b.scale;
                bl.emplace_back(b.bra, b.ket, std::move(m));
            }
            return bl;
        };
        const auto BL = materialize(effective_blocks_su2(t, true, h.Lsecs), h.Lsecs);
        const auto BR = materialize(effective_blocks_su2(t, false, h.Rsecs), h.Rsecs);
        for (const BlockVec& bv : psi.blk)
            for (const BlockVec::Blk& pb : bv.blocks) {
                const CoupledEntry& e1 = iL.at(h.cbL, pb.r0);
                const CoupledEntry& e2 = iR.at(h.cbR, pb.c0);
                for (const auto& [lb, lk, Lm] : BL) {
                    if (lk != e1.bsec)
                        continue;
                    for (const auto& [rb, rk, Rm] : BR) {
                        if (rk != e2.bsec)
                            continue;
                        // every output entry (lb, c1', S_sys') × (rb, c2', S_env') in the target
                        for (const CoupledEntry& o1 : h.cbL.e) {
                            if (o1.bsec != lb)
                                continue;
                            for (const CoupledEntry& o2 : h.cbR.e) {
                                if (o2.bsec != rb || !in_target(o1, o2, h.target))
                                    continue;
                                const double w = chain_weight_su2(h, t, e1, e2, o1, o2, lb, lk, rb, rk);
                                if (w == 0.0)
                                    continue;
                                DenseMatrix* dst = out.at({o1.start, o2.start});
                                const DenseMatrix T = matmul(Lm, matmul(pb.m, transpose(Rm)));
                                for (std::size_t e = 0; e < T.data().size(); ++e)
                                    dst->data()[e] += w * T.data()[e];
                            }
                        }
                    }
                }
            }
    }
    return sig;
}

DotBlockVec diagonal_su2(const SU2Heff& h) {
    // The diagonal of every Ψ block from the term list: only chains that return to the same
    // entry pair contribute — diagonal dot transitions, the diagonal (bra == ket) operator
    // blocks, the same coupled sectors — with the same weight as in apply_su2 (a transposed
    // partner has the same diagonal as its base term, and on the diagonal the swapped labels
    // coincide with the unswapped ones).
    const EntryIndex iL(h.cbL), iR(h.cbR);
    DotBlockVec d = canonical_psi_su2(h);
    auto diag_of = [&](const BlockSparseOp* O, bool adjoint, int two_k, const std::vector<SecRange>& secs, int sec) {
        // the diagonal of the effective operator's (sec, sec) block; identity → ones
        std::vector<double> v(static_cast<std::size_t>(secs[static_cast<std::size_t>(sec)].len), 1.0);
        if (!O)
            return v;
        std::fill(v.begin(), v.end(), 0.0);
        for (int b = 0; b < O->nblocks(); ++b)
            if (O->bra[static_cast<std::size_t>(b)] == sec && O->ket[static_cast<std::size_t>(b)] == sec) {
                const DenseMatrix& m = O->blk[static_cast<std::size_t>(b)];
                const double c = adjoint ? c_adj(secs[static_cast<std::size_t>(sec)].q.two_sz,
                                                 secs[static_cast<std::size_t>(sec)].q.two_sz,
                                                 two_k)
                                         : 1.0;
                const bool compact = O->shell(); // a shell block IS its diagonal, as a column
                for (int i = 0; i < m.rows(); ++i)
                    v[static_cast<std::size_t>(i)] = c * (compact ? m(i, 0) : m(i, i));
            }
        return v;
    };
    for (BlockVec& bv : d.blk)
        for (BlockVec::Blk& blk : bv.blocks) {
            const CoupledEntry& e1 = iL.at(h.cbL, blk.r0);
            const CoupledEntry& e2 = iR.at(h.cbR, blk.c0);
            const double jw_odd = e1.q.is_odd() ? -1.0 : 1.0;
            for (const SU2Term& t : h.terms) {
                const double d1 = t.D1 ? (*t.D1)(e1.dot, e1.dot) : 1.0;
                const double d2 = t.D2 ? (*t.D2)(e2.dot, e2.dot) : 1.0;
                if (d1 == 0.0 || d2 == 0.0)
                    continue;
                const SZ& lq = h.Lsecs[static_cast<std::size_t>(e1.bsec)].q;
                const SZ& rq = h.Rsecs[static_cast<std::size_t>(e2.bsec)].q;
                const double f = block_dot_factor(t.kL, t.kC1, t.kSys, lq, lq, e1.dot, e1.dot, e1.q, e1.q, true)
                                 * block_dot_factor(t.kR, t.kC2, t.kEnv, rq, rq, e2.dot, e2.dot, e2.q, e2.q, false)
                                 * term_factor(t.kSys, e1.q, e1.q, e2.q, e2.q, h.target);
                const double w = t.coeff * d1 * d2 * f * (t.env_odd ? jw_odd : 1.0);
                if (w == 0.0)
                    continue;
                const std::vector<double> dl = diag_of(t.OL, t.trL, t.kL, h.Lsecs, e1.bsec);
                const std::vector<double> dr = diag_of(t.OR, t.trR, t.kR, h.Rsecs, e2.bsec);
                for (int i = 0; i < blk.m.rows(); ++i)
                    for (int j = 0; j < blk.m.cols(); ++j)
                        blk.m(i, j) += w * dl[static_cast<std::size_t>(i)] * dr[static_cast<std::size_t>(j)];
            }
        }
    return d;
}

} // namespace compop
