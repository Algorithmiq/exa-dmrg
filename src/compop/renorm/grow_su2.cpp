// SU(2) growth step: the host projection of a factor list, the lossless isometry of a dot-extended basis,
// the grow itself (device or host) and the P'/Q' forming of a grown block.
#include "compop/renorm/grow_su2.hpp"

#include "compop/backend/gpu_runtime.hpp"
#include "compop/util/cprof.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/core/explicit_su2.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/config.hpp"

namespace compop {

BlockSparseOp trunc_dot_facs_su2(const std::vector<Fac>& facs,
                                 const BlockC& C,
                                 const std::vector<SecRange>& blockSecs) {
    const std::vector<SecRange>& kept = C.keptSecs;
    std::map<std::pair<int, int>, DenseMatrix> R; // (kept bra, kept ket) → block
    for (const Fac& f : facs) {
        const BlockSparseOp& B = f.ref();
        for (int x = 0; x < B.nblocks(); ++x) {
            const int bb = B.bra[static_cast<std::size_t>(x)], bk = B.ket[static_cast<std::size_t>(x)];
            for (int a = 0; a < n_dot_states(); ++a)
                for (int b = 0; b < n_dot_states(); ++b) {
                    const double d = f.coeff * f.dot(a, b);
                    if (d == 0.0)
                        continue;
                    const BlockSparseOp& Ca = C.slice[static_cast<std::size_t>(a)];
                    const BlockSparseOp& Cb = C.slice[static_cast<std::size_t>(b)];
                    for (int ia = 0; ia < Ca.nblocks(); ++ia) {
                        if (Ca.bra[static_cast<std::size_t>(ia)] != bb)
                            continue;
                        const int kb = Ca.ket[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < Cb.nblocks(); ++ib) {
                            if (Cb.bra[static_cast<std::size_t>(ib)] != bk)
                                continue;
                            const int kk = Cb.ket[static_cast<std::size_t>(ib)];
                            const double f1w = f.hc_pair ? block_dot_factor(f.two_k_src,
                                                                            f.two_k_dot,
                                                                            f.two_k_out,
                                                                            blockSecs[static_cast<std::size_t>(bk)].q,
                                                                            blockSecs[static_cast<std::size_t>(bb)].q,
                                                                            b,
                                                                            a,
                                                                            kept[static_cast<std::size_t>(kk)].q,
                                                                            kept[static_cast<std::size_t>(kb)].q,
                                                                            C.sysSide)
                                                         : block_dot_factor(f.two_k_src,
                                                                            f.two_k_dot,
                                                                            f.two_k_out,
                                                                            blockSecs[static_cast<std::size_t>(bb)].q,
                                                                            blockSecs[static_cast<std::size_t>(bk)].q,
                                                                            a,
                                                                            b,
                                                                            kept[static_cast<std::size_t>(kb)].q,
                                                                            kept[static_cast<std::size_t>(kk)].q,
                                                                            C.sysSide);
                            if (f1w == 0.0)
                                continue;
                            DenseMatrix T = matmul(
                                transpose(Ca.blk[static_cast<std::size_t>(ia)]),
                                matmul(B.blk[static_cast<std::size_t>(x)], Cb.blk[static_cast<std::size_t>(ib)]));
                            auto it = R.find({kb, kk});
                            if (it == R.end())
                                it = R.emplace(std::pair<int, int>{kb, kk}, DenseMatrix(T.rows(), T.cols(), 0.0)).first;
                            for (std::size_t e = 0; e < T.data().size(); ++e)
                                it->second.data()[e] += d * f1w * T.data()[e];
                        }
                    }
                }
        }
    }
    BlockSparseOp out;
    for (auto& [key, m] : R) {
        double mx = 0.0;
        for (double v : m.data())
            mx = std::max(mx, std::fabs(v));
        if (mx == 0.0)
            continue;
        out.bra.push_back(key.first);
        out.ket.push_back(key.second);
        out.blk.push_back(std::move(m));
    }
    return out;
}

BlockC blockc_identity_su2(const CoupledBasis& cb, const std::vector<SecRange>& blockSecs) {
    BlockC C;
    C.blockDim = cb.lay.blockDim;
    C.keptDim = cb.dim;
    C.sysSide = cb.lay.sysSide;
    C.blockSecs = blockSecs;
    // Kept sectors = the coupled sectors: consecutive entries of one label form one sector.
    for (const CoupledEntry& en : cb.e) {
        if (!C.keptSecs.empty() && C.keptSecs.back().q == en.q) {
            C.keptSecs.back().len += en.len;
            continue;
        }
        C.keptSecs.push_back(SecRange{en.q, en.start, en.len});
    }
    auto sec_of_start = [&](int start) {
        for (int s = 0; s < static_cast<int>(C.keptSecs.size()); ++s)
            if (C.keptSecs[static_cast<std::size_t>(s)].start <= start
                && start < C.keptSecs[static_cast<std::size_t>(s)].start + C.keptSecs[static_cast<std::size_t>(s)].len)
                return s;
        throw std::runtime_error("blockc_identity_su2: entry outside the kept sectors");
    };
    for (const CoupledEntry& en : cb.e) {
        const int ks = sec_of_start(en.start);
        const SecRange& kept = C.keptSecs[static_cast<std::size_t>(ks)];
        DenseMatrix m(en.len, kept.len, 0.0); // the entry's multiplets, at their offset in the sector
        for (int r = 0; r < en.len; ++r)
            m(r, en.start - kept.start + r) = 1.0;
        BlockSparseOp& sl = C.slice[static_cast<std::size_t>(en.dot)];
        sl.bra.push_back(en.bsec);
        sl.ket.push_back(ks);
        sl.blk.push_back(std::move(m));
    }
    return C;
}

RenormBlock grow_su2(const RenormBlock& X,
                     int p,
                     const Integrals& ints,
                     const std::vector<int>& externals,
                     const BlockC& C,
                     bool sysSide,
                     bool pq_recursive,
                     bool gpu,
                     bool form_pq,
                     bool h_only,
                     const std::function<void()>& release_source) {
    const BSBlock bx = bs_block(X);
    const bool device = gpu && gpu_available();
    // On the device the complementary S goes in batches of externals: its recipe and the plan built
    // from it scale as externals × pairs of X, the grow's dominant host transient on a long chain.
    const long s_batch = compop_cfg().su2_grow_batch;
    const bool batched_s = device && !h_only && s_batch > 0 && !externals.empty();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    // On the device the projection's bucket spans the recipe, as the Abelian grow's does.
    std::optional<CProfScope> proj;
    if (device)
        proj.emplace("grow/gpu_proj");
    {
        CProfScope _t("grow/recipe");
        if (!h_only)
            comp_normal_recipe_su2(X, p, bx, sysSide, recipe, dots);
        if (!h_only && !batched_s)
            comp_S_recipe_su2(X, p, ints, externals, bx, sysSide, recipe, dots);
        comp_H_recipe_su2(X, p, ints, bx, sysSide, recipe, dots);
        if (pq_recursive && !h_only)
            comp_PQ_recipe_su2(X, p, ints, externals, bx, sysSide, recipe, dots);
    }

    RenormBlock Y;
    Y.id = issue_block_id(sysSide ? 'L' : 'R', p);
    Y.e.orbs = X.e.orbs;
    if (sysSide)
        Y.e.orbs.push_back(p);
    else
        Y.e.orbs.insert(Y.e.orbs.begin(), p);
    Y.e.dim = C.keptDim;
    for (const SecRange& s : C.keptSecs)
        for (int r = 0; r < s.len; ++r)
            Y.qn.push_back(s.q);
    Y.setbasis();
    Y.cre.resize(Y.e.orbs.size());
    Y.des.resize(Y.e.orbs.size());
    auto place = [&](int fam, const std::array<int, 4>& key, BlockSparseOp R) {
        switch (fam) {
            case recipe_code(Fam::Cre): {
                const int l = loc(Y, key[0]);
                Y.cre[static_cast<std::size_t>(l)][0] = std::move(R);
                Y.des[static_cast<std::size_t>(l)][0] = bs_adjoint(Y.cre[static_cast<std::size_t>(l)][0], 1, Y.secs);
                break;
            }
            case recipe_code(Fam::A):
                Y.A.set(key, std::move(R));
                break;
            case recipe_code(Fam::B):
                Y.B.set(key, std::move(R));
                break;
            case recipe_code(Fam::S):
                Y.S.set({key[0], 0}, std::move(R));
                break;
            case recipe_code(Fam::H):
                Y.H = std::move(R);
                break;
            case recipe_code(Fam::P):
                Y.P.set(key, std::move(R));
                break;
            case recipe_code(Fam::Q):
                Y.Q.set(key, std::move(R));
                break;
            default:
                throw std::runtime_error("grow_su2: unexpected family in the normal recipe");
        }
    };
    if (device) {
        // the fused device forming + projection; blocks that are exactly zero are dropped as the
        // host projection drops them
        // With S in batches, X's operators are uploaded once and every batch references them.
        GpuBondCtx xctx;
        if (batched_s) {
            std::vector<OperandHandle> blocks;
            auto add = [&](const BlockSparseOp& op) {
                for (int x = 0; x < op.nblocks(); ++x) {
                    const DenseMatrix& m = op.blk[static_cast<std::size_t>(x)];
                    blocks.push_back({m.data().data(), static_cast<long>(m.data().size()), false, operand_id(op, x)});
                }
            };
            for (const auto& [key, op] : X.A.m)
                add(op);
            for (const auto& [key, op] : X.B.m)
                add(op);
            for (const auto& [key, op] : X.S.m)
                add(op);
            for (std::size_t l = 0; l < X.cre.size(); ++l) {
                add(X.cre[l][0]);
                add(X.des[l][0]);
            }
            xctx.add(blocks);
            xctx.ensure_uploaded();
        }
        auto project = [&](const std::vector<SContrib>& rec,
                           const std::vector<DenseMatrix>& dts,
                           const std::function<void()>& release) {
            for (auto& [fk, R] : form_project_facs_gpu(rec, dts, bx.secs, C, release, batched_s ? &xctx : nullptr)) {
                BlockSparseOp nz;
                for (int b = 0; b < R.nblocks(); ++b) {
                    bool any = false;
                    for (double v : R.blk[static_cast<std::size_t>(b)].data())
                        if (v != 0.0) {
                            any = true;
                            break;
                        }
                    if (!any)
                        continue;
                    nz.bra.push_back(R.bra[static_cast<std::size_t>(b)]);
                    nz.ket.push_back(R.ket[static_cast<std::size_t>(b)]);
                    nz.blk.push_back(std::move(R.blk[static_cast<std::size_t>(b)]));
                }
                place(fk[0], {fk[1], fk[2], fk[3], fk[4]}, std::move(nz));
            }
        };
        // The S batches: about 5·|X|² contributions per external (the pair sums t2, t3, t4).
        std::vector<std::vector<int>> s_groups;
        if (batched_s) {
            const long nx = static_cast<long>(X.e.orbs.size());
            const long per_ext = 5 * nx * nx + 8 * nx + 2;
            const std::size_t per = static_cast<std::size_t>(std::max(1L, s_batch / per_ext));
            for (std::size_t i = 0; i < externals.size(); i += per)
                s_groups.emplace_back(
                    externals.begin() + static_cast<std::ptrdiff_t>(i),
                    externals.begin() + static_cast<std::ptrdiff_t>(std::min(externals.size(), i + per)));
        }
        // X is released after the plan of the last pass that reads it
        project(recipe, dots, s_groups.empty() ? release_source : std::function<void()>());
        for (std::size_t g = 0; g < s_groups.size(); ++g) {
            std::vector<SContrib> rs;
            std::vector<DenseMatrix> ds;
            {
                CProfScope _r("grow/recipe");
                comp_S_recipe_su2(X, p, ints, s_groups[g], bx, sysSide, rs, ds);
            }
            project(rs, ds, g + 1 == s_groups.size() ? release_source : std::function<void()>());
        }
    }
    else {
        CProfScope _t("grow/construct");
        for (auto& [fk, R] : form_and_project_facs_host(recipe, dots, bx.secs, C))
            place(fk[0], {fk[1], fk[2], fk[3], fk[4]}, std::move(R));
    }
    proj.reset();
    if (!pq_recursive && form_pq && !h_only)
        form_PQ_su2(Y, ints, externals);
    seal_ids(Y);
    return Y;
}

void form_PQ_su2(RenormBlock& Y, const Integrals& ints, const std::vector<int>& externals) {
    const std::vector<int>& orbs = Y.e.orbs;
    // Adjoint reads of the stored A: (ã_l ⊗ ã_k)^k = −adj(A^k_lk), the partner of a non-canonical
    // key being (−1)^k A^k_kl.
    auto aa = [&](int l, int k, int two_k, BlockSparseOp& acc, double w) {
        const Fetched2 f = fetch_A(Y, {l, k, two_k, 0});
        if (!f.op)
            return;
        bs_axpy(acc, bs_adjoint(*f.op, two_k, Y.secs), -w * f.sign);
    };
    auto bb = [&](int k, int l, int two_k, BlockSparseOp& acc, double w) {
        const Fetched2 f = fetch_B(Y, {k, l, two_k, 0});
        if (!f.op)
            return;
        bs_axpy(acc, f.tr ? bs_adjoint(*f.op, two_k, Y.secs) : *f.op, w * f.sign);
    };
    for (int i : externals)
        for (int j : externals) {
            if (i > j)
                continue; // base-only store; fetch2 regenerates the partner
            for (const int two_k : {0, 2}) {
                const double cA = two_k == 0 ? SU2Coeffs::A0 : SU2Coeffs::A1;
                if (!(two_k == 2 && i == j)) {
                    BlockSparseOp P;
                    for (int k : orbs)
                        for (int l : orbs) {
                            const double v = 0.5 * ints.v(i, k, j, l);
                            if (v != 0.0)
                                aa(l, k, two_k, P, cA * v);
                        }
                    Y.P.set({i, j, two_k, 0}, std::move(P));
                }
                BlockSparseOp Q;
                for (int k : orbs)
                    for (int l : orbs) {
                        const double vx = ints.v(i, l, k, j);
                        if (vx != 0.0)
                            bb(k, l, two_k, Q, (two_k == 0 ? SU2Coeffs::QX0 : SU2Coeffs::QX1) * vx);
                        if (two_k == 0) {
                            const double vc = ints.v(i, j, k, l);
                            if (vc != 0.0)
                                bb(k, l, 0, Q, SU2Coeffs::QC * -1.4142135623730951 * vc); // n_kl = −√2 B⁰_kl
                        }
                    }
                Y.Q.set({i, j, two_k, 0}, std::move(Q));
            }
        }
}

} // namespace compop
