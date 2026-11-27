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

#include "compop/core/explicit_su2.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "compop/core/symmetry.hpp"
#include "compop/core/wigner.hpp"

namespace compop {
namespace {

// One multiplet under construction: its label, its coupling path and its member vectors
// (column j holds M = S - j).
struct Mult {
    int n = 0;
    int two_s = 0;
    std::vector<int> path;
    std::vector<std::vector<double>> vecs; // [2S+1][dim]
};

// The three single-orbital multiplets, over the 4-state site basis |0>, |up>, |dn>, |updn>.
std::vector<Mult> site_multiplets() {
    std::vector<Mult> out;
    const int n_of[3] = {0, 1, 2};
    const int s_of[3] = {0, 1, 0};
    const int idx_of[3][2] = {{0, -1}, {1, 2}, {3, -1}};
    for (int k = 0; k < 3; ++k) {
        Mult mu;
        mu.n = n_of[k];
        mu.two_s = s_of[k];
        mu.path = {s_of[k]};
        for (int c = 0; c <= mu.two_s; ++c) {
            mu.vecs.emplace_back(4, 0.0);
            mu.vecs.back()[static_cast<std::size_t>(idx_of[k][c])] = 1.0;
        }
        out.push_back(std::move(mu));
    }
    return out;
}

// block ⊗ site: every total spin the triangle allows, the block the more significant factor.
std::vector<Mult> couple_site(const Mult& block, const Mult& site) {
    const int bd = static_cast<int>(block.vecs[0].size());
    const int sd = static_cast<int>(site.vecs[0].size());
    std::vector<Mult> out;
    for (int two_S = std::abs(block.two_s - site.two_s); two_S <= block.two_s + site.two_s; two_S += 2) {
        Mult mu;
        mu.n = block.n + site.n;
        mu.two_s = two_S;
        mu.path = block.path;
        mu.path.push_back(two_S);
        for (int two_M = two_S; two_M >= -two_S; two_M -= 2) {
            std::vector<double> v(static_cast<std::size_t>(bd) * sd, 0.0);
            for (int two_ml = block.two_s; two_ml >= -block.two_s; two_ml -= 2) {
                const int two_m = two_M - two_ml;
                if (std::abs(two_m) > site.two_s)
                    continue;
                const double c = clebsch_gordan(block.two_s, two_ml, site.two_s, two_m, two_S, two_M);
                if (c == 0.0)
                    continue;
                const std::vector<double>& bv = block.vecs[static_cast<std::size_t>((block.two_s - two_ml) / 2)];
                const std::vector<double>& sv = site.vecs[static_cast<std::size_t>((site.two_s - two_m) / 2)];
                for (int x = 0; x < bd; ++x) {
                    if (bv[static_cast<std::size_t>(x)] == 0.0)
                        continue;
                    for (int y = 0; y < sd; ++y)
                        v[static_cast<std::size_t>(x) * sd + y] +=
                            c * bv[static_cast<std::size_t>(x)] * sv[static_cast<std::size_t>(y)];
                }
            }
            mu.vecs.push_back(std::move(v));
        }
        out.push_back(std::move(mu));
    }
    return out;
}

} // namespace

SU2Basis explicit_su2_basis(int m) {
    if (m < 1)
        throw std::runtime_error("explicit_su2_basis: at least one orbital");
    const std::vector<Mult> sites = site_multiplets();
    std::vector<Mult> mults = sites;
    for (int step = 1; step < m; ++step) {
        std::vector<Mult> next;
        for (const Mult& b : mults)
            for (const Mult& s : sites)
                for (Mult& c : couple_site(b, s))
                    next.push_back(std::move(c));
        mults = std::move(next);
    }

    SU2Basis out;
    out.m = m;
    const int dim = 1 << (2 * m);
    out.u = DenseMatrix(dim, dim, 0.0);
    int col = 0;
    for (int mi = 0; mi < static_cast<int>(mults.size()); ++mi) {
        const Mult& mu = mults[static_cast<std::size_t>(mi)];
        out.mults.push_back(SU2Multiplet{mu.n, mu.two_s, mu.path});
        out.cols_of_mult.emplace_back();
        for (int c = 0; c <= mu.two_s; ++c) {
            for (int r = 0; r < dim; ++r)
                out.u(r, col) = mu.vecs[static_cast<std::size_t>(c)][static_cast<std::size_t>(r)];
            out.mult_of_col.push_back(mi);
            out.two_m_of_col.push_back(mu.two_s - 2 * c);
            out.cols_of_mult.back().push_back(col);
            ++col;
        }
    }
    if (col != dim)
        throw std::runtime_error("explicit_su2_basis: the coupled basis is not complete");

    // Sectors over the multiplet index: the multiplets of one (N, 2S) label, in coupling order.
    out.sec_of_mult.assign(out.mults.size(), -1);
    out.pos_of_mult.assign(out.mults.size(), -1);
    std::vector<SZ> labels;
    for (const SU2Multiplet& mu : out.mults)
        labels.push_back(SZ{mu.n, mu.two_s});
    std::vector<SZ> uniq = labels;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    int start = 0;
    for (const SZ& q : uniq) {
        SecRange sec{q, start, 0};
        for (int mi = 0; mi < static_cast<int>(labels.size()); ++mi)
            if (labels[static_cast<std::size_t>(mi)] == q) {
                out.sec_of_mult[static_cast<std::size_t>(mi)] = static_cast<int>(out.secs.size());
                out.pos_of_mult[static_cast<std::size_t>(mi)] = sec.len;
                ++sec.len;
            }
        start += sec.len;
        out.secs.push_back(sec);
    }
    return out;
}

ReducedOp su2_reduce(const SU2Basis& b, const std::map<int, DenseMatrix>& comps, int two_k, int dn, double tol) {
    // Each component in the coupled basis, once.
    std::map<int, DenseMatrix> oc;
    for (const auto& [two_q, o] : comps)
        oc[two_q] = matmul(transpose(b.u), matmul(o, b.u));

    ReducedOp out;
    out.two_k = two_k;
    out.dn = dn;
    double worst = 0.0;
    for (int mb = 0; mb < b.nmult(); ++mb)
        for (int mk = 0; mk < b.nmult(); ++mk) {
            const SU2Multiplet& br = b.mults[static_cast<std::size_t>(mb)];
            const SU2Multiplet& kt = b.mults[static_cast<std::size_t>(mk)];
            const bool allowed = br.n == kt.n + dn && triangle(kt.two_s, two_k, br.two_s);
            double sum = 0.0;
            int count = 0;
            for (const auto& [two_q, o] : oc)
                for (std::size_t ci = 0; ci < b.cols_of_mult[static_cast<std::size_t>(mb)].size(); ++ci)
                    for (std::size_t cj = 0; cj < b.cols_of_mult[static_cast<std::size_t>(mk)].size(); ++cj) {
                        const int cb = b.cols_of_mult[static_cast<std::size_t>(mb)][ci];
                        const int ck = b.cols_of_mult[static_cast<std::size_t>(mk)][cj];
                        const double e = o(cb, ck);
                        const double cg = allowed
                                                  && b.two_m_of_col[static_cast<std::size_t>(cb)]
                                                         == b.two_m_of_col[static_cast<std::size_t>(ck)] + two_q
                                              ? clebsch_gordan(kt.two_s,
                                                               b.two_m_of_col[static_cast<std::size_t>(ck)],
                                                               two_k,
                                                               two_q,
                                                               br.two_s,
                                                               b.two_m_of_col[static_cast<std::size_t>(cb)])
                                              : 0.0;
                        if (cg == 0.0) {
                            worst = std::max(worst, std::fabs(e)); // structurally zero
                            continue;
                        }
                        sum += e / cg;
                        ++count;
                    }
            if (count == 0)
                continue;
            const double red = sum / count;
            // The ratio must be the same for every (M, q, M') — that is the tensor property.
            for (const auto& [two_q, o] : oc)
                for (const int cb : b.cols_of_mult[static_cast<std::size_t>(mb)])
                    for (const int ck : b.cols_of_mult[static_cast<std::size_t>(mk)]) {
                        if (b.two_m_of_col[static_cast<std::size_t>(cb)]
                            != b.two_m_of_col[static_cast<std::size_t>(ck)] + two_q)
                            continue;
                        const double cg = clebsch_gordan(kt.two_s,
                                                         b.two_m_of_col[static_cast<std::size_t>(ck)],
                                                         two_k,
                                                         two_q,
                                                         br.two_s,
                                                         b.two_m_of_col[static_cast<std::size_t>(cb)]);
                        if (cg != 0.0)
                            worst = std::max(worst, std::fabs(o(cb, ck) / cg - red));
                    }
            if (std::fabs(red) <= 1e-14)
                continue;
            const int sb = b.sec_of_mult[static_cast<std::size_t>(mb)];
            const int sk = b.sec_of_mult[static_cast<std::size_t>(mk)];
            const std::pair<SZ, SZ> key{b.sector_q(sb), b.sector_q(sk)};
            auto it = out.blocks.find(key);
            if (it == out.blocks.end())
                it = out.blocks
                         .emplace(key,
                                  DenseMatrix(b.secs[static_cast<std::size_t>(sb)].len,
                                              b.secs[static_cast<std::size_t>(sk)].len,
                                              0.0))
                         .first;
            it->second(b.pos_of_mult[static_cast<std::size_t>(mb)], b.pos_of_mult[static_cast<std::size_t>(mk)]) = red;
        }
    if (worst > tol)
        throw std::runtime_error("su2_reduce: the operator is not a tensor of the given rank (worst deviation "
                                 + std::to_string(worst) + ")");
    return out;
}

BlockSparseOp from_reduced(const ReducedOp& op, const std::vector<SecRange>& secs) {
    auto index_of = [&](const SZ& q) {
        for (int i = 0; i < static_cast<int>(secs.size()); ++i)
            if (secs[static_cast<std::size_t>(i)].q == q)
                return i;
        throw std::runtime_error("from_reduced: sector " + q.str() + " is not in the block's basis");
    };
    BlockSparseOp bs;
    for (const auto& [key, m] : op.blocks) {
        const int bi = index_of(key.first), ki = index_of(key.second);
        if (m.rows() != secs[static_cast<std::size_t>(bi)].len || m.cols() != secs[static_cast<std::size_t>(ki)].len)
            throw std::runtime_error("from_reduced: block shape does not match the sector lengths");
        bs.bra.push_back(bi);
        bs.ket.push_back(ki);
        bs.blk.push_back(m);
    }
    return bs;
}

std::map<int, DenseMatrix> couple_tensors(const std::map<int, DenseMatrix>& x,
                                          int two_k1,
                                          const std::map<int, DenseMatrix>& y,
                                          int two_k2,
                                          int two_k) {
    std::map<int, DenseMatrix> out;
    for (int two_q = -two_k; two_q <= two_k; two_q += 2)
        for (const auto& [q1, mx] : x) {
            const int q2 = two_q - q1;
            const auto iy = y.find(q2);
            if (iy == y.end())
                continue;
            const double c = clebsch_gordan(two_k1, q1, two_k2, q2, two_k, two_q);
            if (c == 0.0)
                continue;
            DenseMatrix term = matmul(mx, iy->second);
            for (double& v : term.data())
                v *= c;
            auto it = out.find(two_q);
            if (it == out.end()) {
                out.emplace(two_q, std::move(term));
                continue;
            }
            for (std::size_t e = 0; e < term.data().size(); ++e)
                it->second.data()[e] += term.data()[e];
        }
    return out;
}

std::map<int, DenseMatrix> cre_tensor(const ExplicitBlock& blk, int i) {
    return {{+1, blk.cre[static_cast<std::size_t>(i)][ALPHA]}, {-1, blk.cre[static_cast<std::size_t>(i)][BETA]}};
}

std::map<int, DenseMatrix> des_tensor(const ExplicitBlock& blk, int i) {
    DenseMatrix minus_up = blk.des[static_cast<std::size_t>(i)][ALPHA];
    for (double& v : minus_up.data())
        v = -v;
    return {{+1, blk.des[static_cast<std::size_t>(i)][BETA]}, {-1, std::move(minus_up)}};
}

std::map<int, DenseMatrix> scalar_tensor(const DenseMatrix& o) {
    return {{0, o}};
}

namespace {

void axpy(std::map<int, DenseMatrix>& acc, const std::map<int, DenseMatrix>& t, double a) {
    if (a == 0.0)
        return;
    for (const auto& [q, m] : t) {
        auto it = acc.find(q);
        if (it == acc.end())
            it = acc.emplace(q, DenseMatrix(m.rows(), m.cols(), 0.0)).first;
        for (std::size_t e = 0; e < m.data().size(); ++e)
            it->second.data()[e] += a * m.data()[e];
    }
}

// n_kl = Σ_σ a†_kσ a_lσ (local indices), dense.
DenseMatrix number_op(const ExplicitBlock& X, int k, int l) {
    DenseMatrix n = matmul(X.cre[static_cast<std::size_t>(k)][ALPHA], X.des[static_cast<std::size_t>(l)][ALPHA]);
    const DenseMatrix b = matmul(X.cre[static_cast<std::size_t>(k)][BETA], X.des[static_cast<std::size_t>(l)][BETA]);
    for (std::size_t e = 0; e < n.data().size(); ++e)
        n.data()[e] += b.data()[e];
    return n;
}

std::map<int, DenseMatrix> left_mul(const DenseMatrix& a, const std::map<int, DenseMatrix>& t) {
    std::map<int, DenseMatrix> out;
    for (const auto& [q, m] : t)
        out.emplace(q, matmul(a, m));
    return out;
}

} // namespace

std::map<int, DenseMatrix> comp_S_su2(const ExplicitBlock& X, const Integrals& ints, int i) {
    std::map<int, DenseMatrix> acc;
    const int m = X.nloc();
    for (int jl = 0; jl < m; ++jl) {
        const int j = X.orbs[static_cast<std::size_t>(jl)];
        const std::map<int, DenseMatrix> aj = des_tensor(X, jl);
        axpy(acc, aj, 0.5 * ints.h(i, j));
        for (int kl = 0; kl < m; ++kl)
            for (int ll = 0; ll < m; ++ll) {
                const double v =
                    ints.v(i, j, X.orbs[static_cast<std::size_t>(kl)], X.orbs[static_cast<std::size_t>(ll)]);
                if (v != 0.0)
                    axpy(acc, left_mul(number_op(X, kl, ll), aj), v);
            }
    }
    for (auto& [q, mat] : acc)
        for (double& x : mat.data())
            x *= SU2Coeffs::S;
    return acc;
}

std::map<int, DenseMatrix> comp_P_su2(const ExplicitBlock& X, const Integrals& ints, int i, int j, int two_k) {
    std::map<int, DenseMatrix> acc;
    const int m = X.nloc();
    for (int kl = 0; kl < m; ++kl)
        for (int ll = 0; ll < m; ++ll) {
            const double v =
                0.5 * ints.v(i, X.orbs[static_cast<std::size_t>(kl)], j, X.orbs[static_cast<std::size_t>(ll)]);
            if (v != 0.0)
                axpy(acc, couple_tensors(des_tensor(X, ll), 1, des_tensor(X, kl), 1, two_k), v);
        }
    const double c = two_k == 0 ? SU2Coeffs::A0 : SU2Coeffs::A1;
    for (auto& [q, mat] : acc)
        for (double& x : mat.data())
            x *= c;
    return acc;
}

std::map<int, DenseMatrix> comp_Q_su2(const ExplicitBlock& X, const Integrals& ints, int i, int j, int two_k) {
    std::map<int, DenseMatrix> acc;
    const int m = X.nloc();
    const double cx = two_k == 0 ? SU2Coeffs::QX0 : SU2Coeffs::QX1;
    for (int kl = 0; kl < m; ++kl)
        for (int ll = 0; ll < m; ++ll) {
            const int k = X.orbs[static_cast<std::size_t>(kl)], l = X.orbs[static_cast<std::size_t>(ll)];
            const double vx = ints.v(i, l, k, j);
            if (vx != 0.0)
                axpy(acc, couple_tensors(cre_tensor(X, kl), 1, des_tensor(X, ll), 1, two_k), cx * vx);
            if (two_k == 0) {
                const double vc = ints.v(i, j, k, l);
                if (vc != 0.0)
                    axpy(acc, scalar_tensor(number_op(X, kl, ll)), SU2Coeffs::QC * vc);
            }
        }
    return acc;
}

} // namespace compop
