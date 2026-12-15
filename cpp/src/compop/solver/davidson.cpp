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

// The Davidson solver over a vector space (solver/davidson.hpp).
#include "compop/solver/davidson.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "compop/core/linalg.hpp"
#include "compop/core/matrix.hpp"
#include "compop/solver/linear_operator.hpp"
#include "compop/solver/vector_space.hpp"
#include "compop/util/cprof.hpp"

namespace compop {

namespace {
// No candidate index in a vote over the ranks (a vote takes the minimum).
constexpr double kNoIndex = std::numeric_limits<double>::infinity();

// The cold seed of root i: a small admixture of its own xorshift stream over the n entries plus the
// basis state at `at` (none when at < 0); sliced, this rank's rows [lo, lo + own) of it in nl doubles
// (the stream runs from the start, so every rank's rows are those of the whole seed).
std::vector<double> cold_seed(long n, long at, int i, bool sliced, std::size_t lo, std::size_t own, std::size_t nl) {
    std::vector<double> v(sliced ? nl : static_cast<std::size_t>(n), 0.0);
    unsigned long sd = 12345UL + static_cast<unsigned long>(i);
    const std::size_t end = sliced ? lo + own : static_cast<std::size_t>(n);
    for (std::size_t j = 0; j < end; ++j) { // the same stream on every rank, so the slices agree
        sd ^= sd << 13;
        sd ^= sd >> 7;
        sd ^= sd << 17;
        const double x = ((sd % 20001) / 10000.0 - 1.0) * 1e-3;
        if (!sliced)
            v[j] = x;
        else if (j >= lo)
            v[j - lo] = x;
    }
    if (at >= 0 && !sliced)
        v[static_cast<std::size_t>(at)] += 1.0;
    else if (at >= 0 && static_cast<std::size_t>(at) >= lo && static_cast<std::size_t>(at) < lo + own)
        v[static_cast<std::size_t>(at) - lo] += 1.0;
    return v;
}
} // namespace

double davidson(LinearOperator& op,
                VectorSpace& sp,
                const Distribution& dist,
                const DavidsonOptions& o,
                const double* h_diag,
                double* h_psi,
                int* iterations) {
    using Vec = VectorSpace::Vec;
    int its = 0;
    if (!iterations)
        iterations = &its;
    *iterations = 0;
    const long n = op.size();
    if (n <= 0)
        return 1e18; // empty in-sector (no blocks)
    const int nranks = dist.size();
    const std::size_t nl = sp.rows();
    const std::size_t lo = nl * static_cast<std::size_t>(dist.rank()); // this slice's start
    const std::size_t own = lo < static_cast<std::size_t>(n) ? std::min(nl, static_cast<std::size_t>(n) - lo)
                                                             : 0; // real (unpadded) entries in this slice
    const int maxdim = o.fit >= 0 ? sp.fit_agreed(o.maxdim, o.fit, o.release_cd) : sp.fit(o.maxdim);
    if (!o.sliced)
        if (h_diag)
            sp.audit(op, h_diag, h_psi);
    {
        CProfScope _v("mv/vectors");
        sp.allocate(maxdim);
        if (o.sliced)
            sp.load_guess_rows(h_psi);
        else
            sp.load_guess(h_psi);
    }
    if (o.diag_range)
        sp.load_diag_with(op, o.diag_range, n, o.diag_partial);
    else
        sp.load_diag(h_diag, o.diag_partial);
    // Norms and subspace projections are sums over the whole vector, so every slice reduction
    // needs one small all-reduce. Rank 0's value then decides for everyone (identical in exact
    // lockstep; the broadcast guards against last-digit cross-rank drift desynchronizing the loop).
    auto norm = [&](Vec v) {
        double r = sp.nrm2(v);
        if (nranks > 1) {
            double sq = r * r;
            dist.sum_small(&sq, 1);
            dist.authoritative(sq);
            r = std::sqrt(sq);
        }
        return r;
    };
    double nr = norm(Vec::V0);
    if (nr < 1e-300) {
        // Cold start: the lowest-diagonal basis state (the target's dominant determinant, O(1)
        // ground-state overlap) plus a small xorshift admixture. A plain fixed-pattern random start
        // can converge onto an excited root (residual < rtol) and poison the whole run.
        std::vector<double> tmp = cold_seed(n, -1, 0, o.sliced, lo, own, nl);
        // Seed index = the lowest-diagonal basis state. The caller may hand over only this rank's
        // term share of the diagonal, whose minimum is rank-dependent — and a seed that differs
        // between ranks makes their slices belong to different vectors, which the completions then
        // mix into nonsense. Agree on it: the completed slice is in the space, so take the global
        // minimum value and, among the ranks attaining it, the smallest index.
        long mi = 0;
        if (nranks > 1 || !h_diag) { // the diagonal in the space: its rows
            std::vector<double> dloc(nl);
            sp.read_diag(dloc.data());
            double best = std::numeric_limits<double>::infinity();
            long bi = -1;
            for (std::size_t i = 0; i < own; ++i)
                if (dloc[i] < best) {
                    best = dloc[i];
                    bi = static_cast<long>(lo + i);
                }
            double gbest = best;
            dist.agree_min(gbest);
            // the index as a double: exact for every packed length
            double idx = (bi >= 0 && best == gbest) ? static_cast<double>(bi) : kNoIndex;
            dist.agree_min(idx);
            if (idx != kNoIndex)
                mi = static_cast<long>(idx);
        }
        else {
            for (long i = 1; i < n; ++i)
                if (h_diag[i] < h_diag[mi])
                    mi = i;
        }
        if (!o.sliced)
            tmp[static_cast<std::size_t>(mi)] += 1.0;
        else if (mi >= static_cast<long>(lo) && mi < static_cast<long>(lo + own))
            tmp[static_cast<std::size_t>(mi) - lo] += 1.0;
        if (o.sliced)
            sp.load_guess_rows(tmp.data());
        else
            sp.load_guess(tmp.data());
        nr = norm(Vec::V0);
    }
    if (nr < 1e-300)
        return 1e18; // empty in-sector (no blocks)
    sp.scale_guess(1.0 / nr);

    double lam = 0.0;
    int k = 0;
    bool have_x = false;
    for (int it = 0; it < o.max_it; ++it) {
        *iterations = it + 1;
        sp.apply(op, k);
        ++k;
        // Hss = Vᵀ·W (k×k, column-major): one GEMM over the local rows and one k² all-reduce.
        std::vector<double> hss(static_cast<std::size_t>(k) * k);
        sp.gram(k, hss.data());
        if (nranks > 1) { // every rank must run the Rayleigh problem on the same matrix
            dist.sum_small(hss.data(), hss.size());
            dist.authoritative(hss.data(), hss.size() * sizeof(double));
        }
        // A non-finite projection means a non-finite σ: no restart can recover from it, and a
        // NaN energy handed back would read as "solve unavailable" to the caller. Stop and say so
        // (every rank holds the same completed matrix, so every rank stops together).
        for (const double x : hss)
            if (!std::isfinite(x))
                throw std::runtime_error("davidson: non-finite projected Hamiltonian at iteration "
                                         + std::to_string(it + 1)
                                         + " (a non-finite σ from the matvec; COMPOP_NAN_CHECK=1 locates it)");
        DenseMatrix A(k, k, 0.0);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j)
                A(i, j) = hss[static_cast<std::size_t>(j) * k + i];
        std::vector<double> ev;
        DenseMatrix S;
        eigh(A, ev, &S);
        lam = ev[0];
        std::vector<double> s0(static_cast<std::size_t>(k));
        for (int i = 0; i < k; ++i)
            s0[static_cast<std::size_t>(i)] = S(i, 0);
        sp.ritz(k, s0.data(), lam);
        have_x = true;
        double rn = norm(Vec::R);
        // Converge on the true residual only: a |Δλ| early stop can false-plateau one step above
        // the ground state. Rank 0's value decides for everyone.
        dist.authoritative(rn);
        if (o.trace)
            std::fprintf(stderr, "  [DAV] it=%d k=%d lam=%.10f rn=%.3e\n", it, k, lam, rn);
        if (rn < o.rtol)
            break;
        sp.precondition(lam);
        // Restart when the subspace hits maxdim or it cannot grow (memory exhausted mid-solve —
        // degrade to a restart, never die): V = {x}, W = {Hx}. Voted across ranks: one rank's
        // exhausted grow restarts everyone, keeping k identical on all ranks.
        int restart = (k >= maxdim || !sp.grow(k + 1, k)) ? 1 : 0;
        dist.agree_max(restart);
        if (restart) {
            sp.restart();
            k = 1;
        }
        // Orthogonalize r against V: classical Gram-Schmidt, twice (CGS2), the k coefficients
        // completed across the slices.
        for (int pass = 0; pass < 2; ++pass) {
            sp.project(k);
            if (nranks > 1) {
                std::vector<double> c(static_cast<std::size_t>(k));
                sp.read_coeffs(k, c.data());
                dist.sum_small(c.data(), c.size());
                dist.authoritative(c.data(), c.size() * sizeof(double));
                sp.write_coeffs(k, c.data());
            }
            sp.subtract(k);
        }
        double tn = norm(Vec::R);
        dist.authoritative(tn); // rank-synchronized breakdown decision (see rn above)
        if (tn < 1e-12) {
            if (o.trace)
                std::fprintf(stderr, "  [DAV] BREAKDOWN tn=%.3e rn=%.3e\n", tn, rn);
            break;
        }
        sp.scale(Vec::R, 1.0 / tn);
        // The next Krylov vector; above one rank its assembly from the slices is the lockstep:
        // every rank receives the identical concatenation, so the subspaces cannot drift apart.
        sp.append(k);
    }
    if (!have_x)
        throw std::runtime_error("davidson: no iteration completed");
    {
        CProfScope _v("mv/vectors");
        if (o.sliced)
            sp.store_x_rows(h_psi);
        else
            sp.store_x(h_psi);
    }
    return lam;
}

namespace {

// Orthonormal combinations of a block Y from its Gram matrix G (a × a column-major): the columns of
// T (a × b column-major, returned with b) make Y·T orthonormal. The eigenvectors of G scaled by the
// columns' reference norms (base_j, else G_jj) with eigenvalues above 1e-12, each divided by the
// square root of its eigenvalue (SVQB); a column below 1e-12 in norm is left out first. A direction
// whose norm is below 1e-6 of the reference norms is dropped.
std::vector<double> svqb(const std::vector<double>& G, int a, const double* base, int* b) {
    std::vector<double> d(static_cast<std::size_t>(a), 0.0); // the reference norms' inverses
    for (int j = 0; j < a; ++j) {
        const double gjj = G[static_cast<std::size_t>(j) * a + j];
        const double ref = base ? base[j] : gjj;
        d[static_cast<std::size_t>(j)] = (gjj > 1e-24 && ref > 0.0) ? 1.0 / std::sqrt(ref) : 0.0;
    }
    DenseMatrix S(a, a, 0.0);
    for (int i = 0; i < a; ++i)
        for (int j = 0; j < a; ++j)
            S(i, j) = d[static_cast<std::size_t>(i)] * G[static_cast<std::size_t>(j) * a + i]
                      * d[static_cast<std::size_t>(j)];
    std::vector<double> th;
    DenseMatrix U;
    eigh(S, th, &U);
    std::vector<double> T;
    int kept = 0;
    for (int q = a - 1; q >= 0; --q) { // the largest first
        if (!(th[static_cast<std::size_t>(q)] > 1e-12))
            continue;
        const double s = 1.0 / std::sqrt(th[static_cast<std::size_t>(q)]);
        for (int i = 0; i < a; ++i)
            T.push_back(d[static_cast<std::size_t>(i)] * U(i, q) * s);
        ++kept;
    }
    *b = kept;
    return T;
}

// The k smallest entries of the diagonal by (value, index), the same on every rank: the indices.
std::vector<long> lowest_diagonal(VectorSpace& sp, const Distribution& dist, const double* h_diag, long n, int k) {
    std::vector<long> idx;
    if (dist.size() <= 1 && h_diag) {
        std::vector<long> order(static_cast<std::size_t>(n));
        for (long i = 0; i < n; ++i)
            order[static_cast<std::size_t>(i)] = i;
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [h_diag](long x, long y) {
            return h_diag[x] < h_diag[y] || (h_diag[x] == h_diag[y] && x < y);
        });
        idx.assign(order.begin(), order.begin() + k);
        return idx;
    }
    // the completed slice is in the space: each round takes the smallest value over the ranks and,
    // among the ranks holding it, the smallest index
    const std::size_t nl = sp.rows();
    const std::size_t lo = nl * static_cast<std::size_t>(dist.rank());
    const std::size_t own = lo < static_cast<std::size_t>(n) ? std::min(nl, static_cast<std::size_t>(n) - lo) : 0;
    std::vector<double> dloc(nl);
    sp.read_diag(dloc.data());
    std::vector<std::size_t> loc(own);
    for (std::size_t i = 0; i < own; ++i)
        loc[i] = i;
    std::sort(loc.begin(), loc.end(), [&dloc](std::size_t x, std::size_t y) {
        return dloc[x] < dloc[y] || (dloc[x] == dloc[y] && x < y);
    });
    std::size_t next = 0;
    for (int r = 0; r < k; ++r) {
        const double mine = next < own ? dloc[loc[next]] : std::numeric_limits<double>::infinity();
        double best = mine;
        dist.agree_min(best);
        double at = (next < own && mine == best) ? static_cast<double>(lo + loc[next]) : kNoIndex;
        dist.agree_min(at);
        if (at == kNoIndex)
            break;
        if (next < own && static_cast<double>(lo + loc[next]) == at)
            ++next;
        idx.push_back(static_cast<long>(at));
    }
    return idx;
}

} // namespace

DavidsonRoots davidson_block(LinearOperator& op,
                             VectorSpace& sp,
                             const Distribution& dist,
                             const DavidsonOptions& o,
                             int k,
                             const double* h_diag,
                             double* h_psi) {
    using Vec = VectorSpace::Vec;
    DavidsonRoots res;
    res.energies.assign(static_cast<std::size_t>(std::max(k, 0)), 1e18);
    res.residuals.assign(static_cast<std::size_t>(std::max(k, 0)), 0.0);
    const long n = op.size();
    if (n <= 0 || k <= 0)
        return res; // empty in-sector (no blocks)
    const int nranks = dist.size();
    const int kk = static_cast<int>(std::min<long>(k, n)); // the roots the problem holds
    const int kcap = std::max(1, std::min(kk, o.kcap > 0 ? o.kcap : op.max_cols()));
    sp.set_roots(kk, kcap);
    const int maxdim = o.fit >= 0 ? sp.fit_agreed(o.maxdim, o.fit, o.release_cd) : sp.fit(o.maxdim);
    if (maxdim < dav_min_subspace(kk))
        throw std::logic_error("davidson_block: a subspace of " + std::to_string(maxdim) + " for " + std::to_string(kk)
                               + " roots (at least " + std::to_string(dav_min_subspace(kk)) + ")");
    sp.allocate(maxdim);
    if (o.diag_range)
        sp.load_diag_with(op, o.diag_range, n, o.diag_partial);
    else
        sp.load_diag(h_diag, o.diag_partial);
    // Sums over the rows complete by one small all-reduce, and the authority's values decide.
    auto complete = [&](double* v, std::size_t cnt) {
        if (nranks > 1) {
            dist.sum_small(v, cnt);
            dist.authoritative(v, cnt * sizeof(double));
        }
    };
    auto norms = [&](Vec v, int cnt) {
        std::vector<double> sq(static_cast<std::size_t>(cnt));
        for (int i = 0; i < cnt; ++i) {
            const double r = sp.nrm2_col(v, i);
            sq[static_cast<std::size_t>(i)] = r * r;
        }
        complete(sq.data(), sq.size());
        for (double& x : sq)
            x = std::sqrt(x);
        return sq;
    };
    // The authority's transformation (a × b) and b, so that every rank keeps the same columns.
    auto agreed = [&](std::vector<double>& T, int a, int* b) {
        if (nranks <= 1)
            return;
        std::vector<double> buf(1 + static_cast<std::size_t>(a) * a, 0.0);
        buf[0] = *b;
        std::copy(T.begin(), T.end(), buf.begin() + 1);
        dist.authoritative(buf.data(), buf.size() * sizeof(double));
        *b = static_cast<int>(buf[0]);
        T.assign(buf.begin() + 1, buf.begin() + 1 + static_cast<std::ptrdiff_t>(*b) * a);
    };
    // The new columns R[0, a) orthonormalized against V[0, m) and among themselves into V[m, m + b):
    // CGS2 against V, then SVQB twice on the block's Gram matrix. A column's norm before the CGS2 is
    // the sum of its squared coefficients and its squared norm after (V orthonormal), so a column
    // that the CGS2 left at rounding level is told apart without another collective. Returns b.
    auto orthonormalize = [&](int m, int a) {
        std::vector<double> base(static_cast<std::size_t>(a), 0.0);
        if (m > 0)
            for (int pass = 0; pass < 2; ++pass) {
                sp.project_block(m, a);
                std::vector<double> c(static_cast<std::size_t>(m) * a);
                sp.read_coeffs(m * a, c.data());
                if (nranks > 1) {
                    complete(c.data(), c.size());
                    sp.write_coeffs(m * a, c.data());
                }
                for (int j = 0; j < a; ++j)
                    for (int i = 0; i < m; ++i)
                        base[static_cast<std::size_t>(j)] +=
                            c[static_cast<std::size_t>(j) * m + i] * c[static_cast<std::size_t>(j) * m + i];
                sp.subtract_block(m, a);
            }
        std::vector<double> g(static_cast<std::size_t>(a) * a);
        sp.gram_block(Vec::R, 0, a, g.data());
        complete(g.data(), g.size());
        for (int j = 0; j < a; ++j)
            base[static_cast<std::size_t>(j)] += g[static_cast<std::size_t>(j) * a + j];
        int b1 = 0;
        std::vector<double> T1 = svqb(g, a, base.data(), &b1);
        agreed(T1, a, &b1);
        if (b1 == 0)
            return 0;
        sp.r_to_v(m, a, T1.data(), b1);
        g.assign(static_cast<std::size_t>(b1) * b1, 0.0);
        sp.gram_block(Vec::V0, m, b1, g.data());
        complete(g.data(), g.size());
        int b2 = 0;
        std::vector<double> T2 = svqb(g, b1, nullptr, &b2);
        agreed(T2, b1, &b2);
        if (b2 > 0)
            sp.v_to_v(m, b1, T2.data(), b2);
        return b2;
    };

    // This rank's rows of the vectors.
    const std::size_t nl = sp.rows();
    const std::size_t lo = nl * static_cast<std::size_t>(dist.rank());
    const std::size_t own = lo < static_cast<std::size_t>(n) ? std::min(nl, static_cast<std::size_t>(n) - lo) : 0;
    const std::size_t len = o.sliced ? nl : static_cast<std::size_t>(n); // one vector of h_psi
    // The guesses; a zero one is seeded from the lowest diagonal entries.
    if (o.sliced)
        sp.load_block_rows(h_psi, 0, kk);
    else
        sp.load_block(h_psi, 0, kk);
    std::vector<double> nr = norms(Vec::R, kk);
    std::vector<int> cold;
    for (int i = 0; i < kk; ++i)
        if (nr[static_cast<std::size_t>(i)] < 1e-300)
            cold.push_back(i);
    std::vector<long> seeds;
    auto seed_at = [&](int i) {
        if (seeds.empty())
            seeds = lowest_diagonal(sp, dist, h_diag, n, kk);
        if (static_cast<std::size_t>(i) >= seeds.size())
            throw std::runtime_error("davidson_block: fewer basis states than roots");
        return seeds[static_cast<std::size_t>(i)];
    };
    for (int i : cold) {
        const std::vector<double> v = cold_seed(n, seed_at(i), i, o.sliced, lo, own, nl);
        if (o.sliced)
            sp.load_block_rows(v.data(), i, 1);
        else
            sp.load_block(v.data(), i, 1);
    }
    int m = orthonormalize(0, kk);
    if (m < kk) {
        // dependent guesses: the cold seeds of the roots past the independent ones
        std::vector<double> more(static_cast<std::size_t>(kk - m) * len);
        for (int i = m; i < kk; ++i) {
            const std::vector<double> v = cold_seed(n, seed_at(i), i, o.sliced, lo, own, nl);
            std::copy(v.begin(),
                      v.end(),
                      more.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(i - m) * len));
        }
        if (o.sliced)
            sp.load_block_rows(more.data(), 0, kk - m);
        else
            sp.load_block(more.data(), 0, kk - m);
        m += orthonormalize(m, kk - m);
        if (m < kk)
            throw std::runtime_error("davidson_block: no " + std::to_string(kk) + " independent guesses");
    }

    std::vector<double> theta(static_cast<std::size_t>(kk)), rn(static_cast<std::size_t>(kk), 0.0);
    std::vector<double> s_prev; // the previous Ritz coefficients (m_prev × kk), empty before the first
    int m_prev = 0, fresh = m;
    bool have_x = false;
    for (int it = 0; it < o.max_it; ++it) {
        res.iterations = it + 1;
        sp.apply_block(op, m - fresh, fresh);
        // Hss = Vᵀ·W (m × m column-major): one GEMM over the local rows and one m² all-reduce.
        std::vector<double> hss(static_cast<std::size_t>(m) * m);
        sp.gram(m, hss.data());
        complete(hss.data(), hss.size());
        for (const double x : hss)
            if (!std::isfinite(x))
                throw std::runtime_error("davidson: non-finite projected Hamiltonian at iteration "
                                         + std::to_string(it + 1)
                                         + " (a non-finite σ from the matvec; COMPOP_NAN_CHECK=1 locates it)");
        DenseMatrix A(m, m, 0.0);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                A(i, j) = hss[static_cast<std::size_t>(j) * m + i];
        std::vector<double> ev;
        DenseMatrix S;
        eigh(A, ev, &S);
        std::vector<double> sk(static_cast<std::size_t>(m) * kk);
        for (int j = 0; j < kk; ++j) {
            theta[static_cast<std::size_t>(j)] = ev[static_cast<std::size_t>(j)];
            for (int i = 0; i < m; ++i)
                sk[static_cast<std::size_t>(j) * m + i] = S(i, j);
        }
        res.theta_next = m > kk ? ev[static_cast<std::size_t>(kk)] : std::numeric_limits<double>::quiet_NaN();
        sp.ritz_block(m, sk.data(), theta.data());
        have_x = true;
        // Converge on the true residuals only; the authority's norms decide for everyone.
        rn = norms(Vec::R, kk);
        double worst = 0.0;
        std::vector<int> act;
        for (int i = 0; i < kk; ++i) {
            worst = std::max(worst, rn[static_cast<std::size_t>(i)]);
            if (!(rn[static_cast<std::size_t>(i)] < o.rtol))
                act.push_back(i);
        }
        const int a = static_cast<int>(act.size());
        if (o.trace)
            std::fprintf(stderr, "  [DAV] it=%d m=%d active=%d lam0=%.10f rn=%.3e\n", it, m, a, theta[0], worst);
        if (a == 0)
            break;
        // Restart when the new columns do not fit, voted across ranks: V = [X, the previous Ritz
        // vectors orthogonalized against X], W likewise.
        int restart = (m + a > maxdim || !sp.grow(m + a, m)) ? 1 : 0;
        dist.agree_max(restart);
        if (restart) {
            int p = 0;
            std::vector<double> q;
            if (!s_prev.empty()) {
                // the previous coefficients padded to m, minus their part along the current ones (twice)
                std::vector<double> y(static_cast<std::size_t>(m) * kk, 0.0);
                for (int j = 0; j < kk; ++j)
                    std::copy(s_prev.begin() + static_cast<std::ptrdiff_t>(j) * m_prev,
                              s_prev.begin() + static_cast<std::ptrdiff_t>(j + 1) * m_prev,
                              y.begin() + static_cast<std::ptrdiff_t>(j) * m);
                for (int pass = 0; pass < 2; ++pass)
                    for (int j = 0; j < kk; ++j) {
                        double* yj = y.data() + static_cast<std::size_t>(j) * m;
                        for (int c = 0; c < kk; ++c) {
                            const double* sc = sk.data() + static_cast<std::size_t>(c) * m;
                            double d = 0.0;
                            for (int i = 0; i < m; ++i)
                                d += sc[i] * yj[i];
                            for (int i = 0; i < m; ++i)
                                yj[i] -= d * sc[i];
                        }
                    }
                for (int j = 0; j < kk; ++j) {
                    double* yj = y.data() + static_cast<std::size_t>(j) * m;
                    for (int pass = 0; pass < 2; ++pass)
                        for (int c = 0; c < p; ++c) {
                            const double* qc = q.data() + static_cast<std::size_t>(c) * m;
                            double d = 0.0;
                            for (int i = 0; i < m; ++i)
                                d += qc[i] * yj[i];
                            for (int i = 0; i < m; ++i)
                                yj[i] -= d * qc[i];
                        }
                    double nn = 0.0;
                    for (int i = 0; i < m; ++i)
                        nn += yj[i] * yj[i];
                    if (!(std::sqrt(nn) > 1e-10))
                        continue;
                    const double s = 1.0 / std::sqrt(nn);
                    for (int i = 0; i < m; ++i)
                        yj[i] *= s;
                    q.insert(q.end(), yj, yj + m);
                    ++p;
                }
                // every rank restarts from the authority's basis
                if (nranks > 1) {
                    std::vector<double> buf(1 + q.size() + static_cast<std::size_t>(m) * (kk - p));
                    buf[0] = p;
                    std::copy(q.begin(), q.end(), buf.begin() + 1);
                    dist.authoritative(buf.data(), (1 + static_cast<std::size_t>(m) * kk) * sizeof(double));
                    p = static_cast<int>(buf[0]);
                    q.assign(buf.begin() + 1, buf.begin() + 1 + static_cast<std::ptrdiff_t>(p) * m);
                }
            }
            sp.restart_block(m, q.data(), p);
            m = kk + p;
            sp.residuals(theta.data());
            // the Ritz vectors just placed are the next iteration's previous ones
            m_prev = m;
            s_prev.assign(static_cast<std::size_t>(m) * kk, 0.0);
            for (int j = 0; j < kk; ++j)
                s_prev[static_cast<std::size_t>(j) * m + j] = 1.0;
            if (!sp.grow(m + a, m))
                throw std::runtime_error("davidson_block: no room for the restarted subspace");
        }
        else {
            m_prev = m;
            s_prev = sk;
        }
        sp.compact(act.data(), a);
        std::vector<double> th(static_cast<std::size_t>(a));
        for (int j = 0; j < a; ++j)
            th[static_cast<std::size_t>(j)] = theta[static_cast<std::size_t>(act[static_cast<std::size_t>(j)])];
        sp.precondition_block(th.data(), a);
        fresh = orthonormalize(m, a);
        if (fresh == 0) {
            if (o.trace)
                std::fprintf(stderr, "  [DAV] BREAKDOWN rn=%.3e\n", worst);
            break;
        }
        m += fresh;
    }
    if (!have_x)
        throw std::runtime_error("davidson_block: no iteration completed");
    if (o.sliced)
        sp.store_block_rows(h_psi, kk);
    else
        sp.store_block(h_psi, kk);
    for (int i = 0; i < kk; ++i) {
        res.energies[static_cast<std::size_t>(i)] = theta[static_cast<std::size_t>(i)];
        res.residuals[static_cast<std::size_t>(i)] = rn[static_cast<std::size_t>(i)];
    }
    return res;
}

} // namespace compop
