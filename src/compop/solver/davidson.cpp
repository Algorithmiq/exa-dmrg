// The Davidson solver over a vector space (solver/davidson.hpp).
#include "compop/solver/davidson.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "compop/core/linalg.hpp"
#include "compop/core/matrix.hpp"
#include "compop/solver/linear_operator.hpp"
#include "compop/solver/vector_space.hpp"

namespace compop {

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
    const int n = op.size();
    if (n <= 0)
        return 1e18; // empty in-sector (no blocks)
    const int nranks = dist.size();
    const std::size_t nl = sp.rows();
    const std::size_t lo = nl * static_cast<std::size_t>(dist.rank()); // this slice's start
    const std::size_t own = lo < static_cast<std::size_t>(n) ? std::min(nl, static_cast<std::size_t>(n) - lo)
                                                             : 0; // real (unpadded) entries in this slice
    const int maxdim = o.fit >= 0 ? sp.fit_agreed(o.maxdim, o.fit, o.release_cd) : sp.fit(o.maxdim);
    sp.audit(op, h_diag, h_psi);
    sp.allocate(maxdim);
    sp.load_guess(h_psi);
    sp.load_diag(h_diag, o.diag_partial);
    // Norms and subspace projections are sums over the WHOLE vector, so every slice reduction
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
        std::vector<double> tmp(static_cast<std::size_t>(n));
        unsigned long sd = 12345;
        for (double& x : tmp) { // the same stream on every rank, so the slices agree
            sd ^= sd << 13;
            sd ^= sd >> 7;
            sd ^= sd << 17;
            x = ((sd % 20001) / 10000.0 - 1.0) * 1e-3;
        }
        // Seed index = the lowest-diagonal basis state. The caller may hand over only this rank's
        // TERM SHARE of the diagonal, whose minimum is rank-dependent — and a seed that differs
        // between ranks makes their slices belong to DIFFERENT vectors, which the completions then
        // mix into nonsense. Agree on it: the completed slice is in the space, so take the global
        // minimum value and, among the ranks attaining it, the smallest index.
        int mi = 0;
        if (nranks > 1) {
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
            int idx = (bi >= 0 && best == gbest) ? static_cast<int>(bi) : INT_MAX;
            dist.agree_min(idx);
            if (idx != INT_MAX)
                mi = idx;
        }
        else {
            for (int i = 1; i < n; ++i)
                if (h_diag[i] < h_diag[mi])
                    mi = i;
        }
        tmp[static_cast<std::size_t>(mi)] += 1.0;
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
        if (nranks > 1) { // every rank must run the Rayleigh problem on the SAME matrix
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
        // Restart when the subspace hits maxdim OR it cannot grow (memory exhausted mid-solve —
        // degrade to a restart, never die): V = {x}, W = {Hx}. VOTED across ranks: one rank's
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
    sp.store_x(h_psi);
    return lam;
}

} // namespace compop
