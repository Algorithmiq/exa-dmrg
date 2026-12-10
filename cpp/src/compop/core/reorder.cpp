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

#include "compop/core/reorder.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

extern "C" void dsyevd_(const char* jobz,
                        const char* uplo,
                        const int* n,
                        double* a,
                        const int* lda,
                        double* w,
                        double* work,
                        const int* lwork,
                        int* iwork,
                        const int* liwork,
                        int* info);

namespace compop {

ReorderMode reorder_mode_from_name(const std::string& name) {
    if (name == "off")
        return ReorderMode::Off;
    if (name == "fiedler")
        return ReorderMode::Fiedler;
    if (name == "fiedler-mi")
        return ReorderMode::FiedlerMi;
    throw std::invalid_argument("reorder must be 'off', 'fiedler', 'fiedler-mi' or a permutation, got '" + name + "'");
}

const char* reorder_mode_name(ReorderMode m) {
    switch (m) {
        case ReorderMode::Off:
            return "off";
        case ReorderMode::Fiedler:
            return "fiedler";
        case ReorderMode::FiedlerMi:
            return "fiedler-mi";
        case ReorderMode::Explicit:
            return "explicit";
    }
    return "off";
}

int reorder_probe_bond(const ReorderOptions& r, int max_bond) {
    const int m = r.probe_bond > 0 ? r.probe_bond : std::max(16, max_bond / 8);
    return std::min(m, max_bond);
}

std::vector<double> exchange_interaction_matrix(const FCIDUMP& fd) {
    const int K = fd.norb;
    const std::size_t k = static_cast<std::size_t>(K);
    if (fd.h1e.size() != k * k || fd.h2e.size() != k * k * k * k
        || (fd.uhf && (fd.h1b.size() != k * k || fd.h2ab.size() != k * k * k * k || fd.h2bb.size() != k * k * k * k)))
        throw std::invalid_argument("exchange_interaction_matrix: the integrals are not dense norb x norb and norb^4");
    std::vector<double> out(k * k);
    for (std::size_t p = 0; p < k; ++p)
        for (std::size_t q = 0; q < k; ++q) {
            const std::size_t pq = p * k + q, pqqp = ((p * k + q) * k + q) * k + p;
            const double h = fd.uhf ? fd.h1e[pq] + fd.h1b[pq] : fd.h1e[pq];
            const double g = fd.uhf ? (fd.h2e[pqqp] + 2.0 * fd.h2ab[pqqp]) + fd.h2bb[pqqp] : fd.h2e[pqqp];
            // Rounded before the sum, as numpy does; volatile keeps the two from fusing.
            volatile double tie = std::fabs(h) * 1e-7;
            out[pq] = tie + std::fabs(g);
        }
    return out;
}

namespace {
// numpy's pairwise summation of a contiguous row (add.reduce), so the row sums agree to the bit.
double pairwise_sum(const double* a, std::size_t n) {
    if (n < 8) {
        double res = 0.0;
        for (std::size_t i = 0; i < n; ++i)
            res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (std::size_t j = 0; j < 8; ++j)
            r[j] = a[j];
        std::size_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (std::size_t j = 0; j < 8; ++j)
                r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i)
            res += a[i];
        return res;
    }
    std::size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}
} // namespace

void canonical_fiedler_sign(std::vector<double>& f) {
    const std::size_t n = f.size();
    const double c = 0.5 * static_cast<double>(n > 0 ? n - 1 : 0);
    double s = 0.0, scale = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        s += (static_cast<double>(i) - c) * f[i];
        scale += std::fabs(static_cast<double>(i) - c) * std::fabs(f[i]);
    }
    bool flip = s < 0.0;
    if (std::fabs(s) <= kFiedlerSignTol * scale) {
        double big = 0.0;
        for (const double v : f)
            big = std::max(big, std::fabs(v));
        for (std::size_t i = 0; i < n; ++i)
            if (std::fabs(f[i]) >= big - kFiedlerSignTol * big) {
                flip = f[i] < 0.0;
                break;
            }
    }
    if (flip)
        for (double& v : f)
            v = -v;
}

std::vector<int> order_by_fiedler_vector(const std::vector<double>& f) {
    std::vector<int> order(f.size());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::stable_sort(order, [&f](int x, int y) {
        return f[static_cast<std::size_t>(x)] < f[static_cast<std::size_t>(y)];
    });
    double big = 0.0;
    for (const double v : f) {
        big = std::max(big, std::fabs(v));
    }
    const double tol = kFiedlerTieTol * big;
    for (std::size_t first = 0; first < order.size();) {
        const double anchor = f[static_cast<std::size_t>(order[first])];
        std::size_t last = first + 1;
        while (last < order.size() && f[static_cast<std::size_t>(order[last])] - anchor <= tol) {
            ++last;
        }
        std::sort(order.begin() + static_cast<std::ptrdiff_t>(first),
                  order.begin() + static_cast<std::ptrdiff_t>(last));
        first = last;
    }
    return order;
}

std::vector<int> fiedler_order(const std::vector<double>& interaction, int n) {
    if (n < 0 || interaction.size() != static_cast<std::size_t>(n) * static_cast<std::size_t>(n))
        throw std::invalid_argument("fiedler_order: the interaction matrix must be n x n");
    for (const double v : interaction)
        if (!std::isfinite(v))
            throw std::invalid_argument("fiedler_order: the interaction matrix is not finite");
    std::vector<int> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    if (n < 2)
        return order;
    const std::size_t N = static_cast<std::size_t>(n);
    std::vector<double> deg(N);
    for (std::size_t i = 0; i < N; ++i)
        deg[i] = pairwise_sum(&interaction[i * N], N);
    // Column-major, a[i + j·n] = L[i][j]: what LAPACK reads as L itself.
    std::vector<double> a(N * N);
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j)
            a[i + j * N] = (i == j ? deg[i] : 0.0) - interaction[i * N + j];
    const char jobz = 'V', uplo = 'L';
    std::vector<double> w(N);
    int info = 0, lwork = -1, liwork = -1, iwq = 0;
    double wq = 0.0;
    dsyevd_(&jobz, &uplo, &n, a.data(), &n, w.data(), &wq, &lwork, &iwq, &liwork, &info);
    if (info != 0)
        throw std::runtime_error("fiedler_order: dsyevd workspace query failed");
    lwork = static_cast<int>(wq);
    liwork = iwq;
    std::vector<double> work(static_cast<std::size_t>(std::max(lwork, 1)));
    std::vector<int> iwork(static_cast<std::size_t>(std::max(liwork, 1)));
    dsyevd_(&jobz, &uplo, &n, a.data(), &n, w.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0)
        throw std::runtime_error("fiedler_order: dsyevd failed (info " + std::to_string(info) + ")");
    const double norm = std::max(std::fabs(w[0]), std::fabs(w[N - 1]));
    if (norm > 0.0) {
        const double gap_low = (w[1] - w[0]) / norm;
        const double gap_high = N >= 3 ? (w[2] - w[1]) / norm : 1.0;
        if (gap_low < kFiedlerGapTol || gap_high < kFiedlerGapTol) {
            std::fprintf(stderr,
                         "[compop] warning: the Fiedler vector is degenerate or nearly so (one of "
                         "(lambda2 - lambda1) / ||L|| = %.3e, (lambda3 - lambda2) / ||L|| = %.3e is below %.0e). "
                         "The orbital order may not be reproducible between LAPACK builds\n",
                         gap_low,
                         gap_high,
                         kFiedlerGapTol);
        }
    }
    std::vector<double> f(a.begin() + static_cast<std::ptrdiff_t>(N), a.begin() + static_cast<std::ptrdiff_t>(2 * N));
    canonical_fiedler_sign(f);
    return order_by_fiedler_vector(f);
}

void check_order(const std::vector<int>& order, int n) {
    std::vector<char> seen(static_cast<std::size_t>(std::max(n, 0)), 0);
    bool ok = static_cast<int>(order.size()) == n;
    for (std::size_t i = 0; ok && i < order.size(); ++i) {
        const int o = order[i];
        ok = o >= 0 && o < n && !seen[static_cast<std::size_t>(o)];
        if (ok)
            seen[static_cast<std::size_t>(o)] = 1;
    }
    if (!ok) {
        std::string s;
        for (std::size_t i = 0; i < order.size(); ++i)
            s += (i ? ", " : "") + std::to_string(order[i]);
        throw std::invalid_argument("orbital order [" + s + "] is not a permutation of the " + std::to_string(n)
                                    + " orbitals");
    }
}

namespace {
// y[m] = x[order-permuted index], for one dense block: new index k on every axis reads orbital
// order[k].
void permute_block(std::vector<double>& x, const std::vector<int>& order, int ndim) {
    if (x.empty())
        return;
    const std::size_t K = order.size();
    std::vector<double> y(x.size());
    if (ndim == 2) {
        for (std::size_t i = 0; i < K; ++i)
            for (std::size_t j = 0; j < K; ++j)
                y[i * K + j] = x[static_cast<std::size_t>(order[i]) * K + static_cast<std::size_t>(order[j])];
    }
    else {
        const long long kk = static_cast<long long>(K);
#pragma omp parallel for schedule(static)
        for (long long i = 0; i < kk; ++i)
            for (std::size_t j = 0; j < K; ++j)
                for (std::size_t k = 0; k < K; ++k) {
                    const std::size_t src = ((static_cast<std::size_t>(order[static_cast<std::size_t>(i)]) * K
                                              + static_cast<std::size_t>(order[j]))
                                                 * K
                                             + static_cast<std::size_t>(order[k]))
                                            * K;
                    const std::size_t dst = ((static_cast<std::size_t>(i) * K + j) * K + k) * K;
                    for (std::size_t l = 0; l < K; ++l)
                        y[dst + l] = x[src + static_cast<std::size_t>(order[l])];
                }
    }
    x.swap(y);
}
} // namespace

void permute_orbitals(FCIDUMP& fd, const std::vector<int>& order) {
    check_order(order, fd.norb);
    permute_block(fd.h1e, order, 2);
    permute_block(fd.h1b, order, 2);
    permute_block(fd.h2e, order, 4);
    permute_block(fd.h2ab, order, 4);
    permute_block(fd.h2bb, order, 4);
    if (fd.orbsym.size() == order.size()) {
        std::vector<int> s(order.size());
        for (std::size_t k = 0; k < order.size(); ++k)
            s[k] = fd.orbsym[static_cast<std::size_t>(order[k])];
        fd.orbsym.swap(s);
    }
}

void to_orbital_order(std::vector<double>& x, const std::vector<int>& order, int ndim, int width) {
    if (order.empty() || x.empty())
        return;
    const std::size_t w = static_cast<std::size_t>(width), n = order.size() * w;
    std::size_t size = 1;
    for (int d = 0; d < ndim; ++d)
        size *= n;
    if (x.size() != size)
        throw std::invalid_argument("to_orbital_order: the array does not match the orbital count");
    // m[i] = the orbital-order index of site-order index i.
    std::vector<std::size_t> m(n);
    for (std::size_t i = 0; i < n; ++i)
        m[i] = static_cast<std::size_t>(order[i / w]) * w + i % w;
    std::vector<double> y(size);
    if (ndim == 1) {
        for (std::size_t i = 0; i < n; ++i)
            y[m[i]] = x[i];
    }
    else if (ndim == 2) {
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                y[m[i] * n + m[j]] = x[i * n + j];
    }
    else if (ndim == 4) {
        const long long nn = static_cast<long long>(n);
#pragma omp parallel for schedule(static)
        for (long long i = 0; i < nn; ++i)
            for (std::size_t j = 0; j < n; ++j)
                for (std::size_t k = 0; k < n; ++k) {
                    const std::size_t src = ((static_cast<std::size_t>(i) * n + j) * n + k) * n;
                    const std::size_t dst = ((m[static_cast<std::size_t>(i)] * n + m[j]) * n + m[k]) * n;
                    for (std::size_t l = 0; l < n; ++l)
                        y[dst + m[l]] = x[src + l];
                }
    }
    else {
        throw std::invalid_argument("to_orbital_order: ndim must be 1, 2 or 4");
    }
    x.swap(y);
}

} // namespace compop
