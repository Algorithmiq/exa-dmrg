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

// The eigensolvers of the decimation. Without arguments: the host's dimension limit, the tier of a
// sector, and the device eigensolve against the host one at small dimensions, with the device
// buffers growing, shrinking and released. With --large: a device eigensolve of dimension 24 576,
// whose workspace of 4 n² doubles exceeds a 32-bit count (about 24 GB of device memory), the host's
// refusal above its limit, and the device's error for a sector larger than its memory. The device
// parts skip without a device.

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/matrix.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/util/config.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {

// The spectrum of a density sector: 10^(-14 j / n), j = 0 … n − 1, with the last `zeros` set to 0 (a
// rank-deficient density).
std::vector<double> rho_spectrum(int n, int zeros = 0) {
    std::vector<double> lam(static_cast<std::size_t>(n));
    for (int j = 0; j < n; ++j)
        lam[static_cast<std::size_t>(j)] = j < n - zeros ? std::pow(10.0, -14.0 * j / n) : 0.0;
    return lam;
}

// Q diag(lam) Qᵀ with Q the product of three Householder reflections of random direction, built
// in O(n²): each reflection H = 1 − 2uuᵀ turns M into HMH = M − 2upᵀ − 2puᵀ + 4(uᵀp)uuᵀ, p = Mu.
// Symmetric, so its row-major bytes are also its column-major ones.
std::vector<double> rho_like(const std::vector<double>& lam, unsigned seed) {
    const int n = static_cast<int>(lam.size());
    const std::size_t un = static_cast<std::size_t>(n);
    std::vector<double> m(un * un, 0.0);
    for (std::size_t i = 0; i < un; ++i)
        m[i * un + i] = lam[i];
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gauss;
    std::vector<double> u(un), p(un);
    for (int r = 0; r < 3; ++r) {
        double nrm = 0.0;
        for (auto& x : u) {
            x = gauss(rng);
            nrm += x * x;
        }
        for (auto& x : u)
            x /= std::sqrt(nrm);
        double g = 0.0;
        for (std::size_t i = 0; i < un; ++i) {
            const double* row = &m[i * un];
            double s = 0.0;
            for (std::size_t j = 0; j < un; ++j)
                s += row[j] * u[j];
            p[i] = s;
            g += u[i] * s;
        }
        for (std::size_t i = 0; i < un; ++i) {
            double* row = &m[i * un];
            const double ui = u[i], pi = p[i];
            for (std::size_t j = 0; j < un; ++j)
                row[j] += -2.0 * (ui * p[j] + pi * u[j]) + 4.0 * g * ui * u[j];
        }
    }
    return m;
}

// y = A x for the symmetric row-major A.
std::vector<double> sym_mul(const std::vector<double>& a, const std::vector<double>& x) {
    const std::size_t n = x.size();
    std::vector<double> y(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double* row = &a[i * n];
        double s = 0.0;
        for (std::size_t j = 0; j < n; ++j)
            s += row[j] * x[j];
        y[i] = s;
    }
    return y;
}

// y = V x and z = Vᵀ y for the column-major V of eigenvector columns.
std::vector<double> col_mul(const std::vector<double>& v, const std::vector<double>& x) {
    const std::size_t n = x.size();
    std::vector<double> y(n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        const double* col = &v[j * n];
        const double xj = x[j];
        for (std::size_t i = 0; i < n; ++i)
            y[i] += col[i] * xj;
    }
    return y;
}
std::vector<double> col_tmul(const std::vector<double>& v, const std::vector<double>& y) {
    const std::size_t n = y.size();
    std::vector<double> z(n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        const double* col = &v[j * n];
        double s = 0.0;
        for (std::size_t i = 0; i < n; ++i)
            s += col[i] * y[i];
        z[j] = s;
    }
    return z;
}

double norm(const std::vector<double>& x) {
    double s = 0.0;
    for (const double e : x)
        s += e * e;
    return std::sqrt(s);
}

// The largest relative residual ‖A V x − V (w ∘ x)‖ / ‖A‖‖x‖ and orthogonality defect ‖Vᵀ V x − x‖ / ‖x‖
// over `probes` random x: the whole decomposition in O(n²) per probe. ‖A‖ = 1 for the test spectra.
void probe_decomposition(const std::vector<double>& a,
                         const std::vector<double>& w,
                         const std::vector<double>& v,
                         int probes,
                         double* res,
                         double* orth) {
    const std::size_t n = w.size();
    std::mt19937_64 rng(7);
    std::normal_distribution<double> gauss;
    *res = *orth = 0.0;
    for (int t = 0; t < probes; ++t) {
        std::vector<double> x(n), wx(n);
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = gauss(rng);
            wx[i] = w[i] * x[i];
        }
        const std::vector<double> vx = col_mul(v, x), avx = sym_mul(a, vx), vwx = col_mul(v, wx);
        const std::vector<double> vtvx = col_tmul(v, vx);
        std::vector<double> r(n), o(n);
        for (std::size_t i = 0; i < n; ++i) {
            r[i] = avx[i] - vwx[i];
            o[i] = vtvx[i] - x[i];
        }
        *res = std::max(*res, norm(r) / norm(x));
        *orth = std::max(*orth, norm(o) / norm(x));
    }
}

// The largest column residual ‖A v_j − w_j v_j‖ and overlap defect |v_jᵀ v_k − δ_jk| over the
// columns `cols`, with one pass over A.
void check_columns(const std::vector<double>& a,
                   const std::vector<double>& w,
                   const std::vector<double>& v,
                   const std::vector<int>& cols,
                   double* res,
                   double* orth) {
    const std::size_t n = w.size(), nc = cols.size();
    std::vector<std::vector<double>> vc(nc), avc(nc, std::vector<double>(n));
    for (std::size_t c = 0; c < nc; ++c)
        vc[c].assign(v.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(cols[c]) * n),
                     v.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(cols[c] + 1) * n));
    for (std::size_t i = 0; i < n; ++i) {
        const double* row = &a[i * n];
        for (std::size_t c = 0; c < nc; ++c) {
            double s = 0.0;
            for (std::size_t j = 0; j < n; ++j)
                s += row[j] * vc[c][j];
            avc[c][i] = s;
        }
    }
    *res = *orth = 0.0;
    for (std::size_t c = 0; c < nc; ++c) {
        const double wc = w[static_cast<std::size_t>(cols[c])];
        std::vector<double> r(n);
        for (std::size_t i = 0; i < n; ++i)
            r[i] = avc[c][i] - wc * vc[c][i];
        *res = std::max(*res, norm(r));
        for (std::size_t k = 0; k < nc; ++k) {
            double s = 0.0;
            for (std::size_t i = 0; i < n; ++i)
                s += vc[c][i] * vc[k][i];
            *orth = std::max(*orth, std::fabs(s - (c == k ? 1.0 : 0.0)));
        }
    }
}

// The largest difference between the solver's ascending eigenvalues and the sorted spectrum.
double eigenvalue_error(const std::vector<double>& w, std::vector<double> lam) {
    std::sort(lam.begin(), lam.end());
    double e = 0.0;
    for (std::size_t i = 0; i < w.size(); ++i)
        e = std::max(e, std::fabs(w[i] - lam[i]));
    return e;
}

// The device and the host decompose a ρ-like matrix the same way: the same eigenvalues, residual
// and orthogonality at roundoff, and the same eigenvectors up to sign where the spectrum separates
// them (weights ≥ 1e-6; below, neighbouring weights lie within roundoff of each other).
void device_matches_host(int n, int zeros, unsigned seed) {
    const std::vector<double> lam = rho_spectrum(n, zeros);
    const std::vector<double> a = rho_like(lam, seed);
    std::vector<double> wd(static_cast<std::size_t>(n)), vd(static_cast<std::size_t>(n) * n);
    CHECK(gpu_eigh(n, a.data(), wd.data(), vd.data()));
    DenseMatrix A(n, n, std::vector<double>(a));
    std::vector<double> wh;
    DenseMatrix Vh;
    eigh(A, wh, &Vh);
    std::vector<double> vh(static_cast<std::size_t>(n) * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            vh[static_cast<std::size_t>(j) * n + i] = Vh(i, j);
    CHECK(eigenvalue_error(wd, lam) < 1e-13);
    CHECK(eigenvalue_error(wh, lam) < 1e-13);
    double rd = 0, od = 0, rh = 0, oh = 0;
    probe_decomposition(a, wd, vd, 2, &rd, &od);
    probe_decomposition(a, wh, vh, 2, &rh, &oh);
    CHECK(rd < 1e-12 && od < 1e-12);
    CHECK(rh < 1e-12 && oh < 1e-12);
    double worst = 0.0;
    for (int j = 0; j < n; ++j) {
        if (wh[static_cast<std::size_t>(j)] < 1e-6)
            continue;
        double s = 0.0;
        for (int i = 0; i < n; ++i)
            s += vd[static_cast<std::size_t>(j) * n + i] * vh[static_cast<std::size_t>(j) * n + i];
        worst = std::max(worst, 1.0 - std::fabs(s));
    }
    CHECK(worst < 1e-10);
    std::printf("  n %5d (zeros %d): eigenvalue error device %.1e host %.1e, residual %.1e/%.1e, "
                "orthogonality %.1e/%.1e, eigenvector 1 - |overlap| %.1e\n",
                n,
                zeros,
                eigenvalue_error(wd, lam),
                eigenvalue_error(wh, lam),
                rd,
                rh,
                od,
                oh,
                worst);
}

void host_limit() {
    const long long m = eigh_host_max_dim();
    CHECK(m == 32766);
    CHECK(1 + 6 * m + 2 * m * m <= INT_MAX);
    CHECK(1 + 6 * (m + 1) + 2 * (m + 1) * (m + 1) > INT_MAX);
    // Without eigenvectors the workspace stays small: no limit.
    DenseMatrix A(2, 2, 1.0);
    std::vector<double> w;
    eigh(A, w);
    CHECK_CLOSE(w[0], 0.0, 1e-14);
    CHECK_CLOSE(w[1], 2.0, 1e-14);
}

void tiers() {
    const int big = eigh_host_max_dim() + 1;
    Config c; // the defaults: gpu_eigh auto from gpu_eigh_dim 256
    CHECK(eigh_tier(c, 1, false) == EighTier::HostSmall);
    CHECK(eigh_tier(c, 511, false) == EighTier::HostSmall);
    CHECK(eigh_tier(c, 512, false) == EighTier::HostWide);
    CHECK(eigh_tier(c, big, false) == EighTier::HostWide); // the host refuses it
    CHECK(eigh_tier(c, 255, true) == EighTier::HostSmall);
    CHECK(eigh_tier(c, 256, true) == EighTier::Device);
    CHECK(eigh_tier(c, big, true) == EighTier::Device);
    c.gpu_eigh = 1;
    CHECK(eigh_tier(c, 63, true) == EighTier::HostSmall);
    CHECK(eigh_tier(c, 64, true) == EighTier::Device);
    CHECK(eigh_tier(c, 64, false) == EighTier::HostSmall);
    c.gpu_eigh = 0; // the host, except the sectors it cannot solve
    CHECK(eigh_tier(c, 600, true) == EighTier::HostWide);
    CHECK(eigh_tier(c, big - 1, true) == EighTier::HostWide);
    CHECK(eigh_tier(c, big, true) == EighTier::Device);
    CHECK(eigh_tier(c, big, false) == EighTier::HostWide);
    c.gpu_eigh = -1;
    c.gpu_eigh_dim = 50000;
    CHECK(eigh_tier(c, big - 1, true) == EighTier::HostWide);
    CHECK(eigh_tier(c, big, true) == EighTier::Device);
}

void device_small() {
    // Nothing to solve, and a 1 × 1 sector.
    CHECK(!gpu_eigh(0, nullptr, nullptr, nullptr));
    const double a1 = 0.25;
    double w1 = 0.0, v1 = 0.0;
    CHECK(gpu_eigh(1, &a1, &w1, &v1));
    CHECK_CLOSE(w1, 0.25, 1e-15);
    CHECK_CLOSE(std::fabs(v1), 1.0, 1e-15);
    // Growing, shrinking (the larger buffers reused) and growing again after a release.
    device_matches_host(300, 0, 1);
    device_matches_host(1000, 0, 2);
    device_matches_host(64, 0, 3);
    device_matches_host(700, 350, 4); // rank-deficient: a degenerate zero eigenvalue
    gpu_eigh_release();
    gpu_eigh_release(); // a second release frees nothing
    device_matches_host(500, 0, 5);
    gpu_eigh_release();
}

// A device eigensolve of dimension 24 576 on a ρ-like matrix: eigenvalues, the residual and the
// orthogonality of the whole decomposition by random probes, and of 24 columns exactly.
void device_large() {
    const int n = 24576;
    const std::size_t nn = static_cast<std::size_t>(n) * n;
    const std::size_t need = 5 * nn * sizeof(double) + (std::size_t{1} << 30);
    if (gpu_total_vram_bytes() < need) {
        std::printf("SKIP: device eigensolve of dimension %d (needs %.1f GB of device memory, the device has %.1f)\n",
                    n,
                    need / 1e9,
                    gpu_total_vram_bytes() / 1e9);
        return;
    }
    const std::vector<double> lam = rho_spectrum(n);
    const std::vector<double> a = rho_like(lam, 11);
    std::vector<double> w(static_cast<std::size_t>(n)), v(nn);
    CHECK(gpu_eigh(n, a.data(), w.data(), v.data()));
    gpu_eigh_release();
    const double ew = eigenvalue_error(w, lam);
    double res = 0, orth = 0, cres = 0, corth = 0;
    probe_decomposition(a, w, v, 2, &res, &orth);
    std::vector<int> cols;
    for (int j = 0; j < 8; ++j) {
        cols.push_back(j);
        cols.push_back(n / 2 + j);
        cols.push_back(n - 1 - j);
    }
    check_columns(a, w, v, cols, &cres, &corth);
    std::printf("  n %d on the device: eigenvalue error %.1e, residual %.1e, orthogonality %.1e; columns: "
                "residual %.1e, overlap defect %.1e\n",
                n,
                ew,
                res,
                orth,
                cres,
                corth);
    CHECK(ew < 1e-12);
    CHECK(res < 1e-11 && orth < 1e-11);
    CHECK(cres < 1e-11 && corth < 1e-11);
}

// The host refuses a dimension above its limit with an error that names it and the limit.
void host_refuses() {
    const int n = eigh_host_max_dim() + 1;
    const DenseMatrix A(n, n, 0.0);
    std::vector<double> w;
    DenseMatrix V;
    std::string what;
    try {
        eigh(A, w, &V);
    }
    catch (const std::runtime_error& e) {
        what = e.what();
    }
    std::printf("  host eigh at n %d: %s\n", n, what.c_str());
    CHECK(what.find(std::to_string(n)) != std::string::npos);
    CHECK(what.find(std::to_string(eigh_host_max_dim())) != std::string::npos);
}

// A sector larger than the device's memory: an error naming its dimension and the bytes it needs,
// or, from a cuSOLVER that does not take the dimension, false (the decimation then solves it on the
// host). The device eigensolver works afterwards. The input is never read, so it stays untouched.
void device_refuses() {
    const double total = static_cast<double>(gpu_total_vram_bytes());
    const int n = static_cast<int>(std::sqrt(total / (5.0 * sizeof(double))) * 1.1);
    const std::size_t nn = static_cast<std::size_t>(n) * n;
    const std::unique_ptr<double[]> a(new double[nn]), v(new double[nn]);
    std::vector<double> w(static_cast<std::size_t>(n));
    std::string what;
    bool solved = false;
    try {
        solved = gpu_eigh(n, a.get(), w.data(), v.get());
    }
    catch (const std::runtime_error& e) {
        what = e.what();
    }
    std::printf("  device eigh at n %d: %s\n", n, what.empty() ? "refused by the cuSOLVER (false)" : what.c_str());
    CHECK(!solved);
    if (!what.empty()) {
        CHECK(what.find("dimension " + std::to_string(n)) != std::string::npos);
        CHECK(what.find("bytes") != std::string::npos);
    }
    device_matches_host(200, 0, 13);
    gpu_eigh_release();
}

} // namespace

int main(int argc, char** argv) {
    const bool large = argc > 1 && std::strcmp(argv[1], "--large") == 0;
    host_limit();
    tiers();
    if (large)
        host_refuses();
    if (!gpu_available()) {
        std::printf("SKIP: the device eigensolves (no CUDA device)\n");
        return dmrg_test::summary();
    }
    if (large) {
        device_large();
        device_refuses();
    }
    else
        device_small();
    return dmrg_test::summary();
}
