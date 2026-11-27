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

// Gate: the host Davidson runs the device Davidson's algorithm. On fixed bond eigenproblems — the
// bonds 2, 4 and 6 of N2/STO-3G in U(1), with --full every bond 1..K-3 (blocks capped, both
// decompositions), and bonds of H4/STO-3G and Li CAS(5,3) in SU(2) — the Davidson over the host
// space and over the device space reach the same lowest eigenpair from the same cold start:
// eigenvalues within 1e-10 and |<ψ_host|ψ_device>| ≥ 1 − 1e-10. The host eigenvalue also matches
// the dense lowest eigenvalue of every bond small enough to assemble. Without a device only the
// dense comparison runs.
// The block solve of k = 3 and k = 10 roots at its smallest subspace (3k, so it restarts often, and a
// problem smaller than it fills it): every root's residual and the orthonormality of the roots to
// 1e-8 and 1e-10, the k lowest dense eigenvalues to 1e-10, and the device energies equal to the host
// ones to 1e-10.
//
// Usage: test_compop_davidson_spaces <n2 fcidump> <h4 fcidump> <li fcidump> [--full]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/heff/comp.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/solver/vector_space.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_run.hpp"
#include "test_util.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
} // namespace

namespace {

std::vector<int> complement(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi)
            v.push_back(o);
    return v;
}

// The Mmax states whose particle number lies closest to the block's share of the electrons.
RenormBlock cap_block(RenormBlock blk, int Mmax, double n_fill) {
    if (blk.dim() <= Mmax)
        return blk;
    std::vector<int> order(static_cast<std::size_t>(blk.dim()));
    for (int i = 0; i < blk.dim(); ++i)
        order[static_cast<std::size_t>(i)] = i;
    auto cost = [&](int i) {
        const SZ& q = blk.qn[static_cast<std::size_t>(i)];
        return std::fabs(q.n - n_fill) + 0.25 * std::abs(q.two_sz);
    };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return cost(a) < cost(b); });
    std::vector<int> keep(order.begin(), order.begin() + Mmax);
    std::sort(keep.begin(), keep.end());
    DenseMatrix C(blk.dim(), static_cast<int>(keep.size()), 0.0);
    for (int c = 0; c < static_cast<int>(keep.size()); ++c)
        C(keep[static_cast<std::size_t>(c)], c) = 1.0;
    return truncate_block(u1, blk, C);
}

struct Worst {
    double de = 0.0, overlap = 0.0, dense = 0.0;
    int problems = 0, device = 0, dense_checked = 0;
    double blk_res = 0.0, blk_orth = 0.0, blk_dense = 0.0, blk_dev = 0.0;
    int blk = 0, blk_dense_checked = 0, blk_device = 0;
};

// The k roots of a block solve: the worst residual ‖A·x_i − e_i·x_i‖ and the worst |x_iᵀx_j − δ_ij|.
void check_roots(LinearOperator& A, const std::vector<double>& X, const std::vector<double>& e, int n, Worst& w) {
    const int k = static_cast<int>(e.size());
    std::vector<double> y(static_cast<std::size_t>(n));
    for (int i = 0; i < k; ++i) {
        const double* x = X.data() + static_cast<std::size_t>(i) * n;
        A.apply_host(x, y.data());
        double r = 0.0;
        for (int q = 0; q < n; ++q) {
            const double d = y[static_cast<std::size_t>(q)] - e[static_cast<std::size_t>(i)] * x[q];
            r += d * d;
        }
        w.blk_res = std::max(w.blk_res, std::sqrt(r));
        for (int j = 0; j < k; ++j) {
            const double* xj = X.data() + static_cast<std::size_t>(j) * n;
            double d = 0.0;
            for (int q = 0; q < n; ++q)
                d += x[q] * xj[q];
            w.blk_orth = std::max(w.blk_orth, std::fabs(d - (i == j ? 1.0 : 0.0)));
        }
    }
}

// Both spaces on one packed eigenproblem (plan, diagonal), from the same cold start.
void compare(const char* name, const MatvecPlan& plan, const DotBlockVec& diag, Worst& w) {
    const int n = plan.total_psi;
    if (n <= 0)
        return;
    HostExecutor host(plan);
    const std::vector<double> pdiag = plan.psi.pack(diag);
    // the cold start of a bond solve: the lowest-diagonal state plus a small admixture
    const std::vector<double> guess(static_cast<std::size_t>(n), 0.0);
    DavidsonOptions o;
    o.max_it = 400;
    o.maxdim = 16;
    o.rtol = 1e-9;
    std::vector<double> xh = guess;
    int its = 0;
    const double eh =
        davidson(host, *make_host_space(n, test_run().dist), test_run().dist, o, pdiag.data(), xh.data(), &its);
    ++w.problems;
    std::printf("  %s: n %d · host %.12f (%d it)", name, n, eh, its);
    if (gpu_available()) {
        GpuExecutor dev(plan);
        std::vector<double> xd = guess;
        const double ed =
            davidson(dev, *make_device_space(n, test_run().dist), test_run().dist, o, pdiag.data(), xd.data(), &its);
        double ov = 0.0, nh = 0.0, nd = 0.0;
        for (int i = 0; i < n; ++i) {
            ov += xh[static_cast<std::size_t>(i)] * xd[static_cast<std::size_t>(i)];
            nh += xh[static_cast<std::size_t>(i)] * xh[static_cast<std::size_t>(i)];
            nd += xd[static_cast<std::size_t>(i)] * xd[static_cast<std::size_t>(i)];
        }
        const double gap = 1.0 - std::fabs(ov) / std::sqrt(nh * nd);
        w.de = std::max(w.de, std::fabs(eh - ed));
        w.overlap = std::max(w.overlap, gap);
        ++w.device;
        std::printf(" · device %.12f (%d it) · |ΔE| %.2e · 1 − |<h|d>| %.2e", ed, its, std::fabs(eh - ed), gap);
    }
    std::vector<std::vector<double>> blk_e; // the block solves' energies, k = 3 and 10
    for (const int k : {3, 10}) {
        DavidsonOptions ob;
        ob.max_it = 600;
        ob.maxdim = dav_min_subspace(k);
        ob.rtol = 1e-9;
        if (n <= k) { // a problem smaller than the subspace fills it: the dependent columns must drop
            blk_e.emplace_back();
            continue;
        }
        std::vector<double> X(static_cast<std::size_t>(k) * n, 0.0);
        const DavidsonRoots rh =
            davidson_block(host, *make_host_space(n, test_run().dist), test_run().dist, ob, k, pdiag.data(), X.data());
        check_roots(host, X, rh.energies, n, w);
        ++w.blk;
        std::printf("\n    k %d: host %.12f .. %.12f (%d it)",
                    k,
                    rh.energies.front(),
                    rh.energies.back(),
                    rh.iterations);
        if (gpu_available()) {
            GpuExecutor dev(plan);
            std::vector<double> Xd(static_cast<std::size_t>(k) * n, 0.0);
            const DavidsonRoots rd = davidson_block(dev,
                                                    *make_device_space(n, test_run().dist),
                                                    test_run().dist,
                                                    ob,
                                                    k,
                                                    pdiag.data(),
                                                    Xd.data());
            check_roots(host, Xd, rd.energies, n, w);
            double d = 0.0;
            for (int i = 0; i < k; ++i)
                d = std::max(
                    d,
                    std::fabs(rh.energies[static_cast<std::size_t>(i)] - rd.energies[static_cast<std::size_t>(i)]));
            w.blk_dev = std::max(w.blk_dev, d);
            ++w.blk_device;
            std::printf(" · device |ΔE| %.2e (%d it)", d, rd.iterations);
        }
        blk_e.push_back(rh.energies);
    }
    if (n <= 1200) { // the dense lowest eigenvalue
        DenseMatrix H(n, n, 0.0);
        std::vector<double> e(static_cast<std::size_t>(n), 0.0), col(static_cast<std::size_t>(n));
        for (int k = 0; k < n; ++k) {
            std::fill(e.begin(), e.end(), 0.0);
            e[static_cast<std::size_t>(k)] = 1.0;
            host.apply_host(e.data(), col.data());
            for (int r = 0; r < n; ++r)
                H(r, k) = col[static_cast<std::size_t>(r)];
        }
        std::vector<double> ev;
        eigh(H, ev, nullptr);
        std::sort(ev.begin(), ev.end());
        const double e0 = ev.front();
        w.dense = std::max(w.dense, std::fabs(eh - e0));
        ++w.dense_checked;
        for (const std::vector<double>& eb : blk_e) {
            if (eb.empty())
                continue;
            for (std::size_t i = 0; i < eb.size(); ++i)
                w.blk_dense = std::max(w.blk_dense, std::fabs(eb[i] - ev[i]));
            ++w.blk_dense_checked;
        }
        std::printf(" · dense %.12f", e0);
    }
    std::printf("\n");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: %s <n2 fcidump> <h4 fcidump> <li fcidump> [--full]\n", argv[0]);
        return 2;
    }
    const bool full = argc > 4 && std::strcmp(argv[4], "--full") == 0;
    Worst w;
    {
        const FCIDUMP fd = read_fcidump(argv[1]);
        const int K = fd.norb;
        const Integrals ints{&fd};
        const DenseMatrix none;
        const double fill = static_cast<double>(fd.nelec) / K;
        std::vector<int> bonds{2, 4, 6};
        if (full) {
            bonds.clear();
            for (int b = 1; b <= K - 3; ++b)
                bonds.push_back(b);
        }
        for (const int b : bonds) {
            RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
            for (int p = 1; p <= b - 1; ++p)
                L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), 24, fill * (p + 1));
            RenormBlock R = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
            for (int q = K - 2; q >= b + 2; --q)
                R = cap_block(grow_renorm_left(test_run(), R, q, ints, complement(K, q, K - 1), none),
                              24,
                              fill * (K - q));
            for (const bool sys_normal : {true, false}) {
                CompMatvec mv;
                mv.build(
                    test_run(),
                    build_comp(test_run(), L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, true, nullptr, false));
                const MatvecPlan plan = mv.make_host_plan();
                char name[64];
                std::snprintf(name, sizeof name, "N2 U(1) bond %d %s", b, sys_normal ? "NC" : "CN");
                compare(name, plan, mv.diagonal(), w);
            }
        }
    }
    {
        {
            const FCIDUMP fd = read_fcidump(argv[2]);
            const Integrals ints{&fd};
            const RenormBlock L = init_renorm_block(su2, 0, ints, {1, 2, 3});
            const RenormBlock R = init_renorm_block(su2, 3, ints, {0, 1, 2});
            for (const SZ target : {SZ{4, 0}, SZ{4, 2}, SZ{3, 1}}) {
                CompMatvec mv;
                mv.build(test_run(SymMode::SU2), build_comp_su2(test_run(SymMode::SU2).dist, L, 1, R, 2, ints, target));
                char name[64];
                std::snprintf(name, sizeof name, "H4 SU(2) N=%d 2S=%d", target.n, target.two_sz);
                compare(name, mv.make_host_plan(), diagonal_su2(mv.h), w);
            }
        }
        {
            const FCIDUMP fd = read_fcidump(argv[3]);
            const Integrals ints{&fd};
            const RenormBlock X0 = init_renorm_block(su2, 0, ints, {1, 2, 3, 4});
            const CoupledBasis cb0 = couple(su2, X0.secs, X0.dim(), true);
            const RenormBlock L = grow_su2(X0, 1, ints, {2, 3, 4}, blockc_identity_su2(cb0, X0.secs), true, true);
            const RenormBlock R = init_renorm_block(su2, 4, ints, {0, 1, 2, 3});
            for (const SZ target : {SZ{3, 1}, SZ{3, 3}, SZ{4, 0}}) {
                CompMatvec mv;
                mv.build(test_run(SymMode::SU2), build_comp_su2(test_run(SymMode::SU2).dist, L, 2, R, 3, ints, target));
                char name[64];
                std::snprintf(name, sizeof name, "Li SU(2) N=%d 2S=%d", target.n, target.two_sz);
                compare(name, mv.make_host_plan(), diagonal_su2(mv.h), w);
            }
        }
    }
    std::printf("%d problems, %d against the device: worst |ΔE| %.3e, worst 1 − |<h|d>| %.3e; %d dense: worst "
                "|ΔE| %.3e\n",
                w.problems,
                w.device,
                w.de,
                w.overlap,
                w.dense_checked,
                w.dense);
    std::printf("%d block solves, %d against the device: worst residual %.3e, worst |XᵀX − 1| %.3e, worst device "
                "|ΔE| %.3e; %d dense: worst |ΔE| %.3e\n",
                w.blk,
                w.blk_device,
                w.blk_res,
                w.blk_orth,
                w.blk_dev,
                w.blk_dense_checked,
                w.blk_dense);
    CHECK(w.blk >= (full ? 36 : 20));
    CHECK(w.blk_res <= 1e-8);
    CHECK(w.blk_orth <= 1e-10);
    CHECK(w.blk_dev <= 1e-10);
    CHECK(w.blk_dense_checked >= 3);
    CHECK(w.blk_dense <= 1e-10);
    CHECK(w.problems >= (full ? 20 : 12));
    CHECK(w.de <= 1e-10);
    CHECK(w.overlap <= 1e-10);
    CHECK(w.dense_checked >= 5);
    CHECK(w.dense <= 1e-10);
    if (!gpu_available())
        std::printf("  (no device: the device space not exercised)\n");
    return dmrg_test::summary();
}
