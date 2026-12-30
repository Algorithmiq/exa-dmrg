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
// bonds 2, 4 and 6 of N2/STO-3G in U(1), in the long cases every bond 1..K-3 (blocks capped, both
// decompositions), and bonds of H4/STO-3G and Li CAS(5,3) in SU(2) — the Davidson over the host
// space and over the device space reach the same lowest eigenpair from the same cold start:
// eigenvalues within 1e-10 and |<ψ_host|ψ_device>| ≥ 1 − 1e-10. The host eigenvalue also matches
// the dense lowest eigenvalue of every bond small enough to assemble.
// The block solve of k = 3 and k = 10 roots at its smallest subspace (3k, so it restarts often, and a
// problem smaller than it fills it): every root's residual and the orthonormality of the roots to
// 1e-8 and 1e-10, the k lowest dense eigenvalues to 1e-10, and the device energies equal to the host
// ones to 1e-10. The device cases skip without a device.

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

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
#include "test_support.hpp"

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

// The problems solved, and the block solves (k = 3 and 10) among them.
struct Counts {
    int problems = 0, dense_checked = 0;
    int blk = 0, blk_dense_checked = 0;
};

// The k roots of a block solve: every residual ‖A·x_i − e_i·x_i‖ within 1e-8 and every
// |x_iᵀx_j − δ_ij| within 1e-10.
void check_roots(LinearOperator& A, const std::vector<double>& X, const std::vector<double>& e, int n) {
    const int k = static_cast<int>(e.size());
    double res = 0.0, orth = 0.0;
    std::vector<double> y(static_cast<std::size_t>(n));
    for (int i = 0; i < k; ++i) {
        const double* x = X.data() + static_cast<std::size_t>(i) * n;
        A.apply_host(x, y.data());
        double r = 0.0;
        for (int q = 0; q < n; ++q) {
            const double d = y[static_cast<std::size_t>(q)] - e[static_cast<std::size_t>(i)] * x[q];
            r += d * d;
        }
        res = std::max(res, std::sqrt(r));
        for (int j = 0; j < k; ++j) {
            const double* xj = X.data() + static_cast<std::size_t>(j) * n;
            double d = 0.0;
            for (int q = 0; q < n; ++q)
                d += x[q] * xj[q];
            orth = std::max(orth, std::fabs(d - (i == j ? 1.0 : 0.0)));
        }
    }
    CHECK(res <= 1e-8);
    CHECK(orth <= 1e-10);
}

// The options of a bond solve.
DavidsonOptions bond_options() {
    DavidsonOptions o;
    o.max_it = 400;
    o.maxdim = 16;
    o.rtol = 1e-9;
    return o;
}

// The options of a block solve of k roots, at its smallest subspace.
DavidsonOptions block_options(int k) {
    DavidsonOptions ob;
    ob.max_it = 600;
    ob.maxdim = dav_min_subspace(k);
    ob.rtol = 1e-9;
    return ob;
}

// The host space on one packed eigenproblem (plan, diagonal) from the cold start: the lowest
// eigenvalue and the k = 3 and 10 lowest against the dense ones when the problem is small enough
// to assemble, and the roots of the block solves.
void check_host(const MatvecPlan& plan, const DotBlockVec& diag, Counts& c) {
    const int n = plan.total_psi;
    if (n <= 0)
        return;
    HostExecutor host(plan);
    const std::vector<double> pdiag = plan.psi.pack(diag);
    // the cold start of a bond solve: the lowest-diagonal state plus a small admixture
    std::vector<double> xh(static_cast<std::size_t>(n), 0.0);
    const double eh =
        davidson(host, *make_host_space(n, test_run().dist), test_run().dist, bond_options(), pdiag.data(), xh.data());
    ++c.problems;
    std::vector<std::vector<double>> blk_e; // the block solves' energies, k = 3 and 10
    for (const int k : {3, 10}) {
        if (n <= k) { // a problem smaller than the subspace fills it: the dependent columns must drop
            blk_e.emplace_back();
            continue;
        }
        CAPTURE(k);
        std::vector<double> X(static_cast<std::size_t>(k) * n, 0.0);
        const DavidsonRoots rh = davidson_block(host,
                                                *make_host_space(n, test_run().dist),
                                                test_run().dist,
                                                block_options(k),
                                                k,
                                                pdiag.data(),
                                                X.data());
        check_roots(host, X, rh.energies, n);
        ++c.blk;
        blk_e.push_back(rh.energies);
    }
    if (n <= 1200) { // the dense eigenvalues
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
        CAPTURE(eh, ev.front());
        CHECK(std::fabs(eh - ev.front()) <= 1e-10);
        ++c.dense_checked;
        for (const std::vector<double>& eb : blk_e) {
            if (eb.empty())
                continue;
            CAPTURE(eb.size());
            double d = 0.0;
            for (std::size_t i = 0; i < eb.size(); ++i)
                d = std::max(d, std::fabs(eb[i] - ev[i]));
            CHECK(d <= 1e-10);
            ++c.blk_dense_checked;
        }
    }
}

// The device space against the host space on the same problem from the same cold start: the lowest
// eigenpair, and the roots and energies of the block solves.
void check_device(const MatvecPlan& plan, const DotBlockVec& diag, Counts& c) {
    const int n = plan.total_psi;
    if (n <= 0)
        return;
    HostExecutor host(plan);
    GpuExecutor dev(plan);
    const std::vector<double> pdiag = plan.psi.pack(diag);
    const std::vector<double> guess(static_cast<std::size_t>(n), 0.0);
    std::vector<double> xh = guess, xd = guess;
    const double eh =
        davidson(host, *make_host_space(n, test_run().dist), test_run().dist, bond_options(), pdiag.data(), xh.data());
    const double ed =
        davidson(dev, *make_device_space(n, test_run().dist), test_run().dist, bond_options(), pdiag.data(), xd.data());
    double ov = 0.0, nh = 0.0, nd = 0.0;
    for (int i = 0; i < n; ++i) {
        ov += xh[static_cast<std::size_t>(i)] * xd[static_cast<std::size_t>(i)];
        nh += xh[static_cast<std::size_t>(i)] * xh[static_cast<std::size_t>(i)];
        nd += xd[static_cast<std::size_t>(i)] * xd[static_cast<std::size_t>(i)];
    }
    CAPTURE(eh, ed);
    CHECK(std::fabs(eh - ed) <= 1e-10);
    CHECK(1.0 - std::fabs(ov) / std::sqrt(nh * nd) <= 1e-10);
    ++c.problems;
    for (const int k : {3, 10}) {
        if (n <= k)
            continue;
        CAPTURE(k);
        std::vector<double> X(static_cast<std::size_t>(k) * n, 0.0), Xd(static_cast<std::size_t>(k) * n, 0.0);
        const DavidsonRoots rh = davidson_block(host,
                                                *make_host_space(n, test_run().dist),
                                                test_run().dist,
                                                block_options(k),
                                                k,
                                                pdiag.data(),
                                                X.data());
        const DavidsonRoots rd = davidson_block(dev,
                                                *make_device_space(n, test_run().dist),
                                                test_run().dist,
                                                block_options(k),
                                                k,
                                                pdiag.data(),
                                                Xd.data());
        check_roots(host, Xd, rd.energies, n);
        double d = 0.0;
        for (int i = 0; i < k; ++i)
            d = std::max(
                d,
                std::fabs(rh.energies[static_cast<std::size_t>(i)] - rd.energies[static_cast<std::size_t>(i)]));
        CHECK(d <= 1e-10);
        ++c.blk;
    }
}

using Check = void (*)(const MatvecPlan&, const DotBlockVec&, Counts&);

// Every problem: the N2 U(1) bonds 2, 4 and 6 (all bonds 1..K-3 when `every_bond`) with the blocks
// capped at 24 states in both decompositions, three targets of an H4 SU(2) bond and three of a Li
// SU(2) bond.
Counts each_problem(bool every_bond, Check check) {
    Counts c;
    {
        const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("n2_sto3g.fcidump"));
        const int K = fd.norb;
        const Integrals ints{&fd};
        const DenseMatrix none;
        const double fill = static_cast<double>(fd.nelec) / K;
        std::vector<int> bonds{2, 4, 6};
        if (every_bond) {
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
                INFO("N2 U(1) bond " << b << (sys_normal ? " NC" : " CN"));
                CompMatvec mv;
                mv.build(
                    test_run(),
                    build_comp(test_run(), L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, true, nullptr, false));
                check(mv.make_host_plan(), mv.diagonal(), c);
            }
        }
    }
    {
        const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
        const Integrals ints{&fd};
        const RenormBlock L = init_renorm_block(su2, 0, ints, {1, 2, 3});
        const RenormBlock R = init_renorm_block(su2, 3, ints, {0, 1, 2});
        for (const SZ target : {SZ{4, 0}, SZ{4, 2}, SZ{3, 1}}) {
            INFO("H4 SU(2) N=" << target.n << " 2S=" << target.two_sz);
            CompMatvec mv;
            mv.build(test_run(SymMode::SU2), build_comp_su2(test_run(SymMode::SU2).dist, L, 1, R, 2, ints, target));
            check(mv.make_host_plan(), diagonal_su2(mv.h), c);
        }
    }
    {
        const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("li_def2svp_cas53.fcidump"));
        const Integrals ints{&fd};
        const RenormBlock X0 = init_renorm_block(su2, 0, ints, {1, 2, 3, 4});
        const CoupledBasis cb0 = couple(su2, X0.secs, X0.dim(), true);
        const RenormBlock L = grow_su2(X0, 1, ints, {2, 3, 4}, blockc_identity_su2(cb0, X0.secs), true, true);
        const RenormBlock R = init_renorm_block(su2, 4, ints, {0, 1, 2, 3});
        for (const SZ target : {SZ{3, 1}, SZ{3, 3}, SZ{4, 0}}) {
            INFO("Li SU(2) N=" << target.n << " 2S=" << target.two_sz);
            CompMatvec mv;
            mv.build(test_run(SymMode::SU2), build_comp_su2(test_run(SymMode::SU2).dist, L, 2, R, 3, ints, target));
            check(mv.make_host_plan(), diagonal_su2(mv.h), c);
        }
    }
    return c;
}

// The checks of the host space and how many of them ran (12 problems and 20 block solves, or 20 and
// 36 over every bond).
void check_host_space(bool every_bond) {
    const Counts c = each_problem(every_bond, check_host);
    CHECK(c.problems >= (every_bond ? 20 : 12));
    CHECK(c.blk >= (every_bond ? 36 : 20));
    CHECK(c.dense_checked >= 5);
    CHECK(c.blk_dense_checked >= 3);
}

void check_device_space(bool every_bond) {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    const Counts c = each_problem(every_bond, check_device);
    CHECK(c.problems >= (every_bond ? 20 : 12));
    CHECK(c.blk >= (every_bond ? 36 : 20));
}

} // namespace

TEST_CASE("the host Davidson reaches the dense eigenpairs of fixed bond problems") {
    check_host_space(false);
}

TEST_CASE("the host Davidson reaches the dense eigenpairs at every N2 bond", "[long]") {
    check_host_space(true);
}

TEST_CASE("the device Davidson reaches the host eigenpairs of fixed bond problems", "[gpu]") {
    check_device_space(false);
}

TEST_CASE("the device Davidson reaches the host eigenpairs at every N2 bond", "[gpu][long]") {
    check_device_space(true);
}
