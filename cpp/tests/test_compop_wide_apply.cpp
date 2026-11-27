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

// Gate: the executors apply a columns in one pass as they apply one at a time. On bond plans of
// N2/STO-3G in U(1) (bonds 2 and K-4, with --full also K/2; both decompositions, one U/V chunk and
// many) and of H4 and Li in SU(2) (one chunk and many), for a = 1..10 and the column layouts of one
// rank and of two ranks (slices of n and of ⌈n/2⌉), the block apply of the HostExecutor and of the
// GpuExecutor (from host and from device columns) equals the column loop of the same executor's
// apply_host to 1e-13 relative, bit for bit at a = 1, and leaves the padding of the layout
// untouched. The U(1) bonds form their complementary operators; the test runs once with resident
// and once with rolling forming (COMPOP_FORM_RESIDENT=0). Without a device only the host executor
// runs.
//
// Usage: test_compop_wide_apply <n2 fcidump> <h4 fcidump> <li fcidump> [--full]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/heff/comp.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/solver/linear_operator.hpp"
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

constexpr int kMaxCols = 10;
constexpr double kPad = -7.25;

struct Worst {
    double rel = 0.0;
    long cases = 0, device_cases = 0, a1_not_bitwise = 0, pad_touched = 0;
};

// The column loop of op.apply_host in layout l: Y's entries of the n of each column.
std::vector<double> column_loop(LinearOperator& op, const std::vector<double>& X, const BlockLayout& l, int n) {
    std::vector<double> Y(l.span(n), kPad), x(static_cast<std::size_t>(n)), y(static_cast<std::size_t>(n));
    for (int i = 0; i < l.a; ++i) {
        for (int j = 0; j < n; ++j)
            x[static_cast<std::size_t>(j)] = X[l.pos(i, static_cast<std::size_t>(j))];
        op.apply_host(x.data(), y.data());
        for (int j = 0; j < n; ++j)
            Y[l.pos(i, static_cast<std::size_t>(j))] = y[static_cast<std::size_t>(j)];
    }
    return Y;
}

void compare(const std::vector<double>& ref, const std::vector<double>& got, int a, Worst& w) {
    double d = 0.0, m = 0.0;
    long pad = 0;
    for (std::size_t q = 0; q < ref.size(); ++q) {
        if (ref[q] == kPad) {
            pad += got[q] != kPad ? 1 : 0;
            continue;
        }
        d = std::max(d, std::fabs(ref[q] - got[q]));
        m = std::max(m, std::fabs(ref[q]));
    }
    const double rel = m > 0.0 ? d / m : d;
    w.rel = std::max(w.rel, rel);
    w.pad_touched += pad;
    if (a == 1 && d != 0.0)
        ++w.a1_not_bitwise;
    ++w.cases;
}

void check_plan(const char* name, const MatvecPlan& plan, Worst& w) {
    const int n = plan.total_psi;
    if (n <= 0)
        return;
    std::mt19937 rng(static_cast<unsigned>(n));
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    HostExecutor hx(plan);
    std::unique_ptr<GpuExecutor> gx;
    if (gpu_available())
        gx = std::make_unique<GpuExecutor>(plan, nullptr, kMaxCols);
    const double before = w.rel;
    for (int a = 1; a <= kMaxCols; ++a)
        for (const std::size_t slice : {static_cast<std::size_t>(n), (static_cast<std::size_t>(n) + 1) / 2}) {
            const BlockLayout l{a, slice};
            std::vector<double> X(l.span(n), 0.0);
            for (int i = 0; i < a; ++i)
                for (int j = 0; j < n; ++j)
                    X[l.pos(i, static_cast<std::size_t>(j))] = u(rng);
            const std::vector<double> ref = column_loop(hx, X, l, n);
            std::vector<double> Y(l.span(n), kPad);
            hx.apply_block_host(X.data(), Y.data(), l);
            compare(ref, Y, a, w);
            if (!gx)
                continue;
            const std::vector<double> gref = column_loop(*gx, X, l, n);
            std::fill(Y.begin(), Y.end(), kPad);
            gx->apply_block_host(X.data(), Y.data(), l);
            compare(gref, Y, a, w);
            double* dX = gpu_region_scratch_slot(X.size(), 0);
            double* dY = gpu_region_scratch_slot(Y.size(), 1);
            gpu_region_upload(dX, X.data(), X.size());
            std::fill(Y.begin(), Y.end(), kPad);
            gpu_region_upload(dY, Y.data(), Y.size());
            gx->apply_block_device(dX, dY, l);
            gpu_region_download(Y.data(), dY, Y.size());
            compare(gref, Y, a, w);
            w.device_cases += 2;
        }
    std::printf("  %s: n %d · %zu chunks · %zu formed blocks %s · worst relative deviation %.2e\n",
                name,
                n,
                plan.chunks.size(),
                static_cast<std::size_t>(
                    std::count_if(plan.op_formed.begin(), plan.op_formed.end(), [](char f) { return f != 0; })),
                plan.form_resident ? "resident" : "rolling",
                std::max(w.rel, before));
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
        const std::vector<int> bonds = full ? std::vector<int>{2, K / 2, K - 4} : std::vector<int>{2, K - 4};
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
                mv.build(test_run(), build_comp(test_run(), L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, true));
                char name[64];
                std::snprintf(name, sizeof name, "N2 U(1) bond %d %s", b, sys_normal ? "NC" : "CN");
                check_plan(name, mv.make_host_plan(), w);
                mv.set_chunk_budget(4096);
                std::snprintf(name, sizeof name, "N2 U(1) bond %d %s chunked", b, sys_normal ? "NC" : "CN");
                check_plan(name, mv.make_device_plan(), w);
            }
        }
    }
    {
        {
            const FCIDUMP fd = read_fcidump(argv[2]);
            const Integrals ints{&fd};
            const RenormBlock L = init_renorm_block(su2, 0, ints, {1, 2, 3});
            const RenormBlock R = init_renorm_block(su2, 3, ints, {0, 1, 2});
            for (const SZ target : {SZ{4, 0}, SZ{4, 2}}) {
                CompMatvec mv;
                mv.build(test_run(SymMode::SU2), build_comp_su2(test_run(SymMode::SU2).dist, L, 1, R, 2, ints, target));
                char name[64];
                std::snprintf(name, sizeof name, "H4 SU(2) N=%d 2S=%d", target.n, target.two_sz);
                check_plan(name, mv.make_host_plan(), w);
                mv.set_chunk_budget(64);
                std::snprintf(name, sizeof name, "H4 SU(2) N=%d 2S=%d chunked", target.n, target.two_sz);
                check_plan(name, mv.make_host_plan(), w);
            }
        }
        {
            const FCIDUMP fd = read_fcidump(argv[3]);
            const Integrals ints{&fd};
            const RenormBlock X0 = init_renorm_block(su2, 0, ints, {1, 2, 3, 4});
            const CoupledBasis cb0 = couple(su2, X0.secs, X0.dim(), true);
            const RenormBlock L = grow_su2(X0, 1, ints, {2, 3, 4}, blockc_identity_su2(cb0, X0.secs), true, true);
            const RenormBlock R = init_renorm_block(su2, 4, ints, {0, 1, 2, 3});
            for (const SZ target : {SZ{3, 1}, SZ{4, 0}}) {
                CompMatvec mv;
                mv.build(test_run(SymMode::SU2), build_comp_su2(test_run(SymMode::SU2).dist, L, 2, R, 3, ints, target));
                char name[64];
                std::snprintf(name, sizeof name, "Li SU(2) N=%d 2S=%d", target.n, target.two_sz);
                check_plan(name, mv.make_host_plan(), w);
                mv.set_chunk_budget(256);
                std::snprintf(name, sizeof name, "Li SU(2) N=%d 2S=%d chunked", target.n, target.two_sz);
                check_plan(name, mv.make_host_plan(), w);
            }
        }
    }
    std::printf("%ld block applies (%ld on the device): worst relative deviation from the column loop %.3e, "
                "%ld one-column applies not bit-identical, %ld padding entries written\n",
                w.cases,
                w.device_cases,
                w.rel,
                w.a1_not_bitwise,
                w.pad_touched);
    CHECK(w.cases >= (full ? 400 : 320));
    CHECK(w.rel <= 1e-13);
    CHECK(w.a1_not_bitwise == 0);
    CHECK(w.pad_touched == 0);
    if (!gpu_available())
        std::printf("  (no device: the device executor not exercised)\n");
    return dmrg_test::summary();
}
