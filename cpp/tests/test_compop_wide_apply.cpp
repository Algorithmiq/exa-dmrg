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
// N2/STO-3G in U(1) (bonds 2 and K-4, and K/2 in a long case; both decompositions, one U/V chunk
// and many) and of H4 and Li in SU(2) (one chunk and many), for a = 1..10 and the column layouts of
// one rank and of two ranks (slices of n and of ⌈n/2⌉), the block apply of the HostExecutor and of
// the GpuExecutor (from host and from device columns) equals the column loop of the same
// executor's apply_host to 1e-13 relative, bit for bit at a = 1, and leaves the padding of the
// layout untouched. The U(1) bonds form their complementary operators; every case runs once with
// the forming of the environment and once with rolling forming (form_resident = 0, a window of
// 20000 doubles). The device cases skip without a device.

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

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
#include "compop/util/config.hpp"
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

constexpr int kMaxCols = 10;
constexpr double kPad = -7.25;

struct Worst {
    double rel = 0.0;
    long a1_not_bitwise = 0, pad_touched = 0;
};

// The forming of the environment's configuration, or rolling forming in a small window.
void use_forming(bool rolling) {
    Config c = Config::from_env();
    if (rolling) {
        c.form_resident = 0;
        c.form_chunk_doubles = 20000;
    }
    compop_cfg_set(c);
}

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
}

// Every block apply of the executor of the plan against its column loop: a = 1..10 columns in the
// layouts of one rank and of two, on random columns (the same for both executors).
void check_plan(const std::string& name, const MatvecPlan& plan, bool device) {
    INFO(name);
    const int n = plan.total_psi;
    REQUIRE(n > 0);
    std::mt19937 rng(static_cast<unsigned>(n));
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::unique_ptr<HostExecutor> hx;
    std::unique_ptr<GpuExecutor> gx;
    if (device)
        gx = std::make_unique<GpuExecutor>(plan, nullptr, kMaxCols);
    else
        hx = std::make_unique<HostExecutor>(plan);
    Worst w;
    for (int a = 1; a <= kMaxCols; ++a)
        for (const std::size_t slice : {static_cast<std::size_t>(n), (static_cast<std::size_t>(n) + 1) / 2}) {
            const BlockLayout l{a, slice};
            std::vector<double> X(l.span(n), 0.0);
            for (int i = 0; i < a; ++i)
                for (int j = 0; j < n; ++j)
                    X[l.pos(i, static_cast<std::size_t>(j))] = u(rng);
            std::vector<double> Y(l.span(n), kPad);
            if (!gx) {
                const std::vector<double> ref = column_loop(*hx, X, l, n);
                hx->apply_block_host(X.data(), Y.data(), l);
                compare(ref, Y, a, w);
                continue;
            }
            const std::vector<double> gref = column_loop(*gx, X, l, n);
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
        }
    CAPTURE(plan.chunks.size(), plan.form_resident);
    CHECK(w.rel <= 1e-13);
    CHECK(w.a1_not_bitwise == 0);
    CHECK(w.pad_touched == 0);
}

using PlanCheck = std::function<void(const std::string&, const MatvecPlan&)>;

std::string bond_name(const char* system, int b, bool sys_normal, bool chunked) {
    return std::string(system) + " bond " + std::to_string(b) + (sys_normal ? " NC" : " CN")
           + (chunked ? " chunked" : "");
}

std::string target_name(const char* system, const SZ& target, bool chunked) {
    return std::string(system) + " N=" + std::to_string(target.n) + " 2S=" + std::to_string(target.two_sz)
           + (chunked ? " chunked" : "");
}

// The U(1) plans of N2/STO-3G, blocks capped at 24 states: bonds 2 and K-4, or the middle bond K/2.
void n2_plans(bool middle, const PlanCheck& check) {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("n2_sto3g.fcidump"));
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    const double fill = static_cast<double>(fd.nelec) / K;
    const std::vector<int> bonds = middle ? std::vector<int>{K / 2} : std::vector<int>{2, K - 4};
    for (const int b : bonds) {
        RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b - 1; ++p)
            L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), 24, fill * (p + 1));
        RenormBlock R = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= b + 2; --q)
            R = cap_block(grow_renorm_left(test_run(), R, q, ints, complement(K, q, K - 1), none), 24, fill * (K - q));
        for (const bool sys_normal : {true, false}) {
            CompMatvec mv;
            mv.build(test_run(), build_comp(test_run(), L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, true));
            check(bond_name("N2 U(1)", b, sys_normal, false), mv.make_host_plan());
            mv.set_chunk_budget(4096);
            check(bond_name("N2 U(1)", b, sys_normal, true), mv.make_device_plan());
        }
    }
}

// The SU(2) plans of H4/STO-3G at bond 1, one chunk and many.
void h4_plans(const PlanCheck& check) {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
    const Integrals ints{&fd};
    const RenormBlock L = init_renorm_block(su2, 0, ints, {1, 2, 3});
    const RenormBlock R = init_renorm_block(su2, 3, ints, {0, 1, 2});
    for (const SZ target : {SZ{4, 0}, SZ{4, 2}}) {
        CompMatvec mv;
        mv.build(test_run(SymMode::SU2), build_comp_su2(test_run(SymMode::SU2).dist, L, 1, R, 2, ints, target));
        check(target_name("H4 SU(2)", target, false), mv.make_host_plan());
        mv.set_chunk_budget(64);
        check(target_name("H4 SU(2)", target, true), mv.make_host_plan());
    }
}

// The SU(2) plans of Li CAS(5,3) at bond 2, one chunk and many.
void li_plans(const PlanCheck& check) {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("li_def2svp_cas53.fcidump"));
    const Integrals ints{&fd};
    const RenormBlock X0 = init_renorm_block(su2, 0, ints, {1, 2, 3, 4});
    const CoupledBasis cb0 = couple(su2, X0.secs, X0.dim(), true);
    const RenormBlock L = grow_su2(X0, 1, ints, {2, 3, 4}, blockc_identity_su2(cb0, X0.secs), true, true);
    const RenormBlock R = init_renorm_block(su2, 4, ints, {0, 1, 2, 3});
    for (const SZ target : {SZ{3, 1}, SZ{4, 0}}) {
        CompMatvec mv;
        mv.build(test_run(SymMode::SU2), build_comp_su2(test_run(SymMode::SU2).dist, L, 2, R, 3, ints, target));
        check(target_name("Li SU(2)", target, false), mv.make_host_plan());
        mv.set_chunk_budget(256);
        check(target_name("Li SU(2)", target, true), mv.make_host_plan());
    }
}

// The executor of the host, or of the device.
PlanCheck executor(bool device) {
    return [device](const std::string& name, const MatvecPlan& plan) { check_plan(name, plan, device); };
}

// Resident, then rolling forming.
void each_forming() {
    const bool rolling = GENERATE(false, true);
    CAPTURE(rolling);
    use_forming(rolling);
}

void skip_without_device() {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
}

} // namespace

TEST_CASE("the host executor applies a block as its column loop on N2 U(1) bonds") {
    each_forming();
    n2_plans(false, executor(false));
}

TEST_CASE("the host executor applies a block as its column loop on the middle N2 U(1) bond", "[long]") {
    each_forming();
    n2_plans(true, executor(false));
}

TEST_CASE("the host executor applies a block as its column loop on H4 SU(2)") {
    each_forming();
    h4_plans(executor(false));
}

TEST_CASE("the host executor applies a block as its column loop on Li SU(2)") {
    each_forming();
    li_plans(executor(false));
}

TEST_CASE("the device executor applies a block as its column loop on N2 U(1) bonds", "[gpu]") {
    skip_without_device();
    each_forming();
    n2_plans(false, executor(true));
}

TEST_CASE("the device executor applies a block as its column loop on the middle N2 U(1) bond", "[gpu][long]") {
    skip_without_device();
    each_forming();
    n2_plans(true, executor(true));
}

TEST_CASE("the device executor applies a block as its column loop on H4 SU(2)", "[gpu]") {
    skip_without_device();
    each_forming();
    h4_plans(executor(true));
}

TEST_CASE("the device executor applies a block as its column loop on Li SU(2)", "[gpu]") {
    skip_without_device();
    each_forming();
    li_plans(executor(true));
}
