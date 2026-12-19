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

// Gate: the host matvec runs the compiled plan. At every bond of a chain (the vacuum block at the
// two edges) and for both 2-index decompositions, σ = Hψ of the production host path — the
// complementary factors as shells, the plan compiled under the host budget and run by the
// HostExecutor, which forms the shells on the host — matches the map-based apply_bs over the
// materialized factors on a fixed random ψ to 1e-12 relative to max|σ|. The same holds for the
// host plan over the materialized factors and for the plan replay, and the preconditioner
// diagonal of the shells matches the materialized one. The same over the integrals as a degenerate
// UHF problem (alpha = beta = the restricted block), whose operators are separate objects per spin.
// Host only, one rank.
//
// Usage: test_compop_host_plan <fcidump> <max block dim, 0: no cap>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/heff/comp.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_run.hpp"
#include "test_util.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
} // namespace

namespace {

std::vector<int> complement(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi)
            v.push_back(o);
    return v;
}

// The Mmax states whose particle number lies closest to the block's share of the electrons (n_fill),
// the smaller |2Sz| first, so the target sector stays reachable.
RenormBlock cap_block(const SymmetryRules& rules, RenormBlock blk, int Mmax, double n_fill) {
    if (Mmax <= 0 || blk.dim() <= Mmax)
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
        C(keep[c], c) = 1.0;
    return truncate_block(rules, blk, C);
}

double max_abs(const DotBlockVec& v) {
    double m = 0.0;
    for (const BlockVec& bv : v.blk)
        for (const BlockVec::Blk& b : bv.blocks)
            for (double x : b.m.data())
                m = std::max(m, std::fabs(x));
    return m;
}

// max |a − b| over the blocks of a (same canonical structure)
double max_diff(const DotBlockVec& a, const DotBlockVec& b) {
    double d = 0.0;
    for (std::size_t cc = 0; cc < a.blk.size(); ++cc) {
        if (a.blk[cc].blocks.size() != b.blk[cc].blocks.size())
            return INFINITY;
        for (std::size_t k = 0; k < a.blk[cc].blocks.size(); ++k) {
            const std::vector<double>& x = a.blk[cc].blocks[k].m.data();
            const std::vector<double>& y = b.blk[cc].blocks[k].m.data();
            if (x.size() != y.size())
                return INFINITY;
            for (std::size_t e = 0; e < x.size(); ++e)
                d = std::max(d, std::fabs(x[e] - y[e]));
        }
    }
    return d;
}

// Every bond of the chain of fd under the symmetry mode: the worst relative deviation, the doubles
// formed on the host, the bonds without a target-sector wavefunction and the plans' family segments.
void check_chain(const FCIDUMP& fd, SymMode mode, int cap, double& worst, long& formed, int& empty, long& fams) {
    const SymmetryRules& rules = symmetry_rules(mode);
    const RunContext& run = test_run(mode);
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    const RenormBlock vac = init_vacuum_block(rules, complement(K, -1, -1));
    const double fill = static_cast<double>(fd.nelec) / K; // electrons per orbital
    for (int b = 0; b <= K - 2; ++b) {
        RenormBlock L = vac;
        if (b > 0) {
            L = init_renorm_block(rules, 0, ints, complement(K, 0, 0));
            for (int p = 1; p <= b - 1; ++p)
                L = cap_block(rules, grow_renorm(run, L, p, ints, complement(K, 0, p), none), cap, fill * (p + 1));
        }
        RenormBlock R = vac;
        if (b < K - 2) {
            R = init_renorm_block(rules, K - 1, ints, complement(K, K - 1, K - 1));
            for (int q = K - 2; q >= b + 2; --q)
                R = cap_block(rules,
                              grow_renorm_left(run, R, q, ints, complement(K, q, K - 1), none),
                              cap,
                              fill * (K - q));
        }
        for (const bool sys_normal : {true, false}) {
            CompMatvec oracle; // materialized factors, the pair coupling per pair
            oracle.build(run,
                         build_comp(run, L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, false, nullptr, false, 0));
            CompMatvec shells; // the production host build
            shells.build(run,
                         build_comp(run, L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, true, nullptr, false));
            CompMatvec leg; // the one-leg regroup of the pair coupling wherever it applies
            leg.build(run,
                      build_comp(run, L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, true, nullptr, false, 1));
            DotBlockVec psi = oracle.diagonal(); // the canonical structure, filled below
            unsigned long s = 0x9e3779b97f4a7c15UL + static_cast<unsigned long>(b) * 977 + (sys_normal ? 1 : 0);
            for (BlockVec& bv : psi.blk)
                for (BlockVec::Blk& blk : bv.blocks)
                    for (double& x : blk.m.data()) {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        x = static_cast<double>(s % 20001) / 10000.0 - 1.0;
                    }
            const DotBlockVec ref = oracle.apply_bs(psi);
            if (max_abs(ref) == 0.0)
                ++empty;
            const double scale = std::max(max_abs(ref), 1e-300);
            const DotBlockVec got = shells.apply(psi);
            const MatvecPlan plan = shells.make_host_plan();
            formed += static_cast<long>(HostOperands(plan).formed_doubles());
            fams += static_cast<long>(plan.fams.size());
            const double d_shell = max_diff(got, ref) / scale;
            const double d_mat = max_diff(oracle.apply(psi), ref) / scale;
            const double d_replay = max_diff(shells.apply_bs_via_plan(plan, psi), ref) / scale;
            const double d_diag =
                max_diff(shells.diagonal(), oracle.diagonal()) / std::max(max_abs(oracle.diagonal()), 1e-300);
            const double d_leg =
                std::max(max_diff(leg.apply(psi), ref) / scale,
                         max_diff(leg.diagonal(), oracle.diagonal()) / std::max(max_abs(oracle.diagonal()), 1e-300));
            const double d = std::max({d_shell, d_mat, d_replay, d_diag, d_leg});
            worst = std::max(worst, d);
            std::printf("%s bond %d %s ML %d MR %d: max|σ| %.3e, %zu forming entries · rel |σ_shell − σ_ref| %.3e · "
                        "materialized %.3e · replay %.3e · diag %.3e · one-leg %.3e\n",
                        fd.uhf ? "uhf" : "u1",
                        b,
                        sys_normal ? "NC" : "CN",
                        oracle.ML,
                        oracle.MR,
                        scale,
                        plan.form.size(),
                        d_shell,
                        d_mat,
                        d_replay,
                        d_diag,
                        d_leg);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <fcidump> <max block dim, 0: no cap>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const int cap = std::atoi(argv[2]);
    double worst = 0.0;
    long formed = 0;
    int empty = 0; // bonds without a target-sector wavefunction
    long fams = 0; // family segments: the groups that differ only in operators and weights run one template
    check_chain(fd, SymMode::U1, cap, worst, formed, empty, fams);
    // degenerate UHF: alpha = beta = the restricted block, the alpha-beta block the same block
    FCIDUMP fu = fd;
    fu.uhf = true;
    fu.h1b = fd.h1e;
    fu.h2bb = fd.h2e;
    fu.h2ab = fd.h2e;
    check_chain(fu, SymMode::UHF_U1, cap, worst, formed, empty, fams);
    std::printf("worst relative deviation %.3e, %ld doubles formed on the host, %d empty bonds, %ld family segments\n",
                worst,
                formed,
                empty,
                fams);
    CHECK(worst <= 1e-12);
    CHECK(formed > 0);
    CHECK(empty == 0);
    CHECK(fams > 0);
    return dmrg_test::summary();
}
