// Gate: the host Davidson runs the device Davidson's algorithm. On fixed bond eigenproblems — the
// bonds of N2/STO-3G in U(1) (blocks capped, both decompositions) and bonds of H4/STO-3G and Li
// CAS(5,3) in SU(2) — the Davidson over the host space and over the device space reach the same
// lowest eigenpair from the same cold start: eigenvalues within 1e-10 and |<ψ_host|ψ_device>| ≥
// 1 − 1e-10. The host eigenvalue also matches the dense lowest eigenvalue of every bond small
// enough to assemble. Without a device only the dense comparison runs.
//
// Usage: test_compop_davidson_spaces <n2 fcidump> <h4 fcidump> <li fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/heff/comp.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/matvec/plan_su2.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/solver/vector_space.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_util.hpp"

using namespace compop;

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
    return truncate_block(blk, C);
}

struct Worst {
    double de = 0.0, overlap = 0.0, dense = 0.0;
    int problems = 0, device = 0, dense_checked = 0;
};

// Both spaces on one packed eigenproblem (plan, diagonal), from the same cold start.
void compare(const char* name, const GpuCompBsPlan& plan, const DotBlockVec& diag, Worst& w) {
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
    const double eh = davidson(host, *make_host_space(n, dist_1d()), dist_1d(), o, pdiag.data(), xh.data());
    ++w.problems;
    std::printf("  %s: n %d · host %.12f (%d it)", name, n, eh, davidson_last_iters());
    if (gpu_available()) {
        GpuCompBs dev(plan);
        std::vector<double> xd = guess;
        const double ed = davidson(dev, *make_device_space(n, dist_1d()), dist_1d(), o, pdiag.data(), xd.data());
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
        std::printf(" · device %.12f (%d it) · |ΔE| %.2e · 1 − |<h|d>| %.2e",
                    ed,
                    davidson_last_iters(),
                    std::fabs(eh - ed),
                    gap);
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
        const double e0 = *std::min_element(ev.begin(), ev.end());
        w.dense = std::max(w.dense, std::fabs(eh - e0));
        ++w.dense_checked;
        std::printf(" · dense %.12f", e0);
    }
    std::printf("\n");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: %s <n2 fcidump> <h4 fcidump> <li fcidump>\n", argv[0]);
        return 2;
    }
    Worst w;
    {
        const FCIDUMP fd = read_fcidump(argv[1]);
        const int K = fd.norb;
        const Integrals ints{&fd};
        const DenseMatrix none;
        const double fill = static_cast<double>(fd.nelec) / K;
        for (int b = 1; b <= K - 3; ++b) {
            RenormBlock L = init_renorm_block(0, ints, complement(K, 0, 0));
            for (int p = 1; p <= b - 1; ++p)
                L = cap_block(grow_renorm(L, p, ints, complement(K, 0, p), none), 24, fill * (p + 1));
            RenormBlock R = init_renorm_block(K - 1, ints, complement(K, K - 1, K - 1));
            for (int q = K - 2; q >= b + 2; --q)
                R = cap_block(grow_renorm_left(R, q, ints, complement(K, q, K - 1), none), 24, fill * (K - q));
            for (const bool sys_normal : {true, false}) {
                U1Matvec mv;
                mv.build(
                    build_comp(L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, true, nullptr, dist_1d(), false));
                const GpuCompBsPlan plan = mv.make_host_plan();
                char name[64];
                std::snprintf(name, sizeof name, "N2 U(1) bond %d %s", b, sys_normal ? "NC" : "CN");
                compare(name, plan, mv.diagonal(), w);
            }
        }
    }
    {
        const SymModeScope scope(SymMode::SU2);
        {
            const FCIDUMP fd = read_fcidump(argv[2]);
            const Integrals ints{&fd};
            const RenormBlock L = init_renorm_block(0, ints, {1, 2, 3});
            const RenormBlock R = init_renorm_block(3, ints, {0, 1, 2});
            for (const SZ target : {SZ{4, 0}, SZ{4, 2}, SZ{3, 1}}) {
                const SU2Heff h = build_heff_su2(L, 1, R, 2, ints, target);
                const SU2DevicePlan d = make_plan_su2(h);
                char name[64];
                std::snprintf(name, sizeof name, "H4 SU(2) N=%d 2S=%d", target.n, target.two_sz);
                compare(name, d.plan, diagonal_su2(h), w);
            }
        }
        {
            const FCIDUMP fd = read_fcidump(argv[3]);
            const Integrals ints{&fd};
            const RenormBlock X0 = init_renorm_block(0, ints, {1, 2, 3, 4});
            const CoupledBasis cb0 = couple(X0.secs, X0.dim(), true);
            const RenormBlock L = grow_su2(X0, 1, ints, {2, 3, 4}, blockc_identity_su2(cb0, X0.secs), true, true);
            const RenormBlock R = init_renorm_block(4, ints, {0, 1, 2, 3});
            for (const SZ target : {SZ{3, 1}, SZ{3, 3}, SZ{4, 0}}) {
                const SU2Heff h = build_heff_su2(L, 2, R, 3, ints, target);
                const SU2DevicePlan d = make_plan_su2(h);
                char name[64];
                std::snprintf(name, sizeof name, "Li SU(2) N=%d 2S=%d", target.n, target.two_sz);
                compare(name, d.plan, diagonal_su2(h), w);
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
    CHECK(w.problems >= 20);
    CHECK(w.de <= 1e-10);
    CHECK(w.overlap <= 1e-10);
    CHECK(w.dense_checked >= 5);
    CHECK(w.dense <= 1e-10);
    if (!gpu_available())
        std::printf("  (no device: the device space not exercised)\n");
    return dmrg_test::summary();
}
