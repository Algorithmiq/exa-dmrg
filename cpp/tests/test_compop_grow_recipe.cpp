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

// Gate: the host grow from the forming recipes (grow_renorm_bs / grow_renorm_left_bs) equals the
// dense grow (grow_renorm / grow_renorm_left with the same truncation as a dense C: the dot-transfer
// blocks of build_sys/env_dotblocks and of the complementary factor lists, P/Q by their recursion,
// projected by dense GEMMs) operator for operator, cre/des, A, B, S and H, on both sides: once per
// bond from a common block, and along a whole chain that each grow builds from its own blocks. P/Q
// formed from the grown A/B are compared with the recursion's P/Q of the dense grow. With a device
// the GPU grow is compared with the recipe grow as well. With H summed before projecting (h_sum) the
// host grow, and with a device the GPU grow, equal the recipe grow too. Deviation: max |Δ| / max(1, max |ref|) per
// operator, the worst per family is printed and gated at 1e-12. The dense grow itself is gated
// against the explicit operators in test_compop_dotblocks.
//
// Usage: test_compop_grow_recipe <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "compop/backend/gpu_runtime.hpp" // gpu_available
#include "compop/core/coupled.hpp"        // couple / coupled_labels — the dot-extended basis
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/util/config.hpp"
#include "test_run.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
} // namespace

namespace {
constexpr double kTol = 1e-12;

std::vector<int> complement(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi)
            v.push_back(o);
    return v;
}
RenormBlock cap_block(RenormBlock blk, int Mmax) {
    if (blk.dim() <= Mmax)
        return blk;
    const int stride = (blk.dim() + Mmax - 1) / Mmax;
    std::vector<int> keep;
    for (int i = 0; i < blk.dim(); i += stride)
        keep.push_back(i);
    DenseMatrix C(blk.dim(), static_cast<int>(keep.size()), 0.0);
    for (int c = 0; c < static_cast<int>(keep.size()); ++c)
        C(keep[c], c) = 1.0;
    return truncate_block(u1, blk, C);
}
// Sector-pure truncation C over the dot-extended basis `qn` (as in test_compop_grow_bs): up to
// `capPerSec` random columns per QN sector, emitted sector by sector.
DenseMatrix sector_pure_C(const std::vector<SZ>& qn, int capPerSec, unsigned long& seed) {
    auto rnd = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return static_cast<double>(seed % 20001) / 10000.0 - 1.0;
    };
    const int n = static_cast<int>(qn.size());
    std::vector<SZ> distinct;
    for (const SZ& q : qn)
        if (std::find(distinct.begin(), distinct.end(), q) == distinct.end())
            distinct.push_back(q);
    std::vector<int> colSec;
    for (int s = 0; s < static_cast<int>(distinct.size()); ++s) {
        int rows = 0;
        for (const SZ& q : qn)
            if (q == distinct[s])
                ++rows;
        for (int c = 0; c < std::min(capPerSec, rows); ++c)
            colSec.push_back(s);
    }
    DenseMatrix C(n, static_cast<int>(colSec.size()), 0.0);
    for (int m = 0; m < static_cast<int>(colSec.size()); ++m)
        for (int r = 0; r < n; ++r)
            if (qn[r] == distinct[colSec[m]])
                C(r, m) = rnd();
    return C;
}
// max |a - b| / max(1, max |b|); a shape mismatch counts as a failure.
double reldiff(const DenseMatrix& a, const DenseMatrix& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols())
        return 1e9;
    double d = 0.0, r = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n) {
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
        r = std::max(r, std::fabs(b.data()[n]));
    }
    return d / std::max(1.0, r);
}

// Worst deviation per family over every comparison of the run.
struct Worst {
    std::map<std::string, double> fam;
    void put(const std::string& f, double d) {
        double& w = fam[f];
        w = std::max(w, d);
    }
};

template <class Store>
void cmp_store(const std::string& f, const Store& a, const Store& b, Worst& w) {
    if (a.m.size() != b.m.size()) {
        w.put(f, 1e9);
        return;
    }
    for (const auto& kv : b.m) {
        if (!a.m.count(kv.first)) {
            w.put(f, 1e9);
            return;
        }
        w.put(f, reldiff(a.at(kv.first), b.at(kv.first)));
    }
}
// Compare the grown block `a` against the reference `b`: cre/des, A, B, S, H, and P/Q when asked.
void cmp_block(const RenormBlock& a, const RenormBlock& b, bool pq, Worst& w) {
    if (a.e.dim != b.e.dim || a.qn != b.qn || a.e.orbs != b.e.orbs || a.cre.size() != b.cre.size()) {
        w.put("basis", 1e9);
        return;
    }
    for (std::size_t i = 0; i < a.cre.size(); ++i)
        for (int s = 0; s < 2; ++s) {
            w.put("cre/des", reldiff(a.cred(static_cast<int>(i), s), b.cred(static_cast<int>(i), s)));
            w.put("cre/des", reldiff(a.desd(static_cast<int>(i), s), b.desd(static_cast<int>(i), s)));
        }
    cmp_store("A", a.A, b.A, w);
    cmp_store("B", a.B, b.B, w);
    cmp_store("S", a.S, b.S, w);
    w.put("H", reldiff(a.Hd(), b.Hd()));
    if (pq) {
        cmp_store("P", a.P, b.P, w);
        cmp_store("Q", a.Q, b.Q, w);
    }
}
// Print one comparison's worst deviation per family; returns the number of families above kTol.
int report(const char* what, const Worst& w) {
    int bad = 0;
    std::printf("%-28s", what);
    for (const auto& [f, d] : w.fam) {
        std::printf(" %s %.1e", f.c_str(), d);
        if (!(d <= kTol))
            ++bad;
    }
    std::printf("%s\n", bad ? "  FAIL" : "");
    return bad;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    const int Mmax = 24;
    const bool gpu = gpu_available();
    Worst recipe_vs_dense, recipe_vs_gpu, chain, h_sum;
    // H summed before projecting, on or off for the grows that follow
    const auto set_h_sum = [](int on) {
        Config c = compop_cfg();
        c.h_sum = on;
        compop_cfg_set(c);
    };

    // One grow per bond and side from a common block (dense grow, capped as the sweep caps it).
    for (int b = 1; b <= K - 3; ++b) {
        RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b - 1; ++p)
            L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), Mmax);
        RenormBlock Rb = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= b + 2; --q)
            Rb = cap_block(grow_renorm_left(test_run(), Rb, q, ints, complement(K, q, K - 1), none), Mmax);
        unsigned long seed = 9001u + static_cast<unsigned long>(b);

        const std::vector<SZ> qs = coupled_labels(couple(u1, L.qn, /*sysSide=*/true));
        const DenseMatrix Cs = sector_pure_C(qs, 3, seed);
        const BlockC bcs = blockc_from_dense(Cs, qs, L.dim(), /*sysSide=*/true);
        const std::vector<int> extS = complement(K, 0, b);
        const RenormBlock Ys = grow_renorm_bs(test_run(), L, b, ints, extS, bcs);
        cmp_block(Ys, grow_renorm(test_run(), L, b, ints, extS, Cs), /*pq=*/true, recipe_vs_dense);

        const std::vector<SZ> qe = coupled_labels(couple(u1, Rb.qn, /*sysSide=*/false));
        const DenseMatrix Ce = sector_pure_C(qe, 3, seed);
        const BlockC bce = blockc_from_dense(Ce, qe, Rb.dim(), /*sysSide=*/false);
        const std::vector<int> extE = complement(K, b + 1, K - 1);
        const RenormBlock Ye = grow_renorm_left_bs(test_run(), Rb, b + 1, ints, extE, bce);
        cmp_block(Ye, grow_renorm_left(test_run(), Rb, b + 1, ints, extE, Ce), /*pq=*/true, recipe_vs_dense);

        if (gpu) {
            cmp_block(grow_renorm_bs_gpu(test_run(), L, b, ints, extS, bcs), Ys, /*pq=*/true, recipe_vs_gpu);
            cmp_block(grow_renorm_left_bs_gpu(test_run(), Rb, b + 1, ints, extE, bce), Ye, /*pq=*/true, recipe_vs_gpu);
        }
        set_h_sum(1);
        cmp_block(grow_renorm_bs(test_run(), L, b, ints, extS, bcs), Ys, /*pq=*/true, h_sum);
        cmp_block(grow_renorm_left_bs(test_run(), Rb, b + 1, ints, extE, bce), Ye, /*pq=*/true, h_sum);
        if (gpu) {
            cmp_block(grow_renorm_bs_gpu(test_run(), L, b, ints, extS, bcs), Ys, /*pq=*/true, h_sum);
            cmp_block(grow_renorm_left_bs_gpu(test_run(), Rb, b + 1, ints, extE, bce), Ye, /*pq=*/true, h_sum);
        }
        set_h_sum(0);
    }

    // Whole chains, each grow from its own blocks: the recipe grow without P/Q (as the sweep runs
    // it), the dense grow with the recursion's P/Q.
    {
        unsigned long seed = 4242u;
        RenormBlock Xr = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        RenormBlock Xd = Xr;
        for (int p = 1; p <= K - 2; ++p) {
            const std::vector<SZ> q = coupled_labels(couple(u1, Xd.qn, /*sysSide=*/true));
            const DenseMatrix Cd = sector_pure_C(q, 3, seed);
            const BlockC C = blockc_from_dense(Cd, q, Xd.dim(), /*sysSide=*/true);
            const std::vector<int> ext = complement(K, 0, p);
            Xr = grow_renorm_bs(test_run(), Xr, p, ints, ext, C, /*form_pq=*/false);
            Xd = grow_renorm(test_run(), Xd, p, ints, ext, Cd);
            cmp_block(Xr, Xd, /*pq=*/false, chain);
        }
        Xr = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
        Xd = Xr;
        for (int p = K - 2; p >= 1; --p) {
            const std::vector<SZ> q = coupled_labels(couple(u1, Xd.qn, /*sysSide=*/false));
            const DenseMatrix Cd = sector_pure_C(q, 3, seed);
            const BlockC C = blockc_from_dense(Cd, q, Xd.dim(), /*sysSide=*/false);
            const std::vector<int> ext = complement(K, p, K - 1);
            Xr = grow_renorm_left_bs(test_run(), Xr, p, ints, ext, C, /*form_pq=*/false);
            Xd = grow_renorm_left(test_run(), Xd, p, ints, ext, Cd);
            cmp_block(Xr, Xd, /*pq=*/false, chain);
        }
    }

    int bad = report("recipe vs dense:", recipe_vs_dense);
    bad += report("recipe vs dense chain:", chain);
    if (gpu)
        bad += report("GPU vs recipe:", recipe_vs_gpu);
    else
        std::printf("GPU vs recipe: skipped (no CUDA device)\n");
    bad += report(gpu ? "h_sum (host, GPU) vs recipe:" : "h_sum (host) vs recipe:", h_sum);
    if (bad == 0) {
        std::printf("test_compop_grow_recipe: OK\n");
        return 0;
    }
    std::printf("FAIL (%d families above %.0e)\n", bad, kTol);
    return 1;
}
