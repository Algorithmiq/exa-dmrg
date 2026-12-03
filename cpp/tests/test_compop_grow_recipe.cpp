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
// the GPU grow is compared with the recipe grow as well. Deviation: max |Δ| / max(1, max |ref|) per
// operator, the worst per family is gated at 1e-12. The dense grow itself is gated against the
// explicit operators in test_compop_dotblocks. H4 runs in a second, N2 is heavy under the sanitizers.

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "compop/backend/gpu_runtime.hpp" // gpu_available
#include "compop/core/coupled.hpp"        // couple / coupled_labels — the dot-extended basis
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_run.hpp"
#include "test_support.hpp"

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
// Every family's worst deviation within kTol.
void check_worst(const Worst& w) {
    for (const auto& [f, d] : w.fam) {
        INFO("family " << f << ": " << d);
        CHECK(d <= kTol);
    }
}

// One grow per bond and side from a common block (dense grow, capped as the sweep caps it): the
// recipe grow against the dense grow, or the GPU grow against the recipe grow.
Worst bond_grows(const char* fixture, bool gpu) {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file(fixture));
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    const int Mmax = 24;
    Worst w;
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

        const std::vector<SZ> qe = coupled_labels(couple(u1, Rb.qn, /*sysSide=*/false));
        const DenseMatrix Ce = sector_pure_C(qe, 3, seed);
        const BlockC bce = blockc_from_dense(Ce, qe, Rb.dim(), /*sysSide=*/false);
        const std::vector<int> extE = complement(K, b + 1, K - 1);
        const RenormBlock Ye = grow_renorm_left_bs(test_run(), Rb, b + 1, ints, extE, bce);

        if (gpu) {
            cmp_block(grow_renorm_bs_gpu(test_run(), L, b, ints, extS, bcs), Ys, /*pq=*/true, w);
            cmp_block(grow_renorm_left_bs_gpu(test_run(), Rb, b + 1, ints, extE, bce), Ye, /*pq=*/true, w);
        }
        else {
            cmp_block(Ys, grow_renorm(test_run(), L, b, ints, extS, Cs), /*pq=*/true, w);
            cmp_block(Ye, grow_renorm_left(test_run(), Rb, b + 1, ints, extE, Ce), /*pq=*/true, w);
        }
    }
    return w;
}

// Whole chains, each grow from its own blocks: the recipe grow without P/Q (as the sweep runs it),
// the dense grow with the recursion's P/Q.
Worst chain_grows(const char* fixture) {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file(fixture));
    const int K = fd.norb;
    const Integrals ints{&fd};
    Worst w;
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
        cmp_block(Xr, Xd, /*pq=*/false, w);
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
        cmp_block(Xr, Xd, /*pq=*/false, w);
    }
    return w;
}
} // namespace

TEST_CASE("the recipe grow equals the dense grow at every bond of H4") {
    check_worst(bond_grows("h4_sto3g.fcidump", false));
}

TEST_CASE("the recipe grow equals the dense grow along whole chains of H4") {
    check_worst(chain_grows("h4_sto3g.fcidump"));
}

TEST_CASE("the GPU grow equals the recipe grow at every bond of H4", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    check_worst(bond_grows("h4_sto3g.fcidump", true));
}

TEST_CASE("the recipe grow equals the dense grow at every bond of N2", "[heavy]") {
    check_worst(bond_grows("n2_sto3g.fcidump", false));
}

TEST_CASE("the recipe grow equals the dense grow along whole chains of N2", "[heavy]") {
    check_worst(chain_grows("n2_sto3g.fcidump"));
}

TEST_CASE("the GPU grow equals the recipe grow at every bond of N2", "[gpu][heavy]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    check_worst(bond_grows("n2_sto3g.fcidump", true));
}
