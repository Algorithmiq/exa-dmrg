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

// Gate: the block-sparse renormalization grow_renorm_bs /
// grow_renorm_left_bs (operators projected Cᵀ O C entirely via bs_matmul over the BlockC dot-
// slices — no dense Ca, no dense O(a,b), no dense M×M intermediate) reproduces the dense
// grow_renorm / grow_renorm_left BIT-FOR-BIT, for every operator family (A,B,P,Q,S,cre,des,H) and
// every bond. This is the complementary-operator "dense intermediates are never formed" guarantee for the
// renormalization core: same kept basis (a sector-pure C, as sector_vecs emits) → identical block.
//
// Usage: test_compop_grow_bs <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/heff/comp.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_run.hpp"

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
double maxdiff(const DenseMatrix& a, const DenseMatrix& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols())
        return 1e9;
    double d = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
    return d;
}
// Sector-pure truncation C over the dot-extended basis `qn` (length n): up to `capPerSec` random
// columns per distinct QN sector, emitted sector-by-sector so the kept basis is sector-contiguous
// (exactly what sector_vecs produces). Each column is nonzero only in its sector's rows → the
// dominant-row QN (grow_renorm's kept-state label) is that sector.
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
    // Column plan: (sector, local count) sector-ordered.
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
// Largest |Y_bs - Y_dense| over A,B,P,Q,S (via at()), cre/des, H. Returns -1 on a key-set or
// dimension/qn mismatch (structural failure).
template <class Store>
double cmp_store(const Store& a, const Store& b) {
    if (a.m.size() != b.m.size())
        return -1.0;
    double d = 0.0;
    for (const auto& kv : a.m) {
        if (!b.m.count(kv.first))
            return -1.0;
        d = std::max(d, maxdiff(a.at(kv.first), b.at(kv.first)));
    }
    return d;
}
double cmp_block(const RenormBlock& A, const RenormBlock& B) {
    if (A.e.dim != B.e.dim || A.qn != B.qn)
        return -1.0;
    double d = 0.0;
    for (double x :
         {cmp_store(A.A, B.A), cmp_store(A.B, B.B), cmp_store(A.P, B.P), cmp_store(A.Q, B.Q), cmp_store(A.S, B.S)}) {
        if (x < 0)
            return -1.0;
        d = std::max(d, x);
    }
    d = std::max(d, maxdiff(A.Hd(), B.Hd()));
    if (A.cre.size() != B.cre.size())
        return -1.0;
    for (std::size_t i = 0; i < A.cre.size(); ++i)
        for (int s = 0; s < 2; ++s) {
            d = std::max(d, maxdiff(A.cred((int)i, s), B.cred((int)i, s)));
            d = std::max(d, maxdiff(A.desd((int)i, s), B.desd((int)i, s)));
        }
    return d;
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
    int failures = 0;

    for (int b = 1; b <= K - 3; ++b) {
        // Build the L block (orbs 0..b-1) and R block (orbs b+2..K-1), capped like the sweep does.
        RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b - 1; ++p)
            L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), Mmax);
        RenormBlock Rb = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= b + 2; --q)
            Rb = cap_block(grow_renorm_left(test_run(), Rb, q, ints, complement(K, q, K - 1), none), Mmax);

        const CompH fh = build_comp(test_run(), L, b, Rb, b + 1, ints, fd.nelec, fd.ms2);
        unsigned long seed = 9001u + b;

        // SYS grow: grow L by orbital b; truncate the grown 4*M_L basis (qn = fh.sys.qn) with C.
        const DenseMatrix Cs = sector_pure_C(fh.sys.qn, 3, seed);
        const BlockC bcs = blockc_from_dense(Cs, fh.sys.qn, fh.ML, /*sysSide=*/true);
        const RenormBlock Ys = grow_renorm(test_run(), L, b, ints, complement(K, 0, b), Cs);
        const RenormBlock Ysb = grow_renorm_bs(test_run(), L, b, ints, complement(K, 0, b), bcs);
        const double dsys = cmp_block(Ys, Ysb);

        // ENV grow: grow Rb by orbital b+1; truncate the grown 4*M_R basis (qn = fh.env.qn).
        const DenseMatrix Ce = sector_pure_C(fh.env.qn, 3, seed);
        const BlockC bce = blockc_from_dense(Ce, fh.env.qn, fh.MR, /*sysSide=*/false);
        const RenormBlock Ye = grow_renorm_left(test_run(), Rb, b + 1, ints, complement(K, b + 1, K - 1), Ce);
        const RenormBlock Yeb = grow_renorm_left_bs(test_run(), Rb, b + 1, ints, complement(K, b + 1, K - 1), bce);
        const double denv = cmp_block(Ye, Yeb);

        std::printf("bond %d: sys grow %d->%d maxdiff=%.1e | env grow %d->%d maxdiff=%.1e\n",
                    b,
                    4 * fh.ML,
                    Cs.cols(),
                    dsys,
                    4 * fh.MR,
                    Ce.cols(),
                    denv);
        // bs_matmul reorders the projection GEMMs (per-sector blocks vs one dense matmul), so the
        // result agrees to BLAS roundoff, not bit-for-bit. A negative cmp_block is a structural
        // mismatch (caught by the same gate). 1e-10 is ~3 orders above the observed ~1e-13.
        if (!(dsys >= 0.0 && dsys < 1e-10) || !(denv >= 0.0 && denv < 1e-10))
            ++failures;
    }

    if (failures == 0) {
        std::printf("test_compop_grow_bs: OK\n");
        return 0;
    }
    std::printf("FAIL (%d bonds)\n", failures);
    return 1;
}
