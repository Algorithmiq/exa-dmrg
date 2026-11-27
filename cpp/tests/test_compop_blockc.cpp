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

// Gate: the block-sparse truncation matrix BlockC (the C / MPS
// tensor stored as 4 dot-slices) round-trips a sector-pure dense C bit-for-bit, for both the sys
// (row = l*4+c1) and env (row = c*M_block+r) layouts. A real decimation's C is sector-pure per
// column (sector_vecs diagonalizes per QN sector), which is exactly what this exercises.
//
// It gates BOTH directions, which are different claims:
//   dense -> block -> dense   the reconstruction is faithful;
//   block -> dense -> block   an EXPORTED BlockC re-imports to the IDENTICAL object, structure
//                             included -- the export/trial exchange format. That one compares
//                             the stored slices, sector lists and dims, not just the densification:
//                             two BlockCs can densify identically while carrying different block
//                             structure, and a trial chain renormalizes against the STRUCTURE.
//                             Getting it wrong is silent -- the shapes still line up and the sweep
//                             still runs, against a basis that merely resembles the exported one.
//
// Usage: test_compop_blockc <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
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
// Exact equality of two BlockC -- every field, no tolerance. `why` receives the first difference
// found, so a failure names the field instead of just the bond. Deliberately compares the slice
// bra/ket index vectors IN ORDER: the GPU plan and the prediction algebra consume the slices
// positionally, so a permuted-but-equivalent block list is a different object here.
bool bc_identical(const BlockC& a, const BlockC& b, std::string& why) {
    auto no = [&why](const char* w) {
        why = w;
        return false;
    };
    if (a.blockDim != b.blockDim)
        return no("blockDim");
    if (a.keptDim != b.keptDim)
        return no("keptDim");
    if (a.sysSide != b.sysSide)
        return no("sysSide");
    auto same_secs = [](const std::vector<SecRange>& x, const std::vector<SecRange>& y) {
        if (x.size() != y.size())
            return false;
        for (std::size_t i = 0; i < x.size(); ++i)
            if (!(x[i].q == y[i].q) || x[i].start != y[i].start || x[i].len != y[i].len)
                return false;
        return true;
    };
    if (!same_secs(a.blockSecs, b.blockSecs))
        return no("blockSecs");
    if (!same_secs(a.keptSecs, b.keptSecs))
        return no("keptSecs");
    for (int s = 0; s < 4; ++s) {
        const BlockSparseOp &x = a.slice[s], &y = b.slice[s];
        if (x.bra != y.bra || x.ket != y.ket)
            return no("slice bra/ket");
        if (x.vrows != y.vrows || x.vcols != y.vcols)
            return no("slice vrows/vcols");
        if (x.nblocks() != y.nblocks())
            return no("slice nblocks");
        for (int i = 0; i < x.nblocks(); ++i) {
            if (x.blk[i].rows() != y.blk[i].rows() || x.blk[i].cols() != y.blk[i].cols())
                return no("slice block dims");
            if (x.blk[i].data() != y.blk[i].data())
                return no("slice block values");
        }
    }
    return true;
}
// Synthetic sector-pure C over the dot-extended basis `qn` (length n = 4*blockDim): one kept column
// per distinct QN, filled random in that sector's rows. Columns are sector-ordered (as sector_vecs
// emits), so the kept basis is sector-contiguous.
DenseMatrix sector_pure_C(const std::vector<SZ>& qn, unsigned long& seed) {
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
    DenseMatrix C(n, static_cast<int>(distinct.size()), 0.0);
    for (int m = 0; m < static_cast<int>(distinct.size()); ++m)
        for (int r = 0; r < n; ++r)
            if (qn[r] == distinct[m])
                C(r, m) = rnd();
    return C;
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
        RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b - 1; ++p)
            L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), Mmax);
        RenormBlock Rb = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= b + 2; --q)
            Rb = cap_block(grow_renorm_left(test_run(), Rb, q, ints, complement(K, q, K - 1), none), Mmax);

        const CompH fh = build_comp(test_run(), L, b, Rb, b + 1, ints, fd.nelec, fd.ms2);
        unsigned long seed = 7001u + b;

        // sys: rows = (l,c1) over the 4*M_L dot-extended basis qL = fh.sys.qn.
        const DenseMatrix Cs = sector_pure_C(fh.sys.qn, seed);
        const BlockC bcs = blockc_from_dense(Cs, fh.sys.qn, fh.ML, /*sysSide=*/true);
        const double ds = maxdiff(bcs.to_dense(), Cs);
        // env: rows = (c2,r) over the 4*M_R dot-extended basis qR = fh.env.qn.
        const DenseMatrix Ce = sector_pure_C(fh.env.qn, seed);
        const BlockC bce = blockc_from_dense(Ce, fh.env.qn, fh.MR, /*sysSide=*/false);
        const double de = maxdiff(bce.to_dense(), Ce);

        // block -> dense -> block: the §2b export/trial direction. `qn` and blockDim are exactly the
        // metadata the exchange format carries alongside the dense matrix, so this re-import is the
        // one trial_mps() will perform on a chain that came from outside the engine.
        std::string wsys = "-", wenv = "-";
        const bool rs = bc_identical(bcs,
                                     blockc_from_dense(bcs.to_dense(),
                                                       fh.sys.qn,
                                                       fh.ML,
                                                       /*sysSide=*/true),
                                     wsys);
        const bool re = bc_identical(bce,
                                     blockc_from_dense(bce.to_dense(),
                                                       fh.env.qn,
                                                       fh.MR,
                                                       /*sysSide=*/false),
                                     wenv);

        std::printf("bond %d: sys C %dx%d roundtrip=%.1e reimport=%s | "
                    "env C %dx%d roundtrip=%.1e reimport=%s\n",
                    b,
                    Cs.rows(),
                    Cs.cols(),
                    ds,
                    rs ? "exact" : wsys.c_str(),
                    Ce.rows(),
                    Ce.cols(),
                    de,
                    re ? "exact" : wenv.c_str());
        if (ds != 0.0 || de != 0.0 || !rs || !re)
            ++failures;
    }

    if (failures == 0) {
        std::printf("test_compop_blockc: OK\n");
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
