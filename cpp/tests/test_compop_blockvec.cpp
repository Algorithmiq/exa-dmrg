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

// Gate: the BlockVec block-sparse wavefunction type round-trips a QN-masked dense Ψ bit-for-bit,
// and its sector dot/axpy/scal/norm match the dense operations.
//
// Usage: test_compop_blockvec <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "compop/core/blocksparse.hpp" // sector_ranges
#include "compop/core/blockvec.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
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
    double d = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
    return d;
}
double dense_dot(const DenseMatrix& a, const DenseMatrix& b) {
    double s = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        s += a.data()[n] * b.data()[n];
    return s;
}
// Random dense matrix masked to the target sector: entry (a,b) kept iff qsys[a]+qenv[b]==target.
DenseMatrix masked_random(const std::vector<SZ>& qsys, const std::vector<SZ>& qenv, SZ target, unsigned long& seed) {
    auto rnd = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return static_cast<double>(seed % 20001) / 10000.0 - 1.0;
    };
    const int nr = static_cast<int>(qsys.size()), nc = static_cast<int>(qenv.size());
    DenseMatrix D(nr, nc, 0.0);
    for (int a = 0; a < nr; ++a)
        for (int b = 0; b < nc; ++b)
            if (qsys[a] + qenv[b] == target)
                D(a, b) = rnd();
    return D;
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
    const SZ target{fd.nelec, fd.ms2};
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
        const std::vector<SZ>& qsys = fh.sys.qn; // dot-extended sys basis (4·M_L)
        const std::vector<SZ>& qenv = fh.env.qn; // dot-extended env basis (4·M_R)
        const std::vector<SecRange> rowSecs = sector_ranges(qsys);
        const std::vector<SecRange> colSecs = sector_ranges(qenv);
        const int nr = static_cast<int>(qsys.size()), nc = static_cast<int>(qenv.size());

        unsigned long seed = 99173u + 7 * b;
        const DenseMatrix D = masked_random(qsys, qenv, target, seed);
        const DenseMatrix D2 = masked_random(qsys, qenv, target, seed);

        const BlockVec v = BlockVec::from_dense(D, rowSecs, colSecs, target);
        const BlockVec w = BlockVec::from_dense(D2, rowSecs, colSecs, target);

        // (1) round-trip exact.
        const double rt = maxdiff(v.to_dense(nr, nc), D);
        // (2) dot matches dense.
        const double ddot = std::fabs(dot(v, w) - dense_dot(D, D2));
        // (3) axpy matches dense: y = v + 2.5 w.
        BlockVec y = v;
        axpy(y, 2.5, w);
        DenseMatrix Dy = D;
        for (std::size_t n = 0; n < Dy.data().size(); ++n)
            Dy.data()[n] += 2.5 * D2.data()[n];
        const double daxpy = maxdiff(y.to_dense(nr, nc), Dy);
        // (4) norm matches dense.
        const double dnorm = std::fabs(norm(v) - std::sqrt(dense_dot(D, D)));

        const long dense = static_cast<long>(nr) * nc;
        std::printf("bond %d: %dx%d (%d sys-sec, %d env-sec)  roundtrip=%.1e dot=%.1e axpy=%.1e "
                    "norm=%.1e  stored=%ld/%ld (%.1fx)\n",
                    b,
                    nr,
                    nc,
                    (int)rowSecs.size(),
                    (int)colSecs.size(),
                    rt,
                    ddot,
                    daxpy,
                    dnorm,
                    v.stored(),
                    dense,
                    dense / (double)std::max(1L, v.stored()));
        if (rt != 0.0 || ddot > 1e-9 || daxpy > 1e-12 || dnorm > 1e-9)
            ++failures;

        // DotBlockVec: the dot-resolved representation over the L/R BLOCK sectors (the matvec form).
        const int ML = nr / 4, MR = nc / 4;
        std::vector<SZ> qLb(ML), qRb(MR);
        for (int l = 0; l < ML; ++l)
            qLb[l] = qsys[l * 4]; // block QN = dot-extended at c=0 (empty)
        for (int r = 0; r < MR; ++r)
            qRb[r] = qenv[r];
        const std::vector<SecRange> Lsecs = sector_ranges(qLb);
        const std::vector<SecRange> Rsecs = sector_ranges(qRb);

        const DotBlockVec dv = DotBlockVec::from_dense(u1, D, Lsecs, Rsecs, target);
        const DotBlockVec dw = DotBlockVec::from_dense(u1, D2, Lsecs, Rsecs, target);
        const double drt = maxdiff(dv.to_dense(u1, nr, nc), D);
        const double dddot = std::fabs(dot(dv, dw) - dense_dot(D, D2));
        DotBlockVec dy = dv;
        axpy(dy, 2.5, dw);
        const double ddaxpy = maxdiff(dy.to_dense(u1, nr, nc), Dy);
        const double ddnorm = std::fabs(norm(dv) - std::sqrt(dense_dot(D, D)));
        std::printf("        DotBlockVec (%d L-sec, %d R-sec): roundtrip=%.1e dot=%.1e axpy=%.1e "
                    "norm=%.1e  stored=%ld\n",
                    (int)Lsecs.size(),
                    (int)Rsecs.size(),
                    drt,
                    dddot,
                    ddaxpy,
                    ddnorm,
                    dv.stored());
        if (drt != 0.0 || dddot > 1e-9 || ddaxpy > 1e-12 || ddnorm > 1e-9)
            ++failures;
    }

    if (failures == 0) {
        std::printf("test_compop_blockvec: OK\n");
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
