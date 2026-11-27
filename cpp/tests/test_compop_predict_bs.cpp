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

// Gate: the block-sparse White prediction predict_forward_bs /
// predict_backward_bs (DotBlockVec + BlockC → DotBlockVec, no dense Ψ) reproduces the dense
// predict_forward / predict_backward bit-for-bit. The dense predict is replicated inline here (it is
// file-local to driver.cpp); Csys/Cenv are synthetic sector-pure matrices over the bond's QN
// (exactly the structure a real decimation produces), which is what the block-sparse path needs.
//
// Usage: test_compop_predict_bs <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/state_block.hpp"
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

// --- inline dense reference (copy of driver.cpp's file-local versions) ---
DenseMatrix predict_forward_dense(const DenseMatrix& Psi, const DenseMatrix& Csys, const DenseMatrix& Cenv) {
    const int Mb = Csys.cols(), MR = Psi.cols() / 4;
    const DenseMatrix Phi = matmul(transpose(Csys), Psi);
    DenseMatrix Phi2(4 * Mb, MR, 0.0);
    for (int m = 0; m < Mb; ++m)
        for (int c2 = 0; c2 < 4; ++c2)
            for (int r = 0; r < MR; ++r)
                Phi2(m * 4 + c2, r) = Phi(m, c2 * MR + r);
    return matmul(Phi2, transpose(Cenv));
}
DenseMatrix predict_backward_dense(const DenseMatrix& Psi, const DenseMatrix& Csys, const DenseMatrix& Cenv) {
    const int ML = Psi.rows() / 4, Mbp1 = Cenv.cols();
    const DenseMatrix Phi = matmul(Psi, Cenv);
    DenseMatrix Phi2(ML, 4 * Mbp1, 0.0);
    for (int l = 0; l < ML; ++l)
        for (int c1 = 0; c1 < 4; ++c1)
            for (int rp = 0; rp < Mbp1; ++rp)
                Phi2(l, c1 * Mbp1 + rp) = Phi(l * 4 + c1, rp);
    return matmul(Csys, Phi2);
}

struct Rng {
    unsigned long s;
    double operator()() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<double>(s % 20001) / 10000.0 - 1.0;
    }
};
// Sector-pure C over a dot-extended row basis `rowqn` (length 4*M_block) with the columns carrying
// the block QN `colqn` (length M_kept): column m gets random entries in the rows whose QN equals
// colqn[m]. This matches the (sector-pure) structure of a real grow-truncation matrix C.
DenseMatrix sector_pure(const std::vector<SZ>& rowqn, const std::vector<SZ>& colqn, Rng& rng) {
    DenseMatrix C(static_cast<int>(rowqn.size()), static_cast<int>(colqn.size()), 0.0);
    for (int m = 0; m < C.cols(); ++m)
        for (int r = 0; r < C.rows(); ++r)
            if (rowqn[r] == colqn[m])
                C(r, m) = rng();
    return C;
}
std::vector<SZ> distinct(const std::vector<SZ>& q) {
    std::vector<SZ> d;
    for (const SZ& x : q)
        if (std::find(d.begin(), d.end(), x) == d.end())
            d.push_back(x);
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
        const int ML = fh.ML, MR = fh.MR;
        const std::vector<SZ>& qL = fh.sys.qn; // 4*ML
        const std::vector<SZ>& qR = fh.env.qn; // 4*MR
        std::vector<SZ> qLb(ML), qRb(MR);
        for (int l = 0; l < ML; ++l)
            qLb[l] = qL[l * 4];
        for (int r = 0; r < MR; ++r)
            qRb[r] = qR[r];
        const std::vector<SecRange> Lsecs = sector_ranges(qLb), Rsecs = sector_ranges(qRb);

        Rng rng{12345u + 17u * b};
        DenseMatrix Psi(4 * ML, 4 * MR, 0.0);
        for (int a = 0; a < 4 * ML; ++a)
            for (int c = 0; c < 4 * MR; ++c)
                if (qL[a] + qR[c] == target)
                    Psi(a, c) = rng();
        const DotBlockVec psi = DotBlockVec::from_dense(u1, Psi, Lsecs, Rsecs, target);

        // forward: Csys [4ML × nKeptSys] (cols = distinct qL), Cenv [4MR × MR] (cols = qRb).
        const DenseMatrix Csf = sector_pure(qL, distinct(qL), rng);
        const DenseMatrix Cef = sector_pure(qR, qRb, rng);
        const DenseMatrix reff = predict_forward_dense(Psi, Csf, Cef);
        const DotBlockVec bsf = predict_forward_bs(test_run(),
                                                   psi,
                                                   blockc_from_dense(Csf, qL, ML, true),
                                                   blockc_from_dense(Cef, qR, MR, false),
                                                   target);
        const double df = maxdiff(bsf.to_dense(u1, reff.rows(), reff.cols()), reff);

        // backward: Csys [4ML × ML] (cols = qLb), Cenv [4MR × nKeptEnv] (cols = distinct qR).
        const DenseMatrix Csb = sector_pure(qL, qLb, rng);
        const DenseMatrix Ceb = sector_pure(qR, distinct(qR), rng);
        const DenseMatrix refb = predict_backward_dense(Psi, Csb, Ceb);
        const DotBlockVec bsb = predict_backward_bs(test_run(),
                                                    psi,
                                                    blockc_from_dense(Csb, qL, ML, true),
                                                    blockc_from_dense(Ceb, qR, MR, false),
                                                    target);
        const double db = maxdiff(bsb.to_dense(u1, refb.rows(), refb.cols()), refb);

        // Two roots transported together equal two separate transports, bit for bit, with the
        // weights kept; a lossless isometry gives empty roots.
        double dr = 0.0;
        {
            DenseMatrix Psi2(4 * ML, 4 * MR, 0.0);
            for (int a = 0; a < 4 * ML; ++a)
                for (int c = 0; c < 4 * MR; ++c)
                    if (qL[a] + qR[c] == target)
                        Psi2(a, c) = rng();
            const DotBlockVec psi2 = DotBlockVec::from_dense(u1, Psi2, Lsecs, Rsecs, target);
            StateBlock two;
            two.roots = {psi, psi2};
            two.weights = {0.25, 0.75};
            const BlockC cs = blockc_from_dense(Csf, qL, ML, true), ce = blockc_from_dense(Cef, qR, MR, false);
            const StateBlock tf = predict_forward_bs(test_run(), two, cs, ce, target);
            const DotBlockVec f2 = predict_forward_bs(test_run(), psi2, cs, ce, target);
            const BlockC cb = blockc_from_dense(Csb, qL, ML, true), eb = blockc_from_dense(Ceb, qR, MR, false);
            const StateBlock tb = predict_backward_bs(test_run(), two, cb, eb, target);
            const DotBlockVec b2 = predict_backward_bs(test_run(), psi2, cb, eb, target);
            if (tf.nroots() != 2 || tb.nroots() != 2 || tf.weights != two.weights || tb.weights != two.weights)
                dr = 1e9;
            else {
                const auto same = [](const DotBlockVec& x, const DotBlockVec& y, int r, int c) {
                    return maxdiff(x.to_dense(u1, r, c), y.to_dense(u1, r, c));
                };
                dr = std::max({same(tf.root(0), bsf, reff.rows(), reff.cols()),
                               same(tf.root(1), f2, reff.rows(), reff.cols()),
                               same(tb.root(0), bsb, refb.rows(), refb.cols()),
                               same(tb.root(1), b2, refb.rows(), refb.cols())});
            }
            const StateBlock lossless = predict_forward_bs(test_run(), two, BlockC(), ce, target);
            if (lossless.nroots() != 2 || !lossless.empty())
                dr = 1e9;
        }

        std::printf("bond %d: predict_forward diff=%.3e | predict_backward diff=%.3e | two roots diff=%.3e\n",
                    b,
                    df,
                    db,
                    dr);
        if (dr != 0.0)
            ++failures;
        if (df >= 1e-11 || db >= 1e-11)
            ++failures;
    }

    if (failures == 0) {
        std::printf("test_compop_predict_bs: OK\n");
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
