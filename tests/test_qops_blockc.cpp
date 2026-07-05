// Gate (block-sparse migration, stage C2.2): the block-sparse truncation matrix BlockC (the C / MPS
// tensor stored as 4 dot-slices) round-trips a sector-pure dense C bit-for-bit, for both the sys
// (row = l*4+c1) and env (row = c*M_block+r) layouts. A real decimation's C is sector-pure per
// column (sector_vecs diagonalizes per QN sector), which is exactly what this exercises.
//
// Usage: test_qops_blockc <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "common/fcidump.hpp"
#include "common/matrix.hpp"
#include "qops/comp.hpp"
#include "qops/qops.hpp"
#include "qops/renorm_bs.hpp"

using namespace dmrg;

namespace {
std::vector<int> complement(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi) v.push_back(o);
    return v;
}
RenormBlock cap_block(RenormBlock blk, int Mmax) {
    if (blk.dim() <= Mmax) return blk;
    const int stride = (blk.dim() + Mmax - 1) / Mmax;
    std::vector<int> keep;
    for (int i = 0; i < blk.dim(); i += stride) keep.push_back(i);
    DenseMatrix C(blk.dim(), static_cast<int>(keep.size()), 0.0);
    for (int c = 0; c < static_cast<int>(keep.size()); ++c) C(keep[c], c) = 1.0;
    return truncate_block(blk, C);
}
double maxdiff(const DenseMatrix& a, const DenseMatrix& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) return 1e9;
    double d = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
    return d;
}
// Synthetic sector-pure C over the dot-extended basis `qn` (length n = 4*blockDim): one kept column
// per distinct QN, filled random in that sector's rows. Columns are sector-ordered (as sector_vecs
// emits), so the kept basis is sector-contiguous.
DenseMatrix sector_pure_C(const std::vector<SZ>& qn, unsigned long& seed) {
    auto rnd = [&]() {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        return static_cast<double>(seed % 20001) / 10000.0 - 1.0;
    };
    const int n = static_cast<int>(qn.size());
    std::vector<SZ> distinct;
    for (const SZ& q : qn)
        if (std::find(distinct.begin(), distinct.end(), q) == distinct.end()) distinct.push_back(q);
    DenseMatrix C(n, static_cast<int>(distinct.size()), 0.0);
    for (int m = 0; m < static_cast<int>(distinct.size()); ++m)
        for (int r = 0; r < n; ++r)
            if (qn[r] == distinct[m]) C(r, m) = rnd();
    return C;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: %s <fcidump>\n", argv[0]); return 2; }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    const int Mmax = 24;
    int failures = 0;

    for (int b = 1; b <= K - 3; ++b) {
        RenormBlock L = init_renorm_block(0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b - 1; ++p)
            L = cap_block(grow_renorm(L, p, ints, complement(K, 0, p), none), Mmax);
        RenormBlock Rb = init_renorm_block(K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= b + 2; --q)
            Rb = cap_block(grow_renorm_left(Rb, q, ints, complement(K, q, K - 1), none), Mmax);

        const CompH fh = build_comp(L, b, Rb, b + 1, ints, fd.nelec, fd.ms2);
        unsigned long seed = 7001u + b;

        // sys: rows = (l,c1) over the 4*M_L dot-extended basis qL = fh.sys.qn.
        const DenseMatrix Cs = sector_pure_C(fh.sys.qn, seed);
        const BlockC bcs = blockc_from_dense(Cs, fh.sys.qn, fh.ML, /*sysSide=*/true);
        const double ds = maxdiff(bcs.to_dense(), Cs);
        // env: rows = (c2,r) over the 4*M_R dot-extended basis qR = fh.env.qn.
        const DenseMatrix Ce = sector_pure_C(fh.env.qn, seed);
        const BlockC bce = blockc_from_dense(Ce, fh.env.qn, fh.MR, /*sysSide=*/false);
        const double de = maxdiff(bce.to_dense(), Ce);

        std::printf("bond %d: sys C %dx%d roundtrip=%.1e | env C %dx%d roundtrip=%.1e\n", b,
                    Cs.rows(), Cs.cols(), ds, Ce.rows(), Ce.cols(), de);
        if (ds != 0.0 || de != 0.0) ++failures;
    }

    if (failures == 0) { std::printf("test_qops_blockc: OK\n"); return 0; }
    std::printf("FAIL\n");
    return 1;
}
