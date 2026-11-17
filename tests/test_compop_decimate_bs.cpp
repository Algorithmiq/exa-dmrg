// Gate (block-sparse migration, stage C3): the block-sparse decimation decimate_sys_bs /
// decimate_env_bs — ρ built and diagonalized PER SECTOR straight from the DotBlockVec, kept
// eigenvectors assembled directly into the BlockC dot-slices (no dense 4M×4M ρ, no dense
// 4M×M_kept C) — reproduces the dense path blockc_from_dense(sector_vecs(density_sys/env(ψ)))
// BIT-FOR-BIT. Same per-sector eigh, same keep/sort rule → identical truncation matrix.
//
// Usage: test_compop_decimate_bs <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "compop/core/blockvec.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/heff/comp.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/sweep/driver.hpp" // sector_vecs (dense reference)

using namespace compop;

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
    return truncate_block(blk, C);
}
double maxdiff(const DenseMatrix& a, const DenseMatrix& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols())
        return 1e9;
    double d = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
    return d;
}
// Reference: dense decimation (forms dense ρ then dense C), exactly the engine's old bs path.
BlockC ref_sys(const DotBlockVec& psi, int ML, int MR, const std::vector<SZ>& qn, int M) {
    return blockc_from_dense(sector_vecs(density_sys(psi, ML, MR), qn, M, false), qn, ML, true);
}
BlockC ref_env(const DotBlockVec& psi, int ML, int MR, const std::vector<SZ>& qn, int M) {
    return blockc_from_dense(sector_vecs(density_env(psi, ML, MR), qn, M, false), qn, MR, false);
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
    const int Mmax = 24, Mkeep = 30;
    const SZ target{fd.nelec, fd.ms2};
    int failures = 0;

    for (int b = 1; b <= K - 3; ++b) {
        RenormBlock L = init_renorm_block(0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b - 1; ++p)
            L = cap_block(grow_renorm(L, p, ints, complement(K, 0, p), none), Mmax);
        RenormBlock Rb = init_renorm_block(K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= b + 2; --q)
            Rb = cap_block(grow_renorm_left(Rb, q, ints, complement(K, q, K - 1), none), Mmax);

        const CompH fh = build_comp(L, b, Rb, b + 1, ints, fd.nelec, fd.ms2);
        const int fourML = 4 * fh.ML, fourMR = 4 * fh.MR;

        // A random VALID two-site wavefunction: random dense Ψ → DotBlockVec keeps only the
        // QN-allowed (l-sec,r-sec) blocks per dot pair (the structurally-nonzero amplitudes).
        unsigned long seed = 4242u + b;
        auto rnd = [&]() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            return static_cast<double>(seed % 20001) / 10000.0 - 1.0;
        };
        DenseMatrix Psi(fourML, fourMR, 0.0);
        for (int i = 0; i < fourML; ++i)
            for (int j = 0; j < fourMR; ++j)
                Psi(i, j) = rnd();
        const std::vector<SecRange> Lsecs = sector_ranges(L.qn);
        const std::vector<SecRange> Rsecs = sector_ranges(Rb.qn);
        const DotBlockVec psi = DotBlockVec::from_dense(Psi, Lsecs, Rsecs, target);

        const BlockC rs = ref_sys(psi, fh.ML, fh.MR, fh.sys.qn, Mkeep);
        const BlockC bs = decimate_sys_bs(psi, fh.ML, fh.MR, fh.sys.qn, Mkeep);
        const double dsys = (rs.keptDim == bs.keptDim) ? maxdiff(rs.to_dense(), bs.to_dense()) : 1e9;

        const BlockC re = ref_env(psi, fh.ML, fh.MR, fh.env.qn, Mkeep);
        const BlockC be = decimate_env_bs(psi, fh.ML, fh.MR, fh.env.qn, Mkeep);
        const double denv = (re.keptDim == be.keptDim) ? maxdiff(re.to_dense(), be.to_dense()) : 1e9;

        std::printf("bond %d: sys ρ %dx%d keep=%d diff=%.1e | env ρ %dx%d keep=%d diff=%.1e\n",
                    b,
                    fourML,
                    fourML,
                    bs.keptDim,
                    dsys,
                    fourMR,
                    fourMR,
                    be.keptDim,
                    denv);
        if (dsys > 1e-12 || denv > 1e-12)
            ++failures;
    }

    if (failures == 0) {
        std::printf("test_compop_decimate_bs: OK\n");
        return 0;
    }
    std::printf("FAIL (%d bonds)\n", failures);
    return 1;
}
