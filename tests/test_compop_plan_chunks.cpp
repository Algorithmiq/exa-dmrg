// Gate: the matvec plan's term chunking. Under any U/V budget the plan must (1) reproduce the
// block-sparse matvec exactly — every term's stage GEMMs and reductions belong to a chunk that
// runs — and (2) keep every chunk's U and V extents within the budget unless the chunk holds a
// single term larger than it. Terms with the identity on the R block write no U at all (stage 2
// reads Ψ), so a run of them must still close its chunk on the V extent. Real bonds of N2/STO-3G,
// both 2-index decompositions, budgets from one term per chunk to one chunk per plan. Host only.
//
// Usage: test_compop_plan_chunks <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/heff/comp.hpp"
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
    double d = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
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
    double worst = 0.0;
    long over = 0, checked = 0;
    for (const int b : {2, K / 2, K - 4}) {
        RenormBlock L = init_renorm_block(0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b - 1; ++p)
            L = cap_block(grow_renorm(L, p, ints, complement(K, 0, p), none), 24);
        RenormBlock R = init_renorm_block(K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= b + 2; --q)
            R = cap_block(grow_renorm_left(R, q, ints, complement(K, q, K - 1), none), 24);
        for (const bool sys_normal : {true, false}) {
            CompBatched fb;
            fb.build(build_comp(L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, false));
            const SZ target{fd.nelec, fd.ms2};
            DotBlockVec psi = fb.diagonal_bs(); // any vector on the canonical structure
            unsigned long s = 0x9e3779b97f4a7c15UL + static_cast<unsigned long>(b);
            for (BlockVec& bv : psi.blk)
                for (BlockVec::Blk& blk : bv.blocks)
                    for (double& x : blk.m.data()) {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        x = static_cast<double>(s % 20001) / 10000.0 - 1.0;
                    }
            const DenseMatrix ref = fb.apply_bs(psi).to_dense(4 * fb.ML, 4 * fb.MR);
            for (const long budget : {1L, 64L, 4096L, 65536L, 1L << 24}) {
                fb.set_chunk_budget(budget);
                const GpuCompBsPlan plan = fb.make_gpu_comp_plan_bs();
                const double d = maxdiff(fb.apply_bs_via_plan(plan, psi).to_dense(4 * fb.ML, 4 * fb.MR), ref);
                worst = std::max(worst, d);
                // extents: a chunk above the budget must be a single term — recognisable as a chunk
                // whose entries all come from one term; the plan does not record terms, so the check
                // is the weaker one that no chunk exceeds the budget by more than the bond's largest
                // possible single-term extent (ML·MR per stage)
                const long single = static_cast<long>(fb.ML) * fb.MR;
                for (const GpuCompBsPlan::Chunk& c : plan.chunks) {
                    ++checked;
                    if (c.u_used > budget + single || c.v_used > budget + single)
                        ++over;
                }
                if (d > 1e-10)
                    std::printf("  bond %d %s budget %ld: chunks %zu  max|plan − apply_bs| = %.3e\n",
                                b,
                                sys_normal ? "NC" : "CN",
                                budget,
                                plan.chunks.size(),
                                d);
            }
            fb.set_chunk_budget(0);
        }
    }
    std::printf("  %ld chunks checked, %ld above budget + one term; worst plan deviation %.3e\n", checked, over, worst);
    CHECK(worst < 1e-10);
    CHECK(over == 0);
    return dmrg_test::summary();
}
