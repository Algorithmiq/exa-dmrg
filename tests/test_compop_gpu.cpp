// Gate: the device-resident block-sparse executor GpuCompBs reproduces the CPU block-sparse complementary-operator
// matvec apply_bs (Eqs. 9-13) to FP64 roundoff (<1e-10) on real renormalized bonds, including
// multi-chunk / multi-Δq Q (the colored beta=1 accumulation + atomicAdd reduction must be correct).
// Skips itself cleanly when no CUDA device is present, so CPU-only / cloud-without-GPU runs stay green.
//
// Usage: test_compop_gpu <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "compop/backend/cuda_gemm.hpp"    // GpuBondCtx (Stage 3 device-resident-operator reference test)
#include "compop/backend/cuda_runtime.hpp" // cuda_available()
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/heff/comp.hpp"
#include "compop/matvec/cuda_comp.hpp"
#include "compop/store/renorm_block.hpp"

using namespace compop;

namespace {
std::vector<int> complement(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi)
            v.push_back(o);
    return v;
}
double maxdiff(const DenseMatrix& a, const DenseMatrix& b) {
    double d = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
    return d;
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

double gpu_diff(int K,
                const RenormBlock& Lb,
                int c1,
                const RenormBlock& Rb,
                int c2,
                const Integrals& ints,
                int nel,
                int sz,
                unsigned long seed,
                bool sys_normal) {
    const DenseMatrix none;
    const RenormBlock SS = grow_renorm(Lb, c1, ints, complement(K, 0, c1), none);
    const RenormBlock EE = grow_renorm_left(Rb, c2, ints, complement(K, c2, K - 1), none);
    DenseMatrix Psi(SS.dim(), EE.dim(), 0.0);
    auto rnd = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return static_cast<double>(seed % 20001) / 10000.0 - 1.0;
    };
    for (int l = 0; l < SS.dim(); ++l)
        for (int r = 0; r < EE.dim(); ++r)
            if (SS.qn[l].n + EE.qn[r].n == nel && SS.qn[l].two_sz + EE.qn[r].two_sz == sz)
                Psi(l, r) = rnd();

    // ORACLE: build_comp with comp_shell=false materializes the comp-op facs on the host → apply_bs (the
    // CPU block-sparse matvec, Eqs 9-13) is the reference σ. Both GPU paths below (materialized-forming and
    // shell-forming) must reproduce it to FP64 roundoff.
    CompBatched fb;
    fb.build(build_comp(Lb, c1, Rb, c2, ints, nel, sz, sys_normal, /*comp_shell=*/false));
    const SZ target{nel, sz};
    const DotBlockVec psi = DotBlockVec::from_dense(Psi, fb.h.sysSecs, fb.h.envSecs, target);
    const DotBlockVec refbs = fb.apply_bs(psi);
    const DenseMatrix ref = refbs.to_dense(4 * fb.ML, 4 * fb.MR);

    // Path 1 (materialized + device-formed, the 3b-2 default): GpuCompBs forms the comp-ops in d_op; the
    // host-materialized comp-op data is present but unused (formed blocks are not uploaded).
    const GpuCompBsPlan plan = fb.make_gpu_comp_plan_bs();
    std::vector<double> ppsi = fb.pack_psi(plan, psi), psig(plan.total_sig, 0.0);
    GpuCompBs gfb(plan);
    gfb.apply(ppsi.data(), psig.data());
    const double d_up = maxdiff(fb.unpack_sig(plan, psig).to_dense(4 * fb.ML, 4 * fb.MR), ref);

    // Stage 3 mechanism: a ctx holding ALL op_data blocks → GpuCompBs REFERENCES them (uploads nothing to
    // d_op) — must reproduce the upload path (same device bytes). Validates the device-resident-operator path.
    GpuBondCtx ctx;
    {
        std::vector<const double*> cb(plan.op_data.begin(), plan.op_data.end());
        std::vector<int> cs(plan.op_size.begin(), plan.op_size.end());
        ctx.add(cb, cs);
        ctx.ensure_uploaded();
    }
    std::vector<double> psig2(plan.total_sig, 0.0);
    GpuCompBs gfb_ctx(plan, &ctx);
    gfb_ctx.apply(ppsi.data(), psig2.data());
    const double d_ctx = maxdiff(fb.unpack_sig(plan, psig2).to_dense(4 * fb.ML, 4 * fb.MR), ref);

    // Path 2 (STEP-3: comp_shell=true): build_comp builds the comp-op facs as ZERO SHELLS (no host bs_axpy);
    // GpuCompBs forms their values in d_op from the recipe. Structure is identical to the materialized build,
    // so σ must match the materialized oracle bit-for-bit (up to FP roundoff). This is what gates the
    // build_comp-CPU / fh-RAM win: the shelled comp-op data is NEVER computed on the host.
    CompBatched fbS;
    fbS.build(build_comp(Lb, c1, Rb, c2, ints, nel, sz, sys_normal, /*comp_shell=*/true));
    const GpuCompBsPlan planS = fbS.make_gpu_comp_plan_bs();
    std::vector<double> ppsiS = fbS.pack_psi(planS, psi), psigS(planS.total_sig, 0.0);
    GpuCompBs gfbS(planS);
    gfbS.apply(ppsiS.data(), psigS.data());
    const double d_shell = maxdiff(fbS.unpack_sig(planS, psigS).to_dense(4 * fbS.ML, 4 * fbS.MR), ref);

    // The shell keeps the operator M-diagonal, so the block-sparse Davidson preconditioner (diagonal_bs,
    // used in the GPU solve path) must be identical to the materialized build. Guards diagonal_bs, which the
    // matvec comparison above does not exercise.
    const double d_diag =
        maxdiff(fbS.diagonal_bs().to_dense(4 * fbS.ML, 4 * fbS.MR), fb.diagonal_bs().to_dense(4 * fb.ML, 4 * fb.MR));

    return std::max({d_up, d_ctx, d_shell, d_diag});
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    if (!cuda_available()) {
        std::printf("SKIP: test_compop_gpu (no CUDA device)\n");
        return 0;
    }
    // Single-thread BLAS so the CPU CompBatched reference is deterministic (matrix.hpp contract).
    setenv("OMP_NUM_THREADS", "1", 1);
    setenv("MKL_NUM_THREADS", "1", 1);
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

        // Both 2-index decompositions (sys_normal true = NC: comp-P/Q on env; false = CN: comp-P/Q on sys)
        // yield the same H → same σ, and exercise the env- vs sys-side comp-P/Q device forming respectively.
        const double dNC = gpu_diff(K, L, b, Rb, b + 1, ints, fd.nelec, fd.ms2, 12345u + b, /*sys_normal=*/true);
        const double dCN = gpu_diff(K, L, b, Rb, b + 1, ints, fd.nelec, fd.ms2, 12345u + b, /*sys_normal=*/false);
        const double d = std::max(dNC, dCN);
        std::printf("bond %d: Ldim %d Rdim %d  max|GpuCompBs − apply_bs| = %.3e (NC %.1e CN %.1e)\n",
                    b,
                    L.dim(),
                    Rb.dim(),
                    d,
                    dNC,
                    dCN);
        if (d >= 1e-10 || !std::isfinite(d))
            ++failures;
    }

    if (failures == 0) {
        std::printf("test_compop_gpu: OK\n");
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
