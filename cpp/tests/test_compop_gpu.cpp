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

// Gate: the device-resident block-sparse executor GpuExecutor reproduces the CPU block-sparse complementary-operator
// matvec apply_bs to FP64 roundoff (<1e-10) on real renormalized bonds, including
// multi-chunk / multi-Δq Q (the colored beta=1 accumulation + atomicAdd reduction must be correct).
// Skips itself cleanly when no CUDA device is present, so CPU-only / cloud-without-GPU runs stay green.
//
// Usage: test_compop_gpu <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "compop/backend/gpu_runtime.hpp" // gpu_available()
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/heff/comp.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/store/residency.hpp"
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
    return truncate_block(u1, blk, C);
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
    const RenormBlock SS = grow_renorm(test_run(), Lb, c1, ints, complement(K, 0, c1), none);
    const RenormBlock EE = grow_renorm_left(test_run(), Rb, c2, ints, complement(K, c2, K - 1), none);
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
    CompMatvec fb;
    fb.build(test_run(), build_comp(test_run(), Lb, c1, Rb, c2, ints, nel, sz, sys_normal, /*comp_shell=*/false));
    const SZ target{nel, sz};
    const DotBlockVec psi = DotBlockVec::from_dense(u1, Psi, fb.h.sysSecs, fb.h.envSecs, target);
    const DotBlockVec refbs = fb.apply_bs(psi);
    const DenseMatrix ref = refbs.to_dense(u1, 4 * fb.ML, 4 * fb.MR);

    // Path 1 (materialized + device-formed, the 3b-2 default): GpuExecutor forms the comp-ops in d_op; the
    // host-materialized comp-op data is present but unused (formed blocks are not uploaded).
    const MatvecPlan plan = fb.make_device_plan();
    std::vector<double> ppsi = plan.psi.pack(psi), psig(plan.total_sig, 0.0);
    GpuExecutor gfb(plan);
    gfb.apply_host(ppsi.data(), psig.data());
    const double d_up = maxdiff(plan.psi.unpack(psig).to_dense(u1, 4 * fb.ML, 4 * fb.MR), ref);

    // A ctx holding ALL operand blocks → GpuExecutor REFERENCES them (uploads nothing to d_op) — must
    // reproduce the upload path (same device bytes). Validates the device-resident-operator path.
    // The derived operands (formed for this bond) have no id of their own; they get one for the test.
    MatvecPlan nplan = plan;
    for (std::size_t i = 0; i < nplan.ops.size(); ++i)
        if (!nplan.ops[i].id.named())
            nplan.ops[i].id = make_operand_id(make_op_id(local_block_id('T', -1),
                                                         Fam::H,
                                                         kViewPlain,
                                                         static_cast<int>(i / 30000),
                                                         static_cast<int>(i % 30000)),
                                              0,
                                              0);
    GpuBondCtx ctx;
    ctx.add(nplan.ops);
    ctx.ensure_uploaded();
    std::vector<double> psig2(nplan.total_sig, 0.0);
    GpuExecutor gfb_ctx(nplan, &ctx);
    gfb_ctx.apply_host(ppsi.data(), psig2.data());
    const double d_ctx = maxdiff(plan.psi.unpack(psig2).to_dense(u1, 4 * fb.ML, 4 * fb.MR), ref);

    // Path 2 (STEP-3: comp_shell=true): build_comp builds the comp-op facs as ZERO SHELLS (no host bs_axpy);
    // GpuExecutor forms their values in d_op from the recipe. Structure is identical to the materialized build,
    // so σ must match the materialized oracle bit-for-bit (up to FP roundoff). This is what gates the
    // build_comp-CPU / fh-RAM win: the shelled comp-op data is NEVER computed on the host.
    CompMatvec fbS;
    fbS.build(test_run(), build_comp(test_run(), Lb, c1, Rb, c2, ints, nel, sz, sys_normal, /*comp_shell=*/true));
    const MatvecPlan planS = fbS.make_device_plan();
    std::vector<double> ppsiS = planS.psi.pack(psi), psigS(planS.total_sig, 0.0);
    GpuExecutor gfbS(planS);
    gfbS.apply_host(ppsiS.data(), psigS.data());
    const double d_shell = maxdiff(planS.psi.unpack(psigS).to_dense(u1, 4 * fbS.ML, 4 * fbS.MR), ref);

    // The shell keeps the operator M-diagonal, so the block-sparse Davidson preconditioner (CompMatvec::diagonal,
    // used in the GPU solve path) must be identical to the materialized build. Guards CompMatvec::diagonal, which the
    // matvec comparison above does not exercise.
    const double d_diag =
        maxdiff(fbS.diagonal().to_dense(u1, 4 * fbS.ML, 4 * fbS.MR), fb.diagonal().to_dense(u1, 4 * fb.ML, 4 * fb.MR));

    return std::max({d_up, d_ctx, d_shell, d_diag});
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    if (!gpu_available()) {
        std::printf("SKIP: test_compop_gpu (no CUDA device)\n");
        return 0;
    }
    // Single-thread BLAS so the CPU CompMatvec reference is deterministic (matrix.hpp contract).
    setenv("OMP_NUM_THREADS", "1", 1);
    setenv("MKL_NUM_THREADS", "1", 1);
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

        // Both 2-index decompositions (sys_normal true = NC: comp-P/Q on env; false = CN: comp-P/Q on sys)
        // yield the same H → same σ, and exercise the env- vs sys-side comp-P/Q device forming respectively.
        const double dNC = gpu_diff(K, L, b, Rb, b + 1, ints, fd.nelec, fd.ms2, 12345u + b, /*sys_normal=*/true);
        const double dCN = gpu_diff(K, L, b, Rb, b + 1, ints, fd.nelec, fd.ms2, 12345u + b, /*sys_normal=*/false);
        const double d = std::max(dNC, dCN);
        std::printf("bond %d: Ldim %d Rdim %d  max|GpuExecutor − apply_bs| = %.3e (NC %.1e CN %.1e)\n",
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
