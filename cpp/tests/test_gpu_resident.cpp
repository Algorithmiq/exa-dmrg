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

// Gate: gpu_resident_batched_gemm — the VRAM-minimal
// primitive that uploads distinct operand blocks ONCE (single copy each) and runs the batch via
// pointer arrays into the two resident pools (op = read-only operators, res = results re-readable as
// inputs for chained stages), alpha=1, beta/color accumulation. Validates: pointer-SHARING (one op
// block referenced by several GEMMs — no packing), CHAINING (a result fed as the next stage's input),
// beta=1 ACCUMULATION across colors, and the transA path. Compared to a plain-CPU matmul reference.
// Skips itself on a CPU-only build (no CUDA device).
//
// Usage: test_gpu_resident   (no args)

#include <cmath>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "compop/algebra/resident_exec.hpp"
#include "compop/backend/gpu_runtime.hpp" // gpu_available
#include "compop/core/matrix.hpp"
#include "compop/store/residency.hpp"

using namespace compop;

namespace {
DenseMatrix rnd(int r, int c, unsigned long& seed) {
    DenseMatrix M(r, c, 0.0);
    for (int i = 0; i < r * c; ++i) {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        M.data()[i] = static_cast<double>(seed % 20001) / 10000.0 - 1.0;
    }
    return M;
}
double maxdiff(const std::vector<double>& a, const DenseMatrix& b) {
    if (a.size() != b.data().size())
        return 1e9;
    double d = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        d = std::max(d, std::fabs(a[i] - b.data()[i]));
    return d;
}
} // namespace

int main() {
    if (!gpu_available()) {
        std::printf("SKIP: test_cuda_resident (no CUDA device)\n");
        return 0;
    }
    unsigned long seed = 12345u;

    // Operator pool (uploaded once, single copy each): A(3x4), B(4x5), C(5x3), D(3x2).
    const DenseMatrix A = rnd(3, 4, seed), B = rnd(4, 5, seed), C = rnd(5, 3, seed), D = rnd(3, 2, seed);
    const std::vector<const double*> op_data = {A.data().data(), B.data().data(), C.data().data(), D.data().data()};
    const std::vector<int> op_size = {12, 20, 15, 6};
    std::vector<OperandHandle> ops;
    const BlockId blk = issue_block_id('L', 0);
    for (std::size_t i = 0; i < op_data.size(); ++i)
        ops.push_back({op_data[i],
                       op_size[i],
                       false,
                       make_operand_id(make_op_id(blk, Fam::A, kViewPlain, static_cast<int>(i)), 0, 0)});

    // Result pool: res0(3x5), res1(5x5), res2(3x5), res3(4x2).
    const std::vector<int> res_size = {15, 25, 15, 8};

    std::vector<ResidentGemm> gemms;
    // res0 = A·B            (color 0; A,B referenced here AND again below — pointer sharing)
    gemms.push_back({false, false, 3, 5, 4, 0, 0, 0, 1, 0, 0.0, 0});
    // res1 = C·res0         (chaining: B-operand is res0 from the res pool; runs after color 0)
    gemms.push_back({false, false, 5, 5, 3, 0, 2, 1, 0, 1, 0.0, 1});
    // res2 = A·B  then  res2 += A·B   (beta=1 accumulation across colors → res2 = 2·A·B)
    gemms.push_back({false, false, 3, 5, 4, 0, 0, 0, 1, 2, 0.0, 0});
    gemms.push_back({false, false, 3, 5, 4, 0, 0, 0, 1, 2, 1.0, 1});
    // res3 = Aᵀ·D           (transA path: stored A is 3x4, op(A)=Aᵀ is 4x3; m=4,n=2,k=3)
    gemms.push_back({true, false, 4, 2, 3, 0, 0, 0, 3, 3, 0.0, 0});

    std::vector<std::vector<double>> res;
    gpu_resident_batched_gemm(ops, res_size, gemms, res);

    const DenseMatrix AB = matmul(A, B);
    const double d0 = maxdiff(res[0], AB);
    const double d1 = maxdiff(res[1], matmul(C, AB));
    DenseMatrix AB2 = AB;
    for (double& x : AB2.data())
        x *= 2.0;
    const double d2 = maxdiff(res[2], AB2);
    const double d3 = maxdiff(res[3], matmul(transpose(A), D));

    std::printf("res0(A·B)=%.1e res1(C·res0)=%.1e res2(2A·B)=%.1e res3(Aᵀ·D)=%.1e\n", d0, d1, d2, d3);

    // Weighted-reduction path (the projection's R += w·M): out0 = 0.5·res0 + (-2.0)·res2 + 3.0·res3 is
    // ill-typed (different shapes); use shape-matched reductions. out0(3x5) = 0.5·res0 + (-2)·res2;
    // out1(5x5) = 3·res1.  (res2 = 2·A·B, res0 = A·B ⇒ out0 = 0.5·AB − 2·2AB = −3.5·AB.)
    const std::vector<int> out_size = {15, 25};
    std::vector<ResidentRed> reds = {{0, 0, 0.5}, {2, 0, -2.0}, {1, 1, 3.0}};
    std::vector<std::vector<double>> out;
    gpu_resident_batched_gemm(ops, res_size, gemms, out, out_size, reds);
    DenseMatrix exp0 = AB;
    for (double& x : exp0.data())
        x *= -3.5;
    DenseMatrix exp1 = matmul(C, AB);
    for (double& x : exp1.data())
        x *= 3.0;
    const double r0 = maxdiff(out[0], exp0), r1 = maxdiff(out[1], exp1);
    std::printf("red out0(-3.5·AB)=%.1e out1(3·C·AB)=%.1e\n", r0, r1);

    // Shared per-bond context: put A,B,C,D into a GpuBondCtx (resident once) and re-run the
    // SAME batch — the executor must REFERENCE the ctx blocks (not re-upload) and give identical results.
    GpuBondCtx ctx;
    ctx.add(ops);
    std::vector<std::vector<double>> resC, outC;
    gpu_resident_batched_gemm(ops, res_size, gemms, resC, {}, {}, &ctx);
    gpu_resident_batched_gemm(ops, res_size, gemms, outC, out_size, reds, &ctx);
    double cg = 0.0;
    for (std::size_t i = 0; i < res.size(); ++i)
        for (std::size_t e = 0; e < res[i].size(); ++e)
            cg = std::max(cg, std::fabs(res[i][e] - resC[i][e]));
    double cr = std::max(maxdiff(outC[0], exp0), maxdiff(outC[1], exp1));
    std::printf("ctx gemm=%.1e ctx red=%.1e\n", cg, cr);

    // FORM-on-GPU fusion (pre_reds): form res[0] = 2·A via a pre-reduction (op A → res), then a GEMM
    // res[1] = res[0]·B reads the FORMED res[0] — no host round-trip. res[1] must equal 2·A·B.
    const std::vector<int> fres_size = {12, 15}; // res[0]=3x4 (=2A), res[1]=3x5 (=2A·B)
    const std::vector<ResidentGemm> fgemms = {{false, false, 3, 5, 4, 1, 0, 0, 1, 1, 0.0, 0}}; // res[0]·B
    const std::vector<ResidentRed> preds = {{0, 0, 2.0, 0, false, 0, 0}};                      // res[0] += 2·op[A]
    std::vector<std::vector<double>> fout;
    gpu_resident_batched_gemm(ops, fres_size, fgemms, fout, {}, {}, nullptr, preds);
    DenseMatrix AB2f = AB;
    for (double& x : AB2f.data())
        x *= 2.0;
    const double dpre = maxdiff(fout[1], AB2f);
    std::printf("pre_red(res[1]=2A·B)=%.1e\n", dpre);

    // A stub operand (the host holds only the diagonal) that no resident set holds is refused
    // instead of being uploaded past its host buffer.
    std::vector<OperandHandle> sops = ops;
    sops[0].stub = true;
    bool refused = false;
    try {
        std::vector<std::vector<double>> sres;
        gpu_resident_batched_gemm(sops, res_size, gemms, sres);
    }
    catch (const std::exception& ex) {
        refused = std::string(ex.what()).find("stub") != std::string::npos;
    }
    std::printf("stub miss refused=%d\n", refused ? 1 : 0);

    const bool ok = d0 < 1e-10 && d1 < 1e-10 && d2 < 1e-10 && d3 < 1e-10 && r0 < 1e-10 && r1 < 1e-10 && cg < 1e-12
                    && cr < 1e-10 && dpre < 1e-10 && refused;
    std::printf("test_cuda_resident: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
