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

// gpu_resident_batched_gemm, the VRAM-minimal primitive that uploads distinct operand blocks ONCE
// (single copy each) and runs the batch via pointer arrays into the two resident pools (op =
// read-only operators, res = results re-readable as inputs for chained stages), alpha=1, beta/color
// accumulation. Checks pointer-SHARING (one op block referenced by several GEMMs, no packing),
// CHAINING (a result fed as the next stage's input), beta=1 ACCUMULATION across colors, and the
// transA path, against a plain-CPU matmul reference. Skips without a CUDA device.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "compop/algebra/resident_exec.hpp"
#include "compop/backend/gpu_runtime.hpp" // gpu_available
#include "compop/core/matrix.hpp"
#include "compop/store/residency.hpp"
#include "test_support.hpp"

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
DenseMatrix scaled(DenseMatrix m, double f) {
    for (double& x : m.data())
        x *= f;
    return m;
}

// The operator pool (uploaded once, single copy each): A(3x4), B(4x5), C(5x3), D(3x2), and a batch
// over it into the result pool res0(3x5), res1(5x5), res2(3x5), res3(4x2).
struct Batch {
    unsigned long seed = 12345u;
    DenseMatrix A = rnd(3, 4, seed), B = rnd(4, 5, seed), C = rnd(5, 3, seed), D = rnd(3, 2, seed);
    std::vector<OperandHandle> ops;
    std::vector<int> res_size = {15, 25, 15, 8};
    std::vector<ResidentGemm> gemms;
    // shape-matched weighted reductions (the projection's R += w·M): out0(3x5) = 0.5·res0 + (-2)·res2
    // and out1(5x5) = 3·res1. As res2 = 2·A·B and res0 = A·B, out0 = 0.5·AB - 2·2AB = -3.5·AB.
    std::vector<int> out_size = {15, 25};
    std::vector<ResidentRed> reds = {{0, 0, 0.5}, {2, 0, -2.0}, {1, 1, 3.0}};

    Batch() {
        const std::vector<const double*> op_data = {A.data().data(), B.data().data(), C.data().data(), D.data().data()};
        const std::vector<int> op_size = {12, 20, 15, 6};
        const BlockId blk = issue_block_id('L', 0);
        for (std::size_t i = 0; i < op_data.size(); ++i)
            ops.push_back({op_data[i],
                           op_size[i],
                           false,
                           make_operand_id(make_op_id(blk, Fam::A, kViewPlain, static_cast<int>(i)), 0, 0)});
        // res0 = A·B            (color 0; A,B referenced here AND again below: pointer sharing)
        gemms.push_back({false, false, 3, 5, 4, 0, 0, 0, 1, 0, 0.0, 0});
        // res1 = C·res0         (chaining: B-operand is res0 from the res pool; runs after color 0)
        gemms.push_back({false, false, 5, 5, 3, 0, 2, 1, 0, 1, 0.0, 1});
        // res2 = A·B  then  res2 += A·B   (beta=1 accumulation across colors: res2 = 2·A·B)
        gemms.push_back({false, false, 3, 5, 4, 0, 0, 0, 1, 2, 0.0, 0});
        gemms.push_back({false, false, 3, 5, 4, 0, 0, 0, 1, 2, 1.0, 1});
        // res3 = Aᵀ·D           (transA path: stored A is 3x4, op(A)=Aᵀ is 4x3; m=4,n=2,k=3)
        gemms.push_back({true, false, 4, 2, 3, 0, 0, 0, 3, 3, 0.0, 0});
    }
    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;
};
} // namespace

TEST_CASE("the resident GEMMs share and chain and accumulate like the host products", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    const Batch t;
    std::vector<std::vector<double>> res;
    gpu_resident_batched_gemm(t.ops, t.res_size, t.gemms, res);
    REQUIRE(res.size() == 4);
    const DenseMatrix AB = matmul(t.A, t.B);
    CHECK(maxdiff(res[0], AB) < 1e-10);                          // A·B
    CHECK(maxdiff(res[1], matmul(t.C, AB)) < 1e-10);             // C·res0
    CHECK(maxdiff(res[2], scaled(AB, 2.0)) < 1e-10);             // 2·A·B
    CHECK(maxdiff(res[3], matmul(transpose(t.A), t.D)) < 1e-10); // Aᵀ·D
}

TEST_CASE("the weighted reductions of resident results match the host", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    const Batch t;
    std::vector<std::vector<double>> out;
    gpu_resident_batched_gemm(t.ops, t.res_size, t.gemms, out, t.out_size, t.reds);
    REQUIRE(out.size() == 2);
    const DenseMatrix AB = matmul(t.A, t.B);
    CHECK(maxdiff(out[0], scaled(AB, -3.5)) < 1e-10);
    CHECK(maxdiff(out[1], scaled(matmul(t.C, AB), 3.0)) < 1e-10);
}

// A shared per-bond context holds A,B,C,D once: the executor must REFERENCE the context's blocks
// (not re-upload) and give the same results.
TEST_CASE("the batch on the blocks of a bond context gives the same results", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    const Batch t;
    std::vector<std::vector<double>> res;
    gpu_resident_batched_gemm(t.ops, t.res_size, t.gemms, res);
    GpuBondCtx ctx;
    ctx.add(t.ops);
    std::vector<std::vector<double>> resC, outC;
    gpu_resident_batched_gemm(t.ops, t.res_size, t.gemms, resC, {}, {}, &ctx);
    gpu_resident_batched_gemm(t.ops, t.res_size, t.gemms, outC, t.out_size, t.reds, &ctx);
    REQUIRE(resC.size() == res.size());
    REQUIRE(outC.size() == 2);
    double cg = 0.0;
    for (std::size_t i = 0; i < res.size(); ++i) {
        REQUIRE(resC[i].size() == res[i].size());
        for (std::size_t e = 0; e < res[i].size(); ++e)
            cg = std::max(cg, std::fabs(res[i][e] - resC[i][e]));
    }
    CHECK(cg < 1e-12);
    const DenseMatrix AB = matmul(t.A, t.B);
    CHECK(std::max(maxdiff(outC[0], scaled(AB, -3.5)), maxdiff(outC[1], scaled(matmul(t.C, AB), 3.0))) < 1e-10);
}

// FORM-on-GPU fusion (pre_reds): res[0] = 2·A formed by a pre-reduction (op A into res), then the
// GEMM res[1] = res[0]·B reads the FORMED res[0], with no host round-trip.
TEST_CASE("a pre-reduction forms the operand of the next GEMM on the device", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    const Batch t;
    const std::vector<int> fres_size = {12, 15}; // res[0]=3x4 (=2A), res[1]=3x5 (=2A·B)
    const std::vector<ResidentGemm> fgemms = {{false, false, 3, 5, 4, 1, 0, 0, 1, 1, 0.0, 0}}; // res[0]·B
    const std::vector<ResidentRed> preds = {{0, 0, 2.0, 0, false, 0, 0}};                      // res[0] += 2·op[A]
    std::vector<std::vector<double>> fout;
    gpu_resident_batched_gemm(t.ops, fres_size, fgemms, fout, {}, {}, nullptr, preds);
    REQUIRE(fout.size() == 2);
    CHECK(maxdiff(fout[1], scaled(matmul(t.A, t.B), 2.0)) < 1e-10);
}

// A stub operand (the host holds only the diagonal) is refused instead of being uploaded past its
// host buffer.
TEST_CASE("a stub operand that no resident set holds is refused", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    const Batch t;
    std::vector<OperandHandle> sops = t.ops;
    sops[0].stub = true;
    std::vector<std::vector<double>> sres;
    CHECK_THROWS_WITH(gpu_resident_batched_gemm(sops, t.res_size, t.gemms, sres),
                      Catch::Matchers::ContainsSubstring("stub"));
}
