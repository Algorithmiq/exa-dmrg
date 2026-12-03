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

// Gate: non-finite values in the device matvec are named, not passed on. (1) The device Davidson
// stops with a named error when its projected Hamiltonian turns non-finite (a NaN energy would
// otherwise read as "device unavailable" to the sweep). (2) With the nan_check audit on, a
// non-finite operand is reported when the bond's executor is built, and a non-finite σ is traced
// back to its source (here: the input Ψ). Real N2 bond; skips without a device.

#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/heff/comp.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/solver/vector_space.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/util/config.hpp"
#include "test_run.hpp"
#include "test_support.hpp"

using namespace compop;
using Catch::Matchers::ContainsSubstring;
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

template <class F>
std::string thrown(F&& f) {
    try {
        f();
    }
    catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

// The nan_check audit on for its lifetime, the previous configuration back after.
struct NanCheckOn {
    Config saved = compop_cfg();
    NanCheckOn() {
        Config c = saved;
        c.nan_check = 1;
        compop_cfg_set(c);
    }
    ~NanCheckOn() { compop_cfg_set(saved); }
    NanCheckOn(const NanCheckOn&) = delete;
    NanCheckOn& operator=(const NanCheckOn&) = delete;
};

} // namespace

TEST_CASE("non-finite values in the device matvec are named", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("n2_sto3g.fcidump"));
    const int K = fd.norb, b = K / 2;
    const Integrals ints{&fd};
    const DenseMatrix none;
    RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
    for (int p = 1; p <= b - 1; ++p)
        L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), 24);
    RenormBlock R = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
    for (int q = K - 2; q >= b + 2; --q)
        R = cap_block(grow_renorm_left(test_run(), R, q, ints, complement(K, q, K - 1), none), 24);
    CompMatvec fb;
    fb.build(test_run(), build_comp(test_run(), L, b, R, b + 1, ints, fd.nelec, fd.ms2, true, false));
    const MatvecPlan plan = fb.make_device_plan();
    const DotBlockVec diag = fb.diagonal();
    const std::vector<double> pdiag = plan.psi.pack(diag);
    std::vector<double> nanpsi(static_cast<std::size_t>(plan.total_psi), 0.0);
    nanpsi[0] = std::numeric_limits<double>::quiet_NaN();

    SECTION("with the audit off the Davidson names the non-finite projection") {
        GpuExecutor exec(plan);
        std::vector<double> psi = nanpsi;
        const std::string m = thrown([&] {
            DavidsonOptions o;
            o.max_it = 20;
            o.rtol = 1e-8;
            const std::unique_ptr<VectorSpace> space = make_device_space(plan.total_psi, test_run().dist);
            davidson(exec, *space, test_run().dist, o, pdiag.data(), psi.data());
        });
        CHECK_THAT(m, ContainsSubstring("non-finite projected Hamiltonian"));
    }

    SECTION("the audit traces a non-finite sigma to the input") {
        const NanCheckOn audit;
        GpuExecutor exec(plan); // clean operands: the per-bond scan passes
        std::vector<double> sig(static_cast<std::size_t>(plan.total_sig), 0.0);
        const std::string m = thrown([&] { exec.apply_host(nanpsi.data(), sig.data()); });
        CHECK_THAT(m, ContainsSubstring("non-finite σ"));
    }

    SECTION("the audit names a non-finite operand when the executor is built") {
        const NanCheckOn audit;
        // poison one uploaded operand block: the executor's per-bond scan stops at construction
        MatvecPlan bad = plan;
        int victim = -1;
        for (std::size_t i = 0; i < bad.ops.size() && victim < 0; ++i)
            if (i >= bad.op_formed.size() || !bad.op_formed[i])
                victim = static_cast<int>(i);
        REQUIRE(victim >= 0);
        OperandHandle& vo = bad.ops[static_cast<std::size_t>(victim)];
        std::vector<double> poisoned(vo.host, vo.host + vo.size);
        poisoned[poisoned.size() / 2] = std::numeric_limits<double>::infinity();
        vo.host = poisoned.data();
        const std::string m = thrown([&] { GpuExecutor exec(bad); });
        CHECK_THAT(m, ContainsSubstring("non-finite matvec operands"));
    }
}
