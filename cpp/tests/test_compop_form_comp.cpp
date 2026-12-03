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

// Gate: the complementary-operator FORMING form_comp_P / form_comp_Q (P,Q as a linear combination
// of the stored normal A,B blocks — complementary-operator Eqs 22-24, "formed on the fly to reduce
// memory cost") reproduces the recursion-grown X.P / X.Q for every external pair and every bond of
// N2/STO-3G, on BOTH the rightward-grown system block and the leftward-grown environment block.
// This is the correctness gate for forming P,Q from A,B instead of storing them. The host forming
// runs on every build; the GPU W·Astack forming skips without a CUDA device (its device grow
// counterpart is gated in test_compop_gpu_renorm).

#include <algorithm>
#include <cmath>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "compop/algebra/dotblocks.hpp"
#include "compop/backend/gpu_runtime.hpp" // gpu_available()
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_run.hpp"
#include "test_support.hpp"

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
// Largest |a - b| over an OpStore's blocks (via at()). -1 on key-set mismatch (structural failure).
template <class Store>
double cmp_store(const Store& a, const Store& b) {
    if (a.m.size() != b.m.size())
        return -1.0;
    double d = 0.0;
    for (const auto& kv : a.m) {
        if (!b.m.count(kv.first))
            return -1.0;
        d = std::max(d, maxdiff(a.at(kv.first), b.at(kv.first)));
    }
    return d;
}

// The blocks of every bond b of N2/STO-3G, capped at 24 states: the system block L = {0..b} with its
// externals {b+1..K-1}, and the environment block R = {b..K-1} with its externals {0..b-1}.
template <class F>
void each_bond(F&& check) {
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("n2_sto3g.fcidump"));
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    const int Mmax = 24;
    for (int b = 1; b <= K - 2; ++b) {
        RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b; ++p)
            L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), Mmax);
        RenormBlock R = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= b; --q)
            R = cap_block(grow_renorm_left(test_run(), R, q, ints, complement(K, q, K - 1), none), Mmax);
        CAPTURE(b);
        check(ints, L, complement(K, 0, b), R, complement(K, b, K - 1));
    }
}

// A formed store against the grown one: the same keys, and every block within 1e-10.
void check_formed(double d) {
    CAPTURE(d);
    CHECK((d >= 0.0 && d < 1e-10));
}

} // namespace

TEST_CASE("the host forming of P and Q reproduces the grown P and Q on both sides") {
    each_bond([](const Integrals& ints,
                 const RenormBlock& L,
                 const std::vector<int>& extL,
                 const RenormBlock& R,
                 const std::vector<int>& extR) {
        check_formed(cmp_store(form_comp_P(test_run(), L, ints, extL), L.P));
        check_formed(cmp_store(form_comp_Q(test_run(), L, ints, extL), L.Q));
        check_formed(cmp_store(form_comp_P(test_run(), R, ints, extR), R.P));
        check_formed(cmp_store(form_comp_Q(test_run(), R, ints, extR), R.Q));
        // the host sweep's forming (the device groups as host GEMMs)
        check_formed(cmp_store(form_comp_P_host(test_run(), L, ints, extL), L.P));
        check_formed(cmp_store(form_comp_Q_host(test_run(), L, ints, extL), L.Q));
        check_formed(cmp_store(form_comp_P_host(test_run(), R, ints, extR), R.P));
        check_formed(cmp_store(form_comp_Q_host(test_run(), R, ints, extR), R.Q));
    });
}

TEST_CASE("the GPU forming of P and Q reproduces the grown P and Q on both sides", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    each_bond([](const Integrals& ints,
                 const RenormBlock& L,
                 const std::vector<int>& extL,
                 const RenormBlock& R,
                 const std::vector<int>& extR) {
        check_formed(cmp_store(form_comp_P_gpu(test_run(), L, ints, extL), L.P));
        check_formed(cmp_store(form_comp_Q_gpu(test_run(), L, ints, extL), L.Q));
        check_formed(cmp_store(form_comp_P_gpu(test_run(), R, ints, extR), R.P));
        check_formed(cmp_store(form_comp_Q_gpu(test_run(), R, ints, extR), R.Q));
    });
}
