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

// Gate: the block-sparse matvec CompMatvec::apply_bs
// (DotBlockVec → DotBlockVec, no dense M_L×M_R intermediates) reproduces the dense CompMatvec
// ::apply bit-for-bit (up to summation-order roundoff) on real renormalized bonds of N2/STO-3G and
// H4/STO-3G, including the truncated / multi-Δq case. This is the core of the complementary-operator
// "dense intermediates are never formed" guarantee; the dense apply is the oracle.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "compop/core/blockvec.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/heff/comp.hpp"
#include "compop/store/renorm_block.hpp"
#include "heff_dense_oracle.hpp" // apply_heff_dense (dense reference oracle)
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
    double d = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
    return d;
}
// Dense diagonal of H_eff (the Davidson-preconditioner reference): only the N-conserving terms of
// apply_heff_dense are diagonal — H^L⊗1, 1⊗H^R, and the B·Q 2-index family (a†/A/P/S change N).
DenseMatrix heff_diagonal(const RenormBlock& L, const RenormBlock& R) {
    DenseMatrix d(L.dim(), R.dim(), 0.0);
    const DenseMatrix HL = L.Hd(), HR = R.Hd();
    for (int l = 0; l < L.dim(); ++l)
        for (int r = 0; r < R.dim(); ++r)
            d(l, r) = HL(l, l) + HR(r, r);
    for (int i : L.e.orbs)
        for (int j : L.e.orbs)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    // Base-only store: the (j,i) partner has the SAME diagonal
                    // (transposes share the diagonal) → ×2 off-diagonal-μ, ×1 diagonal.
                    const int mi = i * 2 + s, mj = j * 2 + t;
                    if (mi > mj)
                        continue;
                    const double w = mi < mj ? 2.0 : 1.0;
                    const DenseMatrix B = L.B.at({i, j, s, t}), Q = R.Q.at({i, j, s, t});
                    for (int l = 0; l < L.dim(); ++l)
                        for (int r = 0; r < R.dim(); ++r)
                            d(l, r) += w * B(l, l) * Q(r, r);
                }
    return d;
}
std::vector<int> orbs_complement(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi)
            v.push_back(o);
    return v;
}

// The largest deviations of the block-sparse paths from their dense references.
struct Deviations {
    double matvec, rho_sys, rho_env, diag, plan;
};

Deviations bs_diff(int K,
                   const RenormBlock& Lb,
                   int c1,
                   const RenormBlock& Rb,
                   int c2,
                   const Integrals& ints,
                   int nel,
                   int sz,
                   unsigned long seed) {
    CompMatvec fb;
    fb.build(test_run(), build_comp(test_run(), Lb, c1, Rb, c2, ints, nel, sz));
    const int nr = 4 * fb.ML, nc = 4 * fb.MR;
    const std::vector<SZ>& qsys = fb.h.sys.qn;
    const std::vector<SZ>& qenv = fb.h.env.qn;
    const SZ target{nel, sz};
    // Lossless superblocks SS = L⊗c1, EE = c2⊗R: in this basis (l*4+c1, c2*MR+r) the dense reference
    // apply_heff_dense(SS, EE, ·) is bit-identical to the four-operator matvec, so it is the oracle.
    const DenseMatrix none;
    const RenormBlock SS = grow_renorm(test_run(), Lb, c1, ints, orbs_complement(K, 0, c1), none);
    const RenormBlock EE = grow_renorm_left(test_run(), Rb, c2, ints, orbs_complement(K, c2, K - 1), none);

    auto rnd = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return static_cast<double>(seed % 20001) / 10000.0 - 1.0;
    };
    DenseMatrix Psi(nr, nc, 0.0);
    for (int a = 0; a < nr; ++a)
        for (int b = 0; b < nc; ++b)
            if (qsys[a] + qenv[b] == target)
                Psi(a, b) = rnd();

    const DenseMatrix ref = apply_heff_dense(SS, EE, Psi); // dense reference oracle
    const DotBlockVec psi = DotBlockVec::from_dense(u1, Psi, fb.h.sysSecs, fb.h.envSecs, target);
    const DotBlockVec sig = fb.apply_bs(psi); // block-sparse matvec
    const double dmv = maxdiff(sig.to_dense(u1, nr, nc), ref);
    // C2.1: block-sparse density matrices == dense Ψ Ψᵀ / Ψᵀ Ψ.
    const double drs = maxdiff(density_sys(u1, psi, fb.ML, fb.MR), matmul(Psi, transpose(Psi)));
    const double dre = maxdiff(density_env(u1, psi, fb.ML, fb.MR), matmul(transpose(Psi), Psi));
    // Block-sparse Davidson preconditioner diagonal == from_dense(dense diagonal reference).
    const DotBlockVec dvd = fb.diagonal();
    const DotBlockVec dvdRef = DotBlockVec::from_dense(u1, heff_diagonal(SS, EE), fb.h.sysSecs, fb.h.envSecs, target);
    const double ddiag = maxdiff(dvd.to_dense(u1, nr, nc), dvdRef.to_dense(u1, nr, nc));
    // Block-sparse GPU plan replayed on the CPU == apply_bs (validates the static GEMM list).
    const MatvecPlan plan = fb.make_device_plan();
    const DotBlockVec sigp = fb.apply_bs_via_plan(plan, psi);
    const double dplan = maxdiff(sigp.to_dense(u1, nr, nc), sig.to_dense(u1, nr, nc));
    return {dmv, drs, dre, ddiag, dplan};
}
} // namespace

TEST_CASE("the block-sparse matvec reproduces the dense oracle at every bond") {
    // Single-thread BLAS: the dense reference (batched beta=1) needs it (matrix.hpp).
    setenv("OMP_NUM_THREADS", "1", 1);
    setenv("MKL_NUM_THREADS", "1", 1);
    const std::string fixture = GENERATE("n2_sto3g.fcidump", "h4_sto3g.fcidump");
    CAPTURE(fixture);
    const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file(fixture));
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    const int Mmax = 24;

    for (int b = 1; b <= K - 3; ++b) {
        RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b - 1; ++p)
            L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), Mmax);
        RenormBlock Rb = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= b + 2; --q)
            Rb = cap_block(grow_renorm_left(test_run(), Rb, q, ints, complement(K, q, K - 1), none), Mmax);

        CAPTURE(b);
        const Deviations d = bs_diff(K, L, b, Rb, b + 1, ints, fd.nelec, fd.ms2, 31337u + b);
        CHECK(d.matvec < 1e-11);
        CHECK(d.rho_sys < 1e-11);
        CHECK(d.rho_env < 1e-11);
        CHECK(d.diag < 1e-11);
        CHECK(d.plan < 1e-11);
    }
}
