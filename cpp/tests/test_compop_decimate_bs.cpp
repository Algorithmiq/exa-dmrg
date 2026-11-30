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

// Gate: the block-sparse decimation decimate_sys_bs /
// decimate_env_bs — ρ built and diagonalized PER SECTOR straight from the DotBlockVec, kept
// eigenvectors assembled directly into the BlockC dot-slices (no dense 4M×4M ρ, no dense
// 4M×M_kept C) — reproduces the dense path blockc_from_dense(sector_vecs(density_sys/env(ψ)))
// BIT-FOR-BIT. Same per-sector eigh, same keep/sort rule → identical truncation matrix.
// The state-block form decimates one root of weight 1 bit-identically to the one-state call, two
// copies of a root at weights 1/2 to the same isometry, and two roots to the isometry of their
// averaged density.
//
// Usage: test_compop_decimate_bs <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "compop/core/blockvec.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/state_block.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/heff/comp.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/sweep/driver.hpp" // sector_vecs (dense reference)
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
// Reference: dense decimation (forms dense ρ then dense C).
BlockC ref_sys(const DotBlockVec& psi, int ML, int MR, const std::vector<SZ>& qn, int M) {
    return blockc_from_dense(sector_vecs(density_sys(u1, psi, ML, MR), qn, M, false), qn, ML, true);
}
BlockC ref_env(const DotBlockVec& psi, int ML, int MR, const std::vector<SZ>& qn, int M) {
    return blockc_from_dense(sector_vecs(density_env(u1, psi, ML, MR), qn, M, false), qn, MR, false);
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
        RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b - 1; ++p)
            L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), Mmax);
        RenormBlock Rb = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= b + 2; --q)
            Rb = cap_block(grow_renorm_left(test_run(), Rb, q, ints, complement(K, q, K - 1), none), Mmax);

        const CompH fh = build_comp(test_run(), L, b, Rb, b + 1, ints, fd.nelec, fd.ms2);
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
        const DotBlockVec psi = DotBlockVec::from_dense(u1, Psi, Lsecs, Rsecs, target);

        const BlockC rs = ref_sys(psi, fh.ML, fh.MR, fh.sys.qn, Mkeep);
        const BlockC bs = decimate_sys_bs(test_run(), psi, Lsecs, Mkeep);
        const double dsys = (rs.keptDim == bs.keptDim) ? maxdiff(rs.to_dense(), bs.to_dense()) : 1e9;

        const BlockC re = ref_env(psi, fh.ML, fh.MR, fh.env.qn, Mkeep);
        const BlockC be = decimate_env_bs(test_run(), psi, Rsecs, Mkeep);
        const double denv = (re.keptDim == be.keptDim) ? maxdiff(re.to_dense(), be.to_dense()) : 1e9;

        // Roots: one of weight 1 (bitwise), two copies at 1/2 each (the same density up to
        // roundoff), and two different roots against the dense density ½(ρ_a + ρ_b).
        double droots = 0.0;
        {
            const StateBlock one = StateBlock::single(psi);
            const BlockC s1 = decimate_sys_bs(test_run(), one, Lsecs, Mkeep);
            const BlockC e1 = decimate_env_bs(test_run(), one, Rsecs, Mkeep);
            if (s1.keptDim != bs.keptDim || e1.keptDim != be.keptDim || maxdiff(s1.to_dense(), bs.to_dense()) != 0.0
                || maxdiff(e1.to_dense(), be.to_dense()) != 0.0)
                droots = 1e9;
            // Only states of clearly nonzero weight, at most 6: the null space of a rank-deficient
            // density has no preferred vectors, while the largest weights of a random state are well
            // apart, so the kept vectors are fixed up to their signs.
            const auto kept = [](const DenseMatrix& rho) {
                std::vector<double> w;
                DenseMatrix V;
                eigh(rho, w, &V);
                const double mx = w.empty() ? 0.0 : *std::max_element(w.begin(), w.end());
                const int n = static_cast<int>(
                    std::count_if(w.begin(), w.end(), [&](double x) { return mx > 0.0 && x > 1e-10 * mx; }));
                return std::clamp(n, 1, 6);
            };
            const int Ms = kept(density_sys(u1, psi, fh.ML, fh.MR)), Me = kept(density_env(u1, psi, fh.ML, fh.MR));
            StateBlock two = one;
            two.roots.push_back(psi);
            two.weights = {0.5, 0.5};
            const BlockC s2 = decimate_sys_bs(test_run(), two, Lsecs, Ms);
            const BlockC e2 = decimate_env_bs(test_run(), two, Rsecs, Me);
            const auto abs_diff = [](const BlockC& x, const BlockC& y) {
                if (x.keptDim != y.keptDim)
                    return 1e9;
                // eigenvectors are fixed up to a sign per column
                const DenseMatrix a = x.to_dense(), c = y.to_dense();
                double d = 0.0;
                for (int j = 0; j < a.cols(); ++j) {
                    double sp = 0.0, sm = 0.0;
                    for (int i = 0; i < a.rows(); ++i) {
                        sp = std::max(sp, std::fabs(a(i, j) - c(i, j)));
                        sm = std::max(sm, std::fabs(a(i, j) + c(i, j)));
                    }
                    d = std::max(d, std::min(sp, sm));
                }
                return d;
            };
            droots = std::max(droots,
                              std::max(abs_diff(s2, decimate_sys_bs(test_run(), psi, Lsecs, Ms)),
                                       abs_diff(e2, decimate_env_bs(test_run(), psi, Rsecs, Me))));
            // a second root: the dense reference of the averaged density
            DenseMatrix Psi2(fourML, fourMR, 0.0);
            for (int i = 0; i < fourML; ++i)
                for (int j = 0; j < fourMR; ++j)
                    Psi2(i, j) = rnd();
            const DotBlockVec psi2 = DotBlockVec::from_dense(u1, Psi2, Lsecs, Rsecs, target);
            StateBlock ab = one;
            ab.roots.push_back(psi2);
            ab.weights = {0.25, 0.75};
            const DenseMatrix ra = density_sys(u1, psi, fh.ML, fh.MR), rb = density_sys(u1, psi2, fh.ML, fh.MR);
            DenseMatrix rho(ra.rows(), ra.cols(), 0.0);
            for (int i = 0; i < ra.rows(); ++i)
                for (int j = 0; j < ra.cols(); ++j)
                    rho(i, j) = 0.25 * ra(i, j) + 0.75 * rb(i, j);
            const int Mab = kept(rho);
            const BlockC ref2 =
                blockc_from_dense(sector_vecs(rho, fh.sys.qn, Mab, /*lowest=*/false), fh.sys.qn, fh.ML, true);
            droots = std::max(droots, abs_diff(decimate_sys_bs(test_run(), ab, Lsecs, Mab), ref2));
        }

        std::printf("bond %d: roots diff=%.1e\n", b, droots);
        if (droots > 1e-10)
            ++failures;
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
