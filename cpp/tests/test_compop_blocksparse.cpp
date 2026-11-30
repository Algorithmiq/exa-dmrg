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

// Block-sparse operator storage: verify the to_blocksparse / to_dense round-trip is exact on
// real renormalized operators, and report the memory footprint (dense vs block-sparse) on a
// SECTOR-ORDERED basis — the ~d_max/D sparsity that block-sparse storage exploits for large
// systems.
//
// Usage: test_compop_blocksparse <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/store/renorm_block.hpp"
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
    double m = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        m = std::max(m, std::fabs(a.data()[n] - b.data()[n]));
    return m;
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

    // Build a renormalized block {0..b} (lossless grow keeps it exact).
    RenormBlock X = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
    const int b = std::min(3, K - 1);
    for (int p = 1; p <= b; ++p)
        X = grow_renorm(test_run(), X, p, ints, complement(K, 0, p), none);
    const int n = X.dim();

    // Sector-order the basis (permute by quantum number) → contiguous sectors, as the
    // sweep's sector_vecs produces. Operators get the same row+col permutation.
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::stable_sort(perm.begin(), perm.end(), [&](int a, int c) {
        if (X.qn[a].n != X.qn[c].n)
            return X.qn[a].n < X.qn[c].n;
        return X.qn[a].two_sz < X.qn[c].two_sz;
    });
    std::vector<SZ> sq(n);
    for (int i = 0; i < n; ++i)
        sq[i] = X.qn[perm[i]];
    const std::vector<SecRange> secs = sector_ranges(sq);

    auto permute = [&](const DenseMatrix& O) {
        DenseMatrix R(n, n, 0.0);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                R(i, j) = O(perm[i], perm[j]);
        return R;
    };
    int fails = 0;
    std::size_t dense_tot = 0, bs_tot = 0;
    auto check = [&](const char* name, const DenseMatrix& Odense, const OpSymSet& allowed) {
        const DenseMatrix O = permute(Odense);
        const BlockSparseOp bs = to_blocksparse(u1, O, secs, secs, allowed);
        const DenseMatrix O2 = bs.to_dense(secs, n, secs, n);
        const double d = maxdiff(O, O2);
        dense_tot += static_cast<std::size_t>(n) * n;
        bs_tot += bs.elems();
        std::printf("  %-5s dim=%d sectors=%d blocks=%d elems=%zu/%d (%.0f%%) roundtrip=%.1e\n",
                    name,
                    n,
                    (int)secs.size(),
                    bs.nblocks(),
                    bs.elems(),
                    n * n,
                    100.0 * bs.elems() / (n * (double)n),
                    d);
        if (d > 1e-13)
            ++fails;
    };
    // Symmetry of an operator family stored by key (its spins).
    auto dq4 = [](OpKind k, const std::array<int, 4>& key) { return op_sym(u1, k, key[2], key[3]); };

    std::printf("block {0..%d}:\n", b);
    check("H", X.Hd(), op_sym(u1, OpKind::H, 0, 0));
    check("cre", X.cred(0, 0), {OpSym{+1, +1}}); // a†_↑ adds (N=+1, 2Sz=+1)
    if (!X.A.empty())
        check("A", X.A.at(X.A.m.begin()->first), dq4(OpKind::A, X.A.m.begin()->first));
    if (!X.B.empty())
        check("B", X.B.at(X.B.m.begin()->first), dq4(OpKind::B, X.B.m.begin()->first));
    if (!X.P.empty())
        check("P", X.P.at(X.P.m.begin()->first), dq4(OpKind::P, X.P.m.begin()->first));
    if (!X.Q.empty())
        check("Q", X.Q.at(X.Q.m.begin()->first), dq4(OpKind::Q, X.Q.m.begin()->first));
    if (!X.S.empty()) {
        const auto sk = X.S.m.begin()->first;
        check("S", X.S.at(sk), op_sym(u1, OpKind::S, sk[1], 0));
    }

    // Block-sparse arithmetic (bs_matmul / bs_transpose / bs_axpy / bs_diag) vs dense.
    {
        const DenseMatrix H = permute(X.Hd());
        const BlockSparseOp Hs = to_blocksparse(u1, H, secs, secs, op_sym(u1, OpKind::H, 0, 0));
        const double dmm = maxdiff(bs_matmul(Hs, Hs).to_dense(secs, n, secs, n), matmul(H, H));
        const DenseMatrix cre = permute(X.cred(0, 0));
        const BlockSparseOp cs = to_blocksparse(u1, cre, secs, secs, {OpSym{+1, +1}});
        DenseMatrix creT(n, n, 0.0);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                creT(j, i) = cre(i, j);
        const double dtr = maxdiff(bs_transpose(cs).to_dense(secs, n, secs, n), creT);
        BlockSparseOp ax = Hs;
        bs_axpy(ax, Hs, 2.0); // 3·H
        DenseMatrix H3 = H;
        for (double& x : H3.data())
            x *= 3.0;
        const double dax = maxdiff(ax.to_dense(secs, n, secs, n), H3);
        // bs_diag(parity)·H == row-parity-scaled H
        std::vector<double> par(n);
        for (int i = 0; i < n; ++i)
            par[i] = (sq[i].n & 1) ? -1.0 : 1.0;
        DenseMatrix PH = H;
        for (int r = 0; r < n; ++r)
            if (sq[r].n & 1)
                for (int c = 0; c < n; ++c)
                    PH(r, c) = -PH(r, c);
        const double dpd = maxdiff(bs_matmul(bs_diag(par, secs), Hs).to_dense(secs, n, secs, n), PH);
        // bs_diag_mul_{left,right}: parity row/col scaling MUST be BIT-IDENTICAL to bs_matmul with the
        // diagonal PX (the construction relies on this exact equality to drop the wasted PX-GEMMs).
        const BlockSparseOp PX = bs_diag(par, secs);
        const double dmr =
            maxdiff(bs_diag_mul_right(cs, PX).to_dense(secs, n, secs, n), bs_matmul(cs, PX).to_dense(secs, n, secs, n));
        const double dml =
            maxdiff(bs_diag_mul_left(PX, cs).to_dense(secs, n, secs, n), bs_matmul(PX, cs).to_dense(secs, n, secs, n));
        std::printf("  bs-arith: matmul=%.1e transpose=%.1e axpy=%.1e diag=%.1e diagmulR=%.1e diagmulL=%.1e\n",
                    dmm,
                    dtr,
                    dax,
                    dpd,
                    dmr,
                    dml);
        if (dmm > 1e-12 || dtr > 1e-12 || dax > 1e-12 || dpd > 1e-12 || dmr != 0.0 || dml != 0.0)
            ++fails;
    }

    std::printf("block-sparse storage: %zu / %zu doubles = %.0f%% of dense (%.1fx saving)\n",
                bs_tot,
                dense_tot,
                100.0 * bs_tot / dense_tot,
                bs_tot ? (double)dense_tot / bs_tot : 0.0);
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
