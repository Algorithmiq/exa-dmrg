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

// Block-sparse operator storage: the to_blocksparse / to_dense round-trip is exact on real
// renormalized operators of a SECTOR-ORDERED basis (the ~d_max/D sparsity that block-sparse storage
// exploits for large systems), and the block-sparse arithmetic matches the dense one.

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "compop/core/blocksparse.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_run.hpp"
#include "test_support.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& u1 = symmetry_rules(SymMode::U1);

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

// A renormalized block {0..b} of H4/STO-3G (lossless grow keeps it exact) on a sector-ordered basis.
struct SortedBlock {
    RenormBlock X;
    int n = 0;
    std::vector<int> perm;
    std::vector<SZ> sq;
    std::vector<SecRange> secs;

    // O with the rows and columns in sector order
    DenseMatrix permute(const DenseMatrix& O) const {
        DenseMatrix R(n, n, 0.0);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                R(i, j) = O(perm[i], perm[j]);
        return R;
    }
};

const SortedBlock& sorted_block() {
    static const SortedBlock sb = [] {
        const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("h4_sto3g.fcidump"));
        const int K = fd.norb;
        const Integrals ints{&fd};
        const DenseMatrix none;
        SortedBlock s;
        s.X = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        const int b = std::min(3, K - 1);
        for (int p = 1; p <= b; ++p)
            s.X = grow_renorm(test_run(), s.X, p, ints, complement(K, 0, p), none);
        s.n = s.X.dim();
        // Sector-order the basis (permute by quantum number) into contiguous sectors, as the sweep's
        // sector_vecs produces. Operators get the same row+col permutation.
        s.perm.resize(static_cast<std::size_t>(s.n));
        std::iota(s.perm.begin(), s.perm.end(), 0);
        const RenormBlock& X = s.X;
        std::stable_sort(s.perm.begin(), s.perm.end(), [&](int a, int c) {
            if (X.qn[a].n != X.qn[c].n)
                return X.qn[a].n < X.qn[c].n;
            return X.qn[a].two_sz < X.qn[c].two_sz;
        });
        s.sq.resize(static_cast<std::size_t>(s.n));
        for (int i = 0; i < s.n; ++i)
            s.sq[i] = X.qn[s.perm[i]];
        s.secs = sector_ranges(s.sq);
        return s;
    }();
    return sb;
}
} // namespace

TEST_CASE("the operators of a renormalized block round-trip through the block-sparse form") {
    const SortedBlock& s = sorted_block();
    const RenormBlock& X = s.X;
    const int n = s.n;
    const std::vector<SecRange>& secs = s.secs;
    auto check = [&](const char* name, const DenseMatrix& Odense, const OpSymSet& allowed) {
        const DenseMatrix O = s.permute(Odense);
        const BlockSparseOp bs = to_blocksparse(u1, O, secs, secs, allowed);
        const DenseMatrix O2 = bs.to_dense(secs, n, secs, n);
        INFO(name << ": dim " << n << ", " << secs.size() << " sectors, " << bs.nblocks() << " blocks, " << bs.elems()
                  << " of " << n * n << " elements");
        CHECK(maxdiff(O, O2) <= 1e-13);
    };
    // Symmetry of an operator family stored by key (its spins).
    auto dq4 = [](OpKind k, const std::array<int, 4>& key) { return op_sym(u1, k, key[2], key[3]); };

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
}

TEST_CASE("the block-sparse arithmetic matches the dense one") {
    const SortedBlock& s = sorted_block();
    const RenormBlock& X = s.X;
    const int n = s.n;
    const std::vector<SecRange>& secs = s.secs;
    const DenseMatrix H = s.permute(X.Hd());
    const BlockSparseOp Hs = to_blocksparse(u1, H, secs, secs, op_sym(u1, OpKind::H, 0, 0));
    const DenseMatrix cre = s.permute(X.cred(0, 0));
    const BlockSparseOp cs = to_blocksparse(u1, cre, secs, secs, {OpSym{+1, +1}});
    // bs_matmul
    CHECK(maxdiff(bs_matmul(Hs, Hs).to_dense(secs, n, secs, n), matmul(H, H)) <= 1e-12);
    // bs_transpose
    DenseMatrix creT(n, n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            creT(j, i) = cre(i, j);
    CHECK(maxdiff(bs_transpose(cs).to_dense(secs, n, secs, n), creT) <= 1e-12);
    // bs_axpy: H + 2·H
    BlockSparseOp ax = Hs;
    bs_axpy(ax, Hs, 2.0);
    DenseMatrix H3 = H;
    for (double& x : H3.data())
        x *= 3.0;
    CHECK(maxdiff(ax.to_dense(secs, n, secs, n), H3) <= 1e-12);
    // bs_diag(parity)·H == row-parity-scaled H
    std::vector<double> par(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        par[i] = (s.sq[i].n & 1) ? -1.0 : 1.0;
    DenseMatrix PH = H;
    for (int r = 0; r < n; ++r)
        if (s.sq[r].n & 1)
            for (int c = 0; c < n; ++c)
                PH(r, c) = -PH(r, c);
    CHECK(maxdiff(bs_matmul(bs_diag(par, secs), Hs).to_dense(secs, n, secs, n), PH) <= 1e-12);
    // bs_diag_mul_{left,right}: parity row/col scaling MUST be BIT-IDENTICAL to bs_matmul with the
    // diagonal PX (the construction relies on this exact equality to drop the wasted PX-GEMMs).
    const BlockSparseOp PX = bs_diag(par, secs);
    CHECK(maxdiff(bs_diag_mul_right(cs, PX).to_dense(secs, n, secs, n), bs_matmul(cs, PX).to_dense(secs, n, secs, n))
          == 0.0);
    CHECK(maxdiff(bs_diag_mul_left(PX, cs).to_dense(secs, n, secs, n), bs_matmul(PX, cs).to_dense(secs, n, secs, n))
          == 0.0);
}
