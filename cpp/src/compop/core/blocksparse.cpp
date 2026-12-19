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

#include "compop/core/blocksparse.hpp"
#include <cstdio>
#include <cstdlib>

#include <algorithm>

#include <map>
#include <type_traits>
#include <utility>

namespace compop {

std::vector<SecRange> sector_ranges(const std::vector<SZ>& qn) {
    std::vector<SecRange> r;
    const int n = static_cast<int>(qn.size());
    int i = 0;
    while (i < n) {
        int j = i + 1;
        while (j < n && qn[j] == qn[i])
            ++j;
        r.push_back({qn[i], i, j - i});
        i = j;
    }
    return r;
}

DenseMatrix BlockSparseOp::to_dense(const std::vector<SecRange>& braS,
                                    int braDim,
                                    const std::vector<SecRange>& ketS,
                                    int ketDim) const {
    DenseMatrix O(braDim, ketDim, 0.0);
    for (int b = 0; b < nblocks(); ++b) {
        const SecRange& br = braS[bra[b]];
        const SecRange& kt = ketS[ket[b]];
        const DenseMatrix& m = blk[b];
        for (int x = 0; x < br.len; ++x)
            for (int y = 0; y < kt.len; ++y)
                O(br.start + x, kt.start + y) = m(x, y);
    }
    return O;
}

BlockSparseOp to_blocksparse(const SymmetryRules& rules,
                             const DenseMatrix& O,
                             const std::vector<SecRange>& braS,
                             const std::vector<SecRange>& ketS,
                             const OpSymSet& allowed) {
    // Block-sparse DMRG sparsity is structural — no magnitude tolerance. A (bra-sector,
    // ket-sector) block exists iff the operator's symmetry allows that transition (rules.allows).
    // Symmetry-forbidden blocks (zero up to GEMM roundoff in the densely-computed operator)
    // are simply not allowed and are dropped; every allowed block is kept in full, regardless of
    // magnitude. An operator may carry several symmetries (e.g. the U(1) Q).
    BlockSparseOp bs;
    const int NB = static_cast<int>(braS.size());
    const int NK = static_cast<int>(ketS.size());
    for (int bi = 0; bi < NB; ++bi)
        for (int kj = 0; kj < NK; ++kj) {
            if (!rules.allows(allowed, braS[bi].q, ketS[kj].q))
                continue;
            const SecRange& br = braS[bi];
            const SecRange& kt = ketS[kj];
            DenseMatrix m(br.len, kt.len, 0.0);
            for (int x = 0; x < br.len; ++x)
                for (int y = 0; y < kt.len; ++y)
                    m(x, y) = O(br.start + x, kt.start + y);
            bs.bra.push_back(bi);
            bs.ket.push_back(kj);
            bs.blk.push_back(std::move(m));
        }
    return bs;
}

BlockSparseOp bs_adjoint(const SymmetryRules& rules,
                         const BlockSparseOp& A,
                         int two_k,
                         const std::vector<SecRange>& secs) {
    BlockSparseOp C = bs_transpose(A);
    if (!rules.spin_adapted())
        return C;
    for (int b = 0; b < C.nblocks(); ++b) {
        // C's block b maps ket = A's bra → bra = A's ket; c_adj(S', S, k) with S' = the new bra.
        const double c = rules.c_adj(secs[static_cast<std::size_t>(C.bra[static_cast<std::size_t>(b)])].q.two_sz,
                                     secs[static_cast<std::size_t>(C.ket[static_cast<std::size_t>(b)])].q.two_sz,
                                     two_k);
        for (double& x : C.blk[static_cast<std::size_t>(b)].data())
            x *= c;
    }
    return C;
}

namespace {
// Index of dst's (bra,ket) block, or -1 if absent. Linear scan — nblocks is O(#sectors).
int find_block(const BlockSparseOp& dst, int bra, int ket) {
    for (int d = 0; d < dst.nblocks(); ++d)
        if (dst.bra[d] == bra && dst.ket[d] == ket)
            return d;
    return -1;
}
} // namespace

void bs_axpy(BlockSparseOp& dst, const BlockSparseOp& src, double scale) {
    for (int s = 0; s < src.nblocks(); ++s) {
        const int found = find_block(dst, src.bra[s], src.ket[s]);
        if (found < 0) {
            DenseMatrix m = src.blk[s];
            for (double& x : m.data())
                x *= scale;
            dst.bra.push_back(src.bra[s]);
            dst.ket.push_back(src.ket[s]);
            dst.blk.push_back(std::move(m));
        }
        else {
            DenseMatrix& d = dst.blk[found];
            const DenseMatrix& m = src.blk[s];
            for (std::size_t n = 0; n < d.data().size(); ++n)
                d.data()[n] += scale * m.data()[n];
        }
    }
}

void bs_axpy_structure(BlockSparseOp& dst, const BlockSparseOp& src, bool tr) {
    // Byte-for-byte the structure that bs_axpy(dst, tr ? bs_transpose(src) : src, 0.0) would
    // leave — absent (bra,ket) blocks appended zero-filled, in src order, existing ones
    // untouched — but without transposing src or touching any element. The MPI zero-weight
    // fast path: a non-owned S contribution must still create its blocks (so the structure is
    // rank-uniform for the flat merge) yet do none of the O(M²) transpose/parity/axpy work.
    for (int s = 0; s < src.nblocks(); ++s) {
        const int b = tr ? src.ket[s] : src.bra[s];
        const int k = tr ? src.bra[s] : src.ket[s];
        if (find_block(dst, b, k) >= 0)
            continue;
        const int rows = tr ? src.bcols(s) : src.brows(s);
        const int cols = tr ? src.brows(s) : src.bcols(s);
        dst.bra.push_back(b);
        dst.ket.push_back(k);
        dst.blk.emplace_back(rows, cols, 0.0);
    }
}

BlockSparseOp bs_matmul(const BlockSparseOp& A, const BlockSparseOp& B) {
    std::map<std::pair<int, int>, DenseMatrix> acc; // (bra,ket) → block
    for (int a = 0; a < A.nblocks(); ++a)
        for (int b = 0; b < B.nblocks(); ++b) {
            if (A.ket[a] != B.bra[b])
                continue;
            DenseMatrix prod = matmul(A.blk[a], B.blk[b]);
            const std::pair<int, int> key{A.bra[a], B.ket[b]};
            auto it = acc.find(key);
            if (it == acc.end()) {
                acc.emplace(key, std::move(prod));
            }
            else {
                DenseMatrix& d = it->second;
                for (std::size_t n = 0; n < d.data().size(); ++n)
                    d.data()[n] += prod.data()[n];
            }
        }
    BlockSparseOp C;
    for (auto& kv : acc) {
        C.bra.push_back(kv.first.first);
        C.ket.push_back(kv.first.second);
        C.blk.push_back(std::move(kv.second));
    }
    return C;
}

namespace {
// Diagonal of D's sector-diagonal block whose bra==ket==sector, or nullptr if D has none.
const DenseMatrix* diag_block(const BlockSparseOp& D, int sector) {
    for (int d = 0; d < D.nblocks(); ++d)
        if (D.bra[d] == sector && D.ket[d] == sector)
            return &D.blk[d];
    return nullptr;
}
} // namespace

BlockSparseOp bs_diag_mul_right(const BlockSparseOp& O, const BlockSparseOp& D) {
    BlockSparseOp R; // O·D, D sector-diagonal: scale column j by D_diag(ket sector)[j]
    for (int a = 0; a < O.nblocks(); ++a) {
        const DenseMatrix* db = diag_block(D, O.ket[a]);
        if (!db)
            continue; // no D entry for this ket sector → bs_matmul(O,D) drops this block too
        DenseMatrix m = O.blk[a];
        const int rows = m.rows(), cols = m.cols();
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                m(i, j) *= (*db)(j, j);
        R.bra.push_back(O.bra[a]);
        R.ket.push_back(O.ket[a]);
        R.blk.push_back(std::move(m));
    }
    return R;
}

BlockSparseOp bs_diag_mul_left(const BlockSparseOp& D, const BlockSparseOp& O) {
    BlockSparseOp R; // D·O, D sector-diagonal: scale row i by D_diag(bra sector)[i]
    for (int a = 0; a < O.nblocks(); ++a) {
        const DenseMatrix* db = diag_block(D, O.bra[a]);
        if (!db)
            continue;
        DenseMatrix m = O.blk[a];
        const int rows = m.rows(), cols = m.cols();
        for (int i = 0; i < rows; ++i) {
            const double s = (*db)(i, i);
            for (int j = 0; j < cols; ++j)
                m(i, j) *= s;
        }
        R.bra.push_back(O.bra[a]);
        R.ket.push_back(O.ket[a]);
        R.blk.push_back(std::move(m));
    }
    return R;
}

void bs_sort_blocks(BlockSparseOp& op) {
    const std::size_t n = static_cast<std::size_t>(op.nblocks());
    std::vector<std::size_t> ord(n);
    for (std::size_t x = 0; x < n; ++x)
        ord[x] = x;
    const auto less = [&](std::size_t a, std::size_t b) {
        return std::pair(op.bra[a], op.ket[a]) < std::pair(op.bra[b], op.ket[b]);
    };
    if (std::is_sorted(ord.begin(), ord.end(), less))
        return;
    std::sort(ord.begin(), ord.end(), less);
    const auto permute = [&](auto& v) {
        if (v.empty())
            return;
        std::remove_reference_t<decltype(v)> t;
        t.reserve(n);
        for (const std::size_t x : ord)
            t.push_back(std::move(v[x]));
        v = std::move(t);
    };
    permute(op.bra);
    permute(op.ket);
    permute(op.blk);
    permute(op.vrows);
    permute(op.vcols);
}

BlockSparseOp bs_stub_of(const BlockSparseOp& op, StubWhy why) {
    if (op.shell() || op.nblocks() == 0) {
        BlockSparseOp same = op;
        same.id.set(op.id.get());
        return same;
    }
    BlockSparseOp st;
    st.id.set(op.id.get());
    st.why = why;
    st.bra = op.bra;
    st.ket = op.ket;
    st.vrows.resize(static_cast<std::size_t>(op.nblocks()));
    st.vcols.resize(static_cast<std::size_t>(op.nblocks()));
    st.blk.reserve(static_cast<std::size_t>(op.nblocks()));
    for (int i = 0; i < op.nblocks(); ++i) {
        const DenseMatrix& b = op.blk[static_cast<std::size_t>(i)];
        const int r = b.rows(), c = b.cols(), d = std::min(r, c);
        st.vrows[static_cast<std::size_t>(i)] = r;
        st.vcols[static_cast<std::size_t>(i)] = c;
        DenseMatrix diag(d, 1, 0.0);
        for (int e = 0; e < d; ++e)
            diag(e, 0) = b(e, e);
        st.blk.push_back(std::move(diag));
    }
    return st;
}

void bs_to_stub(BlockSparseOp& op, StubWhy why) {
    if (op.shell() || op.nblocks() == 0)
        return;
    op.why = why;
    op.vrows.resize(static_cast<std::size_t>(op.nblocks()));
    op.vcols.resize(static_cast<std::size_t>(op.nblocks()));
    for (int i = 0; i < op.nblocks(); ++i) {
        DenseMatrix& b = op.blk[static_cast<std::size_t>(i)];
        const int r = b.rows(), c = b.cols(), d = std::min(r, c);
        op.vrows[static_cast<std::size_t>(i)] = r;
        op.vcols[static_cast<std::size_t>(i)] = c;
        DenseMatrix diag(d, 1, 0.0);
        for (int e = 0; e < d; ++e)
            diag(e, 0) = b(e, e);
        b = std::move(diag);
    }
}

BlockSparseOp bs_transpose(const BlockSparseOp& A) {
    BlockSparseOp T;
    if (A.shell()) {
        // Shell transpose stays a shell: keys and virtual dims swap, the compact payload is
        // unchanged — a stub stores the block diagonal, and diag(Bᵀ) == diag(B) with the same
        // length min(r,c). This keeps bs_transpose(stub(X)) ≡ stub(bs_transpose(X)) bit-exact,
        // which the serialized round-trip relies on (des is regenerated from cre on read).
        T.bra = A.ket;
        T.ket = A.bra;
        T.vrows = A.vcols;
        T.vcols = A.vrows;
        T.blk = A.blk;
        T.why = A.why;
        return T;
    }
    for (int a = 0; a < A.nblocks(); ++a) {
        const DenseMatrix& m = A.blk[a];
        DenseMatrix t(m.cols(), m.rows(), 0.0);
        // in tiles, so the strided side stays in cache
        constexpr int kTile = 32;
        const int R = m.rows(), Cn = m.cols();
        const double* src = m.data().data();
        double* dst = t.data().data();
        for (int i0 = 0; i0 < R; i0 += kTile)
            for (int j0 = 0; j0 < Cn; j0 += kTile) {
                const int i1 = std::min(R, i0 + kTile), j1 = std::min(Cn, j0 + kTile);
                for (int i = i0; i < i1; ++i)
                    for (int j = j0; j < j1; ++j)
                        dst[static_cast<std::size_t>(j) * R + i] = src[static_cast<std::size_t>(i) * Cn + j];
            }
        T.bra.push_back(A.ket[a]);
        T.ket.push_back(A.bra[a]);
        T.blk.push_back(std::move(t));
    }
    return T;
}

BlockSparseOp bs_diag(const std::vector<double>& d, const std::vector<SecRange>& secs) {
    BlockSparseOp D;
    for (int i = 0; i < static_cast<int>(secs.size()); ++i) {
        const SecRange& sr = secs[i];
        DenseMatrix m(sr.len, sr.len, 0.0);
        for (int x = 0; x < sr.len; ++x)
            m(x, x) = d[sr.start + x];
        D.bra.push_back(i);
        D.ket.push_back(i);
        D.blk.push_back(std::move(m));
    }
    return D;
}

} // namespace compop
