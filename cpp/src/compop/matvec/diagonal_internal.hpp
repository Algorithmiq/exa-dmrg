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

// The preconditioner diagonal's pieces shared by the chain expansions (expand_u1.cpp,
// expand_su2.cpp). Not installed — private to cpp/src/compop.
#pragma once

#include <algorithm>
#include <functional>
#include <map>
#include <utility>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/matrix.hpp"

namespace compop {

// The order of a map keyed on pairs of a pointer and another value. The pair's own < compares the
// pointers with the built-in <, whose order is unspecified for pointers to different objects
// (ASan's pointer-compare check reports it); std::less orders any two pointers.
template <class P, class T>
struct PointerPairLess {
    bool operator()(const std::pair<P, T>& a, const std::pair<P, T>& b) const {
        if (a.first != b.first)
            return std::less<P>{}(a.first, b.first);
        return std::less<T>{}(a.second, b.second);
    }
};

// Whether the operator has a diagonal (bra == ket) block; the identity (nullptr) has one.
inline bool has_diagonal(const BlockSparseOp* p) {
    if (!p)
        return true;
    for (int b = 0; b < p->nblocks(); ++b)
        if (p->bra[static_cast<std::size_t>(b)] == p->ket[static_cast<std::size_t>(b)])
            return true;
    return false;
}

// The diagonals of a block's operators, one vector over the block's dim states per operator and
// variant: entry secs[s].start + x is scale(s) · O(s, s)(x, x) for every diagonal block of O (a
// shell holds the diagonal as its column), 1 for the identity (nullptr) and 0 in a sector without
// a diagonal block. A returned vector stays in place while more are added.
class OpDiagonals {
public:
    OpDiagonals(const std::vector<SecRange>& secs, int dim) : secs_(secs), dim_(dim) {}
    // variant: what the scale depends on besides the sector (0 when it depends on nothing else).
    template <class Scale>
    const std::vector<double>& get(const BlockSparseOp* p, int variant, Scale scale) {
        auto [it, fresh] = cache_.try_emplace(std::make_pair(p, variant));
        if (!fresh)
            return it->second;
        std::vector<double>& v = it->second;
        v.assign(static_cast<std::size_t>(dim_), p ? 0.0 : 1.0);
        if (!p)
            return v;
        for (int b = 0; b < p->nblocks(); ++b) {
            const int s = p->bra[static_cast<std::size_t>(b)];
            if (s != p->ket[static_cast<std::size_t>(b)])
                continue;
            const SecRange& sr = secs_[static_cast<std::size_t>(s)];
            const DenseMatrix& m = p->blk[static_cast<std::size_t>(b)];
            const double c = scale(s);
            for (int x = 0; x < sr.len; ++x)
                v[static_cast<std::size_t>(sr.start + x)] = c * (p->shell() ? m(x, 0) : m(x, x));
        }
        return v;
    }

private:
    const std::vector<SecRange>& secs_;
    int dim_;
    std::map<std::pair<const BlockSparseOp*, int>, std::vector<double>, PointerPairLess<const BlockSparseOp*, int>>
        cache_;
};

// m += w · dl ⊗ dr (dl over the rows of m, dr over its columns), row by row; a row of zero weight
// adds nothing.
inline void add_outer(DenseMatrix& m, double w, const double* dl, const double* dr) {
    for (int i = 0; i < m.rows(); ++i) {
        const double wl = w * dl[i];
        if (wl == 0.0)
            continue;
        for (int j = 0; j < m.cols(); ++j)
            m(i, j) += wl * dr[j];
    }
}
// The same over the rows [i0, i1) and columns [j0, j1) of m (the other entries of dl / dr are zero).
inline void add_outer(DenseMatrix& m, double w, const double* dl, const double* dr, int i0, int i1, int j0, int j1) {
    for (int i = i0; i < i1; ++i) {
        const double wl = w * dl[i];
        if (wl == 0.0)
            continue;
        for (int j = j0; j < j1; ++j)
            m(i, j) += wl * dr[j];
    }
}

// The rows of a band of m whose doubles stay in cache while every unit of a diagonal adds to it:
// looping over the bands outside the units keeps each element's sum over the units in unit order.
inline int outer_band_rows(const DenseMatrix& m) {
    // 256 KB.
    constexpr int kBandDoubles = 32768;
    return m.cols() > 0 ? std::max(1, kBandDoubles / m.cols()) : 1;
}

} // namespace compop
