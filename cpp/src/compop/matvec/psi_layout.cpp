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

#include "compop/matvec/psi_layout.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>

#include "compop/core/blockvec.hpp"
#include "compop/core/coupled.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/comp_internal.hpp"
#include "compop/solver/linear_operator.hpp"

namespace compop {

namespace {
// The key (r0, c0) of a block as one integer.
std::uint64_t block_key(int r0, int c0) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(r0)) << 32) | static_cast<std::uint32_t>(c0);
}
} // namespace

std::vector<double> PsiLayout::pack(const DotBlockVec& v) const {
    // (r0, c0) → block of v per dot pair: one pass over v, not a search per layout block
    std::array<std::unordered_map<std::uint64_t, const DenseMatrix*>, 16> in;
    for (std::size_t cc = 0; cc < v.blk.size(); ++cc)
        for (const BlockVec::Blk& b : v.blk[cc].blocks)
            in[cc].emplace(block_key(b.r0, b.c0), &b.m);
    std::vector<double> P(static_cast<std::size_t>(total), 0.0);
    // the blocks land at disjoint offsets: copied in parallel
    const long nb = static_cast<long>(blk.size());
#pragma omp parallel for schedule(dynamic, 8)
    for (long i = 0; i < nb; ++i) {
        const Blk& b = blk[static_cast<std::size_t>(i)];
        const auto& m = in[static_cast<std::size_t>(b.cc)];
        const auto it = m.find(block_key(b.r0, b.c0));
        if (it != m.end())
            std::copy(it->second->data().begin(), it->second->data().end(), P.begin() + b.off);
    }
    return P;
}

DotBlockVec PsiLayout::unpack(const std::vector<double>& packed) const {
    // The block list in canonical order first, then every block built from its range in parallel.
    DotBlockVec v;
    for (std::size_t i = 0; i < blk.size(); ++i) {
        const Blk& b = blk[static_cast<std::size_t>(canonical(i))];
        v.blk[static_cast<std::size_t>(b.cc)].blocks.push_back({b.r0, b.c0, DenseMatrix()});
    }
    std::vector<DenseMatrix*> dst;
    dst.reserve(blk.size());
    std::array<std::size_t, 16> at{};
    for (std::size_t i = 0; i < blk.size(); ++i) {
        const std::size_t cc = static_cast<std::size_t>(blk[static_cast<std::size_t>(canonical(i))].cc);
        dst.push_back(&v.blk[cc].blocks[at[cc]++].m);
    }
    const long nb = static_cast<long>(blk.size());
#pragma omp parallel for schedule(dynamic, 8)
    for (long i = 0; i < nb; ++i) {
        const Blk& b = blk[static_cast<std::size_t>(canonical(static_cast<std::size_t>(i)))];
        const auto first = packed.begin() + b.off;
        *dst[static_cast<std::size_t>(i)] = DenseMatrix(b.rows, b.cols, std::vector<double>(first, first + b.size()));
    }
    return v;
}

std::size_t PsiLayout::wide_pos(int b, int a, int i, int r, int c) const {
    const Blk& k = blk[static_cast<std::size_t>(b)];
    const std::size_t na = static_cast<std::size_t>(a);
    const std::size_t row = static_cast<std::size_t>(r) * na + static_cast<std::size_t>(i);
    return na * static_cast<std::size_t>(k.off) + row * static_cast<std::size_t>(k.cols) + static_cast<std::size_t>(c);
}

namespace {

// Calls f(first wide position, first source position, count) for every run of entries that is
// contiguous on both sides: a row of a block in one column, cut at the slice boundaries of l.
template <class F>
void wide_runs(const PsiLayout& L, const BlockLayout& l, F&& f) {
    const std::size_t na = static_cast<std::size_t>(l.a);
    for (const PsiLayout::Blk& b : L.blk) {
        const std::size_t w = static_cast<std::size_t>(b.cols);
        for (int r = 0; r < b.rows; ++r)
            for (int i = 0; i < l.a; ++i) {
                std::size_t wpos = na * static_cast<std::size_t>(b.off) + (static_cast<std::size_t>(r) * na + i) * w;
                std::size_t j = static_cast<std::size_t>(b.off) + static_cast<std::size_t>(r) * w;
                std::size_t left = w;
                while (left > 0) {
                    const std::size_t run = std::min(left, l.slice - j % l.slice);
                    f(wpos, l.pos(i, j), run);
                    wpos += run;
                    j += run;
                    left -= run;
                }
            }
    }
}

} // namespace

void PsiLayout::gather_wide(const double* X, const BlockLayout& l, double* wide) const {
    wide_runs(*this, l, [&](std::size_t w, std::size_t x, std::size_t n) { std::copy(X + x, X + x + n, wide + w); });
}

void PsiLayout::scatter_wide(const double* wide, const BlockLayout& l, double* Y) const {
    wide_runs(*this, l, [&](std::size_t w, std::size_t y, std::size_t n) { std::copy(wide + w, wide + w + n, Y + y); });
}

void PsiLayout::pack_cols(const double* cols, int a, double* wide) const {
    const std::size_t n = static_cast<std::size_t>(total), na = static_cast<std::size_t>(a);
    for (const Blk& b : blk) {
        const std::size_t w = static_cast<std::size_t>(b.cols);
        double* out = wide + na * static_cast<std::size_t>(b.off);
        for (int r = 0; r < b.rows; ++r)
            for (std::size_t i = 0; i < na; ++i, out += w) {
                const double* in = cols + i * n + static_cast<std::size_t>(b.off) + static_cast<std::size_t>(r) * w;
                std::copy(in, in + w, out);
            }
    }
}

void PsiLayout::unpack_cols(const double* wide, int a, double* cols) const {
    const std::size_t n = static_cast<std::size_t>(total), na = static_cast<std::size_t>(a);
    for (const Blk& b : blk) {
        const std::size_t w = static_cast<std::size_t>(b.cols);
        const double* in = wide + na * static_cast<std::size_t>(b.off);
        for (int r = 0; r < b.rows; ++r)
            for (std::size_t i = 0; i < na; ++i, in += w)
                std::copy(in, in + w, cols + i * n + static_cast<std::size_t>(b.off) + static_cast<std::size_t>(r) * w);
    }
}

PsiLayout psi_layout_u1(const SZ& target,
                        const std::vector<SecRange>& Ls,
                        const std::vector<SecRange>& Rs,
                        PsiOrder order) {
    const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
    PsiLayout L;
    L.order = order;
    // the blocks in canonical order with their sys dot-extended labels
    std::vector<SZ> q;
    for_each_canonical_block(u1, target, Ls, Rs, [&](int cc, int li, int rj) {
        const SecRange& l = Ls[static_cast<std::size_t>(li)];
        const SecRange& r = Rs[static_cast<std::size_t>(rj)];
        L.blk.push_back({cc, li, rj, l.start, r.start, l.len, r.len, 0});
        q.push_back(l.q + u1.dot_qn(cc / u1.n_dot_states));
    });
    // the groups by label
    std::vector<SZ> labels(q);
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
    for (std::size_t i = 0; i < L.blk.size(); ++i)
        L.blk[i].grp = static_cast<int>(std::lower_bound(labels.begin(), labels.end(), q[i]) - labels.begin());
    L.grp.resize(labels.size());
    for (std::size_t g = 0; g < labels.size(); ++g)
        L.grp[g].q = labels[g];
    if (order == PsiOrder::QGroup) {
        // the canonical order inside a group (a stable sort by group)
        std::vector<int> by(L.blk.size());
        for (std::size_t i = 0; i < by.size(); ++i)
            by[i] = static_cast<int>(i);
        std::stable_sort(by.begin(), by.end(), [&L](int a, int b) {
            return L.blk[static_cast<std::size_t>(a)].grp < L.blk[static_cast<std::size_t>(b)].grp;
        });
        std::vector<PsiLayout::Blk> sorted;
        sorted.reserve(L.blk.size());
        L.canon.assign(L.blk.size(), 0);
        for (std::size_t j = 0; j < by.size(); ++j) {
            sorted.push_back(L.blk[static_cast<std::size_t>(by[j])]);
            L.canon[static_cast<std::size_t>(by[j])] = static_cast<int>(j);
        }
        L.blk = std::move(sorted);
    }
    const bool contiguous = order == PsiOrder::QGroup;
    long off = 0;
    for (std::size_t j = 0; j < L.blk.size(); ++j) {
        PsiLayout::Blk& b = L.blk[j];
        PsiLayout::Group& g = L.grp[static_cast<std::size_t>(b.grp)];
        if (contiguous && (j == 0 || L.blk[j - 1].grp != b.grp)) {
            g.b0 = static_cast<int>(j);
            g.off = off;
        }
        if (contiguous)
            g.b1 = static_cast<int>(j) + 1;
        g.len += b.size();
        b.off = off;
        off += b.size();
    }
    L.total = off;
    return L;
}

PsiLayout psi_layout_su2(const CompH& h) {
    // canonical_psi_su2's order: per dot pair, the (L entry, R entry) pairs in the target
    std::array<std::vector<std::array<int, 2>>, 16> per_cc;
    for (int a = 0; a < static_cast<int>(h.cbL.e.size()); ++a)
        for (int b = 0; b < static_cast<int>(h.cbR.e.size()); ++b) {
            const CoupledEntry& ea = h.cbL.e[static_cast<std::size_t>(a)];
            const CoupledEntry& eb = h.cbR.e[static_cast<std::size_t>(b)];
            if (in_target_su2(ea, eb, h.target))
                per_cc[static_cast<std::size_t>(symmetry_rules(SymMode::SU2).dot_pair(ea.dot, eb.dot))].push_back(
                    {a, b});
        }
    PsiLayout L;
    long off = 0;
    for (int cc = 0; cc < 16; ++cc)
        for (const auto& [a, b] : per_cc[static_cast<std::size_t>(cc)]) {
            const CoupledEntry& ea = h.cbL.e[static_cast<std::size_t>(a)];
            const CoupledEntry& eb = h.cbR.e[static_cast<std::size_t>(b)];
            L.blk.push_back({cc, a, b, ea.start, eb.start, ea.len, eb.len, off});
            off += static_cast<long>(ea.len) * eb.len;
        }
    L.total = off;
    return L;
}

} // namespace compop
