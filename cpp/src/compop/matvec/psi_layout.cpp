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
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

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
    // The block list in layout order first, then every block built from its range in parallel.
    DotBlockVec v;
    for (const Blk& b : blk)
        v.blk[static_cast<std::size_t>(b.cc)].blocks.push_back({b.r0, b.c0, DenseMatrix()});
    std::vector<DenseMatrix*> dst;
    dst.reserve(blk.size());
    std::array<std::size_t, 16> at{};
    for (const Blk& b : blk) {
        const std::size_t cc = static_cast<std::size_t>(b.cc);
        dst.push_back(&v.blk[cc].blocks[at[cc]++].m);
    }
    const long nb = static_cast<long>(blk.size());
#pragma omp parallel for schedule(dynamic, 8)
    for (long i = 0; i < nb; ++i) {
        const Blk& b = blk[static_cast<std::size_t>(i)];
        const auto first = packed.begin() + b.off;
        *dst[static_cast<std::size_t>(i)] =
            DenseMatrix(b.rows, b.cols, std::vector<double>(first, first + static_cast<long>(b.rows) * b.cols));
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

namespace {

// The packed offsets of L's blocks (kept in their canonical order): the blocks of one R block sector
// (sector_of) one under the other, ordered by their R entry, dot pair and L entry, so that an operator
// on the R block meets the Ψ blocks of its sector as one tall matrix. Returns the packed length.
template <class SectorOf>
long long place_by_column(PsiLayout& L, SectorOf sector_of) {
    std::vector<std::size_t> order(L.blk.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
        const PsiLayout::Blk& a = L.blk[x];
        const PsiLayout::Blk& b = L.blk[y];
        return std::make_tuple(sector_of(a), a.rj, a.cc, a.li) < std::make_tuple(sector_of(b), b.rj, b.cc, b.li);
    });
    long long off = 0;
    for (const std::size_t i : order) {
        PsiLayout::Blk& b = L.blk[i];
        b.off = static_cast<int>(off);
        off += static_cast<long long>(b.rows) * b.cols;
    }
    return off;
}

} // namespace

PsiLayout psi_layout_u1(const SZ& target, const std::vector<SecRange>& Ls, const std::vector<SecRange>& Rs) {
    PsiLayout L;
    for_each_canonical_block(symmetry_rules(SymMode::U1), target, Ls, Rs, [&](int cc, int li, int rj) {
        const SecRange& l = Ls[static_cast<std::size_t>(li)];
        const SecRange& r = Rs[static_cast<std::size_t>(rj)];
        L.blk.push_back({cc, li, rj, l.start, r.start, l.len, r.len, 0});
    });
    // packed by R sector: an operator on the R block reads the Ψ blocks of one sector as one tall matrix
    const long long off = place_by_column(L, [](const PsiLayout::Blk& b) { return b.rj; });
    // A wrap would corrupt every block offset silently, so it aborts instead: the bond's
    // variational space needs 64-bit offsets throughout the plan and the packing kernels.
    if (off > static_cast<long long>(std::numeric_limits<int>::max()))
        throw std::runtime_error(
            "comp plan: the packed psi/sigma vector needs " + std::to_string(off)
            + " doubles, past the 32-bit offset limit of " + std::to_string(std::numeric_limits<int>::max())
            + " — the plan descriptors and pack/unpack kernels require 64-bit offsets for this bond");
    L.total = static_cast<int>(off);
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
    for (int cc = 0; cc < 16; ++cc)
        for (const auto& [a, b] : per_cc[static_cast<std::size_t>(cc)]) {
            const CoupledEntry& ea = h.cbL.e[static_cast<std::size_t>(a)];
            const CoupledEntry& eb = h.cbR.e[static_cast<std::size_t>(b)];
            L.blk.push_back({cc, a, b, ea.start, eb.start, ea.len, eb.len, 0});
        }
    // packed by the block sector of the R entry (an operator on the R block acts on the sector)
    const long long off =
        place_by_column(L, [&h](const PsiLayout::Blk& b) { return h.cbR.e[static_cast<std::size_t>(b.rj)].bsec; });
    if (off > static_cast<long long>(std::numeric_limits<int>::max()))
        throw std::runtime_error("su2 plan: the packed wavefunction exceeds the 32-bit offsets of the plan");
    L.total = static_cast<int>(off);
    return L;
}

} // namespace compop
