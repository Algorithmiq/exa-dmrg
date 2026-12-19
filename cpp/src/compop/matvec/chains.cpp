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

// The chain passes of the plan compiler (matvec/compiler.hpp): a unit's GEMM chains as the plan runs
// them.
#include <algorithm>
#include <cstddef>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compop/matvec/compiler.hpp"

namespace compop {

void prune_chains(UnitChains& tp) {
    if (tp.g1.empty())
        return;
    // the U slots a stage-2 GEMM, a pre-sum or a reduction reads
    std::vector<long> read;
    for (const MatvecPlan::G2& e : tp.g2)
        if (!e.b_psi && !e.b_v)
            read.push_back(e.b_off);
    for (const MatvecPlan::Red& r : tp.red)
        if (r.from_u)
            read.push_back(r.v_off);
    for (const MatvecPlan::Red& r : tp.pre)
        if (r.from_u)
            read.push_back(r.v_off);
    std::sort(read.begin(), read.end());
    const auto dead = [&read](const MatvecPlan::G1& e) {
        return !std::binary_search(read.begin(), read.end(), e.u_off);
    };
    if (std::none_of(tp.g1.begin(), tp.g1.end(), dead))
        return;
    std::erase_if(tp.g1, dead);
    // the operands the remaining entries read, in their order
    std::vector<char> used(tp.ops.size(), 0);
    for (const MatvecPlan::G1& e : tp.g1)
        used[static_cast<std::size_t>(e.b_op)] = 1;
    for (const MatvecPlan::G2& e : tp.g2)
        used[static_cast<std::size_t>(e.a_op)] = 1;
    std::vector<int> id(tp.ops.size(), -1);
    std::size_t n = 0;
    for (std::size_t i = 0; i < tp.ops.size(); ++i)
        if (used[i]) {
            id[i] = static_cast<int>(n);
            tp.ops[n++] = tp.ops[i];
        }
    tp.ops.resize(n);
    for (MatvecPlan::G1& e : tp.g1)
        e.b_op = id[static_cast<std::size_t>(e.b_op)];
    for (MatvecPlan::G2& e : tp.g2)
        e.a_op = id[static_cast<std::size_t>(e.a_op)];
}

namespace {

double flops(int m, int n, int k) {
    return 2.0 * m * n * k;
}

// The chains that take the other order: per stage-1 entry whether it swaps, per stage-2 entry the
// stage-1 entry of its swapped chain (-1: none). Returns the FLOPs the swaps save.
double swap_chains(const UnitChains& tp, std::vector<char>& swap, std::vector<int>& writer_of) {
    using G1 = MatvecPlan::G1;
    using G2 = MatvecPlan::G2;
    const std::size_t n1 = tp.g1.size(), n2 = tp.g2.size();
    // per U slot: its stage-1 writers and its stage-2 readers, in entry order
    std::vector<std::pair<long, int>> w, r;
    for (std::size_t i = 0; i < n1; ++i)
        w.push_back({tp.g1[i].u_off, static_cast<int>(i)});
    for (std::size_t j = 0; j < n2; ++j)
        if (!tp.g2[j].b_psi && !tp.g2[j].b_v)
            r.push_back({tp.g2[j].b_off, static_cast<int>(j)});
    // the U slots a reduction or a pre-sum reads keep their order
    std::vector<long> by_red;
    for (const MatvecPlan::Red& x : tp.red)
        if (x.from_u)
            by_red.push_back(x.v_off);
    for (const MatvecPlan::Red& x : tp.pre)
        if (x.from_u)
            by_red.push_back(x.v_off);
    std::sort(w.begin(), w.end());
    std::sort(r.begin(), r.end());
    std::sort(by_red.begin(), by_red.end());

    // A chain (one writer, its readers, no reduction on the slot) takes the other order when that
    // costs fewer FLOPs: U'_c = op(O^L_c) · Ψ per reader c, then V_c += U'_c · op(O^R).
    swap.assign(n1, 0);
    writer_of.assign(n2, -1);
    double saved = 0.0;
    for (std::size_t a = 0; a < r.size();) {
        std::size_t b = a;
        while (b < r.size() && r[b].first == r[a].first)
            ++b;
        const long slot = r[a].first;
        const auto lo = std::lower_bound(w.begin(), w.end(), std::make_pair(slot, -1));
        const bool one = lo != w.end() && lo->first == slot && (lo + 1 == w.end() || (lo + 1)->first != slot);
        if (one && !std::binary_search(by_red.begin(), by_red.end(), slot)) {
            const G1& p = tp.g1[static_cast<std::size_t>(lo->second)];
            double f0 = flops(p.rows, p.cols, p.k), f1 = 0.0;
            bool ok = !p.op_left;
            for (std::size_t q = a; q < b && ok; ++q) {
                const G2& c = tp.g2[static_cast<std::size_t>(r[q].second)];
                ok = !c.op_right && c.k == p.rows && c.cols == p.cols;
                f0 += flops(c.rows, c.cols, c.k);
                f1 += flops(c.rows, p.k, c.k) + flops(c.rows, p.cols, p.k);
            }
            if (ok && f1 < f0) {
                swap[static_cast<std::size_t>(lo->second)] = 1;
                for (std::size_t q = a; q < b; ++q)
                    writer_of[static_cast<std::size_t>(r[q].second)] = lo->second;
                saved += f0 - f1;
            }
        }
        a = b;
    }
    return saved;
}

} // namespace

double ordered_flops(const UnitChains& tp) {
    std::vector<char> swap;
    std::vector<int> writer_of;
    const double saved = swap_chains(tp, swap, writer_of);
    double f = 0.0;
    for (const MatvecPlan::G1& e : tp.g1)
        f += flops(e.rows, e.cols, e.k);
    for (const MatvecPlan::G2& e : tp.g2)
        f += flops(e.rows, e.cols, e.k);
    return f - saved;
}

void order_chains(UnitChains& tp) {
    using G1 = MatvecPlan::G1;
    using G2 = MatvecPlan::G2;
    const std::size_t n1 = tp.g1.size(), n2 = tp.g2.size();
    std::vector<char> swap;
    // A reader of a swapped chain → its writer.
    std::vector<int> writer_of;
    swap_chains(tp, swap, writer_of);

    // Stage 1 in entry order, a swapped writer replaced by the U' of its readers; then every U slot
    // is laid out afresh in that order (the slots of pruned writers take no room).
    std::vector<std::vector<int>> readers(n1);
    for (std::size_t j = 0; j < n2; ++j)
        if (writer_of[j] >= 0)
            readers[static_cast<std::size_t>(writer_of[j])].push_back(static_cast<int>(j));
    std::vector<G1> g1;
    g1.reserve(n1);
    // A reader of a swapped chain → its U' offset.
    std::vector<long> uprime(n2, -1);
    // Old U slot → new offset.
    std::unordered_map<long, long> moved;
    long uloc = 0;
    // The U slots in the order of their writers' shapes and operands, then of the first writer's Ψ offset:
    // the slots one operator fills from Ψ rows that follow one another lie one after another, so the executor
    // runs them as one taller block. A slot's writers keep their order (the first one overwrites).
    std::vector<std::size_t> ord;
    ord.reserve(n1);
    {
        std::unordered_map<long, std::size_t> slot_of; // old U offset → slot
        std::vector<std::vector<std::size_t>> writers;
        for (std::size_t i = 0; i < n1; ++i)
            if (!swap[i]) {
                const auto [it, fresh] = slot_of.try_emplace(tp.g1[i].u_off, writers.size());
                if (fresh)
                    writers.emplace_back();
                writers[it->second].push_back(i);
            }
        // per slot its writers' shape, operand and Ψ stride
        std::vector<std::vector<long>> sig(writers.size());
        for (std::size_t s = 0; s < writers.size(); ++s)
            for (const std::size_t i : writers[s]) {
                const G1& e = tp.g1[i];
                sig[s].insert(sig[s].end(),
                              {e.b_op, e.transB ? 1L : 0L, e.b_ld, e.b_row, e.cols, e.k, e.a_ld, e.sgn < 0 ? 1L : 0L});
            }
        std::vector<std::size_t> slots(writers.size());
        std::iota(slots.begin(), slots.end(), std::size_t{0});
        std::sort(slots.begin(), slots.end(), [&](std::size_t x, std::size_t y) {
            if (sig[x] != sig[y])
                return sig[x] < sig[y];
            return tp.g1[writers[x].front()].a_off < tp.g1[writers[y].front()].a_off;
        });
        for (const std::size_t s : slots)
            ord.insert(ord.end(), writers[s].begin(), writers[s].end());
        for (std::size_t i = 0; i < n1; ++i)
            if (swap[i])
                ord.push_back(i);
    }
    for (const std::size_t i : ord) {
        const G1& p = tp.g1[i];
        if (!swap[i]) {
            const auto [it, fresh] = moved.try_emplace(p.u_off, uloc);
            if (fresh)
                uloc += static_cast<long>(p.rows) * p.cols;
            G1 e = p;
            e.u_off = it->second;
            g1.push_back(e);
            continue;
        }
        for (int j : readers[i]) {
            const G2& c = tp.g2[static_cast<std::size_t>(j)];
            G1 e{0, c.rows, p.k, c.k, p.a_off, p.a_ld, p.sgn, c.a_op, c.a_ld, c.transA, uloc, true, c.a_row};
            uprime[static_cast<std::size_t>(j)] = uloc;
            uloc += static_cast<long>(e.rows) * e.cols;
            g1.push_back(e);
        }
    }
    const auto relocated = [&moved](long off) { return moved.at(off); };
    for (std::size_t j = 0; j < n2; ++j) {
        G2& c = tp.g2[j];
        if (c.b_psi || c.b_v)
            continue;
        if (writer_of[j] < 0) {
            c.b_off = relocated(c.b_off);
            continue;
        }
        const G1& p = tp.g1[static_cast<std::size_t>(writer_of[j])];
        c = G2{c.color, c.rows, c.cols, p.k, p.b_op, p.b_ld, p.transB, uprime[j], c.v_off, c.sgn, false, true, p.b_row};
    }
    for (MatvecPlan::Red& x : tp.red)
        if (x.from_u)
            x.v_off = relocated(x.v_off);
    for (MatvecPlan::Red& x : tp.pre)
        if (x.from_u)
            x.v_off = relocated(x.v_off);
    tp.g1 = std::move(g1);
    tp.uloc = uloc;
}

} // namespace compop
