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

// The distributed two-site vector (solver/psi_dist.hpp).
#include "compop/solver/psi_dist.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "compop/comm/mpi.hpp"
#include "compop/core/blocksparse.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/matvec/psi_layout.hpp"

namespace compop {

namespace {

// The key of a block (dot pair, start row, start column) as one integer.
std::uint64_t block_key(int cc, int r0, int c0) {
    if (r0 < 0 || c0 < 0 || r0 >= (1 << 29) || c0 >= (1 << 29))
        throw std::runtime_error("psi_dist: a block start past 2^29");
    return (static_cast<std::uint64_t>(cc) << 58) | (static_cast<std::uint64_t>(r0) << 29)
           | static_cast<std::uint64_t>(c0);
}

// Every rank sends to[p] to rank p; the result holds what each rank sent here, the senders in rank
// order, from[p] the offset of rank p's doubles (and from[np] the total). One all-to-all of the
// counts, one of the payload.
std::vector<double> exchange(const std::vector<std::vector<double>>& to,
                             const Comm& comm,
                             std::vector<std::size_t>& from) {
    const int np = comm.size;
    const std::size_t up = static_cast<std::size_t>(np);
    std::vector<double> cnt_out(up), cnt_in(up);
    std::vector<std::size_t> one(up, 1), at(up);
    for (std::size_t p = 0; p < up; ++p) {
        cnt_out[p] = static_cast<double>(to[p].size());
        at[p] = p;
    }
    compop_alltoallv_doubles(cnt_out.data(), at, one, cnt_in.data(), at, one, comm);
    std::vector<std::size_t> send_off(up), send_n(up), recv_n(up);
    from.assign(up + 1, 0);
    std::size_t ns = 0;
    for (std::size_t p = 0; p < up; ++p) {
        send_off[p] = ns;
        send_n[p] = to[p].size();
        ns += to[p].size();
        recv_n[p] = static_cast<std::size_t>(cnt_in[p]);
        from[p + 1] = from[p] + recv_n[p];
    }
    std::vector<double> send(ns);
    for (std::size_t p = 0; p < up; ++p)
        std::copy(to[p].begin(), to[p].end(), send.begin() + static_cast<std::ptrdiff_t>(send_off[p]));
    std::vector<double> recv(from[up]);
    const std::vector<std::size_t> recv_off(from.begin(), from.end() - 1);
    compop_alltoallv_doubles_large(send.data(), send_off, send_n, recv.data(), recv_off, recv_n, comm);
    return recv;
}

// Every rank's `mine` on every rank, the ranks in order, from[p] the offset of rank p's doubles
// (and from[np] the total). One all-gather of the counts, one all-to-all that sends the same buffer
// to every rank.
std::vector<double> gather_all(const std::vector<double>& mine, const Comm& comm, std::vector<std::size_t>& from) {
    const std::size_t up = static_cast<std::size_t>(comm.size);
    const double n = static_cast<double>(mine.size());
    std::vector<double> cnt(up);
    compop_allgather_doubles(&n, cnt.data(), 1, comm);
    from.assign(up + 1, 0);
    for (std::size_t p = 0; p < up; ++p)
        from[p + 1] = from[p] + static_cast<std::size_t>(cnt[p]);
    std::vector<double> all(from[up]);
    const std::vector<std::size_t> send_off(up, 0), send_n(up, mine.size()), recv_off(from.begin(), from.end() - 1);
    std::vector<std::size_t> recv_n(up);
    for (std::size_t p = 0; p < up; ++p)
        recv_n[p] = from[p + 1] - from[p];
    compop_alltoallv_doubles_large(mine.data(), send_off, send_n, all.data(), recv_off, recv_n, comm);
    return all;
}

// The layout block of each key.
std::unordered_map<std::uint64_t, int> layout_index(const PsiLayout& L) {
    std::unordered_map<std::uint64_t, int> at;
    at.reserve(L.blk.size());
    for (std::size_t b = 0; b < L.blk.size(); ++b)
        at.emplace(block_key(L.blk[b].cc, L.blk[b].r0, L.blk[b].c0), static_cast<int>(b));
    return at;
}

// The layout block holding packed position p (blk is in ascending offset order).
std::size_t block_at(const PsiLayout& L, long p) {
    const auto it =
        std::upper_bound(L.blk.begin(), L.blk.end(), p, [](long x, const PsiLayout::Blk& b) { return x < b.off; });
    return static_cast<std::size_t>(it - L.blk.begin()) - 1;
}

// Calls f(root, block of v, its layout block) for every block of every root of s that the layout
// holds with the same shape.
template <class F>
void each_layout_block(const PsiLayout& L, const StateBlock& s, F&& f) {
    const std::unordered_map<std::uint64_t, int> at = layout_index(L);
    for (int i = 0; i < s.nroots(); ++i)
        for (std::size_t cc = 0; cc < s.root(i).blk.size(); ++cc)
            for (const BlockVec::Blk& vb : s.root(i).blk[cc].blocks) {
                const auto it = at.find(block_key(static_cast<int>(cc), vb.r0, vb.c0));
                if (it == at.end())
                    continue;
                const PsiLayout::Blk& lb = L.blk[static_cast<std::size_t>(it->second)];
                if (lb.rows != vb.m.rows() || lb.cols != vb.m.cols())
                    continue;
                f(i, vb, lb);
            }
}

// The blocks of a dot-pair vector in (r0, c0) order per dot pair.
void sort_blocks(DotBlockVec& v) {
    for (BlockVec& bv : v.blk)
        std::sort(bv.blocks.begin(), bv.blocks.end(), [](const BlockVec::Blk& a, const BlockVec::Blk& b) {
            return a.r0 != b.r0 ? a.r0 < b.r0 : a.c0 < b.c0;
        });
}

} // namespace

std::vector<double> psi_rows_of(const PsiLayout& L, const StateBlock& s, std::size_t nl, const Distribution& dist) {
    const int k = s.nroots();
    const int np = dist.size(), rank = dist.rank();
    std::vector<double> rows(static_cast<std::size_t>(k) * nl, 0.0);
    const long lo = static_cast<long>(nl) * rank;
    if (!s.part || np <= 1) {
        if (s.part && !s.held)
            return rows;
        each_layout_block(L, s, [&](int i, const BlockVec::Blk& vb, const PsiLayout::Blk& lb) {
            const long a = std::max(lb.off, lo), z = std::min(lb.off + lb.size(), lo + static_cast<long>(nl));
            if (a < z)
                std::copy(vb.m.data().begin() + (a - lb.off),
                          vb.m.data().begin() + (z - lb.off),
                          rows.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(i) * nl) + (a - lo));
        });
        return rows;
    }
    // A part: the runs of each block to the ranks whose slices hold them, as (root, position,
    // count) and the values.
    std::vector<std::vector<double>> to(static_cast<std::size_t>(np));
    const long nlg = static_cast<long>(nl);
    each_layout_block(L, s, [&](int i, const BlockVec::Blk& vb, const PsiLayout::Blk& lb) {
        for (long p = lb.off; p < lb.off + lb.size();) {
            const long r = p / nlg, z = std::min(lb.off + lb.size(), (r + 1) * nlg);
            std::vector<double>& out = to[static_cast<std::size_t>(r)];
            out.push_back(static_cast<double>(i));
            out.push_back(static_cast<double>(p));
            out.push_back(static_cast<double>(z - p));
            out.insert(out.end(), vb.m.data().begin() + (p - lb.off), vb.m.data().begin() + (z - lb.off));
            p = z;
        }
    });
    std::vector<std::size_t> from;
    const std::vector<double> in = exchange(to, dist.axis_comm(Distribution::Axis::All), from);
    for (std::size_t q = 0; q < in.size();) {
        const std::size_t i = static_cast<std::size_t>(in[q]);
        const long p = static_cast<long>(in[q + 1]), n = static_cast<long>(in[q + 2]);
        std::copy(in.begin() + static_cast<std::ptrdiff_t>(q + 3),
                  in.begin() + static_cast<std::ptrdiff_t>(q + 3) + n,
                  rows.begin() + static_cast<std::ptrdiff_t>(i * nl) + (p - lo));
        q += 3 + static_cast<std::size_t>(n);
    }
    return rows;
}

void psi_parts_of(const PsiLayout& L,
                  const double* rows,
                  int k,
                  std::size_t nl,
                  const std::vector<int>& owner,
                  const Distribution& dist,
                  StateBlock& out) {
    const int np = dist.size(), rank = dist.rank();
    const long lo = static_cast<long>(nl) * rank, hi = std::min(lo + static_cast<long>(nl), L.total);
    // the blocks this rank receives, in canonical order, for every root
    out.roots.assign(static_cast<std::size_t>(k), DotBlockVec());
    std::vector<std::vector<double*>> dst(static_cast<std::size_t>(k), std::vector<double*>(L.blk.size(), nullptr));
    for (std::size_t c = 0; c < L.blk.size(); ++c) {
        const std::size_t b = static_cast<std::size_t>(L.canonical(c));
        const PsiLayout::Blk& lb = L.blk[b];
        if (owner[b] != rank)
            continue;
        for (int i = 0; i < k; ++i) {
            BlockVec& bv = out.roots[static_cast<std::size_t>(i)].blk[static_cast<std::size_t>(lb.cc)];
            bv.blocks.push_back({lb.r0, lb.c0, DenseMatrix(lb.rows, lb.cols, 0.0)});
        }
    }
    {
        const std::unordered_map<std::uint64_t, int> at = layout_index(L);
        for (int i = 0; i < k; ++i) {
            DotBlockVec& v = out.roots[static_cast<std::size_t>(i)];
            for (std::size_t cc = 0; cc < v.blk.size(); ++cc)
                for (BlockVec::Blk& blk : v.blk[cc].blocks)
                    dst[static_cast<std::size_t>(i)]
                       [static_cast<std::size_t>(at.at(block_key(static_cast<int>(cc), blk.r0, blk.c0)))] =
                           blk.m.data().data();
        }
    }
    const auto place = [&](int i, long p, long n, const double* x) {
        while (n > 0) {
            const std::size_t b = block_at(L, p);
            const PsiLayout::Blk& lb = L.blk[b];
            const long m = std::min(n, lb.off + lb.size() - p);
            double* d = dst[static_cast<std::size_t>(i)][b];
            if (!d)
                throw std::logic_error("psi_parts_of: a block sent to a rank that does not own it");
            std::copy(x, x + m, d + (p - lb.off));
            p += m;
            x += m;
            n -= m;
        }
    };
    if (np <= 1) {
        for (int i = 0; i < k; ++i)
            if (hi > lo)
                place(i, lo, hi - lo, rows + static_cast<std::size_t>(i) * nl);
    }
    else {
        // the runs of this rank's slice to the owners of their groups, as (root, position, count)
        // and the values
        std::vector<std::vector<double>> to(static_cast<std::size_t>(np));
        for (int i = 0; i < k; ++i) {
            const double* r = rows + static_cast<std::size_t>(i) * nl;
            for (long p = lo; p < hi;) {
                // the run over the following blocks of the same owner
                const std::size_t b0 = block_at(L, p);
                std::size_t e = b0;
                while (e + 1 < L.blk.size() && owner[e + 1] == owner[b0] && L.blk[e + 1].off < hi)
                    ++e;
                const long z = std::min(hi, L.blk[e].off + L.blk[e].size());
                std::vector<double>& o = to[static_cast<std::size_t>(owner[b0])];
                o.push_back(static_cast<double>(i));
                o.push_back(static_cast<double>(p));
                o.push_back(static_cast<double>(z - p));
                o.insert(o.end(), r + (p - lo), r + (z - lo));
                p = z;
            }
        }
        std::vector<std::size_t> from;
        const std::vector<double> in = exchange(to, dist.axis_comm(Distribution::Axis::All), from);
        for (std::size_t q = 0; q < in.size();) {
            const int i = static_cast<int>(in[q]);
            const long p = static_cast<long>(in[q + 1]), n = static_cast<long>(in[q + 2]);
            place(i, p, n, in.data() + q + 3);
            q += 3 + static_cast<std::size_t>(n);
        }
    }
    out.part = np > 1;
    out.held = true;
}

void psi_rows_jitter(const PsiLayout& L,
                     double* rows,
                     std::size_t nl,
                     int rank,
                     double lam,
                     double norm,
                     int bond,
                     int seed,
                     int root) {
    if (!(lam > 0.0 && norm > 1e-8))
        return;
    constexpr std::uint64_t kGolden = 0x9e3779b97f4a7c15ULL;
    const std::uint64_t h0 = kGolden ^ (static_cast<std::uint64_t>(bond) << 20)
                             ^ (static_cast<std::uint64_t>(seed) << 40) ^ (static_cast<std::uint64_t>(root) << 58);
    const double amp = lam * norm / std::sqrt(static_cast<double>(L.total ? L.total : 1));
    // each block's position in the canonical block vector
    std::vector<long> cpos(L.blk.size());
    long acc = 0;
    for (std::size_t c = 0; c < L.blk.size(); ++c) {
        const std::size_t b = static_cast<std::size_t>(L.canonical(c));
        cpos[b] = acc;
        acc += L.blk[b].size();
    }
    const long lo = static_cast<long>(nl) * rank, hi = std::min(lo + static_cast<long>(nl), L.total);
    for (long p = lo; p < hi;) {
        const std::size_t b = block_at(L, p);
        const PsiLayout::Blk& lb = L.blk[b];
        const long z = std::min(hi, lb.off + lb.size());
        for (long q = p; q < z; ++q) {
            // splitmix64 at the element's position in the canonical stream
            std::uint64_t x = h0 + static_cast<std::uint64_t>(cpos[b] + (q - lb.off) + 1) * kGolden;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            x ^= x >> 31;
            rows[q - lo] += amp * (static_cast<double>(x >> 11) * 0x1.0p-52 - 1.0);
        }
        p = z;
    }
}

std::vector<double> psi_norms2(const StateBlock& s, const Distribution& dist) {
    std::vector<double> n(static_cast<std::size_t>(s.nroots()), 0.0);
    for (int i = 0; i < s.nroots(); ++i)
        for (const BlockVec& bv : s.root(i).blk)
            for (const BlockVec::Blk& b : bv.blocks)
                for (const double x : b.m.data())
                    n[static_cast<std::size_t>(i)] += x * x;
    if (s.part && dist.distributed() && !n.empty())
        dist.sum_small(n.data(), n.size());
    return n;
}

std::size_t psi_gather_doubles(const StateBlock& s, const Distribution& dist) {
    double n = 0.0;
    for (const DotBlockVec& r : s.roots)
        n += static_cast<double>(r.stored());
    if (s.part && dist.distributed())
        dist.sum_small(&n, 1);
    return static_cast<std::size_t>(n);
}

void psi_gather(StateBlock& s, const Distribution& dist, const char* what, std::size_t max_doubles) {
    if (!s.part)
        return;
    if (!dist.distributed()) {
        s.part = false;
        return;
    }
    const std::size_t total = psi_gather_doubles(s, dist);
    if (max_doubles > 0 && total > max_doubles)
        throw std::runtime_error(std::string(what) + " needs the whole two-site vector on every rank: "
                                 + std::to_string(total * 8 / 1000000) + " MB, past the limit of "
                                 + std::to_string(max_doubles * 8 / 1000000)
                                 + " MB (psi_gather_share of the host memory); run without it at this bond "
                                   "dimension or raise psi_gather_share");
    // every block of every root as (root, cc, r0, c0, rows, cols) and its values, to every rank
    std::vector<double> mine;
    for (int i = 0; i < s.nroots(); ++i)
        for (std::size_t cc = 0; cc < s.root(i).blk.size(); ++cc)
            for (const BlockVec::Blk& b : s.root(i).blk[cc].blocks) {
                mine.insert(mine.end(),
                            {static_cast<double>(i),
                             static_cast<double>(cc),
                             static_cast<double>(b.r0),
                             static_cast<double>(b.c0),
                             static_cast<double>(b.m.rows()),
                             static_cast<double>(b.m.cols())});
                mine.insert(mine.end(), b.m.data().begin(), b.m.data().end());
            }
    std::vector<std::size_t> from;
    std::vector<double> in = gather_all(mine, dist.axis_comm(Distribution::Axis::All), from);
    mine = std::vector<double>();
    const int k = s.nroots();
    std::vector<DotBlockVec> roots(static_cast<std::size_t>(k));
    for (std::size_t q = 0; q < in.size();) {
        const std::size_t i = static_cast<std::size_t>(in[q]), cc = static_cast<std::size_t>(in[q + 1]);
        const int r0 = static_cast<int>(in[q + 2]), c0 = static_cast<int>(in[q + 3]);
        const int rows = static_cast<int>(in[q + 4]), cols = static_cast<int>(in[q + 5]);
        const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        const auto first = in.begin() + static_cast<std::ptrdiff_t>(q + 6);
        roots[i].blk[cc].blocks.push_back(
            {r0, c0, DenseMatrix(rows, cols, std::vector<double>(first, first + static_cast<std::ptrdiff_t>(n)))});
        q += 6 + n;
    }
    for (DotBlockVec& v : roots)
        sort_blocks(v);
    s.roots = std::move(roots);
    s.part = false;
    s.held = false;
}

DotBlockVec psi_send_blocks(const std::vector<std::vector<std::pair<int, const BlockVec::Blk*>>>& to,
                            const Distribution& dist) {
    const int np = dist.size();
    std::vector<std::vector<double>> buf(static_cast<std::size_t>(np));
    for (int p = 0; p < np && p < static_cast<int>(to.size()); ++p)
        for (const auto& [cc, b] : to[static_cast<std::size_t>(p)]) {
            std::vector<double>& o = buf[static_cast<std::size_t>(p)];
            o.insert(o.end(),
                     {static_cast<double>(cc),
                      static_cast<double>(b->r0),
                      static_cast<double>(b->c0),
                      static_cast<double>(b->m.rows()),
                      static_cast<double>(b->m.cols())});
            o.insert(o.end(), b->m.data().begin(), b->m.data().end());
        }
    std::vector<std::size_t> from;
    const std::vector<double> in = exchange(buf, dist.axis_comm(Distribution::Axis::All), from);
    buf = {};
    // the senders in rank order, so a key's contributions add in that order
    std::map<std::array<int, 3>, DenseMatrix> sum;
    for (std::size_t q = 0; q < in.size();) {
        const int cc = static_cast<int>(in[q]), r0 = static_cast<int>(in[q + 1]), c0 = static_cast<int>(in[q + 2]);
        const int rows = static_cast<int>(in[q + 3]), cols = static_cast<int>(in[q + 4]);
        const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        const double* x = in.data() + q + 5;
        const auto [it, fresh] = sum.try_emplace({cc, r0, c0});
        if (fresh) {
            it->second = DenseMatrix(rows, cols, std::vector<double>(x, x + n));
        }
        else {
            std::vector<double>& d = it->second.data();
            if (d.size() != n)
                throw std::logic_error("psi_send_blocks: two shapes for one block");
            for (std::size_t e = 0; e < n; ++e)
                d[e] += x[e];
        }
        q += 5 + n;
    }
    DotBlockVec out; // the map's order is (cc, r0, c0)
    for (auto& [key, m] : sum)
        out.blk[static_cast<std::size_t>(key[0])].blocks.push_back({key[1], key[2], std::move(m)});
    return out;
}

int psi_piece_dot(const SymmetryRules& rules, int cc, bool env) {
    return env ? cc / rules.n_dot_states : cc % rules.n_dot_states;
}

std::map<std::pair<SZ, int>, int> psi_piece_owners(const SymmetryRules& rules,
                                                   const SZ& target,
                                                   const std::vector<SecRange>& Ls,
                                                   const std::vector<SecRange>& Rs,
                                                   bool env,
                                                   int np) {
    const PsiLayout L = psi_layout_u1(target, Ls, Rs);
    std::map<std::pair<SZ, int>, double> size;
    for (const PsiLayout::Blk& b : L.blk)
        size[{L.grp[static_cast<std::size_t>(b.grp)].q, psi_piece_dot(rules, b.cc, env)}] +=
            static_cast<double>(b.size());
    std::vector<double> cost;
    cost.reserve(size.size());
    for (const auto& kv : size)
        cost.push_back(kv.second);
    const std::vector<int> own = psi_balanced_owners(cost, np);
    std::map<std::pair<SZ, int>, int> out;
    std::size_t i = 0;
    for (const auto& kv : size)
        out.emplace(kv.first, own[i++]);
    return out;
}

std::vector<double> psi_exchange(const std::vector<std::vector<double>>& to,
                                 const Distribution& dist,
                                 std::vector<std::size_t>& from) {
    return exchange(to, dist.axis_comm(Distribution::Axis::All), from);
}

std::vector<int> psi_balanced_owners(const std::vector<double>& cost, int np) {
    std::vector<int> owner(cost.size(), 0);
    if (np <= 1)
        return owner;
    std::vector<int> order(cost.size());
    for (std::size_t g = 0; g < order.size(); ++g)
        order[g] = static_cast<int>(g);
    std::stable_sort(order.begin(), order.end(), [&cost](int a, int b) {
        return cost[static_cast<std::size_t>(a)] > cost[static_cast<std::size_t>(b)];
    });
    std::vector<double> load(static_cast<std::size_t>(np), 0.0);
    for (const int g : order) {
        const std::size_t r = static_cast<std::size_t>(std::min_element(load.begin(), load.end()) - load.begin());
        owner[static_cast<std::size_t>(g)] = static_cast<int>(r);
        load[r] += cost[static_cast<std::size_t>(g)];
    }
    return owner;
}

} // namespace compop
