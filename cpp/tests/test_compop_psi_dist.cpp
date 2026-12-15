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

// The two-site vector at scale: the packed layout keeps exact 64-bit offsets past INT_MAX (synthetic
// sector tables, nothing allocated), the q-group order holds every group contiguous in label order
// and packs and unpacks to the canonical block vector, the block collectives split a block above the
// MPI count into pieces with the same result, and a run in the q-group order agrees with one in the
// canonical order to roundoff. The distributed vector: row slices regroup into the owners' parts and
// back bit for bit, a gather of the parts is the whole vector, the jitter of the slices is the jitter
// of the whole vector, sent blocks add up; runs with the vector distributed after the solve agree
// with whole ones (one and two roots, noise, in and out of core), and the decimation's all-gather of
// the owners' parts gives the same bits as the sum of padded buffers. The device all-to-alls split
// pairs above the MPI count into pieces.
//
// Usage: test_compop_psi_dist [<fcidump> <reference energy> [<truncated fcidump>]]   (any rank count)

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/gpu_layout.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/matvec/psi_layout.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/solver/linear_operator.hpp"
#include "compop/solver/psi_dist.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/noise.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {

// Sector tables of a bond: labels (n, 2sz) for n in [n0, n0 + count) and 2sz in {-1, 1} (odd n) or
// {0} (even n), each of `len` states.
std::vector<SecRange> sectors(int n0, int count, int len) {
    std::vector<SecRange> s;
    int start = 0;
    for (int n = n0; n < n0 + count; ++n)
        for (int sz = (n & 1) ? -1 : 0; sz <= ((n & 1) ? 1 : 0); sz += 2) {
            s.push_back({SZ(n, sz), start, len});
            start += len;
        }
    return s;
}

// The layout's invariants: offsets ascend without gaps from 0 to total, the canonical map is a
// permutation, and in the q-group order every group is contiguous and the groups ascend by label.
void layout_invariants(const PsiLayout& L, const char* what) {
    long off = 0;
    bool ok = true;
    for (const PsiLayout::Blk& b : L.blk) {
        ok = ok && b.off == off;
        off += b.size();
    }
    CHECK(ok);
    CHECK(off == L.total);
    std::vector<int> seen(L.blk.size(), 0);
    for (std::size_t i = 0; i < L.blk.size(); ++i)
        ++seen[static_cast<std::size_t>(L.canonical(i))];
    CHECK(std::all_of(seen.begin(), seen.end(), [](int x) { return x == 1; }));
    long glen = 0;
    for (const PsiLayout::Group& g : L.grp)
        glen += g.len;
    CHECK(glen == L.total);
    if (L.order != PsiOrder::QGroup)
        return;
    for (std::size_t g = 0; g < L.grp.size(); ++g) {
        const PsiLayout::Group& G = L.grp[g];
        CHECK(G.b0 < G.b1);
        CHECK(L.blk[static_cast<std::size_t>(G.b0)].off == G.off);
        long len = 0;
        for (int b = G.b0; b < G.b1; ++b) {
            CHECK(L.blk[static_cast<std::size_t>(b)].grp == static_cast<int>(g));
            len += L.blk[static_cast<std::size_t>(b)].size();
        }
        CHECK(len == G.len);
        if (g > 0)
            CHECK(L.grp[g - 1].q < G.q && L.grp[g - 1].b1 == G.b0);
    }
    std::printf("  %s: %zu blocks, %zu groups, %ld doubles\n", what, L.blk.size(), L.grp.size(), L.total);
}

// Offsets past INT_MAX, from sector tables alone: sectors of 60 000 states make blocks of 3.6e9
// doubles, every offset after the first block passes 32 bits.
void layout_past_int_max() {
    const std::vector<SecRange> Ls = sectors(4, 3, 60000), Rs = sectors(2, 3, 60000);
    const SZ target(8, 0);
    for (const PsiOrder order : {PsiOrder::Canonical, PsiOrder::QGroup}) {
        const PsiLayout L = psi_layout_u1(target, Ls, Rs, order);
        layout_invariants(L, order == PsiOrder::QGroup ? "q-group order past INT_MAX" : "canonical order past INT_MAX");
        CHECK(L.total > static_cast<long>(INT_MAX));
        CHECK(L.blk.back().off > static_cast<long>(INT_MAX));
        long want = 0;
        for (const PsiLayout::Blk& b : L.blk)
            want += 3600000000L;
        CHECK(L.total == want);
        // the wide position of the last element of the last block, two columns
        const PsiLayout::Blk& last = L.blk.back();
        const std::size_t w = L.wide_pos(static_cast<int>(L.blk.size()) - 1, 2, 1, last.rows - 1, last.cols - 1);
        CHECK(w == 2 * static_cast<std::size_t>(L.total) - 1);
        // the slices of the distributed Davidson
        const std::size_t nl = row_slice_len(L.total, 7);
        CHECK(nl * 7 >= static_cast<std::size_t>(L.total) && (nl - 1) * 7 < static_cast<std::size_t>(L.total));
        const BlockLayout bl{3, nl};
        CHECK(bl.span(L.total) == 3 * nl * 7);
        CHECK(bl.pos(2, static_cast<std::size_t>(L.total) - 1)
              == (static_cast<std::size_t>(L.total) - 1) / nl * 3 * nl + 2 * nl
                     + (static_cast<std::size_t>(L.total) - 1) % nl);
        // the working set of the subspace grows with the length, not modulo 2^32
        CHECK(dav_working_bytes(8, L.total, 1) > dav_working_bytes(8, static_cast<long>(INT_MAX), 1));
    }
}

// A small bond: the q-group order against the canonical one on the same random vector.
void qgroup_round_trip() {
    const std::vector<SecRange> Ls = sectors(2, 4, 3), Rs = sectors(1, 4, 2);
    const SZ target(6, 0);
    const PsiLayout C = psi_layout_u1(target, Ls, Rs, PsiOrder::Canonical);
    const PsiLayout Q = psi_layout_u1(target, Ls, Rs, PsiOrder::QGroup);
    layout_invariants(C, "canonical order");
    layout_invariants(Q, "q-group order");
    CHECK(C.total == Q.total && C.blk.size() == Q.blk.size() && C.grp.size() == Q.grp.size());
    CHECK(C.canon.empty() && !Q.canon.empty());
    // the same group label per block in both orders
    for (std::size_t i = 0; i < C.blk.size(); ++i) {
        const PsiLayout::Blk& a = C.blk[i];
        const PsiLayout::Blk& b = Q.blk[static_cast<std::size_t>(Q.canonical(i))];
        CHECK(a.cc == b.cc && a.li == b.li && a.rj == b.rj && a.rows == b.rows && a.cols == b.cols);
        CHECK(C.grp[static_cast<std::size_t>(a.grp)].q == Q.grp[static_cast<std::size_t>(b.grp)].q);
        // the group label is the sys dot-extended label
        const SZ q = Ls[static_cast<std::size_t>(a.li)].q + symmetry_rules(SymMode::U1).dot_qn(a.cc / 4);
        CHECK(C.grp[static_cast<std::size_t>(a.grp)].q == q);
    }
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> pc(static_cast<std::size_t>(C.total));
    for (double& x : pc)
        x = u(rng);
    const DotBlockVec v = C.unpack(pc);
    const std::vector<double> pq = Q.pack(v);
    const DotBlockVec w = Q.unpack(pq);
    bool same = true;
    for (std::size_t cc = 0; cc < v.blk.size(); ++cc) {
        same = same && v.blk[cc].blocks.size() == w.blk[cc].blocks.size();
        for (std::size_t k = 0; same && k < v.blk[cc].blocks.size(); ++k) {
            const BlockVec::Blk& a = v.blk[cc].blocks[k];
            const BlockVec::Blk& b = w.blk[cc].blocks[k];
            same = a.r0 == b.r0 && a.c0 == b.c0 && a.m.data() == b.m.data();
        }
    }
    CHECK(same); // the canonical block vector, bit for bit
    CHECK(C.pack(w) == pc);
    // the wide layout of three columns through slices of 5
    const int a = 3;
    const BlockLayout l{a, 5};
    std::vector<double> X(l.span(Q.total)), Y(l.span(Q.total), -1.0), wide(static_cast<std::size_t>(a * Q.total));
    for (double& x : X)
        x = u(rng);
    Q.gather_wide(X.data(), l, wide.data());
    Q.scatter_wide(wide.data(), l, Y.data());
    bool back = true;
    for (int i = 0; i < a; ++i)
        for (std::size_t j = 0; j < static_cast<std::size_t>(Q.total); ++j)
            back = back && Y[l.pos(i, j)] == X[l.pos(i, j)];
    CHECK(back);
}

// The device all-to-alls with every pair's count and offset above the MPI count: the staged paths (the
// default stream's copies and the collective lane's) and the transport of the communicator send the
// pairs in pieces and deliver what the pairs hold.
void device_alltoallv_in_pieces() {
    if (!gpu_available())
        return;
    // a card per rank, as a run selects it, and the device collectives
    compop_gpu_setup(kGpuDeviceAuto, true, true);
    compop_nccl_bootstrap();
    const Comm& c = compop_mpi();
    const std::size_t up = static_cast<std::size_t>(c.size);
    std::vector<std::size_t> so(up), sn(up), ro(up), rn(up);
    std::size_t ns = 0, nr = 0;
    for (std::size_t p = 0; p < up; ++p) {
        sn[p] = (static_cast<std::size_t>(c.rank) + p) % 5 + 3;
        rn[p] = (p + static_cast<std::size_t>(c.rank)) % 5 + 3;
        so[p] = ns;
        ro[p] = nr;
        ns += sn[p];
        nr += rn[p];
    }
    std::vector<double> out(ns), want(nr);
    for (std::size_t p = 0; p < up; ++p) {
        for (std::size_t j = 0; j < sn[p]; ++j)
            out[so[p] + j] = c.rank * 1000.0 + static_cast<double>(p) * 10.0 + static_cast<double>(j);
        for (std::size_t j = 0; j < rn[p]; ++j)
            want[ro[p] + j] = static_cast<double>(p) * 1000.0 + c.rank * 10.0 + static_cast<double>(j);
    }
    double* d_send = gpu_region_scratch_slot(ns, 0);
    double* d_recv = gpu_region_scratch_slot(nr, 1);
    gpu_region_upload(d_send, out.data(), ns);
    for (int path = 0; path < 3; ++path) {
        gpu_region_zero(d_recv, nr);
        compop_set_mpi_count_max(2);
        if (path < 2)
            gpu_alltoallv_region_mpi(d_send, so, sn, d_recv, ro, rn, c, /*on_lane=*/path == 1);
        else
            gpu_alltoallv_region(d_send, so, sn, d_recv, ro, rn, c);
        compop_set_mpi_count_max(0);
        std::vector<double> in(nr);
        gpu_region_download(in.data(), d_recv, nr);
        CHECK(in == want);
    }
    gpu_region_scratch_trim(0);
}

// The block collectives in pieces of 3 doubles against one call: integer values, so the sums are
// exact in any order.
void collectives_in_pieces() {
    const Comm& c = compop_mpi();
    const int np = c.size;
    const std::size_t n_loc = 11;
    std::vector<double> send(n_loc * static_cast<std::size_t>(np)), slice(n_loc);
    for (std::size_t i = 0; i < send.size(); ++i)
        send[i] = static_cast<double>((c.rank + 1) * 1000 + static_cast<int>(i));
    std::vector<double> one(n_loc), pieces(n_loc), full1(n_loc * static_cast<std::size_t>(np)),
        full2(n_loc * static_cast<std::size_t>(np));
    compop_reduce_scatter_doubles(send.data(), one.data(), n_loc, c);
    std::vector<double> mine(send.begin(), send.begin() + static_cast<long>(n_loc));
    compop_allgather_doubles(mine.data(), full1.data(), n_loc, c);
    compop_set_mpi_count_max(3);
    compop_reduce_scatter_doubles(send.data(), pieces.data(), n_loc, c);
    compop_allgather_doubles(mine.data(), full2.data(), n_loc, c);
    compop_set_mpi_count_max(0);
    CHECK(one == pieces);
    CHECK(full1 == full2);
    // an all-to-all of counts that depend on the pair, in one call and in pieces of 2
    {
        const std::size_t up = static_cast<std::size_t>(np);
        std::vector<std::size_t> so(up), sn(up), ro(up), rn(up);
        std::size_t ns = 0, nr = 0;
        for (std::size_t p = 0; p < up; ++p) {
            sn[p] = (static_cast<std::size_t>(c.rank) + p) % 5 + 1;
            rn[p] = sn[p];
            so[p] = ns;
            ro[p] = nr;
            ns += sn[p];
            nr += rn[p];
        }
        std::vector<double> out(ns), in1(nr), in2(nr);
        for (std::size_t p = 0; p < up; ++p)
            for (std::size_t j = 0; j < sn[p]; ++j)
                out[so[p] + j] = c.rank * 1000.0 + static_cast<double>(p) * 10.0 + static_cast<double>(j);
        compop_alltoallv_doubles_large(out.data(), so, sn, in1.data(), ro, rn, c);
        compop_set_mpi_count_max(2);
        compop_alltoallv_doubles_large(out.data(), so, sn, in2.data(), ro, rn, c);
        compop_set_mpi_count_max(0);
        CHECK(in1 == in2);
        bool ok = true;
        for (std::size_t p = 0; p < up; ++p)
            for (std::size_t j = 0; j < rn[p]; ++j)
                ok = ok && in1[ro[p] + j] == static_cast<double>(p) * 1000.0 + c.rank * 10.0 + static_cast<double>(j);
        CHECK(ok);
    }
    // the reference by hand
    for (std::size_t i = 0; i < n_loc; ++i) {
        double want = 0.0;
        for (int r = 0; r < np; ++r)
            want +=
                static_cast<double>((r + 1) * 1000 + static_cast<int>(static_cast<std::size_t>(c.rank) * n_loc + i));
        CHECK(one[i] == want);
    }
    for (int r = 0; r < np; ++r)
        for (std::size_t i = 0; i < n_loc; ++i)
            CHECK(full2[static_cast<std::size_t>(r) * n_loc + i]
                  == static_cast<double>((r + 1) * 1000 + static_cast<int>(i)));
}

// The distributed vector's moves on a small bond, the same random state on every rank.
void parts_round_trip() {
    const Comm& c = compop_mpi();
    const std::vector<SecRange> Ls = sectors(2, 4, 3), Rs = sectors(1, 4, 2);
    const SZ target(6, 0);
    Dist1D dist(symmetry_rules(SymMode::U1), c);
    // whole groups, and the pieces of the env (c1) and the sys (c2) density, in both orders
    for (int cut = 0; cut < 6; ++cut) {
        const PsiOrder order = cut % 2 == 0 ? PsiOrder::QGroup : PsiOrder::Canonical;
        const int split = cut / 2; // 0: whole groups, 1: env pieces, 2: sys pieces
        const PsiLayout L = psi_layout_u1(target, Ls, Rs, order);
        std::mt19937 rng(11);
        std::uniform_real_distribution<double> u(-1.0, 1.0);
        std::vector<double> packed(static_cast<std::size_t>(L.total));
        for (double& x : packed)
            x = u(rng);
        StateBlock whole;
        whole.roots = {L.unpack(packed), L.unpack(packed)};
        for (double& x : whole.roots[1].blk[0].blocks.front().m.data())
            x = -x;
        whole.weights = {0.5, 0.5};
        const std::size_t nl = dist.vector_slice_len(L.total);
        const std::vector<double> rows = psi_rows_of(L, whole, nl, dist);
        CHECK(rows.size() == 2 * nl);
        // the groups by size over the ranks, or the pieces
        std::vector<double> size(L.grp.size());
        for (std::size_t g = 0; g < size.size(); ++g)
            size[g] = static_cast<double>(L.grp[g].len);
        const std::vector<int> gown = psi_balanced_owners(size, c.size);
        const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
        const auto piece = psi_piece_owners(u1, target, Ls, Rs, split == 1, c.size);
        std::vector<int> owner(L.blk.size());
        for (std::size_t b = 0; b < L.blk.size(); ++b)
            owner[b] = split == 0 ? gown[static_cast<std::size_t>(L.blk[b].grp)]
                                  : piece.at({L.grp[static_cast<std::size_t>(L.blk[b].grp)].q,
                                              psi_piece_dot(u1, L.blk[b].cc, split == 1)});
        StateBlock parts;
        parts.weights = whole.weights;
        psi_parts_of(L, rows.data(), 2, nl, owner, dist, parts);
        // every block of a part is one of this rank's, and every one of this rank's is there
        std::size_t held = 0, want = 0;
        bool mine = true;
        for (const DotBlockVec& r : parts.roots)
            for (std::size_t cc = 0; cc < r.blk.size(); ++cc)
                for (const BlockVec::Blk& b : r.blk[cc].blocks)
                    for (std::size_t lb = 0; lb < L.blk.size(); ++lb)
                        if (L.blk[lb].cc == static_cast<int>(cc) && L.blk[lb].r0 == b.r0 && L.blk[lb].c0 == b.c0) {
                            mine = mine && owner[lb] == c.rank;
                            ++held;
                        }
        for (const int o : owner)
            want += o == c.rank ? 2 : 0;
        CHECK(mine && held == want);
        CHECK(parts.held && parts.part == (c.size > 1));
        const std::vector<double> back = psi_rows_of(L, parts, nl, dist);
        CHECK(back == rows);
        const std::vector<double> n2 = psi_norms2(parts, dist), w2 = psi_norms2(whole, dist);
        CHECK(std::fabs(n2[0] - w2[0]) < 1e-12 * w2[0] && std::fabs(n2[1] - w2[1]) < 1e-12 * w2[1]);
        StateBlock gathered = parts;
        psi_gather(gathered, dist, "the test");
        bool same = !gathered.part && gathered.nroots() == 2;
        for (int i = 0; same && i < 2; ++i)
            for (std::size_t cc = 0; cc < whole.root(i).blk.size(); ++cc) {
                const auto& a = whole.root(i).blk[cc].blocks;
                const auto& b = gathered.root(i).blk[cc].blocks;
                same = same && a.size() == b.size();
                for (std::size_t k = 0; same && k < a.size(); ++k)
                    same = a[k].r0 == b[k].r0 && a[k].c0 == b[k].c0 && a[k].m.data() == b[k].m.data();
            }
        CHECK(same);
        // a gather past its limit stops every rank
        bool refused = false;
        try {
            StateBlock g2 = parts;
            psi_gather(g2, dist, "the test", 10);
        }
        catch (const std::exception&) {
            refused = true;
        }
        CHECK(refused == (c.size > 1));
        // the jitter of the slices against the jitter of the whole vector
        DotBlockVec jw = whole.root(1);
        noise_jitter(jw, 1e-3, 0.7, 3, 5, 1);
        std::vector<double> jr(rows.begin() + static_cast<long>(nl), rows.end());
        psi_rows_jitter(L, jr.data(), nl, c.rank, 1e-3, 0.7, 3, 5, 1);
        StateBlock jws;
        jws.roots = {jw};
        jws.weights = {1.0};
        CHECK(psi_rows_of(L, jws, nl, dist) == jr);
    }
    // sent blocks add up in rank order: every rank sends its rank + 1 to rank 0 under one key
    BlockVec::Blk b{0, 0, DenseMatrix(1, 2, std::vector<double>{static_cast<double>(c.rank + 1), 1.0})};
    std::vector<std::vector<std::pair<int, const BlockVec::Blk*>>> to(static_cast<std::size_t>(c.size));
    to[0].push_back({3, &b});
    const DotBlockVec got = psi_send_blocks(to, dist);
    if (c.rank == 0) {
        CHECK(got.blk[3].blocks.size() == 1);
        CHECK(got.blk[3].blocks.front().m.data()[0] == c.size * (c.size + 1) / 2.0);
        CHECK(got.blk[3].blocks.front().m.data()[1] == static_cast<double>(c.size));
    }
    else {
        CHECK(got.empty());
    }
}

RunResult solve(const FCIDUMP& fd, int max_bond, int qgroup) {
    RunOptions o = RunOptions::from_env();
    o.gpu = true; // the device path where there is one, the host one otherwise
    o.cfg.psi_qgroup = qgroup;
    return run_dmrg(fd, fd.nelec, fd.ms2, max_bond, 4, o);
}

// The q-group order against the canonical one, truncated (the bases depend on every number) and
// lossless.
void runs_agree(const FCIDUMP& fd, double ref) {
    const bool root = compop_mpi().root();
    for (const int M : {8, 64}) {
        const RunResult c = solve(fd, M, 0), q = solve(fd, M, 1);
        CHECK(c.sweep_energies.size() == q.sweep_energies.size());
        double de = 0.0;
        for (std::size_t s = 0; s < std::min(c.sweep_energies.size(), q.sweep_energies.size()); ++s)
            de = std::max(de, std::fabs(c.sweep_energies[s] - q.sweep_energies[s]));
        CHECK(de < 1e-8);
        CHECK(std::fabs(c.discarded - q.discarded) < 1e-8);
        if (M == 64)
            CHECK(std::fabs(q.energy - ref) < 1e-8);
        if (root)
            std::printf("  M=%d: canonical %.12f, q-group %.12f (max sweep dE %.1e)\n", M, c.energy, q.energy, de);
    }
}

// A run with the vector distributed or whole, the decimation's share by gather or by sum, and
// checkpoints in `ckpt` (empty: none) written by all ranks or by rank 0.
RunResult solve_dist(const FCIDUMP& fd,
                     int max_bond,
                     int dist,
                     int gather,
                     int roots,
                     bool noise,
                     bool ooc,
                     const std::string& ckpt = "",
                     int ckpt_parallel = 1,
                     int split = 1,
                     int profiling = 0) {
    RunOptions o = RunOptions::from_env();
    o.gpu = true;
    o.profiling = profiling;
    o.ooc = ooc;
    o.cfg.psi_dist = dist;
    o.cfg.psi_split = split;
    o.cfg.dec_gather = gather;
    o.cfg.ckpt_parallel = ckpt_parallel;
    o.nroots = roots;
    o.checkpoint_dir = ckpt;
    if (noise)
        o.noise = {1e-4, 1e-5};
    return run_dmrg(fd, fd.nelec, fd.ms2, max_bond, 4, o);
}

// The bytes of a file (empty when it cannot be read).
std::string file_bytes(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// Two files of equal length compared byte for byte: the number of doubles that differ only in the
// sign of a zero (a little-endian -0.0 against +0.0: seven zero bytes, then 0x80 against 0x00), and the
// number of differing bytes that are not part of such a pair. Lengths that differ count as one.
struct ByteDiff {
    long zero_signs = 0, other = 0;
};
ByteDiff byte_diff(const std::string& a, const std::string& b) {
    ByteDiff d;
    if (a.size() != b.size()) {
        d.other = 1;
        return d;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] == b[i])
            continue;
        const auto x = static_cast<unsigned char>(a[i]), y = static_cast<unsigned char>(b[i]);
        bool zero_pair = (x | y) == 0x80 && (x ^ y) == 0x80 && i >= 7;
        for (std::size_t j = i - (zero_pair ? 7 : 0); zero_pair && j < i; ++j)
            zero_pair = a[j] == 0 && b[j] == 0;
        if (zero_pair)
            ++d.zero_signs;
        else
            ++d.other;
    }
    return d;
}

// Distributed against whole, at a bond dimension that ends with every state kept: a truncated N2 run
// cuts through degenerate pi pairs, and roundoff (any other order of the sums) picks the kept states.
// The early sweeps still truncate, so they agree only to the Davidson tolerance.
void dist_runs_agree(const FCIDUMP& fd, int max_bond) {
    const bool root = compop_mpi().root();
    struct Case {
        int roots;
        bool noise, ooc;
        int split;
    };
    for (const Case k : {Case{1, false, true, 1},
                         Case{1, false, true, 0},
                         Case{1, false, false, 1},
                         Case{2, false, true, 1},
                         Case{1, true, true, 1}}) {
        const RunResult w = solve_dist(fd, max_bond, 0, 1, k.roots, k.noise, k.ooc);
        const RunResult d = solve_dist(fd, max_bond, 1, 1, k.roots, k.noise, k.ooc, "", 1, k.split);
        double de = 0.0;
        CHECK(w.sweep_energies.size() == d.sweep_energies.size());
        for (std::size_t s = 0; s < std::min(w.sweep_energies.size(), d.sweep_energies.size()); ++s)
            de = std::max(de, std::fabs(w.sweep_energies[s] - d.sweep_energies[s]));
        CHECK(de < 1e-4);
        CHECK(std::fabs(w.energy - d.energy) < 1e-8);
        CHECK(std::fabs(w.discarded - d.discarded) < 1e-8);
        if (root)
            std::printf(
                "  M=%d roots %d noise %d ooc %d split %d: whole %.12f, distributed %.12f (max sweep dE %.1e)\n",
                max_bond,
                k.roots,
                k.noise ? 1 : 0,
                k.ooc ? 1 : 0,
                k.split,
                w.energy,
                d.energy,
                de);
    }
    // profiling 2 prints the per-bond lines on rank 0 only; every collective under them still runs
    // on all ranks, so the run ends with the energies of profiling 0
    {
        const RunResult p0 = solve_dist(fd, max_bond, 1, 1, 1, false, true);
        const RunResult p2 = solve_dist(fd, max_bond, 1, 1, 1, false, true, "", 1, 1, 2);
        CHECK(p0.sweep_energies.size() == p2.sweep_energies.size());
        for (std::size_t s = 0; s < std::min(p0.sweep_energies.size(), p2.sweep_energies.size()); ++s)
            CHECK(std::fabs(p0.sweep_energies[s] - p2.sweep_energies[s]) < 1e-4);
        CHECK(std::fabs(p0.energy - p2.energy) < 1e-8);
        if (root)
            std::printf("  profiling 2: %.12f, profiling 0: %.12f\n", p2.energy, p0.energy);
    }
    // the decimation's share: gather against sum, bit for bit; the checkpoint written by every rank
    // against one written by rank 0, file for file and value for value (the share by sum adds +0.0 to
    // the owner's entries, so a -0.0 of an eigenvector may come back as +0.0)
    const std::filesystem::path base =
        std::filesystem::path(std::getenv("COMPOP_SCRATCH") ? std::getenv("COMPOP_SCRATCH") : ".")
        / ("psi_dist_ckpt_" + std::to_string(compop_mpi().size));
    const RunResult s = solve_dist(fd, max_bond, 1, 0, 1, false, true, (base / "one").string(), 0);
    const RunResult g = solve_dist(fd, max_bond, 1, 1, 1, false, true, (base / "all").string(), 1);
    CHECK(s.sweep_energies == g.sweep_energies && s.discarded == g.discarded);
    if (root) {
        int files = 0, same = 0;
        for (const auto& e : std::filesystem::directory_iterator(base / "one")) {
            ++files;
            const std::filesystem::path other = base / "all" / e.path().filename();
            const ByteDiff d =
                std::filesystem::exists(other) ? byte_diff(file_bytes(e.path()), file_bytes(other)) : ByteDiff{0, 1};
            if (d.other == 0)
                ++same;
            if (d.zero_signs > 0 || d.other > 0)
                std::printf("  checkpoint file %s: %ld doubles differ only in the sign of a zero, %ld other bytes\n",
                            e.path().filename().c_str(),
                            d.zero_signs,
                            d.other);
            if (d.other > 0)
                std::printf("  checkpoint file %s differs (%ju bytes by rank 0, %jd by every rank)\n",
                            e.path().filename().c_str(),
                            static_cast<std::uintmax_t>(std::filesystem::file_size(e.path())),
                            std::filesystem::exists(other)
                                ? static_cast<std::intmax_t>(std::filesystem::file_size(other))
                                : std::intmax_t{-1});
        }
        int files_all = 0;
        for ([[maybe_unused]] const auto& e : std::filesystem::directory_iterator(base / "all"))
            ++files_all;
        CHECK(files > 2 && same == files && files_all == files);
        std::printf("  dec share by sum %.12f, by gather %.12f; checkpoint %d files, %d the same\n",
                    s.energy,
                    g.energy,
                    files,
                    same);
        std::error_code ec;
        std::filesystem::remove_all(base, ec);
    }
}

} // namespace

int main(int argc, char** argv) {
    const bool root = compop_mpi().root();
    if (root)
        std::printf("layout past INT_MAX\n");
    layout_past_int_max();
    if (root)
        std::printf("q-group order\n");
    qgroup_round_trip();
    if (root)
        std::printf("block collectives in pieces (%d ranks)\n", compop_mpi().size);
    collectives_in_pieces();
    if (root)
        std::printf("device all-to-alls in pieces\n");
    device_alltoallv_in_pieces();
    if (root)
        std::printf("distributed vector moves\n");
    parts_round_trip();
    compop_set_mpi_count_max(5); // the regroup and the gather in pieces
    parts_round_trip();
    compop_set_mpi_count_max(0);
    if (argc >= 3) {
        const FCIDUMP fd = read_fcidump(argv[1]);
        if (root)
            std::printf("runs in both orders: %s\n", argv[1]);
        runs_agree(fd, std::atof(argv[2]));
    }
    if (argc >= 4) {
        const FCIDUMP fd = read_fcidump(argv[3]);
        if (root)
            std::printf("distributed against whole: %s\n", argv[3]);
        dist_runs_agree(fd, 160);
    }
    int fails = dmrg_test::failures();
    compop_allreduce_max(fails);
    if (root)
        std::printf(fails ? "FAILED\n" : "all checks passed\n");
    return fails ? 1 : 0;
}
