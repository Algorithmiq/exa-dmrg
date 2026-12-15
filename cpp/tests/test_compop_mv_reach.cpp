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

// The matvec in reach form (Config::mv_reach). On bond plans of N2 whose two-index terms apply row
// ranges of their complementary operators (as the cells do, a different range on every rank): what
// a plan reads and writes (plan_reach) covers every read and write of its entries and no more than
// the rectangles; the plan in reach form replays on the compact buffers to the same σ, bit for bit
// on the host and on the device; the parts apply over all ranks (the exchanges of the compact input
// and output) gives the sum of the ranks' σ in every part, and so does a share inside the writes
// delivered like σ (the term-sliced diagonal); the cell reach of the expander lies between the cells
// and the vector, and at one rank within what the plan reads. Row boxes on the same bond plans,
// every term restricted to a box: the boxes add up to σ and the diagonal, the device executor agrees
// with the host replay, and a box of the panel form reads and writes only its panels. The same box
// plans with slots that hold only the window of each operand their entries read (MatvecPlan::op_win)
// give the same σ in the host replay (bit for bit), the host executor and the device, also when a
// panel store hands the windows over (take_panels), through build_comp, and on the device from a bond
// context that holds the windows; build_comp also on every box a bond short of keys takes in place of the
// requested one. Runs in reach form and with row boxes agree with runs without them: every bond above one
// rank (1D), the bonds by cells on 2D grids and boxes of several shapes, bonds on a box the planner chose
// in place of the requested one, one and two roots, untruncated (the final energy and discarded weight).
// The fine cut of a box (Distribution::fine_cut) puts each column's parts inside its panel and every row of
// every sector in exactly one column's part.
//
// Usage: test_compop_mv_reach [<n2 fcidump> [<states of the K panel blocks>]]   (any rank count)

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/gpu_layout.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/heff/comp.hpp"
#include "compop/heff/term_emit.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/matvec/expander.hpp"
#include "compop/matvec/panels.hpp"
#include "compop/matvec/psi_layout.hpp"
#include "compop/matvec/reach.hpp"
#include "compop/matvec/windows.hpp"
#include "compop/memory/shape.hpp"
#include "compop/solver/vec_parts.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/store/residency.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/util/config.hpp"
#include "compop/util/lawcount.hpp"
#include "test_run.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {

const SymmetryRules& u1 = symmetry_rules(SymMode::U1);

std::vector<int> complement(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi)
            v.push_back(o);
    return v;
}

// The Mmax states whose particle number lies closest to the block's share of the electrons.
RenormBlock cap_block(RenormBlock blk, int Mmax, double n_fill) {
    if (blk.dim() <= Mmax)
        return blk;
    std::vector<int> order(static_cast<std::size_t>(blk.dim()));
    for (int i = 0; i < blk.dim(); ++i)
        order[static_cast<std::size_t>(i)] = i;
    auto cost = [&](int i) {
        const SZ& q = blk.qn[static_cast<std::size_t>(i)];
        return std::fabs(q.n - n_fill) + 0.25 * std::abs(q.two_sz);
    };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return cost(a) < cost(b); });
    std::vector<int> keep(order.begin(), order.begin() + Mmax);
    std::sort(keep.begin(), keep.end());
    DenseMatrix C(blk.dim(), static_cast<int>(keep.size()), 0.0);
    for (int col = 0; col < static_cast<int>(keep.size()); ++col)
        C(keep[static_cast<std::size_t>(col)], col) = 1.0;
    return truncate_block(u1, blk, C);
}

double rel_dev(const std::vector<double>& ref, const std::vector<double>& got) {
    double d = 0.0, m = 0.0;
    for (std::size_t q = 0; q < ref.size(); ++q) {
        d = std::max(d, std::fabs(ref[q] - got[q]));
        m = std::max(m, std::fabs(ref[q]));
    }
    return m > 0.0 ? d / m : d;
}

// The compact input of a plan in reach form from a whole vector, and its compact output into one.
std::vector<double> compact_in(const VecReach& v, const std::vector<double>& psi) {
    std::vector<double> c(static_cast<std::size_t>(v.in_n));
    for (std::size_t i = 0; i < v.in_off.size(); ++i)
        std::copy(psi.begin() + v.in_off[i], psi.begin() + v.in_off[i] + v.in_len[i], c.begin() + v.in_pos[i]);
    return c;
}
std::vector<double> whole_out(const VecReach& v, const std::vector<double>& c, long n) {
    std::vector<double> s(static_cast<std::size_t>(n), 0.0);
    for (std::size_t i = 0; i < v.out_off.size(); ++i)
        std::copy(c.begin() + v.out_pos[i], c.begin() + v.out_pos[i] + v.out_len[i], s.begin() + v.out_off[i]);
    return s;
}

// Row ranges of the complementary block for the two-index terms: of every sector the share
// [r / parts, (r + 1) / parts) of its rows (part r of `parts`).
std::shared_ptr<KeepRows> share_rows(const std::vector<SecRange>& secs, int r, int parts) {
    auto k = std::make_shared<KeepRows>();
    for (const SecRange& s : secs) {
        k->lo.push_back(static_cast<int>(static_cast<long>(s.len) * r / parts));
        k->hi.push_back(static_cast<int>(static_cast<long>(s.len) * (r + 1) / parts));
    }
    return k;
}

// Bond plans of N2, every rank building the whole bond on its own: the two-index terms masked to
// this rank's share of the complementary block's rows (part `rank` of `np`), so the plans differ
// between the ranks and the sum of their σ over the ranks is one σ of those terms plus np of the
// others.
void reach_plans(const FCIDUMP& fd) {
    const Comm& c = compop_mpi();
    const bool dev = gpu_available();
    const Config saved = compop_cfg();
    Config cfg = saved;
    int plans = 0;
    double worst_host = 0.0, worst_dev = 0.0, worst_parts = 0.0, worst_share = 0.0;
    long narrow = 0, reach_fail = 0;
    {
        CommScope alone(compop_mpi_self());
        dmrg_test::TestRun own(SymMode::U1);
        const RunContext& run = own.ctx;
        const int K = fd.norb;
        const Integrals ints{&fd};
        const DenseMatrix none;
        const double fill = static_cast<double>(fd.nelec) / K;
        for (const int b : {2, K / 2}) {
            RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
            for (int p = 1; p <= b - 1; ++p)
                L = cap_block(grow_renorm(run, L, p, ints, complement(K, 0, p), none), 24, fill * (p + 1));
            RenormBlock R = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
            for (int q = K - 2; q >= b + 2; --q)
                R = cap_block(grow_renorm_left(run, R, q, ints, complement(K, q, K - 1), none), 24, fill * (K - q));
            for (const bool sys_normal : {true, false}) {
                CompH h = build_comp(run, L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, true);
                // the two-index family (cost key class 0) on this rank's rows of the complementary side
                const int side = sys_normal ? 1 : 0;
                const auto keep = share_rows(sys_normal ? h.envSecs : h.sysSecs, c.rank, c.size);
                for (HTerm& t : h.terms)
                    if (t.cost_key >= 0 && t.cost_key % 8 == 0) {
                        t.keep_side = static_cast<signed char>(side);
                        t.keep = keep;
                    }
                CompMatvec mv;
                mv.build(run, std::move(h));
                mv.set_chunk_budget(4096);
                cfg.mv_windows = 2;
                cfg.mv_window_doubles = 0;
                compop_cfg_set(cfg);
                const MatvecPlan full = mv.make_device_plan();
                CHECK(full.windowed() && full.vw.count() == 1);
                if (!full.windowed() || full.vw.count() != 1)
                    continue;
                const long n = full.total_psi;
                // what the plan touches: within the rectangles, every entry inside
                const PlanReach pr = plan_reach(full);
                CHECK(pr.in_exact <= pr.in_box && pr.in_box <= n && pr.out_exact <= pr.out_box && pr.out_box <= n);
                // the cell reach of the expander bounds what this rank's plan reads of the blocks with cells
                const auto* u1x = dynamic_cast<const U1ChainExpander*>(mv.expander());
                CHECK(u1x != nullptr);
                MatvecPlan rp = full;
                make_reach_plan(rp);
                CHECK(rp.reach.on && rp.reach.in_n == pr.in_box && rp.reach.out_n == pr.out_box);
                narrow += rp.sub_blocks ? 1 : 0;
                std::mt19937 rng(static_cast<unsigned>(n + 7 * b + (sys_normal ? 1 : 0)));
                std::uniform_real_distribution<double> u(-1.0, 1.0);
                std::vector<double> psi(static_cast<std::size_t>(n));
                for (double& v : psi)
                    v = u(rng);
                const std::vector<double> ref = replay_plan_host(full, psi);
                // the reach plan on the compact buffers, on the host
                const std::vector<double> got = whole_out(rp.reach, replay_plan_host(rp, compact_in(rp.reach, psi)), n);
                worst_host = std::max(worst_host, rel_dev(ref, got));
                if (dev) {
                    {
                        GpuExecutor g0(full, nullptr, 1);
                        std::vector<double> sig(static_cast<std::size_t>(n), -2.0);
                        g0.apply_host(psi.data(), sig.data());
                        worst_dev = std::max(worst_dev, rel_dev(ref, sig));
                    }
                    GpuExecutor gx(rp, nullptr, 1);
                    std::vector<double> sig(static_cast<std::size_t>(n), -2.0);
                    gx.apply_host(psi.data(), sig.data());
                    worst_dev = std::max(worst_dev, rel_dev(ref, sig));
                    // the parts over all ranks: their part of the sum of every rank's σ
                    MatvecPlan pp = rp;
                    pp.vw = plan_vec_windows(full.psi, u1_group_shifts(), n, c.size);
                    pp.vw.in_doubles = rp.reach.in_n;
                    pp.vw.sig_len = rp.reach.out_n;
                    {
                        GpuExecutor px(pp, nullptr, 1);
                        std::vector<double> tot = ref;
                        compop_allreduce_sum(tot.data(), tot.size(), c);
                        const std::size_t rows = static_cast<std::size_t>(pp.vw.rows);
                        std::vector<double> xp(rows), want(rows), yp(rows, -3.0);
                        parts_of_whole(pp.vw, psi.data(), c.rank, xp.data());
                        parts_of_whole(pp.vw, tot.data(), c.rank, want.data());
                        // every rank applies its own psi: the same on every rank (one seed)
                        double* dX = gpu_region_scratch_slot(xp.size(), 0);
                        double* dY = gpu_region_scratch_slot(yp.size(), 1);
                        gpu_region_upload(dX, xp.data(), xp.size());
                        gpu_region_upload(dY, yp.data(), yp.size());
                        px.apply_parts_device(dX, dY, 1, rows, c);
                        gpu_region_download(yp.data(), dY, yp.size());
                        worst_parts = std::max(worst_parts, rel_dev(want, yp));
                        // a partial share inside the writes (here σ itself) delivered like σ
                        std::fill(yp.begin(), yp.end(), -4.0);
                        gpu_region_upload(dY, yp.data(), yp.size());
                        const bool took = px.deliver_parts(
                            [&ref](long lo, long hi, double* out) {
                                std::copy(ref.begin() + lo, ref.begin() + hi, out);
                            },
                            dY,
                            c);
                        CHECK(took);
                        gpu_region_download(yp.data(), dY, yp.size());
                        worst_share = std::max(worst_share, rel_dev(want, yp));
                    }
                }
                // the expander's cell reach: within the vector; with one rank (every row a cell) at
                // most what the plan reads
                const long cells = u1x->cell_doubles(side, *keep);
                const long cr = u1x->cell_reach(side, *keep, true, [](const U1ChainExpander::Unit&) { return true; });
                if (cells < 0 || cells > n || cr < cells || cr > n || (c.size == 1 && cr > pr.in_exact))
                    ++reach_fail;
                if (c.root())
                    std::printf("    bond %d %s: |psi| %ld, reads %ld (box %ld), writes %ld (box %ld), cells %ld, cell "
                                "reach %ld\n",
                                b,
                                sys_normal ? "sys normal" : "env normal",
                                n,
                                pr.in_exact,
                                pr.in_box,
                                pr.out_exact,
                                pr.out_box,
                                cells,
                                cr);
                ++plans;
            }
        }
    }
    compop_cfg_set(saved);
    compop_allreduce_max_doubles(&worst_host, 1);
    compop_allreduce_max_doubles(&worst_dev, 1);
    compop_allreduce_max_doubles(&worst_parts, 1);
    compop_allreduce_max_doubles(&worst_share, 1);
    if (c.root())
        std::printf("  %d bond plans (%ld with narrowed rectangles): host %.2e, device %.2e, parts over %d ranks %.2e, "
                    "a share delivered %.2e\n",
                    plans,
                    narrow,
                    worst_host,
                    worst_dev,
                    c.size,
                    worst_parts,
                    worst_share);
    CHECK(plans == 4 && reach_fail == 0);
    CHECK(worst_host == 0.0);
    CHECK(worst_dev < 1e-13);
    CHECK(worst_parts < 1e-12);
    CHECK(worst_share < 1e-12);
    if (c.size > 1)
        CHECK(narrow > 0);
}

// The reads of the normal side's stored A/B blocks in row boxes, from the plans' entries (no values
// read): per block the exact set that box (k, 0) of a c_K × c_J cut reads against its bounding box,
// and against the bounding boxes of its plain reads and of its transposed reads apart (two windows).
// The plain terms read the columns K; the adjoints of a box with one J panel and of the panel form
// read the rows K. The bond of N2 whose blocks both exceed m_cap states (truncated: sectors of
// several rows, as a sweep's blocks), with up to m_cap states. Returns the blocks whose plain or
// transposed reads are not one rectangle.
int panel_reads(const FCIDUMP& fd, int m_cap, bool print) {
    const Config saved = compop_cfg();
    Config cfg = saved;
    cfg.mv_windows = 0;
    struct Acc {
        double whole = 0, exact = 0, bbox = 0, two = 0;
        long blocks = 0;
    };
    std::map<std::array<int, 3>, Acc> acc; // (c_K, c_J, panel form)
    int not_rect = 0;
    {
        CommScope alone(compop_mpi_self());
        dmrg_test::TestRun own(SymMode::U1);
        const RunContext& run = own.ctx;
        compop_cfg_set(cfg);
        const int K = fd.norb;
        const Integrals ints{&fd};
        const DenseMatrix none;
        const double fill = static_cast<double>(fd.nelec) / K;
        for (const int b : {K / 2 - 1}) {
            RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
            for (int q = 1; q <= b - 1; ++q)
                L = cap_block(grow_renorm(run, L, q, ints, complement(K, 0, q), none), m_cap, fill * (q + 1));
            RenormBlock R = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
            for (int q = K - 2; q >= b + 2; --q)
                R = cap_block(grow_renorm_left(run, R, q, ints, complement(K, q, K - 1), none), m_cap, fill * (K - q));
            for (const bool sys_normal : {true, false}) {
                const int ns = sys_normal ? 0 : 1, cs = 1 - ns;
                for (const auto [ck, cj] : {std::pair{2, 1}, std::pair{4, 1}, std::pair{2, 2}, std::pair{4, 2}})
                    for (const bool panel_form : {false, true})
                        for (int k = 0; k < ck; ++k) {
                            CompH h = build_comp(run, L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, true);
                            const auto kp = share_rows(ns == 0 ? h.sysSecs : h.envSecs, k, ck);
                            const auto jp = share_rows(cs == 0 ? h.sysSecs : h.envSecs, 0, cj);
                            for (HTerm& t : h.terms) {
                                if (t.hc && (panel_form || cj == 1)) { // rows K of the normal side
                                    t.keep_side = static_cast<signed char>(ns);
                                    t.keep = kp;
                                    if (cj > 1) {
                                        t.cols_side = static_cast<signed char>(cs);
                                        t.cols = jp;
                                    }
                                }
                                else { // rows J of the complementary side, columns K of the normal one
                                    t.keep_side = static_cast<signed char>(cs);
                                    t.keep = jp;
                                    t.cols_side = static_cast<signed char>(ns);
                                    t.cols = kp;
                                }
                            }
                            CompMatvec mv;
                            mv.build(run, std::move(h));
                            const MatvecPlan p = mv.make_host_plan();
                            // per operand: the entries' rectangles, by plain (0) or transposed (1) read
                            struct Rd {
                                int ld = 0;
                                std::vector<std::array<int, 5>> rects; // r0, r1, c0, c1, transposed
                            };
                            std::vector<Rd> rd(p.ops.size());
                            auto add = [&](int op, int bld, int r0, int r1, int c0, int c1, bool tr) {
                                Rd& x = rd[static_cast<std::size_t>(op)];
                                x.ld = x.ld == 0 || x.ld == bld ? bld : -1;
                                x.rects.push_back({r0, r1, c0, c1, tr ? 1 : 0});
                            };
                            for (const MatvecPlan::G1& e : p.g1) {
                                const int m = e.op_left ? e.rows : e.cols;
                                if (e.transB != e.op_left)
                                    add(e.b_op, e.b_ld, e.b_row, e.b_row + m, e.b_col, e.b_col + e.k, e.transB);
                                else
                                    add(e.b_op, e.b_ld, e.b_row, e.b_row + e.k, e.b_col, e.b_col + m, e.transB);
                            }
                            for (const MatvecPlan::G2& e : p.g2) {
                                const int m = e.op_right ? e.cols : e.rows;
                                if (e.transA != e.op_right)
                                    add(e.a_op, e.a_ld, e.a_row, e.a_row + e.k, e.a_col, e.a_col + m, e.transA);
                                else
                                    add(e.a_op, e.a_ld, e.a_row, e.a_row + m, e.a_col, e.a_col + e.k, e.transA);
                            }
                            Acc& a = acc[{ck, cj, panel_form ? 1 : 0}];
                            for (std::size_t i = 0; i < p.ops.size(); ++i) {
                                const auto fam = mv.h.op_family.find(p.ops[i].host); // A and B: the normal half's only
                                if (fam == mv.h.op_family.end() || (fam->second != 1 && fam->second != 2)
                                    || rd[i].ld <= 0)
                                    continue;
                                const int cols = rd[i].ld, rows = static_cast<int>(p.ops[i].size / cols);
                                std::vector<char> any(static_cast<std::size_t>(rows) * cols, 0);
                                std::array<std::vector<char>, 2> by{any, any};
                                std::array<std::array<int, 4>, 2> box{};
                                std::array<int, 4> all{rows, 0, cols, 0};
                                for (int g = 0; g < 2; ++g)
                                    box[static_cast<std::size_t>(g)] = {rows, 0, cols, 0};
                                for (const std::array<int, 5>& r : rd[i].rects) {
                                    std::array<int, 4>& bx = box[static_cast<std::size_t>(r[4])];
                                    for (std::array<int, 4>* q : {&bx, &all}) {
                                        (*q)[0] = std::min((*q)[0], r[0]);
                                        (*q)[1] = std::max((*q)[1], r[1]);
                                        (*q)[2] = std::min((*q)[2], r[2]);
                                        (*q)[3] = std::max((*q)[3], r[3]);
                                    }
                                    for (int y = r[0]; y < r[1]; ++y)
                                        for (int x = r[2]; x < r[3]; ++x) {
                                            any[static_cast<std::size_t>(y) * cols + x] = 1;
                                            by[static_cast<std::size_t>(r[4])][static_cast<std::size_t>(y) * cols + x] =
                                                1;
                                        }
                                }
                                auto area = [](const std::array<int, 4>& q) {
                                    return q[1] > q[0] && q[3] > q[2] ? static_cast<double>(q[1] - q[0]) * (q[3] - q[2])
                                                                      : 0.0;
                                };
                                const auto count = [](const std::vector<char>& v) {
                                    return static_cast<double>(std::count(v.begin(), v.end(), 1));
                                };
                                a.whole += static_cast<double>(p.ops[i].size);
                                a.exact += count(any);
                                a.bbox += area(all);
                                a.two += area(box[0]) + area(box[1]);
                                ++a.blocks;
                                for (int g = 0; g < 2; ++g)
                                    if (area(box[static_cast<std::size_t>(g)])
                                        != count(by[static_cast<std::size_t>(g)]))
                                        ++not_rect;
                            }
                        }
            }
        }
    }
    compop_cfg_set(saved);
    if (print && compop_mpi().root())
        for (const auto& [key, a] : acc)
            std::printf("  c_K %d, c_J %d, %s: %ld normal A/B blocks, of their doubles read exactly %.3f, the bounding "
                        "box %.3f, the plain and the transposed reads' boxes %.3f (1/c_K = %.3f)\n",
                        key[0],
                        key[1],
                        key[2] ? "panel form" : "box form",
                        a.blocks,
                        a.exact / a.whole,
                        a.bbox / a.whole,
                        a.two / a.whole,
                        1.0 / key[0]);
    return not_rect;
}

// A plan whose slots hold only the windows its entries read: every operand read as it is (not formed,
// no forming source, no stub) in one shape cut to the rectangle of its entries, its values copied into
// vals. The plan merges equal blocks, so an operand can be read in two shapes (a 2 × 1 and a 1 × 2
// block of the same values): such an operand stays whole.
struct Windowed {
    MatvecPlan plan;
    std::vector<std::vector<double>> vals;
    std::vector<int> ld; // the block's ld of every windowed operand (0: whole)
    long windows = 0, held = 0, whole = 0;
};
Windowed cut_windows(const MatvecPlan& p) {
    const std::size_t n = p.ops.size();
    Windowed w{p, std::vector<std::vector<double>>(n), std::vector<int>(n, 0), 0, 0, 0};
    struct Box {
        int r0 = 1 << 30, r1 = 0, c0 = 1 << 30, c1 = 0;
    };
    std::vector<Box> box(n);
    std::vector<int> ld(n, 0);
    std::vector<char> as_is(n, 1);
    for (std::size_t i = 0; i < n; ++i)
        if ((i < p.op_formed.size() && p.op_formed[i] != 0) || p.ops[i].stub)
            as_is[i] = 0;
    for (const MatvecPlan::Form& f : p.form)
        as_is[static_cast<std::size_t>(f.src_op)] = 0;
    for (const MatvecPlan::CForm& f : p.cform)
        as_is[static_cast<std::size_t>(f.src_op)] = 0;
    auto add = [&](int op, int bld, int r0, int r1, int c0, int c1) {
        Box& b = box[static_cast<std::size_t>(op)];
        int& l = ld[static_cast<std::size_t>(op)];
        if (l != 0 && l != bld)
            as_is[static_cast<std::size_t>(op)] = 0;
        l = bld;
        b.r0 = std::min(b.r0, r0);
        b.r1 = std::max(b.r1, r1);
        b.c0 = std::min(b.c0, c0);
        b.c1 = std::max(b.c1, c1);
    };
    for (const MatvecPlan::G1& e : p.g1) { // op(B): k × cols, or rows × k (op_left)
        const int m = e.op_left ? e.rows : e.cols;
        if (e.transB != e.op_left)
            add(e.b_op, e.b_ld, e.b_row, e.b_row + m, e.b_col, e.b_col + e.k);
        else
            add(e.b_op, e.b_ld, e.b_row, e.b_row + e.k, e.b_col, e.b_col + m);
    }
    for (const MatvecPlan::G2& e : p.g2) { // op(A): rows × k, or k × cols (op_right)
        const int m = e.op_right ? e.cols : e.rows;
        if (e.transA != e.op_right)
            add(e.a_op, e.a_ld, e.a_row, e.a_row + e.k, e.a_col, e.a_col + m);
        else
            add(e.a_op, e.a_ld, e.a_row, e.a_row + m, e.a_col, e.a_col + e.k);
    }
    w.plan.op_win.assign(n, {});
    for (std::size_t i = 0; i < n; ++i) {
        const Box& b = box[i];
        if (!as_is[i] || ld[i] <= 0 || b.r1 <= b.r0 || b.c1 <= b.c0)
            continue;
        const int rows = b.r1 - b.r0, cols = b.c1 - b.c0;
        std::vector<double>& v = w.vals[i];
        v.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                v[static_cast<std::size_t>(r) * cols + c] =
                    p.ops[i].host[static_cast<long>(b.r0 + r) * ld[i] + b.c0 + c];
        w.plan.op_win[i] = {b.r0, b.c0, rows, cols};
        w.plan.ops[i].host = v.data();
        w.plan.ops[i].size = static_cast<long>(v.size());
        w.ld[i] = ld[i];
        ++w.windows;
        w.held += static_cast<long>(v.size());
        w.whole += p.ops[i].size;
    }
    return w;
}

// The elements of the windows that a slot holding them transposed (column after column) does not
// address where the block has them.
long transposed_misses(const MatvecPlan& whole, const Windowed& w) {
    long miss = 0;
    for (std::size_t i = 0; i < w.vals.size(); ++i) {
        const MatvecPlan::OpWin* win = w.plan.window(static_cast<int>(i));
        if (!win)
            continue;
        const int op = static_cast<int>(i), bld = w.ld[i];
        std::vector<double> t(w.vals[i].size());
        for (int r = 0; r < win->rows; ++r)
            for (int c = 0; c < win->cols; ++c)
                t[static_cast<std::size_t>(c) * win->rows + r] = w.vals[i][static_cast<std::size_t>(r) * win->cols + c];
        if (w.plan.op_ld(op, bld, true) != win->rows || w.plan.op_ld(op, bld, false) != win->cols)
            ++miss;
        for (int r = win->r0; r < win->r0 + win->rows; ++r)
            for (int c = win->c0; c < win->c0 + win->cols; ++c)
                if (t[static_cast<std::size_t>(w.plan.op_at(op, r, c, bld, true))]
                    != whole.ops[i].host[static_cast<long>(r) * bld + c])
                    ++miss;
    }
    return miss;
}

// A panel store of the windows cut from a plan's operands (of the named blocks).
class CutPanels final : public PanelStore {
public:
    CutPanels(const MatvecPlan& p, const Windowed& w) {
        for (std::size_t i = 0; i < w.vals.size(); ++i)
            if (w.plan.window(static_cast<int>(i)) && p.ops[i].id.named())
                at_[p.ops[i].id] = PanelLoc{w.plan.op_win[i], w.vals[i].data(), nullptr, false};
    }
    PanelLoc find(const OperandId& id) const override {
        const auto it = at_.find(id);
        return it != at_.end() ? it->second : PanelLoc{};
    }
    bool holds() const override { return !at_.empty(); }
    bool column_panels(int) const override { return false; }
    bool slot_keys() const override { return false; }
    std::size_t size() const { return at_.size(); }

private:
    std::unordered_map<OperandId, PanelLoc, OperandIdHash> at_;
};

// The same windows as device panels: in a bond context under their blocks' ids.
class DevPanels final : public PanelStore {
public:
    DevPanels(GpuBondCtx& ctx, const MatvecPlan& p, const Windowed& w) {
        std::vector<OperandHandle> hs;
        for (std::size_t i = 0; i < w.vals.size(); ++i)
            if (w.plan.window(static_cast<int>(i)) && p.ops[i].id.named())
                hs.push_back({w.vals[i].data(), static_cast<long>(w.vals[i].size()), false, p.ops[i].id, 0});
        ctx.add(hs);
        ctx.ensure_uploaded();
        for (const OperandHandle& h : hs)
            for (std::size_t i = 0; i < w.vals.size(); ++i)
                if (w.vals[i].data() == h.host)
                    at_[h.id] = PanelLoc{w.plan.op_win[i], nullptr, ctx.device(h), false};
    }
    PanelLoc find(const OperandId& id) const override {
        const auto it = at_.find(id);
        return it != at_.end() ? it->second : PanelLoc{};
    }
    bool holds() const override { return !at_.empty(); }
    bool column_panels(int) const override { return false; }
    bool slot_keys() const override { return false; }

private:
    std::unordered_map<OperandId, PanelLoc, OperandIdHash> at_;
};

// Two windows per operand of a plan, in one slot: the box of its plain reads and the box of its
// transposed reads (the first alone when it has one kind), on the host, or on the device in a bond
// context under the operand's id.
class TwoPanels final : public PanelStore {
public:
    TwoPanels(const MatvecPlan& p, GpuBondCtx* ctx) {
        const std::size_t n = p.ops.size();
        std::vector<int> ld(n, 0);
        std::vector<std::array<std::array<int, 4>, 2>> box(n);
        for (auto& b : box)
            b = {std::array<int, 4>{INT_MAX, 0, INT_MAX, 0}, std::array<int, 4>{INT_MAX, 0, INT_MAX, 0}};
        std::vector<char> as_is(n, 1);
        for (std::size_t i = 0; i < n; ++i)
            if ((i < p.op_formed.size() && p.op_formed[i] != 0) || p.ops[i].stub || !p.ops[i].id.named())
                as_is[i] = 0;
        for (const MatvecPlan::Form& f : p.form)
            as_is[static_cast<std::size_t>(f.src_op)] = 0;
        for (const MatvecPlan::CForm& f : p.cform)
            as_is[static_cast<std::size_t>(f.src_op)] = 0;
        auto add = [&](int op, int bld, int r0, int r1, int c0, int c1, bool tr) {
            const std::size_t i = static_cast<std::size_t>(op);
            if (ld[i] != 0 && ld[i] != bld)
                as_is[i] = 0;
            ld[i] = bld;
            std::array<int, 4>& b = box[i][tr ? 1 : 0];
            b = {std::min(b[0], r0), std::max(b[1], r1), std::min(b[2], c0), std::max(b[3], c1)};
        };
        for (const MatvecPlan::G1& e : p.g1) {
            const int m = e.op_left ? e.rows : e.cols;
            if (e.transB != e.op_left)
                add(e.b_op, e.b_ld, e.b_row, e.b_row + m, e.b_col, e.b_col + e.k, e.transB);
            else
                add(e.b_op, e.b_ld, e.b_row, e.b_row + e.k, e.b_col, e.b_col + m, e.transB);
        }
        for (const MatvecPlan::G2& e : p.g2) {
            const int m = e.op_right ? e.cols : e.rows;
            if (e.transA != e.op_right)
                add(e.a_op, e.a_ld, e.a_row, e.a_row + e.k, e.a_col, e.a_col + m, e.transA);
            else
                add(e.a_op, e.a_ld, e.a_row, e.a_row + m, e.a_col, e.a_col + e.k, e.transA);
        }
        vals_.resize(n);
        std::vector<OperandHandle> hs;
        for (std::size_t i = 0; i < n; ++i) {
            if (!as_is[i] || ld[i] <= 0)
                continue;
            std::vector<MatvecPlan::OpWin> ws;
            for (const std::array<int, 4>& b : box[i])
                if (b[1] > b[0] && b[3] > b[2])
                    ws.push_back({b[0], b[2], b[1] - b[0], b[3] - b[2]});
            if (ws.empty())
                continue;
            std::vector<double>& v = vals_[i];
            for (const MatvecPlan::OpWin& w : ws)
                for (int r = 0; r < w.rows; ++r)
                    for (int c = 0; c < w.cols; ++c)
                        v.push_back(p.ops[i].host[static_cast<long>(w.r0 + r) * ld[i] + w.c0 + c]);
            PanelLoc loc{ws[0], v.data(), nullptr, false};
            if (ws.size() > 1) {
                loc.win2 = ws[1];
                loc.off2 = static_cast<long>(ws[0].rows) * ws[0].cols;
                ++twos_;
            }
            at_[p.ops[i].id] = loc;
            hs.push_back({v.data(), static_cast<long>(v.size()), false, p.ops[i].id, 0});
        }
        if (ctx) { // the same slots on the device, the host values not handed over
            ctx->add(hs);
            ctx->ensure_uploaded();
            for (const OperandHandle& h : hs) {
                PanelLoc& loc = at_[h.id];
                loc.host = nullptr;
                loc.dev = ctx->device(h);
            }
        }
    }
    PanelLoc find(const OperandId& id) const override {
        const auto it = at_.find(id);
        return it != at_.end() ? it->second : PanelLoc{};
    }
    bool holds() const override { return !at_.empty(); }
    bool column_panels(int) const override { return false; }
    bool slot_keys() const override { return false; }
    // the operands with two windows
    long twos() const { return twos_; }

private:
    std::vector<std::vector<double>> vals_;
    std::unordered_map<OperandId, PanelLoc, OperandIdHash> at_;
    long twos_ = 0;
};

// The operands of a plan that read a second window (a handle into its slot).
long second_windows(const MatvecPlan& p) {
    long n = 0;
    for (std::size_t i = 0; i < p.ops.size(); ++i)
        n += p.window(static_cast<int>(i)) && p.ops[i].off > 0 ? 1 : 0;
    return n;
}

// The windows a plan's slots hold (operands with op_win).
int windows_of(const MatvecPlan& p) {
    int n = 0;
    for (std::size_t i = 0; i < p.ops.size(); ++i)
        n += p.window(static_cast<int>(i)) ? 1 : 0;
    return n;
}

// Panels [lo, hi) of every sector: part q of n of its rows.
std::shared_ptr<KeepRows> panel_rows(const std::vector<SecRange>& secs, int q, int n) {
    return share_rows(secs, q, n);
}

// Row boxes on N2 bond plans at one rank: every term restricted to box (K_k, J_j) of a cK × cJ cut
// (K: rows of the normal side's sectors, J: rows of the complementary side's). The box form of
// Distribution::box_shape (a term contracts K on the normal side and writes J on the complementary
// side; its adjoint contracts J and writes K) and the panel form (every term reads Ψ[K, :] and
// writes σ[:, J]: the adjoint contracts the rows K of the normal operator and writes the columns J
// of the complementary one) both sum over the boxes to the whole σ and the whole diagonal; in the
// panel form every box reads only Ψ[K, :] and writes only σ[:, J].
void box_plans(const FCIDUMP& fd) {
    const Comm& c = compop_mpi();
    const Config saved = compop_cfg();
    Config cfg = saved;
    cfg.mv_windows = 0;
    int boxes = 0, outside = 0;
    double worst = 0.0, worst_diag = 0.0, worst_dev = 0.0;
    double win_host = 0.0, win_exec = 0.0, win_dev = 0.0, win_store = 0.0, built_host = 0.0, built_dev = 0.0,
           ctx_dev = 0.0, two_host = 0.0, two_dev = 0.0, two_ctx = 0.0;
    long windows = 0, held = 0, whole_ops = 0, tr_miss = 0, store_miss = 0, panels = 0, built = 0, ctx_win = 0,
         two_ops = 0, two_split = 0, two_ctx_split = 0;
    {
        CommScope alone(compop_mpi_self());
        dmrg_test::TestRun own(SymMode::U1);
        const RunContext& run = own.ctx;
        compop_cfg_set(cfg);
        const int K = fd.norb;
        const Integrals ints{&fd};
        const DenseMatrix none;
        const double fill = static_cast<double>(fd.nelec) / K;
        for (const int b : {2, K / 2}) {
            RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
            for (int q = 1; q <= b - 1; ++q)
                L = cap_block(grow_renorm(run, L, q, ints, complement(K, 0, q), none), 24, fill * (q + 1));
            RenormBlock R = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
            for (int q = K - 2; q >= b + 2; --q)
                R = cap_block(grow_renorm_left(run, R, q, ints, complement(K, q, K - 1), none), 24, fill * (K - q));
            for (const bool sys_normal : {true, false}) {
                const int ns = sys_normal ? 0 : 1, cs = 1 - ns;
                CompMatvec whole;
                whole.build(run, build_comp(run, L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, true));
                whole.set_chunk_budget(4096);
                const MatvecPlan full = whole.make_device_plan();
                const long n = full.total_psi;
                std::mt19937 rng(static_cast<unsigned>(n + b));
                std::uniform_real_distribution<double> u(-1.0, 1.0);
                std::vector<double> psi(static_cast<std::size_t>(n));
                for (double& v : psi)
                    v = u(rng);
                const std::vector<double> ref = replay_plan_host(full, psi);
                const std::vector<double> dref = whole.diagonal_plan()->whole();
                for (const auto [ck, cj] : {std::pair{2, 1}, std::pair{1, 2}, std::pair{2, 2}, std::pair{3, 2}})
                    for (const bool panel_form : {false, true}) {
                        std::vector<double> sum(static_cast<std::size_t>(n), 0.0), dsum = sum;
                        for (int k = 0; k < ck; ++k)
                            for (int j = 0; j < cj; ++j) {
                                std::shared_ptr<KeepRows> kp, jp;
                                // the bond's terms on box (k, j), the store's panels handed to build_comp
                                auto box_h = [&](const PanelStore& st) {
                                    CompH h = build_comp(run,
                                                         L,
                                                         b,
                                                         R,
                                                         b + 1,
                                                         ints,
                                                         fd.nelec,
                                                         fd.ms2,
                                                         sys_normal,
                                                         true,
                                                         nullptr,
                                                         true,
                                                         st);
                                    kp = panel_rows(ns == 0 ? h.sysSecs : h.envSecs, k, ck);
                                    jp = panel_rows(cs == 0 ? h.sysSecs : h.envSecs, j, cj);
                                    for (HTerm& t : h.terms) {
                                        if (panel_form && t.hc) { // rows K of the normal side, columns J of the other
                                            t.keep_side = static_cast<signed char>(ns);
                                            t.keep = kp;
                                            t.cols_side = static_cast<signed char>(cs);
                                            t.cols = jp;
                                        }
                                        else { // rows J of the complementary side, columns K of the normal one
                                            t.keep_side = static_cast<signed char>(cs);
                                            t.keep = jp;
                                            t.cols_side = static_cast<signed char>(ns);
                                            t.cols = kp;
                                        }
                                    }
                                    return h;
                                };
                                CompMatvec mv;
                                mv.build(run, box_h(NoPanels{}));
                                mv.set_chunk_budget(4096);
                                const MatvecPlan bp = mv.make_device_plan();
                                CHECK(bp.total_psi == n);
                                const std::vector<double> y = replay_plan_host(bp, psi);
                                if (gpu_available()) { // the device executor on the same box
                                    GpuExecutor gx(bp, nullptr, 1);
                                    std::vector<double> sig(static_cast<std::size_t>(n), -2.0);
                                    gx.apply_host(psi.data(), sig.data());
                                    worst_dev = std::max(worst_dev, rel_dev(y, sig));
                                }
                                { // the slots hold only the windows the box reads
                                    const Windowed w = cut_windows(bp);
                                    windows += w.windows;
                                    held += w.held;
                                    whole_ops += w.whole;
                                    tr_miss += transposed_misses(bp, w);
                                    win_host = std::max(win_host, rel_dev(y, replay_plan_host(w.plan, psi)));
                                    win_exec = std::max(win_exec, rel_dev(y, HostExecutor(w.plan).apply(psi)));
                                    // the same windows as a panel store's host panels
                                    const CutPanels store(bp, w);
                                    MatvecPlan sp = bp, bare = bp;
                                    const int took = take_panels(sp, store);
                                    panels += took;
                                    if (static_cast<std::size_t>(took) != store.size()
                                        || take_panels(bare, NoPanels{}) != 0)
                                        ++store_miss;
                                    win_store = std::max(win_store, rel_dev(y, replay_plan_host(sp, psi)));
                                    { // through build_comp: the plan takes the store's windows when compiled
                                        CompMatvec sv;
                                        sv.build(run, box_h(store));
                                        sv.set_chunk_budget(4096);
                                        const MatvecPlan hp = sv.make_device_plan();
                                        built += windows_of(hp);
                                        built_host = std::max(built_host, rel_dev(y, replay_plan_host(hp, psi)));
                                        if (gpu_available()) {
                                            GpuExecutor gx(hp, nullptr, 1);
                                            std::vector<double> sig(static_cast<std::size_t>(n), -2.0);
                                            gx.apply_host(psi.data(), sig.data());
                                            built_dev = std::max(built_dev, rel_dev(y, sig));
                                        }
                                    }
                                    { // two windows per operand: its plain and its transposed reads
                                        const TwoPanels two(bp, nullptr);
                                        two_ops += two.twos();
                                        CompMatvec tv;
                                        tv.build(run, box_h(two));
                                        tv.set_chunk_budget(4096);
                                        const MatvecPlan tp = tv.make_device_plan();
                                        two_split += second_windows(tp);
                                        two_host = std::max(two_host, rel_dev(y, replay_plan_host(tp, psi)));
                                        if (gpu_available()) {
                                            GpuExecutor gx(tp, nullptr, 1);
                                            std::vector<double> sig(static_cast<std::size_t>(n), -2.0);
                                            gx.apply_host(psi.data(), sig.data());
                                            two_dev = std::max(two_dev, rel_dev(y, sig));
                                            GpuBondCtx ctx;
                                            const TwoPanels dtwo(bp, &ctx);
                                            CompMatvec dv;
                                            dv.build(run, box_h(dtwo));
                                            dv.set_op_ctx(&ctx);
                                            dv.set_chunk_budget(4096);
                                            const MatvecPlan dp = dv.make_device_plan();
                                            two_ctx_split += second_windows(dp);
                                            GpuExecutor cx(dp, &ctx, 1);
                                            std::fill(sig.begin(), sig.end(), -2.0);
                                            cx.apply_host(psi.data(), sig.data());
                                            two_ctx = std::max(two_ctx, rel_dev(y, sig));
                                        }
                                    }
                                    if (gpu_available()) { // device panels in the bond's context chain
                                        GpuBondCtx ctx;
                                        const DevPanels dstore(ctx, bp, w);
                                        CompMatvec dv;
                                        dv.build(run, box_h(dstore));
                                        dv.set_op_ctx(&ctx);
                                        dv.set_chunk_budget(4096);
                                        const MatvecPlan dp = dv.make_device_plan();
                                        ctx_win += windows_of(dp);
                                        GpuExecutor gx(dp, &ctx, 1);
                                        std::vector<double> sig(static_cast<std::size_t>(n), -2.0);
                                        gx.apply_host(psi.data(), sig.data());
                                        ctx_dev = std::max(ctx_dev, rel_dev(y, sig));
                                    }
                                    if (gpu_available()) {
                                        GpuExecutor gx(w.plan, nullptr, 1);
                                        std::vector<double> sig(static_cast<std::size_t>(n), -2.0);
                                        gx.apply_host(psi.data(), sig.data());
                                        win_dev = std::max(win_dev, rel_dev(y, sig));
                                    }
                                }
                                const std::vector<double> d = mv.diagonal_plan()->whole();
                                for (long i = 0; i < n; ++i) {
                                    sum[static_cast<std::size_t>(i)] += y[static_cast<std::size_t>(i)];
                                    dsum[static_cast<std::size_t>(i)] += d[static_cast<std::size_t>(i)];
                                }
                                // the panel form: reads within Ψ[K, :], writes within σ[:, J]
                                if (panel_form) {
                                    const PlanReach pr = plan_reach(bp);
                                    for (std::size_t q = 0; q < bp.psi.blk.size(); ++q) {
                                        const PsiLayout::Blk& bk = bp.psi.blk[q];
                                        const int sk = ns == 0 ? bk.li : bk.rj, sj = cs == 0 ? bk.li : bk.rj;
                                        const int klo = kp->lo[static_cast<std::size_t>(sk)],
                                                  khi = kp->hi[static_cast<std::size_t>(sk)];
                                        const int jlo = jp->lo[static_cast<std::size_t>(sj)],
                                                  jhi = jp->hi[static_cast<std::size_t>(sj)];
                                        const PlanReach::Rect& ri = pr.in[q];
                                        const PlanReach::Rect& ro = pr.out[q];
                                        if (!ri.empty()
                                            && (ns == 0 ? (ri.r0 < klo || ri.r1 > khi) : (ri.c0 < klo || ri.c1 > khi)))
                                            ++outside;
                                        if (!ro.empty()
                                            && (cs == 0 ? (ro.r0 < jlo || ro.r1 > jhi) : (ro.c0 < jlo || ro.c1 > jhi)))
                                            ++outside;
                                    }
                                }
                                ++boxes;
                            }
                        worst = std::max(worst, rel_dev(ref, sum));
                        worst_diag = std::max(worst_diag, rel_dev(dref, dsum));
                    }
            }
        }
    }
    compop_cfg_set(saved);
    if (c.root())
        std::printf(
            "  %d boxes: sum over the boxes against the whole σ %.2e, the diagonal %.2e, the device against the "
            "host %.2e; reads or writes outside a panel-form box: %d\n",
            boxes,
            worst,
            worst_diag,
            worst_dev,
            outside);
    if (c.root())
        std::printf("  slots holding windows: %ld windows, %ld of %ld doubles; the host replay %.2e, the host "
                    "executor %.2e, the device %.2e; transposed slots misaddressed: %ld; %ld taken from a panel store "
                    "%.2e, stores taken otherwise: %ld; through build_comp %ld windows, the host replay %.2e, the "
                    "device %.2e; %ld device panels in a bond context %.2e\n"
                    "  two windows: %ld operands with plain and transposed reads, %ld second windows taken (%ld in a "
                    "bond context); the host replay %.2e, the device %.2e, from a bond context %.2e\n",
                    windows,
                    held,
                    whole_ops,
                    win_host,
                    win_exec,
                    win_dev,
                    tr_miss,
                    panels,
                    win_store,
                    store_miss,
                    built,
                    built_host,
                    built_dev,
                    ctx_win,
                    ctx_dev,
                    two_ops,
                    two_split,
                    two_ctx_split,
                    two_host,
                    two_dev,
                    two_ctx);
    CHECK(boxes == 4 * 2 * (2 + 2 + 4 + 6));
    CHECK(worst < 1e-13);
    CHECK(worst_diag < 1e-13);
    CHECK(outside == 0);
    CHECK(worst_dev < 1e-13);
    CHECK(windows > 0 && held < whole_ops);
    CHECK(win_host == 0.0);
    CHECK(win_exec < 1e-13);
    CHECK(win_dev < 1e-13);
    CHECK(tr_miss == 0);
    CHECK(panels > 0 && store_miss == 0);
    CHECK(win_store == 0.0);
    CHECK(built > 0 && built_host == 0.0 && built_dev < 1e-13);
    CHECK(two_ops > 0 && two_split > 0 && two_host == 0.0 && two_dev < 1e-13);
    if (gpu_available())
        CHECK(two_ctx_split > 0 && two_ctx < 1e-13);
    if (gpu_available())
        CHECK(ctx_win > 0 && ctx_dev < 1e-13);
}

int short_bonds(const FCIDUMP& fd, int cols, int k, int j);

// The run; with planned, the boxes chosen by the planner (mv_box_plan) and the largest of them over the
// bonds (k, j) into *planned.
RunResult solve(const FCIDUMP& fd,
                int max_bond,
                int reach,
                int dist2d,
                int cols,
                int roots,
                int bk = 1,
                int bj = 0,
                std::array<double, 2>* planned = nullptr) {
    RunOptions o = RunOptions::from_env();
    o.gpu = true;
    o.nroots = roots;
    o.cfg.mv_reach = reach;
    o.cfg.dist2d = dist2d;
    o.cfg.dist2d_cols = cols;
    o.cfg.mv_box_k = bk;
    o.cfg.mv_box_j = bj;
    if (!planned)
        return run_dmrg(fd, fd.nelec, fd.ms2, max_bond, 4, o);
    o.cfg.mv_box_plan = 1;
    o.cfg.law_report = 1;
    law_counts_clear();
    const RunResult r = run_dmrg(fd, fd.nelec, fd.ms2, max_bond, 4, o);
    *planned = {0.0, 0.0};
    for (const LawCount& c : law_counts()) {
        if (c.item == "box/k")
            (*planned)[0] = std::max((*planned)[0], c.v);
        if (c.item == "box/j")
            (*planned)[1] = std::max((*planned)[1], c.v);
    }
    law_counts_clear();
    return r;
}

double max_sweep_de(const RunResult& a, const RunResult& b) {
    double de = a.sweep_energies.size() == b.sweep_energies.size() ? 0.0 : 1e300;
    for (std::size_t s = 0; s < std::min(a.sweep_energies.size(), b.sweep_energies.size()); ++s)
        de = std::max(de, std::fabs(a.sweep_energies[s] - b.sweep_energies[s]));
    return de;
}

// In reach form against without, untruncated (M = 160): the final energy and discarded weight
// agree; the early sweeps to the Davidson tolerance.
void runs_agree(const FCIDUMP& fd) {
    const int np = compop_mpi().size;
    const bool root = compop_mpi().root();
    struct Case {
        int reach, dist2d, cols, roots;
        const char* name;
        int bk = 1, bj = 0;
        bool plan = false;
    };
    std::vector<Case> cases = {{2, 0, 0, 1, "1D, every bond"}, {2, 0, 0, 2, "1D, every bond, two roots"}};
    if (np > 1) {
        cases.push_back({1, 2, 0, 1, "2D cells, default columns"});
        cases.push_back({1, 2, 0, 2, "2D cells, default columns, two roots"});
        if (np % 2 == 0 && np > 2)
            cases.push_back({1, 2, 2, 1, "2D cells, two columns"});
        cases.push_back({1, 2, np, 1, "2D cells, one row"});
        // row boxes on one row of np columns: k panels of the normal side, j of the other, slots
        cases.push_back({1, 2, np, 1, "row boxes k = np, one panel j", np, 1});
        cases.push_back({0, 2, np, 1, "row boxes k = np, without the reach form", np, 1});
        cases.push_back({1, 2, np, 1, "row boxes one panel each, np slots", 1, 1});
        cases.push_back({1, 2, np, 2, "row boxes k = np, two roots", np, 1});
        if (np % 2 == 0 && np > 2) {
            cases.push_back({1, 2, np, 1, "row boxes 2 x np/2", 2, np / 2});
            cases.push_back({0, 2, np, 1, "row boxes 2 x np/2, without the reach form", 2, np / 2});
            cases.push_back({1, 2, np, 1, "row boxes 2 x 1, np/2 slots", 2, 1});
            cases.push_back({1, 2, 2, 1, "row boxes on two columns, 2 x 1", 2, 1});
        }
        // the boxes the planner chooses in place of the requested one: (2, 2) on a row of four columns
        if (np % 4 == 0)
            cases.push_back({1, 2, np, 1, "row boxes the planner chooses, 1 x 1 asked", 1, 1, true});
    }
    // row boxes whose slots some bonds' rows cannot fill: those bonds take a smaller box, the run goes
    // through (the first shape of the grid with such bonds)
    if (np > 1) {
        bool found = false;
        for (const int cols : {np, np % 2 == 0 && np > 2 ? 2 : np})
            for (const auto [bk, bj] : {std::pair{1, 1}, std::pair{2, 1}}) {
                if (found || cols % (bk * bj) != 0 || cols / (bk * bj) < 2)
                    continue;
                const int n = short_bonds(fd, cols, bk, bj);
                if (root)
                    std::printf("  grid of %d columns, row boxes %d x %d: %d bonds take a smaller box\n",
                                cols,
                                bk,
                                bj,
                                n);
                if (n > 0) {
                    cases.push_back({1, 2, cols, 1, "row boxes, short bonds on a smaller box", bk, bj});
                    found = true;
                }
            }
        // every bond holds at least six pair keys (three of its normal half's orbitals, three of the other
        // side's dot): a row of more slots always has short bonds; with fewer the balanced key map decides
        // (none at four ranks, where the planner's case runs bonds on a box other than the requested one)
        if (np > 6)
            CHECK(found);
    }
    for (const Case& k : cases) {
        // against the same distribution without the reach form and the boxes (1D for the 1D cases)
        const RunResult a = solve(fd, 160, 0, k.dist2d, k.cols, k.roots);
        std::array<double, 2> planned{0.0, 0.0};
        const RunResult b = solve(fd, 160, k.reach, k.dist2d, k.cols, k.roots, k.bk, k.bj, k.plan ? &planned : nullptr);
        const double de = max_sweep_de(a, b);
        // the planner put bonds on a box other than the requested one
        if (k.plan) {
            CHECK(planned[0] * planned[1] > 1.0);
            if (root)
                std::printf("  %s: the largest planned box %.0f x %.0f\n", k.name, planned[0], planned[1]);
        }
        CHECK(a.sweep_energies.size() == b.sweep_energies.size());
        CHECK(std::fabs(a.energy - b.energy) < 1e-8);
        CHECK(std::fabs(a.discarded - b.discarded) < 1e-8);
        CHECK(de < 1e-3);
        if (root)
            std::printf("  %s: without %.12f, with %.12f (max sweep dE %.1e, discarded %.1e)\n",
                        k.name,
                        a.energy,
                        b.energy,
                        de,
                        b.discarded);
    }
}

// The box of a bond (bond_box): the requested one when every row with keys fills its slots, else more
// panels of the complementary side first, then of the normal side; a row without keys does not count.
// On any grid and for any key counts, every slot of a row with keys gets a key (build_comp deals the
// keys on that).
void bond_boxes() {
    struct Case {
        BoxShape want;
        int cols;
        std::vector<std::size_t> keys;
        BoxShape got;
    };
    const auto rows_of = [](const std::vector<std::size_t>& keys) {
        std::vector<std::vector<long long>> r;
        for (const std::size_t n : keys)
            r.emplace_back(n, 0LL);
        return r;
    };
    int bad = 0;
    for (const Case& c : {Case{{1, 1, 4}, 4, {6, 5}, {1, 1, 4}},
                          Case{{1, 1, 4}, 4, {6, 2}, {1, 2, 2}},
                          Case{{1, 1, 4}, 4, {1, 9}, {1, 4, 1}},
                          Case{{1, 1, 4}, 4, {0, 4}, {1, 1, 4}},
                          Case{{2, 1, 2}, 4, {1, 3}, {2, 2, 1}},
                          Case{{1, 1, 6}, 6, {4, 7}, {1, 2, 3}},
                          Case{{1, 2, 3}, 6, {2}, {1, 3, 2}},
                          Case{{1, 4, 1}, 4, {0, 0}, {1, 4, 1}}}) {
        const BoxShape got = bond_box(c.want, c.cols, rows_of(c.keys));
        if (got.k != c.got.k || got.j != c.got.j || got.p != c.got.p)
            ++bad;
    }
    // Every grid of up to 16 columns, every box it takes, rows of every fewest count: the bond's box
    // divides the columns and gives every slot of a row with keys a key, and it is the requested box
    // whenever that one does.
    int unfilled = 0;
    for (int cols = 1; cols <= 16; ++cols)
        for (int k = 1; k <= cols; ++k)
            for (int j = 1; k * j <= cols; ++j) {
                if (cols % (k * j) != 0)
                    continue;
                const BoxShape want{k, j, cols / (k * j)};
                for (std::size_t fewest = 1; fewest <= 17; ++fewest) {
                    const BoxShape got = bond_box(want, cols, rows_of({0, fewest + 3, fewest}));
                    if (got.k * got.j * got.p != cols || static_cast<std::size_t>(got.p) > fewest)
                        ++unfilled;
                    if (static_cast<std::size_t>(want.p) <= fewest
                        && (got.k != want.k || got.j != want.j || got.p != want.p))
                        ++bad;
                }
            }
    CHECK(bad == 0);
    CHECK(unfilled == 0);
    if (compop_mpi().root())
        std::printf("  box choices that differ from the expected: %d, boxes with a slot of a keyed row without a key: "
                    "%d\n",
                    bad,
                    unfilled);
}

// The bonds of an N2 run on a grid of `cols` columns whose box (k, j) one of its rows cannot fill: they
// take a smaller box. The same distribution as the run's (Dist2D with cells, the run's S weight).
int short_bonds(const FCIDUMP& fd, int cols, int k, int j) {
    Dist2D d(u1, compop_mpi(), cols, true, 1, false);
    d.install(fd.norb, RunOptions::from_env().cfg.owner_s_weight);
    d.set_box_shape(k, j);
    const int K = fd.norb;
    int n = 0;
    for (int b = 0; b <= K - 2; ++b) {
        const bool sn = sys_normal_at(b, K);
        std::vector<int> orbs;
        for (int o = sn ? 0 : b + 1; o <= (sn ? b : K - 1); ++o)
            orbs.push_back(o);
        const BoxShape got = bond_box(d.requested_box(), cols, bond_key_rows(d, u1, orbs, sn ? b + 1 : b));
        if (got.k != d.requested_box().k || got.j != d.requested_box().j)
            ++n;
    }
    return n;
}

// The slots of every bond's keys (slot_of_key) on grids of all ranks in one row and in two rows, every
// box they take: the q-th pair key of a row on its row and slot q % p, then the row's one-index keys
// (the row of their owner) and H, the turn going on; every slot of a row with pair keys holds one;
// every pair on the slot the distribution gives it (bond_pair_slot); the complementary side's comp-S
// keys on the ranks of their slot with the sectors of each rank's J panel (slot_s_panels); the same
// table on every rank.
void slot_tables(const FCIDUMP& fd) {
    const int np = compop_mpi().size, K = fd.norb;
    std::vector<int> grids{np};
    if (np > 1 && np % 2 == 0)
        grids.push_back(np / 2);
    std::vector<int> all(static_cast<std::size_t>(K));
    for (int o = 0; o < K; ++o)
        all[static_cast<std::size_t>(o)] = o;
    int tables = 0, bad = 0;
    for (const int cols : grids) {
        Dist2D d(u1, compop_mpi(), cols, true, 1, false);
        d.install(K, RunOptions::from_env().cfg.owner_s_weight);
        const Grid g = d.grid();
        for (int k = 1; k <= cols; ++k)
            for (int j = 1; k * j <= cols; ++j) {
                if (cols % (k * j) != 0)
                    continue;
                d.set_box_shape(k, j);
                for (int b = 0; b <= K - 2; ++b) {
                    const bool sn = sys_normal_at(b, K);
                    std::vector<int> orbs;
                    for (int o = sn ? 0 : b + 1; o <= (sn ? b : K - 1); ++o)
                        orbs.push_back(o);
                    const int dot = sn ? b + 1 : b;
                    const std::vector<std::vector<long long>> rows = bond_key_rows(d, u1, orbs, dot);
                    d.set_bond_box(bond_box(d.requested_box(), cols, rows));
                    d.set_bond_pair_rows(rows);
                    const int p = d.box_shape().p;
                    const SlotTable t = slot_of_key(d, u1, orbs, dot, all, p);
                    // the distribution deals the pairs alike, a pair outside the bond's keys too
                    for (int mi = 0; mi < 2 * K; ++mi)
                        for (int mj = mi; mj < 2 * K; ++mj)
                            if (t.of_pair(d, mi, mj).slot != d.bond_pair_slot(mi, mj))
                                ++bad;
                    std::vector<int> next(static_cast<std::size_t>(g.rows), 0);
                    auto expect = [&](const SlotTable::At& at, int row) {
                        if (at.row != row || at.slot != next[static_cast<std::size_t>(row)]++ % p)
                            ++bad;
                    };
                    std::size_t pairs = 0;
                    for (int r = 0; r < g.rows; ++r) {
                        const std::vector<long long>& v = rows[static_cast<std::size_t>(r)];
                        if (!v.empty() && v.size() < static_cast<std::size_t>(p))
                            ++bad;
                        for (const long long key : v)
                            expect(t.pair.at(key), r);
                        pairs += v.size();
                    }
                    for (int r = 0; r < g.rows; ++r)
                        for (const int i : all)
                            for (int s = 0; s < 2; ++s)
                                if (g.row_of(d.s_key_owner(i, s)) == r)
                                    expect(t.of_one(i, s), r);
                    expect(t.h_normal, 0);
                    expect(t.h_comp, 1 % g.rows);
                    // the complementary side's comp-S keys: on the ranks of their slot, the sectors of each
                    // rank's J panel (a cut of made-up sector lengths), and nowhere else
                    {
                        const std::vector<int> lens{3, 1, 4, 1, 5, 9, 2, 6};
                        const CellCut cut = d.cell_cut(lens);
                        std::vector<std::array<int, 2>> keys;
                        for (const int i : all)
                            for (int s = 0; s < 2; ++s)
                                keys.push_back({i, s});
                        const SSplit sp = slot_s_panels(d, t, keys, cut);
                        for (const std::array<int, 2>& key : keys) {
                            const SlotTable::At at = t.of_one(key[0], key[1]);
                            for (int rk = 0; rk < g.rows * g.cols; ++rk) {
                                const int c = g.col_of(rk);
                                std::vector<char> want(lens.size(), 0), got(lens.size(), 0);
                                if (g.row_of(rk) == at.row && c % p == at.slot)
                                    for (const RowRange& rr : cut[static_cast<std::size_t>(c)])
                                        if (rr.hi > rr.lo)
                                            want[static_cast<std::size_t>(rr.sector)] = 1;
                                for (const auto& [lo, hi] : sp.rows(key[0], key[1], rk))
                                    for (int q = lo; q < hi; ++q)
                                        got[static_cast<std::size_t>(q)] = 1;
                                if (want != got)
                                    ++bad;
                            }
                        }
                    }
                    // the fine cut: each column's parts inside its panel, every row of every sector in one column's
                    {
                        const std::vector<int> lens{3, 1, 4, 1, 5, 9, 2, 6, 0, 17};
                        const CellCut panel = d.cell_cut(lens), fine = d.fine_cut(lens);
                        std::vector<std::vector<int>> seen(lens.size());
                        for (std::size_t s = 0; s < lens.size(); ++s)
                            seen[s].assign(static_cast<std::size_t>(lens[s]), 0);
                        for (int c = 0; c < g.cols; ++c)
                            for (const RowRange& rr : fine[static_cast<std::size_t>(c)]) {
                                bool inside = false;
                                for (const RowRange& pr : panel[static_cast<std::size_t>(c)])
                                    inside = inside || (pr.sector == rr.sector && pr.lo <= rr.lo && rr.hi <= pr.hi);
                                if (!inside || rr.hi <= rr.lo)
                                    ++bad;
                                for (int q = rr.lo; q < rr.hi; ++q)
                                    ++seen[static_cast<std::size_t>(rr.sector)][static_cast<std::size_t>(q)];
                            }
                        for (const std::vector<int>& v : seen)
                            for (const int n : v)
                                if (n != 1)
                                    ++bad;
                        if (!d.box_shape().on() && fine.size() == panel.size())
                            for (std::size_t c = 0; c < fine.size(); ++c)
                                if (fine[c].size() != panel[c].size())
                                    ++bad;
                    }
                    if (t.pair.size() != pairs || t.one.size() != 2 * all.size() || t.slots != p)
                        ++bad;
                    std::uint64_t hash = 1469598103934665603ULL;
                    auto mix = [&hash](long long v) {
                        hash = (hash ^ static_cast<std::uint64_t>(v)) * 1099511628211ULL;
                    };
                    for (const auto& [key, at] : t.pair) {
                        mix(key);
                        mix(at.row * 4096 + at.slot);
                    }
                    for (const auto& [key, at] : t.one) {
                        mix(key[0] * 2 + key[1]);
                        mix(at.row * 4096 + at.slot);
                    }
                    mix(t.h_normal.row * 4096 + t.h_normal.slot);
                    mix(t.h_comp.row * 4096 + t.h_comp.slot);
                    if (!d.all_agree(hash))
                        ++bad;
                    ++tables;
                }
            }
    }
    compop_allreduce_max(bad);
    CHECK(tables > 0 && bad == 0);
    if (compop_mpi().root())
        std::printf("  %d slot tables, keys off their row or slot, rows short of keys or tables that differ between "
                    "the ranks: %d\n",
                    tables,
                    bad);
}

// A store that says it holds the column panels and the one-index and H panels; its windows are not
// read (the operators are whole on every rank here).
class FlagPanels final : public PanelStore {
public:
    FlagPanels(bool cols, bool slots) : cols_(cols), slots_(slots) {}
    bool holds() const override { return false; }
    PanelLoc find(const OperandId&) const override { return {}; }
    bool column_panels(int) const override { return cols_; }
    bool slot_keys() const override { return slots_; }

private:
    bool cols_, slots_;
};

// The run of a grid with cells over all ranks, for build_comp.
struct GridRun {
    GridRun(int cols, int n_orb)
        : dist(u1, compop_mpi(), cols, true, 1, false),
          ctx{compop_cfg(), u1, dev, compop_mpi(), coll, dist, mem, prof, res} {
        dev.gpu = gpu_available();
        Capacity c;
        c.device_free = mem_device_baseline();
        mem.set_capacity(c);
        dist.install(n_orb, RunOptions::from_env().cfg.owner_s_weight);
    }
    Device dev;
    DeviceColl coll;
    RunMemory mem;
    Profiler prof;
    Residency res;
    Dist2D dist;
    RunContext ctx;
};

// The boxes a bond takes in place of `want` on a grid row of `cols` columns when one of its grid rows holds
// fewer pair keys than `want` has slots (bond_box), `want` itself left out.
std::vector<BoxShape> short_boxes(const BoxShape& want, int cols) {
    std::vector<BoxShape> v;
    for (int fewest = 1; fewest < want.p; ++fewest) {
        const BoxShape b = bond_box(want, cols, {std::vector<long long>(static_cast<std::size_t>(fewest), 0LL)});
        const auto same = [&b](const BoxShape& x) { return x.k == b.k && x.j == b.j && x.p == b.p; };
        if (!same(want) && std::none_of(v.begin(), v.end(), same))
            v.push_back(b);
    }
    return v;
}

// build_comp in row boxes on grids of all ranks in one row and in two rows, every box they take and every
// box a bond short of keys takes in place of it, on N2 bonds that every rank grew alone (every operator
// whole everywhere): each rank's terms, applied by the host replay of its plan, sum over the ranks to the
// σ of the whole bond, without panels and with a store of column panels and of one-index and H panels.
// With the store's column panels the boxed adjoint terms contract the rows of the normal operator and
// write the columns of the complementary one; with its one-index and H panels those terms are boxed on
// their slots (without, whole). The boxes whose slots split also with the adjoints on a half of their own
// (mv_box_adj): the terms on one half, their adjoints on the other. A build off the bound prints its bond, box
// and store.
void box_terms(const FCIDUMP& fd) {
    const Comm& c = compop_mpi();
    const int np = c.size, K = fd.norb;
    const Config saved = compop_cfg();
    Config cfg = saved;
    cfg.mv_windows = 0;
    compop_cfg_set(cfg);
    const Integrals ints{&fd};
    const DenseMatrix none;
    const double fill = static_cast<double>(fd.nelec) / K;
    std::vector<int> grids{np};
    if (np > 1 && np % 2 == 0)
        grids.push_back(np / 2);
    const NoPanels no_panels;
    const FlagPanels col_panels(true, false), all_panels(true, true);
    const PanelStore* stores[3] = {&no_panels, &col_panels, &all_panels};
    const char* const store_names[3] = {"without panels", "column panels", "column, one-index and H panels"};
    double worst = 0.0;
    int builds = 0, others = 0, adj_bad = 0, halved = 0;
    long whole_one[3] = {0, 0, 0}; // boxed builds: S, one-index and H terms of this rank without a mask
    for (const int b : {2, K / 2}) {
        RenormBlock L, R;
        std::vector<std::vector<double>> refs(2);
        std::vector<long> ns(2);
        {
            CommScope alone(compop_mpi_self());
            dmrg_test::TestRun own(SymMode::U1);
            const RunContext& run = own.ctx;
            L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
            for (int q = 1; q <= b - 1; ++q)
                L = cap_block(grow_renorm(run, L, q, ints, complement(K, 0, q), none), 24, fill * (q + 1));
            R = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
            for (int q = K - 2; q >= b + 2; --q)
                R = cap_block(grow_renorm_left(run, R, q, ints, complement(K, q, K - 1), none), 24, fill * (K - q));
            for (const bool sys_normal : {true, false}) {
                CompMatvec whole;
                whole.build(run, build_comp(run, L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, true));
                whole.set_chunk_budget(4096);
                const MatvecPlan full = whole.make_device_plan();
                const std::size_t si = sys_normal ? 0 : 1;
                ns[si] = full.total_psi;
                std::mt19937 rng(static_cast<unsigned>(full.total_psi + b));
                std::uniform_real_distribution<double> u(-1.0, 1.0);
                std::vector<double> psi(static_cast<std::size_t>(full.total_psi));
                for (double& v : psi)
                    v = u(rng);
                refs[si] = replay_plan_host(full, psi);
            }
        }
        for (const bool sys_normal : {true, false}) {
            const std::size_t si = sys_normal ? 0 : 1;
            const long n = ns[si];
            std::mt19937 rng(static_cast<unsigned>(n + b));
            std::uniform_real_distribution<double> u(-1.0, 1.0);
            std::vector<double> psi(static_cast<std::size_t>(n));
            for (double& v : psi)
                v = u(rng);
            std::vector<int> normal;
            for (int o = sys_normal ? 0 : b + 1; o <= (sys_normal ? b : K - 1); ++o)
                normal.push_back(o);
            const int n_side = sys_normal ? 0 : 1;
            for (const int cols : grids) {
                GridRun g(cols, K);
                // every box, and with the adjoints on a half of their own where its slots split
                for (int k = 1; k <= cols; ++k)
                    for (int j = 1; k * j <= cols; ++j)
                        for (int adj = 0; adj < 2; ++adj) {
                            if (cols % (k * j) != 0)
                                continue;
                            g.dist.set_box_shape(k, j, adj != 0);
                            const BoxShape want = g.dist.requested_box();
                            if (adj != 0 && want.h == 1)
                                continue;
                            const std::vector<std::vector<long long>> rows =
                                bond_key_rows(g.dist, u1, normal, sys_normal ? b + 1 : b);
                            // the bond's box, then every box a bond short of keys takes in place of the
                            // requested one
                            std::vector<BoxShape> shapes{bond_box(want, cols, rows, adj != 0)};
                            for (const BoxShape& s : short_boxes(want, cols))
                                shapes.push_back(s);
                            for (const BoxShape& bs : shapes) {
                                g.dist.set_bond_box(bs);
                                g.dist.set_bond_pair_rows(rows);
                                const BoxShape box = g.dist.box_shape();
                                const bool other =
                                    box.k != want.k || box.j != want.j || box.p != want.p || box.h != want.h;
                                for (int st = 0; st < 3; ++st) {
                                    CompH h = build_comp(g.ctx,
                                                         L,
                                                         b,
                                                         R,
                                                         b + 1,
                                                         ints,
                                                         fd.nelec,
                                                         fd.ms2,
                                                         sys_normal,
                                                         false,
                                                         nullptr,
                                                         false,
                                                         *stores[st]);
                                    if (box.on())
                                        for (const HTerm& t : h.terms) {
                                            if (t.owner != c.rank)
                                                continue;
                                            const int cls = t.cost_key >= 0 ? t.cost_key % 8 : -1;
                                            if ((cls == 1 || cls == 3 || cls == 4) && !t.keep && !t.cols)
                                                ++whole_one[st];
                                            // a boxed adjoint over column panels: rows of the normal operator
                                            if (st > 0 && box.j > 1 && t.hc && t.cols && t.keep_side != n_side)
                                                ++adj_bad;
                                        }
                                    CompMatvec mv;
                                    mv.build(g.ctx, std::move(h));
                                    mv.set_chunk_budget(4096);
                                    const MatvecPlan p = mv.make_device_plan();
                                    std::vector<double> y = p.total_psi == n ? replay_plan_host(p, psi)
                                                                             : std::vector<double>(psi.size(), 0.0);
                                    compop_allreduce_sum(y.data(), y.size(), c);
                                    const double dev = rel_dev(refs[si], y);
                                    if (c.root() && !(dev < 1e-12))
                                        std::printf(
                                            "    bond %d, the %s half normal, %d columns, box %d x %d x %d x %d (asked "
                                            "%d x %d x %d), %s: %.2e\n",
                                            b,
                                            sys_normal ? "sys" : "env",
                                            cols,
                                            box.k,
                                            box.j,
                                            box.p,
                                            box.h,
                                            want.k,
                                            want.j,
                                            want.p,
                                            store_names[st],
                                            dev);
                                    worst = std::max(worst, dev);
                                    ++builds;
                                    if (other)
                                        ++others;
                                    if (box.h > 1)
                                        ++halved;
                                }
                            }
                        }
            }
        }
    }
    compop_cfg_set(saved);
    compop_allreduce_max_doubles(&worst, 1);
    double tot[3] = {static_cast<double>(whole_one[0]),
                     static_cast<double>(whole_one[1]),
                     static_cast<double>(whole_one[2])};
    compop_allreduce_sum(tot, 3, c);
    compop_allreduce_max(adj_bad);
    if (c.root())
        std::printf("  %d builds (%d on a box a bond short of keys takes in place of the requested one, %d with the "
                    "adjoints on a half of their own): the ranks' σ against the whole bond's %.2e; S, one-index and H "
                    "terms whole in a box without panels %.0f, with column panels %.0f, with one-index and H panels "
                    "%.0f; adjoints off the column panels: %d\n",
                    builds,
                    others,
                    halved,
                    worst,
                    tot[0],
                    tot[1],
                    tot[2],
                    adj_bad);
    CHECK(builds > 0);
    CHECK(worst < 1e-12);
    CHECK(tot[2] == 0.0 && adj_bad == 0);
    if (np > 1)
        CHECK(tot[0] > 0.0 && others > 0);
    if (np >= 4)
        CHECK(halved > 0);
}

// Box shapes the grid cannot take stop on every rank with the reason, before the sweep.
void box_stops(const FCIDUMP& fd) {
    const int np = compop_mpi().size;
    const bool root = compop_mpi().root();
    struct Bad {
        int bk, bj;
        const char* want;
    };
    for (const Bad& b : {Bad{np + 1, 0, "do not divide"}, Bad{0, 0, "the panels are counts"}, Bad{1, -1, "counts"}}) {
        std::string why;
        try {
            solve(fd, 8, 0, 2, np, 1, b.bk, b.bj);
        }
        catch (const std::exception& e) {
            why = e.what();
        }
        CHECK(why.find(b.want) != std::string::npos);
        if (root)
            std::printf("  mv_box_k %d, mv_box_j %d on %d columns: %s\n", b.bk, b.bj, np, why.c_str());
    }
}

} // namespace

int main(int argc, char** argv) {
    const bool root = compop_mpi().root();
    if (gpu_available()) { // a card per rank, as a run selects it, and the device collectives
        compop_gpu_setup(kGpuDeviceAuto, true, true);
        compop_nccl_bootstrap();
    }
    if (argc >= 2) {
        const FCIDUMP fd = read_fcidump(argv[1]);
        if (root)
            std::printf("the box of a bond\n");
        bond_boxes();
        if (root)
            std::printf("the slots of a bond's keys (%d ranks)\n", compop_mpi().size);
        slot_tables(fd);
        if (root)
            std::printf("build_comp in row boxes (%d ranks)\n", compop_mpi().size);
        box_terms(fd);
        if (root)
            std::printf("plans in reach form: %s (%d ranks)\n", argv[1], compop_mpi().size);
        reach_plans(fd);
        if (root)
            std::printf("row boxes: %s\n", argv[1]);
        box_plans(fd);
        {
            const int m = argc >= 3 ? std::atoi(argv[2]) : 24;
            if (root)
                std::printf("the normal A/B blocks a K panel reads (states up to %d)\n", m);
            const int not_rect = panel_reads(fd, m, true);
            CHECK(not_rect == 0);
        }
        if (gpu_available()) {
            if (root)
                std::printf("runs with and without the reach form: %s\n", argv[1]);
            runs_agree(fd);
            if (root)
                std::printf("box shapes the grid cannot take\n");
            box_stops(fd);
        }
    }
    int fails = dmrg_test::failures();
    compop_allreduce_max(fails);
    if (root)
        std::printf(fails ? "FAILED\n" : "all checks passed\n");
    return fails ? 1 : 0;
}
