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

// The windowed matvec (Config::mv_windows). The windows of a q-group layout: whole groups, at most
// the budget unless one group passes it, the input set of every window exactly the windows of its
// groups shifted by the 13 two-body shifts, the input slots of windows whose live steps meet
// disjoint (decoupled: no two windows share an input slot or a σ place). The row slices and the parts of the windows:
// one all-to-all each way and back bit for bit, the gathered parts the whole vector. On the device (one rank) a bond
// plan cut into many windows applies like the plan without windows (whole vectors window by window, and the parts apply
// of one and of three columns), and its diagonal plan gives the packed diagonal bit for bit, whole
// and window by window. Runs with the windows (forced small, and the default) agree with
// runs without them, one and two roots, in and out of core: untruncated always (the final energy and
// discarded weight), truncated where the truncated run is stable under roundoff.
//
// Usage: test_compop_mv_windows [<n2 fcidump>]   (any rank count)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/gpu_layout.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/heff/comp.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/matvec/expander.hpp"
#include "compop/matvec/psi_layout.hpp"
#include "compop/matvec/windows.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/solver/vec_parts.hpp"
#include "compop/solver/vector_space.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/util/config.hpp"
#include "test_run.hpp"
#include "test_util.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {

const SymmetryRules& u1 = symmetry_rules(SymMode::U1);

// Sector tables of a bond: labels (n, 2sz) for n in [n0, n0 + count), 2sz in {−1, 1} (odd n) or
// {−2, 0, 2} (even n), each of len + (n % 3) states.
std::vector<SecRange> sectors(int n0, int count, int len) {
    std::vector<SecRange> s;
    int start = 0;
    for (int n = n0; n < n0 + count; ++n)
        for (int sz = (n & 1) ? -1 : -2; sz <= ((n & 1) ? 1 : 2); sz += 2) {
            const int l = len + n % 3;
            s.push_back({SZ(n, sz), start, l});
            start += l;
        }
    return s;
}

// The windows of a layout against their definition.
void check_windows(const PsiLayout& L, const VecWindows& w, long maxd, int np) {
    const std::vector<SZ> sh = u1_group_shifts();
    CHECK(!w.empty());
    CHECK(w.win.front().lo == 0 && w.win.back().hi == L.total);
    long rows = 0;
    for (int k = 0; k < w.count(); ++k) {
        const VecWindows::Win& x = w.win[static_cast<std::size_t>(k)];
        CHECK(x.g_lo < x.g_hi);
        CHECK(x.lo == L.grp[static_cast<std::size_t>(x.g_lo)].off);
        const PsiLayout::Group& last = L.grp[static_cast<std::size_t>(x.g_hi) - 1];
        CHECK(x.hi == last.off + last.len);
        CHECK(x.b_lo == L.grp[static_cast<std::size_t>(x.g_lo)].b0 && x.b_hi == last.b1);
        CHECK(x.hi - x.lo <= maxd || x.g_hi - x.g_lo == 1);
        if (k + 1 < w.count()) {
            CHECK(x.hi == w.win[static_cast<std::size_t>(k) + 1].lo);
            // a window is closed only when the next group would pass the budget
            CHECK(x.hi - x.lo + L.grp[static_cast<std::size_t>(x.g_hi)].len > maxd);
        }
        CHECK(x.part * np >= x.hi - x.lo && (x.part - 1) * np < x.hi - x.lo);
        CHECK(x.off == rows);
        rows += x.part;
        CHECK(w.window_of(x.lo) == k && w.window_of(x.hi - 1) == k);
        // the input set, by brute force
        std::vector<int> want;
        for (int g = x.g_lo; g < x.g_hi; ++g)
            for (const SZ& d : sh)
                for (std::size_t h = 0; h < L.grp.size(); ++h)
                    if (L.grp[h].q == L.grp[static_cast<std::size_t>(g)].q - d)
                        want.push_back(w.window_of(L.grp[h].off));
        std::sort(want.begin(), want.end());
        want.erase(std::unique(want.begin(), want.end()), want.end());
        const std::vector<int> got(w.in.begin() + w.in_lo[static_cast<std::size_t>(k)],
                                   w.in.begin() + w.in_lo[static_cast<std::size_t>(k) + 1]);
        CHECK(got == want);
        CHECK(w.reads(k, k));
    }
    CHECK(w.rows == rows);
    // the σ places: in the output buffer; decoupled one after the other, lean two alternating
    for (int k = 0; k < w.count(); ++k) {
        const VecWindows::Win& x = w.win[static_cast<std::size_t>(k)];
        CHECK(x.spos >= 0 && x.spos + w.slot(k) <= w.sig_len);
        if (w.lean)
            CHECK(x.spos == (k % 2) * w.sig_doubles);
        else
            CHECK(x.spos == (k == 0 ? 0 : w.win[static_cast<std::size_t>(k) - 1].spos + w.slot(k - 1)));
    }
    // the slots: in the buffer, read windows placed, live steps that meet never share memory (no two
    // windows share memory when decoupled)
    for (int i = 0; i < w.count(); ++i) {
        const VecWindows::Win& a = w.win[static_cast<std::size_t>(i)];
        CHECK((a.first >= 0) == (a.pos >= 0));
        if (a.pos < 0)
            continue;
        CHECK(a.first <= a.last && a.pos + w.slot(i) <= w.in_doubles);
        CHECK(w.slot(i) <= w.sig_doubles);
        for (int j = i + 1; j < w.count(); ++j) {
            const VecWindows::Win& b = w.win[static_cast<std::size_t>(j)];
            if (b.pos < 0 || (w.lean && (a.first - 1 > b.last || b.first - 1 > a.last)))
                continue;
            CHECK(a.pos + w.slot(i) <= b.pos || b.pos + w.slot(j) <= a.pos);
        }
    }
}

void planner() {
    const std::vector<SZ> sh = u1_group_shifts();
    CHECK(sh.size() == 13);
    const std::vector<SecRange> Ls = sectors(2, 7, 3), Rs = sectors(1, 7, 2);
    const PsiLayout L = psi_layout_u1(SZ(9, 1), Ls, Rs, PsiOrder::QGroup);
    int cases = 0, most = 0;
    for (const long maxd : {1L, 37L, 200L, 1000L, L.total})
        for (const int np : {1, 3, 7})
            for (const bool lean : {false, true}) {
                const VecWindows w = plan_vec_windows(L, sh, maxd, np, lean);
                CHECK(w.lean == lean);
                check_windows(L, w, maxd, np);
                most = std::max(most, w.count());
                ++cases;
            }
    CHECK(most == static_cast<int>(L.grp.size())); // a budget of one double: a window per group
    CHECK(vec_window_doubles(0, 100) == (1L << 20) && vec_window_doubles(0, 80L << 20) == (10L << 20)
          && vec_window_doubles(77, 1L << 40) == 77);
    if (compop_mpi().root())
        std::printf("  %d plans of %zu groups (%ld doubles): up to %d windows\n", cases, L.grp.size(), L.total, most);
}

// Row slices and parts of a columns, there and back.
void parts_moves() {
    const Comm& c = compop_mpi();
    const std::vector<SecRange> Ls = sectors(2, 7, 3), Rs = sectors(1, 7, 2);
    const PsiLayout L = psi_layout_u1(SZ(9, 1), Ls, Rs, PsiOrder::QGroup);
    const long n = L.total;
    const std::size_t nl = row_slice_len(n, c.size);
    for (const long maxd : {1L, 50L, n}) {
        const VecWindows w = plan_vec_windows(L, u1_group_shifts(), maxd, c.size);
        for (const int a : {1, 3}) {
            std::vector<double> whole(static_cast<std::size_t>(n) * a), rows(nl * a, 0.0), want(w.rows * a);
            for (int q = 0; q < a; ++q)
                for (long i = 0; i < n; ++i)
                    whole[static_cast<std::size_t>(q * n + i)] = 0.5 * static_cast<double>(i + 1) + 1000.0 * q;
            for (int q = 0; q < a; ++q) {
                for (std::size_t i = 0; i < nl; ++i) {
                    const std::size_t x = static_cast<std::size_t>(c.rank) * nl + i;
                    rows[q * nl + i] =
                        x < static_cast<std::size_t>(n) ? whole[static_cast<std::size_t>(q * n) + x] : 0.0;
                }
                parts_of_whole(w, whole.data() + static_cast<std::size_t>(q * n), c.rank, want.data() + q * w.rows);
            }
            std::vector<double> parts(w.rows * a, -1.0), back(nl * a, -1.0);
            rows_to_parts(w, n, rows.data(), nl, parts.data(), a, c);
            CHECK(parts == want);
            parts_to_rows(w, n, parts.data(), back.data(), nl, a, c);
            CHECK(back == rows);
            std::vector<double> all(static_cast<std::size_t>(w.rows) * c.size), got(static_cast<std::size_t>(n));
            compop_allgather_doubles(parts.data(), all.data(), static_cast<std::size_t>(w.rows), c);
            whole_of_parts(w, all.data(), got.data());
            CHECK(std::equal(got.begin(), got.end(), whole.begin()));
        }
    }
}

// The device space over the windows (parts) against its row-slice interface, on every rank: a
// term-share diagonal by ranges and by a whole vector completes to the sum of the shares; guess rows
// in, the Ritz vector of the one-column subspace out, bit for bit.
void space_parts() {
    const Comm& c = compop_mpi();
    if (!gpu_available())
        return;
    const std::vector<SecRange> Ls = sectors(2, 7, 3), Rs = sectors(1, 7, 2);
    const PsiLayout L = psi_layout_u1(SZ(9, 1), Ls, Rs, PsiOrder::QGroup);
    const long n = L.total;
    const Dist1D dist(u1, c);
    const std::size_t nl = row_slice_len(n, c.size);
    int checks = 0;
    for (const long maxd : {37L, 200L})
        for (const bool lean : {false, true}) {
            const VecWindows w = plan_vec_windows(L, u1_group_shifts(), maxd, c.size, lean);
            const std::unique_ptr<VectorSpace> sp = make_device_space(n, dist, w);
            sp->set_roots(1, 1);
            sp->allocate(8);
            CHECK(sp->rows() == nl);
            // the diagonal: rank r's share (r + 1) · f(x), completed
            const auto share = [&](long x) { return (c.rank + 1) * (0.25 + 0.001 * static_cast<double>(x)); };
            const double sum = c.size * (c.size + 1) / 2.0;
            std::vector<double> want(nl, 0.0), got(nl, -1.0);
            for (std::size_t i = 0; i < nl; ++i) {
                const long x = static_cast<long>(c.rank * nl + i);
                if (x < n)
                    want[i] = sum * (0.25 + 0.001 * static_cast<double>(x));
            }
            sp->load_diag_by(
                [&](long lo, long hi, double* out) {
                    for (long x = lo; x < hi; ++x)
                        out[x - lo] = share(x);
                },
                n,
                c.size > 1);
            sp->read_diag(got.data());
            double dev = 0.0;
            for (std::size_t i = 0; i < nl; ++i)
                dev = std::max(dev, std::fabs(got[i] - (c.size > 1 ? want[i] : want[i] / sum)));
            CHECK(dev < 1e-12);
            std::vector<double> whole(static_cast<std::size_t>(n));
            for (long x = 0; x < n; ++x)
                whole[static_cast<std::size_t>(x)] = share(x);
            sp->load_diag(whole.data(), c.size > 1);
            sp->read_diag(got.data());
            dev = 0.0;
            for (std::size_t i = 0; i < nl; ++i)
                dev = std::max(dev, std::fabs(got[i] - (c.size > 1 ? want[i] : want[i] / sum)));
            CHECK(dev < 1e-12);
            // the guess rows in, the Ritz vector of V = {guess} out
            std::vector<double> rows(nl, 0.0), back(nl, -1.0);
            for (std::size_t i = 0; i < nl; ++i) {
                const long x = static_cast<long>(c.rank * nl + i);
                if (x < n)
                    rows[i] = 1.0 + 0.5 * static_cast<double>(x % 97);
            }
            sp->load_guess_rows(rows.data());
            const double one = 1.0;
            sp->ritz(1, &one, 0.0);
            sp->store_x_rows(back.data());
            CHECK(back == rows);
            checks += 3;
        }
    int all = checks;
    compop_allreduce_max(all);
    if (c.root())
        std::printf("  %d checks of the space over the windows (%d ranks)\n", all, c.size);
}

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

// On the device: bond plans of N2 cut into many windows against the plan without them. Every rank
// builds the whole bond on its own (a one-rank run), so the parts apply over all ranks sums as many
// copies of the plan's σ; the parts are those of the windows over all ranks.
void executor_windows(const FCIDUMP& fd) {
    const Comm& c = compop_mpi();
    if (!gpu_available()) {
        if (c.root())
            std::printf("  (the executor check needs a device)\n");
        return;
    }
    const Config saved = compop_cfg();
    Config cfg = saved;
    CommScope alone(compop_mpi_self());
    dmrg_test::TestRun own(SymMode::U1);
    const auto test_run = [&own](SymMode = SymMode::U1) -> const RunContext& { return own.ctx; };
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    const double fill = static_cast<double>(fd.nelec) / K;
    double worst = 0.0;
    int plans = 0, most = 0, diag_plans = 0;
    for (const int b : {2, K / 2}) {
        RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b - 1; ++p)
            L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), 24, fill * (p + 1));
        RenormBlock R = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= b + 2; --q)
            R = cap_block(grow_renorm_left(test_run(), R, q, ints, complement(K, q, K - 1), none), 24, fill * (K - q));
        for (const bool sys_normal : {true, false}) {
            CompMatvec mv;
            mv.build(test_run(), build_comp(test_run(), L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, true));
            mv.set_chunk_budget(4096);
            cfg.mv_windows = 0;
            compop_cfg_set(cfg);
            const MatvecPlan full = mv.make_device_plan();
            const long n = full.total_psi;
            // the diagonal plan: the packed diagonal bit for bit, whole and over whole-block ranges
            {
                const std::unique_ptr<DiagonalPlan> dp = mv.diagonal_plan();
                CHECK(dp != nullptr);
                const std::vector<double> want = full.psi.pack(mv.diagonal());
                CHECK(dp->whole() == want);
                const VecWindows w = plan_vec_windows(full.psi, u1_group_shifts(), 64, 1);
                std::vector<double> got(static_cast<std::size_t>(n), -1.0);
                for (const VecWindows::Win& x : w.win)
                    dp->eval(x.lo, x.hi, got.data() + x.lo);
                CHECK(got == want);
                ++diag_plans;
            }
            for (const long maxd : {64L, 700L}) {
                cfg.mv_windows = 2;
                cfg.mv_window_doubles = maxd;
                cfg.mv_window_lean = maxd == 64 ? 1 : 0;
                compop_cfg_set(cfg);
                const MatvecPlan win = mv.make_device_plan();
                CHECK(win.windowed() && win.total_psi == n);
                if (!win.windowed())
                    continue;
                most = std::max(most, win.vw.count());
                std::mt19937 rng(static_cast<unsigned>(n + maxd));
                std::uniform_real_distribution<double> u(-1.0, 1.0);
                constexpr int kA = 3;
                std::vector<double> psi(static_cast<std::size_t>(n) * kA);
                for (double& v : psi)
                    v = u(rng);
                // this rank's partial σ, and the sum over the ranks
                std::vector<double> ref(static_cast<std::size_t>(n) * kA);
                for (int q = 0; q < kA; ++q) {
                    const std::vector<double> x(psi.begin() + q * n, psi.begin() + (q + 1) * n);
                    const std::vector<double> y = replay_plan_host(full, x);
                    std::copy(y.begin(), y.end(), ref.begin() + q * n);
                }
                std::vector<double> tot = ref;
                for (double& v : tot)
                    v *= c.size;
                // the same windows, their parts over all ranks
                MatvecPlan wp = win;
                wp.vw = plan_vec_windows(win.psi, u1_group_shifts(), maxd, c.size, win.vw.lean);
                CHECK(wp.vw.count() == win.vw.count());
                GpuExecutor gx(wp, nullptr, kA);
                // whole vectors, window by window
                std::vector<double> sig(static_cast<std::size_t>(n));
                gx.apply_host(psi.data(), sig.data());
                worst = std::max(worst, rel_dev(std::vector<double>(ref.begin(), ref.begin() + n), sig));
                // the parts of one and of three columns
                const VecWindows& w = wp.vw;
                const std::size_t rows = static_cast<std::size_t>(w.rows);
                for (const int a : {1, kA}) {
                    std::vector<double> xp(rows * a), want(rows * a), yp(rows * a, -3.0);
                    for (int q = 0; q < a; ++q) {
                        parts_of_whole(w, psi.data() + q * n, c.rank, xp.data() + q * rows);
                        parts_of_whole(w, tot.data() + q * n, c.rank, want.data() + q * rows);
                    }
                    double* dX = gpu_region_scratch_slot(xp.size(), 0);
                    double* dY = gpu_region_scratch_slot(yp.size(), 1);
                    gpu_region_upload(dX, xp.data(), xp.size());
                    gpu_region_upload(dY, yp.data(), yp.size());
                    gx.apply_parts_device(dX, dY, a, rows, c);
                    gpu_region_download(yp.data(), dY, yp.size());
                    worst = std::max(worst, rel_dev(want, yp));
                }
                ++plans;
            }
        }
    }
    compop_cfg_set(saved);
    compop_allreduce_max_doubles(&worst, 1);
    if (c.root())
        std::printf("  %d windowed bond plans (up to %d windows): worst relative deviation %.2e; %d diagonal plans\n",
                    plans,
                    most,
                    worst,
                    diag_plans);
    CHECK(plans == 8 && most > 4 && diag_plans == 4);
    CHECK(worst < 1e-12);
}

RunResult solve(const FCIDUMP& fd,
                int max_bond,
                int windows,
                long window_doubles,
                int roots,
                bool ooc,
                int lean,
                int qgroup = 1) {
    RunOptions o = RunOptions::from_env();
    o.gpu = true;
    o.ooc = ooc;
    o.nroots = roots;
    o.cfg.mv_windows = windows;
    o.cfg.mv_window_doubles = window_doubles;
    o.cfg.mv_window_lean = lean;
    o.cfg.psi_qgroup = qgroup;
    return run_dmrg(fd, fd.nelec, fd.ms2, max_bond, 4, o);
}

double max_sweep_de(const RunResult& a, const RunResult& b) {
    double de = a.sweep_energies.size() == b.sweep_energies.size() ? 0.0 : 1e300;
    for (std::size_t s = 0; s < std::min(a.sweep_energies.size(), b.sweep_energies.size()); ++s)
        de = std::max(de, std::fabs(a.sweep_energies[s] - b.sweep_energies[s]));
    return de;
}

// With the windows (forced at one rank) against without. Untruncated (M = 160, the discarded weight
// below 1e-6): the final energy and discarded weight agree; the energies of the first sweeps only to
// the Davidson tolerance, since the iterations stop at the residual. Truncated (M = 12) N2 has
// degenerate density eigenvalues at the cut (its π pairs), so which states a decimation keeps can
// follow roundoff and the run take another path: the truncated cases are printed, and checked only
// where the run without windows in the canonical order (other sums) stays on the path of the q-group
// order.
void runs_agree(const FCIDUMP& fd) {
    const bool root = compop_mpi().root();
    const int on = compop_mpi().size > 1 ? 1 : 2;
    struct Case {
        int m;
        long window_doubles;
        int roots;
        bool ooc;
        int lean;
    };
    const RunResult q = solve(fd, 12, 0, 0, 1, false, 0);
    const RunResult canon = solve(fd, 12, 0, 0, 1, false, 0, 0);
    const bool stable = max_sweep_de(q, canon) < 1e-8;
    if (root)
        std::printf("  M=12 without windows, canonical against q-group order: max sweep dE %.1e (%s)\n",
                    max_sweep_de(q, canon),
                    stable ? "the truncated cases are checked" : "the truncated cases are printed only");
    for (const Case k : {Case{12, 64, 1, true, 0},
                         Case{12, 300, 2, false, 1},
                         Case{160, 64, 1, true, 0},
                         Case{160, 64, 1, false, 1},
                         Case{160, 0, 1, false, 0},
                         Case{160, 300, 2, true, 0},
                         Case{160, 200, 2, false, 1}}) {
        const RunResult a = solve(fd, k.m, 0, 0, k.roots, k.ooc, 0);
        const RunResult b = solve(fd, k.m, on, k.window_doubles, k.roots, k.ooc, k.lean);
        const double de = max_sweep_de(a, b);
        if (k.m > 12) {
            CHECK(a.sweep_energies.size() == b.sweep_energies.size());
            CHECK(std::fabs(a.energy - b.energy) < 1e-8);
            CHECK(std::fabs(a.discarded - b.discarded) < 1e-8);
            CHECK(de < 1e-4);
        }
        else if (stable) {
            CHECK(de < 1e-8);
            CHECK(std::fabs(a.discarded - b.discarded) < 1e-8);
        }
        if (root)
            std::printf("  M=%d window %ld doubles%s, roots %d, ooc %d: without %.12f, with %.12f (max sweep dE %.1e, "
                        "discarded %.1e)\n",
                        k.m,
                        k.window_doubles,
                        k.lean ? " lean" : "",
                        k.roots,
                        k.ooc ? 1 : 0,
                        a.energy,
                        b.energy,
                        de,
                        b.discarded);
    }
}

} // namespace

int main(int argc, char** argv) {
    const bool root = compop_mpi().root();
    if (root)
        std::printf("window plans\n");
    planner();
    if (root)
        std::printf("row slices and window parts (%d ranks)\n", compop_mpi().size);
    parts_moves();
    if (gpu_available()) { // a card per rank, as a run selects it, and the device collectives
        compop_gpu_setup(kGpuDeviceAuto, true, true);
        compop_nccl_bootstrap();
    }
    if (root)
        std::printf("the device space over the windows\n");
    space_parts();
    if (argc >= 2) {
        const FCIDUMP fd = read_fcidump(argv[1]);
        if (root)
            std::printf("windowed executor: %s\n", argv[1]);
        executor_windows(fd);
        if (root)
            std::printf("runs with and without windows: %s\n", argv[1]);
        runs_agree(fd);
    }
    int fails = dmrg_test::failures();
    compop_allreduce_max(fails);
    if (root)
        std::printf(fails ? "FAILED\n" : "all checks passed\n");
    return fails ? 1 : 0;
}
