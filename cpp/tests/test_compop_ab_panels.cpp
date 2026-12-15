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

// The normal block's A/B as the panels of the row boxes (ab_panels): a run by row boxes with the panels agrees with the
// same run with the row copies, lossless (H4, every bond untruncated: to roundoff and with FCI) and untruncated at
// M = 160 (N2: the final energy and discarded weight to roundoff, every sweep to the Davidson tolerance), on one row of
// np columns and on two rows, with one and several panels of the complementary side and with several slots (blocks of
// which a panel holds no column included: a sector shorter than c_K rows); and with the one-index keys on their slots
// too (slot_panels, with grow_panels and s_rows) against neither; and with the P and Q formed by the slots (pq_slots)
// against without, on boxes of more than one slot; and with the normal side's S′ as panels (s_panels) against the
// one-index keys on their slots without, and those panels copied out of the forming's device region against the keys
// downloaded and cut on the host; and the box the planner chooses (mv_box_plan) against the same box set by hand. With
// the panels a rank holds and receives the windows of its box (rowrep/device, abpanels/in), with pq_slots the P and Q
// of its slot's keys (pq/device): with at most half of the share without the gate, the largest rank holds less than
// without it; with the whole share, about as much. With the one-index keys on their slots every block of the chain
// holds its S by rows, the single-site blocks at the chain ends and the warm-up's included: after one sweep from a cold
// start (the environment side still the warm-up's host growth) and after a trial start from that chain (the warm-up
// grows by panels from the chain end), whose energy agrees with the same start without the slots.
//
// Usage: test_compop_ab_panels <h4 fcidump> <h4 fci energy> <n2 fcidump> [<shapes>]
// (<shapes>: only the first that many box shapes, for a quick check)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/retained.hpp"
#include "compop/util/lawcount.hpp"

using namespace compop;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  rank %d FAIL: %s\n", compop_mpi().rank, what.c_str());
        ++g_fail;
    }
}

struct Shape {
    int cols, k, j;
};

// The run on `shape` with the gates of `on`, and this rank's largest row-copy or panel bytes, the
// panel bytes it received and its largest formed P and Q.
struct Run {
    RunResult r;
    double held = 0.0, in = 0.0, pq = 0.0, sp = 0.0;
    double box_k = 0.0, box_j = 0.0; // the largest box the planner chose over the bonds (mv_box_plan)
};

Run solve(const FCIDUMP& fd,
          int max_bond,
          const Shape& sh,
          const std::function<void(Config&)>& on,
          int sweeps = 4,
          RetainedState* keep = nullptr) {
    RunOptions o = RunOptions::from_env();
    o.gpu = true;
    o.cfg.dist2d = 2;
    o.cfg.dist2d_cols = sh.cols;
    o.cfg.mv_reach = 1;
    o.cfg.mv_box_k = sh.k;
    o.cfg.mv_box_j = sh.j;
    o.cfg.law_report = 1;
    on(o.cfg);
    law_counts_clear();
    Run x;
    x.r = run_dmrg(fd, fd.nelec, fd.ms2, max_bond, sweeps, o, keep);
    for (const LawCount& c : law_counts()) {
        if (c.item == "rowrep/device")
            x.held = std::max(x.held, c.v);
        if (c.item == "abpanels/in")
            x.in += c.v;
        if (c.item == "pq/device")
            x.pq = std::max(x.pq, c.v);
        if (c.item == "spanels/device")
            x.sp = std::max(x.sp, c.v);
        if (c.item == "box/k")
            x.box_k = std::max(x.box_k, c.v);
        if (c.item == "box/j")
            x.box_j = std::max(x.box_j, c.v);
    }
    law_counts_clear();
    return x;
}

// Every block of the chain st holds its S by the rows of its sectors (s_rows), as the terms of the one-index
// keys on their slots read it: the same holders on every rank, and of every S key a rank holds the blocks of its
// rows only. Both single-site blocks at the chain ends are among them.
void check_s_rows(const RetainedState& st, const std::string& tag) {
    const int me = compop_mpi().rank;
    int ends = 0;
    for (const bool left : {true, false}) {
        const std::vector<RenormBlock>& blk = left ? st.Lblk : st.Rblk;
        for (std::size_t k = 0; k < blk.size(); ++k) {
            const RenormBlock& X = blk[k];
            if (X.dim() == 0 || X.e.orbs.empty())
                continue;
            const std::string at = tag + ": " + (left ? "L" : "R") + "[" + std::to_string(k) + "]";
            if (X.e.orbs.size() == 1)
                ++ends;
            check(X.s_rows.size() == X.secs.size(), at + " holds its S whole");
            if (X.s_rows.size() != X.secs.size())
                continue;
            std::vector<double> h(2 * X.s_rows.size());
            for (std::size_t q = 0; q < X.s_rows.size(); ++q) {
                h[q] = X.s_rows[q];
                h[X.s_rows.size() + q] = -X.s_rows[q];
            }
            compop_allreduce_max_doubles(h.data(), h.size());
            for (std::size_t q = 0; q < X.s_rows.size(); ++q)
                check(h[q] == -h[X.s_rows.size() + q], at + ": the holders differ between the ranks");
            for (const auto& kv : X.S.m)
                for (const int bra : kv.second.bra)
                    check(X.s_rows[static_cast<std::size_t>(bra)] == me, at + ": an S block of another rank's rows");
        }
    }
    check(ends == 2, tag + ": " + std::to_string(ends) + " single-site blocks at the chain ends");
}

// What a comparison checks of the ranks' bytes: the A/B panels against the row copies, the P and Q
// formed by slots against those formed for every key of the row, or nothing (the small chains, whose
// short bonds take smaller boxes).
enum class Bytes { Panels, PqSlots, SPanels, None };

// Each shape with the gates of `with` against the same with the gates of `without`.
void compare(const FCIDUMP& fd,
             int max_bond,
             double tol,
             double band,
             const std::vector<Shape>& shapes,
             const std::function<void(Config&)>& without,
             const std::function<void(Config&)>& with,
             const char* what,
             Bytes bytes = Bytes::Panels) {
    const bool root = compop_mpi().root();
    for (const Shape& sh : shapes) {
        const std::string tag = std::string(what) + ", " + std::to_string(sh.cols) + " columns, box "
                                + std::to_string(sh.k) + " x " + std::to_string(sh.j);
        const Run off = solve(fd, max_bond, sh, without);
        const Run on = solve(fd, max_bond, sh, with);
        double de = on.r.sweep_energies.size() == off.r.sweep_energies.size() ? 0.0 : 1e300;
        for (std::size_t s = 0; s < std::min(on.r.sweep_energies.size(), off.r.sweep_energies.size()); ++s)
            de = std::max(de, std::fabs(on.r.sweep_energies[s] - off.r.sweep_energies[s]));
        const double d_final = std::fabs(on.r.energy - off.r.energy);
        const double d_disc = std::fabs(on.r.discarded - off.r.discarded);
        check(d_final <= tol, tag + ": the energy differs by " + std::to_string(d_final));
        check(d_disc <= tol, tag + ": the discarded weight differs by " + std::to_string(d_disc));
        check(de <= band, tag + ": a sweep energy differs by " + std::to_string(de));
        // the largest rank's A/B and formed P/Q bytes without and with the gates, and what the panels
        // received
        double big[6] = {off.held, on.held, on.in, off.pq, on.pq, on.sp};
        compop_allreduce_max_doubles(big, 6);
        const double held[2] = {big[0], big[1]}, in = big[2], pq[2] = {big[3], big[4]};
        const int j = sh.j > 0 ? sh.j : sh.cols / sh.k;
        const int slots = sh.cols / (sh.k * j);
        // the share a rank holds: of the copies c_J/P_c (twice that with c_J = 1 and c_K > 1), of the
        // row's P and Q 1/c_P
        const double share =
            bytes == Bytes::Panels ? static_cast<double>(j) / sh.cols * (j == 1 && sh.k > 1 ? 2.0 : 1.0) : 1.0 / slots;
        const double a = bytes == Bytes::Panels ? held[0] : pq[0], b = bytes == Bytes::Panels ? held[1] : pq[1];
        if (bytes == Bytes::Panels)
            check(b > 0.0 && in > 0.0, tag + ": no panel held or received");
        if (bytes == Bytes::SPanels)
            check(big[5] > 0.0, tag + ": no S' panel held");
        // With a share below one the largest rank holds less than without the gates, below 0.8 of it from half the
        // share down. With a share of one the panels of a box hold the copies once on average over its panels, and
        // the largest one more by the rounding of the cut: of a sector of odd length the last panel takes the
        // middle row, in both windows.
        if (bytes == Bytes::Panels || bytes == Bytes::PqSlots)
            check(b > 0.0 && b <= a * (share < 1.0 ? 1.0 + 1e-12 : 1.1),
                  tag + ": the gates hold more than without them");
        if ((bytes == Bytes::Panels || bytes == Bytes::PqSlots) && share <= 0.5)
            check(b < 0.8 * a, tag + ": the gates hold about as much as without them");
        if (root)
            std::printf("  %s: %.12f (dE %.1e, d discarded %.1e, max |dE| over the sweeps %.1e); largest rank: "
                        "A/B %.0f B against %.0f B, P/Q %.0f B against %.0f B (%.2f, share %.2f), %.0f B of "
                        "panels received, %.0f B of S' panels\n",
                        tag.c_str(),
                        on.r.energy,
                        d_final,
                        d_disc,
                        de,
                        held[1],
                        held[0],
                        pq[1],
                        pq[0],
                        a > 0.0 ? b / a : 0.0,
                        share,
                        in,
                        big[5]);
        std::fflush(stdout);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: %s <h4 fcidump> <h4 fci> <n2 fcidump>\n", argv[0]);
        return 2;
    }
    if (!gpu_available()) {
        std::printf("SKIP: test_compop_ab_panels (no CUDA device)\n");
        return 0;
    }
    const int np = compop_mpi().size;
    if (np < 2) {
        std::printf("SKIP: test_compop_ab_panels (row boxes need more than one rank)\n");
        return 0;
    }
    const FCIDUMP h4 = read_fcidump(argv[1]);
    const double fci = std::atof(argv[2]);
    const FCIDUMP n2 = read_fcidump(argv[3]);
    // one row of np columns: c_K panels of the normal side, the rest to the complementary side or slots
    std::vector<Shape> shapes = {{np, 2, 1}, {np, 1, 1}};
    if (np >= 4) {
        shapes.push_back({np, 2, 0});
        shapes.push_back({np, np, 1});
        shapes.push_back({2, 2, 1}); // two rows of two columns
    }
    if (argc > 4 && std::atoi(argv[4]) > 0)
        shapes.resize(std::min(shapes.size(), static_cast<std::size_t>(std::atoi(argv[4]))));
    // with the one-index keys on their slots: two panels of the normal side on one row and on two rows
    std::vector<Shape> slot_shapes;
    for (const Shape& sh : shapes)
        if (sh.k == 2)
            slot_shapes.push_back(sh);
    const auto none = [](Config&) {};
    const auto panels = [](Config& c) { c.ab_panels = 1; };
    // the one-index keys on their slots need the S held by rows, which needs the device-region comp-S (also without
    // a device transport: the ranks of a test may share a device)
    const auto rows = [](Config& c) {
        c.grow_panels = 1;
        c.s_rows = 1;
        c.s_device_reduce = true;
    };
    const auto slots = [&](Config& c) {
        rows(c);
        c.slot_panels = 1;
        c.ab_panels = 1;
    };
    {
        const Run lossless = solve(h4, 64, shapes.front(), panels);
        check(std::fabs(lossless.r.energy - fci) < 1e-9,
              "the lossless energy with the panels: " + std::to_string(lossless.r.energy - fci));
    }
    compare(h4, 64, 1e-12, 1e-12, shapes, none, panels, "lossless", Bytes::None);
    compare(n2, 160, 1e-8, 1e-3, shapes, none, panels, "N2 M=160");
    compare(n2, 160, 1e-8, 1e-3, slot_shapes, rows, slots, "N2 M=160, with the one-index keys on their slots");
    // the chain's blocks with the one-index keys on their slots, from a cold start and from a trial start
    for (const Shape& sh : slot_shapes) {
        const std::string tag = "N2 M=160, the S of every block by rows, " + std::to_string(sh.cols) + " columns, box "
                                + std::to_string(sh.k) + " x " + std::to_string(sh.j);
        double e[2] = {0.0, 0.0};
        for (int g = 0; g < 2; ++g) {
            const std::function<void(Config&)> on =
                g ? std::function<void(Config&)>(slots) : std::function<void(Config&)>(rows);
            RetainedState st;
            solve(n2, 160, sh, on, 1, &st);
            check_s_rows(st, tag + (g ? ", slots" : ", rows") + ", one sweep from a cold start");
            st.isometries_only = true; // a trial start from the environment chain
            e[g] = solve(n2, 160, sh, on, 4, &st).r.energy;
            check_s_rows(st, tag + (g ? ", slots" : ", rows") + ", from a trial start");
        }
        const double d = std::fabs(e[1] - e[0]);
        check(d <= 1e-8, tag + ": from a trial start the energy differs by " + std::to_string(d));
        if (compop_mpi().root())
            std::printf("  %s: %.12f from a trial start (dE %.1e)\n", tag.c_str(), e[1], d);
        std::fflush(stdout);
    }
    // the P and Q formed by the slots, on the shapes of more than one slot
    std::vector<Shape> pq_shapes;
    for (const Shape& sh : shapes)
        if (sh.cols / (sh.k * (sh.j > 0 ? sh.j : sh.cols / sh.k)) > 1)
            pq_shapes.push_back(sh);
    const auto by_slots = [&](Config& c) {
        panels(c);
        c.pq_slots = 1;
    };
    compare(h4, 64, 1e-12, 1e-12, pq_shapes, panels, by_slots, "lossless, P/Q by slots", Bytes::None);
    compare(n2, 160, 1e-8, 1e-3, pq_shapes, panels, by_slots, "N2 M=160, P/Q by slots", Bytes::PqSlots);
    // the normal side's S' of the one-index keys as the panels of the boxes
    const auto s_panels = [&](Config& c) {
        slots(c);
        c.s_panels = 1;
    };
    compare(n2, 160, 1e-8, 1e-3, slot_shapes, slots, s_panels, "N2 M=160, S' panels", Bytes::SPanels);
    // the panels copied out of the forming's device region against the keys cut on the host: the same
    // blocks, windows and values
    const auto s_panels_host = [&](Config& c) {
        slots(c);
        c.s_panels = 2;
    };
    compare(n2,
            160,
            1e-10,
            1e-10,
            slot_shapes,
            s_panels_host,
            s_panels,
            "N2 M=160, S' panels from the device region against through the host",
            Bytes::SPanels);
    // the box the planner chooses per bond: on one row of np columns (2, 2) where it tiles the row, else
    // (1, 1); the run as the same box set by hand
    {
        const auto planned = [&](Config& c) {
            s_panels(c);
            c.mv_box_plan = 1;
        };
        const Shape sh = np % 4 == 0 ? Shape{np, 2, 2} : Shape{np, 1, 1};
        const Run fixed = solve(n2, 160, sh, s_panels);
        const Run plan = solve(n2, 160, sh, planned);
        const double d = std::fabs(plan.r.energy - fixed.r.energy);
        const std::string tag =
            "N2 M=160, the planned box against " + std::to_string(sh.k) + " x " + std::to_string(sh.j);
        check(d <= 1e-10, tag + ": the energy differs by " + std::to_string(d));
        check(plan.box_k == sh.k && plan.box_j == sh.j,
              tag + ": the largest planned box is " + std::to_string(plan.box_k) + " x " + std::to_string(plan.box_j));
        if (compop_mpi().root())
            std::printf("  %s: %.12f (dE %.1e), largest planned box %.0f x %.0f\n",
                        tag.c_str(),
                        plan.r.energy,
                        d,
                        plan.box_k,
                        plan.box_j);
        std::fflush(stdout);
    }
    int fail = g_fail;
    compop_allreduce_max(fail);
    if (compop_mpi().root())
        std::printf("%s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
