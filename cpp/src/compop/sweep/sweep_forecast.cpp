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

#include "compop/sweep/sweep_forecast.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "compop/algebra/dotblocks.hpp" // comp_s_by_columns
#include "compop/backend/memory.hpp"
#include "compop/matvec/estimate.hpp"
#include "compop/matvec/windows.hpp"
#include "compop/memory/planner.hpp"
#include "compop/renorm/estimate.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/store/estimate.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/sweep/bond_memory.hpp"
#include "compop/sweep/bond_panels.hpp"
#include "compop/util/config.hpp"

namespace compop {

namespace {

constexpr std::size_t kD = sizeof(double);
constexpr int kPhases = static_cast<int>(MemPhase::Predict) + 1;

// One rank's peaks of a bond per mode: the device per phase and the host.
struct RankPeaks {
    std::size_t device[static_cast<int>(BondMode::Count)][kPhases] = {};
    std::size_t host[static_cast<int>(BondMode::Count)] = {};
};

std::vector<int> orbs_between(int lo, int hi) {
    std::vector<int> o;
    for (int i = lo; i <= hi; ++i)
        o.push_back(i);
    return o;
}

// The peaks of bond b in a half of direction fwd on rank `rank`, per mode.
RankPeaks bond_peaks(const SweepForecastIn& in, int b, bool fwd, int rank) {
    RankPeaks pk;
    const RunContext& run = *in.run;
    const Config& cfg = run.cfg;
    const int K = in.K, np = in.np;
    const BlockShape L = b == 0 ? BlockShape() : in.L[static_cast<std::size_t>(b) - 1];
    const BlockShape R = b == K - 2 ? BlockShape() : in.R[static_cast<std::size_t>(b) + 2];
    const PlannerKnobs knobs = PlannerKnobs::of(cfg);
    const std::size_t baseline = in.cap.device_free;
    MemForecast f;
    BondBlocksIn bi;
    bi.rank = rank;
    bi.np = np;
    bi.total = in.cap.device_total;
    bi.cd_device = in.cd_device;
    bi.psi = estimate_psi_doubles(run.sym, L, R, in.target);
    // the incoming stash: the block the previous grow of this half made
    const bool stashed = fwd ? b >= 1 : b <= K - 3;
    BondInputs st;
    st.ab_offload = in.ab_offload;
    st.total = in.cap.device_total;
    const BlockShape& src = fwd ? L : R;
    const std::size_t stash_in = stashed ? estimate_stash_doubles(run, src, rank, np) : 0;
    bi.stash_in = stash_in <= plan_stash_budget(st, knobs) ? stash_in * kD : 0;
    // the A/B window: the other block under the offload
    std::size_t ab = 0;
    if (in.ab_offload) {
        bi.ab[0] = !fwd && b >= 1 ? &L : nullptr;
        bi.ab[1] = fwd && b <= K - 3 ? &R : nullptr;
        for (const BlockShape* X : bi.ab)
            if (X)
                ab += estimate_ab_owned_doubles(run, *X, rank, np) * kD;
        bi.ab_device = ab > 0;
    }
    const bool sys_normal = sys_normal_at(b, K);
    // above one rank the matvec reads only the normal block's A/B: a window of the complementary
    // block is released before the solve
    bi.ab_released = np > 1 && (fwd ? sys_normal : !sys_normal);
    BlockShape comp;
    if (sys_normal && b != K - 2) {
        comp = R;
        bi.comp_ext = orbs_between(0, b + 1);
    }
    else if (!sys_normal && b != 0) {
        comp = L;
        bi.comp_ext = orbs_between(b, K - 1);
    }
    if (!comp.empty() && !bi.comp_ext.empty())
        bi.comp = &comp;
    bi.comp_ab_stashed = in.ab_offload;
    if (bi.comp) { // the normal block's A/B panels of the row boxes
        // with mv_box_plan the planner's last box: the one every bond fits with when any box does
        const BoxShape want = cfg.mv_box_plan != 0 ? box_candidates(run.dist.grid().cols, cfg.mv_box_adj != 0).back()
                                                   : run.dist.requested_box();
        const AbPanelDoubles abp = forecast_ab_panels(run, sys_normal ? L : R, b, K, rank, true, want);
        bi.ab_panels = abp.on;
        bi.ab_panel_held = abp.held;
        bi.ab_panel_sent = abp.sent;
        bi.s_panels = forecast_s_panels(run, sys_normal ? L : R, b, K, rank, true, want);
    }
    bi.s_tiles = forecast_s_tiles(run, L, R, b, K, rank);
    bi.forming_budget = plan_forming_budget(knobs);
    bi.pq_slab = plan_pq_slab_budget(knobs, baseline);
    bi.comps_slab = plan_comps_slab_budget(knobs, baseline);
    bi.comps_residual = cfg.comps_residual_budget_doubles > 0 ? cfg.comps_residual_budget_doubles : (1L << 28);
    bi.stack_budget = cfg.stack_budget_doubles;
    bi.s_inflight = cfg.s_inflight;
    // the matvec: d_op from the shapes, Ψ and σ, the U/V floor; the Davidson's working subspace
    MatvecOpIn mi;
    mi.L = &L;
    mi.R = &R;
    mi.b = b;
    mi.K = K;
    mi.cd_region = in.cd_device;
    mi.cd_copies = in.cd_device && cd_region_leaves(run, L, R, np, in.cap.device_total);
    mi.ab_resident[0] = (bi.stash_in > 0 && fwd) || bi.ab[0] != nullptr;
    mi.ab_resident[1] = (bi.stash_in > 0 && !fwd) || bi.ab[1] != nullptr;
    mi.rank = rank;
    mi.np = np;
    bi.comps_device = comp_s_before_matvec(run.sym, np);
    if (bi.comps_device && (np <= 1 || comp_s_by_columns(run)))
        bi.comps_download = estimate_comp_s_download(run, mi);
    // with the one-index keys on their slots, the comp-S keys of the rank's slot in the box the panels take
    if (bi.comps_device && cfg.slot_panels != 0 && run.dist.cells_run()) {
        const BoxShape want = cfg.mv_box_plan != 0 ? box_candidates(run.dist.grid().cols, cfg.mv_box_adj != 0).back()
                                                   : run.dist.requested_box();
        if (want.on()) {
            const auto [orbs, comp_dot] = bond_pair_sides(b, K);
            const BoxShape box = bond_box(want,
                                          run.dist.grid().cols,
                                          bond_key_rows(run.dist, run.sym, orbs, comp_dot),
                                          cfg.mv_box_adj != 0);
            bi.comps_download = forecast_comp_s_slot_doubles(run, L, R, b, K, rank, box);
        }
    }
    forecast_bond_blocks(run, L, R, bi, f);
    const MatvecOpShape op = estimate_matvec_op(run, mi);
    const std::size_t psi = estimate_psi_doubles(run.sym, L, R, in.target);
    MatvecDevice md;
    md.op = op.formed + op.upload;
    const int k = std::max(in.nroots, 1);
    const std::size_t kk = static_cast<std::size_t>(k);
    // a windowed matvec holds its input slots and σ window buffers (and the staging of one
    // window's columns) instead of Ψ and σ, and the Davidson its parts without the whole-length pair
    const VecWindows vw = vec_windows_on(cfg, run.sym.spin_adapted(), np) && !L.empty() && !R.empty()
                              ? vec_windows_of(in.target, L.secs, R.secs, cfg, np)
                              : VecWindows{};
    md.work =
        (vw.empty() ? 2 * psi : static_cast<std::size_t>(vw.in_doubles + vw.sig_len + (k > 1 ? vw.sig_doubles : 0)))
            * kk
        + 2 * (std::size_t{16} << 20);
    forecast_matvec(md, f);
    // the fine forming's rows beside the stream, under row boxes by cells
    if (op.fine > 0 && run.dist.cells_run()) {
        const BoxShape want =
            cfg.mv_box_plan != 0 ? box_candidates(run.dist.grid().cols).back() : run.dist.requested_box();
        if (want.on())
            f.add(MemTag::CdRegion, op.fine * kD, MemPhase::Matvec, MemPhase::Matvec, MemFigure::Bound);
    }
    const int min_dim = dav_min_subspace(k);
    const int maxdim = k > 1 ? std::max(cfg.dav_maxdim, min_dim) : cfg.dav_maxdim;
    const int dav_dim = cfg.dav_reserve_dim > 0   ? std::min(maxdim, std::max(cfg.dav_reserve_dim, k > 1 ? min_dim : 0))
                        : cfg.dav_reserve_dim < 0 ? std::min(maxdim, min_dim)
                                                  : maxdim;
    { // the working subspace as dav_working_bytes counts it, over a Ψ that may pass 32 bits here
        const std::size_t nl = vw.empty() ? (psi + static_cast<std::size_t>(np) - 1) / static_cast<std::size_t>(np)
                                          : static_cast<std::size_t>(vw.rows);
        const std::size_t full = np <= 1 || !vw.empty() ? 0 : 2 * kk * nl * static_cast<std::size_t>(np);
        f.add(MemTag::Davidson,
              ((2 * static_cast<std::size_t>(dav_dim) + 3 * kk + 3) * nl + full) * kD + kDavVramMarginBytes,
              MemPhase::Davidson,
              MemPhase::Davidson,
              MemFigure::Bound);
    }
    // the grow of this half's block
    const std::size_t gi_y = fwd ? static_cast<std::size_t>(b) : static_cast<std::size_t>(b) + 1;
    const BlockShape& Y = fwd ? in.L[gi_y] : in.R[gi_y];
    const MemForecast before_grow = f;
    const bool grows = !Y.empty() && !src.empty();
    GrowIn gi;
    std::vector<int> ext_x, ext_y;
    const std::size_t device =
        in.cap.device_total > in.cap.device_overhead ? in.cap.device_total - in.cap.device_overhead : 0;
    if (grows) {
        gi.rank = rank;
        gi.np = np;
        gi.stash_in = stashed;
        gi.psi = psi;
        st.dop_slot = md.op;
        gi.stash_cap = plan_stash_budget(st, knobs);
        gi.grow_res = plan_grow_res_budget(knobs);
        gi.comps_slab = bi.comps_slab;
        gi.panels = cfg.grow_panels != 0 && np > 1 && !run.sym.spin_adapted();
        ext_x = fwd ? orbs_between(b, K - 1) : orbs_between(0, b + 1);
        ext_y = fwd ? orbs_between(b + 1, K - 1) : orbs_between(0, b);
        // the grown S from the matvec's S' of this half: the half's comp-S this rank holds
        if (cfg.grow_s_mv == 1 && np > 1 && !run.sym.spin_adapted()) {
            gi.s_from_mv = true;
            gi.s_split = s_split_at(np, n_one_channels(run.sym) * K, cfg.s_split, run.sym);
            gi.kept_s = estimate_comp_s_doubles(run, src, ext_y, fwd, rank, np, gi.s_split);
        }
        gi.stash_cap = forecast_grow_placed(run, src, ext_x, Y, ext_y, gi, f, device);
    }
    // host: the blocks the bond holds and the solve's vectors
    std::size_t blocks = 0;
    const auto add_block = [&](const BlockShape& X, const std::vector<int>& ext) {
        if (!X.empty())
            blocks += estimate_block_doubles(run, X, ext, rank, np).total() * kD;
    };
    if (in.ooc) {
        add_block(L, orbs_between(b, K - 1));
        add_block(R, orbs_between(0, b + 1));
    }
    else {
        for (int i = 0; i < K; ++i) {
            add_block(in.L[static_cast<std::size_t>(i)], orbs_between(i + 1, K - 1));
            add_block(in.R[static_cast<std::size_t>(i)], orbs_between(0, i - 1));
        }
    }
    // with the cre rows divided, the owners' cre and des whole from the comp-S forming to the end of the solve
    for (const BlockShape* X : {&L, &R})
        if (!X->empty())
            blocks += estimate_cd_rows_own_doubles(run, *X, rank, np) * kD;
    forecast_host(in.host_base,
                  blocks,
                  psi,
                  f,
                  k,
                  psi_parts_at(run, b, K, false) ? np : 1,
                  static_cast<std::size_t>(2 * vw.sig_doubles));
    // out of core the A/B the stash does not hold go to the pager when the grow's host memory would
    // pass the room
    const std::size_t room_host = plan_host_room(in.cap);
    const auto grow_host = [&] {
        return f.phase_space_bytes(MemPhase::Grow, MemSpace::Host) + f.phase_bytes(MemPhase::Grow, MemKind::Pinned);
    };
    if (grows && in.ooc && in.ab_offload && room_host > 0 && grow_host() > room_host
        && estimate_stash_doubles(run, Y, rank, np) > gi.stash_cap) {
        f = before_grow;
        gi.ab_streamed = true;
        forecast_grow(run, src, ext_x, Y, ext_y, gi, f);
        forecast_host(in.host_base,
                      blocks,
                      psi,
                      f,
                      k,
                      psi_parts_at(run, b, K, false) ? np : 1,
                      static_cast<std::size_t>(2 * vw.sig_doubles));
    }
    // the modes, each adding its change to the previous ones
    const std::size_t grown = f.named_bytes(MemPhase::Grow, MemSpace::Host, "grown block");
    const std::size_t window = static_cast<std::size_t>(plan_window_budget(knobs)) * kD;
    const std::size_t formed = op.formed * kD;
    for (int m = 0; m < static_cast<int>(BondMode::Count); ++m) {
        std::size_t host = 0;
        for (int p = 0; p < kPhases; ++p) {
            const MemPhase ph = static_cast<MemPhase>(p);
            long long dev = static_cast<long long>(f.phase_bytes(ph));
            const long long h =
                static_cast<long long>(f.phase_space_bytes(ph, MemSpace::Host) + f.phase_bytes(ph, MemKind::Pinned));
            long long hh = h;
            if (m >= static_cast<int>(BondMode::CdRelease) && p > static_cast<int>(MemPhase::Matvec))
                dev -= static_cast<long long>(f.phase_tag_bytes(ph, MemTag::CdRegion));
            if (m >= static_cast<int>(BondMode::Rolling) && f.alive(ph, MemTag::OpPool))
                dev -= static_cast<long long>(formed) - static_cast<long long>(std::min(window, formed));
            // a parked stash leaves the device for the solve; its host copy lives until the grow
            // brings it back, before the grown block arrives
            if (m >= static_cast<int>(BondMode::Park) && p >= static_cast<int>(MemPhase::Matvec)) {
                if (p <= static_cast<int>(MemPhase::Measure))
                    dev -= static_cast<long long>(bi.stash_in);
                if (p < static_cast<int>(MemPhase::Grow))
                    hh += static_cast<long long>(bi.stash_in);
                else if (p == static_cast<int>(MemPhase::Grow))
                    hh += std::max(0LL, static_cast<long long>(bi.stash_in) - static_cast<long long>(grown));
            }
            if (m >= static_cast<int>(BondMode::AbHost)) {
                dev -= static_cast<long long>(f.phase_tag_bytes(ph, MemTag::AbRegion));
                hh += static_cast<long long>(ab);
            }
            pk.device[m][p] = static_cast<std::size_t>(std::max(0LL, dev));
            host = std::max(host, static_cast<std::size_t>(std::max(0LL, hh)));
        }
        pk.host[m] = host;
    }
    return pk;
}

} // namespace

const char* bond_mode_name(BondMode m) {
    static const char* const names[] = {"resident", "cd-release", "rolling", "park", "ab-host"};
    return names[static_cast<int>(m)];
}

std::size_t plan_device_room(const Capacity& cap) {
    const std::size_t margin = std::max(cap.device_free / 10, std::size_t{2} << 30);
    return cap.device_free > margin ? cap.device_free - margin : 0;
}

std::size_t plan_host_room(const Capacity& cap) {
    return cap.host - cap.host / 10;
}

std::vector<BondFit> forecast_sweep(const SweepForecastIn& in, bool fwd) {
    std::vector<BondFit> rows;
    const int K = in.K;
    const double safety = in.run->cfg.plan_safety > 0 ? in.run->cfg.plan_safety : 1.0;
    const std::size_t room_dev = plan_device_room(in.cap), room_host = plan_host_room(in.cap);
    for (int i = 0; i <= K - 2; ++i) {
        const int b = fwd ? i : K - 2 - i;
        if ((b != 0 && in.L[static_cast<std::size_t>(b) - 1].empty())
            || (b != K - 2 && in.R[static_cast<std::size_t>(b) + 2].empty()))
            continue;
        // the worst rank per mode and phase
        RankPeaks worst;
        for (int r = 0; r < in.np; ++r) {
            const RankPeaks pk = bond_peaks(in, b, fwd, r);
            for (int m = 0; m < static_cast<int>(BondMode::Count); ++m) {
                worst.host[m] = std::max(worst.host[m], pk.host[m]);
                for (int p = 0; p < kPhases; ++p)
                    worst.device[m][p] = std::max(worst.device[m][p], pk.device[m][p]);
            }
        }
        BondFit row;
        row.b = b;
        row.fwd = fwd;
        const auto peak = [&](int m, int* at) {
            std::size_t best = 0;
            for (int p = 0; p < kPhases; ++p)
                if (worst.device[m][p] >= best) {
                    best = worst.device[m][p];
                    *at = p;
                }
            return static_cast<std::size_t>(static_cast<double>(best) * safety);
        };
        int at = 0;
        row.resident = peak(0, &at);
        row.fits = false;
        for (int m = 0; m < static_cast<int>(BondMode::Count) && !row.fits; ++m) {
            row.mode = static_cast<BondMode>(m);
            row.device = peak(m, &at);
            row.phase = at;
            row.host = static_cast<std::size_t>(static_cast<double>(worst.host[m]) * safety);
            row.fits = (room_dev == 0 || row.device <= room_dev) && (room_host == 0 || row.host <= room_host);
        }
        rows.push_back(row);
    }
    return rows;
}

std::string forecast_table(const std::vector<BondFit>& rows, const SweepForecastIn& in, bool all) {
    const double gib = 1073741824.0;
    std::string out;
    char buf[256];
    std::snprintf(buf,
                  sizeof buf,
                  "[mem-plan] device room %.1f GiB (free %.1f less the margin) · host room %.1f GiB per rank\n",
                  plan_device_room(in.cap) / gib,
                  in.cap.device_free / gib,
                  plan_host_room(in.cap) / gib);
    out += buf;
    int moved = 0, misfit = 0;
    std::size_t peak = 0;
    for (const BondFit& r : rows) {
        moved += r.mode != BondMode::Resident ? 1 : 0;
        misfit += r.fits ? 0 : 1;
        peak = std::max(peak, r.device);
        if (!all && r.fits)
            continue;
        std::snprintf(buf,
                      sizeof buf,
                      "[mem-plan]   %s b=%-3d device %8.2f GiB (resident %8.2f, %s) · host %7.2f GiB · %s%s\n",
                      r.fwd ? "fwd" : "bwd",
                      r.b,
                      r.device / gib,
                      r.resident / gib,
                      mem_phase_name(static_cast<MemPhase>(r.phase)),
                      r.host / gib,
                      bond_mode_name(r.mode),
                      r.fits ? "" : " · DOES NOT FIT");
        out += buf;
    }
    std::snprintf(
        buf,
        sizeof buf,
        "[mem-plan] %zu bonds · %d need a mode beyond resident · %d fit in none · largest device peak %.2f GiB\n",
        rows.size(),
        moved,
        misfit,
        peak / gib);
    out += buf;
    return out;
}

int plan_forecast(const SweepForecastIn& in, bool fwd, bool root, bool all) {
    const std::vector<BondFit> rows = forecast_sweep(in, fwd);
    int misfit = 0;
    for (const BondFit& r : rows)
        misfit += r.fits ? 0 : 1;
    if (root)
        std::fprintf(stderr, "%s", forecast_table(rows, in, all).c_str());
    const bool stop = misfit > 0 && in.run->cfg.plan_strict == 1;
    if (stop)
        throw std::runtime_error("compop: " + std::to_string(misfit)
                                 + " bonds of the next sweep fit in no memory mode (see [mem-plan]); the run stops at "
                                   "the sweep boundary — COMPOP_PLAN_STRICT=0 runs on regardless");
    if (misfit > 0 && root)
        std::fprintf(stderr,
                     "[mem-plan] warning: %d bonds fit in no memory mode (COMPOP_PLAN_STRICT=1 stops here)\n",
                     misfit);
    return misfit;
}

} // namespace compop
