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

#include "compop/memory/planner.hpp"

#include <algorithm>
#include <limits>

#include "compop/comm/mpi.hpp"
#include "compop/solver/davidson.hpp"

namespace compop {

namespace {
constexpr long kWindowDefault = 128L << 20;     // doubles
constexpr long kFormingDefault = 256L << 20;    // doubles
constexpr long kGrowResDefault = 256L << 20;    // doubles
constexpr long kUvFloor = 16L << 20;            // doubles per U/V buffer
constexpr long kUvMax = 1L << 30;               // 32-bit executor offsets
constexpr std::size_t kStashDefault = 1u << 30; // doubles
constexpr std::size_t kUvFloorPair = 2u * (16u << 20);

std::size_t minus(std::size_t a, std::size_t b) {
    return a > b ? a - b : 0;
}
} // namespace

PlannerKnobs PlannerKnobs::of(const Config& c) {
    PlannerKnobs k;
    k.form_resident = c.form_resident;
    k.form_chunk_doubles = c.form_chunk_doubles;
    k.gpu_chunk_doubles = c.gpu_chunk_doubles;
    k.gpu_managed = c.gpu_managed;
    k.cd_release = c.cd_release;
    k.cd_stream = c.cd_stream;
    k.ab_release = c.ab_release;
    k.stash_park = c.stash_park;
    k.ab_stash_doubles = c.ab_stash_doubles;
    k.formpq_resident = c.formpq_resident;
    k.wastack_chunk_doubles = c.wastack_chunk_doubles;
    k.comps_slab_doubles = c.comps_slab_doubles;
    k.grow_res_chunk_doubles = c.grow_res_chunk_doubles;
    return k;
}

long plan_window_budget(const PlannerKnobs& k) {
    return k.form_chunk_doubles > 0 ? k.form_chunk_doubles : kWindowDefault;
}

long plan_forming_budget(const PlannerKnobs& k) {
    return k.wastack_chunk_doubles > 0 ? k.wastack_chunk_doubles : kFormingDefault;
}

long plan_pq_slab_budget(const PlannerKnobs& k, std::size_t clean_free) {
    // two slabs in flight within half the baseline
    long b = plan_forming_budget(k);
    if (clean_free)
        b = std::min(b, static_cast<long>(clean_free / sizeof(double) / 4));
    return b;
}

long plan_comps_slab_budget(const PlannerKnobs& k, std::size_t clean_free) {
    long b = k.comps_slab_doubles > 0 ? k.comps_slab_doubles : plan_forming_budget(k);
    if (clean_free)
        b = std::min(b, static_cast<long>(clean_free / sizeof(double) / 4));
    return b;
}

long plan_grow_res_budget(const PlannerKnobs& k) {
    return k.grow_res_chunk_doubles > 0 ? k.grow_res_chunk_doubles : kGrowResDefault;
}

std::size_t plan_adaptive_uv(std::size_t reserve_doubles, std::size_t clean_free) {
    if (clean_free == 0)
        return 0;
    const std::size_t cushion = std::max<std::size_t>(clean_free / 16, std::size_t{2} << 30);
    const std::size_t reserve_b = reserve_doubles * sizeof(double) + cushion;
    if (reserve_b >= clean_free)
        return 0;
    return (clean_free - reserve_b) / 2 / sizeof(double);
}

bool plan_managed_op(std::size_t op_doubles,
                     std::size_t window_doubles,
                     long psi,
                     long sig,
                     std::size_t clean_free,
                     const PlannerKnobs& k) {
    if (k.gpu_managed >= 0)
        return k.gpu_managed != 0;
    const std::size_t fixed =
        (op_doubles + window_doubles + static_cast<std::size_t>(psi) + static_cast<std::size_t>(sig) + kUvFloorPair)
        * sizeof(double);
    const bool plain = clean_free == 0 || fixed + clean_free / 16 <= clean_free;
    return !plain;
}

std::size_t plan_pq_need_bytes(std::size_t total,
                               std::size_t owned,
                               std::size_t max_slab,
                               int ranks,
                               long slab_budget) {
    const std::size_t need =
        (ranks > 1 ? owned + max_slab + static_cast<std::size_t>(std::max(slab_budget, 0L)) : total) * sizeof(double);
    return need + need / 4 + (std::size_t{512} << 20);
}

std::size_t plan_comps_room(std::size_t baseline, std::size_t device_total) {
    return std::min(baseline / 4, device_total / 16);
}

bool plan_pq_resident(std::size_t total,
                      std::size_t owned,
                      std::size_t max_slab,
                      int ranks,
                      std::size_t free_bytes,
                      std::size_t clean_free,
                      const PlannerKnobs& k) {
    if (total == 0)
        return false;
    if (k.formpq_resident >= 0)
        return k.formpq_resident != 0;
    return free_bytes >= plan_pq_need_bytes(total, owned, max_slab, ranks, plan_pq_slab_budget(k, clean_free));
}

std::size_t plan_stash_budget(const BondInputs& in, const PlannerKnobs& k) {
    std::size_t budget = kStashDefault;
    if (in.ab_offload) // the stash gates the spill: only the device bounds it
        budget = static_cast<std::size_t>(-1);
    if (k.ab_stash_doubles >= 0)
        budget = static_cast<std::size_t>(k.ab_stash_doubles);
    if (const std::size_t total_d = in.total / sizeof(double)) // the next matvec's d_op and a U/V floor stay free
        budget = std::min(budget, minus(total_d, in.dop_slot + (std::size_t{128} << 20)));
    return budget;
}

BondBudget plan_bond(const BondInputs& in, const PlannerKnobs& k, PlannerPolicy) {
    BondBudget b;
    std::size_t up = in.up_doubles;
    std::size_t ext = in.external;
    const std::size_t psi_sig = static_cast<std::size_t>(in.psi) + static_cast<std::size_t>(in.sig);
    const std::size_t cf = in.clean_free;
    b.window_budget = plan_window_budget(k);
    // Regions the plan reads nothing from leave the ledger: the A/B region is released, and the grow
    // source parks when its room is needed (keep ≻ park): beside it the formed set would not stay
    // resident, or U/V would get less than the largest chunk, or the solve runs tight. It is kept
    // also when parking is off, read or out of host room.
    b.ab_release = !in.ab_used && k.ab_release != 0 && in.ab_region;
    if (b.ab_release)
        ext = minus(ext, in.ab_region);
    if (k.stash_park != 0 && in.stash > 0 && in.stash <= in.park_room && !in.stash_used) {
        const std::size_t op = up + in.formed_doubles;
        const std::size_t fixed = (op + in.dav_reserve + psi_sig + kUvFloorPair) * sizeof(double) + ext;
        const bool resident = !in.forms || cf == 0 || fixed + cf / 8 <= cf;
        const bool fixed_uv = in.chunk_budget > 0 || k.gpu_chunk_doubles > 0;
        const std::size_t reserve = std::max(op, in.dop_slot) + in.dav_reserve + psi_sig + ext / sizeof(double);
        const bool full_uv = fixed_uv || plan_adaptive_uv(reserve, cf) >= static_cast<std::size_t>(kUvMax);
        if (in.tight || !resident || !full_uv) {
            ext = minus(ext, in.stash);
            b.park_stash = true;
        }
    }
    // The cre/des region: released by the configuration or when it holds an eighth of the device;
    // streamed when forced or when it holds an eighth of the device. Its operands are d_op copies
    // then.
    const std::size_t cd_rb = in.ranks > 1 && k.cd_release != 0 ? in.cd_region : 0;
    b.cd_release = cd_rb != 0 && (k.cd_release == 1 || cd_rb * 8 >= in.total);
    b.cd_stream = k.cd_stream != 0 && in.ranks > 1 && (k.cd_stream == 1 || in.cd_region * 8 >= in.total);
    const bool cd_gone = b.cd_release || in.cd_streamed;
    if (cd_gone)
        up += in.cd_doubles;
    // The formed set: resident ≻ resident with the cre/des region released ≻ rolling, against the
    // baseline with an eighth to spare.
    bool form_res = true;
    if (in.forms) {
        const std::size_t fixed =
            (up + in.formed_doubles + in.dav_reserve + psi_sig + kUvFloorPair) * sizeof(double) + ext;
        const bool resident = cf == 0 || fixed + cf / 8 <= cf;
        const bool armed = cd_rb && !cd_gone && fixed + in.cd_doubles * sizeof(double) + (cf + cd_rb) / 8 <= cf + cd_rb;
        if (resident) {
            b.form = FormMode::Resident;
        }
        else if (armed) {
            b.form = FormMode::ArmCdResident;
            b.arm_cd = true;
            up += in.cd_doubles;
            ext = minus(ext, cd_rb);
        }
        else {
            b.form = FormMode::Rolling;
        }
        form_res = b.form != FormMode::Rolling;
        const bool fitted = form_res;
        if (k.form_resident >= 0)
            form_res = k.form_resident != 0;
        if (in.tight)
            form_res = false;
        b.fit.fixed = fixed;
        b.fit.baseline = cf;
        b.fit.forced = k.form_resident >= 0 && form_res != fitted;
    }
    // U/V: the caller's budget, the configured one, or what the baseline leaves after the reserve.
    long budget = kUvFloor;
    if (in.chunk_budget > 0) {
        budget = in.chunk_budget;
    }
    else if (k.gpu_chunk_doubles > 0) {
        budget = k.gpu_chunk_doubles;
    }
    else {
        const std::size_t op = up + (form_res ? in.formed_doubles : static_cast<std::size_t>(b.window_budget));
        const std::size_t reserve = std::max(op, in.dop_slot) + in.dav_reserve + psi_sig + ext / sizeof(double);
        const std::size_t adaptive = plan_adaptive_uv(reserve, cf);
        if (adaptive > static_cast<std::size_t>(kUvFloor))
            budget = static_cast<long>(adaptive);
    }
    if (in.tight) { // from the memory free now
        const std::size_t op = up + static_cast<std::size_t>(b.window_budget);
        const std::size_t need = (op + in.dav_reserve + psi_sig) * sizeof(double) + (std::size_t{2} << 30);
        const long fit = in.free_now > need ? static_cast<long>((in.free_now - need) / 2 / sizeof(double)) : 0;
        budget = std::max(kUvFloor, std::min(budget, fit));
    }
    b.uv_budget = std::min(budget, kUvMax);
    b.form_resident = form_res;
    b.up_doubles = up;
    b.external = ext;
    // plain ≻ managed d_op
    b.managed_op = plan_managed_op(in.op_doubles, in.window_doubles, in.psi, in.sig, cf, k);
    // device ≻ host A/B window: the window next to the retained d_op and a U/V floor
    b.ab_window_device = in.ab_window_mode && in.ab_window > 0 && cf > 0
                         && (in.ab_window + in.dop_slot + (std::size_t{128} << 20)) * sizeof(double) <= cf;
    // device ≻ host P/Q outputs, P first; the Q fit sees the memory the resident P take
    b.p_resident = plan_pq_resident(in.p_total, in.p_owned, in.p_max_slab, in.ranks, in.free_now, cf, k);
    const std::size_t p_held = b.p_resident ? (in.ranks > 1 ? std::max<std::size_t>(in.p_owned, 1) : in.p_total) : 0;
    b.q_resident = plan_pq_resident(in.q_total,
                                    in.q_owned,
                                    in.q_max_slab,
                                    in.ranks,
                                    minus(in.free_now, p_held * sizeof(double)),
                                    cf,
                                    k);
    b.pq_slab_budget = plan_pq_slab_budget(k, cf);
    b.comps_slab_budget = plan_comps_slab_budget(k, cf);
    b.grow_res_budget = plan_grow_res_budget(k);
    b.stash_budget = plan_stash_budget(in, k);
    b.stash = in.ab_grown <= b.stash_budget;
    return b;
}

BondAgreement::BondAgreement() {
    for (double& x : v)
        x = 0.0;
    v[PLack] = v[QLack] = v[AbLack] = v[CompsLack] = -1e300;
}

BondAgreement agree_bond(const BondAgreement& local) {
    BondAgreement a = local;
    compop_allreduce_max_doubles(a.v, BondAgreement::Count);
    return a;
}

SolveAgreement::SolveAgreement() {
    for (double& x : v)
        x = 0.0;
}

SolveAgreement agree_solve(const SolveAgreement& local, int k) {
    SolveAgreement a = local;
    compop_allreduce_max_doubles(a.v, k > 1 ? SolveAgreement::Count : SolveAgreement::NegColumn);
    return a;
}

SolvePlan plan_solve(const SolveAgreement& a, std::size_t min_subspace_bytes, const PlannerKnobs& k) {
    SolvePlan p;
    const auto bytes = [](double neg) { return neg < 0.0 ? static_cast<std::size_t>(-neg) : std::size_t{0}; };
    const std::size_t free = bytes(a.v[SolveAgreement::NegFree]);
    const std::size_t free_release = bytes(a.v[SolveAgreement::NegFreeRelease]);
    p.cd_whole = a.v[SolveAgreement::Rolling] > 0.0;
    p.rows = static_cast<long>(a.v[SolveAgreement::Rows]);
    p.release_cd = k.cd_release != 0 && free < min_subspace_bytes && free_release > free;
    p.dav_free = p.release_cd ? free_release : free;
    p.rehydrate = a.v[SolveAgreement::CdGone] > 0.0 || p.release_cd;
    return p;
}

SolvePlan plan_solve(const SolveAgreement& a, int k, int np, const PlannerKnobs& kn) {
    SolvePlan p;
    const auto bytes = [](double neg) { return neg < 0.0 ? static_cast<std::size_t>(-neg) : std::size_t{0}; };
    const std::size_t free = bytes(a.v[SolveAgreement::NegFree]);
    const std::size_t free_release = bytes(a.v[SolveAgreement::NegFreeRelease]);
    const std::size_t column = bytes(a.v[SolveAgreement::NegColumn]);
    p.cd_whole = a.v[SolveAgreement::Rolling] > 0.0;
    p.rows = static_cast<long>(a.v[SolveAgreement::Rows]);
    const int rows = static_cast<int>(p.rows);
    const auto fits = [&](std::size_t f, int kc) {
        const std::size_t have = f + static_cast<std::size_t>(k - kc) * column;
        return rows <= 0 || have >= dav_working_bytes(dav_min_subspace(k), rows, np, k, kc);
    };
    p.kcap = 1;
    bool found = false;
    for (int kc = k; kc >= 1 && !found; --kc)
        if (fits(free, kc)) {
            p.kcap = kc;
            found = true;
        }
    if (!found && kn.cd_release != 0 && free_release > free)
        for (int kc = k; kc >= 1 && !found; --kc)
            if (fits(free_release, kc)) {
                p.kcap = kc;
                p.release_cd = true;
                found = true;
            }
    p.dav_free = (p.release_cd ? free_release : free) + static_cast<std::size_t>(k - p.kcap) * column;
    p.rehydrate = a.v[SolveAgreement::CdGone] > 0.0 || p.release_cd;
    return p;
}

int plan_host_kcap(int k, int maxdim, int n, int np, std::size_t column_bytes, std::size_t free_bytes) {
    if (k <= 1 || free_bytes == std::numeric_limits<std::size_t>::max())
        return std::max(k, 1);
    for (int kc = k; kc >= 1; --kc)
        if (dav_peak_bytes(maxdim, n, np, k, kc) + static_cast<std::size_t>(kc) * column_bytes <= free_bytes)
            return kc;
    return 1;
}

BondBudget plan_agreed(const BondAgreement& a, const PlannerKnobs& k, PlannerPolicy) {
    BondBudget b;
    const double base = -a.v[BondAgreement::NegBaseline];
    const std::size_t cf = base > 0 ? static_cast<std::size_t>(base) : 0;
    b.pq_slab_budget = plan_pq_slab_budget(k, cf);
    b.comps_slab_budget = plan_comps_slab_budget(k, cf);
    b.grow_res_budget = plan_grow_res_budget(k);
    const auto fits = [&](double lack, int knob) {
        if (knob >= 0)
            return knob != 0;
        return lack <= 0.0;
    };
    b.p_resident = a.v[BondAgreement::PLack] > -1e299 && fits(a.v[BondAgreement::PLack], k.formpq_resident);
    b.q_resident = a.v[BondAgreement::QLack] > -1e299 && fits(a.v[BondAgreement::QLack], k.formpq_resident);
    b.ab_window_device = a.v[BondAgreement::AbLack] > -1e299 && a.v[BondAgreement::AbLack] <= 0.0;
    b.comps_resident = a.v[BondAgreement::CompsLack] > -1e299 && a.v[BondAgreement::CompsLack] <= 0.0;
    return b;
}

} // namespace compop
