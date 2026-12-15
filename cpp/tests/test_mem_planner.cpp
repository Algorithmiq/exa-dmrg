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

// The memory planner's policy V0 against the engine's decisions, row by row: the matvec budget against
// the engine's own plan_budget for the same inputs (form mode, cre/des arming, park, A/B release,
// U/V and window budgets, the ledger left), the other decisions against the values the engine's rules
// give (managed d_op, A/B window, P/Q residency, stash, cre/des release and streaming, slab and
// grow budgets); and the live-set table.
//
// Usage: test_mem_planner   (no args)

#include <algorithm>
#include <array>
#include <cstdio>
#include <functional>
#include <limits>

#include "compop/matvec/budget.hpp"
#include "compop/memory/phase_table.hpp"
#include "compop/memory/planner.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/sweep/bond_panels.hpp"
#include "compop/util/config.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {

constexpr std::size_t GiB = std::size_t{1} << 30;

struct Expect {
    FormMode form;
    bool managed, ab_device, p_res, q_res, stash, cd_release, cd_stream;
    long pq_slab;
};

struct Row {
    const char* name;
    std::function<void(BondInputs&, Config&)> set; // the row's inputs over the base bond
    Expect want;
};

// A mid-chain bond on a 94 GiB card: 90 GiB baseline, 60 GiB free at the forming, 2 GiB ledger.
BondInputs base_bond() {
    BondInputs in;
    in.up_doubles = 100'000'000;
    in.formed_doubles = 1'000'000'000;
    in.ref_doubles = 50'000'000;
    in.forms = true;
    in.psi = in.sig = 20'000'000;
    in.op_doubles = 1'000'000'000;
    in.window_doubles = 0;
    in.clean_free = 90 * GiB;
    in.free_now = 60 * GiB;
    in.total = 94 * GiB;
    in.external = 2 * GiB;
    in.dop_slot = 1'000'000'000;
    in.p_total = in.q_total = 100'000'000;
    in.ab_grown = 500'000'000;
    return in;
}

// What plan_budget reserves for the device Davidson (the caller's input to the planner).
std::size_t dav_reserve(const Config& c, int maxdim, long psi, int ranks) {
    const int dim = c.dav_reserve_dim > 0   ? std::min(maxdim, c.dav_reserve_dim)
                    : c.dav_reserve_dim < 0 ? std::min(maxdim, kDavMinSubspace)
                                            : maxdim;
    return dav_working_bytes(dim, static_cast<int>(psi), ranks) / sizeof(double);
}

void check_row(const Row& r) {
    BondInputs in = base_bond();
    Config c; // the defaults, not the environment
    r.set(in, c);
    compop_cfg_set(c);
    const int maxdim = 40;
    in.dav_reserve = dav_reserve(c, maxdim, in.psi, in.ranks);
    const PlannerKnobs k = PlannerKnobs::of(c);
    const BondBudget b = plan_bond(in, k);

    // the engine's matvec budget on the same inputs
    OperandCensus cs;
    cs.up_doubles = in.up_doubles;
    cs.formed_doubles = in.formed_doubles;
    cs.ref_doubles = in.ref_doubles;
    cs.cd_doubles = in.cd_doubles;
    cs.forms = in.forms;
    cs.ab_used = in.ab_used;
    cs.stash_used = in.stash_used;
    MatvecMemory m;
    m.clean_free = in.clean_free;
    m.free_now = in.tight ? in.free_now : 0;
    m.external = in.external;
    m.ab_region = in.ab_region;
    m.stash = c.stash_park != 0 && in.stash <= in.park_room ? in.stash : 0; // matvec_memory's park filter
    m.cd.bytes = in.ranks > 1 && c.cd_release != 0 ? in.cd_region : 0;      // cd_region_fate
    m.cd.forced = c.cd_release == 1;
    m.cd.by_size = m.cd.bytes * 8 >= in.total;
    m.cd_streamed = in.cd_streamed;
    m.dop_slot = in.dop_slot;
    PlanRequest req;
    req.tight = in.tight;
    req.device_davidson = true;
    req.dav_maxdim = maxdim;
    req.chunk_budget = in.chunk_budget;
    req.ranks = in.ranks;
    const PlanBudget p = plan_budget(cs, m, in.psi, in.sig, req);

    int bad = 0;
    auto eq = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("  %s: %s differs\n", r.name, what);
            ++bad;
        }
        CHECK(ok);
    };
    eq(b.form_resident == p.form_resident, "form_resident (plan_budget)");
    eq(b.arm_cd == p.arm_cd, "arm_cd (plan_budget)");
    eq(b.park_stash == p.park_stash, "park_stash (plan_budget)");
    eq(b.uv_budget == p.uv_budget, "uv_budget (plan_budget)");
    eq(b.window_budget == p.window_budget, "window_budget (plan_budget)");
    eq(b.up_doubles == p.up_doubles, "up_doubles (plan_budget)");
    eq(in.dav_reserve == p.dav_reserve, "dav_reserve (plan_budget)");
    eq(b.external == p.external, "external (plan_budget)");
    eq(b.cd_release == m.cd.by_policy(), "cd_release (cd_region_fate)");
    eq(b.form == r.want.form, "form mode");
    eq(b.managed_op == r.want.managed, "managed_op");
    eq(b.ab_window_device == r.want.ab_device, "ab_window_device");
    eq(b.p_resident == r.want.p_res, "p_resident");
    eq(b.q_resident == r.want.q_res, "q_resident");
    eq(b.stash == r.want.stash, "stash");
    eq(b.cd_release == r.want.cd_release, "cd_release");
    eq(b.cd_stream == r.want.cd_stream, "cd_stream");
    eq(b.pq_slab_budget == r.want.pq_slab, "pq_slab_budget");
    std::printf("%-22s form %d res %d arm %d park %d · U/V %ld · ext %.2f GiB · fixed %.2f GiB%s\n",
                r.name,
                static_cast<int>(b.form),
                b.form_resident ? 1 : 0,
                b.arm_cd ? 1 : 0,
                b.park_stash ? 1 : 0,
                b.uv_budget,
                b.external / static_cast<double>(GiB),
                b.fit.fixed / static_cast<double>(GiB),
                bad ? "  MISMATCH" : "");
}

constexpr long kSlab = 256L << 20;
constexpr FormMode R = FormMode::Resident, A = FormMode::ArmCdResident, L = FormMode::Rolling;

const Row kRows[] = {
    {"resident", [](BondInputs&, Config&) {}, {R, false, false, true, true, true, false, false, kSlab}},
    {"rolling",
     [](BondInputs& in, Config&) {
         in.formed_doubles = 11'000'000'000; // 88 GB
         in.op_doubles = 12'000'000'000;     // d_op does not fit plain
         in.p_total = 7'000'000'000;         // P does not fit the free memory, Q does
         in.ab_grown = 2'000'000'000;        // over the stash default
         in.ab_window_mode = true;
         in.ab_window = 11'000'000'000;
     },
     {L, true, false, false, true, false, false, false, kSlab}},
    {"armed cre/des",
     [](BondInputs& in, Config&) {
         in.ranks = 2;
         in.formed_doubles = 10'045'000'000; // 83 GiB fixed: over the margin, within it once the region goes
         in.cd_region = 10 * GiB;            // under an eighth of the card
         in.cd_doubles = 50'000'000;
         in.p_total = in.q_total = 4'000'000'000;
         in.p_owned = in.q_owned = 2'000'000'000;
         in.p_max_slab = in.q_max_slab = 100'000'000;
     },
     {A, false, false, true, true, true, false, false, kSlab}},
    {"forced rolling",
     [](BondInputs&, Config& c) { c.form_resident = 0; },
     {R, false, false, true, true, true, false, false, kSlab}},
    {"forced resident",
     [](BondInputs& in, Config& c) {
         in.formed_doubles = 11'000'000'000;
         c.form_resident = 1;
     },
     {L, false, false, true, true, true, false, false, kSlab}},
    {"tight",
     [](BondInputs& in, Config&) {
         in.tight = true;
         in.free_now = 12 * GiB; // U/V from what is free now
     },
     {R, false, false, true, true, true, false, false, kSlab}},
    {"small card",
     [](BondInputs& in, Config&) {
         in.total = 24 * GiB; // the adaptive U/V stays under the offset clamp
         in.clean_free = 22 * GiB;
         in.free_now = 20 * GiB;
     },
     {R, false, false, true, true, true, false, false, kSlab}},
    {"chunk knob",
     [](BondInputs&, Config& c) { c.gpu_chunk_doubles = 20000; },
     {R, false, false, true, true, true, false, false, kSlab}},
    {"caller chunk",
     [](BondInputs& in, Config&) { in.chunk_budget = 70000; },
     {R, false, false, true, true, true, false, false, kSlab}},
    {"offset clamp",
     [](BondInputs& in, Config& c) {
         in.clean_free = in.total = 4096 * GiB;
         c.wastack_chunk_doubles = 1000;
     },
     {R, false, false, true, true, true, false, false, 1000}},
    {"park and A/B release",
     [](BondInputs& in, Config&) {
         in.stash = 4 * GiB;
         in.park_room = 100 * GiB;
         in.ab_region = 3 * GiB;
         in.external = 9 * GiB;
         in.ab_window_mode = true;
         in.ab_window = 200'000'000;
         in.ab_offload = true;
         in.ab_grown = 2'000'000'000; // over the default, within the offload's device cap
     },
     {R, false, true, true, true, true, false, false, kSlab}},
    {"park off",
     [](BondInputs& in, Config& c) {
         in.stash = 4 * GiB;
         in.park_room = 100 * GiB;
         in.ab_region = 3 * GiB;
         in.external = 9 * GiB;
         c.stash_park = 0;
         c.formpq_resident = 0;
     },
     {R, false, false, false, false, true, false, false, kSlab}},
    {"stash read, no room",
     [](BondInputs& in, Config&) {
         in.stash = 4 * GiB;
         in.park_room = 1 * GiB;
         in.ab_region = 3 * GiB;
         in.ab_used = true;
         in.external = 9 * GiB;
     },
     {R, false, false, true, true, true, false, false, kSlab}},
    {"no device",
     [](BondInputs& in, Config&) { in.clean_free = in.total = in.free_now = 0; },
     {R, false, false, false, false, true, false, false, kSlab}},
    {"cre/des by size",
     [](BondInputs& in, Config&) {
         in.ranks = 2;
         in.cd_region = 20 * GiB;
         in.cd_doubles = 50'000'000;
         in.p_owned = in.q_owned = 50'000'000;
     },
     {R, false, false, true, true, true, true, true, kSlab}},
    {"cre/des forced",
     [](BondInputs& in, Config& c) {
         in.ranks = 2;
         in.cd_region = GiB;
         in.cd_doubles = 50'000'000;
         c.cd_release = 1;
         c.cd_stream = 0;
     },
     {R, false, false, true, true, true, true, false, kSlab}},
    {"cre/des streamed",
     [](BondInputs& in, Config& c) {
         in.ranks = 2;
         in.cd_region = GiB;
         in.cd_doubles = 50'000'000;
         in.cd_streamed = true;
         c.cd_stream = 1;
     },
     {R, false, false, true, true, true, false, true, kSlab}},
    {"rolling window knob",
     [](BondInputs& in, Config& c) {
         in.formed_doubles = 11'000'000'000;
         c.form_chunk_doubles = 50000;
         c.ab_stash_doubles = 0;
     },
     {L, false, false, true, true, false, false, false, kSlab}},
};

void live_sets() {
    int n_davidson = 0;
    for (const LiveSet& s : kBondLiveSets)
        if (live_in(s, MemPhase::Davidson))
            ++n_davidson;
    CHECK(n_davidson > 5);
    for (const LiveSet& s : kBondLiveSets) {
        CHECK(s.phases != 0);
        CHECK(!live_in(s, MemPhase::Warmup)); // the warm-up is not a bond phase
    }
    CHECK(phase_span(MemPhase::Hydrate, MemPhase::Predict) == (1u << static_cast<int>(MemPhase::Warmup)) - 1);
}

void single_rules() {
    PlannerKnobs k;
    CHECK(plan_window_budget(k) == (128L << 20));
    CHECK(plan_grow_res_budget(k) == (256L << 20));
    CHECK(plan_comps_slab_budget(k, 8 * GiB) == static_cast<long>(8 * GiB / 8 / 4));
    k.comps_slab_doubles = 7;
    CHECK(plan_comps_slab_budget(k, 8 * GiB) == 7);
    CHECK(plan_adaptive_uv(0, 0) == 0);
    CHECK(plan_adaptive_uv(0, 32 * GiB) == (32 * GiB - 2 * GiB) / 2 / 8); // the 2 GiB cushion floor
    CHECK(adaptive_uv_budget_doubles(12345, 50 * GiB) == plan_adaptive_uv(12345, 50 * GiB));
    k.gpu_managed = 1;
    CHECK(plan_managed_op(0, 0, 0, 0, 0, k));
}

// The plan from a bond's agreed figures: the slab budgets from the smallest baseline, the P/Q and
// A/B fits from the largest lack, the knobs winning.
void agreed_plans() {
    PlannerKnobs k;
    BondAgreement a; // one rank: the agreement is its own figures
    CHECK(agree_bond(a).v[BondAgreement::PLack] == a.v[BondAgreement::PLack]);
    a.v[BondAgreement::NegBaseline] = -static_cast<double>(4 * GiB);
    BondBudget b = plan_agreed(a, k);
    CHECK(b.pq_slab_budget == static_cast<long>(4 * GiB / 8 / 4)); // the small card caps the slab
    CHECK(b.comps_slab_budget == static_cast<long>(4 * GiB / 8 / 4));
    CHECK(!b.p_resident && !b.q_resident && !b.ab_window_device); // nothing to decide
    a.v[BondAgreement::PLack] = -1.0;
    a.v[BondAgreement::QLack] = 1.0;
    a.v[BondAgreement::AbLack] = 0.0;
    b = plan_agreed(a, k);
    CHECK(b.p_resident && !b.q_resident && b.ab_window_device);
    k.formpq_resident = 1;
    CHECK(plan_agreed(a, k).q_resident);
    k.formpq_resident = 0;
    CHECK(!plan_agreed(a, k).p_resident);
    // the need of the resident outputs: one rank holds every output, more the owned share with a
    // slab and the slab budget; a quarter and 512 MiB to spare
    CHECK(plan_pq_need_bytes(1000, 10, 20, 1, 30) == 8000 + 2000 + (std::size_t{512} << 20));
    CHECK(plan_pq_need_bytes(1000, 10, 20, 4, 30) == 480 + 120 + (std::size_t{512} << 20));
}

// The row box of a bond: the first candidate whose agreed peak fits the baseline with a quarter and 512 MiB
// to spare, the last when none does; and the candidates of a row: (4, 4), (2, 2), (1, 1) where they tile it,
// with the adjoints on a half of their own (mv_box_adj) only where there is more than one panel J and the
// slots split evenly, else in the transposed box beside their terms; and the columns of a box with halves.
void box_plans() {
    const double spare = static_cast<double>(std::size_t{512} << 20);
    const std::size_t free = 10 * GiB;
    const double fits = (static_cast<double>(free) - spare) / 1.25; // exactly the largest peak that fits
    CHECK(plan_box({fits, 1.0, 1.0}, free) == 0);
    CHECK(plan_box({fits * 1.01, fits, 1.0}, free) == 1);
    CHECK(plan_box({fits * 2, fits * 1.5, fits * 1.01}, free) == 2); // none fits: the last
    CHECK(plan_box({fits * 2, fits * 1.5, 1.0}, free) == 2);
    CHECK(plan_box({1.0}, 0) == 0);
    CHECK(plan_box({}, free) == 0);
    const auto shapes = [](int cols) {
        std::vector<std::array<int, 3>> v;
        for (const BoxShape& b : box_candidates(cols))
            v.push_back({b.k, b.j, b.p});
        return v;
    };
    CHECK(shapes(1) == (std::vector<std::array<int, 3>>{{1, 1, 1}}));
    CHECK(shapes(2) == (std::vector<std::array<int, 3>>{{1, 1, 2}}));
    CHECK(shapes(4) == (std::vector<std::array<int, 3>>{{2, 2, 1}, {1, 1, 4}}));
    CHECK(shapes(8) == (std::vector<std::array<int, 3>>{{2, 2, 2}, {1, 1, 8}}));
    CHECK(shapes(48) == (std::vector<std::array<int, 3>>{{4, 4, 3}, {2, 2, 12}, {1, 1, 48}}));
    CHECK(shapes(96) == (std::vector<std::array<int, 3>>{{4, 4, 6}, {2, 2, 24}, {1, 1, 96}}));
    const auto halves = [](int cols) {
        std::vector<std::array<int, 4>> v;
        for (const BoxShape& b : box_candidates(cols, true))
            v.push_back({b.k, b.j, b.p, b.h});
        return v;
    };
    // P_c = 4: (2, 2) leaves one slot, which does not split: the transposed box; (1, 1) has one panel J
    CHECK(halves(4) == (std::vector<std::array<int, 4>>{{2, 2, 1, 1}, {1, 1, 4, 1}}));
    CHECK(halves(8) == (std::vector<std::array<int, 4>>{{2, 2, 1, 2}, {1, 1, 8, 1}}));
    CHECK(halves(16) == (std::vector<std::array<int, 4>>{{4, 4, 1, 1}, {2, 2, 2, 2}, {1, 1, 16, 1}}));
    CHECK(halves(48) == (std::vector<std::array<int, 4>>{{4, 4, 3, 1}, {2, 2, 6, 2}, {1, 1, 48, 1}}));
    CHECK(halves(96) == (std::vector<std::array<int, 4>>{{4, 4, 3, 2}, {2, 2, 12, 2}, {1, 1, 96, 1}}));
    // every column of a box with halves once, the halves the same panels and slot
    for (const BoxShape& b : {make_box(2, 2, 8, true), make_box(4, 4, 96, true), make_box(1, 2, 4, true)}) {
        CHECK(b.h == 2);
        const int cols = b.k * b.j * b.p * b.h;
        std::vector<int> seen(static_cast<std::size_t>(cols), 0);
        for (int c = 0; c < cols; ++c) {
            const int at = ((b.h_of(c) * b.j + b.j_of(c)) * b.k + b.k_of(c)) * b.p + b.slot_of(c);
            CHECK(at == c);
            ++seen[static_cast<std::size_t>(at)];
            const int o = b.col_in_half(c, 1 - b.h_of(c));
            CHECK(b.h_of(o) == 1 - b.h_of(c) && b.k_of(o) == b.k_of(c) && b.j_of(o) == b.j_of(c)
                  && b.slot_of(o) == b.slot_of(c));
        }
        CHECK(std::all_of(seen.begin(), seen.end(), [](int x) { return x == 1; }));
    }
    // a bond short of keys keeps the halves where its smaller box splits, and drops them where it cannot
    CHECK(bond_box(make_box(2, 2, 8, true), 8, {{0, 1, 2}}, true).h == 2);
    const BoxShape short1 = bond_box(make_box(1, 2, 8, true), 8, {{0}}, true);
    CHECK(short1.p == 1 && short1.k * short1.j * short1.p * short1.h == 8);
}

// The Davidson of several roots: one root keeps the old figures, and the second agreement takes the
// most columns per apply with which the minimum subspace of k roots fits, then the cre/des region,
// then one column.
void root_plans() {
    const int n = 1000003, np = 4;
    const std::size_t nl = dav_slice_len(n, np), full = 2 * nl * np;
    CHECK(dav_working_bytes(8, n, np) == ((2 * 8 + 6) * nl + full) * 8 + kDavVramMarginBytes);
    CHECK(dav_device_bytes(40, n, np) == ((2 * 40 + 4) * nl + 40 + 40 * 40 + full) * 8);
    CHECK(dav_working_bytes(30, n, np, 10, 10) == ((60 + 33) * nl + 10 * full) * 8 + kDavVramMarginBytes);
    CHECK(dav_device_bytes(40, n, np, 10, 3) == ((80 + 31) * nl + 400 + 1600 + 3 * full) * 8);
    CHECK(dav_peak_bytes(40, n, np) >= dav_device_bytes(40, n, np));
    CHECK(dav_peak_bytes(40, n, np, 10, 10) >= dav_device_bytes(40, n, np, 10, 10));
    CHECK(dav_min_subspace(1) == kDavMinSubspace && dav_min_subspace(2) == 8 && dav_min_subspace(10) == 30);
    CHECK(dav_fit_dim(dav_working_bytes(30, n, np, 10, 4), n, np, 10, 4) == 30);
    const int k = 10;
    const auto agreement = [&](std::size_t free, std::size_t release, std::size_t column) {
        SolveAgreement a;
        a.v[SolveAgreement::Rows] = n;
        a.v[SolveAgreement::NegFree] = -static_cast<double>(free);
        a.v[SolveAgreement::NegFreeRelease] = -static_cast<double>(release);
        a.v[SolveAgreement::NegColumn] = -static_cast<double>(column);
        return a;
    };
    const PlannerKnobs kn;
    const std::size_t col = std::size_t{64} << 20, small = std::size_t{1} << 20;
    const std::size_t need10 = dav_working_bytes(30, n, np, k, 10), need4 = dav_working_bytes(30, n, np, k, 4);
    SolvePlan p = plan_solve(agreement(need10, need10, col), k, np, kn); // k columns fit
    CHECK(p.kcap == 10 && !p.release_cd && p.dav_free == need10);
    const std::size_t f4 = need4 - 6 * col; // four columns fit once six free their bytes
    p = plan_solve(agreement(f4, f4, col), k, np, kn);
    CHECK(p.kcap == 4 && !p.release_cd && p.dav_free == need4);
    p = plan_solve(agreement(0, need10, small), k, np, kn); // no column count fits; the region does
    CHECK(p.kcap == 10 && p.release_cd && p.rehydrate);
    p = plan_solve(agreement(0, 0, small), k, np, kn); // nothing fits: one column, the host Davidson
    CHECK(p.kcap == 1 && !p.release_cd);
    // the host executor's columns: the same ladder against the host room
    const std::size_t host10 = dav_peak_bytes(40, n, np, k, 10) + 10 * col;
    CHECK(plan_host_kcap(k, 40, n, np, col, host10) == 10);
    CHECK(plan_host_kcap(k, 40, n, np, col, dav_peak_bytes(40, n, np, k, 4) + 4 * col) == 4);
    CHECK(plan_host_kcap(k, 40, n, np, col, 0) == 1);
    CHECK(plan_host_kcap(k, 40, n, np, col, std::numeric_limits<std::size_t>::max()) == 10);
    CHECK(plan_host_kcap(1, 40, n, np, col, 0) == 1);
}

} // namespace

int main() {
    for (const Row& r : kRows)
        check_row(r);
    live_sets();
    single_rules();
    agreed_plans();
    box_plans();
    root_plans();
    compop_cfg_set(Config{});
    return dmrg_test::summary();
}
