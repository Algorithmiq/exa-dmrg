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

// The scaling-law report: the reduction of named per-rank values over the ranks against hand sums
// (names every rank has, names some ranks lack, a name passed twice, no names at all), the wire
// model of the collective ledger, the law counters, the memory ledger's interval peaks, and the
// report of a sweep with law_report on, whose reduced figures must equal the sums, minima and
// maxima of the ranks' own figures and cover the sweep alone on every rank. And the device all-to-all through the
// host, whose pinned staging is bounded: parts of uneven lengths through a staging of a few doubles per round
// (many rounds) and of the default bound, on the default stream and on the collective lane, arrive exactly, and the
// staging grows by at most one round's parts per side.
//
// Usage: test_compop_law <fcidump>   (any number of ranks)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/memory.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/commledger.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/comm/rank_stats.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/law_report.hpp"
#include "compop/util/config.hpp"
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

bool near(double a, double b) {
    return std::fabs(a - b) <= 1e-12 * std::max(1.0, std::fabs(b));
}

const RankStat* find(const std::vector<RankStat>& s, const std::string& name) {
    for (const RankStat& x : s)
        if (x.name == name)
            return &x;
    return nullptr;
}

void expect_stat(const std::vector<RankStat>& s,
                 const std::string& name,
                 double mn,
                 double mean,
                 double mx,
                 int at,
                 const char* what) {
    const RankStat* x = find(s, name);
    check(x != nullptr, std::string(what) + ": no " + name);
    if (!x)
        return;
    check(near(x->min, mn), std::string(what) + ": " + name + " min " + std::to_string(x->min));
    check(near(x->mean, mean), std::string(what) + ": " + name + " mean " + std::to_string(x->mean));
    check(near(x->max, mx), std::string(what) + ": " + name + " max " + std::to_string(x->max));
    check(x->max_rank == at, std::string(what) + ": " + name + " at r" + std::to_string(x->max_rank));
}

void reduction() {
    const int np = compop_mpi().size, r = compop_mpi().rank;
    // the same names on every rank (the agreeing path)
    {
        const std::vector<RankStat> s = rank_stats({{"x", static_cast<double>(r + 1)}, {"y", 7.0}});
        check(s.size() == 2, "agree: two names");
        expect_stat(s, "x", 1.0, (np + 1) / 2.0, np, np - 1, "agree");
        expect_stat(s, "y", 7.0, 7.0, 7.0, 0, "agree");
    }
    // names only some ranks have, a name passed twice, unsorted input
    {
        std::vector<RankValue> mine = {{"d", 1.0}, {"a", static_cast<double>(r + 1)}, {"d", 2.0}};
        if (r == 0)
            mine.push_back({"b", 10.0});
        mine.push_back({"c_r" + std::to_string(r), 2.0 * r});
        const std::vector<RankStat> s = rank_stats(mine);
        check(static_cast<int>(s.size()) == 3 + np, "union: " + std::to_string(s.size()) + " names");
        check(std::is_sorted(s.begin(), s.end(), [](const RankStat& p, const RankStat& q) { return p.name < q.name; }),
              "union: sorted");
        expect_stat(s, "a", 1.0, (np + 1) / 2.0, np, np - 1, "union");
        expect_stat(s, "b", np > 1 ? 0.0 : 10.0, 10.0 / np, 10.0, 0, "union");
        expect_stat(s, "d", 3.0, 3.0, 3.0, 0, "union");
        for (int k = 0; k < np; ++k)
            expect_stat(s, "c_r" + std::to_string(k), 0.0, 2.0 * k / np, 2.0 * k, k, "union");
    }
    // a rank with no names at all, then no names anywhere
    {
        std::vector<RankValue> mine;
        if (r != 1)
            mine.push_back({"e", 5.0});
        const std::vector<RankStat> s = rank_stats(mine);
        check(s.size() == 1, "one rank empty: one name");
        expect_stat(s, "e", np > 1 ? 0.0 : 5.0, np > 1 ? 5.0 * (np - 1) / np : 5.0, 5.0, 0, "one rank empty");
        check(rank_stats({}).empty(), "no names: empty");
    }
}

void wire_model() {
    check(comm_wire_bytes("compop_allreduce_sum", 800.0, 1) == 0.0, "wire: one rank moves nothing");
    check(near(comm_wire_bytes("compop_allreduce_sum", 800.0, 4), 1200.0), "wire: all-reduce 2(p-1)/p");
    check(near(comm_wire_bytes("gpu_reduce_scatter_region", 100.0, 4), 300.0), "wire: reduce-scatter (p-1) parts");
    check(near(comm_wire_bytes("compop_allgather_doubles", 100.0, 4), 300.0), "wire: all-gather (p-1) parts");
    check(near(comm_wire_bytes("compop_reduce_doubles", 800.0, 4), 600.0), "wire: reduce (p-1)/p");
    check(near(comm_wire_bytes("gpu_bcast_region", 800.0, 4), 800.0), "wire: broadcast the payload");
    check(near(comm_wire_bytes("gpu_alltoallv_region", 800.0, 4), 800.0), "wire: all-to-all the payload");
    // a booked call keeps both figures
    const int n0 = comm_ledger_size();
    comm_record_at("law/test", 100, 0.0, 0.0, 0.0, 300.0);
    comm_record_at("law/test", 50, 0.0, 0.0, 0.0);
    check(comm_ledger_size() == n0 + 1, "ledger: one line");
    const char* name = nullptr;
    double bytes = 0.0;
    comm_ledger_row(n0, &name, nullptr, &bytes, nullptr, nullptr, nullptr);
    check(bytes == 150.0 && comm_ledger_wire(n0) == 350.0, "ledger: payload 150, wire 300 + 50");
}

void counters_and_peaks() {
    Config c = compop_cfg();
    c.law_report = 0;
    compop_cfg_set(c);
    law_counts_clear();
    law_add("t/sum", "n", 1.0);
    check(law_counts().empty(), "counters: nothing counted while off");
    c.law_report = 1;
    compop_cfg_set(c);
    law_add("t/sum", "n", 1.0);
    law_add("t/sum", "n", 2.5);
    law_max("t/max", "B", 4.0);
    law_max("t/max", "B", 3.0);
    law_max("t/max", "dim", 1.0);
    const std::vector<LawCount> v = law_counts();
    check(v.size() == 3, "counters: three items");
    if (v.size() == 3) {
        check(v[0].item == "t/sum" && v[0].v == 3.5, "counters: sum");
        check(v[1].item == "t/max" && v[1].unit == "B" && v[1].v == 4.0, "counters: max");
        check(v[2].unit == "dim" && v[2].v == 1.0, "counters: units apart");
    }
    law_counts_clear();
    check(law_counts().empty(), "counters: cleared");
    c.law_report = 0;
    compop_cfg_set(c);

    mem_ledger_reset_interval_peaks();
    const std::size_t base = mem_ledger_interval_peak(MemTag::Probe, MemKind::Pinned);
    mem_ledger_add(MemTag::Probe, MemKind::Pinned, 1000);
    mem_ledger_sub(MemTag::Probe, MemKind::Pinned, 1000);
    mem_ledger_add(MemTag::Probe, MemKind::Pinned, 300);
    check(mem_ledger_interval_peak(MemTag::Probe, MemKind::Pinned) == base + 1000, "interval peak");
    mem_ledger_reset_peaks(); // the other peaks' reset leaves the interval peak
    check(mem_ledger_interval_peak(MemTag::Probe, MemKind::Pinned) == base + 1000, "interval peak survives");
    mem_ledger_reset_interval_peaks();
    check(mem_ledger_interval_peak(MemTag::Probe, MemKind::Pinned) == base + 300, "interval peak reset to held");
    mem_ledger_sub(MemTag::Probe, MemKind::Pinned, 300);
}

// A sweep with the report on: every reduced figure against the ranks' own.
void sweep_report(const FCIDUMP& fd, int dist2d, int cols, const char* what) {
    const int np = compop_mpi().size;
    RunOptions o = RunOptions::from_env();
    o.gpu = true;
    o.profiling = 1;
    o.cfg.law_report = 1;
    o.cfg.dist2d = dist2d;
    o.cfg.dist2d_cols = cols;
    run_dmrg(fd, fd.nelec, fd.ms2, 24, 2, o);
    const std::vector<RankValue>& mine = law_last_mine();
    const std::vector<RankStat>& stats = law_last_stats();
    // this rank's figure under every reduced name (0 where it has none), summed as the report does
    std::map<std::string, double> own;
    for (const RankValue& x : mine)
        own[x.name] += x.v;
    std::vector<double> v(stats.size()), mn, mx, sm;
    for (std::size_t i = 0; i < stats.size(); ++i)
        v[i] = own.count(stats[i].name) ? own[stats[i].name] : 0.0;
    mn = mx = sm = v;
    compop_allreduce_min_doubles(mn.data(), mn.size());
    compop_allreduce_max_doubles(mx.data(), mx.size());
    compop_allreduce_sum(sm.data(), sm.size());
    int bad = 0;
    for (std::size_t i = 0; i < stats.size(); ++i)
        if (!near(stats[i].min, mn[i]) || !near(stats[i].max, mx[i]) || !near(stats[i].mean, sm[i] / np)) {
            if (bad++ < 5)
                check(false, std::string(what) + ": " + stats[i].name + " differs from the ranks' own figures");
        }
    check(bad == 0, std::string(what) + ": " + std::to_string(bad) + " figures differ");
    for (const RankValue& x : mine)
        check(find(stats, x.name) != nullptr, std::string(what) + ": " + x.name + " missing in the report");
    // every summary clears the collective ledger on every rank: no report sees the collectives of the
    // report before it
    check(find(stats, "comm/law/report calls") == nullptr, std::string(what) + ": a ledger kept an earlier interval");
    const RankStat* bonds = find(stats, "count/bonds n");
    check(bonds && bonds->min > 0.0 && bonds->min == bonds->max, std::string(what) + ": bond visits on every rank");
    check(find(stats, "shape/D dim") && find(stats, "iso/host B"), std::string(what) + ": bond counters");
    check(find(stats, "flop/matvec flop") != nullptr, std::string(what) + ": matvec work");
    // the stores by family, the owned sizes of the two-index families and the isometry chain
    const RankStat* h = find(stats, "store/H B");
    check(h && h->min > 0.0, std::string(what) + ": every rank holds block Hamiltonians");
    const RankStat* ab = find(stats, "ops/normal-owned B");
    check(ab && ab->max > 0.0, std::string(what) + ": the normal A/B have owners");
    check(find(stats, "iso/chain B") != nullptr, std::string(what) + ": isometry chain");
    if (np > 1) {
        bool wire = false;
        for (const RankStat& s : stats)
            wire = wire
                   || (s.name.rfind("comm/", 0) == 0 && s.name.size() > 5 && s.name.substr(s.name.size() - 5) == " wire"
                       && s.max > 0.0);
        check(wire, std::string(what) + ": collectives on the wire");
    }
    if (compop_mpi().root())
        std::printf("  %s: %zu figures reduced, %.0f bond visits\n", what, stats.size(), bonds ? bonds->max : 0.0);
    std::fflush(stdout);
}

} // namespace

void staged_rounds() {
    const Comm& c = compop_mpi();
    const int np = c.size, me = c.rank;
    if (np < 2 || !gpu_available())
        return;
    // rank p sends rank q (q + 1)·(p + 2) + 3p doubles, its i-th 1000p + q + i·1e-6
    const auto n_of = [](int p, int q) { return static_cast<std::size_t>((q + 1) * (p + 2) + 3 * p); };
    const std::size_t up = static_cast<std::size_t>(np);
    std::vector<std::size_t> so(up), sn(up), ro(up), rn(up);
    std::size_t sa = 0, ra = 0;
    for (int q = 0; q < np; ++q) {
        const std::size_t i = static_cast<std::size_t>(q);
        so[i] = sa;
        sn[i] = n_of(me, q);
        sa += sn[i];
        ro[i] = ra;
        rn[i] = n_of(q, me);
        ra += rn[i];
    }
    std::vector<double> send(sa), want(ra), got(ra);
    for (int q = 0; q < np; ++q) {
        const std::size_t i = static_cast<std::size_t>(q);
        for (std::size_t k = 0; k < sn[i]; ++k)
            send[so[i] + k] = 1000.0 * me + q + static_cast<double>(k) * 1e-6;
        for (std::size_t k = 0; k < rn[i]; ++k)
            want[ro[i] + k] = 1000.0 * q + me + static_cast<double>(k) * 1e-6;
    }
    double* d_send = gpu_region_scratch_slot(sa, 0);
    double* d_recv = gpu_region_scratch_slot(ra, 1);
    const std::size_t round = 5;
    for (const std::size_t cap : {round, std::size_t{0}})
        for (const bool lane : {false, true}) {
            gpu_set_a2a_stage_doubles(cap);
            gpu_region_upload(d_send, send.data(), sa);
            std::vector<double> zero(ra, 0.0);
            gpu_region_upload(d_recv, zero.data(), ra);
            const std::size_t pinned0 = mem_ledger_get(MemTag::Staging, MemKind::Pinned).now;
            gpu_alltoallv_region_mpi(d_send, so, sn, d_recv, ro, rn, c, lane);
            gpu_region_download(got.data(), d_recv, ra);
            check(got == want,
                  std::string("staged all-to-all: the parts differ (") + (cap ? "rounds of 5" : "one round")
                      + (lane ? ", on the lane)" : ")"));
            if (cap) // the staging holds at most one round's parts per side
                check(
                    mem_ledger_get(MemTag::Staging, MemKind::Pinned).now <= pinned0 + 2 * (round + up) * sizeof(double),
                    "staged all-to-all: the staging outgrew one round");
        }
    gpu_set_a2a_stage_doubles(0);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_compop_law <fcidump>\n");
        return 2;
    }
    const int np = compop_mpi().size;
    reduction();
    wire_model();
    counters_and_peaks();
    const FCIDUMP fd = read_fcidump(argv[1]);
    sweep_report(fd, 0, 0, "1D");
    if (np >= 2 && np % 2 == 0)
        sweep_report(fd, 2, 2, "cells, two columns");
    staged_rounds(); // after a run, which put every rank on its device
    int fail = g_fail;
    compop_allreduce_max(fail);
    if (compop_mpi().root())
        std::printf(fail ? "FAIL\n" : "test_compop_law: OK (np %d)\n", np);
    return fail ? 1 : 0;
}
