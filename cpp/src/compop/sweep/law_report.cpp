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

#include "compop/sweep/law_report.hpp"

#include <cstdio>
#include <string>
#include <utility>

#include "compop/backend/memory.hpp"
#include "compop/comm/commledger.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/util/lawcount.hpp"
#include "compop/util/rssmark.hpp"

namespace compop {
namespace {

std::vector<RankValue> g_mine;
std::vector<RankStat> g_stats;

// A ledger line as an item name: no blanks.
std::string item_name(const char* s) {
    std::string o(s ? s : "?");
    for (char& c : o)
        if (c == ' ' || c == '\t' || c == '\n')
            c = '_';
    return o;
}

} // namespace

void law_report(const RunContext& ctx, const char* label, const ProfSnap& a, const ProfSnap& b) {
    auto dl = [](double x, double y) { return y - x > 0.0 ? y - x : 0.0; };
    std::vector<RankValue> mine;
    auto put = [&](const std::string& item, const char* unit, double v) {
        mine.push_back(RankValue{item + ' ' + unit, v});
    };
    for (int i = 0; i < comm_ledger_size(); ++i) {
        const char* name = nullptr;
        double calls = 0.0, bytes = 0.0, blocked = 0.0;
        comm_ledger_row(i, &name, &calls, &bytes, &blocked, nullptr, nullptr);
        const std::string it = "comm/" + item_name(name);
        put(it, "B", bytes);
        put(it, "wire", comm_ledger_wire(i));
        put(it, "calls", calls);
        put(it, "s", blocked);
    }
    for (int k = 0; k < static_cast<int>(MemKind::Count); ++k) {
        const MemKind kind = static_cast<MemKind>(k);
        const std::string pre = std::string("mem/") + mem_kind_name(kind) + "/";
        for (int t = 0; t < static_cast<int>(MemTag::Count); ++t) {
            const MemTag tag = static_cast<MemTag>(t);
            if (const std::size_t pk = mem_ledger_interval_peak(tag, kind))
                put(pre + mem_tag_name(tag), "B", static_cast<double>(pk));
        }
        if (const std::size_t pk = mem_ledger_interval_total_peak(kind))
            put(pre + "total", "B", static_cast<double>(pk));
    }
    put("mem/host/rss", "B", rss_peak_mb() * 1048576.0);
    // the block stores' peaks over the sweep's bonds, in doubles
    const StorePeaks& st = ctx.prof.store;
    put("mem/store/dist", "B", st.dist * 8.0);
    put("mem/store/repl", "B", st.repl * 8.0);
    put("mem/store/repl_cd", "B", st.repl_cd * 8.0);
    put("mem/store/repl_s", "B", st.repl_s * 8.0);
    put("mem/store/stub_cd", "B", st.stub_cd * 8.0);
    put("mem/store/stub_s", "B", st.stub_s * 8.0);
    put("flop/matvec", "flop", dl(a.mvf, b.mvf));
    const char* const mv_fam[8] = {"a", "A", "B", "S", "P", "Q", "H", "other"};
    for (int i = 0; i < 8; ++i)
        put(std::string("flop/matvec/") + mv_fam[i], "flop", dl(a.mvff[i], b.mvff[i]));
    const double fpq = dl(a.fpqf, b.fpqf), csf = dl(a.csff, b.csff);
    put("flop/formPQ", "flop", fpq);
    put("flop/compS-form", "flop", csf);
    const double grow = dl(a.gwf, b.gwf) - fpq - csf;
    put("flop/grow", "flop", grow > 0.0 ? grow : 0.0);
    const char* const grow_fam[7] = {"cre", "A", "B", "S", "H", "P", "Q"};
    for (int i = 0; i < 7; ++i)
        put(std::string("flop/grow/") + grow_fam[i], "flop", dl(a.gff[i], b.gff[i]));
    put("flop/formPQ-columns", "flop", dl(a.col_gemm[0][1], b.col_gemm[0][1]) * 1e9);
    put("flop/compS-columns", "flop", dl(a.col_gemm[1][1], b.col_gemm[1][1]) * 1e9);
    const char* const cs_class[4] = {"A-B", "cre-des", "S", "replicated"};
    for (int i = 0; i < 4; ++i)
        put(std::string("work/compS-form/") + cs_class[i], "elem", dl(a.csw[i], b.csw[i]));
    put("count/applies", "n", dl(a.mkc[0], b.mkc[0]));
    for (const LawCount& c : law_counts())
        put(item_name(c.item.c_str()), c.unit.c_str(), c.v);
    law_counts_clear();
    mem_ledger_reset_interval_peaks();
    g_mine = mine;
    {
        const CommLabel _l("law/report");
        g_stats = rank_stats(std::move(mine), ctx.comm);
    }
    if (!ctx.comm.root())
        return;
    const Grid g = ctx.dist.grid();
    std::fprintf(stderr,
                 "[law] begin np=%d rows=%d cols=%d cells=%d sweep=\"%s\"\n",
                 ctx.comm.size,
                 g.rows,
                 g.cols,
                 ctx.dist.cells_run() ? 1 : 0,
                 label ? label : "");
    for (const RankStat& s : g_stats) {
        const bool count = s.name.rfind("count/", 0) == 0;
        if (!count && s.min == 0.0 && s.max == 0.0)
            continue;
        const std::size_t sp = s.name.rfind(' ');
        std::fprintf(stderr,
                     "[law] %s %s %.6e %.6e %.6e r%d\n",
                     s.name.substr(0, sp).c_str(),
                     s.name.substr(sp + 1).c_str(),
                     s.min,
                     s.mean,
                     s.max,
                     s.max_rank);
    }
    std::fprintf(stderr, "[law] end\n");
}

const std::vector<RankValue>& law_last_mine() {
    return g_mine;
}

const std::vector<RankStat>& law_last_stats() {
    return g_stats;
}

} // namespace compop
