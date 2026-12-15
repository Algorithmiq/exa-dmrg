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

#include "compop/comm/commledger.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>
#include "compop/util/config.hpp" // comm_skew

#include "compop/comm/mpi.hpp"
#include "compop/util/rssmark.hpp" // rss_phase_top — the enclosing profile scope names the payer

namespace compop {
namespace {

struct Entry {
    std::string name;
    double calls = 0, bytes = 0, blocked = 0, window = 0, skew = 0, wire = 0;
};

std::vector<Entry> g_led;
std::vector<const char*> g_stack;

// The ledger entry of `name`, made on first use.
Entry& slot(const char* name) {
    for (Entry& e : g_led)
        if (e.name == name)
            return e;
    g_led.push_back(Entry{name, 0, 0, 0, 0, 0, 0});
    return g_led.back();
}

} // namespace

void comm_label_push(const char* name) {
    g_stack.push_back(name);
}
void comm_label_pop() {
    if (!g_stack.empty())
        g_stack.pop_back();
}

bool comm_skew_probe() {
    static const bool on = compop_cfg().comm_skew != 0;
    return on;
}

void comm_record(std::size_t bytes, double blocked, double window, double skew, double wire) {
    comm_record_at(comm_label_top(), bytes, blocked, window, skew, wire);
}

void comm_record_at(const char* name, std::size_t bytes, double blocked, double window, double skew, double wire) {
    if (!name)
        return;
    Entry& e = slot(name);
    e.calls += 1.0;
    e.bytes += static_cast<double>(bytes);
    e.blocked += blocked;
    e.window += window;
    e.skew += skew;
    e.wire += wire < 0.0 ? static_cast<double>(bytes) : wire;
}

double comm_wire_bytes(const char* what, double bytes, int p) {
    if (p <= 1)
        return 0.0;
    const std::string_view w(what ? what : "");
    const double share = static_cast<double>(p - 1) / p;
    if (w.find("allreduce") != std::string_view::npos || w.find("all_agree") != std::string_view::npos)
        return 2.0 * share * bytes;
    if (w.find("reduce_scatter") != std::string_view::npos || w.find("allgather") != std::string_view::npos)
        return (p - 1) * bytes;
    if (w.find("reduce") != std::string_view::npos)
        return share * bytes;
    return bytes;
}

// An explicit label wins; otherwise the innermost profile scope is the payer, which covers every
// transport call site already bracketed for the timing report.
const char* comm_label_top() {
    return g_stack.empty() ? rss_phase_top() : g_stack.back();
}

namespace {
std::FILE* trace_file() {
    static std::FILE* f = []() -> std::FILE* {
        const char* dir = std::getenv("COMPOP_COLL_TRACE");
        if (!dir || !*dir)
            return nullptr;
        const std::string path = std::string(dir) + "/coll." + std::to_string(compop_mpi().rank) + ".txt";
        return std::fopen(path.c_str(), "w");
    }();
    return f;
}
} // namespace

void comm_trace(const char* what, std::size_t bytes) {
    if (std::FILE* f = trace_file())
        std::fprintf(f, "%s %zu\n", what, bytes);
}

void comm_trace_mark(const char* text) {
    if (std::FILE* f = trace_file())
        std::fprintf(f, "# %s\n", text);
}

int comm_ledger_size() {
    return static_cast<int>(g_led.size());
}

void comm_ledger_row(int i,
                     const char** name,
                     double* calls,
                     double* bytes,
                     double* blocked,
                     double* window,
                     double* skew) {
    if (i < 0 || i >= static_cast<int>(g_led.size()))
        return;
    const Entry& e = g_led[static_cast<std::size_t>(i)];
    if (name)
        *name = e.name.c_str();
    if (calls)
        *calls = e.calls;
    if (bytes)
        *bytes = e.bytes;
    if (blocked)
        *blocked = e.blocked;
    if (window)
        *window = e.window;
    if (skew)
        *skew = e.skew;
}

double comm_ledger_wire(int i) {
    if (i < 0 || i >= static_cast<int>(g_led.size()))
        return 0.0;
    return g_led[static_cast<std::size_t>(i)].wire;
}

void comm_ledger_report() {
    // Every rank clears, so each report covers the interval since the last one on every rank —
    // only the printing is restricted to one.
    struct Clear {
        ~Clear() { g_led.clear(); }
    } _c;
    if (compop_mpi().rank != 0 || g_led.empty())
        return;
    std::vector<const Entry*> ord;
    ord.reserve(g_led.size());
    for (const Entry& e : g_led)
        ord.push_back(&e);
    std::sort(ord.begin(), ord.end(), [](const Entry* a, const Entry* b) { return a->blocked > b->blocked; });
    std::fprintf(stderr,
                 "    [comm] per-collective ledger (this rank; blocked = exposed cost,"
                 " hidden = ran beside other work)\n");
    std::fprintf(stderr,
                 "    %-26s %7s %9s %9s %9s %9s %9s\n",
                 "collective",
                 "calls",
                 "GB",
                 "blocked",
                 "hidden",
                 "skew",
                 "GB/s");
    double t_bl = 0, t_gb = 0, t_sk = 0, t_hd = 0;
    for (const Entry* e : ord) {
        const double gb = e->bytes / 1e9;
        const double hidden = e->window - e->blocked > 0 ? e->window - e->blocked : 0.0;
        // Rate over the window the transfer actually had: what the link delivered, whether or not
        // the caller was blocked for it.
        const double rate = e->window > 0 ? gb / e->window : 0.0;
        std::fprintf(stderr,
                     "    %-26s %7.0f %9.2f %9.1f %9.1f %9.1f %9.2f\n",
                     e->name.c_str(),
                     e->calls,
                     gb,
                     e->blocked,
                     hidden,
                     e->skew,
                     rate);
        t_bl += e->blocked;
        t_gb += gb;
        t_sk += e->skew;
        t_hd += hidden;
    }
    std::fprintf(stderr, "    %-26s %7s %9.2f %9.1f %9.1f %9.1f\n", "TOTAL", "", t_gb, t_bl, t_hd, t_sk);
    if (!comm_skew_probe())
        std::fprintf(stderr,
                     "    [comm] skew column empty: set COMPOP_COMM_SKEW=1 to rendezvous ahead"
                     " of the blocking transfers (asynchronous ones are never probed)\n");
}

} // namespace compop
