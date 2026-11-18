#include "compop/memory/report.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

#include "compop/backend/memory.hpp"

namespace compop {

namespace {

struct Pending {
    bool on = false;
    int sweep = 0, bond = 0;
    bool fwd = true;
};

std::FILE* g_file = nullptr;
bool g_opened = false;
int g_run = -1;
const MemForecast* g_forecast = nullptr;
Pending g_pending;

// A count of bytes, or null when negative.
std::string num(long long v) {
    return v < 0 ? std::string("null") : std::to_string(v);
}

void line(const Pending& p, const char* phase, const char* space, const char* tag, long long pred, long long meas) {
    std::fprintf(g_file,
                 "{\"run\":%d,\"sweep\":%d,\"dir\":\"%s\",\"bond\":%d,\"phase\":\"%s\",\"space\":\"%s\",\"tag\":\"%s\","
                 "\"predicted\":%s,\"measured\":%s}\n",
                 g_run,
                 p.sweep,
                 p.fwd ? "fwd" : "bwd",
                 p.bond,
                 phase,
                 space,
                 tag,
                 num(pred).c_str(),
                 num(meas).c_str());
}

bool forecast_has(MemTag tag) {
    if (!g_forecast)
        return false;
    for (const MemSet& s : g_forecast->sets())
        if (s.tag == tag)
            return true;
    return false;
}

// The pending bond's ledger phase peaks per kind and tag against the forecast (device only).
void write_pending() {
    const Pending p = g_pending;
    g_pending.on = false;
    if (!g_file || !p.on)
        return;
    const bool any_set = g_forecast && !g_forecast->sets().empty();
    for (int k = 0; k < static_cast<int>(MemKind::Count); ++k) {
        const MemKind kind = static_cast<MemKind>(k);
        const bool device = kind == MemKind::Device;
        for (int ph = static_cast<int>(MemPhase::Hydrate); ph <= static_cast<int>(MemPhase::Predict); ++ph) {
            const MemPhase phase = static_cast<MemPhase>(ph);
            const long long meas = static_cast<long long>(mem_ledger_phase_peak(phase, kind));
            const long long pred = device && any_set ? static_cast<long long>(g_forecast->phase_bytes(phase)) : -1;
            if (meas > 0 || pred > 0)
                line(p, mem_phase_name(phase), mem_kind_name(kind), "total", pred, meas);
            for (int t = 0; t < static_cast<int>(MemTag::Count); ++t) {
                const MemTag tag = static_cast<MemTag>(t);
                const long long tm = static_cast<long long>(mem_ledger_phase_tag_peak(phase, tag, kind));
                const long long tp =
                    device && forecast_has(tag) ? static_cast<long long>(g_forecast->phase_tag_bytes(phase, tag)) : -1;
                if (tm > 0 || tp > 0)
                    line(p, mem_phase_name(phase), mem_kind_name(kind), mem_tag_name(tag), tp, tm);
            }
        }
    }
    std::fflush(g_file);
}

} // namespace

void mem_report_run_begin(int rank) {
    ++g_run;
    g_pending.on = false;
    if (g_opened)
        return;
    g_opened = true;
    const char* p = std::getenv("COMPOP_MEM_REPORT");
    if (!p || !*p)
        return;
    std::string path(p);
    if (rank > 0)
        path += "." + std::to_string(rank);
    g_file = std::fopen(path.c_str(), "w");
    if (!g_file)
        std::fprintf(stderr, "[compop] cannot write the memory report %s\n", path.c_str());
}

void mem_report_run_end() {
    write_pending();
    g_forecast = nullptr;
}

void mem_report_set_forecast(const MemForecast* f) {
    g_forecast = f;
}

void mem_report_bond(int sweep, bool fwd, int b) {
    write_pending();
    if (!g_file)
        return;
    g_pending.on = true;
    g_pending.sweep = sweep;
    g_pending.fwd = fwd;
    g_pending.bond = b;
}

void mem_report_flush() {
    write_pending();
}

} // namespace compop
