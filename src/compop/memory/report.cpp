#include "compop/memory/report.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>

#include "compop/backend/memory.hpp"
#include "compop/util/rssmark.hpp"

namespace compop {

namespace {

// The record a line belongs to: a bond of a sweep, a half sweep (bond -1) or the run (dir "-").
struct Pending {
    bool on = false;
    int sweep = 0, bond = 0;
    const char* dir = "fwd";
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

void line(const Pending& p,
          const char* phase,
          const char* space,
          const char* tag,
          long long pred,
          long long meas,
          const char* kind = nullptr) {
    std::fprintf(g_file,
                 "{\"run\":%d,\"sweep\":%d,\"dir\":\"%s\",\"bond\":%d,\"phase\":\"%s\",\"space\":\"%s\",\"tag\":\"%s\","
                 "\"predicted\":%s,\"measured\":%s%s%s%s}\n",
                 g_run,
                 p.sweep,
                 p.dir,
                 p.bond,
                 phase,
                 space,
                 tag,
                 num(pred).c_str(),
                 num(meas).c_str(),
                 kind && pred >= 0 ? ",\"kind\":\"" : "",
                 kind && pred >= 0 ? kind : "",
                 kind && pred >= 0 ? "\"" : "");
}

bool starts(const std::string& s, const char* prefix) {
    return s.compare(0, std::strlen(prefix), prefix) == 0;
}

// The phase of a path component that is not nested in a component spanning several phases.
bool top_phase(const std::string& c, MemPhase* p) {
    struct Name {
        const char* name;
        MemPhase phase;
    };
    static const Name exact[] = {
        {"hydrate", MemPhase::Hydrate},
        {"plan", MemPhase::Hydrate},
        {"mvplan", MemPhase::Matvec},
        {"davidson", MemPhase::Davidson},
        {"su2/solve", MemPhase::Davidson},
        {"decimate", MemPhase::Decimate},
        {"su2/decimate+grow", MemPhase::Decimate},
        {"measure/bond", MemPhase::Measure},
        {"su2/uncouple+measure", MemPhase::Measure},
        {"grow", MemPhase::Grow},
        {"predict", MemPhase::Predict},
        {"su2/predict", MemPhase::Predict},
        {"su2/build_heff", MemPhase::CompS},
        {"su2/warmup", MemPhase::Warmup},
    };
    for (const Name& n : exact)
        if (c == n.name) {
            *p = n.phase;
            return true;
        }
    static const Name prefix[] = {
        {"bond/", MemPhase::Hydrate},
        {"ooc/ab-load", MemPhase::Hydrate},
        {"ooc/ab-upload", MemPhase::Hydrate},
        {"build/formPQ", MemPhase::FormPQ},
        {"formPQ/", MemPhase::FormPQ},
        {"build/", MemPhase::CompS},
        {"mv/", MemPhase::Davidson},
        {"dec/", MemPhase::Decimate},
        {"su2/grow/", MemPhase::Grow},
        {"grow/", MemPhase::Grow},
        {"pred/", MemPhase::Predict},
    };
    for (const Name& n : prefix)
        if (starts(c, n.name)) {
            *p = n.phase;
            return true;
        }
    return false;
}

// The phase of `c` nested directly in `outer`, a component spanning several phases.
bool nested_phase(const std::string& outer, const std::string& c, MemPhase* p) {
    if (outer == "plan") { // hydration, P/Q forming, comp-S and the plan build
        if (starts(c, "build/formPQ") || starts(c, "formPQ/"))
            *p = MemPhase::FormPQ;
        else if (c == "mvplan")
            *p = MemPhase::Matvec;
        else if (starts(c, "bond/") || starts(c, "ooc/") || starts(c, "cd/"))
            *p = MemPhase::Hydrate;
        else
            *p = MemPhase::CompS;
        return true;
    }
    if (outer == "su2/solve") { // the plan build and the Davidson
        *p = (c == "plan" || c == "upload+form") ? MemPhase::Matvec : MemPhase::Davidson;
        return true;
    }
    if (outer == "su2/decimate+grow" && starts(c, "su2/grow")) {
        *p = MemPhase::Grow;
        return true;
    }
    return false;
}

// The pending bond's ledger phase peaks per kind and tag against the forecast.
void write_pending() {
    const Pending p = g_pending;
    g_pending.on = false;
    if (!g_file || !p.on)
        return;
    // the phases the bond ran through (the ledger holds bytes in every phase it enters)
    bool visited[static_cast<int>(MemPhase::Count)] = {};
    for (int ph = 0; ph < static_cast<int>(MemPhase::Count); ++ph)
        for (int k = 0; k < static_cast<int>(MemKind::Count); ++k)
            visited[ph] = visited[ph] || mem_ledger_phase_peak(static_cast<MemPhase>(ph), static_cast<MemKind>(k)) > 0;
    for (int k = 0; k < static_cast<int>(MemKind::Count); ++k) {
        const MemKind kind = static_cast<MemKind>(k);
        const bool any_set = g_forecast && kind != MemKind::Managed && [&] {
            for (const MemSet& s : g_forecast->sets())
                if (s.kind == kind)
                    return true;
            return false;
        }();
        for (int ph = static_cast<int>(MemPhase::Hydrate); ph <= static_cast<int>(MemPhase::Warmup); ++ph) {
            const MemPhase phase = static_cast<MemPhase>(ph);
            const long long meas = static_cast<long long>(mem_ledger_phase_peak(phase, kind));
            if (!visited[ph])
                continue;
            const long long pred = any_set ? static_cast<long long>(g_forecast->phase_bytes(phase, kind)) : -1;
            if (meas > 0 || pred > 0)
                line(p, mem_phase_name(phase), mem_kind_name(kind), "total", pred, meas, "total");
            for (int t = 0; t < static_cast<int>(MemTag::Count); ++t) {
                const MemTag tag = static_cast<MemTag>(t);
                const long long tm = static_cast<long long>(mem_ledger_phase_tag_peak(phase, tag, kind));
                const bool has = any_set && g_forecast->has(tag, kind);
                const long long tp = has ? static_cast<long long>(g_forecast->phase_tag_bytes(phase, tag, kind)) : -1;
                if (tm > 0 || tp > 0)
                    line(p,
                         mem_phase_name(phase),
                         mem_kind_name(kind),
                         mem_tag_name(tag),
                         tp,
                         tm,
                         !has ? nullptr
                         : g_forecast->alive(phase, tag, kind)
                             ? mem_figure_name(g_forecast->phase_tag_figure(phase, tag, kind))
                             : "none");
            }
        }
    }
    // The sampled resident host memory per phase: the largest sample of the paths in it.
    long long rss[static_cast<int>(MemPhase::Count)];
    for (long long& r : rss)
        r = -1;
    for (const auto& pk : rss_phase_peaks_bond()) {
        MemPhase ph;
        if (!mem_phase_of_rss_path(pk.first, &ph))
            continue;
        long long& r = rss[static_cast<int>(ph)];
        r = std::max(r, static_cast<long long>(std::llround(pk.second * 1048576.0)));
    }
    // the predicted resident host memory: the forecast's host and pinned sets
    const bool host_pred = g_forecast && g_forecast->host_complete();
    for (int ph = 0; ph < static_cast<int>(MemPhase::Count); ++ph)
        if (rss[ph] > 0) {
            const MemPhase phase = static_cast<MemPhase>(ph);
            const long long host = host_pred
                                       ? static_cast<long long>(g_forecast->phase_space_bytes(phase, MemSpace::Host)
                                                                + g_forecast->phase_bytes(phase, MemKind::Pinned))
                                       : 0;
            const long long pred = host > 0 ? host : -1;
            line(p, mem_phase_name(phase), "host", "rss", pred, rss[ph], "total");
        }
    // The forecast's named sets, per phase and name.
    if (g_forecast)
        for (int ph = 0; ph < static_cast<int>(MemPhase::Count); ++ph) {
            const MemPhase phase = static_cast<MemPhase>(ph);
            std::map<std::pair<int, std::string>, long long> by_name;
            for (const MemNamedSet& n : g_forecast->named_sets())
                if (static_cast<int>(n.first) <= ph && ph <= static_cast<int>(n.last))
                    by_name[{static_cast<int>(n.space), n.name}] += static_cast<long long>(n.bytes);
            for (const auto& kv : by_name)
                line(p,
                     mem_phase_name(phase),
                     mem_space_name(static_cast<MemSpace>(kv.first.first)),
                     kv.first.second.c_str(),
                     kv.second,
                     -1);
        }
    std::fflush(g_file);
}

} // namespace

bool mem_report_on() {
    return g_file != nullptr;
}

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
    g_pending.dir = fwd ? "fwd" : "bwd";
    g_pending.bond = b;
    rss_set_bond(b); // the sampler's bond peaks start over (a driver may do it again)
}

void mem_report_flush() {
    write_pending();
}

void mem_report_disk(int sweep, bool fwd, const std::size_t (&bytes)[kScratchKinds]) {
    if (!g_file)
        return;
    static const char* const kinds[kScratchKinds] = {"blocks", "ab", "isometries", "warm", "other"};
    const Pending p{true, sweep, -1, fwd ? "fwd" : "bwd"};
    for (int k = 0; k < kScratchKinds; ++k)
        if (bytes[k])
            line(p, "sweep", "disk", kinds[k], -1, static_cast<long long>(bytes[k]));
    std::fflush(g_file);
}

void mem_report_capacity(const Capacity& c) {
    if (!g_file)
        return;
    const Pending p{true, -1, -1, "-"};
    line(p, "run", "device", "capacity", -1, static_cast<long long>(c.device_total));
    line(p, "run", "device", "free", -1, static_cast<long long>(c.device_free));
    line(p, "run", "device", "overhead", -1, static_cast<long long>(c.device_overhead));
    line(p, "run", "host", "capacity", -1, static_cast<long long>(c.host));
    line(p, "run", "disk", "capacity", -1, static_cast<long long>(c.disk));
    std::fflush(g_file);
}

void mem_report_roots(int k) {
    if (!g_file || k <= 1)
        return;
    const Pending p{true, -1, -1, "-"};
    line(p, "run", "solve", "roots", -1, static_cast<long long>(k));
    std::fflush(g_file);
}

bool mem_phase_of_rss_path(const std::string& path, MemPhase* phase) {
    std::string outer;
    std::size_t at = 0;
    while (at <= path.size()) {
        const std::size_t gt = path.find('>', at);
        const std::string c = path.substr(at, gt == std::string::npos ? std::string::npos : gt - at);
        if (outer.empty()) {
            if (!top_phase(c, phase))
                return false;
            if (c != "plan" && c != "su2/solve" && c != "su2/decimate+grow")
                return true;
            outer = c;
        }
        else {
            nested_phase(outer, c, phase);
            return true;
        }
        if (gt == std::string::npos)
            break;
        at = gt + 1;
    }
    return true;
}

} // namespace compop
