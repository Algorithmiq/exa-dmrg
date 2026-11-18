#include "compop/memory/forecast.hpp"

#include <cstdio>
#include <string>

namespace compop {

namespace {
bool alive(MemPhase first, MemPhase last, MemPhase p) {
    return static_cast<int>(first) <= static_cast<int>(p) && static_cast<int>(p) <= static_cast<int>(last);
}
const char* const kSpaceNames[static_cast<int>(MemSpace::Count)] = {"device", "pinned", "host", "disk"};
} // namespace

const char* mem_space_name(MemSpace space) {
    return kSpaceNames[static_cast<int>(space)];
}

void MemForecast::add(MemTag tag, std::size_t bytes, MemPhase first, MemPhase last) {
    if (bytes)
        sets_.push_back({tag, bytes, first, last});
}

void MemForecast::add_named(MemSpace space, const char* name, std::size_t bytes, MemPhase first, MemPhase last) {
    if (bytes)
        named_.push_back({space, name, bytes, first, last});
}

std::size_t MemForecast::phase_bytes(MemPhase phase) const {
    std::size_t b = 0;
    for (const MemSet& s : sets_)
        if (alive(s.first, s.last, phase))
            b += s.bytes;
    return b;
}

std::size_t MemForecast::phase_tag_bytes(MemPhase phase, MemTag tag) const {
    std::size_t b = 0;
    for (const MemSet& s : sets_)
        if (s.tag == tag && alive(s.first, s.last, phase))
            b += s.bytes;
    return b;
}

std::size_t MemForecast::phase_space_bytes(MemPhase phase, MemSpace space) const {
    std::size_t b = 0;
    for (const MemNamedSet& s : named_)
        if (s.space == space && alive(s.first, s.last, phase))
            b += s.bytes;
    return b;
}

std::string mem_forecast_line(const MemForecast& f, MemPhase first, MemPhase last) {
    const double gib = 1073741824.0;
    std::string out;
    char buf[64];
    for (int t = 0; t < static_cast<int>(MemTag::Count); ++t) {
        const MemTag tag = static_cast<MemTag>(t);
        std::size_t pred = 0;
        int at = -1;
        for (const MemSet& s : f.sets())
            if (s.tag == tag) {
                pred += s.bytes;
                if (at < 0)
                    at = static_cast<int>(s.first);
            }
        if (at < 0)
            continue;
        std::snprintf(buf,
                      sizeof buf,
                      "%s%s %.3f/%.3f",
                      out.empty() ? "" : " · ",
                      mem_tag_name(tag),
                      pred / gib,
                      mem_ledger_phase_tag_peak(static_cast<MemPhase>(at), tag, MemKind::Device) / gib);
        out += buf;
    }
    out += " |";
    for (int p = static_cast<int>(first); p <= static_cast<int>(last); ++p) {
        const MemPhase ph = static_cast<MemPhase>(p);
        std::snprintf(buf,
                      sizeof buf,
                      "%s%s %.2f/%.2f",
                      out.empty() ? "" : " · ",
                      mem_phase_name(ph),
                      f.phase_bytes(ph) / gib,
                      mem_ledger_phase_peak(ph, MemKind::Device) / gib);
        out += buf;
    }
    for (const MemNamedSet& h : f.named_sets()) {
        std::snprintf(buf, sizeof buf, " | %s %s %.3f", mem_space_name(h.space), h.name, h.bytes / gib);
        out += buf;
    }
    return out;
}

} // namespace compop
