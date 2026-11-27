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

#include "compop/memory/forecast.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

namespace compop {

namespace {
bool live_between(MemPhase first, MemPhase last, MemPhase p) {
    return static_cast<int>(first) <= static_cast<int>(p) && static_cast<int>(p) <= static_cast<int>(last);
}
const char* const kSpaceNames[static_cast<int>(MemSpace::Count)] = {"device", "pinned", "host", "disk"};
} // namespace

const char* mem_space_name(MemSpace space) {
    return kSpaceNames[static_cast<int>(space)];
}

const char* mem_figure_name(MemFigure fig) {
    switch (fig) {
        case MemFigure::Exact:
            return "exact";
        case MemFigure::Bound:
            return "bound";
        default:
            return "cap";
    }
}

void MemForecast::add(MemTag tag, std::size_t bytes, MemPhase first, MemPhase last, MemFigure fig, MemKind kind) {
    if (bytes)
        sets_.push_back({tag, bytes, first, last, fig, kind});
}

void MemForecast::add_phases(MemTag tag, std::size_t bytes, unsigned mask, MemFigure fig, MemKind kind) {
    // one set per run of consecutive phases
    int p = 0;
    while (p < static_cast<int>(MemPhase::Count)) {
        if (!(mask & (1u << p))) {
            ++p;
            continue;
        }
        int q = p;
        while (q + 1 < static_cast<int>(MemPhase::Count) && (mask & (1u << (q + 1))))
            ++q;
        add(tag, bytes, static_cast<MemPhase>(p), static_cast<MemPhase>(q), fig, kind);
        p = q + 1;
    }
}

void MemForecast::add_named(MemSpace space, const char* name, std::size_t bytes, MemPhase first, MemPhase last) {
    if (bytes)
        named_.push_back({space, name, bytes, first, last});
}

std::size_t MemForecast::phase_bytes(MemPhase phase, MemKind kind) const {
    std::size_t b = 0;
    for (const MemSet& s : sets_)
        if (s.kind == kind && live_between(s.first, s.last, phase))
            b += s.bytes;
    return b;
}

std::size_t MemForecast::phase_tag_bytes(MemPhase phase, MemTag tag, MemKind kind) const {
    std::size_t b = 0;
    for (const MemSet& s : sets_)
        if (s.tag == tag && s.kind == kind && live_between(s.first, s.last, phase))
            b += s.bytes;
    return b;
}

MemFigure MemForecast::phase_tag_figure(MemPhase phase, MemTag tag, MemKind kind) const {
    int f = static_cast<int>(MemFigure::Exact);
    for (const MemSet& s : sets_)
        if (s.tag == tag && s.kind == kind && live_between(s.first, s.last, phase))
            f = std::max(f, static_cast<int>(s.fig));
    return static_cast<MemFigure>(f);
}

bool MemForecast::alive(MemPhase phase, MemTag tag, MemKind kind) const {
    for (const MemSet& s : sets_)
        if (s.tag == tag && s.kind == kind && live_between(s.first, s.last, phase))
            return true;
    return false;
}

void MemForecast::move_to_host(MemTag tag, MemPhase from, MemPhase to, const char* name, MemPhase host_last) {
    if (host_last == MemPhase::Count)
        host_last = to;
    std::vector<MemSet> keep;
    for (const MemSet& s : sets_) {
        if (s.tag != tag || s.kind != MemKind::Device || static_cast<int>(s.first) > static_cast<int>(from)
            || static_cast<int>(s.last) < static_cast<int>(to)) {
            keep.push_back(s);
            continue;
        }
        if (s.first != from)
            keep.push_back({s.tag, s.bytes, s.first, static_cast<MemPhase>(static_cast<int>(from) - 1), s.fig, s.kind});
        if (s.last != to)
            keep.push_back({s.tag, s.bytes, static_cast<MemPhase>(static_cast<int>(to) + 1), s.last, s.fig, s.kind});
        add_named(MemSpace::Host, name, s.bytes, from, host_last);
    }
    sets_.swap(keep);
}

void MemForecast::drop(MemTag tag) {
    sets_.erase(std::remove_if(sets_.begin(), sets_.end(), [tag](const MemSet& s) { return s.tag == tag; }),
                sets_.end());
}

void MemForecast::drop(MemTag tag, MemPhase first) {
    sets_.erase(std::remove_if(sets_.begin(),
                               sets_.end(),
                               [tag, first](const MemSet& s) { return s.tag == tag && s.first == first; }),
                sets_.end());
}

void MemForecast::raise(MemTag tag, MemPhase first, std::size_t bytes) {
    for (MemSet& s : sets_)
        if (s.tag == tag && s.first == first)
            s.bytes = std::max(s.bytes, bytes);
}

void MemForecast::extend(MemTag tag, MemPhase first, MemPhase last) {
    for (MemSet& s : sets_)
        if (s.tag == tag && s.first == first)
            s.last = last;
}

bool MemForecast::has(MemTag tag, MemKind kind) const {
    for (const MemSet& s : sets_)
        if (s.tag == tag && s.kind == kind)
            return true;
    return false;
}

std::size_t MemForecast::phase_space_bytes(MemPhase phase, MemSpace space) const {
    std::size_t b = 0;
    for (const MemNamedSet& s : named_)
        if (s.space == space && live_between(s.first, s.last, phase))
            b += s.bytes;
    return b;
}

std::size_t MemForecast::named_bytes(MemPhase phase, MemSpace space, const char* name) const {
    std::size_t b = 0;
    for (const MemNamedSet& s : named_)
        if (s.space == space && live_between(s.first, s.last, phase) && std::strcmp(s.name, name) == 0)
            b += s.bytes;
    return b;
}

std::string mem_forecast_line(const MemForecast& f, MemPhase first, MemPhase last) {
    const double gib = 1073741824.0;
    std::string out;
    char buf[64];
    for (int t = 0; t < static_cast<int>(MemTag::Count); ++t) {
        const MemTag tag = static_cast<MemTag>(t);
        if (!f.has(tag))
            continue;
        // the phase of the tag's largest predicted figure
        std::size_t pred = 0;
        MemPhase at = first;
        for (int p = static_cast<int>(first); p <= static_cast<int>(last); ++p)
            if (const std::size_t b = f.phase_tag_bytes(static_cast<MemPhase>(p), tag); b > pred) {
                pred = b;
                at = static_cast<MemPhase>(p);
            }
        std::snprintf(buf,
                      sizeof buf,
                      "%s%s %.3f/%.3f",
                      out.empty() ? "" : " · ",
                      mem_tag_name(tag),
                      pred / gib,
                      mem_ledger_phase_tag_peak(at, tag, MemKind::Device) / gib);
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
