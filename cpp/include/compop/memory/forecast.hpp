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

#pragma once

#include "compop/backend/memory.hpp"

#include <cstddef>
#include <string>
#include <vector>

// Predicted memory of one bond: the sets the bond will hold, each with its size and the phases it
// lives through. Components contribute the sets they allocate; the forecast sums them per phase, to
// be compared with the ledger's measured phase peaks. Device sets carry the ledger's tag; host and
// disk sets, which the ledger does not track, carry a name.

namespace compop {

// Where a set lives: device memory, pinned host memory, pageable host memory or the scratch disk.
enum class MemSpace : int { Device, Pinned, Host, Disk, Count };

const char* mem_space_name(MemSpace space);

// What a predicted figure promises: the bytes allocated, at least them, or a budget that caps them
// (the bytes used depend on the operators' structure).
enum class MemFigure : int { Exact, Bound, Cap };

const char* mem_figure_name(MemFigure fig);

struct MemSet {
    MemTag tag;
    std::size_t bytes;
    MemPhase first, last; // alive from `first` through `last` (sweep order)
    MemFigure fig = MemFigure::Bound;
    MemKind kind = MemKind::Device;
};

struct MemNamedSet {
    MemSpace space;
    const char* name; // a string literal
    std::size_t bytes;
    MemPhase first, last;
};

class MemForecast {
public:
    // A set of `tag` in memory of `kind` (device or pinned).
    void add(MemTag tag,
             std::size_t bytes,
             MemPhase first,
             MemPhase last,
             MemFigure fig = MemFigure::Bound,
             MemKind kind = MemKind::Device);
    // A set alive in the phases of `mask` (bit p: MemPhase p).
    void add_phases(MemTag tag, std::size_t bytes, unsigned mask, MemFigure fig, MemKind kind = MemKind::Device);
    const std::vector<MemSet>& sets() const { return sets_; }
    // Σ of the sets of `kind` alive in `phase`.
    std::size_t phase_bytes(MemPhase phase, MemKind kind = MemKind::Device) const;
    // Σ of the sets of `tag` and `kind` alive in `phase`, and the weakest promise among them.
    std::size_t phase_tag_bytes(MemPhase phase, MemTag tag, MemKind kind = MemKind::Device) const;
    MemFigure phase_tag_figure(MemPhase phase, MemTag tag, MemKind kind = MemKind::Device) const;
    // Whether a set of `tag` and `kind` is alive in `phase`.
    bool alive(MemPhase phase, MemTag tag, MemKind kind = MemKind::Device) const;
    // The device sets of `tag` alive through `from`..`to` move to host memory for those phases (a
    // buffer parked on the host): the device keeps them before and after, a host set `name` (a
    // string literal) holds them in between, and through `host_last` when the host copy is freed
    // only once the device holds it again (default: `to`).
    void move_to_host(MemTag tag, MemPhase from, MemPhase to, const char* name, MemPhase host_last = MemPhase::Count);
    // Whether the host sets cover the bond's resident host memory (the process and its blocks).
    void set_host_complete(bool on) { host_complete_ = on; }
    bool host_complete() const { return host_complete_; }
    // Forgets the sets of `tag` (a component that predicts its sets again), or those of them that
    // start in phase `first`.
    void drop(MemTag tag);
    void drop(MemTag tag, MemPhase first);
    // The sets of `tag` that start in phase `first` live through `last` instead.
    void extend(MemTag tag, MemPhase first, MemPhase last);
    // The sets of `tag` that start in phase `first` hold at least `bytes` (a component that learns
    // its real size before it allocates).
    void raise(MemTag tag, MemPhase first, std::size_t bytes);
    // Whether a set of `tag` and `kind` is predicted at all.
    bool has(MemTag tag, MemKind kind = MemKind::Device) const;
    // A set of `space` named `name` (a string literal).
    void add_named(MemSpace space, const char* name, std::size_t bytes, MemPhase first, MemPhase last);
    // A host set of the measurement, alive in its phase.
    void add_host(const char* name, std::size_t bytes) {
        add_named(MemSpace::Host, name, bytes, MemPhase::Measure, MemPhase::Measure);
    }
    const std::vector<MemNamedSet>& named_sets() const { return named_; }
    // Σ of the named sets of `space` alive in `phase`, and of those named `name`.
    std::size_t phase_space_bytes(MemPhase phase, MemSpace space) const;
    std::size_t named_bytes(MemPhase phase, MemSpace space, const char* name) const;
    void clear() {
        sets_.clear();
        named_.clear();
        host_complete_ = false;
    }

private:
    std::vector<MemSet> sets_;
    std::vector<MemNamedSet> named_;
    bool host_complete_ = false;
};

// "tag predicted/measured ..." in GiB for every device tag the forecast holds, in the phase of the
// tag's largest prediction from `first` through `last`, the measured side being the ledger's peak
// of that tag in that phase; then the same per phase (sets without a forecast count on the measured
// side only); then the named sets, predicted only.
std::string mem_forecast_line(const MemForecast& f, MemPhase first, MemPhase last);

} // namespace compop
