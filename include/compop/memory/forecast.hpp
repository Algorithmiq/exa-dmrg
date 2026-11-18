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

struct MemSet {
    MemTag tag;
    std::size_t bytes;
    MemPhase first, last; // alive from `first` through `last` (sweep order)
};

struct MemNamedSet {
    MemSpace space;
    const char* name; // a string literal
    std::size_t bytes;
    MemPhase first, last;
};

class MemForecast {
public:
    // A device set of `tag`.
    void add(MemTag tag, std::size_t bytes, MemPhase first, MemPhase last);
    const std::vector<MemSet>& sets() const { return sets_; }
    // Σ of the device sets alive in `phase`.
    std::size_t phase_bytes(MemPhase phase) const;
    // Σ of the device sets of `tag` alive in `phase`.
    std::size_t phase_tag_bytes(MemPhase phase, MemTag tag) const;
    // A set of `space` named `name` (a string literal).
    void add_named(MemSpace space, const char* name, std::size_t bytes, MemPhase first, MemPhase last);
    // A host set of the measurement, alive in its phase.
    void add_host(const char* name, std::size_t bytes) {
        add_named(MemSpace::Host, name, bytes, MemPhase::Measure, MemPhase::Measure);
    }
    const std::vector<MemNamedSet>& named_sets() const { return named_; }
    // Σ of the named sets of `space` alive in `phase`.
    std::size_t phase_space_bytes(MemPhase phase, MemSpace space) const;
    void clear() {
        sets_.clear();
        named_.clear();
    }

private:
    std::vector<MemSet> sets_;
    std::vector<MemNamedSet> named_;
};

// "tag predicted/measured ..." in GiB for every tag the forecast holds, the measured side being
// the ledger's peak of that tag in the phase the set starts in; then the same per phase for the
// bond phases from `first` through `last` (sets without a forecast count on the measured side only);
// then the named sets, predicted only.
std::string mem_forecast_line(const MemForecast& f, MemPhase first, MemPhase last);

} // namespace compop
