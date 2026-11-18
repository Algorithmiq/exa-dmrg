#pragma once

#include "compop/backend/memory.hpp"

#include <cstddef>
#include <string>
#include <vector>

// Predicted device memory of one bond: the sets the bond will hold, each with its size and the
// phases it lives through. Components contribute the sets they allocate; the forecast sums them
// per phase, to be compared with the ledger's measured phase peaks. Host sets the ledger does not
// track (the measurement outputs) are listed beside them.

namespace compop {

struct MemSet {
    MemTag tag;
    std::size_t bytes;
    MemPhase first, last; // alive from `first` through `last` (sweep order)
};

struct MemHostSet {
    const char* name;
    std::size_t bytes;
};

class MemForecast {
public:
    void add(MemTag tag, std::size_t bytes, MemPhase first, MemPhase last);
    const std::vector<MemSet>& sets() const { return sets_; }
    // Σ of the sets alive in `phase`.
    std::size_t phase_bytes(MemPhase phase) const;
    // Σ of the sets of `tag` alive in `phase`.
    std::size_t phase_tag_bytes(MemPhase phase, MemTag tag) const;
    // A host set of `bytes` named `name` (a string literal).
    void add_host(const char* name, std::size_t bytes);
    const std::vector<MemHostSet>& host_sets() const { return host_; }
    void clear() {
        sets_.clear();
        host_.clear();
    }

private:
    std::vector<MemSet> sets_;
    std::vector<MemHostSet> host_;
};

// "tag predicted/measured ..." in GiB for every tag the forecast holds, the measured side being
// the ledger's peak of that tag in the phase the set starts in; then the same per phase for the
// bond phases from `first` through `last` (sets without a forecast count on the measured side only);
// then the host sets, predicted only.
std::string mem_forecast_line(const MemForecast& f, MemPhase first, MemPhase last);

} // namespace compop
