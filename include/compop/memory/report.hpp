#pragma once

#include "compop/memory/forecast.hpp"

// The memory report: with COMPOP_MEM_REPORT=<path> every bond of a sweep writes one JSON object per
// line for each phase, space and tag it predicted or measured,
//   {"run", "sweep", "dir", "bond", "phase", "space", "tag", "predicted", "measured"}
// in bytes (null where a side has no figure). The predicted side is the bond's forecast, the
// measured side the ledger's phase peaks of the bond. Rank 0 writes <path>, rank r <path>.<r>.
// Writing only; nothing decides on it.

namespace compop {

// A run starts on `rank`: the report opens at the first run of the process that names a file.
void mem_report_run_begin(int rank);
// The run ends: the pending bond is written and the forecast forgotten.
void mem_report_run_end();
// The forecast the following bonds fill (null: none).
void mem_report_set_forecast(const MemForecast* f);
// Bond b of `sweep` starts: the previous bond's record is written first.
void mem_report_bond(int sweep, bool fwd, int b);
// Write the pending bond now, before its phase peaks are cleared.
void mem_report_flush();

} // namespace compop
