// The memory forecast of whole sweeps: every bond's device and host peak from the chain's block
// shapes — the sweeps' own, or extrapolated to max_bond before the first sweep — on the worst rank,
// and the first memory mode of the preference order it fits in. Private to src/compop.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "compop/core/quantum_number.hpp"
#include "compop/memory/capacity.hpp"
#include "compop/memory/shape.hpp"

namespace compop {

struct Config;

// The modes a bond may run in, in the order the planner prefers them: everything resident; the
// cre/des region released before the solve; the formed comp-op set rolling through a window; the
// grow source parked in pinned host memory for the solve; the A/B window in host memory.
enum class BondMode : int { Resident, CdRelease, Rolling, Park, AbHost, Count };
const char* bond_mode_name(BondMode m);

struct SweepForecastIn {
    const Config* cfg = nullptr;
    int K = 0;
    SZ target;
    int nroots = 1; // the roots of the run
    int np = 1;
    bool ooc = false, ab_offload = false, cd_device = false;
    Capacity cap;              // this rank's capacities, reduced over the ranks
    std::size_t host_base = 0; // the process's resident host memory at the run's start
    bool extrapolated = false; // the shapes are extrapolated, not the sweeps' own
    // The chain's blocks: L[i] the block {0..i}, R[i] the block {i..K-1} (empty: unknown).
    std::vector<BlockShape> L, R;
};

// One bond of a sweep on its worst rank.
struct BondFit {
    int b = 0;
    bool fwd = true;
    std::size_t resident = 0; // the device peak with everything resident (bytes)
    std::size_t device = 0;   // the device peak in the mode it fits in, else the lightest (bytes)
    std::size_t host = 0;     // the host peak (bytes)
    int phase = 0;            // the phase of the device peak (MemPhase)
    BondMode mode = BondMode::Resident;
    bool fits = true; // device and host fit in `mode`
};

// The device memory a bond may plan with: the free device memory at the run's start less the
// margin, max(10 %, 2 GiB); and the host memory less 10 %.
std::size_t plan_device_room(const Capacity& cap);
std::size_t plan_host_room(const Capacity& cap);

// The bonds of one sweep in direction fwd.
std::vector<BondFit> forecast_sweep(const SweepForecastIn& in, bool fwd);

// The block shapes before the first sweep: every block extrapolated to max_bond (plan_forecast 1:
// conservative; 2: scaled from the warm-up's blocks where it built them, conservative elsewhere).
void extrapolated_chain(int K, SZ target, int max_bond, int mode, SweepForecastIn& in);

// "[mem-plan]" lines: a header with the room, one line per bond (with `all`; else only the bonds
// that fit in no mode, and those only on the sweeps' own shapes), and a summary.
std::string forecast_table(const std::vector<BondFit>& rows, const SweepForecastIn& in, bool all);

// Forecasts the next sweep (both directions before the first sweep), prints the [mem-plan] lines on
// rank 0 and stops the run when a bond fits in no mode under Config::plan_strict = 1 (a warning
// otherwise). `extrapolated` marks shapes that are not the sweeps' own. Rank-uniform:
// every rank computes every rank's figures. Returns the bonds that fit in no mode.
int plan_forecast(const SweepForecastIn& in, bool fwd, bool both, bool root, bool all);

} // namespace compop
