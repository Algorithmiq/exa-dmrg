#pragma once

#include <string>

#include "common/rssmark.hpp"  // the scope name doubles as the memory-sampler phase

// Named-scope wall-clock profiler for the HOST-bound construction phases (build_comp / grow_renorm
// — the parts that are NOT the GPU matvec, see [BSGPU] for that). The BD=1000 benzene run showed
// build (~30%) + grow (~25%) dominate the wall time and are CPU-bound, but with NO sub-breakdown.
// This profiler buckets them by name so we can see WHERE the host time goes (construction vs the
// C·O·Cᵀ projection; normal A/B vs complementary P/Q/S vs H vs consolidate) before optimizing —
// so we do not again optimize a part that is not the bottleneck.
//
// Buckets are accumulated only when enabled (driven by QopsOptions.profile, like bsprof). Scopes
// are entered/exited single-threaded (the OpenMP parallelism lives INSIDE each region), so the
// global accumulator is touched only at scope boundaries — no race. Printed once by run_dmrg_qops.

namespace dmrg {

bool cprof_on();
void cprof_set_enabled(bool on);
// Shared profiling verbosity (QopsOptions.profiling): 0 silent, 1 per-sweep summary, 2 + per-bond blocks,
// 3 + deep debug. Lets the scattered per-bond markers (comp.cpp/dotblocks.cpp) gate on the level
// independently of cprof_on (accumulation is on at level>=1, but the per-bond PRINTS only at level>=2).
void prof_set_level(int lvl);
int prof_level();
double cprof_now();                       // steady-clock seconds
void cprof_add(const char* name, double seconds);
void cprof_print();                       // print buckets (descending) to stderr, then reset
double cprof_get(const char* name);       // cumulative seconds in one bucket (0 if none) — for per-sweep deltas

// RAII scope: accumulates wall time into bucket `name` for the lifetime of the object (one branch
// when profiling is off, so it is safe to leave in hot host paths) and names the host-memory phase
// for the RSS sampler (rssmark) for the same lifetime — the memory peaks come out under the same
// names as the timings.
struct CProfScope {
    const char* name;
    bool active;
    double t0;
    explicit CProfScope(const char* n) : name(n), active(cprof_on()), t0(active ? cprof_now() : 0.0) {
        rss_phase_push(n);
    }
    ~CProfScope() {
        rss_phase_pop();
        if (active) cprof_add(name, cprof_now() - t0);
    }
    CProfScope(const CProfScope&) = delete;
    CProfScope& operator=(const CProfScope&) = delete;
};

}  // namespace dmrg
