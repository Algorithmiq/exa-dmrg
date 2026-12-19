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

#include <string>

#include "compop/util/rssmark.hpp" // the scope name doubles as the memory-sampler phase

// Named wall-clock buckets for the host phases. A bucket accumulates while profiling is on
// (cprof_set_enabled, else COMPOP_PROFILING); the buckets take a lock, since a device plan compiled
// on a thread of its own adds to them beside the driver thread. The summaries read the buckets
// with cprof_get.

namespace compop {

bool cprof_on();
void cprof_set_enabled(bool on);
// The run's print level on rank 0, 0 on the other ranks: 0 silent, 1 summaries, 2 also per-bond
// lines, 3 also the deep diagnostics. Code without a run context gates its lines on it.
void prof_set_level(int lvl);
int prof_level();
double cprof_now(); // steady-clock seconds
void cprof_add(const char* name, double seconds);
void cprof_print();                 // print buckets (descending) to stderr, then reset
double cprof_get(const char* name); // cumulative seconds in one bucket (0 if none) — for per-sweep deltas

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
        if (active)
            cprof_add(name, cprof_now() - t0);
    }
    CProfScope(const CProfScope&) = delete;
    CProfScope& operator=(const CProfScope&) = delete;
};

} // namespace compop
