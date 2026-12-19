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
#include <tuple>
#include <utility>
#include <vector>

// Host resident-memory tracking.
//
// VmRSS / VmHWM readers give the kernel's current and lifetime-peak resident size. On top of them a
// phase-attributed peak sampler: a background thread reads VmRSS at a fixed period and credits every
// sample to the host-memory phase the sampled thread is in at that moment — a stack of names pushed
// by RssPhase (the sweep driver's top-level phases) and CProfScope (the construction sub-phases).
// Peaks are kept per phase path ("grow>fap_unpack"), per bond and per sweep. A transient that lives
// entirely inside a phase — between any two points a caller could sample by hand — therefore still
// shows up under its phase name; with the sweep summary's max-over-ranks table this is what
// localizes a host-memory peak on a many-rank run. The same thread drives the escalation alarm and
// the RSS-limit abort, so both see within-phase growth as well.
namespace compop {

double rss_vmrss_mb(); // current VmRSS in MB (0 if /proc unavailable)
double rss_vmhwm_mb(); // peak VmRSS (VmHWM) in MB — kernel high-water, monotonic (0 if unavailable)

void rss_mark();      // fold the current VmRSS into the sweep peak (the sampler does this too)
void rss_reset();     // per sweep: reset the sweep peak and the per-phase sweep table
double rss_peak_mb(); // peak VmRSS since the last rss_reset (marks + samples)
// Host memory of the machine, in MB (0 if /proc is unavailable): total installed and currently
// available. A cache that must not push a rank into swap sizes itself against a share of these.
double rss_mem_total_mb();
double rss_mem_available_mb();

// Phase stack. Thread-local: the sampler reads the stack of the thread that called
// rss_sampler_start (the sweep driver's thread); other threads' pushes are inert.
void rss_phase_push(const char* name); // `name` must outlive the phase (string literals)
void rss_phase_pop();
void rss_phase_clear(); // run entry: drop stale entries left by an exception unwinding past a push
// Innermost active phase name, nullptr when none. Any accounting that happens deep inside a shared
// helper (a transport, an allocator) can name the phase that is actually paying for it without the
// caller having to thread a label through.
const char* rss_phase_top();
// Fatal-signal report: on SIGSEGV/SIGBUS print the tag, the innermost phase, the faulting address
// and the call stack once per process, then let the default action run (the process still dies
// with the signal, so the launcher sees it). Without it a launcher shows only which task died, not
// where. Installing it again keeps the handler it hands on to.
void rss_install_crash_handler(const std::string& tag);
struct RssPhase {
    explicit RssPhase(const char* n) { rss_phase_push(n); }
    ~RssPhase() { rss_phase_pop(); }
    RssPhase(const RssPhase&) = delete;
    RssPhase& operator=(const RssPhase&) = delete;
};

// Sampler thread (idempotent start, stop joins). `tag` identifies the process in the alarm and abort
// lines (rank + host). alarm_mb ≤ 0 disables the escalation alarm (a line each time VmRSS crosses
// another 20 GB step above alarm_mb); limit_mb ≤ 0 disables the abort (VmRSS ≥ limit → diagnosis on
// stderr, then the process exits immediately — no unwinding — so a memory runaway ends with a
// message naming rank, bond and phase instead of a silent cgroup OOM kill).
void rss_sampler_start(const std::string& tag, long alarm_mb, long limit_mb, int period_ms);
void rss_sampler_stop();
void rss_set_bond(int b); // current bond: alarm/abort lines + reset of the per-bond peak table

using RssPeaks = std::vector<std::pair<std::string, double>>; // (phase path, peak MB), descending
RssPeaks rss_phase_peaks_sweep();                             // since the last rss_reset
RssPeaks rss_phase_peaks_bond();                              // since the last rss_set_bond
// Per phase path since the last rss_reset: (path, wall seconds, process CPU seconds) from the sampler's intervals, the
// longest first. CPU / wall is the mean number of busy cores of the process in that phase.
using RssCpu = std::vector<std::tuple<std::string, double, double>>;
RssCpu rss_phase_cpu_sweep();

} // namespace compop
