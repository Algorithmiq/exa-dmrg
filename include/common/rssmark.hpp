#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

// Host resident-memory tracking.
//
// VmRSS / VmHWM readers give the kernel's current and lifetime-peak resident size. On top of them a
// PHASE-ATTRIBUTED PEAK SAMPLER: a background thread reads VmRSS at a fixed period and credits every
// sample to the host-memory phase the sampled thread is in at that moment — a stack of names pushed
// by RssPhase (the sweep driver's top-level phases) and CProfScope (the construction sub-phases).
// Peaks are kept per phase PATH ("grow>fap_unpack"), per bond and per sweep. A transient that lives
// entirely INSIDE a phase — between any two points a caller could sample by hand — therefore still
// shows up under its phase name; with the sweep summary's max-over-ranks table this is what
// localizes a host-memory peak on a many-rank run. The same thread drives the escalation alarm and
// the RSS-limit abort, so both see within-phase growth as well.
namespace dmrg {

double rss_vmrss_mb();  // current VmRSS in MB (0 if /proc unavailable)
double rss_vmhwm_mb();  // peak VmRSS (VmHWM) in MB — kernel high-water, monotonic (0 if unavailable)

void rss_mark();       // fold the current VmRSS into the sweep peak (the sampler does this too)
void rss_reset();      // per sweep: reset the sweep peak and the per-phase sweep table
double rss_peak_mb();  // peak VmRSS since the last rss_reset (marks + samples)

// Phase stack. Thread-local: the sampler reads the stack of the thread that called
// rss_sampler_start (the sweep driver's thread); other threads' pushes are inert.
void rss_phase_push(const char* name);  // `name` must outlive the phase (string literals)
void rss_phase_pop();
void rss_phase_clear();  // run entry: drop stale entries left by an exception unwinding past a push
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
void rss_set_bond(int b);  // current bond: alarm/abort lines + reset of the per-bond peak table

using RssPeaks = std::vector<std::pair<std::string, double>>;  // (phase path, peak MB), descending
RssPeaks rss_phase_peaks_sweep();  // since the last rss_reset
RssPeaks rss_phase_peaks_bond();   // since the last rss_set_bond

// glibc arena figures, in MB. mallinfo2 needs glibc >= 2.33; older glibc falls back to mallinfo,
// whose fields are int and wrap above 2 GB. These are debug prints, so a wrapped figure beats not
// building — RHEL8 is glibc 2.28. All zero where neither exists.
struct HeapInfo {
    double arena;     // sbrk heap
    double mmap;      // hblkhd: big blocks mmap'd outside the arenas
    double in_use;    // uordblks: live malloc bytes
    double retained;  // fordblks: freed but kept in the arenas (what malloc_trim could not return)
};
HeapInfo heap_info();
void heap_line(char* buf, std::size_t n);  // "use=…MB ret=…MB mmap=…MB"

}  // namespace dmrg
