#pragma once

#include <functional>
#include <string>

// Host resident-memory peak attribution. VmHWM (the kernel's monotonic high-water mark) gives the peak
// VALUE, but not WHICH sub-phase drives it. rss_mark() samples the CURRENT VmRSS at labelled points and
// records where the high-water occurs — so the [MEMTOT]/[RSS] report can pin the transient that scales the
// host RAM at high M (the coarse per-phase sampling missed it: peak-RSS < VmHWM means the true peak is
// between the sampled points, e.g. mid-apply_bs where fh + the O(nterm) matvec plan descriptors coexist).
// Shared so both the sweep (dmrg_qops) and the matvec (comp apply_bs) can mark. Profiling-only; the /proc
// read is cheap (a few per bond).
namespace dmrg {

double rss_vmrss_mb();  // current VmRSS in MB (0 if /proc unavailable)
double rss_vmhwm_mb();  // peak VmRSS (VmHWM) in MB — kernel high-water, monotonic (0 if unavailable)

// Sample VmRSS now; if it is a new high-water, record `label`/`bond` (and snapshot the accounted resident
// operators, if a snapshot fn is set) so the report can attribute the peak. No-op for the value tracking
// beyond the max.
void rss_mark(const char* label, int bond);

void rss_reset();  // reset the tracked peak (call per sweep)
void rss_set_ops_snapshot(std::function<double()> f);  // resident-operator sum reporter (for ops-at-peak)
void rss_set_detail_snapshot(std::function<std::string()> f);  // resident-block composition reporter (AT peak)

double rss_peak_mb();        // tracked peak VmRSS
const char* rss_peak_label();
int rss_peak_bond();
double rss_peak_ops_mb();      // accounted resident operators AT the peak (snapshotted there)
double rss_peak_inuse_mb();    // glibc in-use bytes AT the peak (live working set); 0 without glibc
double rss_peak_retained_mb(); // glibc freed-but-retained bytes AT the peak (reclaimable); 0 without glibc
const char* rss_peak_detail(); // resident-block composition captured AT the peak (empty if no reporter set)

}  // namespace dmrg
