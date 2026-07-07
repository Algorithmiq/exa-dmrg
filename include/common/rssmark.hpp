#pragma once

// Host resident-memory peak tracking. VmHWM (the kernel's monotonic high-water mark) gives the
// process-lifetime peak; rss_mark() samples the CURRENT VmRSS at interesting points and tracks a
// RESETTABLE peak over them, so the per-sweep memory summary can report a sweep-local peak
// (rss_reset per sweep) next to the monotonic VmHWM. Profiling-only; the /proc read is cheap
// (a few per bond). Shared so both the sweep driver (dmrg_qops) and the matvec plan build
// (comp_plan) can mark.
namespace dmrg {

double rss_vmrss_mb();  // current VmRSS in MB (0 if /proc unavailable)
double rss_vmhwm_mb();  // peak VmRSS (VmHWM) in MB — kernel high-water, monotonic (0 if unavailable)

void rss_mark();     // sample VmRSS now and fold it into the tracked peak
void rss_reset();    // reset the tracked peak (call per sweep)
double rss_peak_mb();  // tracked peak VmRSS since the last rss_reset

}  // namespace dmrg
