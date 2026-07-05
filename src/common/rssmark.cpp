#include "common/rssmark.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#if defined(__GLIBC__)
#include <malloc.h>  // mallinfo2: capture arena composition (in-use vs freed-but-retained) AT the RSS peak
#endif

namespace dmrg {
namespace {
double read_proc_kb(const char* key) {  // key e.g. "VmRSS:" / "VmHWM:"; returns MB, 0 if unavailable
    std::ifstream f("/proc/self/status");
    std::string line;
    const std::size_t klen = std::string(key).size();
    while (std::getline(f, line)) {
        if (line.rfind(key, 0) == 0) {
            long kb = 0;
            std::sscanf(line.c_str() + klen, "%ld", &kb);
            return kb / 1024.0;
        }
    }
    return 0.0;
}

double g_peak_mb = 0.0;
const char* g_peak_label = "?";
int g_peak_bond = -1;
double g_peak_ops_mb = 0.0;
double g_peak_inuse_mb = 0.0;     // glibc in-use bytes AT the peak (live working set)
double g_peak_retained_mb = 0.0;  // glibc freed-but-held bytes AT the peak (reclaimable via trim/mallopt)
std::function<double()> g_ops_snapshot;
std::function<std::string()> g_detail_snapshot;
std::string g_peak_detail;  // resident-block composition string captured AT the peak
}  // namespace

double rss_vmrss_mb() { return read_proc_kb("VmRSS:"); }
double rss_vmhwm_mb() { return read_proc_kb("VmHWM:"); }

void rss_mark(const char* label, int bond) {
    const double r = rss_vmrss_mb();
    if (r > g_peak_mb) {
        g_peak_mb = r;
        g_peak_label = label;
        g_peak_bond = bond;
        if (g_ops_snapshot) g_peak_ops_mb = g_ops_snapshot();  // accounted operators AT this new peak
        if (g_detail_snapshot) g_peak_detail = g_detail_snapshot();  // resident-block composition AT this peak
#if defined(__GLIBC__)
        const struct mallinfo2 mi = mallinfo2();  // arena split AT the peak: live vs reclaimable retention
        g_peak_inuse_mb = mi.uordblks / 1048576.0;
        g_peak_retained_mb = mi.fordblks / 1048576.0;
#endif
    }
}

void rss_reset() {
    g_peak_mb = 0.0;
    g_peak_label = "?";
    g_peak_bond = -1;
    g_peak_ops_mb = 0.0;
    g_peak_inuse_mb = 0.0;
    g_peak_retained_mb = 0.0;
    g_peak_detail.clear();
}
void rss_set_ops_snapshot(std::function<double()> f) { g_ops_snapshot = std::move(f); }
void rss_set_detail_snapshot(std::function<std::string()> f) { g_detail_snapshot = std::move(f); }
const char* rss_peak_detail() { return g_peak_detail.c_str(); }

double rss_peak_mb() { return g_peak_mb; }
const char* rss_peak_label() { return g_peak_label; }
int rss_peak_bond() { return g_peak_bond; }
double rss_peak_ops_mb() { return g_peak_ops_mb; }
double rss_peak_inuse_mb() { return g_peak_inuse_mb; }
double rss_peak_retained_mb() { return g_peak_retained_mb; }

}  // namespace dmrg
