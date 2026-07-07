#include "common/rssmark.hpp"

#include <cstdio>
#include <fstream>
#include <string>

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
}  // namespace

double rss_vmrss_mb() { return read_proc_kb("VmRSS:"); }
double rss_vmhwm_mb() { return read_proc_kb("VmHWM:"); }

void rss_mark() {
    const double r = rss_vmrss_mb();
    if (r > g_peak_mb) g_peak_mb = r;
}

void rss_reset() { g_peak_mb = 0.0; }

double rss_peak_mb() { return g_peak_mb; }

}  // namespace dmrg
