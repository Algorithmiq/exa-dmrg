#include "compop/memory/capacity.hpp"

#include <sys/statvfs.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "compop/comm/mpi.hpp"

namespace compop {

namespace {

std::string read_file(const std::string& path) {
    std::ifstream f(path);
    if (!f)
        return std::string();
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// A byte count; false for "max", an empty file or text that is not a number.
bool parse_bytes(const std::string& text, std::size_t* v) {
    const char* s = text.c_str();
    while (*s == ' ' || *s == '\t')
        ++s;
    char* end = nullptr;
    const unsigned long long n = std::strtoull(s, &end, 10);
    if (end == s)
        return false;
    *v = static_cast<std::size_t>(n);
    return true;
}

std::size_t mem_total_bytes(const std::string& root) {
    std::istringstream in(read_file(root + "/proc/meminfo"));
    std::string line;
    while (std::getline(in, line))
        if (line.rfind("MemTotal:", 0) == 0) {
            std::size_t kb = 0;
            if (parse_bytes(line.substr(9), &kb))
                return kb * 1024;
        }
    return 0;
}

// A cgroup path and its ancestors up to the root: "/a/b" → "/a/b", "/a", "".
std::vector<std::string> ancestors(std::string p) {
    while (!p.empty() && p.back() == '/')
        p.pop_back();
    std::vector<std::string> out;
    for (;;) {
        out.push_back(p);
        if (p.empty())
            break;
        const std::size_t s = p.rfind('/');
        p = (s == std::string::npos || s == 0) ? std::string() : p.substr(0, s);
    }
    return out;
}

// The smallest limit in `file` under `dir` along the ancestors of `path`.
void min_limit(const std::string& dir, const std::string& path, const char* file, std::size_t* best) {
    for (const std::string& a : ancestors(path)) {
        std::size_t v = 0;
        if (parse_bytes(read_file(dir + a + "/" + file), &v) && v > 0)
            *best = *best ? std::min(*best, v) : v;
    }
}

std::size_t env_bytes(const char* name) {
    const char* v = std::getenv(name);
    std::size_t n = 0;
    return v && parse_bytes(v, &n) ? n : 0;
}

std::size_t statvfs_free(const std::string& path) {
    std::string p = path.empty() ? std::string(".") : path;
    for (;;) {
        struct statvfs st;
        if (statvfs(p.c_str(), &st) == 0)
            return static_cast<std::size_t>(st.f_bavail) * static_cast<std::size_t>(st.f_frsize);
        const std::size_t s = p.find_last_of('/');
        if (s == std::string::npos) {
            if (p == ".")
                return 0;
            p = ".";
        }
        else if (s == 0) {
            if (p == "/")
                return 0;
            p = "/";
        }
        else {
            p = p.substr(0, s);
        }
    }
}

Capacity g_capacity;

} // namespace

std::size_t host_limit_bytes(const std::string& root) {
    std::size_t best = mem_total_bytes(root);
    std::istringstream in(read_file(root + "/proc/self/cgroup"));
    std::string line;
    while (std::getline(in, line)) {
        // hierarchy-id:controllers:path
        const std::size_t c1 = line.find(':');
        const std::size_t c2 = c1 == std::string::npos ? std::string::npos : line.find(':', c1 + 1);
        if (c2 == std::string::npos)
            continue;
        const std::string id = line.substr(0, c1), ctl = line.substr(c1 + 1, c2 - c1 - 1), path = line.substr(c2 + 1);
        if (id == "0" && ctl.empty()) { // v2: the unified hierarchy
            min_limit(root + "/sys/fs/cgroup", path, "memory.max", &best);
            continue;
        }
        std::istringstream cs(ctl);
        std::string c;
        while (std::getline(cs, c, ','))
            if (c == "memory") // v1: the memory controller's hierarchy
                min_limit(root + "/sys/fs/cgroup/memory", path, "memory.limit_in_bytes", &best);
    }
    return best;
}

std::size_t disk_free_bytes(const std::string& path, const CapacityProbe& probe) {
    if (probe.disk_free) {
        std::size_t v = 0;
        return probe.disk_free(path, &v) ? v : 0;
    }
    return statvfs_free(path);
}

Capacity capacity_local(const CapacityProbe& probe,
                        std::size_t device_total,
                        std::size_t device_free,
                        std::size_t device_booked) {
    Capacity c;
    c.device_total = device_total;
    c.device_free = device_free;
    const std::size_t used = device_total > device_free ? device_total - device_free : 0;
    c.device_overhead = used > device_booked ? used - device_booked : 0;
    const std::size_t share = static_cast<std::size_t>(std::max(1, probe.sharing));
    c.host = host_limit_bytes(probe.root) / share;
    c.disk = disk_free_bytes(probe.scratch, probe) / share;
    if (const std::size_t d = env_bytes("COMPOP_MEM_DEVICE_BYTES"); d && d < c.device_total) {
        c.device_total = d;
        c.device_free = d > used ? d - used : 0;
    }
    if (const std::size_t h = env_bytes("COMPOP_MEM_HOST_BYTES"))
        c.host = c.host ? std::min(c.host, h) : h;
    if (const std::size_t k = env_bytes("COMPOP_MEM_DISK_BYTES"))
        c.disk = c.disk ? std::min(c.disk, k) : k;
    return c;
}

Capacity capacity_reduce(const Capacity& local) {
    // Smallest capacities as the largest negated ones: one collective for all five figures.
    double v[5] = {-static_cast<double>(local.device_total),
                   -static_cast<double>(local.device_free),
                   static_cast<double>(local.device_overhead),
                   -static_cast<double>(local.host),
                   -static_cast<double>(local.disk)};
    compop_allreduce_max_doubles(v, 5);
    Capacity c;
    c.device_total = static_cast<std::size_t>(-v[0]);
    c.device_free = static_cast<std::size_t>(-v[1]);
    c.device_overhead = static_cast<std::size_t>(v[2]);
    c.host = static_cast<std::size_t>(-v[3]);
    c.disk = static_cast<std::size_t>(-v[4]);
    return c;
}

void mem_capacity_set(const Capacity& c) {
    g_capacity = c;
}

const Capacity& mem_capacity() {
    return g_capacity;
}

std::string mem_capacity_line(const Capacity& c) {
    const double gib = 1073741824.0;
    char buf[256];
    std::snprintf(buf,
                  sizeof buf,
                  "device %.2f GiB (free %.2f, overhead %.2f) · host %.2f GiB · disk %.1f GiB per rank",
                  c.device_total / gib,
                  c.device_free / gib,
                  c.device_overhead / gib,
                  c.host / gib,
                  c.disk / gib);
    return buf;
}

} // namespace compop
