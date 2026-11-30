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

#include "compop/memory/capacity.hpp"

#include <sys/stat.h>
#include <sys/statvfs.h>

#if defined(__linux__)
#include <sched.h>
#include <sys/vfs.h>
#elif defined(__APPLE__)
#include <sys/mount.h>
#include <sys/param.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

#include <algorithm>
#include <cstdint>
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

// A "Name: <kB> kB" field of a meminfo text (the system's or a NUMA node's "Node 0 Name: ..."), in
// bytes; false when absent.
bool meminfo_field(const std::string& text, const char* name, std::size_t* bytes) {
    std::istringstream in(text);
    std::string line;
    const std::string key = std::string(name) + ":";
    while (std::getline(in, line)) {
        const std::size_t at = line.find(key);
        if (at == std::string::npos || (at > 0 && line[at - 1] != ' '))
            continue;
        std::size_t kb = 0;
        if (!parse_bytes(line.substr(at + key.size()), &kb))
            return false;
        *bytes = kb * 1024;
        return true;
    }
    return false;
}

std::size_t mem_total_bytes(const std::string& root) {
    std::size_t v = 0;
    return meminfo_field(read_file(root + "/proc/meminfo"), "MemTotal", &v) ? v : 0;
}

// The CPUs of a list such as "0-3,8,10-11".
std::vector<int> parse_cpu_list(const std::string& text) {
    std::vector<int> out;
    std::istringstream in(text);
    std::string part;
    while (std::getline(in, part, ',')) {
        const std::size_t dash = part.find('-');
        char* end = nullptr;
        const long a = std::strtol(part.c_str(), &end, 10);
        if (end == part.c_str())
            continue;
        const long b = dash == std::string::npos ? a : std::strtol(part.c_str() + dash + 1, nullptr, 10);
        for (long c = a; c <= b; ++c)
            out.push_back(static_cast<int>(c));
    }
    return out;
}

// A NUMA node with CPUs: its id, CPUs, memory and the memory free on it.
struct NumaNode {
    int id = 0;
    std::vector<int> cpus;
    std::size_t total = 0, available = 0;
};

// The NUMA nodes with CPUs under <root>/sys/devices/system/node (empty when there are none).
std::vector<NumaNode> cpu_numa_nodes(const std::string& root) {
    std::vector<NumaNode> nodes;
    const std::string dir = root + "/sys/devices/system/node";
    std::istringstream online(read_file(dir + "/online"));
    std::string list;
    std::getline(online, list);
    std::vector<int> ids = parse_cpu_list(list);
    if (ids.empty()) // no "online" file: probe the node directories in order
        for (int i = 0; i < 1024; ++i)
            if (!read_file(dir + "/node" + std::to_string(i) + "/meminfo").empty())
                ids.push_back(i);
    for (int id : ids) {
        const std::string nd = dir + "/node" + std::to_string(id);
        NumaNode n;
        n.id = id;
        std::istringstream cl(read_file(nd + "/cpulist"));
        std::string cpus;
        std::getline(cl, cpus);
        n.cpus = parse_cpu_list(cpus);
        if (n.cpus.empty())
            continue; // memory only
        const std::string mi = read_file(nd + "/meminfo");
        std::size_t free_b = 0, file_b = 0;
        if (!meminfo_field(mi, "MemTotal", &n.total))
            continue;
        meminfo_field(mi, "MemFree", &free_b);
        meminfo_field(mi, "FilePages", &file_b);
        n.available = std::min(n.total, free_b + file_b);
        nodes.push_back(n);
    }
    return nodes;
}

// The CPUs this process may run on; empty where the system does not say.
std::vector<int> affinity_cpus() {
    std::vector<int> out;
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set))
                out.push_back(c);
#endif
    return out;
}

// The physical memory of a host without /proc (macOS); 0 elsewhere.
std::size_t sysctl_memsize() {
#if defined(__APPLE__)
    std::uint64_t v = 0;
    std::size_t len = sizeof v;
    if (sysctlbyname("hw.memsize", &v, &len, nullptr, 0) == 0)
        return static_cast<std::size_t>(v);
#endif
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

// `path` or its nearest existing ancestor ("" when none).
std::string existing_ancestor(const std::string& path) {
    std::string p = path.empty() ? std::string(".") : path;
    for (;;) {
        struct stat st;
        if (::stat(p.c_str(), &st) == 0)
            return p;
        const std::size_t s = p.find_last_of('/');
        if (s == std::string::npos) {
            if (p == ".")
                return std::string();
            p = ".";
        }
        else if (s == 0) {
            if (p == "/")
                return std::string();
            p = "/";
        }
        else {
            p = p.substr(0, s);
        }
    }
}

std::size_t statvfs_free(const std::string& path) {
    const std::string p = existing_ancestor(path);
    struct statvfs st;
    if (p.empty() || statvfs(p.c_str(), &st) != 0)
        return 0;
    return static_cast<std::size_t>(st.f_bavail) * static_cast<std::size_t>(st.f_frsize);
}

Capacity g_capacity;

} // namespace

std::size_t cgroup_limit_bytes(const std::string& root) {
    std::size_t best = 0;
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

std::size_t host_limit_bytes(const std::string& root) {
    std::size_t host = 0;
    for (const NumaNode& n : cpu_numa_nodes(root))
        host += n.total;
    if (host == 0)
        host = mem_total_bytes(root);
    if (host == 0 && root.empty())
        host = sysctl_memsize();
    const std::size_t cg = cgroup_limit_bytes(root);
    return cg && (host == 0 || cg < host) ? cg : host;
}

std::size_t disk_free_bytes(const std::string& path, const CapacityProbe& probe) {
    if (probe.disk_free) {
        std::size_t v = 0;
        return probe.disk_free(path, &v) ? v : 0;
    }
    return statvfs_free(path);
}

bool disk_shared_by_hosts(const std::string& path) {
    std::string p = existing_ancestor(path);
    if (p.empty())
        return false;
#if defined(__linux__)
    struct statfs st;
    if (statfs(p.c_str(), &st) != 0)
        return false;
    // NFS, SMB, CIFS, Lustre, Storage Scale (GPFS), BeeGFS, CephFS, PanFS, AFS
    static const unsigned long kShared[] = {0x6969UL,
                                            0x517BUL,
                                            0xFF534D42UL,
                                            0x0BD00BD0UL,
                                            0x47504653UL,
                                            0x19830326UL,
                                            0x00C36400UL,
                                            0xAAD7AAEAUL,
                                            0x5346414FUL};
    const unsigned long t = static_cast<unsigned long>(st.f_type) & 0xFFFFFFFFUL;
    for (unsigned long m : kShared)
        if (t == m)
            return true;
    return false;
#elif defined(__APPLE__)
    struct statfs st;
    if (statfs(p.c_str(), &st) != 0)
        return false;
    const std::string t = st.f_fstypename;
    return t == "nfs" || t == "smbfs" || t == "afpfs" || t == "webdav";
#else
    return false;
#endif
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
    c.unified = probe.unified;
    const std::size_t on_host = static_cast<std::size_t>(std::max(1, probe.sharing));
    // The NUMA nodes this rank runs on, and the ranks bound to any of them.
    const std::vector<NumaNode> nodes = cpu_numa_nodes(probe.root);
    std::vector<int> cpus = probe.cpus.empty() ? affinity_cpus() : probe.cpus;
    unsigned long long mask = 0;
    std::size_t mine = 0, avail = 0;
    for (const NumaNode& n : nodes) {
        const bool bound = cpus.empty() || std::any_of(n.cpus.begin(), n.cpus.end(), [&](int x) {
                               return std::find(cpus.begin(), cpus.end(), x) != cpus.end();
                           });
        if (!bound)
            continue;
        mask |= 1ULL << (n.id % 64);
        mine += n.total;
        avail += n.available;
    }
    const int numa_ranks = probe.numa_sharing ? probe.numa_sharing(mask ? mask : 1ULL) : probe.sharing;
    const std::size_t share = static_cast<std::size_t>(std::max(1, numa_ranks));
    if (mine) {
        c.host = mine / share;
        c.host_available = avail / share;
    }
    else {
        std::size_t total = mem_total_bytes(probe.root);
        if (total == 0 && probe.root.empty())
            total = sysctl_memsize();
        std::size_t free_b = 0;
        if (!meminfo_field(read_file(probe.root + "/proc/meminfo"), "MemAvailable", &free_b))
            free_b = total;
        c.host = total / on_host;
        c.host_available = free_b / on_host;
    }
    if (const std::size_t cg = cgroup_limit_bytes(probe.root)) {
        c.host = c.host ? std::min(c.host, cg / on_host) : cg / on_host;
        c.host_available = std::min(c.host_available, c.host);
    }
    const bool shared = probe.disk_shared ? probe.disk_shared(probe.scratch) : disk_shared_by_hosts(probe.scratch);
    c.disk = disk_free_bytes(probe.scratch, probe)
             / static_cast<std::size_t>(std::max(1, shared ? probe.ranks : probe.sharing));
    if (const std::size_t d = env_bytes("COMPOP_MEM_DEVICE_BYTES"); d && d < c.device_total) {
        c.device_total = d;
        c.device_free = d > used ? d - used : 0;
    }
    if (const std::size_t h = env_bytes("COMPOP_MEM_HOST_BYTES")) {
        c.host = c.host ? std::min(c.host, h) : h;
        c.host_available = std::min(c.host_available ? c.host_available : h, c.host);
    }
    if (const std::size_t k = env_bytes("COMPOP_MEM_DISK_BYTES"))
        c.disk = c.disk ? std::min(c.disk, k) : k;
    return c;
}

Capacity capacity_reduce(const Capacity& local) {
    // Smallest capacities as the largest negated ones: one collective for all figures.
    double v[7] = {-static_cast<double>(local.device_total),
                   -static_cast<double>(local.device_free),
                   static_cast<double>(local.device_overhead),
                   -static_cast<double>(local.host),
                   -static_cast<double>(local.host_available),
                   -static_cast<double>(local.disk),
                   local.unified ? 1.0 : 0.0};
    compop_allreduce_max_doubles(v, 7);
    Capacity c;
    c.device_total = static_cast<std::size_t>(-v[0]);
    c.device_free = static_cast<std::size_t>(-v[1]);
    c.device_overhead = static_cast<std::size_t>(v[2]);
    c.host = static_cast<std::size_t>(-v[3]);
    c.host_available = static_cast<std::size_t>(-v[4]);
    c.disk = static_cast<std::size_t>(-v[5]);
    c.unified = v[6] > 0.0;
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
    char buf[320];
    std::snprintf(buf,
                  sizeof buf,
                  "device %.2f GiB (free %.2f, overhead %.2f) · host %.2f GiB (free %.2f)%s · disk %.1f GiB per rank",
                  c.device_total / gib,
                  c.device_free / gib,
                  c.device_overhead / gib,
                  c.host / gib,
                  c.host_available / gib,
                  c.unified ? " shared with the device" : "",
                  c.disk / gib);
    return buf;
}

std::string mem_capacity_warning(const Capacity& c) {
    if (c.host == 0 || c.host_available * 2 >= c.host)
        return std::string();
    const double gib = 1073741824.0;
    char buf[256];
    std::snprintf(buf,
                  sizeof buf,
                  "host memory free at the start (%.1f GiB per rank) is less than half of the share the run "
                  "plans with (%.1f GiB); other processes may hold the rest",
                  c.host_available / gib,
                  c.host / gib);
    return buf;
}

} // namespace compop
