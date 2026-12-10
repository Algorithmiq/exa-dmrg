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

// Memory capacities from a stand-in system tree: MemTotal or the NUMA nodes with CPUs, the cgroup
// v2 memory.max and v1 memory.limit_in_bytes along the process's cgroup path, the scratch free
// space through a stub, the share per rank (by host, by NUMA binding, by a shared file system) and
// the test knobs that shrink them.

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "compop/memory/capacity.hpp"

using namespace compop;
namespace fs = std::filesystem;

namespace {

constexpr std::size_t GiB = std::size_t{1} << 30;

void put(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << text;
}

fs::path fresh(const fs::path& base, const char* name) {
    const fs::path d = base / name;
    fs::remove_all(d);
    fs::create_directories(d);
    return d;
}

// A directory of the process for the stand-in trees, removed at the end of the case.
struct Scratch {
    const fs::path base = fs::temp_directory_path() / ("compop_mem_capacity_" + std::to_string(::getpid()));
    Scratch() { fs::create_directories(base); }
    ~Scratch() { fs::remove_all(base); }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
};

} // namespace

TEST_CASE("the cgroup v2 memory.max along the process's path limits the host") {
    const Scratch scratch;
    const fs::path& base = scratch.base;
    const fs::path r = fresh(base, "v2");
    put(r / "proc/meminfo", "MemTotal:       524288000 kB\nMemFree:        1000 kB\n"); // 500 GiB
    put(r / "proc/self/cgroup", "0::/system.slice/job_7/step_0/user/task_0\n");
    put(r / "sys/fs/cgroup/memory.max", "max\n");
    put(r / "sys/fs/cgroup/system.slice/memory.max", "max\n");
    put(r / "sys/fs/cgroup/system.slice/job_7/memory.max", std::to_string(200 * GiB) + "\n");
    put(r / "sys/fs/cgroup/system.slice/job_7/step_0/memory.max", std::to_string(300 * GiB) + "\n");
    // task_0 and user have no memory.max: the walk passes over them
    CHECK(host_limit_bytes(r.string()) == 200 * GiB);
    // no cgroup limit: MemTotal
    put(r / "sys/fs/cgroup/system.slice/job_7/memory.max", "max\n");
    CHECK(host_limit_bytes(r.string()) == 300 * GiB);
    fs::remove(r / "sys/fs/cgroup/system.slice/job_7/step_0/memory.max");
    CHECK(host_limit_bytes(r.string()) == 500 * GiB);
    // the cgroup root itself ("0::/") limits a container
    put(r / "proc/self/cgroup", "0::/\n");
    put(r / "sys/fs/cgroup/memory.max", std::to_string(64 * GiB) + "\n");
    CHECK(host_limit_bytes(r.string()) == 64 * GiB);
}

TEST_CASE("the cgroup v1 limit of the memory controller limits the host") {
    const Scratch scratch;
    const fs::path& base = scratch.base;
    const fs::path r = fresh(base, "v1");
    put(r / "proc/meminfo", "MemTotal:       104857600 kB\n"); // 100 GiB
    put(r / "proc/self/cgroup",
        "12:cpuset:/slurm/uid_1/job_9\n"
        "11:memory:/slurm/uid_1/job_9/step_batch\n"
        "1:name=systemd:/user.slice\n");
    put(r / "sys/fs/cgroup/memory/memory.limit_in_bytes", "9223372036854771712\n"); // unlimited
    put(r / "sys/fs/cgroup/memory/slurm/uid_1/job_9/memory.limit_in_bytes", std::to_string(48 * GiB) + "\n");
    put(r / "sys/fs/cgroup/memory/slurm/uid_1/job_9/step_batch/memory.limit_in_bytes", "9223372036854771712\n");
    // a limit outside the memory controller's hierarchy is not read
    put(r / "sys/fs/cgroup/memory.limit_in_bytes", std::to_string(GiB) + "\n");
    CHECK(host_limit_bytes(r.string()) == 48 * GiB);
    // a controller list naming memory among others
    put(r / "proc/self/cgroup", "4:cpu,memory:/slurm/uid_1/job_9\n");
    CHECK(host_limit_bytes(r.string()) == 48 * GiB);
}

TEST_CASE("a tree with nothing readable gives no host limit") {
    const Scratch scratch;
    const fs::path& base = scratch.base;
    const fs::path r = fresh(base, "none");
    CHECK(host_limit_bytes(r.string()) == 0);
}

TEST_CASE("the local capacity reads the probe and the knobs only shrink it") {
    const Scratch scratch;
    const fs::path& base = scratch.base;
    const fs::path r = fresh(base, "local");
    put(r / "proc/meminfo", "MemTotal:       419430400 kB\n"); // 400 GiB
    put(r / "proc/self/cgroup", "0::/job\n");
    put(r / "sys/fs/cgroup/job/memory.max", std::to_string(320 * GiB) + "\n");
    CapacityProbe probe;
    probe.root = r.string();
    probe.scratch = "/scratch/run";
    probe.sharing = 4;
    probe.disk_shared = [](const std::string&) { return false; };
    std::string asked;
    probe.disk_free = [&asked](const std::string& path, std::size_t* v) {
        asked = path;
        *v = 1000 * GiB;
        return true;
    };
    unsetenv("COMPOP_MEM_DEVICE_BYTES");
    unsetenv("COMPOP_MEM_HOST_BYTES");
    unsetenv("COMPOP_MEM_DISK_BYTES");
    // 96 GiB device, 90 free, 2 booked: 4 GiB the ledger does not book
    Capacity c = capacity_local(probe, 96 * GiB, 90 * GiB, 2 * GiB);
    CHECK(asked == "/scratch/run");
    CHECK(c.device_total == 96 * GiB);
    CHECK(c.device_free == 90 * GiB);
    CHECK(c.device_overhead == 4 * GiB);
    CHECK(c.host == 80 * GiB);
    CHECK(c.disk == 250 * GiB);
    // the knobs shrink: the device keeps what is in use, host and disk take the smaller
    setenv("COMPOP_MEM_DEVICE_BYTES", std::to_string(40 * GiB).c_str(), 1);
    setenv("COMPOP_MEM_HOST_BYTES", std::to_string(10 * GiB).c_str(), 1);
    setenv("COMPOP_MEM_DISK_BYTES", std::to_string(5 * GiB).c_str(), 1);
    c = capacity_local(probe, 96 * GiB, 90 * GiB, 2 * GiB);
    CHECK(c.device_total == 40 * GiB);
    CHECK(c.device_free == 34 * GiB);
    CHECK(c.host == 10 * GiB);
    CHECK(c.disk == 5 * GiB);
    // a knob larger than the measurement does not grow it
    setenv("COMPOP_MEM_DEVICE_BYTES", std::to_string(200 * GiB).c_str(), 1);
    setenv("COMPOP_MEM_HOST_BYTES", std::to_string(1000 * GiB).c_str(), 1);
    c = capacity_local(probe, 96 * GiB, 90 * GiB, 2 * GiB);
    CHECK(c.device_total == 96 * GiB);
    CHECK(c.host == 80 * GiB);
    unsetenv("COMPOP_MEM_DEVICE_BYTES");
    unsetenv("COMPOP_MEM_HOST_BYTES");
    unsetenv("COMPOP_MEM_DISK_BYTES");
    // no device
    c = capacity_local(probe, 0, 0, 0);
    CHECK(c.device_total == 0);
    CHECK(c.device_free == 0);
    CHECK(c.device_overhead == 0);
    // one rank: the reduction keeps the figures
    const Capacity red = capacity_reduce(capacity_local(probe, 96 * GiB, 90 * GiB, 2 * GiB));
    CHECK(red.device_total == 96 * GiB);
    CHECK(red.device_free == 90 * GiB);
    CHECK(red.device_overhead == 4 * GiB);
    CHECK(red.host == 80 * GiB);
    CHECK(red.disk == 250 * GiB);
}

TEST_CASE("the free space of a directory comes from statvfs") {
    const Scratch scratch;
    const fs::path& base = scratch.base;
    CapacityProbe real;
    CHECK(disk_free_bytes(base.string(), real) > 0);
    CHECK(disk_free_bytes((base / "no/such/dir").string(), real) > 0); // its nearest existing ancestor
}

// Two NUMA nodes with CPUs and one memory-only node (a coherent device's memory).
TEST_CASE("the NUMA nodes with CPUs share the host among the ranks bound to them") {
    const Scratch scratch;
    const fs::path& base = scratch.base;
    const fs::path r = fresh(base, "numa");
    put(r / "proc/meminfo", "MemTotal:       314572800 kB\nMemAvailable:   314572800 kB\n"); // 300 GiB
    put(r / "proc/self/cgroup", "0::/job\n");
    const fs::path n = r / "sys/devices/system/node";
    put(n / "online", "0-2\n");
    put(n / "node0/cpulist", "0-3\n");
    put(n / "node0/meminfo",
        "Node 0 MemTotal:       104857600 kB\nNode 0 MemFree:         20971520 kB\nNode 0 FilePages:       10485760 "
        "kB\n");
    put(n / "node1/cpulist", "4-7\n");
    put(n / "node1/meminfo",
        "Node 1 MemTotal:       104857600 kB\nNode 1 MemFree:        104857600 kB\nNode 1 FilePages:              0 "
        "kB\n");
    put(n / "node2/cpulist", "\n");
    put(n / "node2/meminfo", "Node 2 MemTotal:       104857600 kB\nNode 2 MemFree:        104857600 kB\n");
    CHECK(host_limit_bytes(r.string()) == 200 * GiB); // the memory-only node does not count
    unsetenv("COMPOP_MEM_HOST_BYTES");
    CapacityProbe probe;
    probe.root = r.string();
    probe.scratch = "/scratch/run";
    probe.sharing = 4;
    probe.ranks = 16;
    probe.disk_free = [](const std::string&, std::size_t* v) {
        *v = 1600 * GiB;
        return true;
    };
    probe.disk_shared = [](const std::string&) { return true; };
    unsigned long long seen = 0;
    probe.numa_sharing = [&seen](unsigned long long mask) {
        seen = mask;
        return mask == 1ULL ? 2 : 4;
    };
    // unbound: both nodes, shared by the 4 ranks of the host
    probe.cpus = {0, 1, 2, 3, 4, 5, 6, 7};
    Capacity c = capacity_local(probe, 0, 0, 0);
    CHECK(seen == 3ULL);
    CHECK(c.host == 50 * GiB);
    CHECK(c.host_available == (30 + 100) * GiB / 4);
    CHECK(c.disk == 100 * GiB); // a shared file system: all 16 ranks
    // bound to node 0, shared with one other rank
    probe.cpus = {1, 2};
    c = capacity_local(probe, 0, 0, 0);
    CHECK(seen == 1ULL);
    CHECK(c.host == 50 * GiB);
    CHECK(c.host_available == 15 * GiB);
    CHECK(!mem_capacity_warning(c).empty()); // 15 of 50 GiB free
    // a cgroup limit for the host's ranks caps the share
    put(r / "sys/fs/cgroup/job/memory.max", std::to_string(80 * GiB) + "\n");
    c = capacity_local(probe, 0, 0, 0);
    CHECK(c.host == 20 * GiB);
    CHECK(c.host_available == 15 * GiB);
    CHECK(mem_capacity_warning(c).empty());
    // a local file system: the ranks of the host
    probe.disk_shared = [](const std::string&) { return false; };
    c = capacity_local(probe, 0, 0, 0);
    CHECK(c.disk == 400 * GiB);
    // the device reports shared memory
    probe.unified = true;
    CHECK(capacity_local(probe, 0, 0, 0).unified);
}
