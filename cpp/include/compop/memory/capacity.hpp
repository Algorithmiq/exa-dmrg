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

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

// The memory a run may use on each rank, measured once per run: the device, this rank's share of
// the host memory limit and of the scratch file system. Every rank holds the smallest figures of
// all ranks (the largest overhead).
//
// Host memory is the memory of the NUMA nodes that have CPUs (memory-only nodes such as a coherent
// GPU's memory, CXL or persistent memory do not count; MemTotal without NUMA information, hw.memsize
// on macOS), at most the cgroup limit. A rank bound to some of the NUMA nodes shares their memory
// with the ranks bound to them; an unbound rank shares the host's with the ranks on the host. A
// scratch file system that all hosts mount is shared by all ranks, a local one by the ranks on the
// host.

namespace compop {

struct Capacity {
    std::size_t device_total = 0;    // device memory
    std::size_t device_free = 0;     // free device memory when measured (the baseline)
    std::size_t device_overhead = 0; // device memory in use that the ledger does not book
    std::size_t host = 0;            // host memory this rank may use (pinned memory included)
    std::size_t host_available = 0;  // this rank's share of the host memory free when measured
    std::size_t disk = 0;            // scratch space this rank may use
    bool unified = false;            // the device and the host draw on one pool: `host`
};

// Where the host and disk figures come from. A test points `root` at a tree that stands in for the
// system's /proc and /sys and replaces the queries that need the running system.
struct CapacityProbe {
    std::string root;     // prefix of /proc and /sys ("" = the running system)
    std::string scratch;  // the scratch directory (its nearest existing ancestor is queried)
    int sharing = 1;      // ranks on this host
    int ranks = 1;        // ranks of the run
    bool unified = false; // the device reports memory it shares with the host
    // The CPUs this rank may run on (empty: its affinity; every CPU where there is none).
    std::vector<int> cpus;
    // The ranks on this host bound to a NUMA node of the mask (bit i: node i mod 64) that this rank
    // is bound to; empty = `sharing`. Collective when set: every rank calls it.
    std::function<int(unsigned long long)> numa_sharing;
    // Free bytes of the file system holding a path, false when it cannot be queried; empty = statvfs.
    std::function<bool(const std::string&, std::size_t*)> disk_free;
    // Whether the file system holding a path is mounted by every host; empty = from its type.
    std::function<bool(const std::string&)> disk_shared;
};

// The host's memory: the NUMA nodes with CPUs, or MemTotal, at most the smallest cgroup limit on
// the process's path (the v2 memory.max of its cgroup and every ancestor, or the v1
// memory.limit_in_bytes of its memory cgroup and every ancestor). 0 when nothing can be read.
std::size_t host_limit_bytes(const std::string& root);
// The smallest cgroup memory limit on the process's path, 0 for none.
std::size_t cgroup_limit_bytes(const std::string& root);
// Free bytes for an unprivileged user on the file system of `path` or its nearest existing
// ancestor; 0 when nothing can be queried.
std::size_t disk_free_bytes(const std::string& path, const CapacityProbe& probe);
// Whether a network or parallel file system holds `path` or its nearest existing ancestor.
bool disk_shared_by_hosts(const std::string& path);

// This rank's figures: the host and disk shares and the device figures as given (zeros without a
// device). COMPOP_MEM_DEVICE_BYTES, COMPOP_MEM_HOST_BYTES and COMPOP_MEM_DISK_BYTES shrink the
// device, the host share and the disk share to at most the given bytes.
Capacity capacity_local(const CapacityProbe& probe,
                        std::size_t device_total,
                        std::size_t device_free,
                        std::size_t device_booked);
// The smallest figures over the ranks and the largest overhead (one collective above one rank).
Capacity capacity_reduce(const Capacity& local);

// The run's capacities: set once per run, read by the planner.
void mem_capacity_set(const Capacity& c);
const Capacity& mem_capacity();
// "[mem-capacity] device ... · host ... · disk ..." in GiB.
std::string mem_capacity_line(const Capacity& c);
// A warning when the host memory free at the start is less than half of the share, else "".
std::string mem_capacity_warning(const Capacity& c);

} // namespace compop
