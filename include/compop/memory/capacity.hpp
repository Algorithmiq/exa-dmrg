#pragma once

#include <cstddef>
#include <functional>
#include <string>

// The memory a run may use on each rank, measured once per run: the device, this rank's share of
// the host memory limit and of the scratch file system. Every rank holds the smallest figures of
// all ranks (the largest overhead).

namespace compop {

struct Capacity {
    std::size_t device_total = 0;    // device memory
    std::size_t device_free = 0;     // free device memory when measured (the baseline)
    std::size_t device_overhead = 0; // device memory in use that the ledger does not book
    std::size_t host = 0;            // host memory this rank may use
    std::size_t disk = 0;            // scratch space this rank may use
};

// Where the host and disk figures come from. A test points `root` at a tree that stands in for the
// system's /proc and /sys and replaces the free-space query.
struct CapacityProbe {
    std::string root;    // prefix of /proc and /sys ("" = the running system)
    std::string scratch; // the scratch directory (its nearest existing ancestor is queried)
    int sharing = 1;     // ranks sharing the host and the scratch file system
    // Free bytes of the file system holding a path, false when it cannot be queried; empty = statvfs.
    std::function<bool(const std::string&, std::size_t*)> disk_free;
};

// The smallest of MemTotal and the cgroup memory limits on the process's path: the v2 memory.max of
// its cgroup and every ancestor, or the v1 memory.limit_in_bytes of its memory cgroup and every
// ancestor. 0 when nothing can be read.
std::size_t host_limit_bytes(const std::string& root);
// Free bytes for an unprivileged user on the file system of `path` or its nearest existing
// ancestor; 0 when nothing can be queried.
std::size_t disk_free_bytes(const std::string& path, const CapacityProbe& probe);

// This rank's figures: host and disk divided among the sharing ranks; the device figures as given
// (zeros without a device). COMPOP_MEM_DEVICE_BYTES, COMPOP_MEM_HOST_BYTES and COMPOP_MEM_DISK_BYTES
// shrink the device, the host share and the disk share to at most the given bytes.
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

} // namespace compop
