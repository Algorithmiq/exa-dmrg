// Memory capacities from a stand-in system tree: MemTotal, the cgroup v2 memory.max and v1
// memory.limit_in_bytes along the process's cgroup path, the scratch free space through a stub,
// the share per rank and the test knobs that shrink them.
//
// Usage: test_mem_capacity   (no args)

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include "compop/memory/capacity.hpp"
#include "test_util.hpp"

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

void cgroup_v2(const fs::path& base) {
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

void cgroup_v1(const fs::path& base) {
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

void nothing_readable(const fs::path& base) {
    const fs::path r = fresh(base, "none");
    CHECK(host_limit_bytes(r.string()) == 0);
}

void local_and_knobs(const fs::path& base) {
    const fs::path r = fresh(base, "local");
    put(r / "proc/meminfo", "MemTotal:       419430400 kB\n"); // 400 GiB
    put(r / "proc/self/cgroup", "0::/job\n");
    put(r / "sys/fs/cgroup/job/memory.max", std::to_string(320 * GiB) + "\n");
    CapacityProbe probe;
    probe.root = r.string();
    probe.scratch = "/scratch/run";
    probe.sharing = 4;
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
    CHECK(c.device_total == 0 && c.device_free == 0 && c.device_overhead == 0);
    // one rank: the reduction keeps the figures
    const Capacity red = capacity_reduce(capacity_local(probe, 96 * GiB, 90 * GiB, 2 * GiB));
    CHECK(red.device_total == 96 * GiB && red.device_free == 90 * GiB && red.device_overhead == 4 * GiB);
    CHECK(red.host == 80 * GiB && red.disk == 250 * GiB);
    // the free space of an existing directory through statvfs
    CapacityProbe real;
    CHECK(disk_free_bytes(base.string(), real) > 0);
    CHECK(disk_free_bytes((base / "no/such/dir").string(), real) > 0); // its nearest existing ancestor
}

} // namespace

int main() {
    const fs::path base = fs::temp_directory_path() / ("compop_mem_capacity_" + std::to_string(::getpid()));
    fs::create_directories(base);
    cgroup_v2(base);
    cgroup_v1(base);
    nothing_readable(base);
    local_and_knobs(base);
    fs::remove_all(base);
    return dmrg_test::summary();
}
