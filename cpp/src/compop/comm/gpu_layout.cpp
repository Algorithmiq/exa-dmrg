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

#include "compop/comm/gpu_layout.hpp"

#include <unistd.h> // gethostname: the failing node in the device-selection error

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp" // gpu_available
#include "compop/comm/mpi.hpp"

namespace compop {

int local_gpu_device(int comm_size, int node_rank, int ndev) {
    if (comm_size <= 1)
        return -1;
    return (node_rank > 0 && ndev == 1) ? 0 : node_rank;
}

namespace {
std::string join(const std::vector<std::string>& parts) {
    std::string out;
    for (const std::string& p : parts)
        out += (out.empty() ? "" : "; ") + p;
    return out;
}
std::string fmt(const char* f, int a, int b, int c) {
    char buf[160];
    std::snprintf(buf, sizeof buf, f, a, b, c);
    return buf;
}
} // namespace

std::string gpu_layout_fault(const std::vector<GpuClaim>& node) {
    std::vector<std::string> over, dup, blind;
    for (const GpuClaim& p : node)
        if (p.ndev > 0 && p.device >= p.ndev)
            over.push_back(fmt("rank %d resolved gpu_device=%d with %d device(s) visible", p.rank, p.device, p.ndev));
    if (!over.empty())
        return join(over);
    std::vector<std::string> held;
    for (const GpuClaim& p : node)
        if (!p.bus.empty())
            held.push_back(p.bus);
    std::sort(held.begin(), held.end());
    for (std::size_t i = 0; i + 1 < held.size(); ++i) {
        if (held[i] != held[i + 1] || (i > 0 && held[i - 1] == held[i]))
            continue;
        std::string ranks;
        for (const GpuClaim& p : node)
            if (p.bus == held[i])
                ranks += (ranks.empty() ? "" : ", ") + std::to_string(p.rank);
        dup.push_back("GPU " + held[i] + " is held by ranks [" + ranks + "]");
    }
    if (!dup.empty())
        return join(dup);
    // A rank alone on its node shares with nobody, so an unnamed card is a fault only beside others.
    if (node.size() > 1)
        for (const GpuClaim& p : node)
            if (p.bus.empty())
                blind.push_back(fmt("rank %d could not name its card (gpu_device=%d, %d device(s) visible)",
                                    p.rank,
                                    p.device,
                                    p.ndev));
    return join(blind);
}

std::string gpu_layout_message(const std::string& fault, int nlocal) {
    const std::string what =
        fault.empty() ? std::string("another node in this launch shares a card — see the error raised there") : fault;
    return "one GPU per rank is required, and this launch does not provide it: " + what + ", with "
           + std::to_string(nlocal)
           + " rank(s) on this node.\n"
             "Several ranks on one card hang rather than merely run slowly.\n"
             "Launch one rank per GPU (-n <number of GPUs>), or set gpu_device explicitly if you really intend "
             "to share a card.";
}

int compop_gpu_setup(int device, bool gpu, bool collective) {
    const Comm& comm = compop_mpi();
    const bool all_ranks = collective && comm.size > 1;
    // No card on any rank (a build without the GPU backend, nodes without GPUs): nothing to select
    // or check, and the run takes the host path, as on one rank. Agreed by all ranks; a launch
    // where only some ranks lack a card goes on below. A run on the host still selects its card
    // when there is one: the decimation's eigensolver uses it (eigh_on_device).
    int any_gpu = gpu_available() ? 1 : 0;
    if (all_ranks)
        compop_allreduce_max(any_gpu);
    if (any_gpu == 0)
        return -1;
    const bool mpi_gpu = all_ranks && gpu;
    // A device left to the engine: one card per rank on each node, checked before it is selected.
    const bool chosen_here = device == kGpuDeviceAuto;
    if (chosen_here)
        device = compop_local_gpu_device();
    if (mpi_gpu)
        compop_check_one_gpu_per_rank(device, chosen_here);
    int no_device = 0;
    char msg[384] = "";
    if (device >= 0) {
        if (const char* err = gpu_set_device_error(device)) {
            // On a large allocation this is typically one broken node (driver, cgroup): name it.
            char host[128] = "?";
            gethostname(host, sizeof host);
            const char* pid = std::getenv("SLURM_PROCID");
            std::snprintf(msg,
                          sizeof msg,
                          "[compop] selecting GPU %d failed on host %s (SLURM_PROCID=%s): %s "
                          "(visible devices: %d)",
                          device,
                          host,
                          pid ? pid : "?",
                          err,
                          gpu_device_count());
            // A rank without its device would demote the whole run to the host executor (the GPU
            // path is an allreduce-min): stop instead, so the broken node is excluded.
            if (mpi_gpu)
                no_device = 1;
            else
                std::fprintf(stderr, "%s — using the default device\n", msg);
        }
    }
    if (all_ranks) {
        int any = no_device;
        compop_allreduce_max(any);
        if (any)
            throw std::runtime_error(no_device ? msg : "[compop] another rank could not select its CUDA device");
    }
    // A GPU the build doesn't run on fails at its first kernel: stop before, on every rank of a run.
    const char* unfit = gpu && gpu_available() ? gpu_capability_error() : nullptr;
    int any = unfit ? 1 : 0;
    if (all_ranks)
        compop_allreduce_max(any);
    if (any)
        throw std::runtime_error(unfit ? std::string("[compop] ") + unfit
                                       : "[compop] this build doesn't run on the GPU of another rank");
    return device;
}

} // namespace compop
