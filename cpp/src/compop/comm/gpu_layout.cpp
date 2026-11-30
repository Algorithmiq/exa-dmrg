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

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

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

} // namespace compop
