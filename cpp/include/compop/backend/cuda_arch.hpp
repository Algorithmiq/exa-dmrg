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

#include <string_view>

namespace compop {

// The code a build has for a GPU: none, only PTX (which the driver compiles), machine code, or
// Unknown when its list has an entry the check doesn't read, which turns the check off.
enum class ArchCoverage { None, Ptx, Machine, Unknown };

// The code a CMake list of CUDA architectures ("75-real;80-real;90") has for a GPU of compute
// capability major.minor.
//
// NN-real is machine code (SASS), which runs on the same major with a minor at least NN's;
// NN-virtual is PTX, which the driver compiles for any GPU at least NN; NN is both. An `a` entry
// (90a) is for NN only, an `f` entry (100f) for the same major from NN's minor up.
inline ArchCoverage architectures_cover(std::string_view list, int major, int minor) {
    const int capability = 10 * major + minor;
    bool machine = false, ptx_runs = false;
    while (!list.empty()) {
        const auto end = list.find(';');
        std::string_view entry = list.substr(0, end);
        list = end == std::string_view::npos ? std::string_view{} : list.substr(end + 1);
        if (entry.empty())
            continue;
        bool sass = true, ptx = true;
        if (entry.ends_with("-real")) {
            ptx = false;
            entry.remove_suffix(5);
        }
        else if (entry.ends_with("-virtual")) {
            sass = false;
            entry.remove_suffix(8);
        }
        char variant = '\0';
        if (!entry.empty() && (entry.back() == 'a' || entry.back() == 'f')) {
            variant = entry.back();
            entry.remove_suffix(1);
        }
        if (entry.size() < 2 || entry.size() > 3)
            return ArchCoverage::Unknown;
        int arch = 0;
        for (const char c : entry) {
            if (c < '0' || c > '9')
                return ArchCoverage::Unknown;
            arch = 10 * arch + (c - '0');
        }
        const bool same_major = arch / 10 == major;
        if (variant == 'a')
            machine = machine || arch == capability;
        else if (sass && same_major && minor >= arch % 10)
            machine = true;
        else if (ptx && variant == '\0' && capability >= arch)
            ptx_runs = true;
    }
    if (machine)
        return ArchCoverage::Machine;
    return ptx_runs ? ArchCoverage::Ptx : ArchCoverage::None;
}

} // namespace compop
