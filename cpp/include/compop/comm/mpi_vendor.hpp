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

#include <cctype>
#include <string>
#include <string_view>

// The MPI implementation a run uses and the versions gpu-dmrg supports, from the text of
// MPI_Get_library_version. Header-only and free of mpi.h, so that it is tested without MPI.

namespace compop {

struct MpiVendor {
    std::string name; // as mpi4py.MPI.get_vendor() names it; empty when not recognised
    int major = -1;
    int minor = -1;
};

namespace detail {
// The first "major[.minor]" after `marker` in `text`; false when there is none.
inline bool version_after(std::string_view text, std::string_view marker, int& major, int& minor) {
    const auto at = text.find(marker);
    if (at == std::string_view::npos)
        return false;
    std::size_t i = at + marker.size();
    while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i])) == 0)
        ++i;
    if (i == text.size())
        return false;
    major = 0;
    while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i])) != 0)
        major = 10 * major + (text[i++] - '0');
    minor = 0;
    if (i + 1 < text.size() && text[i] == '.' && std::isdigit(static_cast<unsigned char>(text[i + 1])) != 0) {
        ++i;
        while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i])) != 0)
            minor = 10 * minor + (text[i++] - '0');
    }
    return true;
}
} // namespace detail

// The implementation and version that MPI_Get_library_version's text names. MPICH's
// derivatives also name their MPICH base, so they are looked for first.
inline MpiVendor mpi_vendor(std::string_view text) {
    struct Known {
        std::string_view name, marker;
    };
    constexpr Known known[] = {
        {"Cray MPICH", "CRAY MPICH version"},
        {"Intel MPI", "Intel(R) MPI Library"},
        {"MVAPICH", "MVAPICH2 Version"},
        {"MVAPICH", "MVAPICH Version"},
        {"Open MPI", "Open MPI v"},
        {"MPICH", "MPICH Version:"},
    };
    MpiVendor v;
    for (const Known& k : known) {
        if (detail::version_after(text, k.marker, v.major, v.minor)) {
            v.name = k.name;
            return v;
        }
    }
    return v;
}

// Why gpu-dmrg doesn't support `v`, for a warning: empty when it does, or when the implementation is
// not one it knows, which it doesn't judge.
inline std::string mpi_version_warning(const MpiVendor& v) {
    struct Floor {
        std::string_view name;
        int major, minor;
    };
    constexpr Floor floors[] = {
        {"Open MPI", 4, 1},
        {"MPICH", 4, 0},
        {"Intel MPI", 2021, 0},
        {"MVAPICH", 3, 0},
        {"Cray MPICH", 8, 1},
    };
    for (const Floor& f : floors) {
        if (v.name != f.name)
            continue;
        if (v.major > f.major || (v.major == f.major && v.minor >= f.minor))
            return {};
        return "gpu-dmrg supports " + std::string(f.name) + " " + std::to_string(f.major) + "."
               + std::to_string(f.minor) + " or newer, and the MPI library is " + v.name + " " + std::to_string(v.major)
               + "." + std::to_string(v.minor) + ": the engine may fail or hang";
    }
    return {};
}

} // namespace compop
