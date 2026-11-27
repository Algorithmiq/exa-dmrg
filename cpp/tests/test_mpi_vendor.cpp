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

// The MPI implementations and versions gpu-dmrg recognises (compop/comm/mpi_vendor.hpp), from the
// texts of MPI_Get_library_version.

#include "compop/comm/mpi_vendor.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void expect(const char* text, const char* name, int major, int minor, bool supported) {
    const compop::MpiVendor v = compop::mpi_vendor(text);
    const bool ok = compop::mpi_version_warning(v).empty();
    if (v.name != name || v.major != major || v.minor != minor || ok != supported) {
        std::printf("FAIL: \"%s\" read as %s %d.%d (%s), want %s %d.%d (%s)\n",
                    text,
                    v.name.c_str(),
                    v.major,
                    v.minor,
                    ok ? "supported" : "not supported",
                    name,
                    major,
                    minor,
                    supported ? "supported" : "not supported");
        ++failures;
    }
}

} // namespace

int main() {
    expect("Open MPI v4.1.6, package: Open MPI spack Distribution, ident: 4.1.6", "Open MPI", 4, 1, true);
    expect("Open MPI v5.0.11, package: Open MPI root@build", "Open MPI", 5, 0, true);
    expect("Open MPI v4.0.3, package: Debian OpenMPI", "Open MPI", 4, 0, false);
    expect("MPICH Version:      4.0\nMPICH Release date: Fri Jan 21 10:42:29 CST 2022", "MPICH", 4, 0, true);
    expect("MPICH Version:\t3.4.3\nMPICH Release date: Thu Dec 16 11:20:57 CST 2021", "MPICH", 3, 4, false);
    expect("Intel(R) MPI Library 2021.10 for Linux* OS", "Intel MPI", 2021, 10, true);
    expect("Intel(R) MPI Library 2019 Update 9 for Linux* OS", "Intel MPI", 2019, 0, false);
    expect("MVAPICH Version:\t3.0\nMVAPICH Release date:\t2024", "MVAPICH", 3, 0, true);
    expect("MVAPICH2 Version      :\t2.3.7\nMVAPICH2 Release date  :", "MVAPICH", 2, 3, false);
    expect("MPI VERSION    : CRAY MPICH version 8.1.28.1 (ANL base 3.4a2)", "Cray MPICH", 8, 1, true);
    expect("MPI VERSION    : CRAY MPICH version 7.7.20 (ANL base 3.2)", "Cray MPICH", 7, 7, false);
    expect("Some MPI 1.0", "", -1, -1, true); // not judged

    // the warning names the version supported and the one found
    const std::string warning = compop::mpi_version_warning(compop::mpi_vendor("Open MPI v4.0.3, package: Debian"));
    if (warning.find("Open MPI 4.1 or newer") == std::string::npos
        || warning.find("Open MPI 4.0") == std::string::npos) {
        std::printf("FAIL: the warning \"%s\" doesn't name both versions\n", warning.c_str());
        ++failures;
    }

    if (failures == 0)
        std::printf("mpi_vendor: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
