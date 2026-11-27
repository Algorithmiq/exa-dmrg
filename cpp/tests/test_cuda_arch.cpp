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

// The capability check's reading of CMake's CUDA architecture lists (compop/backend/cuda_arch.hpp).

#include "compop/backend/cuda_arch.hpp"

#include <cstdio>

namespace {

using compop::ArchCoverage;

const char* name(ArchCoverage c) {
    switch (c) {
        case ArchCoverage::None:
            return "None";
        case ArchCoverage::Ptx:
            return "Ptx";
        case ArchCoverage::Machine:
            return "Machine";
        case ArchCoverage::Unknown:
            return "Unknown";
    }
    return "?";
}

int failures = 0;

void expect(const char* list, int major, int minor, ArchCoverage want) {
    const ArchCoverage got = compop::architectures_cover(list, major, minor);
    if (got != want) {
        std::printf("FAIL: architectures_cover(\"%s\", %d, %d) = %s, want %s\n",
                    list,
                    major,
                    minor,
                    name(got),
                    name(want));
        ++failures;
    }
}

} // namespace

int main() {
    const ArchCoverage none = ArchCoverage::None, ptx = ArchCoverage::Ptx, machine = ArchCoverage::Machine;
    const char* wheels = "75-real;80-real;90";
    expect(wheels, 7, 5, machine); // T4
    expect(wheels, 8, 0, machine); // A100
    expect(wheels, 8, 6, machine); // A40, RTX 30: SASS of 8.0 runs on a higher minor
    expect(wheels, 8, 9, machine); // L4, L40
    expect(wheels, 9, 0, machine); // H100, GH200
    expect(wheels, 7, 0, none);    // V100: below 7.5
    expect(wheels, 10, 0, ptx);    // B200: the PTX of 9.0, compiled by the driver
    expect(wheels, 12, 0, ptx);    // RTX 50

    const char* sass_only = "75-real;80-real;90-real";
    expect(sass_only, 9, 0, machine);
    expect(sass_only, 10, 0, none); // a new major, and no PTX

    expect("80", 8, 0, machine); // SASS and PTX: the SASS counts
    expect("80", 10, 0, ptx);    // the PTX, compiled by the driver
    expect("80-virtual", 9, 0, ptx);
    expect("80-virtual", 8, 0, ptx);
    expect("80-virtual", 7, 5, none);
    expect("86-real", 8, 0, none); // SASS runs on a higher minor only
    expect("90a-real", 9, 0, machine);
    expect("90a-real", 10, 0, none);
    expect("100f", 10, 3, machine);
    expect("100f", 12, 0, none);
    expect("80-virtual;90-real", 9, 0, machine); // machine code wins over PTX

    expect("80-real;all", 8, 0, ArchCoverage::Unknown); // a keyword CMake didn't replace: the check is off
    expect("", 8, 0, none);

    if (failures == 0)
        std::printf("cuda_arch: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
