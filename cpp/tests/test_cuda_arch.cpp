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

#include <string_view>

#include <catch2/catch_test_macros.hpp>

#include "compop/backend/cuda_arch.hpp"

namespace {

using compop::ArchCoverage;

constexpr ArchCoverage none = ArchCoverage::None, ptx = ArchCoverage::Ptx, machine = ArchCoverage::Machine;

std::string_view name(ArchCoverage c) {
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

// Compares the names, so that a failure shows both coverages.
void check_cover(const char* list, int major, int minor, ArchCoverage want) {
    INFO("architectures_cover(\"" << list << "\", " << major << ", " << minor << ")");
    CHECK(name(compop::architectures_cover(list, major, minor)) == name(want));
}

} // namespace

TEST_CASE("the architectures of the wheels cover the GPUs from compute capability 7.5 on") {
    const char* wheels = "75-real;80-real;90";
    check_cover(wheels, 7, 5, machine); // T4
    check_cover(wheels, 8, 0, machine); // A100
    check_cover(wheels, 8, 6, machine); // A40, RTX 30: SASS of 8.0 runs on a higher minor
    check_cover(wheels, 8, 9, machine); // L4, L40
    check_cover(wheels, 9, 0, machine); // H100, GH200
    check_cover(wheels, 7, 0, none);    // V100: below 7.5
    check_cover(wheels, 10, 0, ptx);    // B200: the PTX of 9.0, compiled by the driver
    check_cover(wheels, 12, 0, ptx);    // RTX 50
}

TEST_CASE("a list without PTX covers no new major") {
    const char* sass_only = "75-real;80-real;90-real";
    check_cover(sass_only, 9, 0, machine);
    check_cover(sass_only, 10, 0, none);
}

TEST_CASE("an architecture covers by its machine code on higher minors and by its PTX above") {
    check_cover("80", 8, 0, machine); // SASS and PTX: the SASS counts
    check_cover("80", 10, 0, ptx);    // the PTX, compiled by the driver
    check_cover("80-virtual", 9, 0, ptx);
    check_cover("80-virtual", 8, 0, ptx);
    check_cover("80-virtual", 7, 5, none);
    check_cover("86-real", 8, 0, none); // SASS runs on a higher minor only
    check_cover("90a-real", 9, 0, machine);
    check_cover("90a-real", 10, 0, none);
    check_cover("100f", 10, 3, machine);
    check_cover("100f", 12, 0, none);
    check_cover("80-virtual;90-real", 9, 0, machine); // machine code wins over PTX
}

TEST_CASE("a keyword CMake didn't replace turns the check off and an empty list covers nothing") {
    check_cover("80-real;all", 8, 0, ArchCoverage::Unknown);
    check_cover("", 8, 0, none);
}
