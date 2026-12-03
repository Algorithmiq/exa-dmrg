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

// The fixtures of tests/data, their reference energies and the skip of the Catch2 tests.

#include <cstdio>
#include <string>
#include <string_view>

#include <catch2/catch_test_macros.hpp>

namespace exa_dmrg_test {

// The path of a file of tests/data. CMake defines the directory.
inline std::string data_file(std::string_view name) {
    return std::string(EXA_DMRG_TEST_DATA_DIR) + "/" + std::string(name);
}

// PySCF FCI energies (hartree) of the fixtures.
inline constexpr double fci_h2_sto3g = -1.137283834489;
inline constexpr double fci_h4_sto3g = -2.166387448635;

} // namespace exa_dmrg_test

// Skips the test case. The line "SKIP: <reason>" marks the skip for a multi-rank gate too: its
// SKIP_REGULAR_EXPRESSION reads the output, as mpirun may not pass on the exit code of a skip.
#define EXA_DMRG_SKIP(reason)                \
    do {                                     \
        std::printf("SKIP: %s\n", (reason)); \
        std::fflush(stdout);                 \
        SKIP(reason);                        \
    }                                        \
    while (0)
