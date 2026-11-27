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

#include <cstdio>

#include "compop/core/fcidump.hpp"
#include "test_util.hpp"

// Parses a real FCIDUMP written by PySCF (H2/STO-3G) to confirm the reader
// handles real-world formatting: leading spaces, scientific notation, and
// redundant symmetry-equivalent records.
int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_fcidump_pyscf <path-to-fcidump>\n");
        return 2;
    }

    const compop::FCIDUMP fd = compop::read_fcidump(argv[1]);

    CHECK(fd.norb == 2);
    CHECK(fd.nelec == 2);
    CHECK(fd.ms2 == 0);

    CHECK_CLOSE(fd.ecore, 0.7151043390810812, 1e-12);

    CHECK_CLOSE(fd.h1(0, 0), -1.253309786645977, 1e-12);
    CHECK_CLOSE(fd.h1(1, 1), -0.4750688487721779, 1e-12);

    CHECK_CLOSE(fd.h2(0, 0, 0, 0), 0.6747559268144483, 1e-12);
    CHECK_CLOSE(fd.h2(1, 1, 1, 1), 0.6976515044904622, 1e-12);
    CHECK_CLOSE(fd.h2(0, 0, 1, 1), 0.6637114013508135, 1e-12);
    CHECK_CLOSE(fd.h2(1, 1, 0, 0), 0.6637114013508135, 1e-12);

    // (2 1 2 1) -> 0-based (1,0,1,0), with its 8-fold partners.
    CHECK_CLOSE(fd.h2(1, 0, 1, 0), 0.181210462015197, 1e-12);
    CHECK_CLOSE(fd.h2(0, 1, 0, 1), 0.181210462015197, 1e-12);

    return dmrg_test::summary();
}
