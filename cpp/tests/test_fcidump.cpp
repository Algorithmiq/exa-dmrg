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

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_fcidump <path-to-fcidump>\n");
        return 2;
    }

    const compop::FCIDUMP fd = compop::read_fcidump(argv[1]);

    // Header.
    CHECK(fd.norb == 2);
    CHECK(fd.nelec == 2);
    CHECK(fd.ms2 == 0);
    CHECK(!fd.uhf);
    CHECK(static_cast<int>(fd.orbsym.size()) == 2);

    // Constant.
    CHECK_CLOSE(fd.ecore, 0.7137, 1e-12);

    // One-electron integrals (symmetric; unspecified entries are zero).
    CHECK_CLOSE(fd.h1(0, 0), -1.2526, 1e-12);
    CHECK_CLOSE(fd.h1(1, 1), -0.4756, 1e-12);
    CHECK_CLOSE(fd.h1(0, 1), 0.0, 1e-12);
    CHECK_CLOSE(fd.h1(1, 0), 0.0, 1e-12);

    // Two-electron integrals (pq|rs), chemist notation.
    CHECK_CLOSE(fd.h2(0, 0, 0, 0), 0.6741, 1e-12);
    CHECK_CLOSE(fd.h2(1, 1, 1, 1), 0.6635, 1e-12);

    // (1 1 2 2) -> 0-based (0,0,1,1); check the (rs|pq) partner too.
    CHECK_CLOSE(fd.h2(0, 0, 1, 1), 0.6636, 1e-12);
    CHECK_CLOSE(fd.h2(1, 1, 0, 0), 0.6636, 1e-12);

    // (2 1 2 1) -> 0-based (1,0,1,0); verify several of the 8 symmetry partners.
    CHECK_CLOSE(fd.h2(1, 0, 1, 0), 0.1813, 1e-12); // (pq|rs)
    CHECK_CLOSE(fd.h2(0, 1, 1, 0), 0.1813, 1e-12); // (qp|rs)
    CHECK_CLOSE(fd.h2(1, 0, 0, 1), 0.1813, 1e-12); // (pq|sr)
    CHECK_CLOSE(fd.h2(0, 1, 0, 1), 0.1813, 1e-12); // (qp|sr)

    // An entry that was never specified must be zero.
    CHECK_CLOSE(fd.h2(0, 1, 1, 1), 0.0, 1e-12);

    return dmrg_test::summary();
}
