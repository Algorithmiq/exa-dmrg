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

// blas_set_threads and the pin of the BLAS threads at load keep the OpenMP thread count, which the
// openblas_set_num_threads of an OpenMP build of OpenBLAS (0.3.15 at least) changes too, and
// BlasThreadsScope restores the BLAS thread count of the load. ctest runs it with OMP_NUM_THREADS=3
// and without OPENBLAS_NUM_THREADS, so that the pin at load runs.

#include "compop/core/linalg.hpp"
#include "test_util.hpp"

#include <omp.h>

#include <stdexcept>

extern "C" int openblas_get_num_threads(void) __attribute__((weak));

namespace {
// the BLAS thread count, or 1 without OpenBLAS, whose count the engine doesn't set
int blas_threads() {
    return &openblas_get_num_threads != nullptr ? openblas_get_num_threads() : 1;
}
} // namespace

int main() {
    // the pin at load (matrix.cpp) ran before main
    CHECK(omp_get_max_threads() == 3);
    CHECK(blas_threads() == 1);

    {
        const compop::BlasThreadsScope scope(3);
        CHECK(omp_get_max_threads() == 3);
    }
    CHECK(blas_threads() == 1);
    CHECK(omp_get_max_threads() == 3);
    try {
        const compop::BlasThreadsScope scope(3);
        throw std::runtime_error("leave the scope");
    }
    catch (const std::runtime_error&) {
        // the scope's destructor has run
    }
    CHECK(blas_threads() == 1);
    CHECK(omp_get_max_threads() == 3);

    compop::blas_set_threads(1);
    CHECK(omp_get_max_threads() == 3);
    compop::blas_set_threads(3);
    CHECK(omp_get_max_threads() == 3);

    omp_set_num_threads(2);
    compop::blas_set_threads(1);
    CHECK(omp_get_max_threads() == 2);
    compop::blas_set_threads(0);
    CHECK(omp_get_max_threads() == 2);
    return dmrg_test::summary();
}
