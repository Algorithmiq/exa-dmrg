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
// openblas_set_num_threads of an OpenMP build of OpenBLAS (0.3.15 at least) changes too. ctest
// runs it with OMP_NUM_THREADS=3.

#include <catch2/catch_test_macros.hpp>

#include <omp.h>

#include "mpo/core/linalg.hpp"

TEST_CASE("the pin of the BLAS threads at load keeps the OpenMP thread count") {
    // the pin at load (matrix.cpp) ran before main
    CHECK(omp_get_max_threads() == 3);
}

TEST_CASE("blas_set_threads keeps the OpenMP thread count") {
    omp_set_num_threads(3);
    mpo::blas_set_threads(1);
    CHECK(omp_get_max_threads() == 3);
    mpo::blas_set_threads(3);
    CHECK(omp_get_max_threads() == 3);

    omp_set_num_threads(2);
    mpo::blas_set_threads(1);
    CHECK(omp_get_max_threads() == 2);
    mpo::blas_set_threads(0);
    CHECK(omp_get_max_threads() == 2);
}
