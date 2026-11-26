cmake_minimum_required(VERSION 3.26...4.0)

# CMake reads the override file during project()
set(
  CMAKE_USER_MAKE_RULES_OVERRIDE_CXX
  "${CMAKE_CURRENT_LIST_DIR}/cmake/BuildTypeFlags.cmake"
)

project(gpu_dmrg LANGUAGES CXX)

if(NOT SKBUILD)
  message(
    STATUS
    "Not run by scikit-build-core: building the C++ library and its tests only"
  )
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# the answer `cxx_standard`; nanobind needs at least 17
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# without the module scan, GCC gets no module flags, which clang-tidy and SonarQube can't read
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

option(GPU_DMRG_BUILD_TESTS "Build the C++ unit tests" OFF)

# The CUDA backend, optional: enabled here, in the directory common to every target that
# links CUDA objects.
option(USE_CUDA "Build the cuBLAS GPU backend" ON)
include(CheckLanguage)
check_language(CUDA)
# "native" builds for the GPU in this machine; override for a different target (e.g. an A100 container
# built on another host: -DDMRG_CUDA_ARCH=80; Hopper: 90). See gpu_dmrg.def.
set(
  DMRG_CUDA_ARCH
  "native"
  CACHE STRING
  "CUDA architecture(s) for the GPU backend (e.g. 80, 90)"
)
if(USE_CUDA AND CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()

# Found here, not in cpp/: imported targets are visible only below the directory that finds
# them, and the bindings and the tests link the engine too.
# --- Dependencies ------------------------------------------------------------
find_package(OpenMP REQUIRED) # shared-memory task parallelism for the sweep

# MPI is a hard dependency of the compop engine (distributed µ-term matvec with σ-Allreduce).
# Only the C API is used (mpi.h, encapsulated in src/compop/comm/mpi.cpp, which defines
# OMPI_SKIP_MPICXX); a run without mpirun is a 1-rank world and behaves like a serial build.
find_package(MPI REQUIRED COMPONENTS CXX)

# BLAS/LAPACK: OpenBLAS (apt libopenblas-dev). Chosen over Intel MKL for maximum
# portability across CPUs/HPC sites; it exports the standard LP64 Fortran symbols we
# call (dgemm_, dsyev_, dgesdd_) plus cblas_dgemm. We pin BLAS to a single thread and
# parallelize ourselves with OpenMP (matrix.cpp), so no nested BLAS threading. The
# MKL-only cblas_dgemm_batch is a weak symbol with a cblas_dgemm-loop fallback, so its
# absence in OpenBLAS is fine (the dense apply() path; the block-sparse path never uses it).
find_library(
  OPENBLAS_LIB
  NAMES
    openblas
  HINTS
  ENV OpenBLAS_ROOT
  /opt/homebrew/opt/openblas
  /usr/local/opt/openblas
  PATH_SUFFIXES
    lib
)
if(NOT OPENBLAS_LIB)
  message(
    FATAL_ERROR
    "OpenBLAS not found; install libopenblas-dev (see .devcontainer/Dockerfile)"
  )
endif()
message(STATUS "Using OpenBLAS: ${OPENBLAS_LIB}")

include(Sanitizers)
include(CompilerFlags)

add_subdirectory(cpp)

if(SKBUILD)
  add_subdirectory(cpp/bindings)
endif()

if(GPU_DMRG_BUILD_TESTS)
  enable_testing()
  add_subdirectory(cpp/tests)
endif()

# The MPO/MPS engine (optional, CPU), a separate subproject.
option(
  GPU_DMRG_BUILD_MPO
  "Build the MPO/MPS engine in packages/mpo/ and its tests"
  OFF
)
if(GPU_DMRG_BUILD_MPO)
  add_subdirectory(packages/mpo)
endif()
