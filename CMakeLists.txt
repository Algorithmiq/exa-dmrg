cmake_minimum_required(VERSION 3.26...4.0)

# CMake reads the override file during project()
set(
  CMAKE_USER_MAKE_RULES_OVERRIDE_CXX
  "${CMAKE_CURRENT_LIST_DIR}/cmake/BuildTypeFlags.cmake"
)

project(exa_dmrg LANGUAGES CXX)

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
set(CMAKE_CUDA_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# without the module scan, GCC gets no module flags, which clang-tidy and SonarQube can't read
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

option(EXA_DMRG_BUILD_TESTS "Build the C++ unit tests" OFF)

# The CUDA backend, optional: enabled here, in the directory common to every target that
# links CUDA objects.
option(EXA_DMRG_USE_CUDA "Build the cuBLAS GPU backend" ON)
include(CheckLanguage)
check_language(CUDA)
# "native" builds for the GPU in this machine; override for a different target (e.g. an A100 container
# built on another host: -DEXA_DMRG_CUDA_ARCH=80; Hopper: 90). See exa_dmrg.def.
set(
  EXA_DMRG_CUDA_ARCH
  "native"
  CACHE STRING
  "CUDA architecture(s) for the GPU backend (e.g. 80, 90)"
)
# The CUDA wheels (exa-dmrg-cu12, exa-dmrg-cu13) must not fall back to the CPU-only stubs
option(
  EXA_DMRG_REQUIRE_CUDA
  "Fail the configure when there is no CUDA compiler"
  OFF
)
if(EXA_DMRG_REQUIRE_CUDA AND NOT (EXA_DMRG_USE_CUDA AND CMAKE_CUDA_COMPILER))
  message(
    FATAL_ERROR
    "EXA_DMRG_REQUIRE_CUDA is on, but EXA_DMRG_USE_CUDA is off or there is no CUDA compiler"
  )
endif()
# The CUDA wheels load the CUDA libraries from NVIDIA's wheels, installed next to exa_dmrg/:
# cu12 or cu13 names their layout. Empty (source builds): the libraries the build linked.
set(
  EXA_DMRG_CUDA_WHEELS
  ""
  CACHE STRING
  "The NVIDIA wheels the extension loads the CUDA libraries from: cu12, cu13 or empty"
)
if(EXA_DMRG_USE_CUDA AND CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  # 12.9: the first cuBLASLt with the pointer-array batch mode (backend/gpu/gemm_replay.cu).
  find_package(CUDAToolkit 12.9 REQUIRED)

  # Every compile and link of a CUDA build shares one Ninja pool, so that Ninja's job count (the
  # cores this process may use, by default) never needs more memory than the build may use: an
  # nvcc job for three architectures takes gigabytes. Sized at every configure by
  # tools/build_jobs.py, from the host's available memory and the limits of this process's
  # cgroups (a Slurm job's, a container's).
  set(
    EXA_DMRG_CUDA_BUILD_JOBS
    "0"
    CACHE STRING
    "Concurrent compile and link jobs of a CUDA build (0: from the memory the build may use)"
  )
  # the peak memory of one compile job of a 75-real;80-real;90 build, plus a margin
  set(_job_mib 2240)
  if(EXA_DMRG_CUDA_BUILD_JOBS GREATER 0)
    set(_build_jobs ${EXA_DMRG_CUDA_BUILD_JOBS})
    set(_build_jobs_basis "EXA_DMRG_CUDA_BUILD_JOBS")
  else()
    # find_program, not find_package(Python), which would cache the first interpreter on its search
    # path: cpp/tests would then run the multi-rank gates with it, perhaps without mpi4py
    if(Python_EXECUTABLE)
      set(_build_jobs_python "${Python_EXECUTABLE}")
    else()
      find_program(
        _build_jobs_python
        NAMES
          python3
          python
          NO_CACHE
      )
    endif()
    set(_jobs_out "")
    if(_build_jobs_python)
      execute_process(
        COMMAND
          "${_build_jobs_python}" "${PROJECT_SOURCE_DIR}/tools/build_jobs.py"
          --job-mib ${_job_mib}
        OUTPUT_VARIABLE _jobs_out
        RESULT_VARIABLE _jobs_rc
        OUTPUT_STRIP_TRAILING_WHITESPACE
      )
      if(NOT _jobs_rc EQUAL 0)
        set(_jobs_out "")
      endif()
    endif()
    if(_jobs_out MATCHES "^jobs=([0-9]+) usable_mib=([0-9]+)")
      set(_build_jobs ${CMAKE_MATCH_1})
      set(
        _build_jobs_basis
        "${CMAKE_MATCH_2} MiB usable, ${_job_mib} MiB per job"
      )
    else()
      # never a configure failure: without the reading, the host's available memory alone
      cmake_host_system_information(
        RESULT _available_mib
        QUERY
          AVAILABLE_PHYSICAL_MEMORY
      )
      math(EXPR _build_jobs "${_available_mib} / ${_job_mib}")
      if(_build_jobs LESS 1)
        set(_build_jobs 1)
      endif()
      set(
        _build_jobs_basis
        "${_available_mib} MiB available on the host, ${_job_mib} MiB per job"
      )
      message(
        WARNING
        "tools/build_jobs.py could not read the memory this build may use; the CUDA build's "
        "job pool ignores the cgroup limits. Set EXA_DMRG_CUDA_BUILD_JOBS to size it."
      )
    endif()
  endif()
  set_property(
    GLOBAL
    APPEND
    PROPERTY
      JOB_POOLS
        exa_dmrg_build=${_build_jobs}
  )
  set(CMAKE_JOB_POOL_COMPILE exa_dmrg_build)
  set(CMAKE_JOB_POOL_LINK exa_dmrg_build)
  message(STATUS "CUDA build jobs: ${_build_jobs} (${_build_jobs_basis})")
endif()

# Found here, not in cpp/: imported targets are visible only below the directory that finds
# them, and packages/mpo/ links OpenMP and OpenBLAS too.
# --- Dependencies ------------------------------------------------------------
find_package(OpenMP REQUIRED) # shared-memory task parallelism for the sweep

# MPI is a hard dependency of the compop engine (distributed µ-term matvec with σ-Allreduce).
# Only the C API is used (mpi.h, encapsulated in src/compop/comm/mpi_layer.cpp and, through
# mpi4py's header, in bindings/comm_mpi.cpp, which define OMPI_SKIP_MPICXX and MPICH_SKIP_MPICXX);
# a run without mpirun is a 1-rank world and behaves like a serial build.
# The wheels build one variant of the extension per MPI ABI family instead (MPIVariants.cmake).
include(MPIVariants)
if(EXA_DMRG_MPI_ABIS)
  if(EXA_DMRG_BUILD_TESTS)
    message(
      FATAL_ERROR
      "EXA_DMRG_MPI_ABIS builds the wheels' extensions only: turn EXA_DMRG_BUILD_TESTS off"
    )
  endif()
else()
  find_package(MPI REQUIRED COMPONENTS CXX)
endif()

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

# before add_subdirectory(cpp), which registers the tests in cpp/tests
if(EXA_DMRG_BUILD_TESTS)
  enable_testing()
endif()

add_subdirectory(cpp)

# The MPO/MPS engine (optional, CPU), a separate subproject.
option(
  EXA_DMRG_BUILD_MPO
  "Build the MPO/MPS engine in packages/mpo/ and its tests"
  OFF
)
if(EXA_DMRG_BUILD_MPO)
  add_subdirectory(packages/mpo)
endif()
