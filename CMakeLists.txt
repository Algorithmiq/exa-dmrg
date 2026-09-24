cmake_minimum_required(VERSION 3.18)
project(gpu_dmrg LANGUAGES CXX)

# Default to an optimized-with-debuginfo build unless told otherwise.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --- Dependencies ------------------------------------------------------------
find_package(OpenMP REQUIRED)  # shared-memory task parallelism for the sweep

# MPI is a hard dependency of the qops engine (distributed µ-term matvec with σ-Allreduce).
# Only the C API is used (mpi.h, encapsulated in src/qops/mpi.cpp, which defines
# OMPI_SKIP_MPICXX); a run without mpirun is a 1-rank world and behaves like a serial build.
find_package(MPI REQUIRED COMPONENTS CXX)

# BLAS/LAPACK: OpenBLAS (apt libopenblas-dev). Chosen over Intel MKL for maximum
# portability across CPUs/HPC sites; it exports the standard LP64 Fortran symbols we
# call (dgemm_, dsyev_, dgesdd_) plus cblas_dgemm. We pin BLAS to a single thread and
# parallelize ourselves with OpenMP (matrix.cpp), so no nested BLAS threading. The
# MKL-only cblas_dgemm_batch is a weak symbol with a cblas_dgemm-loop fallback, so its
# absence in OpenBLAS is fine (the dense apply() path; the block-sparse path never uses it).
find_library(OPENBLAS_LIB
  NAMES openblas
  HINTS
    ENV OpenBLAS_ROOT
    /opt/homebrew/opt/openblas
    /usr/local/opt/openblas
  PATH_SUFFIXES lib
)
if(NOT OPENBLAS_LIB)
  message(FATAL_ERROR "OpenBLAS not found; install libopenblas-dev (see .devcontainer/Dockerfile)")
endif()
message(STATUS "Using OpenBLAS: ${OPENBLAS_LIB}")

# --- Engines: two independent DMRG engines over one shared low-level core ----
# Both engines are validated against the same FCI oracle and may be built and
# worked on independently. The two engines are independent over one shared core.
#
#   dmrg_common : engine-agnostic numerics, FCIDUMP, single-site/block-sparse ops,
#                 the full-CI oracle, and the generic (cuBLAS) batched-GEMM layer.
#   dmrg_mpo    : the "old", Block2-like MPO/MPS engine (bipartite MPO build,
#                 task-parallel sweeps). CPU; the reference for energies.
#   dmrg_qops   : the "new", complementary-operator-like complementary-operator engine (normal +
#                 complementary operators, on-the-fly H_eff). CPU now, designed
#                 for GPU/batched scaling to large bond dimension.

# Shared low-level core.
add_library(dmrg_common STATIC
  src/common/matrix.cpp
  src/common/fcidump.cpp
  src/common/linalg.cpp
  src/common/site.cpp
  src/common/block_matrix.cpp
  src/common/full_hamiltonian.cpp
  src/common/cprof.cpp
  src/common/rssmark.cpp
)
target_include_directories(dmrg_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(dmrg_common PUBLIC cxx_std_20)
target_link_libraries(dmrg_common PUBLIC ${OPENBLAS_LIB} OpenMP::OpenMP_CXX)
set_target_properties(dmrg_common PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Old engine: MPO / MPS (Block2-like, CPU).
add_library(dmrg_mpo STATIC
  src/mpo/bipartite.cpp
  src/mpo/mpo.cpp
  src/mpo/mps.cpp
  src/mpo/dmrg.cpp
  src/mpo/dmrg_bs.cpp
)
target_link_libraries(dmrg_mpo PUBLIC dmrg_common)
set_target_properties(dmrg_mpo PROPERTIES POSITION_INDEPENDENT_CODE ON)

# New engine: complementary operators (block-sparse, GPU-oriented).
add_library(dmrg_qops STATIC
  src/qops/qops.cpp
  src/qops/measure.cpp
  src/qops/rdm.cpp
  src/qops/session.cpp
  src/qops/dotblocks_build.cpp
  src/qops/dotblocks_project.cpp
  src/qops/comp_pq_forming.cpp
  src/qops/grow_gpu.cpp
  src/qops/comp_forming_match.cpp
  src/qops/comp.cpp
  src/qops/comp_build.cpp
  src/qops/comp_plan.cpp
  src/qops/blocksparse.cpp
  src/qops/blockvec.cpp
  src/qops/renorm_bs.cpp
  src/qops/serialize.cpp
  src/qops/block_pager.cpp
  src/qops/async_ooc.cpp
  src/qops/bsprof.cpp
  src/qops/config.cpp
  src/qops/mpi.cpp
  src/qops/mpi_ops.cpp
  src/qops/dmrg_qops.cpp
  src/qops/sweep_prof.cpp
  src/qops/commledger.cpp
)
target_link_libraries(dmrg_qops PUBLIC dmrg_common MPI::MPI_CXX)
set_target_properties(dmrg_qops PROPERTIES POSITION_INDEPENDENT_CODE ON)

# --- GPU backend, optional ----------------------------------------------------
# Each engine owns its accelerator code: dmrg_qops has the complementary-operator batched-GEMM +
# device-resident executor + GpuCompBs matvec (src/qops/cuda_gemm.*, cuda_comp_bs.*, cuda_davidson.*);
# dmrg_mpo has its GpuMatvec (src/mpo/cuda_matvec.*); dmrg_common holds only the shared
# cuda_available() device probe. Built when either the CUDA or HIP toolchain is enabled; otherwise
# per-engine stubs keep the symbols defined so CPU-only builds still link. cuda_util.cuh
# (BLAS handle + RAII) is shared.
option(USE_CUDA "Build the cuBLAS GPU backend" ON)
option(USE_HIP "Build the HIP GPU backend" OFF)
if(USE_CUDA AND USE_HIP)
  message(FATAL_ERROR "USE_CUDA and USE_HIP are mutually exclusive; enable at most one GPU backend.")
endif()
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.21)
  check_language(HIP)
elseif(USE_HIP)
  message(FATAL_ERROR "USE_HIP requires CMake >= 3.21.")
endif()
# "native" builds for the GPU in this machine; override for a different target (e.g. an A100 container
# built on another host: -DDMRG_CUDA_ARCH=80; Hopper: 90). See dmrg_qops.def.
set(DMRG_CUDA_ARCH "native" CACHE STRING "CUDA architecture(s) for the GPU backend (e.g. 80, 90)")
set(DMRG_HIP_ARCH "native" CACHE STRING "HIP architecture(s) for the GPU backend (e.g. gfx90a, gfx942)")

function(dmrg_pick_target out)
  foreach(candidate IN LISTS ARGN)
    if(TARGET "${candidate}")
      set(${out} "${candidate}" PARENT_SCOPE)
      return()
    endif()
  endforeach()
  set(${out} "" PARENT_SCOPE)
endfunction()

set(DMRG_GPU_BACKEND_ENABLED OFF)
if(USE_CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    # Shared device probe in dmrg_common (host C++; only needs cudart, no device code).
    target_sources(dmrg_common PRIVATE src/common/cuda_runtime.cpp)
    target_link_libraries(dmrg_common PUBLIC CUDA::cudart)
    target_compile_definitions(dmrg_common PUBLIC DMRG_USE_CUDA)
    # qops complementary-operator GPU backend.
    target_sources(dmrg_qops PRIVATE src/qops/cuda_gemm.cu src/qops/cuda_comp_bs.cu src/qops/cuda_davidson.cu)
    target_link_libraries(dmrg_qops PUBLIC CUDA::cublas CUDA::cusolver CUDA::cudart)
    target_compile_definitions(dmrg_qops PUBLIC DMRG_USE_CUDA)
    set_target_properties(dmrg_qops PROPERTIES CUDA_ARCHITECTURES "${DMRG_CUDA_ARCH}")
    # NCCL (optional): NVLink/GPUDirect GPU collectives, INDEPENDENT of the MPI's CUDA-awareness — the
    # transport for the device-region S/σ reductions (MPI.md §4.1 Stufe 1). Auto-detected; the code
    # falls back to CUDA-aware MPI / host-staging when absent. -DUSE_NCCL=OFF to force it off.
    option(USE_NCCL "Use NCCL for the device GPU collectives (falls back to MPI when off/absent)" ON)
    find_library(NCCL_LIB NAMES nccl HINTS ${CUDAToolkit_LIBRARY_DIR})
    find_path(NCCL_INCLUDE NAMES nccl.h HINTS ${CUDAToolkit_INCLUDE_DIRS})
    if(USE_NCCL AND NCCL_LIB AND NCCL_INCLUDE)
      target_link_libraries(dmrg_qops PUBLIC ${NCCL_LIB})
      target_include_directories(dmrg_qops PRIVATE ${NCCL_INCLUDE})
      target_compile_definitions(dmrg_qops PRIVATE QOPS_USE_NCCL)
      message(STATUS "NCCL: ON (${NCCL_LIB})")
    else()
      message(STATUS "NCCL: OFF (device collectives via CUDA-aware MPI / host staging)")
    endif()
    # The grow's host-side marshalling in cuda_gemm.cu (staging-concat before the bulk H2D, output-split
    # after the D2H) is embarrassingly parallel per operator block and dominates the grow host-prep at
    # scale. Forward -fopenmp to nvcc's HOST compiler so those `#pragma omp` loops thread: the
    # OpenMP::OpenMP_CXX interface flag is gated on COMPILE_LANGUAGE:CXX, so the .cu host pass misses it
    # (the runtime, libgomp, is already linked transitively via dmrg_common).
    target_compile_options(dmrg_qops PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
    # MPO GpuMatvec.
    target_sources(dmrg_mpo PRIVATE src/mpo/cuda_matvec.cu)
    target_link_libraries(dmrg_mpo PUBLIC CUDA::cublas CUDA::cudart)
    target_compile_definitions(dmrg_mpo PUBLIC DMRG_USE_CUDA)
    set_target_properties(dmrg_mpo PROPERTIES CUDA_ARCHITECTURES "${DMRG_CUDA_ARCH}")
    set(DMRG_GPU_BACKEND_ENABLED ON)
    message(STATUS "CUDA backend: ON (${CMAKE_CUDA_COMPILER}), arch=${DMRG_CUDA_ARCH}")
  else()
    message(STATUS "CUDA backend: OFF (USE_CUDA=ON but no CUDA compiler was found; building CPU-only stubs)")
  endif()
elseif(USE_HIP)
  if(NOT CMAKE_HIP_COMPILER)
    message(FATAL_ERROR "USE_HIP=ON but no HIP compiler was found. Set CMAKE_HIP_COMPILER/ROCM_PATH to your ROCm install.")
  endif()
  enable_language(HIP)
  set(DMRG_HIP_PREFIX_HINTS)
  if(DEFINED ENV{ROCM_PATH})
    list(APPEND DMRG_HIP_PREFIX_HINTS $ENV{ROCM_PATH})
  endif()
  list(APPEND DMRG_HIP_PREFIX_HINTS /opt/rocm)
  find_package(hip-lang REQUIRED CONFIG HINTS ${DMRG_HIP_PREFIX_HINTS})
  find_package(hipblas REQUIRED CONFIG HINTS ${DMRG_HIP_PREFIX_HINTS})
  find_package(hipsolver REQUIRED CONFIG HINTS ${DMRG_HIP_PREFIX_HINTS})
  dmrg_pick_target(DMRG_HIP_RUNTIME_TARGET hip-lang::amdhip64 hip::host)
  if(NOT DMRG_HIP_RUNTIME_TARGET)
    find_library(DMRG_HIP_RUNTIME_LIBRARY NAMES amdhip64 HINTS ${DMRG_HIP_PREFIX_HINTS} PATH_SUFFIXES lib lib64 REQUIRED)
  endif()
  dmrg_pick_target(DMRG_HIPBLAS_TARGET roc::hipblas hipblas)
  if(NOT DMRG_HIPBLAS_TARGET)
    message(FATAL_ERROR "hipBLAS package found, but it did not export roc::hipblas or hipblas.")
  endif()
  dmrg_pick_target(DMRG_HIPSOLVER_TARGET roc::hipsolver hipsolver)
  if(NOT DMRG_HIPSOLVER_TARGET)
    message(FATAL_ERROR "hipSOLVER package found, but it did not export roc::hipsolver or hipsolver.")
  endif()
  set_source_files_properties(
    src/common/cuda_runtime.cpp
    src/qops/cuda_gemm.hip
    src/qops/cuda_comp_bs.hip
    src/qops/cuda_davidson.hip
    src/mpo/cuda_matvec.hip
    PROPERTIES LANGUAGE HIP)
  target_sources(dmrg_common PRIVATE src/common/cuda_runtime.cpp)
  if(DMRG_HIP_RUNTIME_TARGET)
    target_link_libraries(dmrg_common PUBLIC ${DMRG_HIP_RUNTIME_TARGET})
  else()
    target_link_libraries(dmrg_common PUBLIC ${DMRG_HIP_RUNTIME_LIBRARY})
  endif()
  target_compile_definitions(dmrg_common PUBLIC DMRG_USE_HIP)
  target_sources(dmrg_qops PRIVATE src/qops/cuda_gemm.hip src/qops/cuda_comp_bs.hip src/qops/cuda_davidson.hip)
  target_link_libraries(dmrg_qops PUBLIC ${DMRG_HIPBLAS_TARGET} ${DMRG_HIPSOLVER_TARGET})
  target_compile_definitions(dmrg_qops PUBLIC DMRG_USE_HIP)
  target_compile_options(dmrg_qops PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-fopenmp>)
  target_sources(dmrg_mpo PRIVATE src/mpo/cuda_matvec.hip)
  target_link_libraries(dmrg_mpo PUBLIC ${DMRG_HIPBLAS_TARGET})
  target_compile_definitions(dmrg_mpo PUBLIC DMRG_USE_HIP)
  set_target_properties(dmrg_common dmrg_qops dmrg_mpo PROPERTIES HIP_ARCHITECTURES "${DMRG_HIP_ARCH}")
  set(DMRG_GPU_BACKEND_ENABLED ON)
  message(STATUS "HIP backend: ON (${CMAKE_HIP_COMPILER}), arch=${DMRG_HIP_ARCH}")
endif()

if(NOT DMRG_GPU_BACKEND_ENABLED)
  target_sources(dmrg_common PRIVATE src/common/cuda_runtime_stub.cpp)
  target_sources(dmrg_qops PRIVATE src/qops/cuda_stub.cpp)
  target_sources(dmrg_mpo PRIVATE src/mpo/cuda_matvec_stub.cpp)
  if(NOT USE_CUDA AND NOT USE_HIP)
    message(STATUS "GPU backend: OFF (CPU-only stubs)")
  endif()
endif()

# --- Python bindings (nanobind): one module per engine -----------------------
find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)

# Locate nanobind's CMake config shipped with the installed pip package.
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_dmrg_mpo src/mpo/bindings_mpo.cpp)
target_link_libraries(_dmrg_mpo PRIVATE dmrg_mpo)

nanobind_add_module(_dmrg_qops src/qops/bindings_qops.cpp)
target_link_libraries(_dmrg_qops PRIVATE dmrg_qops)

# --- Tests -------------------------------------------------------------------
enable_testing()
add_subdirectory(tests)
