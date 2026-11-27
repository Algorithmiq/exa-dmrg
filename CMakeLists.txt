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

# --- The engine ------------------------------------------------------------------
# compop: the complementary-operator DMRG engine (block-sparse, CPU and GPU, MPI), one directory
# per component under include/compop and src/compop. The MPO/MPS engine in mpo/ is a separate
# subproject (GPU_DMRG_BUILD_MPO).
add_library(
  compop
  STATIC
  src/compop/algebra/comp_pq_forming.cpp
  src/compop/algebra/dotblocks_build.cpp
  src/compop/algebra/dotblocks_project.cpp
  src/compop/algebra/recipe_reduce.cpp
  src/compop/algebra/recipes_su2.cpp
  src/compop/algebra/recipes_u1.cpp
  src/compop/api/session.cpp
  src/compop/backend/memory.cpp
  src/compop/comm/commledger.cpp
  src/compop/comm/gpu_layout.cpp
  src/compop/comm/mpi.cpp
  src/compop/comm/mpi_ops.cpp
  src/compop/core/block_matrix.cpp
  src/compop/core/blocksparse.cpp
  src/compop/core/blockvec.cpp
  src/compop/core/coupled.cpp
  src/compop/core/explicit_su2.cpp
  src/compop/core/fcidump.cpp
  src/compop/core/full_hamiltonian.cpp
  src/compop/core/linalg.cpp
  src/compop/core/matrix.cpp
  src/compop/core/operand_id.cpp
  src/compop/core/reorder.cpp
  src/compop/core/site.cpp
  src/compop/core/site_su2.cpp
  src/compop/core/symmetry.cpp
  src/compop/core/wigner.cpp
  src/compop/decimate/renorm_bs.cpp
  src/compop/dist/dist_1d.cpp
  src/compop/dist/dist_2d.cpp
  src/compop/dist/s_split.cpp
  src/compop/heff/comp.cpp
  src/compop/heff/comp_build.cpp
  src/compop/heff/comp_h.cpp
  src/compop/heff/comp_s.cpp
  src/compop/heff/comp_s_columns.cpp
  src/compop/heff/matvec_su2.cpp
  src/compop/matvec/budget.cpp
  src/compop/matvec/chains.cpp
  src/compop/matvec/comp_plan.cpp
  src/compop/matvec/compiler.cpp
  src/compop/matvec/estimate.cpp
  src/compop/matvec/expand_su2.cpp
  src/compop/matvec/expand_u1.cpp
  src/compop/matvec/gemm_dump.cpp
  src/compop/matvec/host_exec.cpp
  src/compop/matvec/matvec.cpp
  src/compop/matvec/plan_hash.cpp
  src/compop/matvec/psi_layout.cpp
  src/compop/matvec/schedule.cpp
  src/compop/matvec/term_cost.cpp
  src/compop/measure/abelian_view.cpp
  src/compop/measure/element.cpp
  src/compop/measure/observable.cpp
  src/compop/measure/operator_source.cpp
  src/compop/measure/pair_entropy.cpp
  src/compop/measure/rdm12.cpp
  src/compop/measure/sink.cpp
  src/compop/measure/spin_entropy.cpp
  src/compop/memory/capacity.cpp
  src/compop/memory/forecast.cpp
  src/compop/memory/planner.cpp
  src/compop/memory/query.cpp
  src/compop/memory/report.cpp
  src/compop/memory/run_memory.cpp
  src/compop/renorm/estimate.cpp
  src/compop/renorm/grow_gpu.cpp
  src/compop/renorm/grow_host.cpp
  src/compop/renorm/grow_su2.cpp
  src/compop/solver/bond_solve.cpp
  src/compop/solver/davidson.cpp
  src/compop/solver/davidson_host.cpp
  src/compop/state/mps.cpp
  src/compop/state/overlap.cpp
  src/compop/state/uncouple_su2.cpp
  src/compop/store/async_ooc.cpp
  src/compop/store/block_pager.cpp
  src/compop/store/estimate.cpp
  src/compop/store/operand.cpp
  src/compop/store/renorm_block.cpp
  src/compop/store/serialize.cpp
  src/compop/sweep/bond_memory.cpp
  src/compop/sweep/bond_ops.cpp
  src/compop/sweep/bond_step.cpp
  src/compop/sweep/chain_store.cpp
  src/compop/sweep/checkpoint.cpp
  src/compop/sweep/convergence.cpp
  src/compop/sweep/driver.cpp
  src/compop/sweep/noise.cpp
  src/compop/sweep/retained.cpp
  src/compop/sweep/run_setup.cpp
  src/compop/sweep/seed.cpp
  src/compop/sweep/start_state.cpp
  src/compop/sweep/su2_report.cpp
  src/compop/sweep/sweep_forecast.cpp
  src/compop/sweep/sweep_prof.cpp
  src/compop/sweep/warmup.cpp
  src/compop/util/bsprof.cpp
  src/compop/util/config.cpp
  src/compop/util/cprof.cpp
  src/compop/util/rssmark.cpp
  src/compop/util/run_context.cpp
)
# include/ holds the component headers; src/ the headers private to the engine.
target_include_directories(
  compop
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_features(compop PUBLIC cxx_std_20)
target_link_libraries(
  compop
  PUBLIC
    ${OPENBLAS_LIB}
    OpenMP::OpenMP_CXX
    MPI::MPI_CXX
)
set_target_properties(
  compop
  PROPERTIES
    POSITION_INDEPENDENT_CODE
      ON
)

# --- GPU backend, optional ------------------------------------------------------
# src/compop/backend/gpu holds every source with vendor GPU code (device runtime, transfers,
# kernels, collectives, residency and the device executors); they reach the vendor libraries only
# through backend/gpu/port.hpp. Built when a CUDA toolkit is present; otherwise
# backend/host/gpu_stub.cpp keeps the symbols defined so CPU-only builds still link.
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
  target_sources(
    compop
    PRIVATE
      src/compop/backend/gpu/runtime.cpp
      src/compop/backend/gpu/alloc.cpp
      src/compop/backend/gpu/device.cu
      src/compop/backend/gpu/kernels.cu
      src/compop/backend/gpu/pool.cu
      src/compop/backend/gpu/transfer.cu
      src/compop/backend/gpu/device_coll.cu
      src/compop/backend/gpu/residency.cu
      src/compop/backend/gpu/resident_exec.cu
      src/compop/backend/gpu/comp_bs.cu
      src/compop/backend/gpu/davidson.cu
      src/compop/backend/gpu/overlap.cu
  )
  target_link_libraries(
    compop
    PUBLIC
      CUDA::cublas
      CUDA::cusolver
      CUDA::cudart
  )
  set_target_properties(
    compop
    PROPERTIES
      CUDA_ARCHITECTURES
        "${DMRG_CUDA_ARCH}"
  )
  # NCCL (optional): NVLink/GPUDirect GPU collectives, independent of the MPI's CUDA-awareness — the
  # transport for the device-region S/σ reductions. Auto-detected; the code
  # falls back to CUDA-aware MPI / host-staging when absent. -DUSE_NCCL=OFF to force it off.
  option(
    USE_NCCL
    "Use NCCL for the device GPU collectives (falls back to MPI when off/absent)"
    ON
  )
  find_library(NCCL_LIB NAMES nccl HINTS ${CUDAToolkit_LIBRARY_DIR})
  find_path(NCCL_INCLUDE NAMES nccl.h HINTS ${CUDAToolkit_INCLUDE_DIRS})
  if(USE_NCCL AND NCCL_LIB AND NCCL_INCLUDE)
    target_link_libraries(compop PUBLIC ${NCCL_LIB})
    target_include_directories(compop PRIVATE ${NCCL_INCLUDE})
    target_compile_definitions(compop PRIVATE COMPOP_USE_NCCL)
    message(STATUS "NCCL: ON (${NCCL_LIB})")
  else()
    message(
      STATUS
      "NCCL: OFF (device collectives via CUDA-aware MPI / host staging)"
    )
  endif()
  # The grow's host-side marshalling in the executor (staging-concat before the bulk H2D, output-split
  # after the D2H) is embarrassingly parallel per operator block and dominates the grow host-prep at
  # scale. Forward -fopenmp to nvcc's host compiler so those `#pragma omp` loops thread: the
  # OpenMP::OpenMP_CXX interface flag is gated on COMPILE_LANGUAGE:CXX, so the .cu host pass misses it
  # (the runtime, libgomp, is already linked through OpenMP::OpenMP_CXX).
  target_compile_options(
    compop
    PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>
  )
  message(
    STATUS
    "CUDA backend: ON (${CMAKE_CUDA_COMPILER}), arch=${DMRG_CUDA_ARCH}"
  )
else()
  target_sources(compop PRIVATE src/compop/backend/host/gpu_stub.cpp)
  message(STATUS "CUDA backend: OFF (CPU-only stubs)")
endif()

# --- compop_gemm_replay ---------------------------------------------------------
# Replays the matvec GEMMs of a COMPOP_GEMM_DUMP file on one GPU (tools/gemm_replay). cuTENSOR is
# optional: -DCUTENSOR_ROOT=<install> (or $EBROOTCUTENSOR) adds the block-sparse variants.
if(USE_CUDA AND CMAKE_CUDA_COMPILER)
  add_executable(
    compop_gemm_replay
    tools/gemm_replay/gemm_replay.cpp
    src/compop/backend/gpu/gemm_replay.cu
  )
  target_include_directories(
    compop_gemm_replay
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
  )
  target_link_libraries(
    compop_gemm_replay
    PRIVATE
      compop
      CUDA::cublas
      CUDA::cublasLt
      CUDA::cudart
  )
  set_target_properties(
    compop_gemm_replay
    PROPERTIES
      CUDA_ARCHITECTURES
        "${DMRG_CUDA_ARCH}"
  )
  set(
    CUTENSOR_ROOT
    "$ENV{EBROOTCUTENSOR}"
    CACHE PATH
    "cuTENSOR install for compop_gemm_replay"
  )
  find_library(
    CUTENSOR_LIB
    NAMES
      cutensor
    HINTS
      ${CUTENSOR_ROOT}/lib
      ${CUTENSOR_ROOT}/lib64
    NO_DEFAULT_PATH
  )
  find_path(
    CUTENSOR_INCLUDE
    NAMES
      cutensor.h
    HINTS
      ${CUTENSOR_ROOT}/include
    NO_DEFAULT_PATH
  )
  if(CUTENSOR_LIB AND CUTENSOR_INCLUDE)
    target_compile_definitions(compop_gemm_replay PRIVATE COMPOP_HAVE_CUTENSOR)
    target_include_directories(compop_gemm_replay PRIVATE ${CUTENSOR_INCLUDE})
    target_link_libraries(compop_gemm_replay PRIVATE ${CUTENSOR_LIB})
    message(STATUS "compop_gemm_replay: cuTENSOR ${CUTENSOR_LIB}")
  endif()
endif()

# --- Python bindings (nanobind) ----------------------------------------------
find_package(
  Python
  3.10
  COMPONENTS
    Interpreter
    Development.Module
  REQUIRED
)

# Locate nanobind's CMake config shipped with the installed pip package.
execute_process(
  COMMAND
    "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE nanobind_ROOT
)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_compop src/compop/api/bindings.cpp)
target_link_libraries(_compop PRIVATE compop)

# --- Tests -------------------------------------------------------------------
enable_testing()
add_subdirectory(tests)

# --- The MPO/MPS engine (optional, CPU) -----------------------------------------
option(GPU_DMRG_BUILD_MPO "Build the MPO/MPS engine in mpo/ and its tests" OFF)
if(GPU_DMRG_BUILD_MPO)
  add_subdirectory(mpo)
endif()
