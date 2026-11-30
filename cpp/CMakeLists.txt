# The engine (compop) and its dependencies. The library has no Python: bindings/ wraps it,
# tests/ tests it.
# --- The engine ------------------------------------------------------------------
# compop: the complementary-operator DMRG engine (block-sparse, CPU and GPU, MPI), one directory
# per component under cpp/include/compop and cpp/src/compop. The MPO/MPS engine in packages/mpo/ is a separate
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
# cpp/include/ holds the component headers; cpp/src/ the headers private to the engine.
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
)
# src/compop/comm/mpi.cpp is the one source that includes mpi.h. A source build compiles it into
# compop, against the MPI that FindMPI found. A wheel build (GPU_DMRG_MPI_ABIS) compiles it once per
# MPI ABI family, as the object library compop_mpi_<abi>, which the bindings link into that
# family's extension; compop itself then has no MPI.
if(GPU_DMRG_MPI_ABIS)
  foreach(_abi IN LISTS GPU_DMRG_MPI_ABI_NAMES)
    add_library(compop_mpi_${_abi} OBJECT src/compop/comm/mpi.cpp)
    # what compop compiles its own sources with: the header directories, and the definitions
    # that select the backends (COMPOP_USE_NCCL, ...)
    target_include_directories(
      compop_mpi_${_abi}
      PRIVATE
        $<TARGET_PROPERTY:compop,INCLUDE_DIRECTORIES>
    )
    target_compile_definitions(
      compop_mpi_${_abi}
      PRIVATE
        $<TARGET_PROPERTY:compop,COMPILE_DEFINITIONS>
    )
    target_compile_features(compop_mpi_${_abi} PUBLIC cxx_std_20)
    target_link_libraries(
      compop_mpi_${_abi}
      PUBLIC
        OpenMP::OpenMP_CXX
        gpu_dmrg_mpi_${_abi}
    )
    set_target_properties(
      compop_mpi_${_abi}
      PROPERTIES
        POSITION_INDEPENDENT_CODE
          ON
    )
    gpu_dmrg_configure_target(compop_mpi_${_abi})
  endforeach()
else()
  target_sources(compop PRIVATE src/compop/comm/mpi.cpp)
  target_link_libraries(compop PUBLIC MPI::MPI_CXX)
endif()
set_target_properties(
  compop
  PROPERTIES
    POSITION_INDEPENDENT_CODE
      ON
)
add_library(gpu_dmrg::core ALIAS compop)
gpu_dmrg_configure_target(compop)

# --- GPU backend, optional ------------------------------------------------------
# src/compop/backend/gpu holds every source with vendor GPU code (device runtime, transfers,
# kernels, collectives, residency and the device executors); they reach the vendor libraries only
# through backend/gpu/port.hpp. Built when a CUDA toolkit is present; otherwise
# backend/host/gpu_stub.cpp keeps the symbols defined so CPU-only builds still link.
if(GPU_DMRG_USE_CUDA AND CMAKE_CUDA_COMPILER)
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
        "${GPU_DMRG_CUDA_ARCH}"
  )
  # The architectures of the device code, CMake's keywords (native, all, all-major) replaced by
  # their lists, for the capability check of gpu_capability_error (backend/gpu/device.cu): a run
  # on a GPU the build has no code for stops with its name instead of failing in a kernel.
  set(_cuda_architectures "")
  foreach(_arch IN LISTS GPU_DMRG_CUDA_ARCH)
    if(_arch STREQUAL "native")
      list(APPEND _cuda_architectures ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
    elseif(_arch STREQUAL "all")
      list(APPEND _cuda_architectures ${CMAKE_CUDA_ARCHITECTURES_ALL})
    elseif(_arch STREQUAL "all-major")
      list(APPEND _cuda_architectures ${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR})
    else()
      list(APPEND _cuda_architectures ${_arch})
    endif()
  endforeach()
  message(
    STATUS
    "CUDA architectures of the device code: ${_cuda_architectures}"
  )
  # rewritten only when the list changes, so a reconfigure recompiles nothing
  file(
    CONFIGURE
    OUTPUT
      "${CMAKE_CURRENT_BINARY_DIR}/generated/compop/backend/gpu/cuda_architectures.hpp"
    CONTENT
      [=[// Generated by cpp/CMakeLists.txt from GPU_DMRG_CUDA_ARCH; included by backend/gpu/device.cu only.
#pragma once

#include <string_view>

namespace compop::configured {
inline constexpr std::string_view cuda_architectures = "@_cuda_architectures@";
} // namespace compop::configured
]=]
    @ONLY
  )
  target_include_directories(
    compop
    PRIVATE
      "${CMAKE_CURRENT_BINARY_DIR}/generated"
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
    "CUDA backend: ON (${CMAKE_CUDA_COMPILER}), arch=${GPU_DMRG_CUDA_ARCH}"
  )
else()
  target_sources(compop PRIVATE src/compop/backend/host/gpu_stub.cpp)
  message(STATUS "CUDA backend: OFF (CPU-only stubs)")
endif()

# --- compop_gemm_replay ---------------------------------------------------------
# Replays the matvec GEMMs of a COMPOP_GEMM_DUMP file on one GPU (tools/gemm_replay). cuTENSOR is
# optional: -DCUTENSOR_ROOT=<install> (or $EBROOTCUTENSOR) adds the block-sparse variants. Not in
# the wheels: it links compop, which has no MPI there.
if(GPU_DMRG_USE_CUDA AND CMAKE_CUDA_COMPILER AND NOT GPU_DMRG_MPI_ABIS)
  add_executable(
    compop_gemm_replay
    ${PROJECT_SOURCE_DIR}/tools/gemm_replay/gemm_replay.cpp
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
        "${GPU_DMRG_CUDA_ARCH}"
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
