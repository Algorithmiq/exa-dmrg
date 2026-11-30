# The engine (compop), the bindings that wrap it and its tests. The library has no Python:
# bindings/ wraps it, tests/ tests it.
# compop: the complementary-operator DMRG engine (block-sparse, CPU and GPU, MPI), one directory per
# component under include/compop (the public headers) and src/compop (the sources and the headers
# private to the engine); each directory adds its own files to the target. The MPO/MPS engine in
# packages/mpo/ is a separate subproject (GPU_DMRG_BUILD_MPO).
add_library(compop STATIC)
add_library(gpu_dmrg::core ALIAS compop)
target_compile_features(compop PUBLIC cxx_std_20)
target_link_libraries(
  compop
  PUBLIC
    ${OPENBLAS_LIB}
    OpenMP::OpenMP_CXX
)
set_target_properties(
  compop
  PROPERTIES
    POSITION_INDEPENDENT_CODE
      ON
)
gpu_dmrg_configure_target(compop)

add_subdirectory(include/compop)
add_subdirectory(src/compop)

if(SKBUILD)
  add_subdirectory(bindings)
endif()

if(GPU_DMRG_BUILD_TESTS)
  add_subdirectory(tests)
endif()
