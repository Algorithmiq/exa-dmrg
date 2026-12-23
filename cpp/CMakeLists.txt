# The engine (compop), the bindings that wrap it and its tests. The library has no Python:
# bindings/ wraps it, tests/ tests it.
# compop: the complementary-operator DMRG engine (block-sparse, CPU and GPU, MPI), one directory per
# component under include/compop (the public headers) and src/compop (the sources and the headers
# private to the engine); each directory adds its own files to the target. The MPO/MPS engine in
# packages/mpo/ is a separate subproject (EXA_DMRG_BUILD_MPO).
# A source build links the engine statically, with its MPI. A wheel build (EXA_DMRG_MPI_ABIS) makes
# it a shared library without MPI, which every MPI variant of the extension loads, so that the wheel
# has it once.
if(EXA_DMRG_MPI_ABIS)
  add_library(compop SHARED)
else()
  add_library(compop STATIC)
endif()
add_library(exa_dmrg::core ALIAS compop)
# COMPOP_API marks what the shared engine exports, what the extension calls; the rest stays hidden
# (CMAKE_CXX_VISIBILITY_PRESET, CMAKE_CUDA_VISIBILITY_PRESET). CMake writes it in
# compop/util/export.hpp in the build tree, at configure time. COMPOP_STATIC_DEFINE leaves it empty
# in a static engine, so that the extension exports nothing of the engine.
include(GenerateExportHeader)
generate_export_header(
  compop
  BASE_NAME compop
  EXPORT_MACRO_NAME COMPOP_API
  EXPORT_FILE_NAME ${CMAKE_CURRENT_BINARY_DIR}/include/compop/util/export.hpp
)
if(NOT EXA_DMRG_MPI_ABIS)
  target_compile_definitions(compop PUBLIC COMPOP_STATIC_DEFINE)
endif()
target_compile_features(compop PUBLIC cxx_std_20)
target_link_libraries(
  compop
  PUBLIC
    exa_dmrg::lapack
    OpenMP::OpenMP_CXX
    # dladdr (util/rssmark.cpp) lives in libdl before glibc 2.34
    ${CMAKE_DL_LIBS}
)
set_target_properties(
  compop
  PROPERTIES
    POSITION_INDEPENDENT_CODE
      ON
)
exa_dmrg_configure_target(compop)

add_subdirectory(include/compop)
add_subdirectory(src/compop)

# scikit-build-core builds the extension; the preset sonar configures it for its compile commands
option(
  EXA_DMRG_BUILD_BINDINGS
  "Configure the extension outside scikit-build-core (needs nanobind_DIR)"
  OFF
)
if(SKBUILD OR EXA_DMRG_BUILD_BINDINGS)
  add_subdirectory(bindings)
endif()

if(EXA_DMRG_BUILD_TESTS)
  add_subdirectory(tests)
endif()
