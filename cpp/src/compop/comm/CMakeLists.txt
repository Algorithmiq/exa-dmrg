target_sources(
  compop
  PRIVATE
    commledger.cpp
    gpu_layout.cpp
    mpi.cpp
    mpi_ops.cpp
)

# mpi_layer.cpp is the engine's one source that includes mpi.h. A source build compiles it into
# compop, against the MPI that FindMPI found. A wheel build (EXA_DMRG_MPI_ABIS) compiles it once per
# MPI ABI family, as the object library compop_mpi_<abi>, which the bindings link into that family's
# extension: compop, a shared library there, has no MPI, and the extension sets its layer as it
# loads.
if(EXA_DMRG_MPI_ABIS)
  foreach(_abi IN LISTS EXA_DMRG_MPI_ABI_NAMES)
    add_library(compop_mpi_${_abi} OBJECT mpi_layer.cpp)
    # what compop compiles its own sources with: the header directories, and the definitions
    # that select the backends (COMPOP_HIP, ...)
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
    target_link_libraries(compop_mpi_${_abi} PUBLIC exa_dmrg_mpi_${_abi})
    set_target_properties(
      compop_mpi_${_abi}
      PROPERTIES
        POSITION_INDEPENDENT_CODE
          ON
    )
    exa_dmrg_configure_target(compop_mpi_${_abi})
  endforeach()
else()
  target_sources(compop PRIVATE mpi_layer.cpp)
  # the engine falls back on its own layer, so that the C++ tests need not set one
  target_compile_definitions(compop PRIVATE COMPOP_LINKED_MPI)
  target_link_libraries(compop PUBLIC MPI::MPI_CXX)
endif()
