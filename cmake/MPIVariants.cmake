# MPI variants of the extension, for the wheels
# ==============================================
#
# A wheel can't link the MPI of the machine it runs on: it is built elsewhere. mpi4py's wheels
# solve this with one extension per MPI ABI family, and load the one that matches the MPI library
# they find at run time. The extension does the same: EXA_DMRG_MPI_ABIS names the families to
# build, each with the prefix of an MPI installation to compile against, as ';'-separated
# <abi>=<prefix> entries:
#
#   -DEXA_DMRG_MPI_ABIS="mpich=/opt/mpi/mpich;openmpi=/opt/mpi/openmpi"
#
# "mpich" is the ABI of MPICH, Intel MPI, MVAPICH and Cray MPICH (libmpi.so.12), "openmpi" the
# one of Open MPI (libmpi.so.40). For each, exa_dmrg_mpi_<abi> is an imported target with the
# headers and the library of that prefix. Only cpp/src/compop/comm/mpi_layer.cpp and the bindings'
# cpp/bindings/comm_mpi.cpp include mpi.h, so only they and the rest of the bindings are compiled
# once per family; the engine is compiled once.
#
# Empty (the default, and every source build): the extension links the MPI that FindMPI finds.

include_guard(GLOBAL)

set(
  EXA_DMRG_MPI_ABIS
  ""
  CACHE STRING
  "MPI ABI families to build the extension for, as ';'-separated <abi>=<prefix> entries (wheel builds)"
)

set(EXA_DMRG_MPI_ABI_NAMES "")

# Where macOS MPI installations live (Homebrew, MacPorts, /usr/local), as mpi4py's wheels assume.
# The variants record libmpi as @rpath/..., and search these directories after the MPI library
# that mpi4py has already loaded.
set(
  EXA_DMRG_MACOS_MPI_RPATHS
  /usr/local/lib
  /opt/homebrew/lib
  /opt/local/lib
)

function(_exa_dmrg_add_mpi_variant entry)
  if(NOT entry MATCHES "^(mpich|openmpi)=(.+)$")
    message(
      FATAL_ERROR
      "EXA_DMRG_MPI_ABIS entry '${entry}' is not <abi>=<prefix> with <abi> mpich or openmpi"
    )
  endif()
  set(_abi "${CMAKE_MATCH_1}")
  set(_root "${CMAKE_MATCH_2}")
  if(_abi IN_LIST EXA_DMRG_MPI_ABI_NAMES)
    message(FATAL_ERROR "EXA_DMRG_MPI_ABIS names '${_abi}' twice")
  endif()
  set(_header "${_root}/include/mpi.h")
  if(NOT EXISTS "${_header}")
    message(FATAL_ERROR "EXA_DMRG_MPI_ABIS entry '${entry}': no ${_header}")
  endif()
  # Open MPI's mpi.h defines OPEN_MPI; MPICH's and its derivatives' define MPICH_VERSION
  file(STRINGS "${_header}" _open_mpi REGEX "^#define OPEN_MPI ")
  if(_open_mpi)
    set(_found openmpi)
  else()
    set(_found mpich)
  endif()
  if(NOT _found STREQUAL _abi)
    message(
      FATAL_ERROR
      "EXA_DMRG_MPI_ABIS entry '${entry}': the mpi.h under ${_root}/include is ${_found}'s"
    )
  endif()
  find_library(
    _library
    NAMES
      mpi
    PATHS
      "${_root}/lib"
    NO_DEFAULT_PATH
    NO_CACHE
    REQUIRED
  )
  add_library(exa_dmrg_mpi_${_abi} INTERFACE IMPORTED)
  target_include_directories(
    exa_dmrg_mpi_${_abi}
    SYSTEM
    INTERFACE
      "${_root}/include"
  )
  target_compile_definitions(
    exa_dmrg_mpi_${_abi}
    INTERFACE
      MPICH_SKIP_MPICXX
      OMPI_SKIP_MPICXX
  )
  target_link_libraries(exa_dmrg_mpi_${_abi} INTERFACE "${_library}")
  message(STATUS "MPI variant ${_abi}: ${_library}")
  set(
    EXA_DMRG_MPI_ABI_NAMES
    ${EXA_DMRG_MPI_ABI_NAMES}
    ${_abi}
    PARENT_SCOPE
  )
endfunction()

foreach(_entry IN LISTS EXA_DMRG_MPI_ABIS)
  _exa_dmrg_add_mpi_variant("${_entry}")
endforeach()
