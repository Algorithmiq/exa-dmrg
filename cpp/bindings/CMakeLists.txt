find_package(
  Python
  3.11
  REQUIRED
  COMPONENTS
    Interpreter
    Development.Module
    ${SKBUILD_SABI_COMPONENT}
)
find_package(nanobind CONFIG REQUIRED)

# Where the CUDA wheels find the CUDA libraries: in NVIDIA's wheels, installed in the same
# site-packages as exa_dmrg/. The CUDA 12 wheels have a directory per library, the CUDA 13 ones
# share nvidia/cu13/lib; NCCL has its own in both.
set(_cuda_wheel_rpaths "")
if(EXA_DMRG_CUDA_WHEELS STREQUAL "cu12")
  foreach(
    _library
    cublas
    cuda_runtime
    cusolver
    cusparse
    nccl
    nvjitlink
  )
    list(APPEND _cuda_wheel_rpaths "$ORIGIN/../nvidia/${_library}/lib")
  endforeach()
elseif(EXA_DMRG_CUDA_WHEELS STREQUAL "cu13")
  list(
    APPEND _cuda_wheel_rpaths
    "$ORIGIN/../nvidia/cu13/lib"
    "$ORIGIN/../nvidia/nccl/lib"
  )
elseif(EXA_DMRG_CUDA_WHEELS)
  message(
    FATAL_ERROR
    "EXA_DMRG_CUDA_WHEELS is '${EXA_DMRG_CUDA_WHEELS}': cu12, cu13 or empty"
  )
endif()

#[=[
exa_dmrg_add_core(<target> <output-name> [<library>...])

The extension: the bindings, the engine and the given libraries, installed in exa_dmrg/ as
<output-name> plus the extension's suffix.
#]=]
function(exa_dmrg_add_core target output_name)
  # split mode: the module finds the compiled part of nanobind in `nanobind-backend` at run time
  nanobind_add_module(${target} BACKEND_MODULE nanobind_backend module.cpp)
  target_link_libraries(
    ${target}
    PRIVATE
      exa_dmrg::core
      ${ARGN}
  )
  exa_dmrg_configure_target(${target})
  set_target_properties(
    ${target}
    PROPERTIES
      OUTPUT_NAME
        "${output_name}"
      INSTALL_RPATH
        "${_cuda_wheel_rpaths}"
  )
  # exa_dmrg/, not SKBUILD_PROJECT_NAME: the CUDA wheels are other packages of the same module
  install(TARGETS ${target} LIBRARY DESTINATION exa_dmrg)
endfunction()

if(EXA_DMRG_MPI_ABIS)
  # One extension per MPI ABI family, as mpi4py's wheels have: _core.mpich and _core.openmpi.
  # exa_dmrg/_mpi_abi.py imports the one that matches the MPI library mpi4py finds, as
  # exa_dmrg._core. Each is the bindings and the MPI layer of its family (comm/mpi_layer.cpp); the
  # engine, libcompop, is installed once next to them, in exa_dmrg/.
  if(APPLE)
    set(_module_dir "@loader_path")
  else()
    set(_module_dir "$ORIGIN")
  endif()
  set_target_properties(
    compop
    PROPERTIES
      INSTALL_RPATH
        "${_cuda_wheel_rpaths}"
  )
  install(TARGETS compop LIBRARY DESTINATION exa_dmrg)
  foreach(_abi IN LISTS EXA_DMRG_MPI_ABI_NAMES)
    exa_dmrg_add_core(_core_${_abi} "_core.${_abi}" compop_mpi_${_abi})
    set_property(
      TARGET
        _core_${_abi}
      APPEND
      PROPERTY
        INSTALL_RPATH
          "${_module_dir}"
    )
    if(APPLE)
      set_property(
        TARGET
          _core_${_abi}
        APPEND
        PROPERTY
          INSTALL_RPATH
            ${EXA_DMRG_MACOS_MPI_RPATHS}
      )
    endif()
  endforeach()
else()
  exa_dmrg_add_core(_core _core)
  # A source build: the installed module keeps the RPATHs to the libraries it was linked with
  # (OpenBLAS, MPI, CUDA).
  set_target_properties(
    _core
    PROPERTIES
      INSTALL_RPATH_USE_LINK_PATH
        ON
  )
  # The GEMM replay tool goes next to the module, where tests/test_gemm_dump.py looks for it. Only
  # a CUDA build has it, and the wheels never do (cpp/CMakeLists.txt).
  if(TARGET compop_gemm_replay)
    set_target_properties(
      compop_gemm_replay
      PROPERTIES
        INSTALL_RPATH_USE_LINK_PATH
          ON
    )
    install(TARGETS compop_gemm_replay RUNTIME DESTINATION exa_dmrg)
  endif()
endif()
