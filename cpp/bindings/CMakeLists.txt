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
# site-packages as gpu_dmrg/. The CUDA 12 wheels have a directory per library, the CUDA 13 ones
# share nvidia/cu13/lib; NCCL has its own in both.
set(_cuda_wheel_rpaths "")
if(GPU_DMRG_CUDA_WHEELS STREQUAL "cu12")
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
elseif(GPU_DMRG_CUDA_WHEELS STREQUAL "cu13")
  list(
    APPEND _cuda_wheel_rpaths
    "$ORIGIN/../nvidia/cu13/lib"
    "$ORIGIN/../nvidia/nccl/lib"
  )
elseif(GPU_DMRG_CUDA_WHEELS)
  message(
    FATAL_ERROR
    "GPU_DMRG_CUDA_WHEELS is '${GPU_DMRG_CUDA_WHEELS}': cu12, cu13 or empty"
  )
endif()

#[=[
gpu_dmrg_add_core(<target> <output-name> [<library>...])

The extension: the bindings, the engine and the given libraries, installed in gpu_dmrg/ as
<output-name> plus the extension's suffix.
#]=]
function(gpu_dmrg_add_core target output_name)
  # split mode: the module finds the compiled part of nanobind in `nanobind-backend` at run time
  nanobind_add_module(${target} BACKEND_MODULE nanobind_backend module.cpp)
  target_link_libraries(
    ${target}
    PRIVATE
      gpu_dmrg::core
      ${ARGN}
  )
  gpu_dmrg_configure_target(${target})
  set_target_properties(
    ${target}
    PROPERTIES
      OUTPUT_NAME
        "${output_name}"
      INSTALL_RPATH
        "${_cuda_wheel_rpaths}"
  )
  # gpu_dmrg/, not SKBUILD_PROJECT_NAME: the CUDA wheels are other packages of the same module
  install(TARGETS ${target} LIBRARY DESTINATION gpu_dmrg)
endfunction()

if(GPU_DMRG_MPI_ABIS)
  # One extension per MPI ABI family, as mpi4py's wheels have: _core.mpich and _core.openmpi.
  # gpu_dmrg/_mpi_abi.py imports the one that matches the MPI library mpi4py finds, as
  # gpu_dmrg._core.
  foreach(_abi IN LISTS GPU_DMRG_MPI_ABI_NAMES)
    gpu_dmrg_add_core(_core_${_abi} "_core.${_abi}" compop_mpi_${_abi})
    if(APPLE)
      set_property(
        TARGET
          _core_${_abi}
        APPEND
        PROPERTY
          INSTALL_RPATH
            ${GPU_DMRG_MACOS_MPI_RPATHS}
      )
    endif()
  endforeach()
else()
  gpu_dmrg_add_core(_core _core)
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
    install(TARGETS compop_gemm_replay RUNTIME DESTINATION gpu_dmrg)
  endif()
endif()

# gpu_dmrg_scf, the compatibility shim of the PySCF interface, is the one top-level module
install(
  FILES
    "${PROJECT_SOURCE_DIR}/src/gpu_dmrg_scf.py"
  DESTINATION "${SKBUILD_PLATLIB_DIR}"
)
