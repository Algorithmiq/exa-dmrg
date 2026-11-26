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

# split mode: the module finds the compiled part of nanobind in `nanobind-backend` at run time
nanobind_add_module(_core BACKEND_MODULE nanobind_backend module.cpp)
target_link_libraries(_core PRIVATE gpu_dmrg::core)
gpu_dmrg_configure_target(_core)

install(TARGETS _core LIBRARY DESTINATION ${SKBUILD_PROJECT_NAME})
# gpu_dmrg_scf, the compatibility shim of the PySCF interface, is the one top-level module
install(
  FILES
    "${PROJECT_SOURCE_DIR}/src/gpu_dmrg_scf.py"
  DESTINATION "${SKBUILD_PLATLIB_DIR}"
)
