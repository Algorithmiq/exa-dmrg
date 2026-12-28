# The MPO/MPS engine: a Block2-like CPU DMRG (bipartite MPO construction, dense and block-sparse
# sweeps, SZ symmetry). Built only with EXA_DMRG_BUILD_MPO=ON. It carries its own copy of the
# numerics it needs (mpo/core) in its own namespace, so the main engine can change without touching
# it.

add_library(
  mpo_core
  STATIC
  src/core/matrix.cpp
  src/core/fcidump.cpp
  src/core/linalg.cpp
  src/core/site.cpp
  src/core/block_matrix.cpp
  src/core/full_hamiltonian.cpp
)
target_include_directories(mpo_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(mpo_core PUBLIC cxx_std_20)
target_link_libraries(
  mpo_core
  PUBLIC
    exa_dmrg::lapack
    OpenMP::OpenMP_CXX
)
set_target_properties(
  mpo_core
  PROPERTIES
    POSITION_INDEPENDENT_CODE
      ON
)

add_library(
  dmrg_mpo
  STATIC
  src/bipartite.cpp
  src/mpo.cpp
  src/mps.cpp
  src/dmrg.cpp
  src/dmrg_bs.cpp
)
target_link_libraries(dmrg_mpo PUBLIC mpo_core)
set_target_properties(
  dmrg_mpo
  PROPERTIES
    POSITION_INDEPENDENT_CODE
      ON
)

# The Python module needs nanobind, which the main build only looks for in the wheel build. A
# Python without nanobind builds the C++ library and its tests only. Neither in the build tree of
# the extension, whose Python is uv's isolated build environment, deleted after the build.
if(NOT SKBUILD AND NOT nanobind_FOUND)
  find_package(
    Python
    3.11
    COMPONENTS
      Interpreter
      Development.Module
  )
  if(Python_FOUND)
    execute_process(
      COMMAND
        "${Python_EXECUTABLE}" -m nanobind --cmake_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE
      OUTPUT_VARIABLE nanobind_ROOT
      RESULT_VARIABLE _mpo_nanobind_result
      ERROR_QUIET
    )
    if(_mpo_nanobind_result EQUAL 0)
      find_package(nanobind CONFIG REQUIRED)
    endif()
  endif()
endif()
if(nanobind_FOUND AND NOT SKBUILD)
  nanobind_add_module(_dmrg_mpo src/bindings_mpo.cpp)
  target_link_libraries(_dmrg_mpo PRIVATE dmrg_mpo)
else()
  message(
    STATUS
    "MPO engine: no Python module and no Python tests (no nanobind, or the extension's build)"
  )
endif()

# --- Tests (ctest label: mpo) ------------------------------------------------
# The C++ tests need Catch2, which the main build finds with EXA_DMRG_BUILD_TESTS.
if(EXA_DMRG_BUILD_TESTS)
  set(MPO_DATA ${CMAKE_CURRENT_SOURCE_DIR}/tests/data)

  # The Catch2 test tests/test_<name>.cpp: a ctest test per test case, named mpo_<name>.<test case>,
  # labelled mpo (exa_dmrg_catch_tests of cmake/CatchTests.cmake). It reads the fixtures of
  # tests/data through tests/test_support.hpp. ENVIRONMENT sets variables for every case, PROPERTIES
  # one-valued test properties.
  function(mpo_test name)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "ENVIRONMENT;PROPERTIES")
    add_executable(test_${name} tests/test_${name}.cpp)
    target_include_directories(
      test_${name}
      PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(
      test_${name}
      PRIVATE
        dmrg_mpo
        Catch2::Catch2WithMain
    )
    target_compile_definitions(
      test_${name}
      PRIVATE
        EXA_DMRG_TEST_DATA_DIR="${MPO_DATA}"
    )
    exa_dmrg_catch_tests(
      test_${name}
      PREFIX "mpo_${name}."
      LABELS mpo
      ENVIRONMENT ${arg_ENVIRONMENT}
      PROPERTIES ${arg_PROPERTIES}
    )
  endfunction()

  # MPS data structure: product states, quantum-number flow, overlap and norm.
  mpo_test(mps)
  # The BLAS thread count leaves the OpenMP thread count as it is.
  mpo_test(
    blas_threads
    ENVIRONMENT "OMP_NUM_THREADS=3"
    PROPERTIES ENVIRONMENT_MODIFICATION "OPENBLAS_NUM_THREADS=unset:"
  )
  # QC Hamiltonian MPO: algebra primitives, and the contraction equals the full H.
  mpo_test(mpo)
  # Analytic one-electron fork MPO against the full one-electron Hamiltonian.
  mpo_test(h1_mpo)
  # Bipartite maximum matching and minimum vertex cover (the optimal MPO build).
  mpo_test(bipartite)
  # Folded complementary-operator MPO: the contraction equals the full H with a compact bond.
  mpo_test(comp_mpo)
  # Consistent quantum numbers on the MPO bonds.
  mpo_test(mpo_qn)
  # MPO compression: lossless and bond-dimension reducing.
  mpo_test(mpo_compress)
  # Block-sparse engine: <det|H|det> against the dense full Hamiltonian.
  mpo_test(dmrg_bs)
  # Two-site DMRG ground-state energy against PySCF FCI.
  mpo_test(dmrg)
endif()

if(TARGET _dmrg_mpo)
  set(MPO_PYTHONPATH "$<TARGET_FILE_DIR:_dmrg_mpo>")
  if(NOT "$ENV{PYTHONPATH}" STREQUAL "")
    set(MPO_PYTHONPATH "${MPO_PYTHONPATH}:$ENV{PYTHONPATH}")
  endif()
  # The extension imports and runs.
  add_test(
    NAME mpo_python_import
    COMMAND
      ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_import.py
  )
  # End to end from Python: FCIDUMP and PySCF to a DMRG energy.
  add_test(
    NAME mpo_python_driver
    COMMAND
      ${Python_EXECUTABLE} -m pytest -q
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_driver.py
  )
  set_tests_properties(
    mpo_python_import
    mpo_python_driver
    PROPERTIES
      LABELS
        mpo
      ENVIRONMENT
        "PYTHONPATH=${MPO_PYTHONPATH}"
  )
endif()
