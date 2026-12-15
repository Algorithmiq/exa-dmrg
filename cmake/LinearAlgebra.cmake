# BLAS and LAPACK: the target exa_dmrg::lapack, which the engine (cpp/) and the MPO engine
# (packages/mpo/) link.
#
# The engines declare the routines they call themselves (dgemm_, dsyevd_, dgesdd_, cblas_dgemm, and
# cblas_dgemm_batch where the library has it, as MKL does): they need the library, not its headers. They set the thread count of
# OpenBLAS (core/matrix.cpp); another library threads as it does by default.
#
# The library is the first of these that is set or found:
# - EXA_DMRG_LAPACK_LIBRARIES, the libraries as given, for one that CMake can't find, such as the
#   OpenMP build of AlmaLinux's OpenBLAS (/usr/lib64/libopenblaso.so). OPENBLAS_LIB, the variable
#   of the earlier search, is read as EXA_DMRG_LAPACK_LIBRARIES, with a deprecation warning, when
#   it's given (-D, or cmake.define of scikit-build-core); the entry that the earlier search left in
#   the cache of a build tree is dropped.
# - BLA_VENDOR, the variable or the environment variable: FindBLAS and FindLAPACK of that vendor
#   (FlexiBLAS, Intel10_64lp for MKL, NVPL, ...).
# - OpenBLAS's CMake package (lib/cmake/openblas/OpenBLASConfig.cmake, which OpenBLAS, Homebrew,
#   Debian and Ubuntu install), under OpenBLAS_ROOT or CMAKE_PREFIX_PATH.
# - FindBLAS and FindLAPACK of the vendor OpenBLAS: libopenblas under OpenBLAS_ROOT, or on the
#   search path.
#
# A test program then checks that the libraries link, with CBLAS, and solve, and reports which
# OpenBLAS it is and how it threads: a single-threaded OpenBLAS runs the engine's large LAPACK calls
# on one core. A wrong solution (an ILP64 library, for example) stops the configure. When
# cross-compiling without an emulator, the program only links. The module needs
# OpenMP::OpenMP_CXX (find_package(OpenMP) before it).

set(
  EXA_DMRG_LAPACK_LIBRARIES
  ""
  CACHE STRING
  "BLAS and LAPACK libraries to link, instead of searching for them"
)

# install scripts that pass -DOPENBLAS_LIB keep the library they name. The earlier search's
# find_library left a FILEPATH entry in the cache; -D makes an untyped one, cmake.define a STRING
get_property(_openblas_lib_type CACHE OPENBLAS_LIB PROPERTY TYPE)
if(_openblas_lib_type STREQUAL "FILEPATH")
  message(
    STATUS
    "Dropping OPENBLAS_LIB=${OPENBLAS_LIB}, which the earlier search of OpenBLAS cached. To link "
    "that library, set EXA_DMRG_LAPACK_LIBRARIES"
  )
  unset(OPENBLAS_LIB CACHE)
  unset(OPENBLAS_LIB)
endif()
if(OPENBLAS_LIB AND NOT EXA_DMRG_LAPACK_LIBRARIES)
  message(
    DEPRECATION
    "OPENBLAS_LIB is deprecated: set EXA_DMRG_LAPACK_LIBRARIES instead. Linking ${OPENBLAS_LIB}"
  )
  set(EXA_DMRG_LAPACK_LIBRARIES "${OPENBLAS_LIB}")
elseif(OPENBLAS_LIB)
  message(
    DEPRECATION
    "OPENBLAS_LIB is deprecated, and EXA_DMRG_LAPACK_LIBRARIES is set: ignoring OPENBLAS_LIB"
  )
endif()

add_library(exa_dmrg::lapack INTERFACE IMPORTED GLOBAL)

if(EXA_DMRG_LAPACK_LIBRARIES)
  target_link_libraries(exa_dmrg::lapack INTERFACE ${EXA_DMRG_LAPACK_LIBRARIES})
  set(_lapack_source "EXA_DMRG_LAPACK_LIBRARIES")
elseif(DEFINED BLA_VENDOR OR DEFINED ENV{BLA_VENDOR})
  # FindLAPACK finds the BLAS of the same vendor, and LAPACK::LAPACK links it
  find_package(LAPACK REQUIRED)
  target_link_libraries(exa_dmrg::lapack INTERFACE LAPACK::LAPACK)
  # FindBLAS reads the environment variable only when the variable isn't set
  if(DEFINED BLA_VENDOR)
    set(_lapack_source "FindLAPACK, vendor ${BLA_VENDOR}")
  else()
    set(_lapack_source "FindLAPACK, vendor $ENV{BLA_VENDOR}")
  endif()
else()
  # Homebrew's OpenBLAS isn't linked into its prefix
  find_package(
    OpenBLAS
    CONFIG
    QUIET
    HINTS
      /opt/homebrew/opt/openblas
      /usr/local/opt/openblas
  )
  # A CMake build of OpenBLAS sets OpenBLAS_LIBRARY to the library, and OpenBLAS_LIBRARIES to what
  # its target links: OpenMP::OpenMP_C, a target of a language this project doesn't enable. The
  # Makefile build sets OpenBLAS_LIBRARIES to the library.
  set(_openblas_library "")
  if(OpenBLAS_FOUND AND OpenBLAS_LIBRARY)
    set(_openblas_library "${OpenBLAS_LIBRARY}")
  elseif(OpenBLAS_FOUND AND OpenBLAS_LIBRARIES)
    list(GET OpenBLAS_LIBRARIES 0 _openblas_library)
  endif()
  # Debian's and Ubuntu's package of OpenBLAS 0.3.32 names /usr/lib/lib/libopenblas.so, which
  # doesn't exist: FindLAPACK finds the library instead
  if(_openblas_library AND NOT EXISTS "${_openblas_library}")
    message(
      STATUS
      "OpenBLAS's CMake package (${OpenBLAS_DIR}) names ${_openblas_library}, which doesn't "
      "exist: searching with FindLAPACK"
    )
    set(_openblas_library "")
  endif()
  if(_openblas_library)
    target_link_libraries(exa_dmrg::lapack INTERFACE "${_openblas_library}")
    set(_lapack_source "OpenBLAS ${OpenBLAS_VERSION}, ${OpenBLAS_DIR}")
  else()
    # FindBLAS searches CMAKE_PREFIX_PATH: OpenBLAS_ROOT first, for a prefix without the package
    set(_saved_prefix_path "${CMAKE_PREFIX_PATH}")
    foreach(_root IN ITEMS "$ENV{OpenBLAS_ROOT}" "${OpenBLAS_ROOT}")
      if(_root)
        list(PREPEND CMAKE_PREFIX_PATH "${_root}")
      endif()
    endforeach()
    set(BLA_VENDOR OpenBLAS)
    find_package(LAPACK)
    unset(BLA_VENDOR)
    set(CMAKE_PREFIX_PATH "${_saved_prefix_path}")
    if(NOT LAPACK_FOUND)
      message(
        FATAL_ERROR
        "BLAS and LAPACK not found. Install OpenBLAS (libopenblas-dev, see .devcontainer/Dockerfile), "
        "point OpenBLAS_ROOT at it, or set BLA_VENDOR or EXA_DMRG_LAPACK_LIBRARIES "
        "(cmake/LinearAlgebra.cmake)"
      )
    endif()
    target_link_libraries(exa_dmrg::lapack INTERFACE LAPACK::LAPACK)
    set(_lapack_source "FindLAPACK, vendor OpenBLAS")
  endif()
endif()

# Links the routines, solves a 2x2 eigenproblem, and prints OpenBLAS's configuration and threading
# (openblas_get_parallel: 0 single-threaded, 1 pthreads, 2 OpenMP), which it looks up at run time
# so that another library links too.
set(
  _lapack_probe
  [=[
#include <cstdio>
#include <dlfcn.h>

extern "C" void dgemm_(const char*, const char*, const int*, const int*, const int*, const double*,
                       const double*, const int*, const double*, const int*, const double*, double*,
                       const int*);
extern "C" void dsyevd_(const char*, const char*, const int*, double*, const int*, double*, double*,
                        const int*, int*, const int*, int*);
extern "C" void dgesdd_(const char*, const int*, const int*, double*, const int*, double*, double*,
                        const int*, double*, const int*, double*, const int*, int*, int*);
// the engines declare it weak and call it unchecked: here it must link
extern "C" void cblas_dgemm(int, int, int, int, int, int, double, const double*, int, const double*,
                            int, double, double*, int);

int main() {
    const int n = 2, lwork = 64, liwork = 32;
    double a[4] = {2.0, 1.0, 1.0, 2.0}, w[2], work[64];
    int iwork[32], info = 0;
    dsyevd_("V", "U", &n, a, &n, w, work, &lwork, iwork, &liwork, &info);
    if (info != 0 || w[0] < 0.999 || w[0] > 1.001 || w[1] < 2.999 || w[1] > 3.001)
        return 1;
    void (*volatile keep[])() = {reinterpret_cast<void (*)()>(&dgemm_), reinterpret_cast<void (*)()>(&dgesdd_),
                                 reinterpret_cast<void (*)()>(&cblas_dgemm)};
    (void)keep;
    using config_fn = char* (*)();
    using parallel_fn = int (*)();
    auto config = reinterpret_cast<config_fn>(dlsym(RTLD_DEFAULT, "openblas_get_config"));
    auto parallel = reinterpret_cast<parallel_fn>(dlsym(RTLD_DEFAULT, "openblas_get_parallel"));
    if (config && parallel)
        std::printf("%s;%d", config(), parallel());
    return 0;
}
]=]
)
get_target_property(_lapack_libraries exa_dmrg::lapack INTERFACE_LINK_LIBRARIES)
# OpenMP, which the engines link too, for an OpenBLAS that is a static library
set(
  _lapack_probe_libraries
  exa_dmrg::lapack
  OpenMP::OpenMP_CXX
  ${CMAKE_DL_LIBS}
)
if(CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
  # the test program can't run on the build machine: only link it
  try_compile(
    _lapack_compiles
    SOURCE_FROM_CONTENT
      lapack_probe.cpp
      "${_lapack_probe}"
    LINK_LIBRARIES
      ${_lapack_probe_libraries}
    CXX_STANDARD 20
    OUTPUT_VARIABLE _lapack_compile_output
  )
  set(_lapack_run "cross-compiling")
else()
  try_run(
    _lapack_run
    _lapack_compiles
    SOURCE_FROM_CONTENT
      lapack_probe.cpp
      "${_lapack_probe}"
    LINK_LIBRARIES
      ${_lapack_probe_libraries}
    CXX_STANDARD 20
    COMPILE_OUTPUT_VARIABLE _lapack_compile_output
    RUN_OUTPUT_STDOUT_VARIABLE _lapack_output
  )
endif()
if(NOT _lapack_compiles)
  message(
    FATAL_ERROR
    "BLAS and LAPACK (${_lapack_source}: ${_lapack_libraries}) don't link with dgemm_, dsyevd_, "
    "dgesdd_ and cblas_dgemm:\n${_lapack_compile_output}"
  )
endif()
if(_lapack_run STREQUAL "cross-compiling")
  message(
    STATUS
    "BLAS and LAPACK: ${_lapack_libraries}, from ${_lapack_source}. Cross-compiling: the test "
    "program links, but doesn't run"
  )
elseif(_lapack_run STREQUAL "1")
  # dsyevd_ returned an error or wrong eigenvalues: the library doesn't take the LP64 Fortran
  # interface the engines call (ILP64 MKL has the same symbols with 64-bit integers)
  message(
    FATAL_ERROR
    "BLAS and LAPACK (${_lapack_source}: ${_lapack_libraries}) link, but solve a 2x2 eigenproblem "
    "wrongly: an ILP64 library? The engines call the LP64 interface"
  )
elseif(NOT _lapack_run EQUAL 0)
  message(
    WARNING
    "BLAS and LAPACK (${_lapack_source}: ${_lapack_libraries}) link, but the test program "
    "didn't run: ${_lapack_run}"
  )
elseif(_lapack_output MATCHES "^(.*);([0-2])$")
  set(_openblas_config "${CMAKE_MATCH_1}")
  set(_openblas_threading "${CMAKE_MATCH_2}")
  if(_openblas_threading EQUAL 0)
    message(
      WARNING
      "${_openblas_config} is single-threaded: the engine's large LAPACK calls run on one core. "
      "Use the OpenMP build of OpenBLAS (cmake/LinearAlgebra.cmake)"
    )
  endif()
  set(_threading_names "single-threaded;pthreads;OpenMP")
  list(GET _threading_names ${_openblas_threading} _threading)
  message(
    STATUS
    "BLAS and LAPACK: ${_openblas_config} (${_threading}), from ${_lapack_source}"
  )
else()
  message(
    STATUS
    "BLAS and LAPACK: ${_lapack_libraries}, from ${_lapack_source}. It doesn't report an OpenBLAS "
    "configuration: not OpenBLAS, whose threads the engine doesn't set, or a static library"
  )
endif()
