# BLAS and LAPACK: the target exa_dmrg::lapack, which the engine (cpp/) and the MPO engine
# (packages/mpo/) link.
#
# The engines declare the routines they call themselves (dgemm_, dsyevd_, dgesdd_, and cblas_dgemm
# where the library has it): they need the library, not its headers. They set the thread count of
# OpenBLAS (core/matrix.cpp); another library threads as it does by default.
#
# The library is the first of these that is set or found:
# - EXA_DMRG_LAPACK_LIBRARIES, the libraries as given, for one that CMake can't find, such as the
#   OpenMP build of AlmaLinux's OpenBLAS (/usr/lib64/libopenblaso.so).
# - BLA_VENDOR, the variable or the environment variable: FindBLAS and FindLAPACK of that vendor
#   (FlexiBLAS, Intel10_64lp for MKL, NVPL, ...).
# - OpenBLAS's CMake package (lib/cmake/openblas/OpenBLASConfig.cmake, which OpenBLAS, Homebrew,
#   Debian and Ubuntu install), under OpenBLAS_ROOT or CMAKE_PREFIX_PATH.
# - FindBLAS and FindLAPACK of the vendor OpenBLAS: libopenblas on the search path.
#
# A test program then checks that the libraries link and solve, and reports which OpenBLAS it is
# and how it threads: a single-threaded OpenBLAS runs the engine's large LAPACK calls on one core.

set(
  EXA_DMRG_LAPACK_LIBRARIES
  ""
  CACHE STRING
  "BLAS and LAPACK libraries to link, instead of searching for them"
)

add_library(exa_dmrg::lapack INTERFACE IMPORTED GLOBAL)

if(EXA_DMRG_LAPACK_LIBRARIES)
  target_link_libraries(exa_dmrg::lapack INTERFACE ${EXA_DMRG_LAPACK_LIBRARIES})
  set(_lapack_source "EXA_DMRG_LAPACK_LIBRARIES")
elseif(DEFINED BLA_VENDOR OR DEFINED ENV{BLA_VENDOR})
  # FindLAPACK finds the BLAS of the same vendor, and LAPACK::LAPACK links it
  find_package(LAPACK REQUIRED)
  target_link_libraries(exa_dmrg::lapack INTERFACE LAPACK::LAPACK)
  set(_lapack_source "FindLAPACK, vendor ${BLA_VENDOR}$ENV{BLA_VENDOR}")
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
  if(OpenBLAS_FOUND AND OpenBLAS_LIBRARY)
    target_link_libraries(exa_dmrg::lapack INTERFACE ${OpenBLAS_LIBRARY})
    set(_lapack_source "OpenBLAS ${OpenBLAS_VERSION}, ${OpenBLAS_DIR}")
  elseif(OpenBLAS_FOUND AND OpenBLAS_LIBRARIES)
    target_link_libraries(exa_dmrg::lapack INTERFACE ${OpenBLAS_LIBRARIES})
    set(_lapack_source "OpenBLAS ${OpenBLAS_VERSION}, ${OpenBLAS_DIR}")
  else()
    set(BLA_VENDOR OpenBLAS)
    find_package(LAPACK)
    unset(BLA_VENDOR)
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

int main() {
    const int n = 2, lwork = 64, liwork = 32;
    double a[4] = {2.0, 1.0, 1.0, 2.0}, w[2], work[64];
    int iwork[32], info = 0;
    dsyevd_("V", "U", &n, a, &n, w, work, &lwork, iwork, &liwork, &info);
    if (info != 0 || w[0] < 0.999 || w[0] > 1.001 || w[1] < 2.999 || w[1] > 3.001)
        return 1;
    void (*volatile keep[])() = {reinterpret_cast<void (*)()>(&dgemm_), reinterpret_cast<void (*)()>(&dgesdd_)};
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
try_run(
  _lapack_run
  _lapack_compiles
  SOURCE_FROM_CONTENT
    lapack_probe.cpp
    "${_lapack_probe}"
  LINK_LIBRARIES
    exa_dmrg::lapack
    ${CMAKE_DL_LIBS}
  CXX_STANDARD 20
  COMPILE_OUTPUT_VARIABLE _lapack_compile_output
  RUN_OUTPUT_STDOUT_VARIABLE _lapack_output
)
if(NOT _lapack_compiles)
  message(
    FATAL_ERROR
    "BLAS and LAPACK (${_lapack_source}: ${_lapack_libraries}) don't link with dgemm_, dsyevd_ "
    "and dgesdd_:\n${_lapack_compile_output}"
  )
endif()
if(CMAKE_CROSSCOMPILING OR NOT _lapack_run EQUAL 0)
  message(
    WARNING
    "BLAS and LAPACK (${_lapack_source}: ${_lapack_libraries}) link, but the test program "
    "didn't run, or solved wrongly"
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
    "BLAS and LAPACK: ${_lapack_libraries}, from ${_lapack_source}. Not OpenBLAS: the engine "
    "doesn't set its threads"
  )
endif()
