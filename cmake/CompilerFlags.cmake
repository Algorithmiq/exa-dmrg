# Included before any target, so that FetchContent dependencies get the frame pointers too.
# Every target of the project calls gpu_dmrg_configure_target(), which links the warnings
# and the sanitizers.

# PEP 831: keep frame pointers, leaf functions included. CMake doesn't read CPython's sysconfig
# flags. A compiler that doesn't know a flag skips it.
include(CheckCXXCompilerFlag)

foreach(_flag IN ITEMS -fno-omit-frame-pointer -mno-omit-leaf-frame-pointer)
  string(MAKE_C_IDENTIFIER "GPU_DMRG_CXX_HAS${_flag}" _var)
  check_cxx_compiler_flag(
    "${_flag}"
    ${_var}
  )
  if(${_var})
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${_flag}>")
  endif()
endforeach()

# Warnings for the code of the project only, not for Catch2 or nanobind, and for the C++
# sources only: nvcc rejects them.
add_library(gpu_dmrg_compiler_flags INTERFACE)
add_library(gpu_dmrg::compiler_flags ALIAS gpu_dmrg_compiler_flags)

set(
  _gnu_warnings
  -Wall
  -Wextra
  -Wconversion
  -Wnon-virtual-dtor
  -Woverloaded-virtual
  -Wcast-align
  -Wwrite-strings
  -Wunused-parameter
)
set(
  _clang_warnings
  -Wall
  -Wextra
  -Wconversion
  -Woverloaded-virtual
  -Wwrite-strings
)
target_compile_options(
  gpu_dmrg_compiler_flags
  INTERFACE
    "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU>>:${_gnu_warnings}>"
    "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:Clang,AppleClang>>:${_clang_warnings}>"
)

# OFF by default: a newer compiler's warning must not fail `uv sync` or a wheel build. The
# `cpp-tests` preset turns it ON.
option(
  GPU_DMRG_WARNINGS_AS_ERRORS
  "Treat the warnings in the code of the project as errors"
  OFF
)

# The build type Coverage, for gcov. -O0 keeps the line counts exact, and the atomic update
# keeps the counters right in threaded code.
set(CMAKE_CXX_FLAGS_COVERAGE "-O0 --coverage -fprofile-update=atomic")
set(CMAKE_EXE_LINKER_FLAGS_COVERAGE "--coverage")
set(CMAKE_SHARED_LINKER_FLAGS_COVERAGE "--coverage")
set(CMAKE_MODULE_LINKER_FLAGS_COVERAGE "--coverage")

function(gpu_dmrg_configure_target target)
  # `cmake --compile-no-warning-as-error` overrides it
  set_target_properties(
    ${target}
    PROPERTIES
      COMPILE_WARNING_AS_ERROR
        ${GPU_DMRG_WARNINGS_AS_ERRORS}
  )
  target_link_libraries(
    ${target}
    PRIVATE
      gpu_dmrg::compiler_flags
      gpu_dmrg::sanitizers
  )
endfunction()
