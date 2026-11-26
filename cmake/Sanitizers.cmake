set(
  GPU_DMRG_SANITIZER
  "none"
  CACHE STRING
  "Sanitizer profile: none, asan-ubsan or tsan"
)
set_property(
  CACHE
    GPU_DMRG_SANITIZER
  PROPERTY
    STRINGS
      "none"
      "asan-ubsan"
      "tsan"
)

# For the code of the project only, not Catch2 or nanobind.
add_library(gpu_dmrg_sanitizers INTERFACE)
add_library(gpu_dmrg::sanitizers ALIAS gpu_dmrg_sanitizers)

if(GPU_DMRG_SANITIZER STREQUAL "none")
  return()
endif()

if(NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
  message(
    FATAL_ERROR
    "GPU_DMRG_SANITIZER needs GCC, Clang or Apple Clang, not ${CMAKE_CXX_COMPILER_ID}"
  )
endif()

set(
  _sanitizer_common_flags
  -O1
  -g3
  -fno-omit-frame-pointer
  -fno-optimize-sibling-calls
  # GCC's identical-code folding garbles the backtraces
  $<$<CXX_COMPILER_ID:GNU>:-fno-ipa-icf>
  -fno-sanitize-recover=all
)

if(GPU_DMRG_SANITIZER STREQUAL "asan-ubsan")
  set(_sanitizer_checks address,undefined,float-cast-overflow)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # The pointer checks report with ASAN_OPTIONS=detect_invalid_pointer_pairs=1: the test
    # presets set it, the Python tests don't (an uninstrumented CPython triggers them). libc++
    # triggers them on its own vectors, so GCC only.
    string(
      APPEND _sanitizer_checks
      ",bounds-strict,pointer-compare,pointer-subtract"
    )
  else()
    string(APPEND _sanitizer_checks ",bounds")
  endif()
  set(_sanitizer_runtime_flags "-fsanitize=${_sanitizer_checks}")
elseif(GPU_DMRG_SANITIZER STREQUAL "tsan")
  set(_sanitizer_runtime_flags -fsanitize=thread)
else()
  message(FATAL_ERROR "The sanitizer profile must be none, asan-ubsan or tsan")
endif()

# the C++ sources only: nvcc rejects the flags
target_compile_options(
  gpu_dmrg_sanitizers
  INTERFACE
    "$<$<COMPILE_LANGUAGE:CXX>:${_sanitizer_common_flags}>"
    "$<$<COMPILE_LANGUAGE:CXX>:${_sanitizer_runtime_flags}>"
)
target_link_options(
  gpu_dmrg_sanitizers
  INTERFACE
    -fno-sanitize-recover=all
    ${_sanitizer_runtime_flags}
)
