# CMake reads this file before it creates the cache entries, so a user's
# -DCMAKE_CXX_FLAGS_<TYPE>=... still wins.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set(CMAKE_CXX_FLAGS_RELEASE_INIT "-O3 -DNDEBUG")
  # Release plus debug info: the same code as Release, for profilers and debuggers
  set(CMAKE_CXX_FLAGS_RELWITHDEBINFO_INIT "-O3 -g -DNDEBUG")
  set(CMAKE_CXX_FLAGS_DEBUG_INIT "-O0 -g3")
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # without it, a debugger can't see the types of the standard library
    string(APPEND CMAKE_CXX_FLAGS_RELWITHDEBINFO_INIT " -fno-limit-debug-info")
    string(APPEND CMAKE_CXX_FLAGS_DEBUG_INIT " -fno-limit-debug-info")
  endif()
endif()
