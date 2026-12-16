target_sources(compop PRIVATE memory.cpp)
target_sources(
  compop
  PRIVATE
    FILE_SET private_headers
      TYPE HEADERS
      FILES
        tile_check.hpp
)

# gpu/ holds every source with vendor GPU code, built when a CUDA toolkit is present; otherwise
# host/ keeps the symbols defined so CPU-only builds still link.
if(EXA_DMRG_USE_CUDA AND CMAKE_CUDA_COMPILER)
  add_subdirectory(gpu)
else()
  add_subdirectory(host)
endif()
