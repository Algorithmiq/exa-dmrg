# The public headers of the engine, included as "compop/<component>/<header>.hpp", and those that
# CMake generates in the build tree (compop/util/export.hpp)
target_sources(
  compop
  PUBLIC
    FILE_SET headers
      TYPE HEADERS
      BASE_DIRS
        ${PROJECT_SOURCE_DIR}/cpp/include
        ${PROJECT_BINARY_DIR}/cpp/include
)

add_subdirectory(algebra)
add_subdirectory(api)
add_subdirectory(backend)
add_subdirectory(comm)
add_subdirectory(core)
add_subdirectory(decimate)
add_subdirectory(dist)
add_subdirectory(heff)
add_subdirectory(matvec)
add_subdirectory(measure)
add_subdirectory(memory)
add_subdirectory(renorm)
add_subdirectory(solver)
add_subdirectory(state)
add_subdirectory(store)
add_subdirectory(sweep)
add_subdirectory(util)
