# The sources of the engine, and the headers private to it, included from cpp/src as
# "compop/<component>/<header>.hpp"
target_sources(
  compop
  PRIVATE
    FILE_SET private_headers
      TYPE HEADERS
      BASE_DIRS
        ${PROJECT_SOURCE_DIR}/cpp/src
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
