target_sources(
  compop
  PRIVATE
    estimate.cpp
    grow_family.cpp
    grow_gpu.cpp
    grow_sh.cpp
    grow_host.cpp
    grow_su2.cpp
)

target_sources(
  compop
  PRIVATE
    FILE_SET private_headers
      TYPE HEADERS
      FILES
        grow_family.hpp
        grow_sh.hpp
)
