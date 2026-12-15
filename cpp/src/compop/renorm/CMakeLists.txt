target_sources(
  compop
  PRIVATE
    estimate.cpp
    grow_box.cpp
    grow_box_gpu.cpp
    grow_gpu.cpp
    grow_host.cpp
    grow_su2.cpp
    h_factors.cpp
)

target_sources(
  compop
  PRIVATE
    FILE_SET private_headers
      TYPE HEADERS
      FILES
        grow_box_gpu.hpp
)
