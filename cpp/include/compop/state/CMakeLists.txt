target_sources(
  compop
  PUBLIC
    FILE_SET headers
      TYPE HEADERS
      FILES
        gpu_overlap.hpp
        mps.hpp
        overlap.hpp
        uncouple_su2.hpp
)
