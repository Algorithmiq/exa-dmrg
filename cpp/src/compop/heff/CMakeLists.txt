target_sources(
  compop
  PRIVATE
    comp.cpp
    comp_build.cpp
    comp_h.cpp
    comp_s.cpp
    comp_s_columns.cpp
    matvec_su2.cpp
)

target_sources(
  compop
  PRIVATE
    FILE_SET private_headers
      TYPE HEADERS
      FILES
        forming_internal.hpp
        term_emit.hpp
)
