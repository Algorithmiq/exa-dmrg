target_sources(
  compop
  PUBLIC
    FILE_SET headers
      TYPE HEADERS
      FILES
        comp.hpp
        matvec_su2.hpp
        term_list.hpp
)
