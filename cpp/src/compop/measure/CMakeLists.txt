target_sources(
  compop
  PRIVATE
    abelian_view.cpp
    element.cpp
    observable.cpp
    operator_source.cpp
    pair_entropy.cpp
    rdm12.cpp
    sink.cpp
    spin_entropy.cpp
)

target_sources(
  compop
  PRIVATE
    FILE_SET private_headers
      TYPE HEADERS
      FILES
        element_internal.hpp
        operator_source.hpp
)
