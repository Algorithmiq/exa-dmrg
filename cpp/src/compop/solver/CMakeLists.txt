target_sources(
  compop
  PRIVATE
    bond_solve.cpp
    davidson.cpp
    davidson_host.cpp
    psi_dist.cpp
    vec_parts.cpp
)

target_sources(
  compop
  PRIVATE
    FILE_SET private_headers
      TYPE HEADERS
      FILES
        davidson_host.hpp
)
