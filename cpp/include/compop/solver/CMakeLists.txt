target_sources(
  compop
  PUBLIC
    FILE_SET headers
      TYPE HEADERS
      FILES
        bond_solve.hpp
        davidson.hpp
        linear_operator.hpp
        vector_space.hpp
)
