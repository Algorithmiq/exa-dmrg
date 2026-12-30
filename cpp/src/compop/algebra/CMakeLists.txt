target_sources(
  compop
  PRIVATE
    comp_pq_forming.cpp
    dotblocks_build.cpp
    dotblocks_project.cpp
    recipe_reduce.cpp
    recipes_su2.cpp
    recipes_u1.cpp
)

target_sources(
  compop
  PRIVATE
    FILE_SET private_headers
      TYPE HEADERS
      FILES
        dotblocks_internal.hpp
        pq_slab_split.hpp
)
