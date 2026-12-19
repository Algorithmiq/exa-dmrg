target_sources(
  compop
  PUBLIC
    FILE_SET headers
      TYPE HEADERS
      FILES
        async_ooc.hpp
        block_pager.hpp
        estimate.hpp
        operand.hpp
        renorm_block.hpp
        residency.hpp
        serialize.hpp
        stack_layout.hpp
)
