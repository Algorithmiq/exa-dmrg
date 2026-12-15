target_sources(
  compop
  PUBLIC
    FILE_SET headers
      TYPE HEADERS
      FILES
        bsprof.hpp
        config.hpp
        cprof.hpp
        lawcount.hpp
        malloc_compat.hpp
        profiler.hpp
        rssmark.hpp
        run_context.hpp
        version.hpp
)
