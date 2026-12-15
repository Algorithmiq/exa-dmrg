target_sources(
  compop
  PUBLIC
    FILE_SET headers
      TYPE HEADERS
      FILES
        commledger.hpp
        device_coll.hpp
        gpu_layout.hpp
        mpi.hpp
        mpi_ops.hpp
        mpi_vendor.hpp
        rank_stats.hpp
)
