target_sources(
  compop
  PUBLIC
    FILE_SET headers
      TYPE HEADERS
      FILES
        cuda_arch.hpp
        device.hpp
        gpu_runtime.hpp
        kernels.hpp
        memory.hpp
        transfer.hpp
)
